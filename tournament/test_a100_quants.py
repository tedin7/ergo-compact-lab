#!/usr/bin/env python3
"""Mandatory GPU vs C `quants.c` parity & speed benchmark on Colab A100."""

from __future__ import annotations

import ctypes
import json
import math
from pathlib import Path
import subprocess
import sys
import time
from typing import Any

import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from tournament.a100_tournament import (  # noqa: E402
    attention_forward,
    ergo_mix,
    gpu_quant_dequant,
    relu2,
    sigmoid_topk_route,
)

DS4Q_IDS = {
    "Q8_0": 8,
    "Q2_K": 10,
    "Q4_K": 12,
    "IQ2_XXS": 16,
}

LIB_PATH = Path("/tmp/ergo-shard-cache/libfastquants.so")
C_SRC = REPO_ROOT / "tournament" / "c_fast_quants.c"
QUANTS_C = Path("/tmp/ds4-runtime/gguf-tools/quants.c")
QUANTS_INC = Path("/tmp/ds4-runtime/gguf-tools")
PARITY_OUT = REPO_ROOT / "tournament" / "a100_results" / "quant_parity.json"


def compile_and_load_c_lib() -> ctypes.CDLL:
    if not LIB_PATH.exists():
        LIB_PATH.parent.mkdir(parents=True, exist_ok=True)
        cmd = [
            "gcc", "-O3", "-march=native", "-fopenmp", "-shared", "-fPIC",
            f"-I{QUANTS_INC}", str(C_SRC), str(QUANTS_C), "-lm", "-o", str(LIB_PATH),
        ]
        subprocess.run(cmd, check=True)
    lib = ctypes.CDLL(str(LIB_PATH))
    lib.fast_quant_dequant_rows.argtypes = [
        ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_int64, ctypes.c_int64,
        ctypes.c_int, ctypes.c_void_p,
    ]
    lib.fast_quant_dequant_rows.restype = ctypes.c_int
    return lib


def sqnr_db(ref: np.ndarray, cand: np.ndarray) -> float:
    r = ref.astype(np.float64)
    c = cand.astype(np.float64)
    sig = float(np.sum(r * r))
    err = float(np.sum((c - r) ** 2))
    return 10.0 * math.log10(max(sig, 1e-30) / max(err, 1e-30))


def run_parity_and_bench() -> dict[str, Any]:
    assert torch.cuda.is_available(), "CUDA required"
    device = torch.device("cuda")
    lib = compile_and_load_c_lib()

    rng = np.random.default_rng(42)
    nrows, ncols = 256, 8192
    w_np = (rng.standard_normal((nrows, ncols)).astype(np.float32) * 0.025)
    imat_np = (0.5 + rng.random(ncols).astype(np.float32) * 3.0)

    w_gpu = torch.from_numpy(w_np).to(device)
    imat_gpu = torch.from_numpy(imat_np).to(device)

    parity_rows: list[dict[str, Any]] = []
    for qtype, tid in DS4Q_IDS.items():
        for use_imat in [False, True]:
            dst_c = np.empty_like(w_np)
            imat_ptr = int(imat_np.ctypes.data) if use_imat else 0
            rc = lib.fast_quant_dequant_rows(
                w_np.ctypes.data, dst_c.ctypes.data, nrows, ncols, tid, imat_ptr
            )
            assert rc == 0, f"C quant failed rc={rc}"
            c_sq = sqnr_db(w_np, dst_c)

            q_gpu = gpu_quant_dequant(w_gpu, qtype, imatrix=imat_gpu if use_imat else None)
            g_sq = sqnr_db(w_np, q_gpu.cpu().numpy())
            diff = abs(g_sq - c_sq)
            row = {
                "qtype": qtype,
                "imatrix": use_imat,
                "c_sqnr_db": round(c_sq, 4),
                "gpu_sqnr_db": round(g_sq, 4),
                "abs_diff_db": round(diff, 4),
                "passed": diff <= 0.6,
            }
            parity_rows.append(row)
            print(f"[parity] {qtype:8s} imat={str(use_imat):5s} C={c_sq:7.3f} dB  GPU={g_sq:7.3f} dB  diff={diff:.3f} dB", flush=True)
            assert diff <= 0.6, f"Parity failed for {row}"

    # Benchmark full [4096, 8192] expert
    w_bench = torch.randn((4096, 8192), dtype=torch.float32, device=device) * 0.025
    im_bench = torch.rand(8192, dtype=torch.float32, device=device) + 0.5
    bench_times: dict[str, float] = {}
    for qtype in ["Q8_0", "Q4_K", "Q2_K", "IQ2_XXS"]:
        # warmup
        _ = gpu_quant_dequant(w_bench[:256], qtype, imatrix=im_bench)
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        _ = gpu_quant_dequant(w_bench, qtype, imatrix=im_bench)
        torch.cuda.synchronize()
        dt = time.perf_counter() - t0
        bench_times[qtype] = round(dt, 4)
        print(f"[bench 4096x8192] {qtype:8s}: {dt:.4f} s", flush=True)
        assert dt < 0.15, f"{qtype} too slow: {dt:.4f}s >= 0.15s"

    # Forward primitive sanity checks
    x = torch.randn((2, 16, 256), device=device)
    br = torch.randn((2, 16, 256), device=device)
    pw = torch.ones(256, device=device)
    gs = torch.zeros(256, device=device)
    mixed = ergo_mix(br, pw, x, gs)
    assert torch.isfinite(mixed).all()
    assert torch.allclose(relu2(torch.tensor([-2.0, 3.0], device=device)), torch.tensor([0.0, 9.0], device=device))

    gk = torch.randn((256, 32), device=device) * 0.1
    rb = torch.zeros(32, device=device)
    ti, tw, _ = sigmoid_topk_route(x.view(-1, 256), gk, rb, top_k=8)
    assert ti.shape == (32, 8) and tw.shape == (32, 8)

    cfg = {
        "num_attention_heads": 4, "num_key_value_heads": 2, "head_dim": 64,
        "rms_norm_eps": 1e-12, "rope_theta": 1e6,
        "local_attention_window": 512, "global_attention_every_n_layers": 4,
    }
    wqkv = torch.randn((512, 256), device=device) * 0.02
    wo = torch.randn((256, 256), device=device) * 0.02
    out_attn = attention_forward(x, pw, wqkv, wo, torch.ones(64, device=device), torch.ones(64, device=device), pw, gs, cfg, 1)
    assert out_attn.shape == x.shape and torch.isfinite(out_attn).all()

    report = {
        "gpu": torch.cuda.get_device_name(0),
        "tensor_shape": [nrows, ncols],
        "parity": parity_rows,
        "bench_4096x8192_s": bench_times,
        "all_passed": True,
    }
    PARITY_OUT.parent.mkdir(parents=True, exist_ok=True)
    PARITY_OUT.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print("[test_a100_quants] ALL PASSED", flush=True)
    return report


if __name__ == "__main__":
    run_parity_and_bench()
