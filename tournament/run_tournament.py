#!/usr/bin/env python3
"""FASE 2 Scientific Compression Tournament for Ergo-55B.

Supports:
  --mode synthetic : fast mini-Ergo smoke test on CPU/GPU
  --mode real      : streams 1 shard at a time from Amazon-FMR/Ergo-bf16 via HF_TOKEN,
                     loading BF16 safetensors in CPU RAM and running CUDA evaluation
"""

from __future__ import annotations

import argparse
import gc
import json
import os
from pathlib import Path
import shutil
import struct
import sys
import time
from typing import Any, Dict, List, Optional, Tuple
import urllib.error
import urllib.request

if __package__ in (None, ""):
    _REPO_ROOT = str(Path(__file__).resolve().parent.parent)
    if _REPO_ROOT not in sys.path:
        sys.path.insert(0, _REPO_ROOT)
    __package__ = "tournament"

import numpy as np

try:
    import torch  # type: ignore
except ImportError:
    torch = None  # type: ignore

try:
    from safetensors.torch import load_file as safetensors_load_torch  # type: ignore
except ImportError:
    safetensors_load_torch = None  # type: ignore

from qa.calibration_data import build_token_batches
from qa.eval_suite import evaluate_layer_outputs

from .compressors import (
    compress_ream,
    compress_reap,
    compress_slbf,
    dense_ffn_forward,
    eval_ream_moe_forward,
    eval_slbf_moe_forward,
    measure_relu2_sparsity,
    moe_ffn_forward,
    orient_gate_kernel,
    orient_linear,
    orient_moe_experts,
    rms_norm,
    slbf_rank_for_bytes,
)
from .quant_sim import (
    quantize_dequantize,
    quantize_with_outlier_split,
    quantized_nbytes,
)


HF_REPO = "Amazon-FMR/Ergo-bf16"
REPRESENTATIVE_SHARDS = [
    ("model-00001-of-00065.safetensors", "emb_lm_head", None),
    ("model-00002-of-00065.safetensors", "layer0_dense", 0),
    ("model-00003-of-00065.safetensors", "edge_moe", 1),
    ("model-00022-of-00065.safetensors", "central_moe", 20),
    ("model-00042-of-00065.safetensors", "central_moe", 40),
    ("model-00065-of-00065.safetensors", "edge_moe", 63),
]

EDGE_LAYER_COUNT = 8      # layers 1..4 and 60..63
CENTRAL_LAYER_COUNT = 55  # layers 5..59
TARGET_ROUTED_BYTES_63_LAYERS = int(175e9)  # ~175 GB across 63 MoE layers (~2.78 GB/layer)


# ---------------------------------------------------------------------------
# Device, memory & tensor helpers
# ---------------------------------------------------------------------------


def get_compute_device() -> Optional[str]:
    if torch is not None:
        return "cuda" if torch.cuda.is_available() else "cpu"
    return None


def cleanup_memory() -> None:
    gc.collect()
    if torch is not None and torch.cuda.is_available():
        torch.cuda.empty_cache()


def to_compute(x: Any, device: Optional[str]) -> Any:
    if device is None or torch is None:
        return np.asarray(x, dtype=np.float32) if not isinstance(x, np.ndarray) else x.astype(np.float32, copy=False)
    if isinstance(x, torch.Tensor):
        return x.to(device=device, dtype=torch.float32)
    return torch.as_tensor(x, device=device, dtype=torch.float32)


def _match_rms(x: Any, target_rms: float) -> Any:
    if torch is not None and isinstance(x, torch.Tensor):
        cur = float(x.to(torch.float32).square().mean().sqrt().item())
        return x * (target_rms / max(cur, 1e-8))
    arr = np.asarray(x, dtype=np.float32)
    cur = float(np.sqrt(np.mean(arr * arr)))
    return arr * np.float32(target_rms / max(cur, 1e-8))


def _tensor_rms(x: Any) -> float:
    if torch is not None and isinstance(x, torch.Tensor):
        return float(x.to(torch.float32).square().mean().sqrt().item())
    arr = np.asarray(x, dtype=np.float32)
    return float(np.sqrt(np.mean(arr * arr)))


def _eval_qa(
    h_orig: Any,
    h_comp: Any,
    layer_type: str,
    h_hold_orig: Any,
    h_hold_comp: Any,
    router_orig: Any = None,
    router_comp: Any = None,
    inter_orig: Any = None,
    inter_comp: Any = None,
    top_k: int = 8,
) -> Dict[str, Any]:
    qa = evaluate_layer_outputs(
        h_orig=h_orig,
        h_comp=h_comp,
        layer_type=layer_type,
        router_logits_orig=router_orig,
        router_logits_comp=router_comp,
        intermediate_orig=inter_orig,
        intermediate_comp=inter_comp,
        h_holdout_orig=h_hold_orig,
        h_holdout_comp=h_hold_comp,
        top_k=top_k,
    )
    m = qa["metrics"]
    return {
        "cos_cal": round(float(m["mean_cosine_similarity"]), 6),
        "cos_holdout": round(float(m.get("holdout_mean_cosine_similarity", m["mean_cosine_similarity"])), 6),
        "rel_l2_err": round(float(m["relative_l2_error"]), 6),
        "sqnr_db": round(float(m["sqnr_db"]), 3),
        "outlier_p999_rel_err": round(float(m["p999_rel_err"]), 6),
        "router_top8_overlap": round(float(m["router_overlap_at_8"]), 4) if "router_overlap_at_8" in m else None,
        "overfit_delta_cos": round(float(m.get("overfit_cosine_delta", 0.0)), 6),
        "passes_gate": bool(qa["passed"]),
        "failures": qa["failures"],
    }


# ---------------------------------------------------------------------------
# Safetensors & HF streaming
# ---------------------------------------------------------------------------


def _bf16_u16_to_f32(u16: np.ndarray) -> np.ndarray:
    return (u16.astype(np.uint32) << 16).view(np.float32)


def load_safetensors_dict(path: Path, prefer_torch_bf16: bool = True) -> Dict[str, Any]:
    """Load safetensors keeping BF16 in CPU RAM when torch+safetensors are available."""
    if prefer_torch_bf16 and torch is not None and safetensors_load_torch is not None:
        return safetensors_load_torch(str(path), device="cpu")
    with open(path, "rb") as fp:
        header_len = struct.unpack("<Q", fp.read(8))[0]
        header = json.loads(fp.read(header_len).decode("utf-8"))
        data_offset = 8 + header_len
        tensors: Dict[str, Any] = {}
        for name, meta in header.items():
            if name == "__metadata__":
                continue
            dtype_str = meta["dtype"]
            shape = tuple(meta["shape"])
            start, end = meta["data_offsets"]
            fp.seek(data_offset + start)
            raw = fp.read(end - start)
            if dtype_str == "BF16":
                arr = _bf16_u16_to_f32(np.frombuffer(raw, dtype="<u2").reshape(shape))
            elif dtype_str == "F16":
                arr = np.frombuffer(raw, dtype="<f2").reshape(shape).astype(np.float32)
            elif dtype_str == "F32":
                arr = np.frombuffer(raw, dtype="<f4").reshape(shape).copy()
            else:
                raise ValueError(f"Unsupported safetensors dtype {dtype_str} for {name}")
            tensors[name] = arr
        return tensors


def log_tmp_disk_usage(prefix: str = "[disk]") -> Dict[str, float]:
    usage = shutil.disk_usage("/tmp")
    info = {
        "total_gb": round(usage.total / 1e9, 2),
        "used_gb": round(usage.used / 1e9, 2),
        "free_gb": round(usage.free / 1e9, 2),
    }
    print(
        f"{prefix} /tmp: total={info['total_gb']:.2f} GB, "
        f"used={info['used_gb']:.2f} GB, free={info['free_gb']:.2f} GB",
        flush=True,
    )
    return info


def download_hf_file(
    filename: str,
    dest_path: Path,
    repo_id: str = HF_REPO,
    max_retries: int = 6,
) -> Path:
    """Stream one file from HF with exponential backoff on 429/5xx. Never prints HF_TOKEN."""
    token = os.environ.get("HF_TOKEN")
    url = f"https://huggingface.co/{repo_id}/resolve/main/{filename}"
    dest_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = dest_path.with_suffix(".part")

    headers = {"User-Agent": "ergo-compact-lab/1.0"}
    if token:
        headers["Authorization"] = f"Bearer {token}"

    for attempt in range(max_retries):
        req = urllib.request.Request(url, headers=headers)
        try:
            with urllib.request.urlopen(req, timeout=180) as resp, open(tmp_path, "wb") as out:
                while True:
                    chunk = resp.read(8 * 1024 * 1024)
                    if not chunk:
                        break
                    out.write(chunk)
            tmp_path.replace(dest_path)
            return dest_path
        except urllib.error.HTTPError as exc:
            if exc.code in (429, 500, 502, 503, 504) and attempt + 1 < max_retries:
                wait = min(60.0, 2.0 ** attempt)
                print(f"[hf] HTTP {exc.code} downloading {filename}; retrying in {wait:.1f}s", flush=True)
                time.sleep(wait)
                continue
            raise RuntimeError(f"Failed downloading {filename}: HTTP {exc.code}") from None
        except urllib.error.URLError as exc:
            if attempt + 1 < max_retries:
                wait = min(60.0, 2.0 ** attempt)
                print(f"[hf] Network error downloading {filename}; retrying in {wait:.1f}s", flush=True)
                time.sleep(wait)
                continue
            raise RuntimeError(f"Failed downloading {filename}: {exc.reason}") from None
    raise RuntimeError(f"Exhausted retries downloading {filename}")


# ---------------------------------------------------------------------------
# Synthetic mini-Ergo shard generator (fast CPU/GPU smoke test)
# ---------------------------------------------------------------------------


def make_synthetic_config(full_config: Dict[str, Any]) -> Dict[str, Any]:
    return {
        "hidden_size": 64,
        "first_dense_intermediate_size": 128,
        "moe_intermediate_size": 32,
        "shared_intermediate_size": 64,
        "num_experts": 16,
        "num_experts_per_tok": 4,
        "vocab_size": 4096,
        "moe_routed_scaling_factor": full_config.get("moe_routed_scaling_factor", 2.8284271247461903),
        "rms_norm_eps": full_config.get("rms_norm_eps", 1e-12),
        "num_attention_heads": 4,
        "num_key_value_heads": 2,
        "head_dim": 16,
    }


def build_synthetic_shard(role: str, layer_idx: Optional[int], sc: Dict[str, Any], seed: int = 100) -> Dict[str, np.ndarray]:
    rng = np.random.default_rng(seed + (layer_idx or 0))
    dim = sc["hidden_size"]
    if role == "emb_lm_head":
        vocab = sc["vocab_size"]
        lm_head = rng.normal(0.0, 0.02, size=(vocab, dim)).astype(np.float32)
        outlier_rows = rng.choice(vocab, size=max(1, vocab // 100), replace=False)
        lm_head[outlier_rows] *= 5.0
        return {
            "tok_embeddings.weight": rng.normal(0.0, 0.05, size=(vocab, dim)).astype(np.float32),
            "output.weight": lm_head,
            "norm.weight": np.ones((dim,), dtype=np.float32),
        }

    qkv_out = (sc["num_attention_heads"] + 2 * sc["num_key_value_heads"]) * sc["head_dim"]
    wo_in = sc["num_attention_heads"] * sc["head_dim"]
    if role == "layer0_dense":
        dense = sc["first_dense_intermediate_size"]
        up = rng.normal(0.0, 0.05, size=(dense, dim)).astype(np.float32)
        down = rng.normal(0.0, 0.05, size=(dim, dense)).astype(np.float32)
        down[0] *= 4.0
        return {
            "layers.0.attention_norm.weight": np.ones((dim,), dtype=np.float32),
            "layers.0.post_attention_norm.weight": np.ones((dim,), dtype=np.float32),
            "layers.0.post_attention_residual.scale": np.ones((dim,), dtype=np.float32),
            "layers.0.ffn_norm.weight": np.ones((dim,), dtype=np.float32),
            "layers.0.post_ffn_norm.weight": np.ones((dim,), dtype=np.float32),
            "layers.0.post_ffn_residual.scale": np.ones((dim,), dtype=np.float32),
            "layers.0.attention.wqkv.weight": rng.normal(0.0, 0.04, size=(qkv_out, dim)).astype(np.float32),
            "layers.0.attention.wo.weight": rng.normal(0.0, 0.04, size=(dim, wo_in)).astype(np.float32),
            "layers.0.feed_forward.up.weight": up,
            "layers.0.feed_forward.down.weight": down,
        }

    exp = sc["num_experts"]
    mid = sc["moe_intermediate_size"]
    shared = sc["shared_intermediate_size"]
    base_up = rng.normal(0.0, 0.05, size=(exp // 2, mid, dim)).astype(np.float32)
    up_rest = base_up + rng.normal(0.0, 0.01, size=(exp // 2, mid, dim)).astype(np.float32)
    up_proj = np.concatenate([base_up, up_rest], axis=0) * np.linspace(1.4, 0.35, exp, dtype=np.float32)[:, None, None]

    base_down = rng.normal(0.0, 0.05, size=(exp // 2, dim, mid)).astype(np.float32)
    down_rest = base_down + rng.normal(0.0, 0.01, size=(exp // 2, dim, mid)).astype(np.float32)
    down_proj = np.concatenate([base_down, down_rest], axis=0)
    down_proj[:, 0, :] *= 3.5

    p = f"layers.{layer_idx}."
    return {
        p + "attention_norm.weight": np.ones((dim,), dtype=np.float32),
        p + "post_attention_norm.weight": np.ones((dim,), dtype=np.float32),
        p + "post_attention_residual.scale": np.ones((dim,), dtype=np.float32),
        p + "ffn_norm.weight": np.ones((dim,), dtype=np.float32),
        p + "post_ffn_norm.weight": np.ones((dim,), dtype=np.float32),
        p + "post_ffn_residual.scale": np.ones((dim,), dtype=np.float32),
        p + "attention.wqkv.weight": rng.normal(0.0, 0.04, size=(qkv_out, dim)).astype(np.float32),
        p + "attention.wo.weight": rng.normal(0.0, 0.04, size=(dim, wo_in)).astype(np.float32),
        p + "feed_forward.up_proj": up_proj,
        p + "feed_forward.down_proj": down_proj,
        p + "feed_forward.gate_kernel": rng.normal(0.0, 0.08, size=(exp, dim)).astype(np.float32),
        p + "feed_forward.router_bias": np.linspace(0.5, -0.5, exp, dtype=np.float32),
        p + "feed_forward.expert_output_norm.scale": np.ones((exp, dim), dtype=np.float32),
        p + "feed_forward.shared_up_proj": rng.normal(0.0, 0.05, size=(shared, dim)).astype(np.float32),
        p + "feed_forward.shared_down_proj": rng.normal(0.0, 0.05, size=(dim, shared)).astype(np.float32),
        p + "feed_forward.shared_expert_output_norm.scale": np.ones((dim,), dtype=np.float32),
    }


# ---------------------------------------------------------------------------
# Attention & Layer evaluation (Axis 1 & Axis 2 + Level 1 QA metrics)
# ---------------------------------------------------------------------------


def _eval_attention_axis1(
    tensors: Dict[str, Any],
    prefix: str,
    x_cal: Any,
    x_hold: Any,
    cfg: Dict[str, Any],
    device: Optional[str],
) -> Tuple[Dict[str, Any], Any, Any]:
    """Evaluate attention wqkv & wo under Q8_0/Q4_K/Q4_K+outlier1pct and propagate residual."""
    dim = cfg["hidden_size"]
    qkv_out = (cfg["num_attention_heads"] + 2 * cfg["num_key_value_heads"]) * cfg["head_dim"]
    wo_in = cfg["num_attention_heads"] * cfg["head_dim"]
    eps = cfg["rms_norm_eps"]

    attn_norm = to_compute(tensors[prefix + "attention_norm.weight"], device)
    post_attn_norm = to_compute(tensors[prefix + "post_attention_norm.weight"], device)
    post_attn_scale = to_compute(tensors[prefix + "post_attention_residual.scale"], device)
    wqkv = to_compute(orient_linear(tensors[prefix + "attention.wqkv.weight"], dim, qkv_out), device)
    wo = to_compute(orient_linear(tensors[prefix + "attention.wo.weight"], wo_in, dim), device)

    xc_n = rms_norm(x_cal, attn_norm, eps=eps)
    xh_n = rms_norm(x_hold, attn_norm, eps=eps)

    # Attention projection proxy: Q slice -> Wo (or full wqkv projection + wo on Q slice)
    q_slice_c = (xc_n @ wqkv.T)[..., :wo_in]
    q_slice_h = (xh_n @ wqkv.T)[..., :wo_in]
    y_ref_c = q_slice_c @ wo.T
    y_ref_h = q_slice_h @ wo.T

    results = {}
    for label, qtype, use_out in (
        ("Q8_0", "Q8_0", False),
        ("Q4_K", "Q4_K", False),
        ("Q4_K+outlier1pct", "Q4_K", True),
    ):
        if use_out:
            wqkv_q = quantize_with_outlier_split(wqkv, qtype, outlier_frac=0.01).weight
            wo_q = quantize_with_outlier_split(wo, qtype, outlier_frac=0.01).weight
        else:
            wqkv_q = quantize_dequantize(wqkv, qtype)
            wo_q = quantize_dequantize(wo, qtype)
        yc = (xc_n @ wqkv_q.T)[..., :wo_in] @ wo_q.T
        yh = (xh_n @ wqkv_q.T)[..., :wo_in] @ wo_q.T
        results[label] = _eval_qa(y_ref_c, yc, "non_routed", y_ref_h, yh)

    # Propagate residual stream
    x_cal_next = x_cal * post_attn_scale + rms_norm(y_ref_c, post_attn_norm, eps=eps)
    x_hold_next = x_hold * post_attn_scale + rms_norm(y_ref_h, post_attn_norm, eps=eps)
    return results, x_cal_next, x_hold_next


def evaluate_emb_lm_head(
    tensors: Dict[str, Any],
    cal_ids: np.ndarray,
    hold_ids: np.ndarray,
    cfg: Dict[str, Any],
    device: Optional[str],
    lm_chunk_rows: int = 16384,
) -> Tuple[Dict[str, Any], Any, Any]:
    dim = cfg["hidden_size"]
    vocab = cfg["vocab_size"]
    # Keep full 262144 x 8192 matrices on CPU BF16
    tok_emb_cpu = orient_linear(tensors["tok_embeddings.weight"], dim, vocab)
    lm_head_cpu = orient_linear(tensors["output.weight"], dim, vocab)

    # tok_embeddings: Q8_0/Q4_K are row-independent, so only quantize unique rows in cal+hold
    all_ids = np.unique(np.concatenate([cal_ids, hold_ids]))
    c_pos = np.searchsorted(all_ids, cal_ids)
    h_pos = np.searchsorted(all_ids, hold_ids)

    is_t = torch is not None and isinstance(tok_emb_cpu, torch.Tensor)
    if is_t:
        u_idx = torch.as_tensor(all_ids, device=tok_emb_cpu.device, dtype=torch.long)
        tok_sub = to_compute(tok_emb_cpu[u_idx], device)
        c_sub_idx = torch.as_tensor(c_pos, device=tok_sub.device, dtype=torch.long)
        h_sub_idx = torch.as_tensor(h_pos, device=tok_sub.device, dtype=torch.long)
    else:
        tok_sub = to_compute(tok_emb_cpu[all_ids], device)
        c_sub_idx = c_pos
        h_sub_idx = h_pos

    x_cal = tok_sub[c_sub_idx]
    x_hold = tok_sub[h_sub_idx]

    axis1_emb = {}
    for label, qtype in (("Q8_0", "Q8_0"), ("Q4_K", "Q4_K")):
        sub_q = quantize_dequantize(tok_sub, qtype)
        axis1_emb[label] = _eval_qa(x_cal, sub_q[c_sub_idx], "non_routed", x_hold, sub_q[h_sub_idx])
        del sub_q
    del tok_sub

    # lm_head: evaluate x @ w.T in row chunks of `lm_chunk_rows` on GPU + compute row L2 norms
    if torch is not None and isinstance(x_cal, torch.Tensor):
        y_ref_cal = torch.empty((x_cal.shape[0], vocab), dtype=torch.float32, device=x_cal.device)
        y_ref_hold = torch.empty((x_hold.shape[0], vocab), dtype=torch.float32, device=x_hold.device)
        row_norms = torch.empty((vocab,), dtype=torch.float32, device=x_cal.device)
        for start in range(0, vocab, lm_chunk_rows):
            end = min(start + lm_chunk_rows, vocab)
            w_chunk = to_compute(lm_head_cpu[start:end], device)
            y_ref_cal[:, start:end] = x_cal @ w_chunk.T
            y_ref_hold[:, start:end] = x_hold @ w_chunk.T
            row_norms[start:end] = w_chunk.square().sum(dim=1)
            del w_chunk

        k_out = max(1, int(round(vocab * 0.01)))
        _, top_idx = torch.topk(row_norms, min(k_out, vocab), largest=True, sorted=False)
        is_outlier = torch.zeros((vocab,), dtype=torch.bool, device=x_cal.device)
        is_outlier[top_idx] = True
        del row_norms, top_idx

        axis1_lm = {}
        for label, qtype, use_out in (
            ("Q8_0", "Q8_0", False),
            ("Q4_K", "Q4_K", False),
            ("Q4_K+outlier1pct", "Q4_K", True),
        ):
            yc = torch.empty_like(y_ref_cal)
            yh = torch.empty_like(y_ref_hold)
            for start in range(0, vocab, lm_chunk_rows):
                end = min(start + lm_chunk_rows, vocab)
                w_chunk = to_compute(lm_head_cpu[start:end], device)
                if use_out:
                    cmask = is_outlier[start:end]
                    wq_chunk = torch.empty_like(w_chunk)
                    if cmask.any():
                        wq_chunk[cmask] = w_chunk[cmask].to(torch.bfloat16).to(torch.float32)
                    if (~cmask).any():
                        wq_chunk[~cmask] = quantize_dequantize(w_chunk[~cmask], qtype)
                else:
                    wq_chunk = quantize_dequantize(w_chunk, qtype)
                yc[:, start:end] = x_cal @ wq_chunk.T
                yh[:, start:end] = x_hold @ wq_chunk.T
                del w_chunk, wq_chunk
            axis1_lm[label] = _eval_qa(y_ref_cal, yc, "non_routed", y_ref_hold, yh)
            del yc, yh
        del y_ref_cal, y_ref_hold, is_outlier
    else:
        y_ref_cal = np.empty((x_cal.shape[0], vocab), dtype=np.float32)
        y_ref_hold = np.empty((x_hold.shape[0], vocab), dtype=np.float32)
        row_norms = np.empty((vocab,), dtype=np.float32)
        for start in range(0, vocab, lm_chunk_rows):
            end = min(start + lm_chunk_rows, vocab)
            w_chunk = to_compute(lm_head_cpu[start:end], device)
            y_ref_cal[:, start:end] = x_cal @ w_chunk.T
            y_ref_hold[:, start:end] = x_hold @ w_chunk.T
            row_norms[start:end] = np.sum(w_chunk * w_chunk, axis=1)

        k_out = min(max(1, int(round(vocab * 0.01))), vocab)
        top_idx = np.argpartition(row_norms, -k_out)[-k_out:]
        is_outlier = np.zeros((vocab,), dtype=bool)
        is_outlier[top_idx] = True

        axis1_lm = {}
        for label, qtype, use_out in (
            ("Q8_0", "Q8_0", False),
            ("Q4_K", "Q4_K", False),
            ("Q4_K+outlier1pct", "Q4_K", True),
        ):
            yc = np.empty_like(y_ref_cal)
            yh = np.empty_like(y_ref_hold)
            for start in range(0, vocab, lm_chunk_rows):
                end = min(start + lm_chunk_rows, vocab)
                w_chunk = to_compute(lm_head_cpu[start:end], device)
                if use_out:
                    cmask = is_outlier[start:end]
                    wq_chunk = np.empty_like(w_chunk)
                    if np.any(cmask):
                        wq_chunk[cmask] = w_chunk[cmask].astype(np.float16).astype(np.float32)
                    if np.any(~cmask):
                        wq_chunk[~cmask] = quantize_dequantize(w_chunk[~cmask], qtype)
                else:
                    wq_chunk = quantize_dequantize(w_chunk, qtype)
                yc[:, start:end] = x_cal @ wq_chunk.T
                yh[:, start:end] = x_hold @ wq_chunk.T
            axis1_lm[label] = _eval_qa(y_ref_cal, yc, "non_routed", y_ref_hold, yh)

    return {"role": "emb_lm_head", "axis1_tok_emb": axis1_emb, "axis1": axis1_lm}, x_cal, x_hold


def evaluate_layer0_dense(
    tensors: Dict[str, Any],
    x_cal: Any,
    x_hold: Any,
    cfg: Dict[str, Any],
    device: Optional[str],
) -> Tuple[Dict[str, Any], Any, Any]:
    dim = cfg["hidden_size"]
    dense = cfg["first_dense_intermediate_size"]
    eps = cfg["rms_norm_eps"]

    attn_res, x_cal_mid, x_hold_mid = _eval_attention_axis1(tensors, "layers.0.", x_cal, x_hold, cfg, device)

    ffn_norm = to_compute(tensors["layers.0.ffn_norm.weight"], device)
    post_ffn_norm = to_compute(tensors["layers.0.post_ffn_norm.weight"], device)
    post_ffn_scale = to_compute(tensors["layers.0.post_ffn_residual.scale"], device)
    up = to_compute(orient_linear(tensors["layers.0.feed_forward.up.weight"], dim, dense), device)
    down = to_compute(orient_linear(tensors["layers.0.feed_forward.down.weight"], dense, dim), device)

    xc_in = rms_norm(x_cal_mid, ffn_norm, eps=eps)
    xh_in = rms_norm(x_hold_mid, ffn_norm, eps=eps)
    y_ref_cal, h_cal = dense_ffn_forward(xc_in, up, down, return_hidden=True)
    y_ref_hold = dense_ffn_forward(xh_in, up, down)
    sparsity = measure_relu2_sparsity(h_cal)

    axis1 = {}
    for label, qtype, use_out in (
        ("Q8_0", "Q8_0", False),
        ("Q4_K", "Q4_K", False),
        ("Q4_K+outlier1pct", "Q4_K", True),
    ):
        if use_out:
            up_q = quantize_with_outlier_split(up, qtype, outlier_frac=0.01).weight
            down_q = quantize_with_outlier_split(down, qtype, outlier_frac=0.01).weight
        else:
            up_q = quantize_dequantize(up, qtype)
            down_q = quantize_dequantize(down, qtype)
        yc, hc = dense_ffn_forward(xc_in, up_q, down_q, return_hidden=True)
        yh = dense_ffn_forward(xh_in, up_q, down_q)
        axis1[label] = _eval_qa(y_ref_cal, yc, "non_routed", y_ref_hold, yh, inter_orig=h_cal, inter_comp=hc)

    x_cal_out = x_cal_mid * post_ffn_scale + rms_norm(y_ref_cal, post_ffn_norm, eps=eps)
    x_hold_out = x_hold_mid * post_ffn_scale + rms_norm(y_ref_hold, post_ffn_norm, eps=eps)
    return (
        {"role": "layer0_dense", "relu2_sparsity": sparsity, "axis1_attention": attn_res, "axis1": axis1},
        x_cal_out,
        x_hold_out,
    )


def evaluate_moe_layer(
    tensors: Dict[str, Any],
    layer_idx: int,
    role: str,
    x_cal: Any,
    x_hold: Any,
    cfg: Dict[str, Any],
    device: Optional[str],
    iso_routed_bytes: int,
) -> Tuple[Dict[str, Any], Any, Any]:
    dim = cfg["hidden_size"]
    mid = cfg["moe_intermediate_size"]
    shared = cfg["shared_intermediate_size"]
    exp = cfg["num_experts"]
    top_k = cfg["num_experts_per_tok"]
    scale = cfg["moe_routed_scaling_factor"]
    eps = cfg["rms_norm_eps"]
    p = f"layers.{layer_idx}."

    attn_res, x_cal_mid, x_hold_mid = _eval_attention_axis1(tensors, p, x_cal, x_hold, cfg, device)

    ffn_norm = to_compute(tensors[p + "ffn_norm.weight"], device)
    post_ffn_norm = to_compute(tensors[p + "post_ffn_norm.weight"], device)
    post_ffn_scale = to_compute(tensors[p + "post_ffn_residual.scale"], device)

    xc_in = rms_norm(x_cal_mid, ffn_norm, eps=eps)
    xh_in = rms_norm(x_hold_mid, ffn_norm, eps=eps)

    # Keep 256-expert up_proj and down_proj on CPU BF16 (never move full 34 GB to GPU FP32 at once)
    up = orient_moe_experts(tensors[p + "feed_forward.up_proj"], exp, dim, mid)
    down = orient_moe_experts(tensors[p + "feed_forward.down_proj"], exp, mid, dim)
    gate = to_compute(orient_gate_kernel(tensors[p + "feed_forward.gate_kernel"], exp, dim), device)
    bias = to_compute(tensors[p + "feed_forward.router_bias"], device)
    exp_norm = to_compute(tensors[p + "feed_forward.expert_output_norm.scale"], device)
    s_up = to_compute(orient_linear(tensors[p + "feed_forward.shared_up_proj"], dim, shared), device)
    s_down = to_compute(orient_linear(tensors[p + "feed_forward.shared_down_proj"], shared, dim), device)
    s_norm = to_compute(tensors[p + "feed_forward.shared_expert_output_norm.scale"], device)

    # Evaluate shared expert in Axis 1
    s_ref_c = rms_norm(dense_ffn_forward(xc_in, s_up, s_down), s_norm, eps=eps)
    s_ref_h = rms_norm(dense_ffn_forward(xh_in, s_up, s_down), s_norm, eps=eps)
    axis1_shared = {}
    for label, qtype, use_out in (
        ("Q8_0", "Q8_0", False),
        ("Q4_K", "Q4_K", False),
        ("Q4_K+outlier1pct", "Q4_K", True),
    ):
        su_q = quantize_with_outlier_split(s_up, qtype, 0.01).weight if use_out else quantize_dequantize(s_up, qtype)
        sd_q = quantize_with_outlier_split(s_down, qtype, 0.01).weight if use_out else quantize_dequantize(s_down, qtype)
        sc_q = rms_norm(dense_ffn_forward(xc_in, su_q, sd_q), s_norm, eps=eps)
        sh_q = rms_norm(dense_ffn_forward(xh_in, su_q, sd_q), s_norm, eps=eps)
        axis1_shared[label] = _eval_qa(s_ref_c, sc_q, "non_routed", s_ref_h, sh_q)
        del su_q, sd_q, sc_q, sh_q

    y_ref_cal, stats_cal = moe_ffn_forward(
        xc_in, up, down, gate, bias, exp_norm, s_up, s_down, s_norm, top_k=top_k, scaling_factor=scale, rms_norm_eps=eps, collect_stats=True
    )
    y_ref_hold = moe_ffn_forward(
        xh_in, up, down, gate, bias, exp_norm, s_up, s_down, s_norm, top_k=top_k, scaling_factor=scale, rms_norm_eps=eps
    )
    sparsity = measure_relu2_sparsity(stats_cal["hidden_activations"])

    if torch is not None and isinstance(xc_in, torch.Tensor):
        imp_up = xc_in.square().mean(dim=0) + 1e-6
        h_act = stats_cal["hidden_activations"]
        imp_down = (h_act.square().mean(dim=0) + 1e-6) if h_act.numel() > 0 else None
    else:
        imp_up = np.mean(xc_in * xc_in, axis=0) + 1e-6
        h_act = stats_cal["hidden_activations"]
        imp_down = (np.mean(h_act * h_act, axis=0) + 1e-6) if h_act.size > 0 else None

    # Axis 1: down_proj quantization (streamed per active expert on GPU, zero 34 GB copy)
    axis1_down = {}
    for label, qtype, use_out in (
        ("Q8_0", "Q8_0", False),
        ("Q4_K", "Q4_K", False),
        ("Q4_K+outlier1pct", "Q4_K", True),
        ("Q2_K", "Q2_K", False),
        ("IQ2_XXS", "IQ2_XXS", False),
    ):
        out_frac = 0.01 if use_out else 0.0
        yc, sc = moe_ffn_forward(
            xc_in, up, down, gate, bias, exp_norm, s_up, s_down, s_norm,
            top_k=top_k, scaling_factor=scale, rms_norm_eps=eps, collect_stats=True,
            down_qtype=qtype, down_outlier_frac=out_frac, imp_down=imp_down,
        )
        yh = moe_ffn_forward(
            xh_in, up, down, gate, bias, exp_norm, s_up, s_down, s_norm,
            top_k=top_k, scaling_factor=scale, rms_norm_eps=eps,
            down_qtype=qtype, down_outlier_frac=out_frac, imp_down=imp_down,
        )
        axis1_down[label] = _eval_qa(
            y_ref_cal, yc, "moe", y_ref_hold, yh,
            router_orig=stats_cal["logits"], router_comp=sc["logits"],
            inter_orig=stats_cal["hidden_activations"], inter_comp=sc["hidden_activations"], top_k=top_k,
        )
        del yc, yh, sc

    # Axis 2: REAP, REAM, and strictly iso-byte SLBF (all streaming, zero 34 GB copies)
    keep_fracs = [224 / 256, 200 / 256] if role == "edge_moe" else [160 / 256, 128 / 256]
    axis2: List[Dict[str, Any]] = []
    for frac in keep_fracs:
        keep_k = max(top_k, int(round(exp * frac)))
        keep_k_256 = int(round(256 * frac))

        reap = compress_reap(
            xc_in, up, down, gate, bias, exp_norm, keep_k=keep_k, top_k=top_k, scaling_factor=scale, materialize=False
        )
        for down_qt in ("Q2_K", "IQ2_XXS"):
            yc = moe_ffn_forward(
                xc_in, up, down, reap["gate_kernel"], reap["router_bias"], reap["expert_output_norm"],
                s_up, s_down, s_norm, top_k=min(top_k, keep_k), scaling_factor=scale, rms_norm_eps=eps,
                up_qtype="IQ2_XXS", down_qtype=down_qt, imp_up=imp_up, imp_down=imp_down,
                expert_indices=reap["kept_indices"],
            )
            yh = moe_ffn_forward(
                xh_in, up, down, reap["gate_kernel"], reap["router_bias"], reap["expert_output_norm"],
                s_up, s_down, s_norm, top_k=min(top_k, keep_k), scaling_factor=scale, rms_norm_eps=eps,
                up_qtype="IQ2_XXS", down_qtype=down_qt, imp_up=imp_up, imp_down=imp_down,
                expert_indices=reap["kept_indices"],
            )
            qa_m = _eval_qa(y_ref_cal, yc, "moe", y_ref_hold, yh, top_k=top_k)
            axis2.append({
                "method": "REAP",
                "keep_k_256": keep_k_256,
                "up_qtype": "IQ2_XXS",
                "down_qtype": down_qt,
                **qa_m,
            })
            del yc, yh
        del reap

        ream = compress_ream(
            xc_in, up, down, gate, bias, exp_norm, keep_k=keep_k, top_k=top_k, scaling_factor=scale, materialize=False
        )
        for down_qt in ("Q2_K", "IQ2_XXS"):
            yc = eval_ream_moe_forward(
                xc_in, up, down, ream, s_up, s_down, s_norm,
                top_k=min(top_k, keep_k), scaling_factor=scale, rms_norm_eps=eps,
                up_qtype="IQ2_XXS", down_qtype=down_qt, imp_up=imp_up, imp_down=imp_down,
            )
            yh = eval_ream_moe_forward(
                xh_in, up, down, ream, s_up, s_down, s_norm,
                top_k=min(top_k, keep_k), scaling_factor=scale, rms_norm_eps=eps,
                up_qtype="IQ2_XXS", down_qtype=down_qt, imp_up=imp_up, imp_down=imp_down,
            )
            qa_m = _eval_qa(y_ref_cal, yc, "moe", y_ref_hold, yh, top_k=top_k)
            axis2.append({
                "method": "REAM",
                "keep_k_256": keep_k_256,
                "up_qtype": "IQ2_XXS",
                "down_qtype": down_qt,
                **qa_m,
            })
            del yc, yh
        del ream

    # Strictly iso-byte SLBF (~175 GB / 63 = ~2.78 GB/layer scaled to current tensor dims)
    for slbf_mode in ("up_only", "up_down"):
        for factor_qtype in ("BF16", "Q8_0", "Q4_K"):
            r_iso = slbf_rank_for_bytes(exp, dim, mid, iso_routed_bytes, mode=slbf_mode, factor_qtype=factor_qtype)
            slbf = compress_slbf(
                up, down, hidden_size=dim, rank_up=r_iso, rank_down=r_iso,
                mode=slbf_mode, factor_qtype=factor_qtype, device=device, materialize_recon=False,
            )
            yc = eval_slbf_moe_forward(
                xc_in, up, down, slbf, gate, bias, exp_norm,
                s_up, s_down, s_norm, top_k=top_k, scaling_factor=scale, rms_norm_eps=eps,
            )
            yh = eval_slbf_moe_forward(
                xh_in, up, down, slbf, gate, bias, exp_norm,
                s_up, s_down, s_norm, top_k=top_k, scaling_factor=scale, rms_norm_eps=eps,
            )
            qa_m = _eval_qa(y_ref_cal, yc, "moe", y_ref_hold, yh, top_k=top_k)
            axis2.append({
                "method": slbf["method"],
                "keep_k_256": 256,
                "up_qtype": f"lowrank-{factor_qtype}(r={r_iso})",
                "down_qtype": f"lowrank-{factor_qtype}(r={r_iso})" if slbf_mode == "up_down" else "BF16",
                "layer_routed_gb": round(slbf["nbytes_total"] / 1e9, 4),
                "ds4_runtime_note": slbf["ds4_runtime_note"],
                **qa_m,
            })
            del slbf, yc, yh

    x_cal_out = x_cal_mid * post_ffn_scale + rms_norm(y_ref_cal, post_ffn_norm, eps=eps)
    x_hold_out = x_hold_mid * post_ffn_scale + rms_norm(y_ref_hold, post_ffn_norm, eps=eps)
    return (
        {
            "role": role,
            "layer_idx": layer_idx,
            "relu2_sparsity": sparsity,
            "axis1_attention": attn_res,
            "axis1_shared": axis1_shared,
            "axis1_down": axis1_down,
            "axis2": axis2,
        },
        x_cal_out,
        x_hold_out,
    )


# ---------------------------------------------------------------------------
# 64-layer projection (GB decimal & GiB binary) & automated decision loop
# ---------------------------------------------------------------------------


def project_64_layer_sizes(
    full_cfg: Dict[str, Any],
    edge_k: int,
    central_k: int,
    up_qtype: str,
    down_qtype: str,
    non_routed_policy: str = "hybrid_q4k_q80",
    routed_bytes_override_per_layer: Optional[int] = None,
) -> Dict[str, float]:
    """Exact 64-layer GGUF size projection in both decimal GB (1e9) and binary GiB (2^30)."""
    dim = full_cfg["hidden_size"]
    vocab = full_cfg["vocab_size"]
    dense = full_cfg["first_dense_intermediate_size"]
    mid = full_cfg["moe_intermediate_size"]
    shared = full_cfg["shared_intermediate_size"]
    nq = full_cfg["num_attention_heads"]
    nkv = full_cfg["num_key_value_heads"]
    head = full_cfg["head_dim"]
    num_layers = full_cfg["num_hidden_layers"]

    if non_routed_policy == "all_q80":
        emb_qt, l0_qt, attn_qt, shared_qt = "Q8_0", "Q8_0", "Q8_0", "Q8_0"
    elif non_routed_policy == "hybrid_q4k_q80":
        emb_qt, l0_qt, attn_qt, shared_qt = "Q8_0", "Q8_0", "Q4_K", "Q4_K"
    else:
        emb_qt, l0_qt, attn_qt, shared_qt = "Q4_K", "Q4_K", "Q4_K", "Q4_K"

    total_bytes = 0
    total_bytes += quantized_nbytes((vocab, dim), emb_qt) * 2  # tok_embeddings + lm_head
    total_bytes += dim * 4

    qkv_rows = (nq + 2 * nkv) * head
    attn_bytes_per_layer = (
        quantized_nbytes((qkv_rows, dim), attn_qt)
        + quantized_nbytes((dim, nq * head), attn_qt)
        + dim * 4 * 6
        + head * 4 * 2
    )
    total_bytes += num_layers * attn_bytes_per_layer

    # Layer 0 dense FFN
    total_bytes += quantized_nbytes((dense, dim), l0_qt)
    total_bytes += quantized_nbytes((dim, dense), l0_qt)

    # Layers 1..63 MoE (8 edge layers: 1..4 & 60..63; 55 central layers: 5..59)
    for layer_idx in range(1, num_layers):
        is_edge = (1 <= layer_idx <= 4) or (60 <= layer_idx <= 63)
        k = edge_k if is_edge else central_k
        total_bytes += quantized_nbytes((shared, dim), shared_qt)
        total_bytes += quantized_nbytes((dim, shared), shared_qt)
        total_bytes += k * dim * 2
        total_bytes += k * 4
        total_bytes += k * dim * 4
        total_bytes += dim * 4
        if routed_bytes_override_per_layer is not None:
            total_bytes += routed_bytes_override_per_layer
        else:
            total_bytes += k * quantized_nbytes((mid, dim), up_qtype)
            total_bytes += k * quantized_nbytes((dim, mid), down_qtype)

    return {
        "total_bytes": total_bytes,
        "gb": round(total_bytes / 1e9, 2),
        "gib": round(total_bytes / (1024.0 ** 3), 2),
    }


def select_winning_recipe(
    shard_reports: List[Dict[str, Any]],
    full_cfg: Dict[str, Any],
    budget_gb: float = 195.0,
) -> Dict[str, Any]:
    edge_reports = [r for r in shard_reports if r.get("role") == "edge_moe"]
    central_reports = [r for r in shard_reports if r.get("role") == "central_moe"]

    def _best_for_zone(reports: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        if not reports:
            return []
        by_key: Dict[Tuple[str, int, str, str], List[Dict[str, Any]]] = {}
        for rep in reports:
            for item in rep["axis2"]:
                key = (item["method"], item["keep_k_256"], item["up_qtype"], item["down_qtype"])
                by_key.setdefault(key, []).append(item)
        agg = []
        for (method, k256, uqt, dqt), items in by_key.items():
            min_cos = min(min(x["cos_cal"], x["cos_holdout"]) for x in items)
            passes = all(x["passes_gate"] for x in items)
            agg.append({
                "method": method,
                "keep_k_256": k256,
                "up_qtype": uqt,
                "down_qtype": dqt,
                "min_cos": round(min_cos, 6),
                "passes_gate": passes,
            })
        return agg

    edge_cands = _best_for_zone(edge_reports)
    central_cands = _best_for_zone(central_reports)

    combinations = []
    for ec in edge_cands:
        for cc in central_cands:
            for nr_policy in ("hybrid_q4k_q80", "all_q80", "all_q4k"):
                if ec["method"].startswith("SLBF") or cc["method"].startswith("SLBF"):
                    sz = project_64_layer_sizes(
                        full_cfg, 256, 256, "BF16", "BF16",
                        non_routed_policy=nr_policy,
                        routed_bytes_override_per_layer=TARGET_ROUTED_BYTES_63_LAYERS // 63,
                    )
                else:
                    sz = project_64_layer_sizes(
                        full_cfg, ec["keep_k_256"], cc["keep_k_256"],
                        cc["up_qtype"], cc["down_qtype"], non_routed_policy=nr_policy,
                    )
                combinations.append({
                    "edge": ec,
                    "central": cc,
                    "non_routed_policy": nr_policy,
                    "projected_gb": sz["gb"],
                    "projected_gib": sz["gib"],
                    "passes_gates": ec["passes_gate"] and cc["passes_gate"],
                    "fits_budget": sz["gb"] <= budget_gb,
                })

    passing_in_budget = [c for c in combinations if c["passes_gates"] and c["fits_budget"]]
    passing_any = [c for c in combinations if c["passes_gates"]]

    if passing_in_budget:
        winner = min(passing_in_budget, key=lambda c: c["projected_gb"])
        status = "PASS_WITHIN_BUDGET"
    elif passing_any:
        winner = min(passing_any, key=lambda c: c["projected_gb"])
        status = "CERTIFIED_MIN_PASSING_GB_EXCEEDS_BUDGET"
    elif combinations:
        winner = max(combinations, key=lambda c: min(c["edge"]["min_cos"], c["central"]["min_cos"]))
        status = "NO_CANDIDATE_PASSED_GATES"
    else:
        winner = None
        status = "NO_MOE_DATA"

    return {
        "status": status,
        "budget_gb": budget_gb,
        "edge_layers": EDGE_LAYER_COUNT,
        "central_layers": CENTRAL_LAYER_COUNT,
        "winner": winner,
        "all_combinations_count": len(combinations),
        "passing_in_budget_count": len(passing_in_budget),
    }


def write_summary_md(report: Dict[str, Any], out_path: Path) -> None:
    dec = report["decision"]
    lines = [
        "# Ergo-55B FASE 2 Compression Tournament Summary",
        "",
        f"- **Mode**: `{report['mode']}` (device: `{report['device']}`)",
        f"- **Budget**: `{dec['budget_gb']} GB` (decimal) | Edge layers: `{dec['edge_layers']}` (L1..4, L60..63), Central layers: `{dec['central_layers']}` (L5..59)",
        f"- **Decision Status**: `{dec['status']}`",
        f"- **Estimated 65-shard streaming time**: `{report['estimated_65_shard_minutes']:.1f} min`",
        "",
        "## Winning Recipe",
        "",
    ]
    winner = dec.get("winner")
    if winner:
        lines.extend([
            f"- **Projected 64-layer size**: `{winner['projected_gb']} GB` (`{winner['projected_gib']} GiB`) | non-routed=`{winner['non_routed_policy']}` | fits_budget=`{winner['fits_budget']}` | passes_gates=`{winner['passes_gates']}`",
            f"- **Edge zone**: `{winner['edge']['method']}` keep `{winner['edge']['keep_k_256']}/256`, up=`{winner['edge']['up_qtype']}`, down=`{winner['edge']['down_qtype']}`, min_cos=`{winner['edge']['min_cos']}`",
            f"- **Central zone**: `{winner['central']['method']}` keep `{winner['central']['keep_k_256']}/256`, up=`{winner['central']['up_qtype']}`, down=`{winner['central']['down_qtype']}`, min_cos=`{winner['central']['min_cos']}`",
        ])
    else:
        lines.append("- No winning recipe available.")

    lines.extend(["", "## Representative Shards", ""])
    for sr in report["shards"]:
        lines.append(f"### `{sr['shard']}` (`{sr['role']}`)")
        if "relu2_sparsity" in sr:
            sp = sr["relu2_sparsity"]
            lines.append(
                f"- ReLU^2 sparsity: zero={sp['frac_zero']:.3f}, <1e-4={sp['frac_lt_1e4']:.3f}, "
                f"<1e-2={sp['frac_lt_1e2']:.3f}, block32={sp['block_sparsity_32']:.3f}, "
                f"est_speedup={sp['estimated_zero_skip_speedup_block32']:.2f}x"
            )
        if "axis2" in sr:
            for item in sr["axis2"][:4]:
                lines.append(
                    f"  - `{item['method']}` k={item['keep_k_256']} down={item['down_qtype']}: "
                    f"cos_cal={item['cos_cal']}, cos_hold={item['cos_holdout']}, sqnr={item['sqnr_db']}dB, gate={item['passes_gate']}"
                )
        lines.append("")
    out_path.write_text("\n".join(lines), encoding="utf-8")


# ---------------------------------------------------------------------------
# Main runner
# ---------------------------------------------------------------------------


def run_tournament(args: argparse.Namespace) -> Dict[str, Any]:
    full_cfg = json.loads(Path(args.config).read_text(encoding="utf-8"))
    eval_cfg = full_cfg if args.mode == "real" else make_synthetic_config(full_cfg)
    device = get_compute_device()

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    cache_dir = Path(args.cache_dir)

    tok_path: Optional[str] = None
    if args.mode == "real":
        tok_dest = cache_dir / "tokenizer.json"
        if not tok_dest.exists():
            download_hf_file("tokenizer.json", tok_dest)
        tok_path = str(tok_dest)

    n_cal_tok = getattr(args, "n_cal_tokens", None)
    n_hold_tok = getattr(args, "n_holdout_tokens", None)
    if n_cal_tok is None:
        n_cal_tok = 32 if args.mode == "synthetic" else 256
    if n_hold_tok is None:
        n_hold_tok = 16 if args.mode == "synthetic" else 64

    seq_len = 64 if args.mode == "synthetic" else 128
    n_cal_batches = max(1, (n_cal_tok + seq_len - 1) // seq_len)
    n_hold_batches = max(1, (n_hold_tok + seq_len - 1) // seq_len)

    batches = build_token_batches(
        tokenizer_json_path=tok_path,
        seq_len=seq_len,
        n_cal=n_cal_batches,
        n_holdout=n_hold_batches,
    )
    cal_ids = batches["calibration"].reshape(-1)[:n_cal_tok]
    hold_ids = batches["holdout"].reshape(-1)[:n_hold_tok]

    # Scale iso-routed budget proportionally in synthetic mode
    full_routed_bf16 = full_cfg["num_experts"] * full_cfg["hidden_size"] * full_cfg["moe_intermediate_size"] * 2 * 2
    cur_routed_bf16 = eval_cfg["num_experts"] * eval_cfg["hidden_size"] * eval_cfg["moe_intermediate_size"] * 2 * 2
    per_layer_target = TARGET_ROUTED_BYTES_63_LAYERS // 63
    iso_routed_bytes = max(4096, int(round(per_layer_target * (cur_routed_bf16 / float(full_routed_bf16)))))

    shard_reports: List[Dict[str, Any]] = []
    t_start = time.monotonic()
    x_cal: Any = None
    x_hold: Any = None
    l1_rms_cal: Optional[float] = None
    l1_rms_hold: Optional[float] = None

    for shard_idx, (shard_name, role, layer_idx) in enumerate(REPRESENTATIVE_SHARDS, start=1):
        t0 = time.monotonic()
        shard_path: Optional[Path] = None
        tensors: Optional[Dict[str, Any]] = None
        if torch is not None and torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()
        try:
            if args.mode == "real":
                shard_path = cache_dir / shard_name
                download_hf_file(shard_name, shard_path)
                tensors = load_safetensors_dict(shard_path, prefer_torch_bf16=True)
            else:
                tensors = build_synthetic_shard(role, layer_idx, eval_cfg)

            if role == "emb_lm_head":
                res, x_cal, x_hold = evaluate_emb_lm_head(tensors, cal_ids, hold_ids, eval_cfg, device)
            elif role == "layer0_dense":
                res, x_cal, x_hold = evaluate_layer0_dense(tensors, x_cal, x_hold, eval_cfg, device)
            else:
                assert layer_idx is not None
                if l1_rms_cal is None:
                    l1_rms_cal = _tensor_rms(x_cal)
                    l1_rms_hold = _tensor_rms(x_hold)
                else:
                    x_cal = _match_rms(x_cal, l1_rms_cal)
                    x_hold = _match_rms(x_hold, l1_rms_hold)
                res, x_cal, x_hold = evaluate_moe_layer(
                    tensors, layer_idx, role, x_cal, x_hold, eval_cfg, device, iso_routed_bytes
                )
            res["shard"] = shard_name
            res["elapsed_s"] = round(time.monotonic() - t0, 3)
            shard_reports.append(res)
            peak_vram_gb = (
                round(torch.cuda.max_memory_allocated() / 1e9, 2)
                if (torch is not None and torch.cuda.is_available())
                else 0.0
            )
            free_disk_gb = round(shutil.disk_usage("/tmp").free / 1e9, 2)
            print(
                f"[SHARD {shard_idx}/{len(REPRESENTATIVE_SHARDS)}] {shard_name} ({role}) "
                f"elapsed={res['elapsed_s']:.1f}s peak_vram_gb={peak_vram_gb:.2f} free_disk_gb={free_disk_gb:.2f}",
                flush=True,
            )
        finally:
            del tensors
            cleanup_memory()
            if args.mode == "real" and shard_path is not None and shard_path.exists():
                shard_path.unlink()
                log_tmp_disk_usage(prefix=f"[cleanup {shard_name}]")

    elapsed_total = time.monotonic() - t_start
    per_shard_s = elapsed_total / max(len(shard_reports), 1)
    est_65_min = (per_shard_s * 65.0) / 60.0

    decision = select_winning_recipe(shard_reports, full_cfg, budget_gb=args.budget_gb)
    report = {
        "mode": args.mode,
        "device": device or "numpy-cpu",
        "tokenizer_backend": batches["tokenizer_backend"],
        "config_path": str(args.config),
        "shards": shard_reports,
        "decision": decision,
        "elapsed_s": round(elapsed_total, 3),
        "estimated_65_shard_minutes": round(est_65_min, 2),
    }

    (out_dir / "results.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    write_summary_md(report, out_dir / "summary.md")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Ergo-55B FASE 2 Compression Tournament")
    parser.add_argument("--mode", choices=("synthetic", "real"), default="synthetic")
    parser.add_argument("--config", default="/tmp/ergo-compact-lab/audit/config.json")
    parser.add_argument("--output-dir", default="/tmp/ergo-compact-lab/tournament")
    parser.add_argument("--cache-dir", default="/tmp/ergo-shard-cache")
    parser.add_argument("--budget-gb", type=float, default=195.0)
    parser.add_argument("--n-cal-tokens", type=int, default=None)
    parser.add_argument("--n-holdout-tokens", type=int, default=None)
    args = parser.parse_args()
    report = run_tournament(args)
    print(json.dumps(report["decision"], indent=2))


if __name__ == "__main__":
    main()
