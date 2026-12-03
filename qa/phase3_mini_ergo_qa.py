#!/usr/bin/env python3
"""Phase 3 Mini-Ergo QA: GGUF fixture generator, pure-NumPy oracle, and C-harness runner.

Generates:
  Pair A (Parity, 4L):
    - parity_baseline_bf16.gguf  (F32 emb, BF16 non-routed, legacy no layer_expert_counts)
    - parity_q8_nonrouted.gguf   (Q8_0 emb/attn/output/L0, Q4_K shared, identical FP32 src)
  Fixture B (Candidate G Compact, 6L, non-uniform experts + SWA/global):
    - candidate_g_compact.gguf   (L0 dense Q8_0; L1,L5=16 IQ2/Q2; L2..4=10 IQ2/IQ2)
    - candidate_g_expected_logits.f32  (pure-NumPy dequantized GGUF oracle)
    - candidate_g_ids.json
  Pair C (Benchmark Prima vs Dopo, 8L):
    - bench_prima_8l.gguf        (112 expert slots, F32 emb, BF16 non-routed)
    - bench_dopo_8l.gguf         (82 expert slots, Q8_0/Q4_K/IQ2_XXS/Q2_K)
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import re
import struct
import subprocess
import sys
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

_LAB_ROOT = Path(__file__).resolve().parent.parent
if str(_LAB_ROOT) not in sys.path:
    sys.path.insert(0, str(_LAB_ROOT))

from assembler.build_compact_gguf import (  # noqa: E402
    ALIGNMENT,
    QTYPE_BF16,
    QTYPE_F16,
    QTYPE_F32,
    QTYPE_IDS,
    QTYPE_IQ2_XXS,
    QTYPE_Q2_K,
    QTYPE_Q4_K,
    QTYPE_Q8_0,
    LayerSpec,
    QuantsEncoder,
    Recipe,
    TensorPlan,
    align,
    build_gguf_header,
    build_layout,
    build_metadata_records,
    parse_gguf_file,
)

# ---------------------------------------------------------------------------
# IQ2_XXS Lookup Tables (matching gguf-tools/quants.c & tournament/c_fast_quants.c)
# ---------------------------------------------------------------------------

_KSIGNS_IQ2XS = np.array(
    [
        0, 129, 130, 3, 132, 5, 6, 135, 136, 9, 10, 139, 12, 141, 142, 15,
        144, 17, 18, 147, 20, 149, 150, 23, 24, 153, 154, 27, 156, 29, 30, 159,
        160, 33, 34, 163, 36, 165, 166, 39, 40, 169, 170, 43, 172, 45, 46, 175,
        48, 177, 178, 51, 180, 53, 54, 183, 184, 57, 58, 187, 60, 189, 190, 63,
        192, 65, 66, 195, 68, 197, 198, 71, 72, 201, 202, 75, 204, 77, 78, 207,
        80, 209, 210, 83, 212, 85, 86, 215, 216, 89, 90, 219, 92, 221, 222, 95,
        96, 225, 226, 99, 228, 101, 102, 231, 232, 105, 106, 235, 108, 237, 238, 111,
        240, 113, 114, 243, 116, 245, 246, 119, 120, 249, 250, 123, 252, 125, 126, 255,
    ],
    dtype=np.uint8,
)

_IQ2XXS_GRID = np.array(
    [
        0x0808080808080808, 0x080808080808082B, 0x0808080808081919, 0x0808080808082B08,
        0x0808080808082B2B, 0x0808080808190819, 0x0808080808191908, 0x08080808082B0808,
        0x08080808082B082B, 0x08080808082B2B08, 0x08080808082B2B2B, 0x0808080819080819,
        0x0808080819081908, 0x0808080819190808, 0x0808080819192B08, 0x08080808192B0819,
        0x08080808192B1908, 0x080808082B080808, 0x080808082B08082B, 0x080808082B082B2B,
        0x080808082B2B082B, 0x0808081908080819, 0x0808081908081908, 0x0808081908190808,
        0x0808081908191919, 0x0808081919080808, 0x080808192B081908, 0x080808192B192B08,
        0x0808082B08080808, 0x0808082B0808082B, 0x0808082B082B082B, 0x0808082B2B08082B,
        0x0808190808080819, 0x0808190808081908, 0x0808190808190808, 0x08081908082B0819,
        0x08081908082B1908, 0x0808190819080808, 0x080819081908082B, 0x0808190819082B08,
        0x08081908192B0808, 0x080819082B080819, 0x080819082B081908, 0x080819082B190808,
        0x080819082B2B1908, 0x0808191908080808, 0x080819190808082B, 0x0808191908082B08,
        0x08081919082B0808, 0x080819191908192B, 0x08081919192B2B19, 0x080819192B080808,
        0x080819192B190819, 0x0808192B08082B19, 0x0808192B08190808, 0x0808192B19080808,
        0x0808192B2B081908, 0x0808192B2B2B1908, 0x08082B0808080808, 0x08082B0808081919,
        0x08082B0808082B08, 0x08082B0808191908, 0x08082B08082B2B08, 0x08082B0819080819,
        0x08082B0819081908, 0x08082B0819190808, 0x08082B081919082B, 0x08082B082B082B08,
        0x08082B1908081908, 0x08082B1919080808, 0x08082B2B0808082B, 0x08082B2B08191908,
        0x0819080808080819, 0x0819080808081908, 0x0819080808190808, 0x08190808082B0819,
        0x0819080819080808, 0x08190808192B0808, 0x081908082B081908, 0x081908082B190808,
        0x081908082B191919, 0x0819081908080808, 0x0819081908082B08, 0x08190819082B0808,
        0x0819081919190808, 0x0819081919192B2B, 0x081908192B080808, 0x0819082B082B1908,
        0x0819082B19081919, 0x0819190808080808, 0x0819190808082B08, 0x08191908082B0808,
        0x08191908082B1919, 0x0819190819082B19, 0x081919082B080808, 0x0819191908192B08,
        0x08191919192B082B, 0x0819192B08080808, 0x0819192B0819192B, 0x08192B0808080819,
        0x08192B0808081908, 0x08192B0808190808, 0x08192B0819080808, 0x08192B082B080819,
        0x08192B1908080808, 0x08192B1908081919, 0x08192B192B2B0808, 0x08192B2B19190819,
        0x082B080808080808, 0x082B08080808082B, 0x082B080808082B2B, 0x082B080819081908,
        0x082B0808192B0819, 0x082B08082B080808, 0x082B08082B08082B, 0x082B0819082B2B19,
        0x082B081919082B08, 0x082B082B08080808, 0x082B082B0808082B, 0x082B190808080819,
        0x082B190808081908, 0x082B190808190808, 0x082B190819080808, 0x082B19081919192B,
        0x082B191908080808, 0x082B191919080819, 0x082B1919192B1908, 0x082B192B2B190808,
        0x082B2B0808082B08, 0x082B2B08082B0808, 0x082B2B082B191908, 0x082B2B2B19081908,
        0x1908080808080819, 0x1908080808081908, 0x1908080808190808, 0x1908080808192B08,
        0x19080808082B0819, 0x19080808082B1908, 0x1908080819080808, 0x1908080819082B08,
        0x190808081919192B, 0x19080808192B0808, 0x190808082B080819, 0x190808082B081908,
        0x190808082B190808, 0x1908081908080808, 0x19080819082B0808, 0x19080819192B0819,
        0x190808192B080808, 0x190808192B081919, 0x1908082B08080819, 0x1908082B08190808,
        0x1908082B19082B08, 0x1908082B1919192B, 0x1908082B192B2B08, 0x1908190808080808,
        0x1908190808082B08, 0x19081908082B0808, 0x190819082B080808, 0x190819082B192B19,
        0x190819190819082B, 0x19081919082B1908, 0x1908192B08080808, 0x19082B0808080819,
        0x19082B0808081908, 0x19082B0808190808, 0x19082B0819080808, 0x19082B0819081919,
        0x19082B1908080808, 0x19082B1919192B08, 0x19082B19192B0819, 0x19082B192B08082B,
        0x19082B2B19081919, 0x19082B2B2B190808, 0x1919080808080808, 0x1919080808082B08,
        0x1919080808190819, 0x1919080808192B19, 0x19190808082B0808, 0x191908082B080808,
        0x191908082B082B08, 0x1919081908081908, 0x191908191908082B, 0x191908192B2B1908,
        0x1919082B2B190819, 0x191919082B190808, 0x191919082B19082B, 0x1919191908082B2B,
        0x1919192B08080819, 0x1919192B19191908, 0x19192B0808080808, 0x19192B0808190819,
        0x19192B0808192B19, 0x19192B08192B1908, 0x19192B1919080808, 0x19192B2B08082B08,
        0x192B080808081908, 0x192B080808190808, 0x192B080819080808, 0x192B0808192B2B08,
        0x192B081908080808, 0x192B081919191919, 0x192B082B08192B08, 0x192B082B192B0808,
        0x192B190808080808, 0x192B190808081919, 0x192B191908190808, 0x192B19190819082B,
        0x192B19192B081908, 0x192B2B081908082B, 0x2B08080808080808, 0x2B0808080808082B,
        0x2B08080808082B2B, 0x2B08080819080819, 0x2B0808082B08082B, 0x2B08081908081908,
        0x2B08081908192B08, 0x2B08081919080808, 0x2B08082B08190819, 0x2B08190808080819,
        0x2B08190808081908, 0x2B08190808190808, 0x2B08190808191919, 0x2B08190819080808,
        0x2B081908192B0808, 0x2B08191908080808, 0x2B0819191908192B, 0x2B0819192B191908,
        0x2B08192B08082B19, 0x2B08192B19080808, 0x2B08192B192B0808, 0x2B082B080808082B,
        0x2B082B1908081908, 0x2B082B2B08190819, 0x2B19080808081908, 0x2B19080808190808,
        0x2B190808082B1908, 0x2B19080819080808, 0x2B1908082B2B0819, 0x2B1908190819192B,
        0x2B1908192B080808, 0x2B19082B19081919, 0x2B19190808080808, 0x2B191908082B082B,
        0x2B19190819081908, 0x2B19191919190819, 0x2B192B082B080819, 0x2B192B19082B0808,
        0x2B2B08080808082B, 0x2B2B080819190808, 0x2B2B08082B081919, 0x2B2B081908082B19,
        0x2B2B082B08080808, 0x2B2B190808192B08, 0x2B2B2B0819190808, 0x2B2B2B1908081908,
    ],
    dtype=np.uint64,
)

# ---------------------------------------------------------------------------
# Pure-NumPy GGUF Dequantizers
# ---------------------------------------------------------------------------


def dequantize_raw(raw: bytes, qtype: int, shape_gguf: Tuple[int, ...]) -> np.ndarray:
    """Dequantize GGUF tensor bytes into a float32 NumPy array in row-major [..., dim0] order."""
    np_shape = tuple(reversed(shape_gguf))
    ncols = int(shape_gguf[0])
    nrows = int(np.prod(np_shape[:-1])) if len(np_shape) > 1 else 1

    if qtype == QTYPE_F32:
        return np.frombuffer(raw, dtype="<f4").reshape(np_shape).copy()

    if qtype == QTYPE_BF16:
        u16 = np.frombuffer(raw, dtype="<u2").astype(np.uint32)
        return (u16 << 16).view(np.float32).reshape(np_shape).copy()

    if qtype == QTYPE_F16:
        return np.frombuffer(raw, dtype="<f2").astype(np.float32).reshape(np_shape).copy()

    if qtype == QTYPE_Q8_0:
        nblocks = (nrows * ncols) // 32
        arr = np.frombuffer(raw, dtype=np.uint8).reshape(nblocks, 34)
        d = arr[:, :2].copy().view("<f2").astype(np.float32)  # [nblocks, 1]
        qs = arr[:, 2:].view(np.int8).astype(np.float32)      # [nblocks, 32]
        return (d * qs).reshape(np_shape)

    if qtype == QTYPE_Q4_K:
        nblocks = (nrows * ncols) // 256
        arr = np.frombuffer(raw, dtype=np.uint8).reshape(nblocks, 144)
        d = arr[:, 0:2].copy().view("<f2").astype(np.float32)[:, 0]
        dmin = arr[:, 2:4].copy().view("<f2").astype(np.float32)[:, 0]
        sc = arr[:, 4:16]
        qs = arr[:, 16:144].reshape(nblocks, 4, 32)
        out = np.empty((nblocks, 256), dtype=np.float32)
        for j_idx in range(4):
            is0 = 2 * j_idx
            is1 = 2 * j_idx + 1
            if is0 < 4:
                sc0 = sc[:, is0] & 63
                m0 = sc[:, is0 + 4] & 63
            else:
                sc0 = (sc[:, is0 + 4] & 0xF) | ((sc[:, is0 - 4] >> 6) << 4)
                m0 = (sc[:, is0 + 4] >> 4) | ((sc[:, is0] >> 6) << 4)
            if is1 < 4:
                sc1 = sc[:, is1] & 63
                m1 = sc[:, is1 + 4] & 63
            else:
                sc1 = (sc[:, is1 + 4] & 0xF) | ((sc[:, is1 - 4] >> 6) << 4)
                m1 = (sc[:, is1 + 4] >> 4) | ((sc[:, is1] >> 6) << 4)
            d0 = (d * sc0)[:, None]
            dm0 = (dmin * m0)[:, None]
            d1 = (d * sc1)[:, None]
            dm1 = (dmin * m1)[:, None]
            q_slice = qs[:, j_idx, :]
            base = j_idx * 64
            out[:, base : base + 32] = d0 * (q_slice & 0xF).astype(np.float32) - dm0
            out[:, base + 32 : base + 64] = d1 * (q_slice >> 4).astype(np.float32) - dm1
        return out.reshape(np_shape)

    if qtype == QTYPE_Q2_K:
        nblocks = (nrows * ncols) // 256
        arr = np.frombuffer(raw, dtype=np.uint8).reshape(nblocks, 84)
        sc = arr[:, 0:16]
        qs = arr[:, 16:80]
        d = arr[:, 80:82].copy().view("<f2").astype(np.float32)[:, 0]
        dmin = arr[:, 82:84].copy().view("<f2").astype(np.float32)[:, 0]
        out = np.empty((nblocks, 256), dtype=np.float32)
        is_idx = 0
        out_off = 0
        for n in range(0, 256, 128):
            q = qs[:, n // 4 : n // 4 + 32]
            for shift in (0, 2, 4, 6):
                sc0 = sc[:, is_idx]
                is_idx += 1
                dl0 = (d * (sc0 & 0xF).astype(np.float32))[:, None]
                ml0 = (dmin * (sc0 >> 4).astype(np.float32))[:, None]
                out[:, out_off : out_off + 16] = dl0 * ((q[:, :16] >> shift) & 3).astype(np.float32) - ml0
                out_off += 16

                sc1 = sc[:, is_idx]
                is_idx += 1
                dl1 = (d * (sc1 & 0xF).astype(np.float32))[:, None]
                ml1 = (dmin * (sc1 >> 4).astype(np.float32))[:, None]
                out[:, out_off : out_off + 16] = dl1 * ((q[:, 16:32] >> shift) & 3).astype(np.float32) - ml1
                out_off += 16
        return out.reshape(np_shape)

    if qtype == QTYPE_IQ2_XXS:
        nblocks = (nrows * ncols) // 256
        arr = np.frombuffer(raw, dtype=np.uint8).reshape(nblocks, 66)
        d = arr[:, 0:2].copy().view("<f2").astype(np.float32)[:, 0]  # [nblocks]
        qs_u32 = arr[:, 2:66].copy().view("<u4").reshape(nblocks, 8, 2)
        aux0 = qs_u32[:, :, 0]  # [nblocks, 8]
        aux1 = qs_u32[:, :, 1]  # [nblocks, 8]
        db = d[:, None] * (0.5 + (aux1 >> 28).astype(np.float32)) * 0.25  # [nblocks, 8]
        out = np.empty((nblocks, 8, 4, 8), dtype=np.float32)
        for k in range(4):
            grid_idx = (aux0 >> (8 * k)) & 0xFF
            grid_val = _IQ2XXS_GRID[grid_idx]  # [nblocks, 8] uint64
            signs = _KSIGNS_IQ2XS[(aux1 >> (7 * k)) & 127]  # [nblocks, 8] uint8
            for j in range(8):
                mag = ((grid_val >> (8 * j)) & 0xFF).astype(np.float32) * db
                neg = (signs & (1 << j)) != 0
                out[:, :, k, j] = np.where(neg, -mag, mag)
        return out.reshape(np_shape)

    raise ValueError(f"Unsupported qtype for dequantization: {qtype}")


# ---------------------------------------------------------------------------
# Pure-NumPy Ergo Forward Pass (exact match to metal/ergo.metal & ds4_ergo_graph.inc)
# ---------------------------------------------------------------------------


def _bf16(x: np.ndarray) -> np.ndarray:
    arr = np.ascontiguousarray(x, dtype=np.float32)
    bits = arr.view(np.uint32)
    rounded = (bits + np.uint32(0x7FFF) + ((bits >> 16) & 1)) & np.uint32(0xFFFF0000)
    return rounded.view(np.float32)


def _rms_norm(
    x: np.ndarray,
    w: np.ndarray,
    eps: float,
    bf16_in: bool = True,
    bf16_out: bool = True,
) -> np.ndarray:
    a = _bf16(x) if bf16_in else x.astype(np.float32, copy=False)
    inv = 1.0 / np.sqrt(np.mean(a * a, axis=-1, keepdims=True) + eps)
    norm = a * inv * w
    return _bf16(norm) if bf16_out else norm


def _relu2_bf16(x: np.ndarray) -> np.ndarray:
    a = np.maximum(_bf16(x), 0.0)
    return _bf16(a * a)


def _sigmoid(x: np.ndarray) -> np.ndarray:
    x_clip = np.clip(x.astype(np.float64), -80.0, 80.0)
    return (1.0 / (1.0 + np.exp(-x_clip))).astype(np.float32)


def _ergo_mix(state: np.ndarray, branch: np.ndarray, w_norm: np.ndarray, g: np.ndarray, eps: float) -> np.ndarray:
    norm = _rms_norm(branch, w_norm, eps, bf16_in=True, bf16_out=False)
    g64 = g.astype(np.float64)
    b_sig = 1.0 / (1.0 + np.exp(-g64))
    res_scale = np.sqrt((1.0 + b_sig) / (1.0 + np.exp(g64)))
    return (norm * b_sig.astype(np.float32) + state * res_scale.astype(np.float32)).astype(np.float32)


def run_numpy_gguf_oracle(gguf_path: Path, token_ids: Sequence[int]) -> np.ndarray:
    """Load GGUF directly from disk, dequantize all tensors, and compute [n_tokens, vocab] logits."""
    meta = parse_gguf_file(gguf_path)
    kv = meta["kv"]
    data_offset = int(meta["data_offset"])

    tensors: Dict[str, np.ndarray] = {}
    with open(gguf_path, "rb") as fp:
        for td in meta["tensors"]:
            fp.seek(data_offset + int(td["offset"]))
            raw = fp.read(int(td["nbytes"]))
            tensors[td["name"]] = dequantize_raw(raw, int(td["qtype"]), tuple(td["shape"]))

    n_layers = int(kv["ergo.block_count"])
    n_dense = int(kv["ergo.leading_dense_block_count"])
    n_head = int(kv["ergo.attention.head_count"])
    n_kv = int(kv["ergo.attention.head_count_kv"])
    hd = int(kv["ergo.attention.key_length"])
    swa = int(kv["ergo.attention.sliding_window"])
    global_period = int(kv["ergo.attention.global_period"])
    theta = float(kv["ergo.rope.freq_base"])
    eps = float(kv["ergo.attention.layer_norm_rms_epsilon"])
    top_k = int(kv["ergo.expert_used_count"])
    expert_scale = float(kv["ergo.expert_weights_scale"])
    vocab = int(tensors["token_embd.weight"].shape[0])

    n_tok = len(token_ids)
    state = tensors["token_embd.weight"][list(token_ids)].copy()  # [n_tok, dim]

    # Precompute RoPE cos/sin for positions 0..n_tok-1
    inv_freq = 1.0 / (theta ** (np.arange(0, hd, 2, dtype=np.float64) / hd))
    pos_idx = np.arange(n_tok, dtype=np.float64)[:, None]
    phases = pos_idx * inv_freq[None, :]
    rope_cos = np.cos(phases).astype(np.float32)  # [n_tok, hd//2]
    rope_sin = np.sin(phases).astype(np.float32)

    gqa_group = n_head // n_kv

    for il in range(n_layers):
        pfx = f"blk.{il}"
        window = swa if ((il + 1) % global_period != 0) else 0

        norm = _rms_norm(state, tensors[f"{pfx}.attn_norm.weight"], eps, bf16_in=False, bf16_out=True)
        qkv = norm @ tensors[f"{pfx}.attn_qkv.weight"].T  # [n_tok, (n_head + 2*n_kv)*hd]

        q_raw = qkv[:, : n_head * hd].reshape(n_tok, n_head, hd)
        k_raw = qkv[:, n_head * hd : (n_head + n_kv) * hd].reshape(n_tok, n_kv, hd)
        v_raw = qkv[:, (n_head + n_kv) * hd :].reshape(n_tok, n_kv, hd)

        q_n = _rms_norm(q_raw, tensors[f"{pfx}.attn_q_norm.weight"], eps, bf16_in=True, bf16_out=True)
        k_n = _rms_norm(k_raw, tensors[f"{pfx}.attn_k_norm.weight"], eps, bf16_in=True, bf16_out=True)
        v_bf = _bf16(v_raw)

        if window != 0:
            q_even, q_odd = q_n[..., 0::2], q_n[..., 1::2]
            k_even, k_odd = k_n[..., 0::2], k_n[..., 1::2]
            c_q, s_q = rope_cos[:, None, :], rope_sin[:, None, :]
            q_rot = np.empty_like(q_n)
            q_rot[..., 0::2] = _bf16(q_even * c_q - q_odd * s_q)
            q_rot[..., 1::2] = _bf16(q_odd * c_q + q_even * s_q)
            k_rot = np.empty_like(k_n)
            k_rot[..., 0::2] = _bf16(k_even * c_q - k_odd * s_q)
            k_rot[..., 1::2] = _bf16(k_odd * c_q + k_even * s_q)
            q_n, k_n = q_rot, k_rot

        attn_out = np.empty((n_tok, n_head, hd), dtype=np.float32)
        scale_attn = np.float32(1.0 / np.sqrt(float(hd)))
        for t in range(n_tok):
            first = max(0, t + 1 - window) if window > 0 else 0
            for h in range(n_head):
                kh = h // gqa_group
                scores = (k_n[first : t + 1, kh, :] @ q_n[t, h, :]) * scale_attn
                scores = scores - np.max(scores)
                w_att = np.exp(scores)
                w_att = w_att / np.sum(w_att)
                attn_out[t, h, :] = _bf16(w_att @ v_bf[first : t + 1, kh, :])

        branch = attn_out.reshape(n_tok, n_head * hd) @ tensors[f"{pfx}.attn_output.weight"].T
        state = _ergo_mix(
            state,
            branch,
            tensors[f"{pfx}.post_attn_norm.weight"],
            tensors[f"{pfx}.attn_residual.weight"],
            eps,
        )

        norm = _rms_norm(state, tensors[f"{pfx}.ffn_norm.weight"], eps, bf16_in=False, bf16_out=True)
        if il < n_dense:
            mid = _relu2_bf16(norm @ tensors[f"{pfx}.ffn_up.weight"].T)
            branch = mid @ tensors[f"{pfx}.ffn_down.weight"].T
        else:
            scores = _sigmoid(norm @ tensors[f"{pfx}.ffn_gate_inp.weight"].T)
            bias = tensors[f"{pfx}.exp_probs_b.weight"]
            biased = scores + bias[None, :]

            sh_mid = _relu2_bf16(norm @ tensors[f"{pfx}.ffn_up_shexp.weight"].T)
            sh_branch = sh_mid @ tensors[f"{pfx}.ffn_down_shexp.weight"].T
            shared = _rms_norm(sh_branch, tensors[f"{pfx}.ffn_shexp_norm.weight"], eps, bf16_in=True, bf16_out=True)

            up_exps = tensors[f"{pfx}.ffn_up_exps.weight"]      # [n_exp, inter, dim]
            down_exps = tensors[f"{pfx}.ffn_down_exps.weight"]  # [n_exp, dim, inter]
            exp_norms = tensors[f"{pfx}.ffn_exp_norm.weight"]   # [n_exp, dim]

            routed_sum = np.zeros_like(shared)
            for t in range(n_tok):
                # Stable descending order matching ds4_ergo_graph.inc insertion sort
                order = np.argsort(-biased[t], kind="stable")[:top_k]
                sel_scores = scores[t, order]
                probs = _bf16(sel_scores / (np.sum(sel_scores) + 1e-20) * expert_scale)
                acc = np.zeros_like(shared[t])
                for slot_idx, e_idx in enumerate(order):
                    h_mid = _relu2_bf16(norm[t] @ up_exps[e_idx].T)
                    y_e = h_mid @ down_exps[e_idx].T
                    y_norm = _rms_norm(y_e, exp_norms[e_idx], eps, bf16_in=True, bf16_out=True)
                    acc += y_norm * probs[slot_idx]
                routed_sum[t] = _bf16(acc)
            branch = _bf16(routed_sum + shared)

        state = _ergo_mix(
            state,
            branch,
            tensors[f"{pfx}.post_ffn_norm.weight"],
            tensors[f"{pfx}.ffn_residual.weight"],
            eps,
        )

    out_norm = _rms_norm(state, tensors["output_norm.weight"], eps, bf16_in=False, bf16_out=True)
    logits = out_norm @ tensors["output.weight"].T
    assert logits.shape == (n_tok, vocab)
    return logits.astype(np.float32)


# ---------------------------------------------------------------------------
# Synthetic Mini-Ergo Config, Tokenizer & Weight Generator
# ---------------------------------------------------------------------------


def make_mini_tokenizer(vocab_size: int) -> Tuple[Dict[str, Any], str]:
    specials = [
        "<pad>", "<eos>", "<bos>", "<unk>",
        "<ctrl0>", "<ctrl1>", "<ctrl2>", "<ctrl3>", "<ctrl4>", "<ctrl100>",
    ]
    tokens = (
        specials
        + [f"<0x{i:02X}>" for i in range(256)]
        + list("abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789▁.,!?")
        + ["ab", "▁ab"]
    )
    idx = 0
    while len(tokens) < vocab_size:
        tokens.append(f"<extra_{idx}>")
        idx += 1
    tokens = tokens[:vocab_size]
    vocab = {tok: i for i, tok in enumerate(tokens)}
    tokenizer_data = {
        "model": {
            "vocab": vocab,
            "merges": [("a", "b"), ("▁", "ab")],
        },
        "added_tokens": [{"id": i, "content": s, "special": True} for i, s in enumerate(specials)],
    }
    return tokenizer_data, "{{ messages }}"


def make_mini_config(
    *,
    num_layers: int,
    hidden_size: int,
    intermediate_size: int,
    shared_size: int,
    dense_size: int,
    n_head: int,
    n_kv: int,
    head_dim: int,
    vocab_size: int,
    top_k: int,
    max_experts: int,
    swa: int = 4,
    global_period: int = 4,
) -> Dict[str, Any]:
    return {
        "model_type": "ergo",
        "architectures": ["ErgoForCausalLM"],
        "hidden_size": hidden_size,
        "head_dim": head_dim,
        "num_attention_heads": n_head,
        "num_key_value_heads": n_kv,
        "num_hidden_layers": num_layers,
        "num_dense_blocks": 1,
        "num_experts": max_experts,
        "num_experts_per_tok": top_k,
        "first_dense_intermediate_size": dense_size,
        "moe_intermediate_size": intermediate_size,
        "shared_intermediate_size": shared_size,
        "local_attention_window": swa,
        "global_attention_every_n_layers": global_period,
        "moe_routed_scaling_factor": 2.0,
        "max_position_embeddings": 1024,
        "rope_theta": 1000000.0,
        "rms_norm_eps": 1e-6,
        "vocab_size": vocab_size,
        "bos_token_id": 2,
        "eos_token_id": 1,
        "pad_token_id": 0,
    }


def generate_source_weights(config: Dict[str, Any], seed: int) -> Dict[str, np.ndarray]:
    """Generate deterministic FP32 weights keyed by GGUF tensor name."""
    rng = np.random.default_rng(seed)
    dim = int(config["hidden_size"])
    head = int(config["head_dim"])
    vocab = int(config["vocab_size"])
    nq = int(config["num_attention_heads"])
    nkv = int(config["num_key_value_heads"])
    dense = int(config["first_dense_intermediate_size"])
    shared = int(config["shared_intermediate_size"])
    mid = int(config["moe_intermediate_size"])
    n_layers = int(config["num_hidden_layers"])
    n_dense = int(config["num_dense_blocks"])
    n_exp = int(config["num_experts"])

    def randn(shape: Tuple[int, ...], scale: float = 0.05) -> np.ndarray:
        return (rng.standard_normal(shape, dtype=np.float32) * np.float32(scale)).astype(np.float32)

    def norm_w(shape: Tuple[int, ...]) -> np.ndarray:
        return (1.0 + 0.05 * rng.standard_normal(shape, dtype=np.float32)).astype(np.float32)

    weights: Dict[str, np.ndarray] = {
        "token_embd.weight": randn((vocab, dim), 0.1),
        "output_norm.weight": norm_w((dim,)),
        "output.weight": randn((vocab, dim), 0.05),
    }

    for i in range(n_layers):
        pfx = f"blk.{i}"
        for name in (
            "attn_norm", "post_attn_norm", "ffn_norm", "post_ffn_norm", "attn_q_norm", "attn_k_norm"
        ):
            shape = (head,) if name in ("attn_q_norm", "attn_k_norm") else (dim,)
            weights[f"{pfx}.{name}.weight"] = norm_w(shape)
        weights[f"{pfx}.attn_residual.weight"] = randn((dim,), 0.1)
        weights[f"{pfx}.ffn_residual.weight"] = randn((dim,), 0.1)
        weights[f"{pfx}.attn_qkv.weight"] = randn(((nq + 2 * nkv) * head, dim), 0.05)
        weights[f"{pfx}.attn_output.weight"] = randn((dim, nq * head), 0.05)

        if i < n_dense:
            weights[f"{pfx}.ffn_up.weight"] = randn((dense, dim), 0.05)
            weights[f"{pfx}.ffn_down.weight"] = randn((dim, dense), 0.05)
        else:
            weights[f"{pfx}.ffn_gate_inp.weight"] = randn((n_exp, dim), 0.35)
            bias_base = np.linspace(0.35, -0.35, n_exp, dtype=np.float32)
            weights[f"{pfx}.exp_probs_b.weight"] = (
                rng.permutation(bias_base).astype(np.float32) + randn((n_exp,), 0.01)
            ).astype(np.float32)
            weights[f"{pfx}.ffn_exp_norm.weight"] = norm_w((n_exp, dim))
            weights[f"{pfx}.ffn_shexp_norm.weight"] = norm_w((dim,))
            weights[f"{pfx}.ffn_up_shexp.weight"] = randn((shared, dim), 0.05)
            weights[f"{pfx}.ffn_down_shexp.weight"] = randn((dim, shared), 0.05)
            weights[f"{pfx}.ffn_up_exps.weight"] = randn((n_exp, mid, dim), 0.05)
            weights[f"{pfx}.ffn_down_exps.weight"] = randn((n_exp, dim, mid), 0.05)
    return weights


def write_mini_gguf(
    out_path: Path,
    config: Dict[str, Any],
    recipe: Recipe,
    weights: Dict[str, np.ndarray],
    encoder: QuantsEncoder,
    *,
    include_layer_expert_counts: bool = True,
) -> None:
    recipe.validate(config)
    plan: List[TensorPlan] = build_layout(config, recipe)
    tok_data, chat_tpl = make_mini_tokenizer(int(config["vocab_size"]))
    records = build_metadata_records(config, recipe, tok_data, chat_tpl, "0" * 64)
    if not include_layer_expert_counts:
        key_bytes = struct.pack("<Q", len("ergo.layer_expert_counts")) + b"ergo.layer_expert_counts"
        records = [r for r in records if not r.startswith(key_bytes)]

    header = build_gguf_header(plan, records)
    data_offset = align(len(header), ALIGNMENT)
    total_data = sum(align(t.nbytes, ALIGNMENT) for t in plan)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = out_path.with_suffix(".tmp")
    with open(tmp_path, "wb") as fp:
        fp.write(header)
        if data_offset > len(header):
            fp.write(b"\x00" * (data_offset - len(header)))
        fp.truncate(data_offset + total_data)

        for t in plan:
            w = weights[t.name]
            if t.role == "experts":
                n_exp = int(t.expert_count)
                w_slice = w[:n_exp]
                raw = encoder.encode_experts(w_slice, t.qtype, threads=4)
            elif t.name.endswith(".ffn_gate_inp.weight") or t.name.endswith(".ffn_exp_norm.weight"):
                n_exp = int(recipe.layer_specs[t.layer_idx].num_experts)
                raw = encoder.encode_2d(w[:n_exp], t.qtype)
            elif t.name.endswith(".exp_probs_b.weight"):
                n_exp = int(recipe.layer_specs[t.layer_idx].num_experts)
                raw = encoder.encode_2d(w[:n_exp], t.qtype)
            else:
                raw = encoder.encode_2d(w, t.qtype)

            if len(raw) != t.nbytes:
                raise RuntimeError(f"{t.name}: encoded {len(raw)} bytes != planned {t.nbytes}")
            fp.seek(data_offset + t.offset)
            fp.write(raw)

    tmp_path.replace(out_path)


def build_recipe(
    config: Dict[str, Any],
    *,
    token_embd_qtype: str,
    non_routed_qtype: str,
    shared_qtype: str,
    layer_counts: Sequence[int],
    edge_down_qtype: str,
    central_down_qtype: str,
) -> Recipe:
    n_layers = int(config["num_hidden_layers"])
    n_dense = int(config["num_dense_blocks"])
    specs: Dict[int, LayerSpec] = {}
    for i in range(n_layers):
        if i < n_dense:
            specs[i] = LayerSpec(i, True, 0, "reap", "F32", "F32")
        else:
            is_edge = (i == n_dense) or (i == n_layers - 1)
            down_qt = edge_down_qtype if is_edge else central_down_qtype
            specs[i] = LayerSpec(i, False, int(layer_counts[i]), "reap", "IQ2_XXS", down_qt)
    return Recipe(
        token_embd_qtype=token_embd_qtype,
        output_qtype=non_routed_qtype,
        attn_qkv_qtype=non_routed_qtype,
        attn_output_qtype=non_routed_qtype,
        ffn_up_qtype=non_routed_qtype,
        ffn_down_qtype=non_routed_qtype,
        ffn_up_shexp_qtype=shared_qtype,
        ffn_down_shexp_qtype=shared_qtype,
        layer_specs=specs,
    )


def generate_all_fixtures(work_dir: Path) -> Dict[str, Any]:
    work_dir.mkdir(parents=True, exist_ok=True)
    encoder = QuantsEncoder()

    # Pair A: 4L Parity (BF16 baseline legacy vs pure Q8_0 non-routed vs Candidato G non-routed)
    cfg_a = make_mini_config(
        num_layers=4, hidden_size=256, intermediate_size=256, shared_size=256,
        dense_size=512, n_head=4, n_kv=2, head_dim=64, vocab_size=512,
        top_k=4, max_experts=16, swa=4, global_period=4,
    )
    w_a = generate_source_weights(cfg_a, seed=3001)
    rec_a_base = build_recipe(
        cfg_a, token_embd_qtype="F32", non_routed_qtype="BF16", shared_qtype="BF16",
        layer_counts=[0, 16, 16, 16], edge_down_qtype="Q2_K", central_down_qtype="Q2_K",
    )
    rec_a_q8 = build_recipe(
        cfg_a, token_embd_qtype="Q8_0", non_routed_qtype="Q8_0", shared_qtype="Q8_0",
        layer_counts=[0, 16, 16, 16], edge_down_qtype="Q2_K", central_down_qtype="Q2_K",
    )
    rec_a_candg = build_recipe(
        cfg_a, token_embd_qtype="Q8_0", non_routed_qtype="Q8_0", shared_qtype="Q4_K",
        layer_counts=[0, 16, 16, 16], edge_down_qtype="Q2_K", central_down_qtype="Q2_K",
    )
    p_a_base = work_dir / "parity_baseline_bf16.gguf"
    p_a_q8 = work_dir / "parity_q8_nonrouted.gguf"
    p_a_candg = work_dir / "parity_candg_nonrouted.gguf"
    write_mini_gguf(p_a_base, cfg_a, rec_a_base, w_a, encoder, include_layer_expert_counts=False)
    write_mini_gguf(p_a_q8, cfg_a, rec_a_q8, w_a, encoder, include_layer_expert_counts=True)
    write_mini_gguf(p_a_candg, cfg_a, rec_a_candg, w_a, encoder, include_layer_expert_counts=True)

    # Fixture B: 6L Candidate G Compact + pure-NumPy oracle
    cfg_b = make_mini_config(
        num_layers=6, hidden_size=256, intermediate_size=256, shared_size=256,
        dense_size=512, n_head=4, n_kv=2, head_dim=64, vocab_size=512,
        top_k=4, max_experts=16, swa=4, global_period=4,
    )
    w_b = generate_source_weights(cfg_b, seed=3002)
    rec_b = build_recipe(
        cfg_b, token_embd_qtype="Q8_0", non_routed_qtype="Q8_0", shared_qtype="Q4_K",
        layer_counts=[0, 16, 10, 10, 10, 16], edge_down_qtype="Q2_K", central_down_qtype="IQ2_XXS",
    )
    p_b = work_dir / "candidate_g_compact.gguf"
    write_mini_gguf(p_b, cfg_b, rec_b, w_b, encoder, include_layer_expert_counts=True)

    oracle_ids = [10, 20, 30, 40, 50, 60, 70, 80]
    logits_b = run_numpy_gguf_oracle(p_b, oracle_ids)
    if not np.all(np.isfinite(logits_b)):
        raise RuntimeError("NumPy oracle produced non-finite logits!")
    p_b_logits = work_dir / "candidate_g_expected_logits.f32"
    logits_b.astype("<f4").tofile(p_b_logits)
    p_b_ids = work_dir / "candidate_g_ids.json"
    p_b_ids.write_text(json.dumps(oracle_ids))

    # Pair C: 8L Benchmark Prima vs Dopo
    cfg_c = make_mini_config(
        num_layers=8, hidden_size=512, intermediate_size=512, shared_size=512,
        dense_size=1024, n_head=8, n_kv=2, head_dim=64, vocab_size=1024,
        top_k=4, max_experts=16, swa=4, global_period=4,
    )
    w_c = generate_source_weights(cfg_c, seed=3003)
    rec_c_prima = build_recipe(
        cfg_c, token_embd_qtype="F32", non_routed_qtype="BF16", shared_qtype="BF16",
        layer_counts=[0, 16, 16, 16, 16, 16, 16, 16], edge_down_qtype="Q2_K", central_down_qtype="Q2_K",
    )
    rec_c_dopo = build_recipe(
        cfg_c, token_embd_qtype="Q8_0", non_routed_qtype="Q8_0", shared_qtype="Q4_K",
        layer_counts=[0, 16, 10, 10, 10, 10, 10, 16], edge_down_qtype="Q2_K", central_down_qtype="IQ2_XXS",
    )
    p_c_prima = work_dir / "bench_prima_8l.gguf"
    p_c_dopo = work_dir / "bench_dopo_8l.gguf"
    write_mini_gguf(p_c_prima, cfg_c, rec_c_prima, w_c, encoder, include_layer_expert_counts=False)
    write_mini_gguf(p_c_dopo, cfg_c, rec_c_dopo, w_c, encoder, include_layer_expert_counts=True)

    summary = {
        "work_dir": str(work_dir),
        "oracle_ids": oracle_ids,
        "oracle_logits_shape": list(logits_b.shape),
        "oracle_top1_tokens": logits_b.argmax(axis=-1).tolist(),
        "files": {
            "parity_baseline_bf16": {"path": str(p_a_base), "bytes": p_a_base.stat().st_size},
            "parity_q8_nonrouted": {"path": str(p_a_q8), "bytes": p_a_q8.stat().st_size},
            "parity_candg_nonrouted": {"path": str(p_a_candg), "bytes": p_a_candg.stat().st_size},
            "candidate_g_compact": {"path": str(p_b), "bytes": p_b.stat().st_size},
            "candidate_g_expected_logits": {"path": str(p_b_logits), "bytes": p_b_logits.stat().st_size},
            "bench_prima_8l": {"path": str(p_c_prima), "bytes": p_c_prima.stat().st_size},
            "bench_dopo_8l": {"path": str(p_c_dopo), "bytes": p_c_dopo.stat().st_size},
        },
    }
    (work_dir / "fixtures_manifest.json").write_text(json.dumps(summary, indent=2))
    return summary


# ---------------------------------------------------------------------------
# QA Runner
# ---------------------------------------------------------------------------


def _run_c_bin(cmd: List[str], env_extra: Optional[Dict[str, str]] = None) -> Dict[str, Any]:
    env = os.environ.copy()
    if env_extra:
        env.update(env_extra)
    t0 = time.monotonic()
    res = subprocess.run(cmd, env=env, capture_output=True, text=True)
    dt = time.monotonic() - t0
    json_payload: Optional[Dict[str, Any]] = None
    for line in res.stdout.splitlines():
        if line.startswith("JSON_RESULT: "):
            json_payload = json.loads(line[len("JSON_RESULT: "):])
    ssd_stats = [ln for ln in res.stderr.splitlines() if "prefetch" in ln.lower() or "ssd" in ln.lower() or "hits" in ln.lower()]
    if res.returncode != 0 or json_payload is None:
        raise RuntimeError(
            f"Command failed (rc={res.returncode}): {' '.join(cmd)}\n"
            f"STDOUT:\n{res.stdout}\nSTDERR:\n{res.stderr}"
        )
    return {
        "cmd": cmd,
        "wall_sec": round(dt, 3),
        "result": json_payload,
        "ssd_stats_lines": ssd_stats,
    }


def _query_nvidia_smi() -> Optional[List[Dict[str, Any]]]:
    try:
        res = subprocess.run(
            ["nvidia-smi", "--query-gpu=index,name,memory.used,memory.total", "--format=csv,noheader,nounits"],
            capture_output=True, text=True, timeout=5,
        )
        if res.returncode != 0:
            return None
        gpus = []
        for line in res.stdout.strip().splitlines():
            parts = [p.strip() for p in line.split(",")]
            if len(parts) == 4:
                gpus.append({
                    "index": int(parts[0]),
                    "name": parts[1],
                    "mem_used_mib": int(parts[2]),
                    "mem_total_mib": int(parts[3]),
                })
        return gpus
    except Exception:
        return None


def run_qa(bin_path: Path, work_dir: Path, out_json: Path) -> Dict[str, Any]:
    manifest_path = work_dir / "fixtures_manifest.json"
    if not manifest_path.is_file():
        manifest = generate_all_fixtures(work_dir)
    else:
        manifest = json.loads(manifest_path.read_text())

    files = manifest["files"]
    ids_csv = ",".join(str(x) for x in manifest["oracle_ids"])

    report: Dict[str, Any] = {
        "work_dir": str(work_dir),
        "bin_path": str(bin_path),
        "gpu_before": _query_nvidia_smi(),
        "checks": {},
        "benchmarks": {},
    }

    # 1. Parity checks (Pair A: pure Q8_0 >= 0.999, Candidato G Q8_0+Q4_K >= 0.995)
    report["checks"]["parity_pair_a"] = _run_c_bin([
        str(bin_path), "--parity",
        files["parity_baseline_bf16"]["path"],
        files["parity_q8_nonrouted"]["path"],
        ids_csv, "0.999",
    ])
    report["checks"]["parity_pair_a_candg_nonrouted"] = _run_c_bin([
        str(bin_path), "--parity",
        files["parity_baseline_bf16"]["path"],
        files["parity_candg_nonrouted"]["path"],
        ids_csv, "0.995",
    ])

    # 2. Oracle + Streaming + Reuse-gating + Snapshot check (Fixture B)
    report["checks"]["oracle_candidate_g"] = _run_c_bin(
        [
            str(bin_path), "--oracle",
            files["candidate_g_compact"]["path"],
            ids_csv,
            files["candidate_g_expected_logits"]["path"],
            "0.999",
        ],
        env_extra={"DS4_ERGO_SSD_STATS": "1"},
    )

    # 3. 8-layer Prima vs Dopo Benchmarks (Pair C)
    bench_cases = [
        ("prima_resident", files["bench_prima_8l"]["path"], "0", "0", "0.0", "0"),
        ("dopo_resident", files["bench_dopo_8l"]["path"], "0", "0", "0.0", "0"),
        ("prima_stream_c16_pf_on", files["bench_prima_8l"]["path"], "1", "16", "0.0", "0"),
        ("dopo_stream_c16_pf_on", files["bench_dopo_8l"]["path"], "1", "16", "0.0", "0"),
        ("dopo_stream_c16_pf_off", files["bench_dopo_8l"]["path"], "1", "16", "0.0", "1"),
        ("dopo_stream_c16_reuse_015", files["bench_dopo_8l"]["path"], "1", "16", "0.15", "0"),
        ("dopo_stream_c16_reuse_025", files["bench_dopo_8l"]["path"], "1", "16", "0.25", "0"),
    ]
    for label, model_p, ssd, cache, alpha, no_pf in bench_cases:
        report["benchmarks"][label] = _run_c_bin(
            [str(bin_path), "--bench", model_p, "128", "32", "3", ssd, cache, alpha, no_pf],
            env_extra={"DS4_ERGO_SSD_STATS": "1"},
        )

    report["gpu_after"] = _query_nvidia_smi()
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(report, indent=2))
    return report


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--generate-only", action="store_true")
    ap.add_argument("--run-qa", action="store_true")
    ap.add_argument("--work-dir", type=Path, default=Path("/tmp/phase3-mini-ergo"))
    ap.add_argument("--bin", type=Path, default=Path("/tmp/ds4-runtime/tests/test_ergo_compact"))
    ap.add_argument("--out-json", type=Path, default=Path("/tmp/phase3-mini-ergo/qa_report.json"))
    args = ap.parse_args()

    if not args.generate_only and not args.run_qa:
        ap.error("Specify --generate-only and/or --run-qa")

    if args.generate_only:
        summary = generate_all_fixtures(args.work_dir)
        print(json.dumps(summary, indent=2))

    if args.run_qa:
        report = run_qa(args.bin, args.work_dir, args.out_json)
        print(json.dumps({
            "parity_passed": report["checks"]["parity_pair_a"]["result"]["passed"],
            "oracle_passed": report["checks"]["oracle_candidate_g"]["result"]["passed"],
            "benchmarks_count": len(report["benchmarks"]),
            "out_json": str(args.out_json),
        }, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
