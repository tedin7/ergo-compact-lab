#!/usr/bin/env python3
"""FASE 2 real 6-layer tournament on NVIDIA A100-SXM4-40GB (Colab `ergo-compact`).

Implements:
- Exact Ergo forward pass on CUDA (ERGO_MIX residual blend, GQA 64/8 with
  interleaved RoPE on local layers and SWA window 512, per-head Q/K RMSNorm,
  sigmoid_topk routing, ReLU^2 + per-expert RMSNorm).
- Vectorized PyTorch CUDA quantize+dequantize kernels for Q8_0, Q4_K, Q2_K, and
  IQ2_XXS (exact iq2xxs_grid[256] and ksigns_iq2xs[128] parity with quants.c).
- Streaming 1-shard-at-a-time downloader (8-thread HTTP Range, 16 MB chunks,
  >= 50 GB free check, immediate unlink() in finally:).
- All 6 representative shards of Amazon-FMR/Ergo-bf16 (emb_lm_head, Layer 0,
  Layer 1, Layer 20, Layer 40, Layer 63) across Axis 1, Axis 2 (REAP vs REAM
  Sequenziale, SLBF excluded per D002), ReLU^2 sparsity, 1% BF16 outlier rows,
  and exact GB/GiB recipe projections via audit/phase0_budget.py.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import gc
import json
import math
import os
from pathlib import Path
import random
import shutil
import sys
import time
from typing import Any
import urllib.error
import urllib.request

import numpy as np
import torch
import torch.nn.functional as F

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from audit.phase0_budget import estimate_recipe_bytes, to_gb, to_gib  # noqa: E402
from qa.calibration_data import get_calibration_texts, get_holdout_texts  # noqa: E402
from qa.eval_suite import evaluate_layer_outputs  # noqa: E402

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

HF_REPO = "Amazon-FMR/Ergo-bf16"
HF_TOKEN_PATH = Path("/root/.cache/huggingface/token")
DEFAULT_CACHE_DIR = Path("/tmp/ergo-shard-cache")
DEFAULT_OUTPUT_DIR = REPO_ROOT / "tournament" / "a100_results"
DEFAULT_CONFIG_PATH = REPO_ROOT / "audit" / "config.json"

MIN_FREE_BYTES_FOR_DOWNLOAD = 50 * (1024**3)
CHUNK_BYTES = 16 * 1024 * 1024  # 16 MB

REAL_SHARDS: list[dict[str, Any]] = [
    {"id": "emb_lm_head", "filename": "model-00001-of-00065.safetensors", "kind": "emb_lm_head", "layer_idx": None},
    {"id": "layer_00", "filename": "model-00002-of-00065.safetensors", "kind": "dense", "layer_idx": 0},
    {"id": "layer_01", "filename": "model-00003-of-00065.safetensors", "kind": "moe", "layer_idx": 1, "seq_cut": 0.20},
    {"id": "layer_20", "filename": "model-00022-of-00065.safetensors", "kind": "moe", "layer_idx": 20, "seq_cut": 0.40},
    {"id": "layer_40", "filename": "model-00042-of-00065.safetensors", "kind": "moe", "layer_idx": 40, "seq_cut": 0.40},
    {"id": "layer_63", "filename": "model-00065-of-00065.safetensors", "kind": "moe", "layer_idx": 63, "seq_cut": 0.20},
]

PRUNE_CUTS: list[float] = [0.00, 0.20, 0.30, 0.40, 0.45, 0.50]

# Exact iq2xxs_grid[256] from c_fast_quants.c / quants.c
_IQ2XXS_GRID_U64: list[int] = [
    0x0808080808080808, 0x080808080808082b, 0x0808080808081919, 0x0808080808082b08,
    0x0808080808082b2b, 0x0808080808190819, 0x0808080808191908, 0x08080808082b0808,
    0x08080808082b082b, 0x08080808082b2b08, 0x08080808082b2b2b, 0x0808080819080819,
    0x0808080819081908, 0x0808080819190808, 0x0808080819192b08, 0x08080808192b0819,
    0x08080808192b1908, 0x080808082b080808, 0x080808082b08082b, 0x080808082b082b2b,
    0x080808082b2b082b, 0x0808081908080819, 0x0808081908081908, 0x0808081908190808,
    0x0808081908191919, 0x0808081919080808, 0x080808192b081908, 0x080808192b192b08,
    0x0808082b08080808, 0x0808082b0808082b, 0x0808082b082b082b, 0x0808082b2b08082b,
    0x0808190808080819, 0x0808190808081908, 0x0808190808190808, 0x08081908082b0819,
    0x08081908082b1908, 0x0808190819080808, 0x080819081908082b, 0x0808190819082b08,
    0x08081908192b0808, 0x080819082b080819, 0x080819082b081908, 0x080819082b190808,
    0x080819082b2b1908, 0x0808191908080808, 0x080819190808082b, 0x0808191908082b08,
    0x08081919082b0808, 0x080819191908192b, 0x08081919192b2b19, 0x080819192b080808,
    0x080819192b190819, 0x0808192b08082b19, 0x0808192b08190808, 0x0808192b19080808,
    0x0808192b2b081908, 0x0808192b2b2b1908, 0x08082b0808080808, 0x08082b0808081919,
    0x08082b0808082b08, 0x08082b0808191908, 0x08082b08082b2b08, 0x08082b0819080819,
    0x08082b0819081908, 0x08082b0819190808, 0x08082b081919082b, 0x08082b082b082b08,
    0x08082b1908081908, 0x08082b1919080808, 0x08082b2b0808082b, 0x08082b2b08191908,
    0x0819080808080819, 0x0819080808081908, 0x0819080808190808, 0x08190808082b0819,
    0x0819080819080808, 0x08190808192b0808, 0x081908082b081908, 0x081908082b190808,
    0x081908082b191919, 0x0819081908080808, 0x0819081908082b08, 0x08190819082b0808,
    0x0819081919190808, 0x0819081919192b2b, 0x081908192b080808, 0x0819082b082b1908,
    0x0819082b19081919, 0x0819190808080808, 0x0819190808082b08, 0x08191908082b0808,
    0x08191908082b1919, 0x0819190819082b19, 0x081919082b080808, 0x0819191908192b08,
    0x08191919192b082b, 0x0819192b08080808, 0x0819192b0819192b, 0x08192b0808080819,
    0x08192b0808081908, 0x08192b0808190808, 0x08192b0819080808, 0x08192b082b080819,
    0x08192b1908080808, 0x08192b1908081919, 0x08192b192b2b0808, 0x08192b2b19190819,
    0x082b080808080808, 0x082b08080808082b, 0x082b080808082b2b, 0x082b080819081908,
    0x082b0808192b0819, 0x082b08082b080808, 0x082b08082b08082b, 0x082b0819082b2b19,
    0x082b081919082b08, 0x082b082b08080808, 0x082b082b0808082b, 0x082b190808080819,
    0x082b190808081908, 0x082b190808190808, 0x082b190819080808, 0x082b19081919192b,
    0x082b191908080808, 0x082b191919080819, 0x082b1919192b1908, 0x082b192b2b190808,
    0x082b2b0808082b08, 0x082b2b08082b0808, 0x082b2b082b191908, 0x082b2b2b19081908,
    0x1908080808080819, 0x1908080808081908, 0x1908080808190808, 0x1908080808192b08,
    0x19080808082b0819, 0x19080808082b1908, 0x1908080819080808, 0x1908080819082b08,
    0x190808081919192b, 0x19080808192b0808, 0x190808082b080819, 0x190808082b081908,
    0x190808082b190808, 0x1908081908080808, 0x19080819082b0808, 0x19080819192b0819,
    0x190808192b080808, 0x190808192b081919, 0x1908082b08080819, 0x1908082b08190808,
    0x1908082b19082b08, 0x1908082b1919192b, 0x1908082b192b2b08, 0x1908190808080808,
    0x1908190808082b08, 0x19081908082b0808, 0x190819082b080808, 0x190819082b192b19,
    0x190819190819082b, 0x19081919082b1908, 0x1908192b08080808, 0x19082b0808080819,
    0x19082b0808081908, 0x19082b0808190808, 0x19082b0819080808, 0x19082b0819081919,
    0x19082b1908080808, 0x19082b1919192b08, 0x19082b19192b0819, 0x19082b192b08082b,
    0x19082b2b19081919, 0x19082b2b2b190808, 0x1919080808080808, 0x1919080808082b08,
    0x1919080808190819, 0x1919080808192b19, 0x19190808082b0808, 0x191908082b080808,
    0x191908082b082b08, 0x1919081908081908, 0x191908191908082b, 0x191908192b2b1908,
    0x1919082b2b190819, 0x191919082b190808, 0x191919082b19082b, 0x1919191908082b2b,
    0x1919192b08080819, 0x1919192b19191908, 0x19192b0808080808, 0x19192b0808190819,
    0x19192b0808192b19, 0x19192b08192b1908, 0x19192b1919080808, 0x19192b2b08082b08,
    0x192b080808081908, 0x192b080808190808, 0x192b080819080808, 0x192b0808192b2b08,
    0x192b081908080808, 0x192b081919191919, 0x192b082b08192b08, 0x192b082b192b0808,
    0x192b190808080808, 0x192b190808081919, 0x192b191908190808, 0x192b19190819082b,
    0x192b19192b081908, 0x192b2b081908082b, 0x2b08080808080808, 0x2b0808080808082b,
    0x2b08080808082b2b, 0x2b08080819080819, 0x2b0808082b08082b, 0x2b08081908081908,
    0x2b08081908192b08, 0x2b08081919080808, 0x2b08082b08190819, 0x2b08190808080819,
    0x2b08190808081908, 0x2b08190808190808, 0x2b08190808191919, 0x2b08190819080808,
    0x2b081908192b0808, 0x2b08191908080808, 0x2b0819191908192b, 0x2b0819192b191908,
    0x2b08192b08082b19, 0x2b08192b19080808, 0x2b08192b192b0808, 0x2b082b080808082b,
    0x2b082b1908081908, 0x2b082b2b08190819, 0x2b19080808081908, 0x2b19080808190808,
    0x2b190808082b1908, 0x2b19080819080808, 0x2b1908082b2b0819, 0x2b1908190819192b,
    0x2b1908192b080808, 0x2b19082b19081919, 0x2b19190808080808, 0x2b191908082b082b,
    0x2b19190819081908, 0x2b19191919190819, 0x2b192b082b080819, 0x2b192b19082b0808,
    0x2b2b08080808082b, 0x2b2b080819190808, 0x2b2b08082b081919, 0x2b2b081908082b19,
    0x2b2b082b08080808, 0x2b2b190808192b08, 0x2b2b2b0819190808, 0x2b2b2b1908081908,
]

_GRID_CACHE: dict[torch.device, tuple[torch.Tensor, torch.Tensor]] = {}


def _get_iq2_tables(device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
    """Return `(grid_f32 [256, 8], grid_sq_f32 [256, 8])` on `device`."""
    if device not in _GRID_CACHE:
        rows = []
        for g in _IQ2XXS_GRID_U64:
            rows.append([float((g >> (8 * j)) & 0xFF) for j in range(8)])
        grid = torch.tensor(rows, dtype=torch.float32, device=device)
        _GRID_CACHE[device] = (grid, grid * grid)
    return _GRID_CACHE[device]


# ---------------------------------------------------------------------------
# GPU Quantization Kernels (Q8_0, Q4_K, Q2_K, IQ2_XXS)
# ---------------------------------------------------------------------------


@torch.no_grad()
def gpu_bf16_roundtrip(w: torch.Tensor) -> torch.Tensor:
    return w.to(torch.bfloat16).to(torch.float32)


@torch.no_grad()
def gpu_quant_dequant_q8_0(w: torch.Tensor) -> torch.Tensor:
    """Vectorized Q8_0 (block 32, fp16 scale) quantize+dequantize on GPU."""
    orig_shape = w.shape
    nrows, ncols = orig_shape[0], orig_shape[1]
    assert ncols % 32 == 0
    x = w.float().view(nrows, ncols // 32, 32)
    amax = x.abs().amax(dim=-1, keepdim=True)
    d = (amax / 127.0).to(torch.float16).to(torch.float32)
    inv_d = torch.where(d > 0, 1.0 / d.clamp(min=1e-30), torch.zeros_like(d))
    q = torch.clamp(torch.round(x * inv_d), -127.0, 127.0)
    return (q * d).view(orig_shape)


@torch.no_grad()
def _wls_qkx(
    x: torch.Tensor,
    weights: torch.Tensor,
    q_max: int,
    n_iter: int = 3,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Weighted least-squares fit for sub-block `(scale, min)` with unsigned `0..q_max`."""
    x_min = x.amin(dim=-1, keepdim=True)
    x_max = x.amax(dim=-1, keepdim=True)
    scale = ((x_max - x_min) / float(q_max)).clamp(min=0.0)
    m_val = (-x_min).clamp(min=0.0)

    sw = weights.sum(dim=-1, keepdim=True).clamp(min=1e-30)
    sx = (weights * x).sum(dim=-1, keepdim=True)

    for _ in range(n_iter):
        inv_s = torch.where(scale > 1e-30, 1.0 / scale.clamp(min=1e-30), torch.zeros_like(scale))
        q = torch.clamp(torch.round((x + m_val) * inv_s), 0.0, float(q_max))
        wq = weights * q
        sq = wq.sum(dim=-1, keepdim=True)
        sq2 = (wq * q).sum(dim=-1, keepdim=True)
        sqx = (wq * x).sum(dim=-1, keepdim=True)

        det = sw * sq2 - sq * sq
        valid = det > 1e-30
        s_new = torch.where(valid, (sw * sqx - sq * sx) / det.clamp(min=1e-30), scale)
        b_new = torch.where(valid, (sq2 * sx - sq * sqx) / det.clamp(min=1e-30), -m_val)
        m_new = -b_new

        neg_m = m_new < 0.0
        if neg_m.any():
            m_new = torch.where(neg_m, torch.zeros_like(m_new), m_new)
            s_new = torch.where(neg_m & (sq2 > 1e-30), sqx / sq2.clamp(min=1e-30), s_new)

        scale = torch.where(s_new > 0.0, s_new, scale)
        m_val = torch.where(s_new > 0.0, m_new, m_val)

    return scale.clamp(min=0.0), m_val.clamp(min=0.0)


@torch.no_grad()
def gpu_quant_dequant_q4_k(w: torch.Tensor, imatrix: torch.Tensor | None = None) -> torch.Tensor:
    """Vectorized Q4_K (256 super-block, 8x32 sub-blocks, 6-bit scale/min) on GPU."""
    orig_shape = w.shape
    nrows, ncols = orig_shape[0], orig_shape[1]
    assert ncols % 256 == 0
    x = w.float().view(nrows, ncols // 256, 8, 32)

    if imatrix is not None:
        qw = imatrix.float().view(1, ncols // 256, 8, 32).clamp(min=1e-12)
        sigma2 = 2.0 * (x * x).mean(dim=(-2, -1), keepdim=True)
        weights = qw * torch.sqrt(sigma2 + x * x)
    else:
        av_x = torch.sqrt((x * x).mean(dim=-1, keepdim=True))
        weights = av_x + x.abs()

    scale, m_val = _wls_qkx(x, weights, q_max=15, n_iter=3)

    d_block = (scale.amax(dim=-2, keepdim=True) / 63.0).to(torch.float16).to(torch.float32)
    m_block = (m_val.amax(dim=-2, keepdim=True) / 63.0).to(torch.float16).to(torch.float32)

    inv_db = torch.where(d_block > 0, 1.0 / d_block.clamp(min=1e-30), torch.zeros_like(d_block))
    inv_mb = torch.where(m_block > 0, 1.0 / m_block.clamp(min=1e-30), torch.zeros_like(m_block))
    ls = torch.clamp(torch.round(scale * inv_db), 0.0, 63.0)
    lm = torch.clamp(torch.round(m_val * inv_mb), 0.0, 63.0)

    dd = d_block * ls
    dm = m_block * lm
    inv_dd = torch.where(dd > 0, 1.0 / dd.clamp(min=1e-30), torch.zeros_like(dd))
    q = torch.clamp(torch.round((x + dm) * inv_dd), 0.0, 15.0)
    out = dd * q - dm
    return out.view(orig_shape)


@torch.no_grad()
def gpu_quant_dequant_q2_k(w: torch.Tensor, imatrix: torch.Tensor | None = None) -> torch.Tensor:
    """Vectorized Q2_K (256 super-block, 16x16 sub-blocks, 4-bit scale/min) on GPU."""
    orig_shape = w.shape
    nrows, ncols = orig_shape[0], orig_shape[1]
    assert ncols % 256 == 0
    x = w.float().view(nrows, ncols // 256, 16, 16)

    if imatrix is not None:
        qw = imatrix.float().view(1, ncols // 256, 16, 16).clamp(min=1e-12)
        sigma2 = (x * x).mean(dim=(-2, -1), keepdim=True)
        weights = qw * torch.sqrt(sigma2 + x * x)
    else:
        weights = x.abs().clamp(min=1e-12)

    scale, m_val = _wls_qkx(x, weights, q_max=3, n_iter=4)

    d_block = (scale.amax(dim=-2, keepdim=True) / 15.0).to(torch.float16).to(torch.float32)
    m_block = (m_val.amax(dim=-2, keepdim=True) / 15.0).to(torch.float16).to(torch.float32)

    inv_db = torch.where(d_block > 0, 1.0 / d_block.clamp(min=1e-30), torch.zeros_like(d_block))
    inv_mb = torch.where(m_block > 0, 1.0 / m_block.clamp(min=1e-30), torch.zeros_like(m_block))
    ls = torch.clamp(torch.round(scale * inv_db), 0.0, 15.0)
    lm = torch.clamp(torch.round(m_val * inv_mb), 0.0, 15.0)

    dd = d_block * ls
    dm = m_block * lm
    inv_dd = torch.where(dd > 0, 1.0 / dd.clamp(min=1e-30), torch.zeros_like(dd))
    q = torch.clamp(torch.round((x + dm) * inv_dd), 0.0, 3.0)
    out = dd * q - dm
    return out.view(orig_shape)


@torch.no_grad()
def gpu_quant_dequant_iq2_xxs(
    w: torch.Tensor,
    imatrix: torch.Tensor | None = None,
    chunk_rows: int = 512,
) -> torch.Tensor:
    """Vectorized IQ2_XXS using exact iq2xxs_grid[256] & even-parity ksigns on GPU."""
    orig_shape = w.shape
    nrows, ncols = orig_shape[0], orig_shape[1]
    assert ncols % 256 == 0
    grid, grid_sq = _get_iq2_tables(w.device)
    grid_t = grid.T
    grid_sq_t = grid_sq.T

    out = torch.empty((nrows, ncols), dtype=torch.float32, device=w.device)
    n_sb = ncols // 256
    qw_full = (
        imatrix.float().view(1, n_sb, 8, 4, 8).clamp(min=1e-12)
        if imatrix is not None
        else None
    )

    for r0 in range(0, nrows, chunk_rows):
        r1 = min(nrows, r0 + chunk_rows)
        rc = r1 - r0
        x = w[r0:r1].float().view(rc, n_sb, 8, 4, 8)
        sigma2 = (x * x).mean(dim=(-3, -2, -1), keepdim=True)
        if qw_full is not None:
            weight = qw_full * torch.sqrt(sigma2 + x * x)
        else:
            weight = torch.sqrt(sigma2 + x * x)

        # Even-parity sign selection per 8-vector (exact match to quants.c:965-992)
        sign_vec = torch.where(x >= 0.0, 1.0, -1.0)
        odd = ((x < 0.0).sum(dim=-1, keepdim=True) % 2) == 1
        if odd.any():
            cost = weight * x * x
            imin = cost.argmin(dim=-1, keepdim=True)
            flip_mask = torch.zeros_like(sign_vec)
            flip_mask.scatter_(-1, imin, 1.0)
            flip_mask = torch.where(odd, flip_mask, torch.zeros_like(flip_mask))
            sign_vec = torch.where(flip_mask > 0.5, -sign_vec, sign_vec)

        xval = x * sign_vec  # [rc, n_sb, 8, 4, 8]

        # Precompute weighted projections onto all 256 grid vectors
        m_groups = rc * n_sb * 8
        wx_g = (weight * xval).reshape(-1, 8) @ grid_t       # [m_groups * 4, 256]
        w_g2 = weight.reshape(-1, 8) @ grid_sq_t            # [m_groups * 4, 256]
        wx_g = wx_g.view(m_groups, 4, 256)
        w_g2 = w_g2.view(m_groups, 4, 256)

        # Initial scale estimate per 32-group
        s = (xval.abs().amax(dim=(-2, -1)).view(m_groups, 1, 1) / 43.0).clamp(min=1e-12)

        for _ in range(3):
            score = (s * s) * w_g2 - (2.0 * s) * wx_g
            g_idx = score.argmin(dim=-1, keepdim=True)  # [m_groups, 4, 1]
            sum_wxg = wx_g.gather(-1, g_idx).squeeze(-1).sum(dim=-1)
            sum_wg2 = w_g2.gather(-1, g_idx).squeeze(-1).sum(dim=-1)
            s = (sum_wxg / sum_wg2.clamp(min=1e-30)).clamp(min=0.0).view(m_groups, 1, 1)

        s_sb = s.view(rc, n_sb, 8)
        # Note: in c_fast_quants.c, db = d * (0.5 + ls) * 0.25, max = 3.875 * d = 31 * d / 8.
        # Since grid values are ~8.5x {1,3,5}, s_sb already represents db directly;
        # d = max(db) / 3.875 = max(db) * 8 / 31.
        max_db = s_sb.amax(dim=-1, keepdim=True)
        d = (max_db / 3.875).to(torch.float16).to(torch.float32)
        inv_d = torch.where(d > 0, 1.0 / d.clamp(min=1e-30), torch.zeros_like(d))
        # db = d * (0.5 + ls) * 0.25 => ls = round(4 * db / d - 0.5)
        ls = torch.clamp(torch.round(4.0 * s_sb * inv_d - 0.5), 0.0, 15.0)
        db = d * (0.5 + ls) * 0.25

        # Final grid index with quantized db
        db_g = db.view(m_groups, 1, 1)
        g_idx = ((db_g * db_g) * w_g2 - (2.0 * db_g) * wx_g).argmin(dim=-1)  # [m_groups, 4]
        q_vecs = grid[g_idx].view(rc, n_sb, 8, 4, 8)
        deq = db.unsqueeze(-1).unsqueeze(-1) * sign_vec * q_vecs
        out[r0:r1] = deq.view(rc, ncols)

    return out.view(orig_shape)


@torch.no_grad()
def gpu_quant_dequant(
    w: torch.Tensor,
    qtype: str,
    imatrix: torch.Tensor | None = None,
    outlier_1pct_bf16: bool = False,
) -> torch.Tensor:
    """Dispatch GPU quantize+dequantize, optionally keeping top 1% rows by L2 norm in BF16."""
    if qtype == "BF16":
        return gpu_bf16_roundtrip(w)
    if qtype == "F32":
        return w.float()

    def _quant(mat: torch.Tensor) -> torch.Tensor:
        if qtype == "Q8_0":
            return gpu_quant_dequant_q8_0(mat)
        if qtype == "Q4_K":
            return gpu_quant_dequant_q4_k(mat, imatrix=imatrix)
        if qtype == "Q2_K":
            return gpu_quant_dequant_q2_k(mat, imatrix=imatrix)
        if qtype == "IQ2_XXS":
            return gpu_quant_dequant_iq2_xxs(mat, imatrix=imatrix)
        raise ValueError(f"Unsupported qtype: {qtype!r}")

    if not outlier_1pct_bf16:
        return _quant(w)

    nrows = w.shape[0]
    k_out = max(1, round(0.01 * nrows))
    row_l2 = (w.float() * w.float()).sum(dim=1)
    _, top_idx = torch.topk(row_l2, k_out, largest=True, sorted=False)
    out = _quant(w)
    out[top_idx] = gpu_bf16_roundtrip(w[top_idx])
    return out


# ---------------------------------------------------------------------------
# Exact Ergo Math Primitives on CUDA
# ---------------------------------------------------------------------------


@torch.no_grad()
def rms_norm(x: torch.Tensor, weight: torch.Tensor, eps: float = 1e-12) -> torch.Tensor:
    xf = x.float()
    inv_rms = torch.rsqrt((xf * xf).mean(dim=-1, keepdim=True) + eps)
    return xf * inv_rms * weight.float()


@torch.no_grad()
def ergo_mix(
    branch_out: torch.Tensor,
    post_norm_w: torch.Tensor,
    residual: torch.Tensor,
    g_scale: torch.Tensor,
    eps: float = 1e-12,
) -> torch.Tensor:
    """EXACT match to metal/ergo.metal:258-260 ERGO_MIX residual blend."""
    g = g_scale.float()
    branch = torch.sigmoid(g)
    res_scale = torch.sqrt((1.0 + branch) * torch.sigmoid(-g))
    normed = rms_norm(branch_out, post_norm_w, eps=eps)
    return normed * branch + residual.float() * res_scale


@torch.no_grad()
def relu2(x: torch.Tensor) -> torch.Tensor:
    y = F.relu(x.float())
    return y * y


@torch.no_grad()
def apply_interleaved_rope(x: torch.Tensor, theta: float = 1_000_000.0) -> torch.Tensor:
    """Interleaved RoPE matching metal/ergo.metal:302-313 (`2*i, 2*i+1`). `x` is `[B, S, H, D]`."""
    bsz, seq_len, n_heads, head_dim = x.shape
    half = head_dim // 2
    inv_freq = 1.0 / (theta ** (torch.arange(0, half, dtype=torch.float32, device=x.device) * (2.0 / head_dim)))
    pos = torch.arange(seq_len, dtype=torch.float32, device=x.device).unsqueeze(1)
    freqs = pos * inv_freq.unsqueeze(0)  # [S, half]
    cos = torch.cos(freqs)[None, :, None, :]
    sin = torch.sin(freqs)[None, :, None, :]

    x_pairs = x.float().view(bsz, seq_len, n_heads, half, 2)
    a = x_pairs[..., 0]
    b = x_pairs[..., 1]
    out_a = a * cos - b * sin
    out_b = b * cos + a * sin
    return torch.stack([out_a, out_b], dim=-1).view(bsz, seq_len, n_heads, head_dim)


@torch.no_grad()
def attention_forward(
    x: torch.Tensor,
    attn_norm_w: torch.Tensor,
    wqkv: torch.Tensor,
    wo: torch.Tensor,
    q_norm_w: torch.Tensor,
    k_norm_w: torch.Tensor,
    post_attn_norm_w: torch.Tensor,
    post_attn_res_scale: torch.Tensor,
    cfg: dict[str, Any],
    layer_idx: int,
    return_branch_only: bool = False,
) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
    """Exact Ergo GQA Attention + Sandwich Norms + ERGO_MIX."""
    bsz, seq_len, hidden = x.shape
    n_q = int(cfg["num_attention_heads"])
    n_kv = int(cfg["num_key_value_heads"])
    head_dim = int(cfg["head_dim"])
    eps = float(cfg["rms_norm_eps"])
    rope_theta = float(cfg["rope_theta"])
    swa_window = int(cfg["local_attention_window"])
    global_every = int(cfg["global_attention_every_n_layers"])
    is_local = ((layer_idx + 1) % global_every) != 0

    h = rms_norm(x, attn_norm_w, eps=eps).view(bsz * seq_len, hidden)
    qkv = (h @ wqkv.float().T).view(bsz, seq_len, n_q * head_dim + 2 * n_kv * head_dim)
    q_end = n_q * head_dim
    k_end = q_end + n_kv * head_dim

    q = rms_norm(qkv[..., :q_end].view(bsz, seq_len, n_q, head_dim), q_norm_w, eps=eps)
    k = rms_norm(qkv[..., q_end:k_end].view(bsz, seq_len, n_kv, head_dim), k_norm_w, eps=eps)
    v = qkv[..., k_end:].view(bsz, seq_len, n_kv, head_dim).float()

    # metal/ergo.metal:305 applies RoPE when p.window > 0 (local layers)
    if is_local:
        q = apply_interleaved_rope(q, theta=rope_theta)
        k = apply_interleaved_rope(k, theta=rope_theta)

    rep = n_q // n_kv
    k = k.repeat_interleave(rep, dim=2)
    v = v.repeat_interleave(rep, dim=2)

    q_t = q.permute(0, 2, 1, 3)  # [B, H, S, D]
    k_t = k.permute(0, 2, 1, 3)
    v_t = v.permute(0, 2, 1, 3)

    scores = torch.matmul(q_t, k_t.transpose(-2, -1)) / math.sqrt(head_dim)
    idx = torch.arange(seq_len, device=x.device)
    diff = idx.unsqueeze(1) - idx.unsqueeze(0)
    if is_local:
        mask = (diff < 0) | (diff >= swa_window)
    else:
        mask = diff < 0
    scores = scores.masked_fill(mask.unsqueeze(0).unsqueeze(0), -1e9)
    probs = F.softmax(scores, dim=-1)
    ctx = torch.matmul(probs, v_t).permute(0, 2, 1, 3).contiguous().view(bsz * seq_len, n_q * head_dim)
    proj = (ctx @ wo.float().T).view(bsz, seq_len, hidden)
    mixed = ergo_mix(proj, post_attn_norm_w, x, post_attn_res_scale, eps=eps)
    if return_branch_only:
        return proj, mixed
    return mixed


@torch.no_grad()
def sigmoid_topk_route(
    x_2d: torch.Tensor,
    gate_kernel: torch.Tensor,
    router_bias: torch.Tensor,
    top_k: int = 8,
    scaling_factor: float = 2.8284271247461903,
    allowed_mask: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    logits = x_2d.float() @ gate_kernel.float()
    probs = torch.sigmoid(logits)
    scores = probs + router_bias.float().unsqueeze(0)
    if allowed_mask is not None:
        scores = scores.masked_fill(~allowed_mask.unsqueeze(0), -1e9)
    k = min(top_k, scores.shape[1])
    _, topk_idx = torch.topk(scores, k, dim=-1, largest=True, sorted=True)
    topk_w = probs.gather(1, topk_idx)
    topk_w = topk_w / topk_w.sum(dim=-1, keepdim=True).clamp(min=1e-20)
    topk_w = topk_w * scaling_factor
    return topk_idx, topk_w, logits


# ---------------------------------------------------------------------------
# Streaming Downloader (8-thread HTTP Range, 16 MB chunks, strict disk check)
# ---------------------------------------------------------------------------


def _read_hf_token() -> str:
    if not HF_TOKEN_PATH.exists():
        raise FileNotFoundError(f"HF token not found at {HF_TOKEN_PATH}")
    return HF_TOKEN_PATH.read_text(encoding="utf-8").strip()


def check_disk_free(path: Path, min_bytes: int = MIN_FREE_BYTES_FOR_DOWNLOAD) -> int:
    path.mkdir(parents=True, exist_ok=True)
    free = shutil.disk_usage(path).free
    if free < min_bytes:
        raise RuntimeError(f"Insufficient free space in {path}: {free / (1024**3):.2f} GB < {min_bytes / (1024**3):.1f} GB")
    return free


def _hf_resolve_url(filename: str) -> str:
    return f"https://huggingface.co/{HF_REPO}/resolve/main/{filename}"


def _head_content_length(url: str, token: str) -> int:
    req = urllib.request.Request(url, method="HEAD", headers={"Authorization": f"Bearer {token}"})
    with urllib.request.urlopen(req, timeout=60) as resp:
        cl = resp.headers.get("Content-Length")
        if cl is None:
            raise RuntimeError(f"Missing Content-Length for {url}")
        return int(cl)


def _download_chunk(url: str, token: str, start: int, end: int, out_path: Path, max_retries: int = 6) -> None:
    headers = {"Authorization": f"Bearer {token}", "Range": f"bytes={start}-{end}"}
    for attempt in range(max_retries):
        try:
            req = urllib.request.Request(url, headers=headers)
            with urllib.request.urlopen(req, timeout=120) as resp:
                data = resp.read()
            expected = end - start + 1
            if len(data) != expected:
                raise IOError(f"Short chunk {start}-{end}: got {len(data)} != {expected}")
            with open(out_path, "r+b") as f:
                f.seek(start)
                f.write(data)
            return
        except (urllib.error.HTTPError, urllib.error.URLError, IOError, TimeoutError) as exc:
            if attempt + 1 >= max_retries:
                raise RuntimeError(f"Failed chunk {start}-{end} after {max_retries} attempts: {type(exc).__name__}") from None
            sleep_s = min(60.0, (2.0 ** attempt) + random.uniform(0.1, 1.0))
            time.sleep(sleep_s)


def download_shard_range(filename: str, dest_dir: Path, n_threads: int = 8) -> Path:
    check_disk_free(dest_dir)
    dest_path = dest_dir / filename
    tmp_path = dest_dir / f"{filename}.part"
    token = _read_hf_token()
    url = _hf_resolve_url(filename)
    total_size = _head_content_length(url, token)

    if dest_path.exists() and dest_path.stat().st_size == total_size:
        return dest_path

    with open(tmp_path, "wb") as f:
        f.truncate(total_size)

    ranges = [(s, min(total_size - 1, s + CHUNK_BYTES - 1)) for s in range(0, total_size, CHUNK_BYTES)]
    t0 = time.time()
    with ThreadPoolExecutor(max_workers=n_threads) as pool:
        futs = [pool.submit(_download_chunk, url, token, s, e, tmp_path) for s, e in ranges]
        for fut in as_completed(futs):
            fut.result()

    actual_size = tmp_path.stat().st_size
    if actual_size != total_size:
        tmp_path.unlink(missing_ok=True)
        raise RuntimeError(f"Size mismatch for {filename}: {actual_size} != {total_size}")
    tmp_path.rename(dest_path)
    dt = time.time() - t0
    print(f"[download] {filename}: {total_size / (1024**3):.2f} GB in {dt:.1f}s ({total_size / (1024**2 * max(dt, 1e-3)):.1f} MB/s)", flush=True)
    return dest_path


# ---------------------------------------------------------------------------
# QA & Metrics Helpers
# ---------------------------------------------------------------------------


def eval_qa_summary(
    h_orig: torch.Tensor,
    h_comp: torch.Tensor,
    layer_type: str,
    h_hold_orig: torch.Tensor,
    h_hold_comp: torch.Tensor,
    router_orig: torch.Tensor | None = None,
    router_comp: torch.Tensor | None = None,
) -> dict[str, Any]:
    qa = evaluate_layer_outputs(
        h_orig=h_orig.detach().cpu().numpy(),
        h_comp=h_comp.detach().cpu().numpy(),
        layer_type=layer_type,
        router_logits_orig=router_orig.detach().cpu().numpy() if router_orig is not None else None,
        router_logits_comp=router_comp.detach().cpu().numpy() if router_comp is not None else None,
        h_holdout_orig=h_hold_orig.detach().cpu().numpy(),
        h_holdout_comp=h_hold_comp.detach().cpu().numpy(),
        top_k=8,
    )
    m = qa["metrics"]
    return {
        "cos_cal": round(float(m["mean_cosine_similarity"]), 6),
        "cos_hold": round(float(m.get("holdout_mean_cosine_similarity", m["mean_cosine_similarity"])), 6),
        "rel_l2": round(float(m["relative_l2_error"]), 6),
        "sqnr_db": round(float(m["sqnr_db"]), 3),
        "p999_rel_err": round(float(m["p999_rel_err"]), 6),
        "router_top8_overlap": round(float(m["router_overlap_at_8"]), 4) if "router_overlap_at_8" in m else None,
        "overfit_delta_cos": round(float(m.get("overfit_cosine_delta", 0.0)), 6),
        "passes_gate": bool(qa["passed"]),
        "failures": qa["failures"],
    }


def _match_rms(x: torch.Tensor, target_rms: float) -> torch.Tensor:
    cur = float(torch.sqrt((x.float() ** 2).mean()).item())
    if cur < 1e-12:
        return x
    return x * (target_rms / cur)


def build_token_batches_from_tokenizer(
    tok_path: Path,
    seq_len: int = 64,
    n_cal_seq: int = 16,
    n_hold_seq: int = 8,
) -> tuple[np.ndarray, np.ndarray]:
    from tokenizers import Tokenizer

    tok = Tokenizer.from_file(str(tok_path))

    def _to_arr(texts: list[str], n_seq: int) -> np.ndarray:
        stream: list[int] = []
        for t in texts:
            stream.extend(tok.encode(t).ids)
            stream.append(10)
        needed = seq_len * n_seq
        while len(stream) < needed:
            stream.extend(stream[: needed - len(stream)])
        return np.asarray(stream[:needed], dtype=np.int64).reshape(n_seq, seq_len)

    return _to_arr(get_calibration_texts(), n_cal_seq), _to_arr(get_holdout_texts(), n_hold_seq)


# ---------------------------------------------------------------------------
# Shard 1: emb_lm_head
# ---------------------------------------------------------------------------


@torch.no_grad()
def evaluate_emb_lm_head(
    tensors: dict[str, torch.Tensor],
    cal_ids: np.ndarray,
    hold_ids: np.ndarray,
    cfg: dict[str, Any],
    device: torch.device,
) -> tuple[dict[str, Any], torch.Tensor, torch.Tensor]:
    t0 = time.time()
    emb_w = tensors["tok_embeddings.weight"]  # [262144, 8192] F32 CPU
    vocab_size, hidden = emb_w.shape
    cal_flat = cal_ids.reshape(-1)
    hold_flat = hold_ids.reshape(-1)

    uniq_ids, inv = np.unique(np.concatenate([cal_flat, hold_flat]), return_inverse=True)
    uniq_t = torch.from_numpy(uniq_ids).long()
    emb_uniq = emb_w[uniq_t].to(device=device, dtype=torch.float32)

    n_cal = len(cal_flat)
    inv_t = torch.from_numpy(inv).long().to(device)
    x_cal = emb_uniq[inv_t[:n_cal]].view(*cal_ids.shape, hidden)
    x_hold = emb_uniq[inv_t[n_cal:]].view(*hold_ids.shape, hidden)

    emb_results: dict[str, Any] = {}
    for label, qt in [("BF16", "BF16"), ("Q8_0", "Q8_0"), ("Q4_K", "Q4_K")]:
        q_uniq = gpu_quant_dequant(emb_uniq, qt)
        c_cal = q_uniq[inv_t[:n_cal]].view(*cal_ids.shape, hidden)
        c_hold = q_uniq[inv_t[n_cal:]].view(*hold_ids.shape, hidden)
        emb_results[label] = eval_qa_summary(x_cal, c_cal, "non_routed", x_hold, c_hold)

    del emb_uniq

    # LM head: stream output.weight in 16,384-row chunks on A100
    out_w = tensors["output.weight"]  # BF16 [262144, 8192] CPU
    norm_w = tensors["norm.weight"].to(device=device, dtype=torch.float32)
    eps = float(cfg["rms_norm_eps"])

    x_cal_sample = rms_norm(x_cal.view(-1, hidden)[:128], norm_w, eps=eps)
    x_hold_sample = rms_norm(x_hold.view(-1, hidden)[:64], norm_w, eps=eps)
    imat_lm = (x_cal_sample * x_cal_sample).mean(dim=0).clamp(min=1e-8)

    n_c, n_h = x_cal_sample.shape[0], x_hold_sample.shape[0]
    logits_ref_c = torch.empty((n_c, vocab_size), dtype=torch.float32, device=device)
    logits_ref_h = torch.empty((n_h, vocab_size), dtype=torch.float32, device=device)
    logits_q8_c = torch.empty((n_c, vocab_size), dtype=torch.float32, device=device)
    logits_q8_h = torch.empty((n_h, vocab_size), dtype=torch.float32, device=device)
    logits_q4_c = torch.empty((n_c, vocab_size), dtype=torch.float32, device=device)
    logits_q4_h = torch.empty((n_h, vocab_size), dtype=torch.float32, device=device)
    logits_q4_out_c = torch.empty((n_c, vocab_size), dtype=torch.float32, device=device)
    logits_q4_out_h = torch.empty((n_h, vocab_size), dtype=torch.float32, device=device)

    chunk_rows = 16384
    for r0 in range(0, vocab_size, chunk_rows):
        r1 = min(vocab_size, r0 + chunk_rows)
        wc = out_w[r0:r1].to(device=device, dtype=torch.float32)

        logits_ref_c[:, r0:r1] = x_cal_sample @ wc.T
        logits_ref_h[:, r0:r1] = x_hold_sample @ wc.T

        wq8 = gpu_quant_dequant(wc, "Q8_0")
        logits_q8_c[:, r0:r1] = x_cal_sample @ wq8.T
        logits_q8_h[:, r0:r1] = x_hold_sample @ wq8.T

        wq4 = gpu_quant_dequant(wc, "Q4_K", imatrix=imat_lm, outlier_1pct_bf16=False)
        logits_q4_c[:, r0:r1] = x_cal_sample @ wq4.T
        logits_q4_h[:, r0:r1] = x_hold_sample @ wq4.T

        wq4_out = gpu_quant_dequant(wc, "Q4_K", imatrix=imat_lm, outlier_1pct_bf16=True)
        logits_q4_out_c[:, r0:r1] = x_cal_sample @ wq4_out.T
        logits_q4_out_h[:, r0:r1] = x_hold_sample @ wq4_out.T

    def _lm_metrics(lc: torch.Tensor, lh: torch.Tensor, extra_mb: float = 0.0) -> dict[str, Any]:
        m = eval_qa_summary(logits_ref_c, lc, "non_routed", logits_ref_h, lh)
        ref_t1 = logits_ref_c.argmax(dim=-1)
        cand_t1 = lc.argmax(dim=-1)
        m["top1_agreement"] = round(float((ref_t1 == cand_t1).float().mean().item()), 4)
        ref_t5 = torch.topk(logits_ref_c, 5, dim=-1).indices
        cand_t5 = torch.topk(lc, 5, dim=-1).indices
        agree5 = []
        for a, b in zip(ref_t5.tolist(), cand_t5.tolist()):
            agree5.append(len(set(a) & set(b)) / 5.0)
        m["top5_agreement"] = round(float(np.mean(agree5)), 4)
        m["extra_bytes_mb"] = round(extra_mb, 2)
        return m

    outlier_rows = max(1, round(0.01 * vocab_size))
    # Extra bytes for keeping 1% rows in BF16 (2 bytes/elem) instead of Q4_K (144/256 = 0.5625 bytes/elem)
    extra_mb = outlier_rows * hidden * (2.0 - 144.0 / 256.0) / 1e6

    lm_results = {
        "BF16": _lm_metrics(logits_ref_c, logits_ref_h, 0.0),
        "Q8_0": _lm_metrics(logits_q8_c, logits_q8_h, 0.0),
        "Q4_K": _lm_metrics(logits_q4_c, logits_q4_h, 0.0),
        "Q4_K_1pct_outlier_BF16": _lm_metrics(logits_q4_out_c, logits_q4_out_h, extra_mb),
    }
    return {
        "shard_id": "emb_lm_head",
        "elapsed_s": round(time.time() - t0, 2),
        "tok_embeddings": emb_results,
        "lm_head": lm_results,
    }, x_cal.cpu(), x_hold.cpu()


# ---------------------------------------------------------------------------
# Shard 2: Layer 0 (Dense)
# ---------------------------------------------------------------------------


@torch.no_grad()
def evaluate_dense_layer0(
    tensors: dict[str, torch.Tensor],
    x_cal_cpu: torch.Tensor,
    x_hold_cpu: torch.Tensor,
    cfg: dict[str, Any],
    device: torch.device,
) -> tuple[dict[str, Any], torch.Tensor, torch.Tensor]:
    t0 = time.time()
    p = "layers.0."
    eps = float(cfg["rms_norm_eps"])
    x_cal = x_cal_cpu.to(device)
    x_hold = x_hold_cpu.to(device)
    bsz_c, seq_c, hid = x_cal.shape
    bsz_h, seq_h, _ = x_hold.shape

    attn_norm = tensors[p + "attention_norm.weight"].to(device=device, dtype=torch.float32)
    q_norm = tensors[p + "attention.q_norm.weight"].to(device=device, dtype=torch.float32)
    k_norm = tensors[p + "attention.k_norm.weight"].to(device=device, dtype=torch.float32)
    post_attn_norm = tensors[p + "post_attention_norm.weight"].to(device=device, dtype=torch.float32)
    post_attn_res = tensors[p + "post_attention_residual.scale"].to(device=device, dtype=torch.float32)
    wqkv = tensors[p + "attention.wqkv.weight"].to(device=device, dtype=torch.float32)
    wo = tensors[p + "attention.wo.weight"].to(device=device, dtype=torch.float32)

    br_attn_c, x_attn_c = attention_forward(x_cal, attn_norm, wqkv, wo, q_norm, k_norm, post_attn_norm, post_attn_res, cfg, 0, return_branch_only=True)
    br_attn_h, x_attn_h = attention_forward(x_hold, attn_norm, wqkv, wo, q_norm, k_norm, post_attn_norm, post_attn_res, cfg, 0, return_branch_only=True)

    h_attn_2d = rms_norm(x_cal, attn_norm, eps=eps).view(-1, hid)
    imat_attn = (h_attn_2d * h_attn_2d).mean(dim=0).clamp(min=1e-8)

    attn_res: dict[str, Any] = {
        "BF16": {
            "full_block": eval_qa_summary(x_attn_c, x_attn_c, "non_routed", x_attn_h, x_attn_h),
            "branch_only": eval_qa_summary(br_attn_c, br_attn_c, "non_routed", br_attn_h, br_attn_h),
        }
    }
    for qt in ["Q8_0", "Q4_K"]:
        wqkv_q = gpu_quant_dequant(wqkv, qt, imatrix=imat_attn if qt == "Q4_K" else None)
        wo_q = gpu_quant_dequant(wo, qt)
        bc, fc = attention_forward(x_cal, attn_norm, wqkv_q, wo_q, q_norm, k_norm, post_attn_norm, post_attn_res, cfg, 0, return_branch_only=True)
        bh, fh = attention_forward(x_hold, attn_norm, wqkv_q, wo_q, q_norm, k_norm, post_attn_norm, post_attn_res, cfg, 0, return_branch_only=True)
        attn_res[qt] = {
            "full_block": eval_qa_summary(x_attn_c, fc, "non_routed", x_attn_h, fh),
            "branch_only": eval_qa_summary(br_attn_c, bc, "non_routed", br_attn_h, bh),
        }
    del wqkv, wo

    # Dense FFN
    ffn_norm = tensors[p + "ffn_norm.weight"].to(device=device, dtype=torch.float32)
    post_ffn_norm = tensors[p + "post_ffn_norm.weight"].to(device=device, dtype=torch.float32)
    post_ffn_res = tensors[p + "post_ffn_residual.scale"].to(device=device, dtype=torch.float32)
    up_w = tensors[p + "feed_forward.up.weight"].to(device=device, dtype=torch.float32)
    down_w = tensors[p + "feed_forward.down.weight"].to(device=device, dtype=torch.float32)

    fn_c = rms_norm(x_attn_c, ffn_norm, eps=eps).view(-1, hid)
    fn_h = rms_norm(x_attn_h, ffn_norm, eps=eps).view(-1, hid)

    def _ffn_fwd(x2d: torch.Tensor, x_res: torch.Tensor, up: torch.Tensor, down: torch.Tensor, bsz: int, seq: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        mid = relu2(x2d @ up.T)
        br = (mid @ down.T).view(bsz, seq, hid)
        full = ergo_mix(br, post_ffn_norm, x_res, post_ffn_res, eps=eps)
        return mid, br, full

    mid_c, br_ffn_c, out_c = _ffn_fwd(fn_c, x_attn_c, up_w, down_w, bsz_c, seq_c)
    _, br_ffn_h, out_h = _ffn_fwd(fn_h, x_attn_h, up_w, down_w, bsz_h, seq_h)

    nb32 = (mid_c.shape[1] // 32) * 32
    b32 = mid_c[:, :nb32].view(mid_c.shape[0], -1, 32)
    sparsity = {
        "frac_zero": round(float((mid_c == 0.0).float().mean().item()), 4),
        "frac_lt_1e4": round(float((mid_c.abs() < 1e-4).float().mean().item()), 4),
        "frac_lt_1e2": round(float((mid_c.abs() < 1e-2).float().mean().item()), 4),
        "block32_zero_frac": round(float((b32 == 0.0).all(dim=-1).float().mean().item()), 4),
    }

    imat_up = (fn_c * fn_c).mean(dim=0).clamp(min=1e-8)
    imat_down = (mid_c * mid_c).mean(dim=0).clamp(min=1e-8)
    del mid_c

    ffn_res: dict[str, Any] = {
        "BF16": {
            "full_block": eval_qa_summary(out_c, out_c, "non_routed", out_h, out_h),
            "branch_only": eval_qa_summary(br_ffn_c, br_ffn_c, "non_routed", br_ffn_h, br_ffn_h),
        }
    }
    for label, qt, out_bf16 in [
        ("Q8_0", "Q8_0", False),
        ("Q4_K", "Q4_K", False),
        ("Q4_K_down_1pct_outlier_BF16", "Q4_K", True),
    ]:
        up_q = gpu_quant_dequant(up_w, qt, imatrix=imat_up if qt == "Q4_K" else None)
        down_q = gpu_quant_dequant(down_w, qt, imatrix=imat_down if qt == "Q4_K" else None, outlier_1pct_bf16=out_bf16)
        _, bc, fc = _ffn_fwd(fn_c, x_attn_c, up_q, down_q, bsz_c, seq_c)
        _, bh, fh = _ffn_fwd(fn_h, x_attn_h, up_q, down_q, bsz_h, seq_h)
        ffn_res[label] = {
            "full_block": eval_qa_summary(out_c, fc, "non_routed", out_h, fh),
            "branch_only": eval_qa_summary(br_ffn_c, bc, "non_routed", br_ffn_h, bh),
        }

    return {
        "shard_id": "layer_00",
        "layer_idx": 0,
        "elapsed_s": round(time.time() - t0, 2),
        "attention": attn_res,
        "dense_ffn": ffn_res,
        "relu2_sparsity": sparsity,
    }, out_c.cpu(), out_h.cpu()


# ---------------------------------------------------------------------------
# REAM Greedy Centroid-Anchored Merging
# ---------------------------------------------------------------------------


def ream_greedy_cluster(
    sim_matrix: np.ndarray,
    saliency: np.ndarray,
    k_target: int,
) -> tuple[np.ndarray, list[list[int]]]:
    """Centroid-anchored REAM clustering: top-k_target salient experts are centroids."""
    n_exp = len(saliency)
    centroids = np.argsort(-saliency, kind="stable")[:k_target]
    centroid_set = set(int(c) for c in centroids)
    clusters: dict[int, list[int]] = {int(c): [int(c)] for c in centroids}
    for e in range(n_exp):
        if e in centroid_set:
            continue
        best_c = int(centroids[int(np.argmax(sim_matrix[e, centroids]))])
        clusters[best_c].append(e)
    ordered = [clusters[int(c)] for c in centroids]
    return centroids, ordered


# ---------------------------------------------------------------------------
# Shards 3, 22, 42, 65: Real MoE Layers (1, 20, 40, 63)
# ---------------------------------------------------------------------------


@torch.no_grad()
def evaluate_moe_layer(
    tensors: dict[str, torch.Tensor],
    layer_idx: int,
    x_bf16_cal_cpu: torch.Tensor,
    x_bf16_hold_cpu: torch.Tensor,
    x_seq_cal_cpu: torch.Tensor,
    x_seq_hold_cpu: torch.Tensor,
    cfg: dict[str, Any],
    seq_cut: float,
    device: torch.device,
) -> tuple[dict[str, Any], torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    t0 = time.time()
    p = f"layers.{layer_idx}."
    eps = float(cfg["rms_norm_eps"])
    n_exp = int(cfg["num_experts"])
    top_k = int(cfg["num_experts_per_tok"])
    scale_factor = float(cfg["moe_routed_scaling_factor"])

    x_bf16_cal = x_bf16_cal_cpu.to(device)
    x_bf16_hold = x_bf16_hold_cpu.to(device)
    x_seq_cal = x_seq_cal_cpu.to(device)
    x_seq_hold = x_seq_hold_cpu.to(device)
    bsz_c, seq_c, hid = x_bf16_cal.shape
    bsz_h, seq_h, _ = x_bf16_hold.shape
    n_tok_c = bsz_c * seq_c
    n_tok_h = bsz_h * seq_h

    # --- Axis 1: Attention ---
    attn_norm = tensors[p + "attention_norm.weight"].to(device=device, dtype=torch.float32)
    q_norm = tensors[p + "attention.q_norm.weight"].to(device=device, dtype=torch.float32)
    k_norm = tensors[p + "attention.k_norm.weight"].to(device=device, dtype=torch.float32)
    post_attn_norm = tensors[p + "post_attention_norm.weight"].to(device=device, dtype=torch.float32)
    post_attn_res = tensors[p + "post_attention_residual.scale"].to(device=device, dtype=torch.float32)
    wqkv = tensors[p + "attention.wqkv.weight"].to(device=device, dtype=torch.float32)
    wo = tensors[p + "attention.wo.weight"].to(device=device, dtype=torch.float32)

    br_attn_c, x_attn_c = attention_forward(x_bf16_cal, attn_norm, wqkv, wo, q_norm, k_norm, post_attn_norm, post_attn_res, cfg, layer_idx, return_branch_only=True)
    br_attn_h, x_attn_h = attention_forward(x_bf16_hold, attn_norm, wqkv, wo, q_norm, k_norm, post_attn_norm, post_attn_res, cfg, layer_idx, return_branch_only=True)
    x_seq_attn_c = attention_forward(x_seq_cal, attn_norm, wqkv, wo, q_norm, k_norm, post_attn_norm, post_attn_res, cfg, layer_idx)
    x_seq_attn_h = attention_forward(x_seq_hold, attn_norm, wqkv, wo, q_norm, k_norm, post_attn_norm, post_attn_res, cfg, layer_idx)

    h_attn_2d = rms_norm(x_bf16_cal, attn_norm, eps=eps).view(-1, hid)
    imat_attn = (h_attn_2d * h_attn_2d).mean(dim=0).clamp(min=1e-8)

    attn_results: dict[str, Any] = {
        "BF16": {
            "full_block": eval_qa_summary(x_attn_c, x_attn_c, "non_routed", x_attn_h, x_attn_h),
            "branch_only": eval_qa_summary(br_attn_c, br_attn_c, "non_routed", br_attn_h, br_attn_h),
        }
    }
    for qt in ["Q8_0", "Q4_K"]:
        wqkv_q = gpu_quant_dequant(wqkv, qt, imatrix=imat_attn if qt == "Q4_K" else None)
        wo_q = gpu_quant_dequant(wo, qt)
        bc, fc = attention_forward(x_bf16_cal, attn_norm, wqkv_q, wo_q, q_norm, k_norm, post_attn_norm, post_attn_res, cfg, layer_idx, return_branch_only=True)
        bh, fh = attention_forward(x_bf16_hold, attn_norm, wqkv_q, wo_q, q_norm, k_norm, post_attn_norm, post_attn_res, cfg, layer_idx, return_branch_only=True)
        attn_results[qt] = {
            "full_block": eval_qa_summary(x_attn_c, fc, "non_routed", x_attn_h, fh),
            "branch_only": eval_qa_summary(br_attn_c, bc, "non_routed", br_attn_h, bh),
        }
    del wqkv, wo

    # --- Axis 1: Shared Expert ---
    ffn_norm = tensors[p + "ffn_norm.weight"].to(device=device, dtype=torch.float32)
    post_ffn_norm = tensors[p + "post_ffn_norm.weight"].to(device=device, dtype=torch.float32)
    post_ffn_res = tensors[p + "post_ffn_residual.scale"].to(device=device, dtype=torch.float32)
    s_norm = tensors[p + "feed_forward.shared_expert_output_norm.scale"].to(device=device, dtype=torch.float32)
    s_up = tensors[p + "feed_forward.shared_up_proj"].to(device=device, dtype=torch.float32)
    s_down = tensors[p + "feed_forward.shared_down_proj"].to(device=device, dtype=torch.float32)

    fn_c = rms_norm(x_attn_c, ffn_norm, eps=eps).view(n_tok_c, hid)
    fn_h = rms_norm(x_attn_h, ffn_norm, eps=eps).view(n_tok_h, hid)
    fn_seq_c = rms_norm(x_seq_attn_c, ffn_norm, eps=eps).view(n_tok_c, hid)
    fn_seq_h = rms_norm(x_seq_attn_h, ffn_norm, eps=eps).view(n_tok_h, hid)

    def _shared_fwd(x2d: torch.Tensor, up: torch.Tensor, down: torch.Tensor) -> torch.Tensor:
        mid = relu2(x2d @ up.T)
        return rms_norm(mid @ down.T, s_norm, eps=eps)

    y_shared_c = _shared_fwd(fn_c, s_up, s_down)
    y_shared_h = _shared_fwd(fn_h, s_up, s_down)
    y_shared_seq_c = _shared_fwd(fn_seq_c, s_up, s_down)
    y_shared_seq_h = _shared_fwd(fn_seq_h, s_up, s_down)

    imat_s_up = (fn_c * fn_c).mean(dim=0).clamp(min=1e-8)
    mid_s_c = relu2(fn_c @ s_up.T)
    imat_s_down = (mid_s_c * mid_s_c).mean(dim=0).clamp(min=1e-8)
    del mid_s_c

    shared_results: dict[str, Any] = {
        "BF16": {"branch_only": eval_qa_summary(y_shared_c, y_shared_c, "non_routed", y_shared_h, y_shared_h)}
    }
    for qt in ["Q8_0", "Q4_K"]:
        su_q = gpu_quant_dequant(s_up, qt, imatrix=imat_s_up if qt == "Q4_K" else None)
        sd_q = gpu_quant_dequant(s_down, qt, imatrix=imat_s_down if qt == "Q4_K" else None)
        sc = _shared_fwd(fn_c, su_q, sd_q)
        sh = _shared_fwd(fn_h, su_q, sd_q)
        shared_results[qt] = {"branch_only": eval_qa_summary(y_shared_c, sc, "non_routed", y_shared_h, sh)}
    del s_up, s_down

    # --- Routed MoE setup ---
    gate_k = tensors[p + "feed_forward.gate_kernel"].to(device=device, dtype=torch.float32)  # [hid, E]
    r_bias = tensors[p + "feed_forward.router_bias"].to(device=device, dtype=torch.float32)  # [E]
    exp_norm = tensors[p + "feed_forward.expert_output_norm.scale"].to(device=device, dtype=torch.float32)  # [E, hid]
    up_proj_cpu = tensors[p + "feed_forward.up_proj"]      # BF16 [E, hid, inter]
    down_proj_cpu = tensors[p + "feed_forward.down_proj"]  # BF16 [E, inter, hid]
    inter_dim = up_proj_cpu.shape[2]

    fn_all = torch.cat([fn_c, fn_h], dim=0)
    topk_idx_all, topk_w_all, logits_all = sigmoid_topk_route(fn_all, gate_k, r_bias, top_k=top_k, scaling_factor=scale_factor)
    probs_all = torch.sigmoid(logits_all)

    # 128 stratified probe tokens from cal
    n_probe = min(128, n_tok_c)
    probe_idx = torch.linspace(0, n_tok_c - 1, n_probe, dtype=torch.long, device=device)
    fn_probe = fn_c[probe_idx]
    probs_probe = probs_all[probe_idx]  # [n_probe, E]

    # Build token lists per expert
    topk_idx_np = topk_idx_all.cpu().numpy()
    topk_w_np = topk_w_all.cpu().numpy()
    routed_toks: list[list[int]] = [[] for _ in range(n_exp)]
    routed_ws: list[list[float]] = [[] for _ in range(n_exp)]
    for t in range(fn_all.shape[0]):
        for j in range(top_k):
            e = int(topk_idx_np[t, j])
            routed_toks[e].append(t)
            routed_ws[e].append(float(topk_w_np[t, j]))

    # --- Pass 1: BF16 Reference + Sparsity + REAP Saliency + REAM Signature + imatrix ---
    t_p1 = time.time()
    y_moe_ref_all = torch.zeros((fn_all.shape[0], hid), dtype=torch.float32, device=device)
    reap_saliency = np.zeros(n_exp, dtype=np.float64)
    routed_counts = np.zeros(n_exp, dtype=np.int64)
    ream_sigs = torch.zeros((n_exp, n_probe, hid), dtype=torch.float16, device=device)
    imat_up_all = torch.ones((n_exp, hid), dtype=torch.float32, device=device)
    imat_down_all = torch.ones((n_exp, inter_dim), dtype=torch.float32, device=device)

    tot_mid_elems = 0
    tot_zero = 0
    tot_lt1e4 = 0
    tot_lt1e2 = 0
    tot_blk32_zero = 0
    tot_blk32 = 0

    for e in range(n_exp):
        # up_proj[e] is [hid, inter], down_proj[e] is [inter, hid]
        up_e_mat = up_proj_cpu[e].to(device=device, dtype=torch.float32)      # [hid, inter]
        down_e_mat = down_proj_cpu[e].to(device=device, dtype=torch.float32)  # [inter, hid]
        en_e = exp_norm[e]

        mid_p = relu2(fn_probe @ up_e_mat)
        y_p = rms_norm(mid_p @ down_e_mat, en_e, eps=eps)
        ream_sigs[e] = (probs_probe[:, e : e + 1] * y_p).half()

        t_list = routed_toks[e]
        if t_list:
            t_arr = torch.tensor(t_list, dtype=torch.long, device=device)
            w_arr = torch.tensor(routed_ws[e], dtype=torch.float32, device=device)
            x_e = fn_all[t_arr]
            mid_e = relu2(x_e @ up_e_mat)
            y_e = rms_norm(mid_e @ down_e_mat, en_e, eps=eps)
            y_moe_ref_all.index_add_(0, t_arr, w_arr.unsqueeze(1) * y_e)

            cal_mask = t_arr < n_tok_c
            if cal_mask.any():
                xc_e = x_e[cal_mask]
                mc_e = mid_e[cal_mask]
                yc_e = y_e[cal_mask]
                wc_e = w_arr[cal_mask]
                routed_counts[e] = int(cal_mask.sum().item())
                reap_saliency[e] = float((wc_e * torch.linalg.norm(yc_e, dim=-1)).sum().item())
                imat_up_all[e] = (xc_e * xc_e).mean(dim=0).clamp(min=1e-8)
                imat_down_all[e] = (mc_e * mc_e).mean(dim=0).clamp(min=1e-8)

                tot_mid_elems += mc_e.numel()
                tot_zero += int((mc_e == 0.0).sum().item())
                abs_m = mc_e.abs()
                tot_lt1e4 += int((abs_m < 1e-4).sum().item())
                tot_lt1e2 += int((abs_m < 1e-2).sum().item())
                nb32 = (mc_e.shape[1] // 32) * 32
                b32 = mc_e[:, :nb32].view(mc_e.shape[0], -1, 32)
                tot_blk32 += b32.shape[0] * b32.shape[1]
                tot_blk32_zero += int((b32 == 0.0).all(dim=-1).sum().item())

    sparsity = {
        "frac_zero": round(tot_zero / max(tot_mid_elems, 1), 4),
        "frac_lt_1e4": round(tot_lt1e4 / max(tot_mid_elems, 1), 4),
        "frac_lt_1e2": round(tot_lt1e2 / max(tot_mid_elems, 1), 4),
        "block32_zero_frac": round(tot_blk32_zero / max(tot_blk32, 1), 4),
        "dead_experts_cal": int(np.sum(routed_counts == 0)),
    }

    # REAM similarity: 0.5 * cos_sim(gate_logits_cal) + 0.5 * cos_sim(gate_modulated_output_on_128_probe_tokens)
    logits_cal_t = logits_all[:n_tok_c].T  # [E, n_tok_c]
    lg_norm = F.normalize(logits_cal_t, dim=1, eps=1e-12)
    s_gate = (lg_norm @ lg_norm.T).cpu().numpy()

    sig_flat = ream_sigs.view(n_exp, -1).float()
    sig_norm = F.normalize(sig_flat, dim=1, eps=1e-12)
    s_out = (sig_norm @ sig_norm.T).cpu().numpy()
    sim_matrix = 0.5 * s_gate + 0.5 * s_out
    del ream_sigs, sig_flat, sig_norm
    print(f"[layer {layer_idx}] Pass 1 done in {time.time() - t_p1:.1f}s (dead={sparsity['dead_experts_cal']})", flush=True)

    y_moe_ref_c = y_moe_ref_all[:n_tok_c]
    y_moe_ref_h = y_moe_ref_all[n_tok_c:]

    def _branch_and_full(x_a: torch.Tensor, y_sh: torch.Tensor, y_m: torch.Tensor, bsz: int, seq: int) -> tuple[torch.Tensor, torch.Tensor]:
        ffn_br = (y_sh + y_m).view(bsz, seq, hid)
        full = ergo_mix(ffn_br, post_ffn_norm, x_a, post_ffn_res, eps=eps)
        return ffn_br, full

    ffn_ref_c, full_ref_c = _branch_and_full(x_attn_c, y_shared_c, y_moe_ref_c, bsz_c, seq_c)
    ffn_ref_h, full_ref_h = _branch_and_full(x_attn_h, y_shared_h, y_moe_ref_h, bsz_h, seq_h)

    def _eval_3level(
        y_m_c: torch.Tensor,
        y_m_h: torch.Tensor,
        r_orig: torch.Tensor | None = None,
        r_comp: torch.Tensor | None = None,
    ) -> dict[str, Any]:
        fb_c, full_c = _branch_and_full(x_attn_c, y_shared_c, y_m_c, bsz_c, seq_c)
        fb_h, full_h = _branch_and_full(x_attn_h, y_shared_h, y_m_h, bsz_h, seq_h)
        m_full = eval_qa_summary(full_ref_c, full_c, "moe", full_ref_h, full_h, router_orig=r_orig, router_comp=r_comp)
        m_ffn = eval_qa_summary(ffn_ref_c, fb_c, "moe", ffn_ref_h, fb_h)
        m_routed = eval_qa_summary(y_moe_ref_c, y_m_c, "moe", y_moe_ref_h, y_m_h)
        return {
            "full_block": m_full,
            "ffn_branch": m_ffn,
            "routed_only": m_routed,
            "passes_gate": m_full["passes_gate"],
        }

    # --- Pass 2: REAP + Quantization Matrix ---
    t_p2 = time.time()
    q_variants = [
        ("BF16_BF16", "BF16", "BF16"),
        ("IQ2_XXS_Q2_K", "IQ2_XXS", "Q2_K"),
        ("IQ2_XXS_IQ2_XXS", "IQ2_XXS", "IQ2_XXS"),
    ]

    # Pre-compute REAP routing for every cut
    cut_infos: dict[float, dict[str, Any]] = {}
    for cut in PRUNE_CUTS:
        k_keep = max(top_k, int(round(n_exp * (1.0 - cut))))
        keep_idx = np.argsort(-reap_saliency, kind="stable")[:k_keep]
        allowed_mask = torch.zeros(n_exp, dtype=torch.bool, device=device)
        allowed_mask[torch.from_numpy(keep_idx).long().to(device)] = True
        ti, tw, lg = sigmoid_topk_route(fn_all, gate_k, r_bias, top_k=top_k, scaling_factor=scale_factor, allowed_mask=allowed_mask)
        ti_np = ti.cpu().numpy()
        tw_np = tw.cpu().numpy()
        rt_map: list[list[int]] = [[] for _ in range(n_exp)]
        rw_map: list[list[float]] = [[] for _ in range(n_exp)]
        for t in range(fn_all.shape[0]):
            for j in range(top_k):
                ee = int(ti_np[t, j])
                rt_map[ee].append(t)
                rw_map[ee].append(float(tw_np[t, j]))
        cut_infos[cut] = {"k_keep": k_keep, "keep_set": set(int(x) for x in keep_idx), "rt": rt_map, "rw": rw_map, "logits": lg}

    y_reap: dict[tuple[float, str], torch.Tensor] = {
        (cut, qname): torch.zeros((fn_all.shape[0], hid), dtype=torch.float32, device=device)
        for cut in PRUNE_CUTS
        for qname, _, _ in q_variants
    }

    # Also check 1% outlier BF16 on MoE down_proj for Layer 1 and Layer 20 at 0% cut
    check_outlier = layer_idx in (1, 20)
    y_out_q2k = torch.zeros_like(y_moe_ref_all) if check_outlier else None
    y_out_iq2 = torch.zeros_like(y_moe_ref_all) if check_outlier else None

    for e in range(n_exp):
        active_cuts = [c for c in PRUNE_CUTS if e in cut_infos[c]["keep_set"] and len(cut_infos[c]["rt"][e]) > 0]
        if not active_cuts:
            continue

        # Transpose to [out, in] for row-wise quantization along input dim
        up_t = up_proj_cpu[e].to(device=device, dtype=torch.float32).T.contiguous()      # [inter, hid]
        down_t = down_proj_cpu[e].to(device=device, dtype=torch.float32).T.contiguous()  # [hid, inter]
        en_e = exp_norm[e]
        im_u = imat_up_all[e]
        im_d = imat_down_all[e]

        up_q_cache = {
            "BF16": up_t,
            "IQ2_XXS": gpu_quant_dequant(up_t, "IQ2_XXS", imatrix=im_u),
        }
        down_q_cache = {
            "BF16": down_t,
            "Q2_K": gpu_quant_dequant(down_t, "Q2_K", imatrix=im_d),
            "IQ2_XXS": gpu_quant_dequant(down_t, "IQ2_XXS", imatrix=im_d),
        }

        for cut in active_cuts:
            t_arr = torch.tensor(cut_infos[cut]["rt"][e], dtype=torch.long, device=device)
            w_arr = torch.tensor(cut_infos[cut]["rw"][e], dtype=torch.float32, device=device)
            x_e = fn_all[t_arr]
            for qname, uq, dq in q_variants:
                mid_e = relu2(x_e @ up_q_cache[uq].T)
                y_e = rms_norm(mid_e @ down_q_cache[dq].T, en_e, eps=eps)
                y_reap[(cut, qname)].index_add_(0, t_arr, w_arr.unsqueeze(1) * y_e)

        if check_outlier and len(cut_infos[0.0]["rt"][e]) > 0:
            t_arr = torch.tensor(cut_infos[0.0]["rt"][e], dtype=torch.long, device=device)
            w_arr = torch.tensor(cut_infos[0.0]["rw"][e], dtype=torch.float32, device=device)
            x_e = fn_all[t_arr]
            mid_iq2 = relu2(x_e @ up_q_cache["IQ2_XXS"].T)
            d_q2k_out = gpu_quant_dequant(down_t, "Q2_K", imatrix=im_d, outlier_1pct_bf16=True)
            d_iq2_out = gpu_quant_dequant(down_t, "IQ2_XXS", imatrix=im_d, outlier_1pct_bf16=True)
            y_out_q2k.index_add_(0, t_arr, w_arr.unsqueeze(1) * rms_norm(mid_iq2 @ d_q2k_out.T, en_e, eps=eps))
            y_out_iq2.index_add_(0, t_arr, w_arr.unsqueeze(1) * rms_norm(mid_iq2 @ d_iq2_out.T, en_e, eps=eps))

    reap_results: dict[str, Any] = {}
    for cut in PRUNE_CUTS:
        cut_key = f"cut_{int(round(cut * 100)):02d}"
        reap_results[cut_key] = {"k_keep": cut_infos[cut]["k_keep"]}
        for qname, _, _ in q_variants:
            ym = y_reap[(cut, qname)]
            reap_results[cut_key][qname] = _eval_3level(
                ym[:n_tok_c], ym[n_tok_c:], r_orig=logits_all[:n_tok_c], r_comp=cut_infos[cut]["logits"][:n_tok_c]
            )

    outlier_results: dict[str, Any] = {}
    if check_outlier and y_out_q2k is not None and y_out_iq2 is not None:
        outlier_results["IQ2_XXS_Q2_K_1pct_outlier_BF16"] = _eval_3level(y_out_q2k[:n_tok_c], y_out_q2k[n_tok_c:])
        outlier_results["IQ2_XXS_IQ2_XXS_1pct_outlier_BF16"] = _eval_3level(y_out_iq2[:n_tok_c], y_out_iq2[n_tok_c:])

    del y_reap, y_out_q2k, y_out_iq2
    print(f"[layer {layer_idx}] Pass 2 (REAP) done in {time.time() - t_p2:.1f}s", flush=True)

    # --- Pass 3: REAM Direct (on x_bf16) + REAM Sequenziale (on x_ream_seq) ---
    t_p3 = time.time()

    def _run_ream_for_cut(
        cut: float,
        fn_input_all: torch.Tensor,
        s_mat: np.ndarray,
        sal: np.ndarray,
        im_u_src: torch.Tensor,
        im_d_src: torch.Tensor,
        q_list: list[tuple[str, str, str]],
    ) -> dict[str, torch.Tensor]:
        k_keep = max(top_k, int(round(n_exp * (1.0 - cut))))
        centroids, clusters = ream_greedy_cluster(s_mat, sal, k_keep)

        gk_m = torch.empty((hid, k_keep), dtype=torch.float32, device=device)
        rb_m = torch.empty(k_keep, dtype=torch.float32, device=device)
        for ci, cl in enumerate(clusters):
            ws = np.maximum(sal[cl], 1e-12)
            ws = ws / np.sum(ws)
            ws_t = torch.tensor(ws, dtype=torch.float32, device=device)
            cl_t = torch.tensor(cl, dtype=torch.long, device=device)
            gk_m[:, ci] = (gate_k[:, cl_t] * ws_t.unsqueeze(0)).sum(dim=1)
            rb_m[ci] = (r_bias[cl_t] * ws_t).sum()

        ti, tw, _ = sigmoid_topk_route(fn_input_all, gk_m, rb_m, top_k=top_k, scaling_factor=scale_factor)
        ti_np = ti.cpu().numpy()
        tw_np = tw.cpu().numpy()
        rt_m: list[list[int]] = [[] for _ in range(k_keep)]
        rw_m: list[list[float]] = [[] for _ in range(k_keep)]
        for t in range(fn_input_all.shape[0]):
            for j in range(top_k):
                cc = int(ti_np[t, j])
                rt_m[cc].append(t)
                rw_m[cc].append(float(tw_np[t, j]))

        y_outs = {qn: torch.zeros((fn_input_all.shape[0], hid), dtype=torch.float32, device=device) for qn, _, _ in q_list}
        for ci, cl in enumerate(clusters):
            if not rt_m[ci]:
                continue
            ws = np.maximum(sal[cl], 1e-12)
            ws = ws / np.sum(ws)

            up_m = torch.zeros((inter_dim, hid), dtype=torch.float32, device=device)
            down_m = torch.zeros((hid, inter_dim), dtype=torch.float32, device=device)
            en_m = torch.zeros(hid, dtype=torch.float32, device=device)
            imu_m = torch.zeros(hid, dtype=torch.float32, device=device)
            imd_m = torch.zeros(inter_dim, dtype=torch.float32, device=device)

            for e_idx, w_val in zip(cl, ws):
                wf = float(w_val)
                up_m += wf * up_proj_cpu[e_idx].to(device=device, dtype=torch.float32).T
                down_m += wf * down_proj_cpu[e_idx].to(device=device, dtype=torch.float32).T
                en_m += wf * exp_norm[e_idx]
                imu_m += wf * im_u_src[e_idx]
                imd_m += wf * im_d_src[e_idx]

            t_arr = torch.tensor(rt_m[ci], dtype=torch.long, device=device)
            w_arr = torch.tensor(rw_m[ci], dtype=torch.float32, device=device)
            x_e = fn_input_all[t_arr]

            up_cache: dict[str, torch.Tensor] = {}
            down_cache: dict[str, torch.Tensor] = {}
            for qn, uq, dq in q_list:
                if uq not in up_cache:
                    up_cache[uq] = up_m if uq == "BF16" else gpu_quant_dequant(up_m, uq, imatrix=imu_m)
                if dq not in down_cache:
                    down_cache[dq] = down_m if dq == "BF16" else gpu_quant_dequant(down_m, dq, imatrix=imd_m)
                mid_e = relu2(x_e @ up_cache[uq].T)
                y_e = rms_norm(mid_e @ down_cache[dq].T, en_m, eps=eps)
                y_outs[qn].index_add_(0, t_arr, w_arr.unsqueeze(1) * y_e)
        return y_outs

    ream_direct_results: dict[str, Any] = {}
    for cut in PRUNE_CUTS:
        cut_key = f"cut_{int(round(cut * 100)):02d}"
        if cut == 0.0:
            ream_direct_results[cut_key] = reap_results[cut_key]
            continue
        k_keep = max(top_k, int(round(n_exp * (1.0 - cut))))
        y_outs = _run_ream_for_cut(cut, fn_all, sim_matrix, reap_saliency, imat_up_all, imat_down_all, q_variants)
        ream_direct_results[cut_key] = {"k_keep": k_keep}
        for qname, _, _ in q_variants:
            ym = y_outs[qname]
            ream_direct_results[cut_key][qname] = _eval_3level(ym[:n_tok_c], ym[n_tok_c:])

    # REAM Sequenziale: recompute stats on x_seq_attn and evaluate vs BF16 layer l on x_seq_attn
    fn_seq_all = torch.cat([fn_seq_c, fn_seq_h], dim=0)
    ti_sq, tw_sq, lg_sq = sigmoid_topk_route(fn_seq_all, gate_k, r_bias, top_k=top_k, scaling_factor=scale_factor)
    probs_sq_probe = torch.sigmoid(lg_sq[probe_idx])
    ti_sq_np = ti_sq.cpu().numpy()
    tw_sq_np = tw_sq.cpu().numpy()

    rt_sq: list[list[int]] = [[] for _ in range(n_exp)]
    rw_sq: list[list[float]] = [[] for _ in range(n_exp)]
    for t in range(fn_seq_all.shape[0]):
        for j in range(top_k):
            ee = int(ti_sq_np[t, j])
            rt_sq[ee].append(t)
            rw_sq[ee].append(float(tw_sq_np[t, j]))

    y_seq_bf16_all = torch.zeros((fn_seq_all.shape[0], hid), dtype=torch.float32, device=device)
    sal_sq = np.zeros(n_exp, dtype=np.float64)
    sigs_sq = torch.zeros((n_exp, n_probe, hid), dtype=torch.float16, device=device)
    imu_sq = torch.ones((n_exp, hid), dtype=torch.float32, device=device)
    imd_sq = torch.ones((n_exp, inter_dim), dtype=torch.float32, device=device)

    for e in range(n_exp):
        up_e_mat = up_proj_cpu[e].to(device=device, dtype=torch.float32)
        down_e_mat = down_proj_cpu[e].to(device=device, dtype=torch.float32)
        en_e = exp_norm[e]

        mid_p = relu2(fn_seq_c[probe_idx] @ up_e_mat)
        y_p = rms_norm(mid_p @ down_e_mat, en_e, eps=eps)
        sigs_sq[e] = (probs_sq_probe[:, e : e + 1] * y_p).half()

        if rt_sq[e]:
            t_arr = torch.tensor(rt_sq[e], dtype=torch.long, device=device)
            w_arr = torch.tensor(rw_sq[e], dtype=torch.float32, device=device)
            x_e = fn_seq_all[t_arr]
            mid_e = relu2(x_e @ up_e_mat)
            y_e = rms_norm(mid_e @ down_e_mat, en_e, eps=eps)
            y_seq_bf16_all.index_add_(0, t_arr, w_arr.unsqueeze(1) * y_e)
            cm = t_arr < n_tok_c
            if cm.any():
                sal_sq[e] = float((w_arr[cm] * torch.linalg.norm(y_e[cm], dim=-1)).sum().item())
                imu_sq[e] = (x_e[cm] * x_e[cm]).mean(dim=0).clamp(min=1e-8)
                imd_sq[e] = (mid_e[cm] * mid_e[cm]).mean(dim=0).clamp(min=1e-8)

    lg_sq_n = F.normalize(lg_sq[:n_tok_c].T, dim=1, eps=1e-12)
    sig_sq_n = F.normalize(sigs_sq.view(n_exp, -1).float(), dim=1, eps=1e-12)
    sim_sq = 0.5 * (lg_sq_n @ lg_sq_n.T).cpu().numpy() + 0.5 * (sig_sq_n @ sig_sq_n.T).cpu().numpy()
    del sigs_sq, sig_sq_n

    y_seq_comp_outs = _run_ream_for_cut(
        seq_cut, fn_seq_all, sim_sq, sal_sq, imu_sq, imd_sq, [("IQ2_XXS_Q2_K", "IQ2_XXS", "Q2_K")]
    )
    ym_sq = y_seq_comp_outs["IQ2_XXS_Q2_K"]

    fb_seq_ref_c, full_seq_ref_c = _branch_and_full(x_seq_attn_c, y_shared_seq_c, y_seq_bf16_all[:n_tok_c], bsz_c, seq_c)
    fb_seq_ref_h, full_seq_ref_h = _branch_and_full(x_seq_attn_h, y_shared_seq_h, y_seq_bf16_all[n_tok_c:], bsz_h, seq_h)
    fb_seq_cmp_c, full_seq_cmp_c = _branch_and_full(x_seq_attn_c, y_shared_seq_c, ym_sq[:n_tok_c], bsz_c, seq_c)
    fb_seq_cmp_h, full_seq_cmp_h = _branch_and_full(x_seq_attn_h, y_shared_seq_h, ym_sq[n_tok_c:], bsz_h, seq_h)

    ream_seq_res = {
        "seq_cut_pct": int(round(seq_cut * 100)),
        "full_block": eval_qa_summary(full_seq_ref_c, full_seq_cmp_c, "moe", full_seq_ref_h, full_seq_cmp_h),
        "ffn_branch": eval_qa_summary(fb_seq_ref_c, fb_seq_cmp_c, "moe", fb_seq_ref_h, fb_seq_cmp_h),
        "routed_only": eval_qa_summary(y_seq_bf16_all[:n_tok_c], ym_sq[:n_tok_c], "moe", y_seq_bf16_all[n_tok_c:], ym_sq[n_tok_c:]),
    }

    # Match RMS scale when propagating to next sampled layer
    target_rms_c = float(torch.sqrt((full_ref_c ** 2).mean()).item())
    target_rms_h = float(torch.sqrt((full_ref_h ** 2).mean()).item())
    next_seq_c = _match_rms(full_seq_cmp_c, target_rms_c)
    next_seq_h = _match_rms(full_seq_cmp_h, target_rms_h)

    print(f"[layer {layer_idx}] Pass 3 (REAM) done in {time.time() - t_p3:.1f}s", flush=True)

    return {
        "shard_id": f"layer_{layer_idx:02d}",
        "layer_idx": layer_idx,
        "elapsed_s": round(time.time() - t0, 2),
        "axis1_attention": attn_results,
        "axis1_shared_expert": shared_results,
        "relu2_sparsity": sparsity,
        "axis2_reap": reap_results,
        "axis2_ream_direct": ream_direct_results,
        "axis2_ream_sequential": ream_seq_res,
        "axis1_down_1pct_outlier": outlier_results,
    }, full_ref_c.cpu(), full_ref_h.cpu(), next_seq_c.cpu(), next_seq_h.cpu()


# ---------------------------------------------------------------------------
# Recipe GB Projections (via audit/phase0_budget.py)
# ---------------------------------------------------------------------------


def build_recipe_projections() -> list[dict[str, Any]]:
    candidates = [
        ("R1_hybrid_edge205_cent154_Q8attn_Q4K", {"tok_embeddings": "Q8_0", "lm_head": "Q4_K", "attention": "Q8_0", "layer0_dense": "Q8_0", "shared_experts": "Q4_K"}, 205, 154, "Q2_K", "IQ2_XXS", True, False),
        ("R2_edge205_cent154_Q4K_all_nonrouted", {"tok_embeddings": "Q4_K", "lm_head": "Q4_K", "attention": "Q4_K", "layer0_dense": "Q4_K", "shared_experts": "Q4_K"}, 205, 154, "Q2_K", "IQ2_XXS", True, True),
        ("R3_edge205_cent154_Q8attn_Q2K_all", {"tok_embeddings": "Q8_0", "lm_head": "Q4_K", "attention": "Q8_0", "layer0_dense": "Q8_0", "shared_experts": "Q4_K"}, 205, 154, "Q2_K", "Q2_K", True, False),
        ("R4_edge205_cent141_Q8attn_Q2K_all", {"tok_embeddings": "Q8_0", "lm_head": "Q4_K", "attention": "Q8_0", "layer0_dense": "Q8_0", "shared_experts": "Q4_K"}, 205, 141, "Q2_K", "Q2_K", True, False),
        ("R5_edge205_cent128_Q8attn_Q2K_all", {"tok_embeddings": "Q8_0", "lm_head": "Q4_K", "attention": "Q8_0", "layer0_dense": "Q8_0", "shared_experts": "Q4_K"}, 205, 128, "Q2_K", "Q2_K", True, False),
        ("R6_ds4_baseline_unpruned_F32emb", {"tok_embeddings": "F32", "lm_head": "BF16", "attention": "BF16", "layer0_dense": "BF16", "shared_experts": "BF16"}, 256, 256, "Q2_K", "Q2_K", False, False),
    ]
    out: list[dict[str, Any]] = []
    for name, nr, ek, ck, ed, cd, ol, o0 in candidates:
        est = estimate_recipe_bytes(nr, ek, ck, ed, cd, outlier_1pct_lm_head=ol, outlier_1pct_l0_down=o0)
        out.append({
            "name": name,
            "non_routed": nr,
            "edge_k": ek,
            "central_k": ck,
            "edge_down": ed,
            "central_down": cd,
            "total_gb": est["total_gb"],
            "total_gib": est["total_gib"],
            "fits_195_gb": est["fits_195_gb"],
        })
    return out


# ---------------------------------------------------------------------------
# Main Runner
# ---------------------------------------------------------------------------


def run_real_tournament(
    cache_dir: Path,
    output_dir: Path,
    config_path: Path,
    n_threads: int = 8,
    resume: bool = False,
) -> dict[str, Any]:
    from safetensors.torch import load_file

    t_start = time.time()
    cache_dir.mkdir(parents=True, exist_ok=True)
    output_dir.mkdir(parents=True, exist_ok=True)
    cfg = json.loads(config_path.read_text(encoding="utf-8"))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    assert device.type == "cuda", "CUDA GPU required for a100_tournament.py"

    tok_path = cache_dir / "tokenizer.json"
    if not tok_path.exists():
        download_shard_range("tokenizer.json", cache_dir, n_threads=1)
    cal_ids, hold_ids = build_token_batches_from_tokenizer(tok_path, seq_len=64, n_cal_seq=16, n_hold_seq=8)

    shard_results: dict[str, Any] = {}
    x_bf16_c: torch.Tensor | None = None
    x_bf16_h: torch.Tensor | None = None
    x_seq_c: torch.Tensor | None = None
    x_seq_h: torch.Tensor | None = None

    for spec in REAL_SHARDS:
        sid = spec["id"]
        ckpt_json = output_dir / f"ckpt_{sid}.json"
        ckpt_pt = output_dir / f"acts_{sid}.pt"
        if resume and ckpt_json.exists() and ckpt_pt.exists():
            print(f"[resume] loading {sid} from checkpoint", flush=True)
            shard_results[sid] = json.loads(ckpt_json.read_text(encoding="utf-8"))
            acts = torch.load(ckpt_pt, map_location="cpu", weights_only=True)
            x_bf16_c = acts["x_bf16_c"]
            x_bf16_h = acts["x_bf16_h"]
            x_seq_c = acts.get("x_seq_c", x_bf16_c)
            x_seq_h = acts.get("x_seq_h", x_bf16_h)
            continue

        shard_path = download_shard_range(spec["filename"], cache_dir, n_threads=n_threads)
        try:
            tensors = load_file(str(shard_path), device="cpu")
            if spec["kind"] == "emb_lm_head":
                res, x_bf16_c, x_bf16_h = evaluate_emb_lm_head(tensors, cal_ids, hold_ids, cfg, device)
                x_seq_c, x_seq_h = x_bf16_c.clone(), x_bf16_h.clone()
            elif spec["kind"] == "dense":
                assert x_bf16_c is not None and x_bf16_h is not None
                res, x_bf16_c, x_bf16_h = evaluate_dense_layer0(tensors, x_bf16_c, x_bf16_h, cfg, device)
                x_seq_c, x_seq_h = x_bf16_c.clone(), x_bf16_h.clone()
            else:
                assert x_bf16_c is not None and x_bf16_h is not None and x_seq_c is not None and x_seq_h is not None
                res, x_bf16_c, x_bf16_h, x_seq_c, x_seq_h = evaluate_moe_layer(
                    tensors, int(spec["layer_idx"]), x_bf16_c, x_bf16_h, x_seq_c, x_seq_h, cfg, float(spec["seq_cut"]), device
                )
            del tensors
            gc.collect()
            torch.cuda.empty_cache()

            shard_results[sid] = res
            ckpt_json.write_text(json.dumps(res, indent=2), encoding="utf-8")
            torch.save({"x_bf16_c": x_bf16_c, "x_bf16_h": x_bf16_h, "x_seq_c": x_seq_c, "x_seq_h": x_seq_h}, ckpt_pt)
        finally:
            if shard_path.exists():
                shard_path.unlink()
                free_gb = shutil.disk_usage(cache_dir).free / (1024**3)
                print(f"[cleanup] deleted {spec['filename']}, free={free_gb:.1f} GB", flush=True)

    parity_file = output_dir / "quant_parity.json"
    quant_parity = json.loads(parity_file.read_text(encoding="utf-8")) if parity_file.exists() else None
    summary = {
        "mode": "real",
        "gpu": torch.cuda.get_device_name(0),
        "elapsed_total_s": round(time.time() - t_start, 2),
        "calibration": {"mix": "0.0:0.3:0.7", "cal_shape": list(cal_ids.shape), "hold_shape": list(hold_ids.shape)},
        "quant_parity": quant_parity,
        "shards": shard_results,
        "recipe_projections": build_recipe_projections(),
    }
    out_file = output_dir / "a100_tournament_results.json"
    out_file.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"[done] saved {out_file} in {summary['elapsed_total_s']}s", flush=True)
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="FASE 2 real 6-layer tournament on Colab A100.")
    parser.add_argument("--mode", choices=["real"], default="real")
    parser.add_argument("--cache-dir", type=Path, default=DEFAULT_CACHE_DIR)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG_PATH)
    parser.add_argument("--threads", type=int, default=8)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    run_real_tournament(args.cache_dir, args.output_dir, args.config, n_threads=args.threads, resume=args.resume)


if __name__ == "__main__":
    main()
