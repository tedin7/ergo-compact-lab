"""Faithful block quantize+dequantize simulators for GGUF/ds4 formats.

Supports both PyTorch (CPU/CUDA fp32/bf16 when torch is installed) and NumPy
CPU fallback so unit tests and CPU-only environments run cleanly.
"""

from __future__ import annotations

from dataclasses import dataclass
import ctypes
import math
from pathlib import Path
import shutil
import subprocess
from typing import Any, Optional, Tuple

import numpy as np

try:
    import torch  # type: ignore
except ImportError:
    torch = None  # type: ignore


@dataclass(frozen=True)
class QTypeSpec:
    name: str
    block_size: int
    type_size: int
    ds4q_id: int


QTYPE_SPECS = {
    "F32": QTypeSpec("F32", 1, 4, 0),
    "BF16": QTypeSpec("BF16", 1, 2, 30),
    "Q8_0": QTypeSpec("Q8_0", 32, 34, 8),
    "Q4_K": QTypeSpec("Q4_K", 256, 144, 12),
    "Q2_K": QTypeSpec("Q2_K", 256, 84, 10),
    "IQ2_XXS": QTypeSpec("IQ2_XXS", 256, 66, 16),
}


@dataclass
class OutlierQuantResult:
    weight: Any
    nbytes: int
    base_nbytes: int
    outlier_nbytes: int
    svd_nbytes: int
    outlier_indices: Any


def _is_torch(x: Any) -> bool:
    return torch is not None and isinstance(x, torch.Tensor)


def _pad_last_dim_np(x: np.ndarray, block_size: int) -> Tuple[np.ndarray, int]:
    ncols = x.shape[-1]
    rem = ncols % block_size
    if rem == 0:
        return x, ncols
    pad = block_size - rem
    pad_width = [(0, 0)] * (x.ndim - 1) + [(0, pad)]
    return np.pad(x, pad_width, mode="constant", constant_values=0.0), ncols


def _pad_last_dim_torch(x: Any, block_size: int) -> Tuple[Any, int]:
    ncols = x.shape[-1]
    rem = ncols % block_size
    if rem == 0:
        return x, ncols
    pad = block_size - rem
    return torch.nn.functional.pad(x, (0, pad)), ncols


def quantized_nbytes(shape: Tuple[int, ...], qtype: str) -> int:
    """Exact GGUF/quants.c byte size for a tensor of given shape."""
    spec = QTYPE_SPECS[qtype]
    if len(shape) == 0:
        return spec.type_size
    ncols = shape[-1]
    nrows = math.prod(shape[:-1]) if len(shape) > 1 else 1
    nblocks = (ncols + spec.block_size - 1) // spec.block_size
    return nrows * nblocks * spec.type_size


def _fp16_round_np(x: np.ndarray) -> np.ndarray:
    return x.astype(np.float16).astype(np.float32)


def _fp16_round_torch(x: Any) -> Any:
    return x.to(torch.float16).to(torch.float32)


def _prepare_imatrix_np(
    imatrix: Optional[np.ndarray], shape: Tuple[int, ...], padded_cols: int
) -> Optional[np.ndarray]:
    if imatrix is None:
        return None
    imp = np.asarray(imatrix, dtype=np.float32)
    if imp.ndim == 1:
        if imp.shape[0] != shape[-1]:
            raise ValueError(f"imatrix length {imp.shape[0]} != ncols {shape[-1]}")
        imp = np.maximum(imp, 1e-12)
        if padded_cols != shape[-1]:
            imp = np.pad(imp, (0, padded_cols - shape[-1]), mode="constant", constant_values=1e-12)
        return np.broadcast_to(imp, (*shape[:-1], padded_cols))
    if imp.shape != shape:
        imp = np.broadcast_to(imp, shape)
    if padded_cols != shape[-1]:
        pad_width = [(0, 0)] * (imp.ndim - 1) + [(0, padded_cols - shape[-1])]
        imp = np.pad(imp, pad_width, mode="constant", constant_values=0.0)
    return np.maximum(imp, 1e-12)


def _prepare_imatrix_torch(
    imatrix: Any, shape: Tuple[int, ...], padded_cols: int, device: Any
) -> Any:
    if imatrix is None:
        return None
    if not isinstance(imatrix, torch.Tensor):
        imp = torch.as_tensor(imatrix, dtype=torch.float32, device=device)
    else:
        imp = imatrix.to(device=device, dtype=torch.float32)
    if imp.ndim == 1:
        imp = imp.view(*([1] * (len(shape) - 1)), -1).expand(shape)
    elif tuple(imp.shape) != tuple(shape):
        imp = imp.expand(shape)
    if padded_cols != shape[-1]:
        imp = torch.nn.functional.pad(imp, (0, padded_cols - shape[-1]))
    return imp.clamp_min(1e-12)


# ---------------------------------------------------------------------------
# NumPy block quantize+dequantize kernels
# ---------------------------------------------------------------------------


def _q8_0_np(x: np.ndarray) -> np.ndarray:
    xp, orig_cols = _pad_last_dim_np(x.astype(np.float32, copy=False), 32)
    blocks = xp.reshape(-1, 32)
    amax = np.max(np.abs(blocks), axis=1, keepdims=True)
    d = _fp16_round_np(amax / 127.0)
    inv_d = np.divide(1.0, d, out=np.zeros_like(d), where=d > 0.0)
    q = np.clip(np.round(blocks * inv_d), -127.0, 127.0)
    deq = (q * d).reshape(*xp.shape)
    return deq[..., :orig_cols]


def _q4_k_np(x: np.ndarray, imatrix: Optional[np.ndarray] = None) -> np.ndarray:
    xp, orig_cols = _pad_last_dim_np(x.astype(np.float32, copy=False), 256)
    if imatrix is not None:
        imp = np.asarray(imatrix, dtype=np.float32)
        if imp.ndim == 1 and imp.shape[0] != x.shape[-1]:
            raise ValueError(f"imatrix length {imp.shape[0]} != ncols {x.shape[-1]}")
    # Super-blocks of 256 = 8 sub-blocks of 32
    sb = xp.reshape(-1, 8, 32)

    xmin = np.minimum(np.min(sb, axis=2), 0.0)
    xmax = np.max(sb, axis=2)
    scales = (xmax - xmin) / 15.0
    mins = -xmin

    max_scale = np.max(scales, axis=1, keepdims=True)
    max_min = np.max(mins, axis=1, keepdims=True)
    d_block = _fp16_round_np(max_scale / 63.0)
    dmin_block = _fp16_round_np(max_min / 63.0)

    inv_d = np.divide(1.0, d_block, out=np.zeros_like(d_block), where=d_block > 0.0)
    inv_dm = np.divide(1.0, dmin_block, out=np.zeros_like(dmin_block), where=dmin_block > 0.0)

    ls = np.clip(np.round(scales * inv_d), 0.0, 63.0)
    lm = np.clip(np.round(mins * inv_dm), 0.0, 63.0)

    dd = (d_block * ls)[..., None]
    dm = (dmin_block * lm)[..., None]
    inv_dd = np.divide(1.0, dd, out=np.zeros_like(dd), where=dd > 0.0)
    q = np.clip(np.round((sb + dm) * inv_dd), 0.0, 15.0)
    deq = (dd * q - dm).reshape(*xp.shape)
    return deq[..., :orig_cols]


def _q2_k_np(x: np.ndarray, imatrix: Optional[np.ndarray] = None) -> np.ndarray:
    xp, orig_cols = _pad_last_dim_np(x.astype(np.float32, copy=False), 256)
    imp = _prepare_imatrix_np(imatrix, x.shape, xp.shape[-1])
    # Super-blocks of 256 = 16 sub-blocks of 16
    sb = xp.reshape(-1, 16, 16)
    w = imp.reshape(-1, 16, 16) if imp is not None else None

    xmin = np.minimum(np.min(sb, axis=2), 0.0)
    xmax = np.max(sb, axis=2)
    scales = (xmax - xmin) / 3.0
    mins = -xmin

    # Hoist loop-invariant weighted sums out of the 2-step WLS refinement
    if w is None:
        sw = np.float32(16.0)
        sx = np.sum(sb, axis=2)
    else:
        sw = np.sum(w, axis=2)
        sx = np.sum(w * sb, axis=2)

    # 2-step weighted least squares refinement per sub-block (matches qkx3 spirit)
    for _ in range(2):
        dd0 = scales[..., None]
        dm0 = mins[..., None]
        inv_dd0 = np.divide(1.0, dd0, out=np.zeros_like(dd0), where=dd0 > 1e-12)
        q0 = np.clip(np.round((sb + dm0) * inv_dd0), 0.0, 3.0)
        if w is None:
            sq = np.sum(q0, axis=2)
            sq2 = np.sum(q0 * q0, axis=2)
            sqx = np.sum(q0 * sb, axis=2)
        else:
            wq0 = w * q0
            sq = np.sum(wq0, axis=2)
            sq2 = np.sum(wq0 * q0, axis=2)
            sqx = np.sum(wq0 * sb, axis=2)
        det = sw * sq2 - sq * sq
        valid = det > 1e-12
        new_scale = np.where(valid, np.divide(sw * sqx - sq * sx, det, out=np.zeros_like(det), where=valid), scales)
        new_min = np.where(valid, (new_scale * sq - sx) / np.maximum(sw, 1e-12), mins)
        scales = np.maximum(new_scale, 0.0)
        mins = np.maximum(new_min, 0.0)

    d_block = _fp16_round_np(np.max(scales, axis=1, keepdims=True) / 15.0)
    dmin_block = _fp16_round_np(np.max(mins, axis=1, keepdims=True) / 15.0)
    inv_d = np.divide(1.0, d_block, out=np.zeros_like(d_block), where=d_block > 0.0)
    inv_dm = np.divide(1.0, dmin_block, out=np.zeros_like(dmin_block), where=dmin_block > 0.0)

    ls = np.clip(np.round(scales * inv_d), 0.0, 15.0)
    lm = np.clip(np.round(mins * inv_dm), 0.0, 15.0)

    dd = (d_block * ls)[..., None]
    dm = (dmin_block * lm)[..., None]
    inv_dd = np.divide(1.0, dd, out=np.zeros_like(dd), where=dd > 0.0)
    q = np.clip(np.round((sb + dm) * inv_dd), 0.0, 3.0)
    deq = (dd * q - dm).reshape(*xp.shape)
    return deq[..., :orig_cols]


def _iq2_xxs_np(x: np.ndarray, imatrix: Optional[np.ndarray] = None) -> np.ndarray:
    """IQ2_XXS simulation: 256-elem super-block, 8 groups of 32, 4-bit group scale + 2-bit symmetric levels."""
    xp, orig_cols = _pad_last_dim_np(x.astype(np.float32, copy=False), 256)
    imp = _prepare_imatrix_np(imatrix, x.shape, xp.shape[-1])
    # 8 groups of 32
    grp = xp.reshape(-1, 8, 32)

    # Initial group scale from weighted RMS or max (skip allocating ones_like when imatrix is None)
    if imp is None:
        rms = np.sqrt(np.mean(grp * grp, axis=2))
    else:
        w = imp.reshape(-1, 8, 32)
        rms = np.sqrt(np.sum(w * grp * grp, axis=2) / np.maximum(np.sum(w, axis=2), 1e-12))
    g_scale = np.maximum(rms / 1.5, np.max(np.abs(grp), axis=2) / 3.0)

    # Quantize group scales to 4-bit (0..15) with fp16 super-block scale d
    d_block = _fp16_round_np(np.max(g_scale, axis=1, keepdims=True) / 15.0)
    inv_d = np.divide(1.0, d_block, out=np.zeros_like(d_block), where=d_block > 0.0)
    ls = np.clip(np.round(g_scale * inv_d), 0.0, 15.0)
    eff_scale = (d_block * ls)[..., None]  # (B, 8, 1)

    # Exact closed-form nearest level in {-3, -1, 1, 3} (midpoints {-2, 0, +2}, ties to lower index)
    # without materializing 4x 4D candidate/error tensors.
    half_inv_eff = np.divide(np.float32(0.5), eff_scale, out=np.zeros_like(eff_scale), where=eff_scale > 0.0)
    lv = np.ceil(grp * half_inv_eff)
    np.clip(lv, np.float32(-1.0), np.float32(2.0), out=lv)
    lv *= np.float32(2.0)
    lv -= np.float32(1.0)
    lv *= eff_scale
    deq = lv.reshape(*xp.shape)
    return deq[..., :orig_cols]


# ---------------------------------------------------------------------------
# PyTorch block quantize+dequantize kernels (CPU/CUDA)
# ---------------------------------------------------------------------------


def _q8_0_torch(x: Any) -> Any:
    xp, orig_cols = _pad_last_dim_torch(x.to(torch.float32), 32)
    blocks = xp.reshape(-1, 32)
    amax = blocks.abs().amax(dim=1, keepdim=True)
    d = _fp16_round_torch(amax / 127.0)
    inv_d = torch.where(d > 0.0, 1.0 / d, torch.zeros_like(d))
    q = torch.round(blocks * inv_d).clamp(-127.0, 127.0)
    deq = (q * d).reshape(*xp.shape)
    return deq[..., :orig_cols].to(x.dtype)


def _q4_k_torch(x: Any, imatrix: Any = None) -> Any:
    xp, orig_cols = _pad_last_dim_torch(x.to(torch.float32), 256)
    _ = _prepare_imatrix_torch(imatrix, tuple(x.shape), xp.shape[-1], x.device)
    sb = xp.reshape(-1, 8, 32)
    xmin = sb.amin(dim=2).clamp_max(0.0)
    xmax = sb.amax(dim=2)
    scales = (xmax - xmin) / 15.0
    mins = -xmin

    d_block = _fp16_round_torch(scales.amax(dim=1, keepdim=True) / 63.0)
    dmin_block = _fp16_round_torch(mins.amax(dim=1, keepdim=True) / 63.0)
    inv_d = torch.where(d_block > 0.0, 1.0 / d_block, torch.zeros_like(d_block))
    inv_dm = torch.where(dmin_block > 0.0, 1.0 / dmin_block, torch.zeros_like(dmin_block))

    ls = torch.round(scales * inv_d).clamp(0.0, 63.0)
    lm = torch.round(mins * inv_dm).clamp(0.0, 63.0)

    dd = (d_block * ls).unsqueeze(-1)
    dm = (dmin_block * lm).unsqueeze(-1)
    inv_dd = torch.where(dd > 0.0, 1.0 / dd, torch.zeros_like(dd))
    q = torch.round((sb + dm) * inv_dd).clamp(0.0, 15.0)
    deq = (dd * q - dm).reshape(*xp.shape)
    return deq[..., :orig_cols].to(x.dtype)


def _q2_k_torch(x: Any, imatrix: Any = None) -> Any:
    xp, orig_cols = _pad_last_dim_torch(x.to(torch.float32), 256)
    imp = _prepare_imatrix_torch(imatrix, tuple(x.shape), xp.shape[-1], x.device)
    sb = xp.reshape(-1, 16, 16)
    w = imp.reshape(-1, 16, 16) if imp is not None else torch.ones_like(sb)

    xmin = sb.amin(dim=2).clamp_max(0.0)
    xmax = sb.amax(dim=2)
    scales = (xmax - xmin) / 3.0
    mins = -xmin

    sw = w.sum(dim=2)
    for _ in range(2):
        dd0 = scales.unsqueeze(-1)
        dm0 = mins.unsqueeze(-1)
        inv_dd0 = torch.where(dd0 > 1e-12, 1.0 / dd0, torch.zeros_like(dd0))
        q0 = torch.round((sb + dm0) * inv_dd0).clamp(0.0, 3.0)
        sq = (w * q0).sum(dim=2)
        sq2 = (w * q0 * q0).sum(dim=2)
        sx = (w * sb).sum(dim=2)
        sqx = (w * q0 * sb).sum(dim=2)
        det = sw * sq2 - sq * sq
        valid = det > 1e-12
        safe_det = torch.where(valid, det, torch.ones_like(det))
        new_scale = torch.where(valid, (sw * sqx - sq * sx) / safe_det, scales)
        new_min = torch.where(valid, (new_scale * sq - sx) / sw.clamp_min(1e-12), mins)
        scales = new_scale.clamp_min(0.0)
        mins = new_min.clamp_min(0.0)

    d_block = _fp16_round_torch(scales.amax(dim=1, keepdim=True) / 15.0)
    dmin_block = _fp16_round_torch(mins.amax(dim=1, keepdim=True) / 15.0)
    inv_d = torch.where(d_block > 0.0, 1.0 / d_block, torch.zeros_like(d_block))
    inv_dm = torch.where(dmin_block > 0.0, 1.0 / dmin_block, torch.zeros_like(dmin_block))

    ls = torch.round(scales * inv_d).clamp(0.0, 15.0)
    lm = torch.round(mins * inv_dm).clamp(0.0, 15.0)

    dd = (d_block * ls).unsqueeze(-1)
    dm = (dmin_block * lm).unsqueeze(-1)
    inv_dd = torch.where(dd > 0.0, 1.0 / dd, torch.zeros_like(dd))
    q = torch.round((sb + dm) * inv_dd).clamp(0.0, 3.0)
    deq = (dd * q - dm).reshape(*xp.shape)
    return deq[..., :orig_cols].to(x.dtype)


def _iq2_xxs_torch(x: Any, imatrix: Any = None) -> Any:
    xp, orig_cols = _pad_last_dim_torch(x.to(torch.float32), 256)
    imp = _prepare_imatrix_torch(imatrix, tuple(x.shape), xp.shape[-1], x.device)
    grp = xp.reshape(-1, 8, 32)
    w = imp.reshape(-1, 8, 32) if imp is not None else torch.ones_like(grp)

    levels = torch.tensor([-3.0, -1.0, 1.0, 3.0], dtype=torch.float32, device=x.device)
    rms = torch.sqrt((w * grp * grp).sum(dim=2) / w.sum(dim=2).clamp_min(1e-12))
    g_scale = torch.maximum(rms / 1.5, grp.abs().amax(dim=2) / 3.0)

    d_block = _fp16_round_torch(g_scale.amax(dim=1, keepdim=True) / 15.0)
    inv_d = torch.where(d_block > 0.0, 1.0 / d_block, torch.zeros_like(d_block))
    ls = torch.round(g_scale * inv_d).clamp(0.0, 15.0)
    eff_scale = (d_block * ls).unsqueeze(-1)

    cand = eff_scale.unsqueeze(-1) * levels.view(1, 1, 1, 4)
    best = (grp.unsqueeze(-1) - cand).square().argmin(dim=-1)
    deq = (eff_scale * levels[best]).reshape(*xp.shape)
    return deq[..., :orig_cols].to(x.dtype)


def _bf16_round_np(x: np.ndarray) -> np.ndarray:
    f32 = x.astype(np.float32, copy=False)
    u32 = f32.view(np.uint32)
    rounded = (u32 + 0x7FFF + ((u32 >> 16) & 1)) & 0xFFFF0000
    return rounded.view(np.float32)


def quantize_dequantize(
    w: Any,
    qtype: str,
    imatrix: Optional[Any] = None,
    return_nbytes: bool = False,
) -> Any:
    """Quantize and immediately dequantize a weight tensor for simulation."""
    if qtype not in QTYPE_SPECS:
        raise ValueError(f"Unsupported qtype: {qtype}")
    nbytes = quantized_nbytes(tuple(w.shape), qtype)

    if _is_torch(w):
        if qtype == "F32":
            out = w.to(torch.float32)
        elif qtype == "BF16":
            out = w.to(torch.bfloat16).to(w.dtype)
        elif qtype == "Q8_0":
            out = _q8_0_torch(w)
        elif qtype == "Q4_K":
            out = _q4_k_torch(w, imatrix)
        elif qtype == "Q2_K":
            out = _q2_k_torch(w, imatrix)
        elif qtype == "IQ2_XXS":
            out = _iq2_xxs_torch(w, imatrix)
        else:
            raise ValueError(qtype)
        return (out, nbytes) if return_nbytes else out

    arr = np.asarray(w, dtype=np.float32)
    imp = None if imatrix is None else np.asarray(imatrix, dtype=np.float32)
    if qtype == "F32":
        out = arr
    elif qtype == "BF16":
        out = _bf16_round_np(arr)
    elif qtype == "Q8_0":
        out = _q8_0_np(arr)
    elif qtype == "Q4_K":
        out = _q4_k_np(arr, imp)
    elif qtype == "Q2_K":
        out = _q2_k_np(arr, imp)
    elif qtype == "IQ2_XXS":
        out = _iq2_xxs_np(arr, imp)
    else:
        raise ValueError(qtype)
    return (out, nbytes) if return_nbytes else out


def quantize_with_outlier_split(
    w: Any,
    qtype: str,
    outlier_frac: float = 0.01,
    svd_rank: int = 0,
    imatrix: Optional[Any] = None,
) -> OutlierQuantResult:
    """Isolate top `outlier_frac` rows in BF16, quantize the rest, + optional SVD residual."""
    if w.ndim != 2:
        raise ValueError(f"Expected 2D matrix for outlier split, got shape {w.shape}")
    nrows, ncols = w.shape
    k = max(1, int(round(nrows * outlier_frac))) if outlier_frac > 0.0 else 0
    k = min(k, nrows)

    if _is_torch(w):
        w_f = w.to(torch.float32)
        if imatrix is not None:
            imp = _prepare_imatrix_torch(imatrix, (nrows, ncols), ncols, w.device)
            row_scores = (w_f.square() * imp).sum(dim=1)
        else:
            row_scores = w_f.square().sum(dim=1)
        if k > 0:
            _, top_idx = torch.topk(row_scores, k, largest=True, sorted=False)
            mask = torch.ones(nrows, dtype=torch.bool, device=w.device)
            mask[top_idx] = False
            rest_idx = torch.nonzero(mask, as_tuple=False).squeeze(1)
        else:
            top_idx = torch.empty(0, dtype=torch.long, device=w.device)
            rest_idx = torch.arange(nrows, dtype=torch.long, device=w.device)

        out = torch.empty_like(w_f)
        outlier_nbytes = k * ncols * 2
        if k > 0:
            out[top_idx] = w_f[top_idx].to(torch.bfloat16).to(torch.float32)

        rest_w = w_f[rest_idx]
        rest_imp = imatrix[rest_idx] if (imatrix is not None and getattr(imatrix, "ndim", 1) == 2) else imatrix
        rest_q, base_nbytes = quantize_dequantize(rest_w, qtype, imatrix=rest_imp, return_nbytes=True)

        svd_nbytes = 0
        if svd_rank > 0 and rest_w.shape[0] > 0:
            r = min(svd_rank, rest_w.shape[0], ncols)
            residual = rest_w - rest_q
            u, s, vh = torch.linalg.svd(residual, full_matrices=False)
            u_r = u[:, :r].to(torch.bfloat16).to(torch.float32)
            v_r = (s[:r, None] * vh[:r, :]).to(torch.bfloat16).to(torch.float32)
            rest_q = rest_q + u_r @ v_r
            svd_nbytes = (rest_w.shape[0] * r + r * ncols) * 2

        out[rest_idx] = rest_q
        return OutlierQuantResult(
            weight=out.to(w.dtype),
            nbytes=base_nbytes + outlier_nbytes + svd_nbytes,
            base_nbytes=base_nbytes,
            outlier_nbytes=outlier_nbytes,
            svd_nbytes=svd_nbytes,
            outlier_indices=top_idx,
        )

    arr = np.asarray(w, dtype=np.float32)
    if imatrix is not None:
        imp = _prepare_imatrix_np(np.asarray(imatrix, dtype=np.float32), (nrows, ncols), ncols)
        row_scores = np.sum((arr * arr) * imp, axis=1)
    else:
        row_scores = np.sum(arr * arr, axis=1)

    if k > 0:
        top_idx = np.argpartition(row_scores, -k)[-k:]
        mask = np.ones(nrows, dtype=bool)
        mask[top_idx] = False
        rest_idx = np.nonzero(mask)[0]
    else:
        top_idx = np.empty(0, dtype=np.int64)
        rest_idx = np.arange(nrows, dtype=np.int64)

    out = np.empty_like(arr)
    outlier_nbytes = k * ncols * 2
    if k > 0:
        out[top_idx] = _bf16_round_np(arr[top_idx])

    rest_w = arr[rest_idx]
    rest_imp = None
    if imatrix is not None:
        imp_arr = np.asarray(imatrix, dtype=np.float32)
        rest_imp = imp_arr[rest_idx] if imp_arr.ndim == 2 else imp_arr

    rest_q, base_nbytes = quantize_dequantize(rest_w, qtype, imatrix=rest_imp, return_nbytes=True)

    svd_nbytes = 0
    if svd_rank > 0 and rest_w.shape[0] > 0:
        r = min(svd_rank, rest_w.shape[0], ncols)
        residual = rest_w - rest_q
        u, s, vt = np.linalg.svd(residual, full_matrices=False)
        u_r = _bf16_round_np(u[:, :r])
        v_r = _bf16_round_np(s[:r, None] * vt[:r, :])
        rest_q = rest_q + u_r @ v_r
        svd_nbytes = (rest_w.shape[0] * r + r * ncols) * 2

    out[rest_idx] = rest_q
    return OutlierQuantResult(
        weight=out,
        nbytes=base_nbytes + outlier_nbytes + svd_nbytes,
        base_nbytes=base_nbytes,
        outlier_nbytes=outlier_nbytes,
        svd_nbytes=svd_nbytes,
        outlier_indices=top_idx,
    )


def load_quants_c_lib(
    quants_c_path: str | Path = "/tmp/ds4-runtime/gguf-tools/quants.c",
    build_dir: str | Path = "/tmp/ergo-compact-lab/tournament/_build",
) -> Optional[ctypes.CDLL]:
    """Compile (into build_dir) and load quants.c via ctypes if available."""
    src = Path(quants_c_path)
    if not src.is_file():
        return None
    cc = shutil.which("cc") or shutil.which("gcc")
    if cc is None:
        return None
    bdir = Path(build_dir)
    bdir.mkdir(parents=True, exist_ok=True)
    so_path = bdir / "libds4quants.so"
    if not so_path.exists() or so_path.stat().st_mtime < src.stat().st_mtime:
        cmd = [cc, "-O3", "-shared", "-fPIC", "-std=c11", str(src), "-lm", "-o", str(so_path)]
        res = subprocess.run(cmd, capture_output=True, text=True)
        if res.returncode != 0:
            return None
    lib = ctypes.CDLL(str(so_path))
    lib.ds4q_row_size.argtypes = [ctypes.c_int, ctypes.c_int64]
    lib.ds4q_row_size.restype = ctypes.c_size_t
    lib.ds4q_block_size.argtypes = [ctypes.c_int]
    lib.ds4q_block_size.restype = ctypes.c_int64
    lib.ds4q_quantize_init.argtypes = [ctypes.c_int]
    lib.ds4q_quantize_init.restype = None
    lib.ds4q_quantize_chunk.argtypes = [
        ctypes.c_int,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_int64,
        ctypes.c_int64,
        ctypes.c_int64,
        ctypes.c_void_p,
    ]
    lib.ds4q_quantize_chunk.restype = ctypes.c_size_t
    return lib
