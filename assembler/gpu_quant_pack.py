"""Vectorized PyTorch (CUDA + CPU) GGUF v3 binary packer for Ergo quantization.

Produces exact GGUF v3 binary bytes for:
- F32 (type 0)
- BF16 (type 30)
- Q8_0 (type 8, 32-element blocks, 34 bytes/block)
- Q4_K (type 12, 256-element super-blocks, 144 bytes/block)
- Q2_K (type 10, 256-element super-blocks, 84 bytes/block)
- IQ2_XXS (type 16, 256-element super-blocks, 66 bytes/block)

and optionally returns the exact dequantized float32 tensor in the same call.
All block-packing operations are 100% vectorized in PyTorch (no Python loops
over blocks or elements).
"""

from __future__ import annotations

import numpy as np
import torch

# Exact iq2xxs_grid[256] from /tmp/ds4-runtime/ds4.c & gguf-tools/quants.c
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

_IQ2_CACHE: dict[torch.device, tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = {}


def _get_iq2_tables(device: torch.device) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Return `(grid_f32 [256, 8], grid_sq_f32 [256, 8], sign_bits [7])` on `device`."""
    cached = _IQ2_CACHE.get(device)
    if cached is None:
        rows = [[float((g >> (8 * j)) & 0xFF) for j in range(8)] for g in _IQ2XXS_GRID_U64]
        grid = torch.tensor(rows, dtype=torch.float32, device=device)
        sign_weights = torch.tensor([1, 2, 4, 8, 16, 32, 64], dtype=torch.int32, device=device)
        cached = (grid, grid * grid, sign_weights)
        _IQ2_CACHE[device] = cached
    return cached


def _validate_quant_shape(w: torch.Tensor, block_size: int) -> tuple[tuple[int, ...], int, int]:
    if w.ndim < 1:
        raise ValueError(f"Expected tensor with at least 1 dimension, got {w.ndim}")
    orig_shape = tuple(w.shape)
    ncols = int(orig_shape[-1])
    if ncols <= 0 or ncols % block_size != 0:
        raise ValueError(f"Last dimension {ncols} must be a positive multiple of {block_size}")
    nrows = int(w.numel() // ncols)
    return orig_shape, nrows, ncols


def _prepare_imatrix(
    imatrix: torch.Tensor | None,
    device: torch.device,
    nrows: int,
    ncols: int,
    n_sb: int,
    sub_shape: tuple[int, ...],
) -> torch.Tensor | None:
    if imatrix is None:
        return None
    imp = imatrix.detach().to(device=device, dtype=torch.float32).clamp(min=1e-12)
    if imp.numel() == ncols:
        return imp.reshape(1, n_sb, *sub_shape)
    if imp.numel() == nrows * ncols:
        return imp.reshape(nrows, n_sb, *sub_shape)
    raise ValueError(f"imatrix has {imp.numel()} elements; expected {ncols} or {nrows * ncols}")


@torch.no_grad()
def _wls_qkx(
    x: torch.Tensor,
    weights: torch.Tensor,
    q_max: int,
    n_iter: int = 3,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Vectorized weighted least-squares fit for sub-block `(scale, min)` with `0..q_max`."""
    x_min = x.amin(dim=-1, keepdim=True).clamp(max=0.0)
    x_max = x.amax(dim=-1, keepdim=True)
    span = (x_max - x_min).clamp(min=0.0)
    base_scale = span / float(q_max)
    m_init = (-x_min).clamp(min=0.0)

    sw = weights.sum(dim=-1, keepdim=True).clamp(min=1e-30)
    sx = (weights * x).sum(dim=-1, keepdim=True)

    # Multi-start over initial scale multipliers (vectorized across all blocks)
    best_err = torch.full_like(base_scale, float("inf"))
    scale = base_scale.clone()
    m_val = m_init.clone()
    for mult in (0.75, 0.9, 1.0, 1.15, 1.35):
        s_c = base_scale * mult
        inv_s = torch.where(s_c > 1e-30, 1.0 / s_c.clamp(min=1e-30), torch.zeros_like(s_c))
        q = torch.clamp(torch.round((x + m_init) * inv_s), 0.0, float(q_max))
        wq = weights * q
        sq = wq.sum(dim=-1, keepdim=True)
        sq2 = (wq * q).sum(dim=-1, keepdim=True)
        sqx = (wq * x).sum(dim=-1, keepdim=True)
        det = sw * sq2 - sq * sq
        valid = det > 1e-30
        s_new = torch.where(valid, (sw * sqx - sq * sx) / det.clamp(min=1e-30), s_c)
        m_new = torch.where(valid, -(sq2 * sx - sq * sqx) / det.clamp(min=1e-30), m_init)
        neg_m = m_new < 0.0
        if neg_m.any():
            m_new = torch.where(neg_m, torch.zeros_like(m_new), m_new)
            s_new = torch.where(neg_m & (sq2 > 1e-30), sqx / sq2.clamp(min=1e-30), s_new)
        s_new = torch.where(s_new > 0.0, s_new, s_c).clamp(min=0.0)
        m_new = torch.where(s_new > 0.0, m_new, m_init).clamp(min=0.0)
        diff = s_new * q - m_new - x
        err = (weights * diff * diff).sum(dim=-1, keepdim=True)
        better = err < best_err
        best_err = torch.where(better, err, best_err)
        scale = torch.where(better, s_new, scale)
        m_val = torch.where(better, m_new, m_val)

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
def pack_f32(w: torch.Tensor) -> tuple[bytes, torch.Tensor]:
    """Pack tensor as little-endian F32 (GGUF type 0) and return `(bytes, float32_tensor)`."""
    w_f32 = w.detach().to(dtype=torch.float32).contiguous()
    raw = w_f32.cpu().numpy().astype("<f4", copy=False).tobytes()
    return raw, w_f32


@torch.no_grad()
def pack_bf16(w: torch.Tensor) -> tuple[bytes, torch.Tensor]:
    """Pack tensor as little-endian BF16 (GGUF type 30) and return `(bytes, dequant_f32)`."""
    w_bf16 = w.detach().to(dtype=torch.bfloat16).contiguous()
    raw = w_bf16.cpu().view(torch.uint16).numpy().astype("<u2", copy=False).tobytes()
    return raw, w_bf16.to(dtype=torch.float32)


@torch.no_grad()
def pack_q8_0(w: torch.Tensor, return_dequant: bool = True) -> tuple[bytes, torch.Tensor | None]:
    """Pack tensor as Q8_0 (GGUF type 8, 32-elem blocks, 34 bytes/block)."""
    orig_shape, nrows, ncols = _validate_quant_shape(w, 32)
    if nrows == 0:
        deq = torch.empty(orig_shape, dtype=torch.float32, device=w.device) if return_dequant else None
        return b"", deq

    n_blocks = nrows * (ncols // 32)
    x = w.detach().to(dtype=torch.float32).reshape(n_blocks, 32)
    amax = x.abs().amax(dim=-1, keepdim=True)
    d_f16 = (amax / 127.0).to(torch.float16)
    d = d_f16.to(torch.float32)
    inv_d = torch.where(d > 0.0, 1.0 / d.clamp(min=1e-30), torch.zeros_like(d))
    q = torch.clamp(torch.round(x * inv_d), -127.0, 127.0)

    d_u8 = d_f16.view(torch.uint8).reshape(n_blocks, 2)
    q_u8 = q.to(torch.int8).view(torch.uint8).reshape(n_blocks, 32)
    packed = torch.cat([d_u8, q_u8], dim=-1)
    raw = packed.cpu().numpy().tobytes()

    deq = (q * d).reshape(orig_shape) if return_dequant else None
    return raw, deq


@torch.no_grad()
def pack_q4_k(
    w: torch.Tensor,
    imatrix: torch.Tensor | None = None,
    return_dequant: bool = True,
) -> tuple[bytes, torch.Tensor | None]:
    """Pack tensor as Q4_K (GGUF type 12, 256-elem super-blocks, 144 bytes/block)."""
    orig_shape, nrows, ncols = _validate_quant_shape(w, 256)
    if nrows == 0:
        deq = torch.empty(orig_shape, dtype=torch.float32, device=w.device) if return_dequant else None
        return b"", deq

    n_sb = ncols // 256
    n_blocks = nrows * n_sb
    x_4d = w.detach().to(dtype=torch.float32).reshape(nrows, n_sb, 8, 32)
    qw = _prepare_imatrix(imatrix, w.device, nrows, ncols, n_sb, (8, 32))
    if qw is not None:
        sigma2 = 2.0 * (x_4d * x_4d).mean(dim=(-2, -1), keepdim=True)
        weights_4d = (qw * torch.sqrt(sigma2 + x_4d * x_4d)).expand(nrows, n_sb, 8, 32)
    else:
        av_x = torch.sqrt((x_4d * x_4d).mean(dim=-1, keepdim=True))
        weights_4d = (av_x + x_4d.abs()).clamp(min=1e-12)

    x = x_4d.reshape(n_blocks, 8, 32)
    weights = weights_4d.reshape(n_blocks, 8, 32)
    scale, m_val = _wls_qkx(x, weights, q_max=15, n_iter=3)

    d_f16 = (scale.amax(dim=-2, keepdim=True) / 63.0).to(torch.float16)
    m_f16 = (m_val.amax(dim=-2, keepdim=True) / 63.0).to(torch.float16)
    d_block = d_f16.to(torch.float32)
    m_block = m_f16.to(torch.float32)

    inv_db = torch.where(d_block > 0.0, 1.0 / d_block.clamp(min=1e-30), torch.zeros_like(d_block))
    inv_mb = torch.where(m_block > 0.0, 1.0 / m_block.clamp(min=1e-30), torch.zeros_like(m_block))
    ls = torch.clamp(torch.round(scale * inv_db), 0.0, 63.0)
    lm = torch.clamp(torch.round(m_val * inv_mb), 0.0, 63.0)

    dd = d_block * ls
    dm = m_block * lm
    inv_dd = torch.where(dd > 0.0, 1.0 / dd.clamp(min=1e-30), torch.zeros_like(dd))
    q = torch.clamp(torch.round((x + dm) * inv_dd), 0.0, 15.0)

    # Pack 144-byte block: [d(2), dmin(2), scales(12), qs(128)]
    d_u8 = d_f16.view(torch.uint8).reshape(n_blocks, 2)
    m_u8 = m_f16.view(torch.uint8).reshape(n_blocks, 2)
    ls_u8 = ls.squeeze(-1).to(torch.uint8)
    lm_u8 = lm.squeeze(-1).to(torch.uint8)
    sc_0_3 = (ls_u8[:, :4] & 0x3F) | ((ls_u8[:, 4:] >> 4) << 6)
    sc_4_7 = (lm_u8[:, :4] & 0x3F) | ((lm_u8[:, 4:] >> 4) << 6)
    sc_8_11 = (ls_u8[:, 4:] & 0x0F) | ((lm_u8[:, 4:] & 0x0F) << 4)

    q_u8 = q.to(torch.uint8).reshape(n_blocks, 4, 2, 32)
    qs_u8 = (q_u8[:, :, 0, :] | (q_u8[:, :, 1, :] << 4)).reshape(n_blocks, 128)
    packed = torch.cat([d_u8, m_u8, sc_0_3, sc_4_7, sc_8_11, qs_u8], dim=-1)
    raw = packed.cpu().numpy().tobytes()

    deq = (dd * q - dm).reshape(orig_shape) if return_dequant else None
    return raw, deq


@torch.no_grad()
def pack_q2_k(
    w: torch.Tensor,
    imatrix: torch.Tensor | None = None,
    return_dequant: bool = True,
) -> tuple[bytes, torch.Tensor | None]:
    """Pack tensor as Q2_K (GGUF type 10, 256-elem super-blocks, 84 bytes/block)."""
    orig_shape, nrows, ncols = _validate_quant_shape(w, 256)
    if nrows == 0:
        deq = torch.empty(orig_shape, dtype=torch.float32, device=w.device) if return_dequant else None
        return b"", deq

    n_sb = ncols // 256
    n_blocks = nrows * n_sb
    x_4d = w.detach().to(dtype=torch.float32).reshape(nrows, n_sb, 16, 16)
    qw = _prepare_imatrix(imatrix, w.device, nrows, ncols, n_sb, (16, 16))
    if qw is not None:
        sigma2 = (x_4d * x_4d).mean(dim=(-2, -1), keepdim=True)
        weights_4d = (qw * torch.sqrt(sigma2 + x_4d * x_4d)).expand(nrows, n_sb, 16, 16)
    else:
        weights_4d = x_4d.abs().clamp(min=1e-12)

    x = x_4d.reshape(n_blocks, 16, 16)
    weights = weights_4d.reshape(n_blocks, 16, 16)
    scale, m_val = _wls_qkx(x, weights, q_max=3, n_iter=4)

    d_f16 = (scale.amax(dim=-2, keepdim=True) / 15.0).to(torch.float16)
    m_f16 = (m_val.amax(dim=-2, keepdim=True) / 15.0).to(torch.float16)
    d_block = d_f16.to(torch.float32)
    m_block = m_f16.to(torch.float32)

    inv_db = torch.where(d_block > 0.0, 1.0 / d_block.clamp(min=1e-30), torch.zeros_like(d_block))
    inv_mb = torch.where(m_block > 0.0, 1.0 / m_block.clamp(min=1e-30), torch.zeros_like(m_block))
    ls = torch.clamp(torch.round(scale * inv_db), 0.0, 15.0)
    lm = torch.clamp(torch.round(m_val * inv_mb), 0.0, 15.0)

    dd = d_block * ls
    dm = m_block * lm
    inv_dd = torch.where(dd > 0.0, 1.0 / dd.clamp(min=1e-30), torch.zeros_like(dd))
    q = torch.clamp(torch.round((x + dm) * inv_dd), 0.0, 3.0)

    # Pack 84-byte block: [scales(16), qs(64), d(2), dmin(2)]
    scales_u8 = (ls.squeeze(-1).to(torch.uint8) & 0x0F) | (
        (lm.squeeze(-1).to(torch.uint8) & 0x0F) << 4
    )
    q_u8 = q.to(torch.uint8).reshape(n_blocks, 2, 4, 32)
    qs_u8 = (
        q_u8[:, :, 0, :]
        | (q_u8[:, :, 1, :] << 2)
        | (q_u8[:, :, 2, :] << 4)
        | (q_u8[:, :, 3, :] << 6)
    ).reshape(n_blocks, 64)
    d_u8 = d_f16.view(torch.uint8).reshape(n_blocks, 2)
    m_u8 = m_f16.view(torch.uint8).reshape(n_blocks, 2)

    packed = torch.cat([scales_u8, qs_u8, d_u8, m_u8], dim=-1)
    raw = packed.cpu().numpy().tobytes()

    deq = (dd * q - dm).reshape(orig_shape) if return_dequant else None
    return raw, deq


@torch.no_grad()
def pack_iq2_xxs(
    w: torch.Tensor,
    imatrix: torch.Tensor | None = None,
    chunk_rows: int = 512,
    return_dequant: bool = True,
) -> tuple[bytes, torch.Tensor | None]:
    """Pack tensor as IQ2_XXS (GGUF type 16, 256-elem super-blocks, 66 bytes/block)."""
    orig_shape, nrows, ncols = _validate_quant_shape(w, 256)
    if nrows == 0:
        deq = torch.empty(orig_shape, dtype=torch.float32, device=w.device) if return_dequant else None
        return b"", deq
    if chunk_rows <= 0:
        raise ValueError(f"chunk_rows must be positive, got {chunk_rows}")

    grid, grid_sq, sign_weights = _get_iq2_tables(w.device)
    grid_t = grid.T
    grid_sq_t = grid_sq.T

    n_sb = ncols // 256
    w_2d = w.detach().to(dtype=torch.float32).reshape(nrows, ncols)
    qw_full = _prepare_imatrix(imatrix, w.device, nrows, ncols, n_sb, (8, 4, 8))
    qw_is_per_row = qw_full is not None and qw_full.shape[0] == nrows

    out = torch.empty((nrows, ncols), dtype=torch.float32, device=w.device) if return_dequant else None
    packed_chunks: list[np.ndarray] = []

    for r0 in range(0, nrows, chunk_rows):
        r1 = min(nrows, r0 + chunk_rows)
        rc = r1 - r0
        n_blocks = rc * n_sb
        x = w_2d[r0:r1].reshape(rc, n_sb, 8, 4, 8)
        sigma2 = (x * x).mean(dim=(-3, -2, -1), keepdim=True)
        if qw_full is not None:
            qw_slice = qw_full[r0:r1] if qw_is_per_row else qw_full
            weight = qw_slice * torch.sqrt(sigma2 + x * x)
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

        xval = x * sign_vec

        m_groups = rc * n_sb * 8
        wx_g = ((weight * xval).reshape(-1, 8) @ grid_t).view(m_groups, 4, 256)
        w_g2 = (weight.reshape(-1, 8) @ grid_sq_t).view(m_groups, 4, 256)

        s_init = (xval.abs().amax(dim=(-2, -1)).view(m_groups, 1, 1) / 43.0).clamp(min=1e-12)
        best_err = torch.full((m_groups,), float("inf"), dtype=torch.float32, device=w.device)
        s = s_init.clone()
        for mult in (0.65, 0.85, 1.0, 1.2, 1.4):
            s_c = s_init * mult
            min_score, _ = ((s_c * s_c) * w_g2 - (2.0 * s_c) * wx_g).min(dim=-1)
            err = min_score.sum(dim=-1)
            better = err < best_err
            best_err = torch.where(better, err, best_err)
            s = torch.where(better.view(m_groups, 1, 1), s_c, s)

        for _ in range(4):
            score = (s * s) * w_g2 - (2.0 * s) * wx_g
            g_idx = score.argmin(dim=-1, keepdim=True)
            sum_wxg = wx_g.gather(-1, g_idx).squeeze(-1).sum(dim=-1)
            sum_wg2 = w_g2.gather(-1, g_idx).squeeze(-1).sum(dim=-1)
            s = (sum_wxg / sum_wg2.clamp(min=1e-30)).clamp(min=0.0).view(m_groups, 1, 1)

        s_sb = s.view(rc, n_sb, 8)
        max_db = s_sb.amax(dim=-1, keepdim=True)
        d_f16 = (max_db / 3.875).to(torch.float16)
        d = d_f16.to(torch.float32)
        inv_d = torch.where(d > 0.0, 1.0 / d.clamp(min=1e-30), torch.zeros_like(d))
        ls = torch.clamp(torch.round(4.0 * s_sb * inv_d - 0.5), 0.0, 15.0)
        db = d * (0.5 + ls) * 0.25

        db_g = db.view(m_groups, 1, 1)
        g_idx = ((db_g * db_g) * w_g2 - (2.0 * db_g) * wx_g).argmin(dim=-1)  # [m_groups, 4]

        # Pack 66-byte block: [d(2), 8 * (grid_idx[4](4B) + signs_and_scale(4B))]
        is_neg_7 = (sign_vec[..., :7] < 0.0).to(torch.int32)
        s_idx = (is_neg_7 * sign_weights).sum(dim=-1, dtype=torch.int32).reshape(n_blocks, 8, 4)
        ls_i32 = ls.to(torch.int32).reshape(n_blocks, 8)
        q2_1 = (
            s_idx[:, :, 0]
            | (s_idx[:, :, 1] << 7)
            | (s_idx[:, :, 2] << 14)
            | (s_idx[:, :, 3] << 21)
            | (ls_i32 << 28)
        ).to(torch.int32)
        q2_1_u8 = q2_1.view(torch.uint8).reshape(n_blocks, 8, 4)
        g_idx_u8 = g_idx.reshape(n_blocks, 8, 4).to(torch.uint8)
        qs_u8 = torch.cat([g_idx_u8, q2_1_u8], dim=-1).reshape(n_blocks, 64)
        d_u8 = d_f16.view(torch.uint8).reshape(n_blocks, 2)
        packed_chunk = torch.cat([d_u8, qs_u8], dim=-1)
        packed_chunks.append(packed_chunk.cpu().numpy())

        if out is not None:
            q_vecs = grid[g_idx].view(rc, n_sb, 8, 4, 8)
            deq = db.unsqueeze(-1).unsqueeze(-1) * sign_vec * q_vecs
            out[r0:r1] = deq.reshape(rc, ncols)

    if len(packed_chunks) == 1:
        raw = packed_chunks[0].tobytes()
    else:
        raw = np.concatenate(packed_chunks, axis=0).tobytes()

    deq_out = out.reshape(orig_shape) if out is not None else None
    return raw, deq_out


@torch.no_grad()
def pack_tensor(
    w: torch.Tensor,
    qtype_name: str,
    imatrix: torch.Tensor | None = None,
    return_dequant: bool = True,
) -> tuple[bytes, torch.Tensor | None]:
    """Dispatch GGUF packing by `qtype_name` (`F32`, `BF16`, `Q8_0`, `Q4_K`, `Q2_K`, `IQ2_XXS`)."""
    name = qtype_name.strip().upper()
    if name == "F32":
        raw, deq = pack_f32(w)
        return raw, (deq if return_dequant else None)
    if name == "BF16":
        raw, deq = pack_bf16(w)
        return raw, (deq if return_dequant else None)
    if name == "Q8_0":
        return pack_q8_0(w, return_dequant=return_dequant)
    if name == "Q4_K":
        return pack_q4_k(w, imatrix=imatrix, return_dequant=return_dequant)
    if name == "Q2_K":
        return pack_q2_k(w, imatrix=imatrix, return_dequant=return_dequant)
    if name == "IQ2_XXS":
        return pack_iq2_xxs(w, imatrix=imatrix, return_dequant=return_dequant)
    raise ValueError(f"Unsupported qtype_name: {qtype_name!r}")
