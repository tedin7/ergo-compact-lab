"""Bit-packing & quality parity tests for assembler/gpu_quant_pack.py."""

from __future__ import annotations

import ctypes
from pathlib import Path
import shutil
import subprocess
import sys

import numpy as np
import pytest
import torch

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from assembler.build_compact_gguf import (
    QTYPE_BF16,
    QTYPE_F32,
    QTYPE_IQ2_XXS,
    QTYPE_Q2_K,
    QTYPE_Q4_K,
    QTYPE_Q8_0,
    QuantsEncoder,
    qtype_nbytes,
)
from assembler.gpu_quant_pack import (
    pack_bf16,
    pack_f32,
    pack_iq2_xxs,
    pack_q2_k,
    pack_q4_k,
    pack_q8_0,
    pack_tensor,
)

# Independent C dequantizer matching /tmp/ds4-runtime/metal/ergo.metal & ds4.c
_C_DEQUANT_SRC = r"""
#include <stdint.h>
#include <string.h>

static float f16_to_f32(uint16_t bits) {
    const uint32_t w = (uint32_t)bits << 16;
    const uint32_t sign = w & UINT32_C(0x80000000);
    const uint32_t two_w = w + w;
    const uint32_t exp_offset = UINT32_C(0xE0) << 23;
    const float exp_scale = 0x1.0p-112f;
    uint32_t norm_bits = (two_w >> 4) + exp_offset;
    float norm_val;
    memcpy(&norm_val, &norm_bits, 4);
    norm_val *= exp_scale;

    uint32_t magic_bits = (two_w >> 17) | (UINT32_C(126) << 23);
    float denorm_val;
    memcpy(&denorm_val, &magic_bits, 4);
    denorm_val -= 0.5f;

    uint32_t chosen_bits;
    if (two_w < (UINT32_C(1) << 27)) {
        memcpy(&chosen_bits, &denorm_val, 4);
    } else {
        memcpy(&chosen_bits, &norm_val, 4);
    }
    uint32_t res = sign | chosen_bits;
    float out;
    memcpy(&out, &res, 4);
    return out;
}

void dequant_bf16(const uint8_t *src, float *dst, int64_t n) {
    for (int64_t i = 0; i < n; i++) {
        uint16_t h;
        memcpy(&h, src + i * 2, 2);
        uint32_t u = (uint32_t)h << 16;
        memcpy(dst + i, &u, 4);
    }
}

void dequant_q8_0(const uint8_t *src, float *dst, int64_t n) {
    const int64_t nb = n / 32;
    for (int64_t b = 0; b < nb; b++) {
        const uint8_t *blk = src + b * 34;
        uint16_t hd;
        memcpy(&hd, blk, 2);
        float d = f16_to_f32(hd);
        const int8_t *qs = (const int8_t *)(blk + 2);
        for (int j = 0; j < 32; j++) {
            dst[b * 32 + j] = d * (float)qs[j];
        }
    }
}

void dequant_q4_k(const uint8_t *src, float *dst, int64_t n) {
    const int64_t nb = n / 256;
    for (int64_t b = 0; b < nb; b++) {
        const uint8_t *p = src + b * 144;
        uint16_t hd, hm;
        memcpy(&hd, p, 2);
        memcpy(&hm, p + 2, 2);
        float d = f16_to_f32(hd);
        float dmin = f16_to_f32(hm);
        const uint8_t *sc = p + 4;
        for (int g = 0; g < 8; g++) {
            uint8_t s_val, m_val;
            if (g < 4) {
                s_val = sc[g] & 63u;
                m_val = sc[g + 4] & 63u;
            } else {
                s_val = (sc[g + 4] & 0xFu) | ((sc[g - 4] >> 6) << 4);
                m_val = (sc[g + 4] >> 4) | ((sc[g] >> 6) << 4);
            }
            float ds = d * (float)s_val;
            float dm = dmin * (float)m_val;
            const uint8_t *qs = p + 16 + (g >> 1) * 32;
            int shift = (g & 1) * 4;
            for (int j = 0; j < 32; j++) {
                dst[b * 256 + g * 32 + j] = ds * (float)((qs[j] >> shift) & 0xF) - dm;
            }
        }
    }
}

void dequant_q2_k(const uint8_t *src, float *dst, int64_t n) {
    const int64_t nb = n / 256;
    for (int64_t b = 0; b < nb; b++) {
        const uint8_t *p = src + b * 84;
        uint16_t hd, hm;
        memcpy(&hd, p + 80, 2);
        memcpy(&hm, p + 82, 2);
        float d = f16_to_f32(hd);
        float dmin = f16_to_f32(hm);
        for (int g = 0; g < 16; g++) {
            float scale = d * (float)(p[g] & 0xF);
            float bias = dmin * (float)(p[g] >> 4);
            int start = 16 + 32 * (g / 8) + 16 * (g % 2);
            int shift = 2 * ((g / 2) % 4);
            for (int j = 0; j < 16; j++) {
                dst[b * 256 + g * 16 + j] = scale * (float)((p[start + j] >> shift) & 3) - bias;
            }
        }
    }
}

static const uint8_t ksigns_iq2xs[128] = {
      0, 129, 130,   3, 132,   5,   6, 135, 136,   9,  10, 139,  12, 141, 142,  15,
    144,  17,  18, 147,  20, 149, 150,  23,  24, 153, 154,  27, 156,  29,  30, 159,
    160,  33,  34, 163,  36, 165, 166,  39,  40, 169, 170,  43, 172,  45,  46, 175,
     48, 177, 178,  51, 180,  53,  54, 183, 184,  57,  58, 187,  60, 189, 190,  63,
    192,  65,  66, 195,  68, 197, 198,  71,  72, 201, 202,  75, 204,  77,  78, 207,
     80, 209, 210,  83, 212,  85,  86, 215, 216,  89,  90, 219,  92, 221, 222,  95,
     96, 225, 226,  99, 228, 101, 102, 231, 232, 105, 106, 235, 108, 237, 238, 111,
    240, 113, 114, 243, 116, 245, 246, 119, 120, 249, 250, 123, 252, 125, 126, 255,
};

static const uint64_t iq2xxs_grid[256] = {
    0x0808080808080808ULL, 0x080808080808082bULL, 0x0808080808081919ULL, 0x0808080808082b08ULL,
    0x0808080808082b2bULL, 0x0808080808190819ULL, 0x0808080808191908ULL, 0x08080808082b0808ULL,
    0x08080808082b082bULL, 0x08080808082b2b08ULL, 0x08080808082b2b2bULL, 0x0808080819080819ULL,
    0x0808080819081908ULL, 0x0808080819190808ULL, 0x0808080819192b08ULL, 0x08080808192b0819ULL,
    0x08080808192b1908ULL, 0x080808082b080808ULL, 0x080808082b08082bULL, 0x080808082b082b2bULL,
    0x080808082b2b082bULL, 0x0808081908080819ULL, 0x0808081908081908ULL, 0x0808081908190808ULL,
    0x0808081908191919ULL, 0x0808081919080808ULL, 0x080808192b081908ULL, 0x080808192b192b08ULL,
    0x0808082b08080808ULL, 0x0808082b0808082bULL, 0x0808082b082b082bULL, 0x0808082b2b08082bULL,
    0x0808190808080819ULL, 0x0808190808081908ULL, 0x0808190808190808ULL, 0x08081908082b0819ULL,
    0x08081908082b1908ULL, 0x0808190819080808ULL, 0x080819081908082bULL, 0x0808190819082b08ULL,
    0x08081908192b0808ULL, 0x080819082b080819ULL, 0x080819082b081908ULL, 0x080819082b190808ULL,
    0x080819082b2b1908ULL, 0x0808191908080808ULL, 0x080819190808082bULL, 0x0808191908082b08ULL,
    0x08081919082b0808ULL, 0x080819191908192bULL, 0x08081919192b2b19ULL, 0x080819192b080808ULL,
    0x080819192b190819ULL, 0x0808192b08082b19ULL, 0x0808192b08190808ULL, 0x0808192b19080808ULL,
    0x0808192b2b081908ULL, 0x0808192b2b2b1908ULL, 0x08082b0808080808ULL, 0x08082b0808081919ULL,
    0x08082b0808082b08ULL, 0x08082b0808191908ULL, 0x08082b08082b2b08ULL, 0x08082b0819080819ULL,
    0x08082b0819081908ULL, 0x08082b0819190808ULL, 0x08082b081919082bULL, 0x08082b082b082b08ULL,
    0x08082b1908081908ULL, 0x08082b1919080808ULL, 0x08082b2b0808082bULL, 0x08082b2b08191908ULL,
    0x0819080808080819ULL, 0x0819080808081908ULL, 0x0819080808190808ULL, 0x08190808082b0819ULL,
    0x0819080819080808ULL, 0x08190808192b0808ULL, 0x081908082b081908ULL, 0x081908082b190808ULL,
    0x081908082b191919ULL, 0x0819081908080808ULL, 0x0819081908082b08ULL, 0x08190819082b0808ULL,
    0x0819081919190808ULL, 0x0819081919192b2bULL, 0x081908192b080808ULL, 0x0819082b082b1908ULL,
    0x0819082b19081919ULL, 0x0819190808080808ULL, 0x0819190808082b08ULL, 0x08191908082b0808ULL,
    0x08191908082b1919ULL, 0x0819190819082b19ULL, 0x081919082b080808ULL, 0x0819191908192b08ULL,
    0x08191919192b082bULL, 0x0819192b08080808ULL, 0x0819192b0819192bULL, 0x08192b0808080819ULL,
    0x08192b0808081908ULL, 0x08192b0808190808ULL, 0x08192b0819080808ULL, 0x08192b082b080819ULL,
    0x08192b1908080808ULL, 0x08192b1908081919ULL, 0x08192b192b2b0808ULL, 0x08192b2b19190819ULL,
    0x082b080808080808ULL, 0x082b08080808082bULL, 0x082b080808082b2bULL, 0x082b080819081908ULL,
    0x082b0808192b0819ULL, 0x082b08082b080808ULL, 0x082b08082b08082bULL, 0x082b0819082b2b19ULL,
    0x082b081919082b08ULL, 0x082b082b08080808ULL, 0x082b082b0808082bULL, 0x082b190808080819ULL,
    0x082b190808081908ULL, 0x082b190808190808ULL, 0x082b190819080808ULL, 0x082b19081919192bULL,
    0x082b191908080808ULL, 0x082b191919080819ULL, 0x082b1919192b1908ULL, 0x082b192b2b190808ULL,
    0x082b2b0808082b08ULL, 0x082b2b08082b0808ULL, 0x082b2b082b191908ULL, 0x082b2b2b19081908ULL,
    0x1908080808080819ULL, 0x1908080808081908ULL, 0x1908080808190808ULL, 0x1908080808192b08ULL,
    0x19080808082b0819ULL, 0x19080808082b1908ULL, 0x1908080819080808ULL, 0x1908080819082b08ULL,
    0x190808081919192bULL, 0x19080808192b0808ULL, 0x190808082b080819ULL, 0x190808082b081908ULL,
    0x190808082b190808ULL, 0x1908081908080808ULL, 0x19080819082b0808ULL, 0x19080819192b0819ULL,
    0x190808192b080808ULL, 0x190808192b081919ULL, 0x1908082b08080819ULL, 0x1908082b08190808ULL,
    0x1908082b19082b08ULL, 0x1908082b1919192bULL, 0x1908082b192b2b08ULL, 0x1908190808080808ULL,
    0x1908190808082b08ULL, 0x19081908082b0808ULL, 0x190819082b080808ULL, 0x190819082b192b19ULL,
    0x190819190819082bULL, 0x19081919082b1908ULL, 0x1908192b08080808ULL, 0x19082b0808080819ULL,
    0x19082b0808081908ULL, 0x19082b0808190808ULL, 0x19082b0819080808ULL, 0x19082b0819081919ULL,
    0x19082b1908080808ULL, 0x19082b1919192b08ULL, 0x19082b19192b0819ULL, 0x19082b192b08082bULL,
    0x19082b2b19081919ULL, 0x19082b2b2b190808ULL, 0x1919080808080808ULL, 0x1919080808082b08ULL,
    0x1919080808190819ULL, 0x1919080808192b19ULL, 0x19190808082b0808ULL, 0x191908082b080808ULL,
    0x191908082b082b08ULL, 0x1919081908081908ULL, 0x191908191908082bULL, 0x191908192b2b1908ULL,
    0x1919082b2b190819ULL, 0x191919082b190808ULL, 0x191919082b19082bULL, 0x1919191908082b2bULL,
    0x1919192b08080819ULL, 0x1919192b19191908ULL, 0x19192b0808080808ULL, 0x19192b0808190819ULL,
    0x19192b0808192b19ULL, 0x19192b08192b1908ULL, 0x19192b1919080808ULL, 0x19192b2b08082b08ULL,
    0x192b080808081908ULL, 0x192b080808190808ULL, 0x192b080819080808ULL, 0x192b0808192b2b08ULL,
    0x192b081908080808ULL, 0x192b081919191919ULL, 0x192b082b08192b08ULL, 0x192b082b192b0808ULL,
    0x192b190808080808ULL, 0x192b190808081919ULL, 0x192b191908190808ULL, 0x192b19190819082bULL,
    0x192b19192b081908ULL, 0x192b2b081908082bULL, 0x2b08080808080808ULL, 0x2b0808080808082bULL,
    0x2b08080808082b2bULL, 0x2b08080819080819ULL, 0x2b0808082b08082bULL, 0x2b08081908081908ULL,
    0x2b08081908192b08ULL, 0x2b08081919080808ULL, 0x2b08082b08190819ULL, 0x2b08190808080819ULL,
    0x2b08190808081908ULL, 0x2b08190808190808ULL, 0x2b08190808191919ULL, 0x2b08190819080808ULL,
    0x2b081908192b0808ULL, 0x2b08191908080808ULL, 0x2b0819191908192bULL, 0x2b0819192b191908ULL,
    0x2b08192b08082b19ULL, 0x2b08192b19080808ULL, 0x2b08192b192b0808ULL, 0x2b082b080808082bULL,
    0x2b082b1908081908ULL, 0x2b082b2b08190819ULL, 0x2b19080808081908ULL, 0x2b19080808190808ULL,
    0x2b190808082b1908ULL, 0x2b19080819080808ULL, 0x2b1908082b2b0819ULL, 0x2b1908190819192bULL,
    0x2b1908192b080808ULL, 0x2b19082b19081919ULL, 0x2b19190808080808ULL, 0x2b191908082b082bULL,
    0x2b19190819081908ULL, 0x2b19191919190819ULL, 0x2b192b082b080819ULL, 0x2b192b19082b0808ULL,
    0x2b2b08080808082bULL, 0x2b2b080819190808ULL, 0x2b2b08082b081919ULL, 0x2b2b081908082b19ULL,
    0x2b2b082b08080808ULL, 0x2b2b190808192b08ULL, 0x2b2b2b0819190808ULL, 0x2b2b2b1908081908ULL,
};

void dequant_iq2_xxs(const uint8_t *src, float *dst, int64_t n) {
    const int64_t nb = n / 256;
    for (int64_t b = 0; b < nb; b++) {
        const uint8_t *block = src + b * 66;
        uint16_t hd;
        memcpy(&hd, block, 2);
        float d = f16_to_f32(hd);
        for (int sub = 0; sub < 8; sub++) {
            const uint8_t *q = block + 2 + 8 * sub;
            uint32_t fields;
            memcpy(&fields, q + 4, 4);
            float scale = d * ((float)(fields >> 28) + 0.5f) * 0.25f;
            for (int entry = 0; entry < 4; entry++) {
                uint64_t grid = iq2xxs_grid[q[entry]];
                uint8_t signs = ksigns_iq2xs[(fields >> (7 * entry)) & 127u];
                for (int j = 0; j < 8; j++) {
                    float v = scale * (float)((grid >> (8 * j)) & 255u);
                    dst[b * 256 + sub * 32 + entry * 8 + j] = (signs & (1u << j)) ? -v : v;
                }
            }
        }
    }
}
"""


@pytest.fixture(scope="module")
def c_dequant(tmp_path_factory: pytest.TempPathFactory) -> ctypes.CDLL:
    build_dir = tmp_path_factory.mktemp("c_dequant")
    c_path = build_dir / "dequant.c"
    so_path = build_dir / "libdequant.so"
    c_path.write_text(_C_DEQUANT_SRC, encoding="utf-8")
    cc = shutil.which("cc") or shutil.which("gcc")
    assert cc is not None, "C compiler required for bit-packing verification"
    res = subprocess.run(
        [cc, "-O2", "-shared", "-fPIC", "-std=c11", str(c_path), "-lm", "-o", str(so_path)],
        capture_output=True,
        text=True,
    )
    assert res.returncode == 0, res.stderr
    lib = ctypes.CDLL(str(so_path))
    for fn_name in ("dequant_bf16", "dequant_q8_0", "dequant_q4_k", "dequant_q2_k", "dequant_iq2_xxs"):
        fn = getattr(lib, fn_name)
        fn.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_float), ctypes.c_int64]
        fn.restype = None
    return lib


@pytest.fixture(scope="module")
def ds4_encoder() -> QuantsEncoder:
    return QuantsEncoder()


def _c_decode(lib: ctypes.CDLL, fn_name: str, raw: bytes, shape: tuple[int, ...]) -> np.ndarray:
    n = int(np.prod(shape))
    buf = np.frombuffer(raw, dtype=np.uint8)
    out = np.empty(n, dtype=np.float32)
    getattr(lib, fn_name)(
        buf.ctypes.data,
        out.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        n,
    )
    return out.reshape(shape)


def _cosine_sim(a: np.ndarray, b: np.ndarray) -> float:
    af = a.astype(np.float64).ravel()
    bf = b.astype(np.float64).ravel()
    na = np.linalg.norm(af)
    nb = np.linalg.norm(bf)
    if na == 0.0 and nb == 0.0:
        return 1.0
    if na == 0.0 or nb == 0.0:
        return 0.0
    return float(np.dot(af, bf) / (na * nb))


def _make_realistic_weights(nrows: int, ncols: int, seed: int = 42) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    w = (rng.standard_normal((nrows, ncols)) * 0.025).astype(np.float32)
    imp = (rng.uniform(0.5, 2.0, size=(ncols,))).astype(np.float32)
    return w, imp


def test_f32_and_bf16_exact_bytes_and_dequant(c_dequant: ctypes.CDLL) -> None:
    w_np, _ = _make_realistic_weights(17, 256, seed=1)
    w_t = torch.from_numpy(w_np)

    raw_f32, deq_f32 = pack_f32(w_t)
    assert len(raw_f32) == qtype_nbytes(QTYPE_F32, (256, 17))
    assert torch.isfinite(deq_f32).all()
    np.testing.assert_allclose(np.frombuffer(raw_f32, dtype="<f4").reshape(17, 256), w_np, atol=0.0)
    np.testing.assert_allclose(deq_f32.numpy(), w_np, atol=0.0)

    raw_bf16, deq_bf16 = pack_bf16(w_t)
    assert len(raw_bf16) == qtype_nbytes(QTYPE_BF16, (256, 17))
    c_bf16 = _c_decode(c_dequant, "dequant_bf16", raw_bf16, (17, 256))
    assert float(np.max(np.abs(c_bf16 - deq_bf16.numpy()))) == 0.0


@pytest.mark.parametrize(
    ("qtype_name", "qtype_id", "c_fn", "min_cos"),
    [
        ("Q8_0", QTYPE_Q8_0, "dequant_q8_0", 0.9999),
        ("Q4_K", QTYPE_Q4_K, "dequant_q4_k", 0.995),
        ("Q2_K", QTYPE_Q2_K, "dequant_q2_k", 0.96),
        ("IQ2_XXS", QTYPE_IQ2_XXS, "dequant_iq2_xxs", 0.94),
    ],
)
def test_quant_pack_bit_exact_and_ds4_parity(
    c_dequant: ctypes.CDLL,
    ds4_encoder: QuantsEncoder,
    qtype_name: str,
    qtype_id: int,
    c_fn: str,
    min_cos: float,
) -> None:
    nrows, ncols = 19, 512  # non-multiple of chunk_rows=5, >1 super-block
    w_np, imp_np = _make_realistic_weights(nrows, ncols, seed=100 + qtype_id)
    w_t = torch.from_numpy(w_np)
    imp_t = torch.from_numpy(imp_np)

    if qtype_name == "IQ2_XXS":
        raw_gpu, deq_gpu = pack_iq2_xxs(w_t, imatrix=imp_t, chunk_rows=5, return_dequant=True)
    else:
        raw_gpu, deq_gpu = pack_tensor(w_t, qtype_name, imatrix=imp_t, return_dequant=True)

    assert deq_gpu is not None
    assert deq_gpu.shape == (nrows, ncols)
    assert torch.isfinite(deq_gpu).all()

    # 1. Exact byte length matches qtype_nbytes
    expected_bytes = qtype_nbytes(qtype_id, (ncols, nrows))
    assert len(raw_gpu) == expected_bytes

    # 2. C dequantizer matches returned dequant tensor bit-for-bit (< 1e-5)
    c_out = _c_decode(c_dequant, c_fn, raw_gpu, (nrows, ncols))
    max_diff = float(np.max(np.abs(c_out - deq_gpu.cpu().numpy())))
    assert max_diff < 1e-5, f"{qtype_name} C decode vs return_dequant max_diff={max_diff}"

    # 3. Quality parity vs libds4quants.so
    raw_c = ds4_encoder.encode_2d(w_np, qtype_id, imatrix=imp_np)
    c_ref = _c_decode(c_dequant, c_fn, raw_c, (nrows, ncols))
    cos_gpu = _cosine_sim(w_np, c_out)
    cos_c = _cosine_sim(w_np, c_ref)
    assert cos_gpu > min_cos, f"{qtype_name} cos_gpu={cos_gpu:.5f} <= {min_cos}"
    assert abs(cos_gpu - cos_c) <= 0.002, (
        f"{qtype_name} cos_gpu={cos_gpu:.5f} vs cos_c={cos_c:.5f} diff={abs(cos_gpu - cos_c):.5f}"
    )

    # 4. return_dequant=False produces identical bytes and None
    if qtype_name == "IQ2_XXS":
        raw_no_deq, deq_none = pack_iq2_xxs(w_t, imatrix=imp_t, chunk_rows=5, return_dequant=False)
    else:
        raw_no_deq, deq_none = pack_tensor(w_t, qtype_name, imatrix=imp_t, return_dequant=False)
    assert deq_none is None
    assert raw_no_deq == raw_gpu


@pytest.mark.parametrize("qtype_name", ["Q8_0", "Q4_K", "Q2_K", "IQ2_XXS"])
def test_edge_cases_zeros_and_small_imatrix(c_dequant: ctypes.CDLL, qtype_name: str) -> None:
    nrows, ncols = 6, 256
    w_np, _ = _make_realistic_weights(nrows, ncols, seed=7)
    # All-zero rows + all-positive row
    w_np[0, :] = 0.0
    w_np[1, :] = 0.0
    w_np[2, :] = np.abs(w_np[2, :]) + 0.01
    w_t = torch.from_numpy(w_np)

    # Test imatrix=None
    raw_none, deq_none = pack_tensor(w_t, qtype_name, imatrix=None, return_dequant=True)
    assert deq_none is not None
    assert torch.isfinite(deq_none).all()
    assert float(deq_none[0].abs().max()) == 0.0
    assert float(deq_none[1].abs().max()) == 0.0

    # Test imatrix with zeros and tiny values
    imp_zero = torch.zeros(ncols, dtype=torch.float32)
    imp_zero[:64] = 1e-18
    raw_z, deq_z = pack_tensor(w_t, qtype_name, imatrix=imp_zero, return_dequant=True)
    assert deq_z is not None
    assert torch.isfinite(deq_z).all()
    assert len(raw_z) == len(raw_none)

    c_fn = {
        "Q8_0": "dequant_q8_0",
        "Q4_K": "dequant_q4_k",
        "Q2_K": "dequant_q2_k",
        "IQ2_XXS": "dequant_iq2_xxs",
    }[qtype_name]
    c_out = _c_decode(c_dequant, c_fn, raw_z, (nrows, ncols))
    assert float(np.max(np.abs(c_out - deq_z.cpu().numpy()))) < 1e-5


def test_direct_pack_functions_and_3d_shape(c_dequant: ctypes.CDLL) -> None:
    w = torch.randn(2, 4, 256, dtype=torch.float32) * 0.05
    imp = torch.ones(256, dtype=torch.float32)

    for fn, args, qid, c_fn in [
        (pack_q8_0, (w,), QTYPE_Q8_0, "dequant_q8_0"),
        (pack_q4_k, (w, imp), QTYPE_Q4_K, "dequant_q4_k"),
        (pack_q2_k, (w, imp), QTYPE_Q2_K, "dequant_q2_k"),
        (pack_iq2_xxs, (w, imp, 3), QTYPE_IQ2_XXS, "dequant_iq2_xxs"),
    ]:
        raw, deq = fn(*args)
        assert deq is not None and deq.shape == w.shape
        assert len(raw) == qtype_nbytes(qid, (256, 8))
        c_out = _c_decode(c_dequant, c_fn, raw, tuple(w.shape))
        assert float(np.max(np.abs(c_out - deq.numpy()))) < 1e-5


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA not available")
@pytest.mark.parametrize("qtype_name", ["F32", "BF16", "Q8_0", "Q4_K", "Q2_K", "IQ2_XXS"])
def test_cuda_cpu_parity(qtype_name: str) -> None:
    w_np, imp_np = _make_realistic_weights(8, 512, seed=99)
    raw_cpu, deq_cpu = pack_tensor(torch.from_numpy(w_np), qtype_name, imatrix=torch.from_numpy(imp_np))
    raw_gpu, deq_gpu = pack_tensor(
        torch.from_numpy(w_np).cuda(), qtype_name, imatrix=torch.from_numpy(imp_np).cuda()
    )
    assert deq_cpu is not None and deq_gpu is not None
    assert len(raw_cpu) == len(raw_gpu)
    assert torch.allclose(deq_cpu, deq_gpu.cpu(), atol=1e-4, rtol=1e-4)
