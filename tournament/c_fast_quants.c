#include <math.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#ifdef _OPENMP
#include <omp.h>
#endif

#include "quants.h"

#define QK_K 256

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

void fast_bf16_to_f32(const uint16_t *src, float *dst, int64_t n) {
    if (!src || !dst || n <= 0) return;
#ifdef _OPENMP
    #pragma omp parallel for schedule(static) if (n >= 65536)
#endif
    for (int64_t i = 0; i < n; i++) {
        uint32_t u = ((uint32_t)src[i]) << 16;
        float f;
        memcpy(&f, &u, sizeof(f));
        dst[i] = f;
    }
}

void fast_bf16_transpose_to_f32(const uint16_t *src, float *dst, int64_t rows, int64_t cols) {
    if (!src || !dst || rows <= 0 || cols <= 0) return;
    const int64_t TILE = 32;
#ifdef _OPENMP
    #pragma omp parallel for collapse(2) schedule(static) if (rows * cols >= 65536)
#endif
    for (int64_t r0 = 0; r0 < rows; r0 += TILE) {
        for (int64_t c0 = 0; c0 < cols; c0 += TILE) {
            const int64_t r_end = (r0 + TILE < rows) ? (r0 + TILE) : rows;
            const int64_t c_end = (c0 + TILE < cols) ? (c0 + TILE) : cols;
            for (int64_t r = r0; r < r_end; r++) {
                const uint16_t *srow = src + r * cols;
                for (int64_t c = c0; c < c_end; c++) {
                    uint32_t u = ((uint32_t)srow[c]) << 16;
                    float f;
                    memcpy(&f, &u, sizeof(f));
                    dst[c * rows + r] = f;
                }
            }
        }
    }
}

static void dequant_row_q8_0(const uint8_t *src, float *dst, int64_t ncols) {
    const int64_t nblocks = ncols / 32;
    for (int64_t b = 0; b < nblocks; b++) {
        const uint8_t *blk = src + (size_t)b * 34;
        uint16_t hd;
        memcpy(&hd, blk, sizeof(hd));
        const float d = ds4q_f16_to_f32(hd);
        const int8_t *qs = (const int8_t *)(blk + 2);
        float *out = dst + (size_t)b * 32;
        for (int j = 0; j < 32; j++) {
            out[j] = d * (float)qs[j];
        }
    }
}

static void dequant_row_q4_k(const uint8_t *src, float *dst, int64_t ncols) {
    const int64_t nblocks = ncols / QK_K;
    for (int64_t b = 0; b < nblocks; b++) {
        const uint8_t *blk = src + (size_t)b * 144;
        uint16_t hd, hmin;
        memcpy(&hd, blk + 0, sizeof(hd));
        memcpy(&hmin, blk + 2, sizeof(hmin));
        const float d = ds4q_f16_to_f32(hd);
        const float min = ds4q_f16_to_f32(hmin);
        const uint8_t *scales = blk + 4;
        const uint8_t *q = blk + 16;
        float *out = dst + (size_t)b * QK_K;

        int is = 0;
        for (int j = 0; j < QK_K; j += 64) {
            uint8_t sc0, m0, sc1, m1;
            if (is < 4) {
                sc0 = scales[is] & 63;
                m0 = scales[is + 4] & 63;
            } else {
                sc0 = (scales[is + 4] & 0xF) | ((scales[is - 4] >> 6) << 4);
                m0 = (scales[is + 4] >> 4) | ((scales[is] >> 6) << 4);
            }
            is++;
            if (is < 4) {
                sc1 = scales[is] & 63;
                m1 = scales[is + 4] & 63;
            } else {
                sc1 = (scales[is + 4] & 0xF) | ((scales[is - 4] >> 6) << 4);
                m1 = (scales[is + 4] >> 4) | ((scales[is] >> 6) << 4);
            }
            is++;

            const float d0 = d * (float)sc0;
            const float dm0 = min * (float)m0;
            const float d1 = d * (float)sc1;
            const float dm1 = min * (float)m1;

            for (int l = 0; l < 32; l++) {
                out[j + l] = d0 * (float)(q[l] & 0xF) - dm0;
                out[j + l + 32] = d1 * (float)(q[l] >> 4) - dm1;
            }
            q += 32;
        }
    }
}

static void dequant_row_q2_k(const uint8_t *src, float *dst, int64_t ncols) {
    const int64_t nblocks = ncols / QK_K;
    for (int64_t b = 0; b < nblocks; b++) {
        const uint8_t *blk = src + (size_t)b * 84;
        const uint8_t *scales = blk + 0;
        const uint8_t *qs = blk + 16;
        uint16_t hd, hmin;
        memcpy(&hd, blk + 80, sizeof(hd));
        memcpy(&hmin, blk + 82, sizeof(hmin));
        const float d = ds4q_f16_to_f32(hd);
        const float min = ds4q_f16_to_f32(hmin);
        float *out = dst + (size_t)b * QK_K;

        int is = 0;
        for (int n = 0; n < QK_K; n += 128) {
            const uint8_t *q = qs + n / 4;
            for (int shift = 0; shift < 8; shift += 2) {
                const uint8_t sc0 = scales[is++];
                const float dl0 = d * (float)(sc0 & 0xF);
                const float ml0 = min * (float)(sc0 >> 4);
                for (int l = 0; l < 16; l++) {
                    out[l] = dl0 * (float)((q[l] >> shift) & 3) - ml0;
                }
                out += 16;

                const uint8_t sc1 = scales[is++];
                const float dl1 = d * (float)(sc1 & 0xF);
                const float ml1 = min * (float)(sc1 >> 4);
                for (int l = 16; l < 32; l++) {
                    out[l - 16] = dl1 * (float)((q[l] >> shift) & 3) - ml1;
                }
                out += 16;
            }
        }
    }
}

static void dequant_row_iq2_xxs(const uint8_t *src, float *dst, int64_t ncols) {
    const int64_t nblocks = ncols / QK_K;
    for (int64_t b = 0; b < nblocks; b++) {
        const uint8_t *blk = src + (size_t)b * 66;
        uint16_t hd;
        memcpy(&hd, blk + 0, sizeof(hd));
        const float d = ds4q_f16_to_f32(hd);
        const uint8_t *qs = blk + 2;
        float *out = dst + (size_t)b * QK_K;

        for (int ib = 0; ib < QK_K / 32; ib++) {
            uint32_t aux0, aux1;
            memcpy(&aux0, qs + 8 * ib + 0, sizeof(aux0));
            memcpy(&aux1, qs + 8 * ib + 4, sizeof(aux1));
            const float db = d * (0.5f + (float)(aux1 >> 28)) * 0.25f;
            for (int k = 0; k < 4; k++) {
                const uint8_t grid_idx = (uint8_t)((aux0 >> (8 * k)) & 0xFF);
                const uint64_t grid_val = iq2xxs_grid[grid_idx];
                const uint8_t signs = ksigns_iq2xs[(aux1 >> (7 * k)) & 127];
                for (int j = 0; j < 8; j++) {
                    const float v = db * (float)((grid_val >> (8 * j)) & 0xFF);
                    out[32 * ib + 8 * k + j] = (signs & (1u << j)) ? -v : v;
                }
            }
        }
    }
}

int fast_quant_dequant_rows(const float *src, float *dst, int64_t nrows, int64_t ncols,
                            int ds4q_type_id, const float *imatrix) {
    if (!src || !dst || nrows <= 0 || ncols <= 0) return -1;
    const ds4q_type qtype = (ds4q_type)ds4q_type_id;
    if (qtype != DS4Q_TYPE_Q8_0 && qtype != DS4Q_TYPE_Q4_K &&
        qtype != DS4Q_TYPE_Q2_K && qtype != DS4Q_TYPE_IQ2_XXS) {
        return -2;
    }
    const int64_t blk = ds4q_block_size(qtype);
    if (blk <= 0 || (ncols % blk) != 0) return -3;
    const size_t row_bytes = ds4q_row_size(qtype, ncols);
    if (row_bytes == 0) return -4;

    /* Initialize lookup tables BEFORE OpenMP parallel region */
    ds4q_quantize_init(qtype);

    float *ones_buf = NULL;
    const float *eff_imat = imatrix;
    if (qtype == DS4Q_TYPE_IQ2_XXS && eff_imat == NULL) {
        ones_buf = (float *)malloc((size_t)ncols * sizeof(float));
        if (!ones_buf) return -5;
        for (int64_t i = 0; i < ncols; i++) ones_buf[i] = 1.0f;
        eff_imat = ones_buf;
    }

    int err = 0;
#ifdef _OPENMP
    #pragma omp parallel shared(err)
#endif
    {
        uint8_t *row_buf = (uint8_t *)malloc(row_bytes);
        if (!row_buf) {
#ifdef _OPENMP
            #pragma omp atomic write
#endif
            err = -6;
        } else {
#ifdef _OPENMP
            #pragma omp for schedule(static)
#endif
            for (int64_t row = 0; row < nrows; row++) {
                const float *xrow = src + (size_t)row * (size_t)ncols;
                float *yrow = dst + (size_t)row * (size_t)ncols;
                ds4q_quantize_chunk(qtype, xrow, row_buf, 0, 1, ncols, eff_imat);
                if (qtype == DS4Q_TYPE_Q8_0) {
                    dequant_row_q8_0(row_buf, yrow, ncols);
                } else if (qtype == DS4Q_TYPE_Q4_K) {
                    dequant_row_q4_k(row_buf, yrow, ncols);
                } else if (qtype == DS4Q_TYPE_Q2_K) {
                    dequant_row_q2_k(row_buf, yrow, ncols);
                } else {
                    dequant_row_iq2_xxs(row_buf, yrow, ncols);
                }
            }
            free(row_buf);
        }
    }

    if (ones_buf) free(ones_buf);
    return err;
}
