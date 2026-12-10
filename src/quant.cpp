#include "quant.hpp"

#include <algorithm>
#include <cassert>
#include <cmath>
#include <omp.h>
#include <stdexcept>
#include <vector>

namespace qwen4 {

alignas(32) static constexpr int8_t KVALUES_IQ4NL[16] = {
    -127, -104, -83, -65, -49, -35, -22, -10,
       1,   13,  25,  38,  53,  69,  89, 113
};

static inline void get_scale_min_k4(int j, const uint8_t * q, uint8_t * d, uint8_t * m) {
    if (j < 4) {
        *d = q[j] & 63;
        *m = q[j + 4] & 63;
    } else {
        *d = (q[j + 4] & 0xF) | ((q[j - 4] >> 6) << 4);
        *m = (q[j + 4] >> 4)  | ((q[j - 0] >> 6) << 4);
    }
}

uint16_t fp32_to_fp16(float f) {
#ifdef __F16C__
    return _cvtss_sh(f, _MM_FROUND_TO_NEAREST_INT);
#else
    uint32_t x;
    std::memcpy(&x, &f, sizeof(x));
    uint32_t sign = (x >> 16) & 0x8000u;
    int32_t exp = ((x >> 23) & 0xFF) - 127 + 15;
    uint32_t mant = x & 0x7FFFFFu;
    if (exp <= 0) {
        if (exp < -10) return static_cast<uint16_t>(sign);
        mant |= 0x800000u;
        uint32_t t = 14 - exp;
        return static_cast<uint16_t>(sign | (mant >> t));
    } else if (exp >= 31) {
        return static_cast<uint16_t>(sign | 0x7C00u | (mant ? 0x200u : 0));
    }
    return static_cast<uint16_t>(sign | (exp << 10) | ((mant + 0x1000u) >> 13));
#endif
}

// ============================================================================
// Scalar / exact dequantization matching ggml-quants.c
// ============================================================================

static void dequantize_row_f16(const uint16_t * src, float * dst, int64_t k) {
    for (int64_t i = 0; i < k; ++i) dst[i] = fp16_to_fp32(src[i]);
}

static void dequantize_row_bf16(const uint16_t * src, float * dst, int64_t k) {
    for (int64_t i = 0; i < k; ++i) dst[i] = bf16_to_fp32(src[i]);
}

static void dequantize_row_q8_0(const BlockQ8_0 * src, float * dst, int64_t k) {
    const int64_t nb = k / 32;
    for (int64_t i = 0; i < nb; ++i) {
        const float d = fp16_to_fp32(src[i].d);
        for (int j = 0; j < 32; ++j) {
            dst[i * 32 + j] = src[i].qs[j] * d;
        }
    }
}

static void dequantize_row_q4_K(const BlockQ4_K * src, float * dst, int64_t k) {
    const int64_t nb = k / 256;
    for (int64_t i = 0; i < nb; ++i) {
        const uint8_t * q = src[i].qs;
        const float d   = fp16_to_fp32(src[i].d);
        const float min = fp16_to_fp32(src[i].dmin);
        int is = 0;
        uint8_t sc, m;
        for (int j = 0; j < 256; j += 64) {
            get_scale_min_k4(is + 0, src[i].scales, &sc, &m);
            const float d1 = d * sc; const float m1 = min * m;
            get_scale_min_k4(is + 1, src[i].scales, &sc, &m);
            const float d2 = d * sc; const float m2 = min * m;
            for (int l = 0; l < 32; ++l) *dst++ = d1 * (q[l] & 0xF) - m1;
            for (int l = 0; l < 32; ++l) *dst++ = d2 * (q[l] >> 4)  - m2;
            q += 32;
            is += 2;
        }
    }
}

static void dequantize_row_q5_K(const BlockQ5_K * src, float * dst, int64_t k) {
    const int64_t nb = k / 256;
    for (int64_t i = 0; i < nb; ++i) {
        const uint8_t * ql = src[i].qs;
        const uint8_t * qh = src[i].qh;
        const float d   = fp16_to_fp32(src[i].d);
        const float min = fp16_to_fp32(src[i].dmin);
        int is = 0;
        uint8_t sc, m;
        uint8_t u1 = 1, u2 = 2;
        for (int j = 0; j < 256; j += 64) {
            get_scale_min_k4(is + 0, src[i].scales, &sc, &m);
            const float d1 = d * sc; const float m1 = min * m;
            get_scale_min_k4(is + 1, src[i].scales, &sc, &m);
            const float d2 = d * sc; const float m2 = min * m;
            for (int l = 0; l < 32; ++l) *dst++ = d1 * ((ql[l] & 0xF) + ((qh[l] & u1) ? 16 : 0)) - m1;
            for (int l = 0; l < 32; ++l) *dst++ = d2 * ((ql[l] >> 4)  + ((qh[l] & u2) ? 16 : 0)) - m2;
            ql += 32;
            is += 2;
            u1 <<= 2;
            u2 <<= 2;
        }
    }
}

static void dequantize_row_q6_K(const BlockQ6_K * src, float * dst, int64_t k) {
    const int64_t nb = k / 256;
    for (int64_t i = 0; i < nb; ++i) {
        const float d = fp16_to_fp32(src[i].d);
        const uint8_t * ql = src[i].ql;
        const uint8_t * qh = src[i].qh;
        const int8_t  * sc = src[i].scales;
        for (int n = 0; n < 256; n += 128) {
            for (int l = 0; l < 32; ++l) {
                const int is = l / 16;
                const int8_t q1 = static_cast<int8_t>((ql[l +  0] & 0xF) | (((qh[l] >> 0) & 3) << 4)) - 32;
                const int8_t q2 = static_cast<int8_t>((ql[l + 32] & 0xF) | (((qh[l] >> 2) & 3) << 4)) - 32;
                const int8_t q3 = static_cast<int8_t>((ql[l +  0] >> 4)  | (((qh[l] >> 4) & 3) << 4)) - 32;
                const int8_t q4 = static_cast<int8_t>((ql[l + 32] >> 4)  | (((qh[l] >> 6) & 3) << 4)) - 32;
                dst[l +  0] = d * sc[is + 0] * q1;
                dst[l + 32] = d * sc[is + 2] * q2;
                dst[l + 64] = d * sc[is + 4] * q3;
                dst[l + 96] = d * sc[is + 6] * q4;
            }
            dst += 128;
            ql += 64;
            qh += 32;
            sc += 8;
        }
    }
}

static void dequantize_row_iq4_nl(const BlockIQ4_NL * src, float * dst, int64_t k) {
    const int64_t nb = k / 32;
    for (int64_t i = 0; i < nb; ++i) {
        const uint8_t * qs = src[i].qs;
        const float d = fp16_to_fp32(src[i].d);
        for (int j = 0; j < 16; ++j) {
            dst[j +  0] = d * KVALUES_IQ4NL[qs[j] & 0xF];
            dst[j + 16] = d * KVALUES_IQ4NL[qs[j] >> 4];
        }
        dst += 32;
    }
}

static void dequantize_row_iq4_xs(const BlockIQ4_XS * src, float * dst, int64_t k) {
    const int64_t nb = k / 256;
    for (int64_t i = 0; i < nb; ++i) {
        const uint8_t * qs = src[i].qs;
        const float d = fp16_to_fp32(src[i].d);
        for (int ib = 0; ib < 8; ++ib) {
            const int ls = ((src[i].scales_l[ib / 2] >> (4 * (ib % 2))) & 0xF) | (((src[i].scales_h >> (2 * ib)) & 3) << 4);
            const float dl = d * (ls - 32);
            for (int j = 0; j < 16; ++j) {
                dst[j +  0] = dl * KVALUES_IQ4NL[qs[j] & 0xF];
                dst[j + 16] = dl * KVALUES_IQ4NL[qs[j] >> 4];
            }
            dst += 32;
            qs += 16;
        }
    }
}

void dequantize_row(GGMLType t, const void * src, float * dst, int64_t n_cols) {
    switch (t) {
        case GGMLType::F32:    std::memcpy(dst, src, static_cast<size_t>(n_cols) * sizeof(float)); break;
        case GGMLType::F16:    dequantize_row_f16(static_cast<const uint16_t *>(src), dst, n_cols); break;
        case GGMLType::BF16:   dequantize_row_bf16(static_cast<const uint16_t *>(src), dst, n_cols); break;
        case GGMLType::Q8_0:   dequantize_row_q8_0(static_cast<const BlockQ8_0 *>(src), dst, n_cols); break;
        case GGMLType::Q4_K:   dequantize_row_q4_K(static_cast<const BlockQ4_K *>(src), dst, n_cols); break;
        case GGMLType::Q5_K:   dequantize_row_q5_K(static_cast<const BlockQ5_K *>(src), dst, n_cols); break;
        case GGMLType::Q6_K:   dequantize_row_q6_K(static_cast<const BlockQ6_K *>(src), dst, n_cols); break;
        case GGMLType::IQ4_NL: dequantize_row_iq4_nl(static_cast<const BlockIQ4_NL *>(src), dst, n_cols); break;
        case GGMLType::IQ4_XS: dequantize_row_iq4_xs(static_cast<const BlockIQ4_XS *>(src), dst, n_cols); break;
        default:
            throw std::runtime_error("Unsupported GGMLType in dequantize_row");
    }
}

// ============================================================================
// AVX2 + FMA + F16C Horizontal Sum & Vector Dot Helpers
// ============================================================================

static inline float hsum256(__m256 v) {
    __m128 lo = _mm256_castps256_ps128(v);
    __m128 hi = _mm256_extractf128_ps(v, 1);
    lo = _mm_add_ps(lo, hi);
    __m128 shuf = _mm_movehdup_ps(lo);
    lo = _mm_add_ps(lo, shuf);
    shuf = _mm_movehl_ps(shuf, lo);
    lo = _mm_add_ss(lo, shuf);
    return _mm_cvtss_f32(lo);
}

// Converts 8 int8 values (packed in low 64 bits of __m128i) -> __m256 float
static inline __m256 cvt_i8x8_ps(__m128i v8) {
    return _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(v8));
}

// Converts 8 uint8 values (packed in low 64 bits of __m128i) -> __m256 float
static inline __m256 cvt_u8x8_ps(__m128i v8) {
    return _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(v8));
}

static inline float dot_f32_avx2(const float * a, const float * b, int64_t n) {
    __m256 acc0 = _mm256_setzero_ps();
    __m256 acc1 = _mm256_setzero_ps();
    int64_t i = 0;
    for (; i + 15 < n; i += 16) {
        acc0 = _mm256_fmadd_ps(_mm256_loadu_ps(a + i),     _mm256_loadu_ps(b + i),     acc0);
        acc1 = _mm256_fmadd_ps(_mm256_loadu_ps(a + i + 8), _mm256_loadu_ps(b + i + 8), acc1);
    }
    for (; i + 7 < n; i += 8) {
        acc0 = _mm256_fmadd_ps(_mm256_loadu_ps(a + i), _mm256_loadu_ps(b + i), acc0);
    }
    float sum = hsum256(_mm256_add_ps(acc0, acc1));
    for (; i < n; ++i) sum += a[i] * b[i];
    return sum;
}

static inline float dot_f16_avx2(const uint16_t * a, const float * x, int64_t n) {
    __m256 acc0 = _mm256_setzero_ps();
    __m256 acc1 = _mm256_setzero_ps();
    int64_t i = 0;
    for (; i + 15 < n; i += 16) {
        __m256 va0 = _mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i *>(a + i)));
        __m256 va1 = _mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i *>(a + i + 8)));
        acc0 = _mm256_fmadd_ps(va0, _mm256_loadu_ps(x + i),     acc0);
        acc1 = _mm256_fmadd_ps(va1, _mm256_loadu_ps(x + i + 8), acc1);
    }
    for (; i + 7 < n; i += 8) {
        __m256 va = _mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i *>(a + i)));
        acc0 = _mm256_fmadd_ps(va, _mm256_loadu_ps(x + i), acc0);
    }
    float sum = hsum256(_mm256_add_ps(acc0, acc1));
    for (; i < n; ++i) sum += fp16_to_fp32(a[i]) * x[i];
    return sum;
}

static inline float dot_bf16_avx2(const uint16_t * a, const float * x, int64_t n) {
    __m256 acc0 = _mm256_setzero_ps();
    __m256 acc1 = _mm256_setzero_ps();
    int64_t i = 0;
    for (; i + 15 < n; i += 16) {
        __m256i u0 = _mm256_slli_epi32(_mm256_cvtepu16_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i *>(a + i))), 16);
        __m256i u1 = _mm256_slli_epi32(_mm256_cvtepu16_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i *>(a + i + 8))), 16);
        acc0 = _mm256_fmadd_ps(_mm256_castsi256_ps(u0), _mm256_loadu_ps(x + i),     acc0);
        acc1 = _mm256_fmadd_ps(_mm256_castsi256_ps(u1), _mm256_loadu_ps(x + i + 8), acc1);
    }
    for (; i + 7 < n; i += 8) {
        __m256i u0 = _mm256_slli_epi32(_mm256_cvtepu16_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i *>(a + i))), 16);
        acc0 = _mm256_fmadd_ps(_mm256_castsi256_ps(u0), _mm256_loadu_ps(x + i), acc0);
    }
    float sum = hsum256(_mm256_add_ps(acc0, acc1));
    for (; i < n; ++i) sum += bf16_to_fp32(a[i]) * x[i];
    return sum;
}

static inline float dot_q8_0_avx2(const BlockQ8_0 * w, const float * x, int64_t n) {
    const int64_t nb = n / 32;
    __m256 acc = _mm256_setzero_ps();
    for (int64_t b = 0; b < nb; ++b) {
        const float d = fp16_to_fp32(w[b].d);
        const int8_t * qs = w[b].qs;
        const float * xb = x + b * 32;

        __m128i q01 = _mm_loadu_si128(reinterpret_cast<const __m128i *>(qs));
        __m128i q23 = _mm_loadu_si128(reinterpret_cast<const __m128i *>(qs + 16));

        __m256 bsum = _mm256_mul_ps(cvt_i8x8_ps(q01), _mm256_loadu_ps(xb));
        bsum = _mm256_fmadd_ps(cvt_i8x8_ps(_mm_srli_si128(q01, 8)), _mm256_loadu_ps(xb + 8),  bsum);
        bsum = _mm256_fmadd_ps(cvt_i8x8_ps(q23),                      _mm256_loadu_ps(xb + 16), bsum);
        bsum = _mm256_fmadd_ps(cvt_i8x8_ps(_mm_srli_si128(q23, 8)), _mm256_loadu_ps(xb + 24), bsum);

        acc = _mm256_fmadd_ps(_mm256_set1_ps(d), bsum, acc);
    }
    return hsum256(acc);
}

static inline float dot_q4_K_avx2(const BlockQ4_K * w, const float * x, int64_t n) {
    const int64_t nb = n / 256;
    const __m128i mask_lo = _mm_set1_epi8(0x0F);
    __m256 acc = _mm256_setzero_ps();

    for (int64_t b = 0; b < nb; ++b) {
        const float d   = fp16_to_fp32(w[b].d);
        const float min = fp16_to_fp32(w[b].dmin);
        const uint8_t * q = w[b].qs;
        const float * xb = x + b * 256;

        int is = 0;
        for (int j = 0; j < 256; j += 64) {
            uint8_t sc1, m1, sc2, m2;
            get_scale_min_k4(is + 0, w[b].scales, &sc1, &m1);
            get_scale_min_k4(is + 1, w[b].scales, &sc2, &m2);
            const __m256 vd1 = _mm256_set1_ps(d * sc1);
            const __m256 vm1 = _mm256_set1_ps(min * m1);
            const __m256 vd2 = _mm256_set1_ps(d * sc2);
            const __m256 vm2 = _mm256_set1_ps(min * m2);

            __m128i bytes0 = _mm_loadu_si128(reinterpret_cast<const __m128i *>(q));
            __m128i bytes1 = _mm_loadu_si128(reinterpret_cast<const __m128i *>(q + 16));

            __m128i lo0 = _mm_and_si128(bytes0, mask_lo);
            __m128i lo1 = _mm_and_si128(bytes1, mask_lo);
            __m128i hi0 = _mm_and_si128(_mm_srli_epi16(bytes0, 4), mask_lo);
            __m128i hi1 = _mm_and_si128(_mm_srli_epi16(bytes1, 4), mask_lo);

            __m256 s_lo = _mm256_setzero_ps();
            __m256 x_lo = _mm256_setzero_ps();
            auto step_lo = [&](__m128i u8v, const float * xp) {
                __m256 xv = _mm256_loadu_ps(xp);
                x_lo = _mm256_add_ps(x_lo, xv);
                s_lo = _mm256_fmadd_ps(cvt_u8x8_ps(u8v), xv, s_lo);
            };
            step_lo(lo0,                      xb + j +  0);
            step_lo(_mm_srli_si128(lo0, 8),   xb + j +  8);
            step_lo(lo1,                      xb + j + 16);
            step_lo(_mm_srli_si128(lo1, 8),   xb + j + 24);
            acc = _mm256_fmadd_ps(vd1, s_lo, acc);
            acc = _mm256_fnmadd_ps(vm1, x_lo, acc);

            __m256 s_hi = _mm256_setzero_ps();
            __m256 x_hi = _mm256_setzero_ps();
            auto step_hi = [&](__m128i u8v, const float * xp) {
                __m256 xv = _mm256_loadu_ps(xp);
                x_hi = _mm256_add_ps(x_hi, xv);
                s_hi = _mm256_fmadd_ps(cvt_u8x8_ps(u8v), xv, s_hi);
            };
            step_hi(hi0,                      xb + j + 32);
            step_hi(_mm_srli_si128(hi0, 8),   xb + j + 40);
            step_hi(hi1,                      xb + j + 48);
            step_hi(_mm_srli_si128(hi1, 8),   xb + j + 56);
            acc = _mm256_fmadd_ps(vd2, s_hi, acc);
            acc = _mm256_fnmadd_ps(vm2, x_hi, acc);

            q += 32;
            is += 2;
        }
    }
    return hsum256(acc);
}

static inline float dot_q5_K_avx2(const BlockQ5_K * w, const float * x, int64_t n) {
    const int64_t nb = n / 256;
    const __m128i mask_lo = _mm_set1_epi8(0x0F);
    const __m128i mask_16 = _mm_set1_epi8(16);
    __m256 acc = _mm256_setzero_ps();

    for (int64_t b = 0; b < nb; ++b) {
        const float d   = fp16_to_fp32(w[b].d);
        const float min = fp16_to_fp32(w[b].dmin);
        const uint8_t * ql = w[b].qs;
        const uint8_t * qh = w[b].qh;
        const float * xb = x + b * 256;

        __m128i h0 = _mm_loadu_si128(reinterpret_cast<const __m128i *>(qh));
        __m128i h1 = _mm_loadu_si128(reinterpret_cast<const __m128i *>(qh + 16));

        int is = 0;
        uint8_t u1 = 1, u2 = 2;
        for (int j = 0; j < 256; j += 64) {
            uint8_t sc1, m1, sc2, m2;
            get_scale_min_k4(is + 0, w[b].scales, &sc1, &m1);
            get_scale_min_k4(is + 1, w[b].scales, &sc2, &m2);
            const __m256 vd1 = _mm256_set1_ps(d * sc1);
            const __m256 vm1 = _mm256_set1_ps(min * m1);
            const __m256 vd2 = _mm256_set1_ps(d * sc2);
            const __m256 vm2 = _mm256_set1_ps(min * m2);

            __m128i bytes0 = _mm_loadu_si128(reinterpret_cast<const __m128i *>(ql));
            __m128i bytes1 = _mm_loadu_si128(reinterpret_cast<const __m128i *>(ql + 16));

            const __m128i vu1 = _mm_set1_epi8(static_cast<char>(u1));
            const __m128i vu2 = _mm_set1_epi8(static_cast<char>(u2));

            // high bit == 16 if (qh & u) != 0
            __m128i hb_lo0 = _mm_and_si128(_mm_cmpeq_epi8(_mm_and_si128(h0, vu1), vu1), mask_16);
            __m128i hb_lo1 = _mm_and_si128(_mm_cmpeq_epi8(_mm_and_si128(h1, vu1), vu1), mask_16);
            __m128i hb_hi0 = _mm_and_si128(_mm_cmpeq_epi8(_mm_and_si128(h0, vu2), vu2), mask_16);
            __m128i hb_hi1 = _mm_and_si128(_mm_cmpeq_epi8(_mm_and_si128(h1, vu2), vu2), mask_16);

            __m128i lo0 = _mm_or_si128(_mm_and_si128(bytes0, mask_lo), hb_lo0);
            __m128i lo1 = _mm_or_si128(_mm_and_si128(bytes1, mask_lo), hb_lo1);
            __m128i hi0 = _mm_or_si128(_mm_and_si128(_mm_srli_epi16(bytes0, 4), mask_lo), hb_hi0);
            __m128i hi1 = _mm_or_si128(_mm_and_si128(_mm_srli_epi16(bytes1, 4), mask_lo), hb_hi1);

            __m256 s_lo = _mm256_setzero_ps();
            __m256 x_lo = _mm256_setzero_ps();
            auto step_lo = [&](__m128i u8v, const float * xp) {
                __m256 xv = _mm256_loadu_ps(xp);
                x_lo = _mm256_add_ps(x_lo, xv);
                s_lo = _mm256_fmadd_ps(cvt_u8x8_ps(u8v), xv, s_lo);
            };
            step_lo(lo0,                      xb + j +  0);
            step_lo(_mm_srli_si128(lo0, 8),   xb + j +  8);
            step_lo(lo1,                      xb + j + 16);
            step_lo(_mm_srli_si128(lo1, 8),   xb + j + 24);
            acc = _mm256_fmadd_ps(vd1, s_lo, acc);
            acc = _mm256_fnmadd_ps(vm1, x_lo, acc);

            __m256 s_hi = _mm256_setzero_ps();
            __m256 x_hi = _mm256_setzero_ps();
            auto step_hi = [&](__m128i u8v, const float * xp) {
                __m256 xv = _mm256_loadu_ps(xp);
                x_hi = _mm256_add_ps(x_hi, xv);
                s_hi = _mm256_fmadd_ps(cvt_u8x8_ps(u8v), xv, s_hi);
            };
            step_hi(hi0,                      xb + j + 32);
            step_hi(_mm_srli_si128(hi0, 8),   xb + j + 40);
            step_hi(hi1,                      xb + j + 48);
            step_hi(_mm_srli_si128(hi1, 8),   xb + j + 56);
            acc = _mm256_fmadd_ps(vd2, s_hi, acc);
            acc = _mm256_fnmadd_ps(vm2, x_hi, acc);

            ql += 32;
            is += 2;
            u1 <<= 2;
            u2 <<= 2;
        }
    }
    return hsum256(acc);
}

static inline float dot_q6_K_avx2(const BlockQ6_K * w, const float * x, int64_t n) {
    const int64_t nb = n / 256;
    const __m128i mask_lo4 = _mm_set1_epi8(0x0F);
    const __m128i mask_hi2 = _mm_set1_epi8(0x03);
    const __m128i sub_32   = _mm_set1_epi8(32);
    __m256 acc = _mm256_setzero_ps();

    for (int64_t b = 0; b < nb; ++b) {
        const float d = fp16_to_fp32(w[b].d);
        const uint8_t * ql = w[b].ql;
        const uint8_t * qh = w[b].qh;
        const int8_t  * sc = w[b].scales;
        const float * xb = x + b * 256;

        for (int n128 = 0; n128 < 256; n128 += 128) {
            const float * x0 = xb + n128;
            // Process 32 lanes (2 sub-blocks of 16 each: l=0..15 and l=16..31)
            for (int l = 0; l < 32; l += 16) {
                const int is = l / 16; // 0 or 1
                __m128i qla = _mm_loadu_si128(reinterpret_cast<const __m128i *>(ql + l));
                __m128i qlb = _mm_loadu_si128(reinterpret_cast<const __m128i *>(ql + l + 32));
                __m128i qhc = _mm_loadu_si128(reinterpret_cast<const __m128i *>(qh + l));

                __m128i q1 = _mm_sub_epi8(_mm_or_si128(_mm_and_si128(qla, mask_lo4), _mm_slli_epi16(_mm_and_si128(qhc, mask_hi2), 4)), sub_32);
                __m128i q2 = _mm_sub_epi8(_mm_or_si128(_mm_and_si128(qlb, mask_lo4), _mm_slli_epi16(_mm_and_si128(_mm_srli_epi16(qhc, 2), mask_hi2), 4)), sub_32);
                __m128i q3 = _mm_sub_epi8(_mm_or_si128(_mm_and_si128(_mm_srli_epi16(qla, 4), mask_lo4), _mm_slli_epi16(_mm_and_si128(_mm_srli_epi16(qhc, 4), mask_hi2), 4)), sub_32);
                __m128i q4 = _mm_sub_epi8(_mm_or_si128(_mm_and_si128(_mm_srli_epi16(qlb, 4), mask_lo4), _mm_slli_epi16(_mm_and_si128(_mm_srli_epi16(qhc, 6), mask_hi2), 4)), sub_32);

                auto accum16 = [&](__m128i qv, float scale_f, const float * xp) {
                    __m256 p = _mm256_mul_ps(cvt_i8x8_ps(qv), _mm256_loadu_ps(xp));
                    p = _mm256_fmadd_ps(cvt_i8x8_ps(_mm_srli_si128(qv, 8)), _mm256_loadu_ps(xp + 8), p);
                    acc = _mm256_fmadd_ps(_mm256_set1_ps(scale_f), p, acc);
                };

                accum16(q1, d * sc[is + 0], x0 + l +  0);
                accum16(q2, d * sc[is + 2], x0 + l + 32);
                accum16(q3, d * sc[is + 4], x0 + l + 64);
                accum16(q4, d * sc[is + 6], x0 + l + 96);
            }
            ql += 64;
            qh += 32;
            sc += 8;
        }
    }
    return hsum256(acc);
}

static inline float dot_iq4_xs_avx2(const BlockIQ4_XS * w, const float * x, int64_t n) {
    const int64_t nb = n / 256;
    const __m128i lut = _mm_load_si128(reinterpret_cast<const __m128i *>(KVALUES_IQ4NL));
    const __m128i mask_lo = _mm_set1_epi8(0x0F);
    __m256 acc = _mm256_setzero_ps();

    for (int64_t b = 0; b < nb; ++b) {
        const float d = fp16_to_fp32(w[b].d);
        const uint8_t * qs = w[b].qs;
        const float * xb = x + b * 256;
        const uint16_t sh = w[b].scales_h;

        for (int ib = 0; ib < 8; ++ib) {
            const int ls = ((w[b].scales_l[ib / 2] >> (4 * (ib % 2))) & 0xF) | (((sh >> (2 * ib)) & 3) << 4);
            const float dl = d * (ls - 32);

            __m128i bytes = _mm_loadu_si128(reinterpret_cast<const __m128i *>(qs));
            __m128i idx_lo = _mm_and_si128(bytes, mask_lo);
            __m128i idx_hi = _mm_and_si128(_mm_srli_epi16(bytes, 4), mask_lo);

            __m128i v_lo = _mm_shuffle_epi8(lut, idx_lo);
            __m128i v_hi = _mm_shuffle_epi8(lut, idx_hi);

            __m256 p = _mm256_mul_ps(cvt_i8x8_ps(v_lo), _mm256_loadu_ps(xb));
            p = _mm256_fmadd_ps(cvt_i8x8_ps(_mm_srli_si128(v_lo, 8)), _mm256_loadu_ps(xb +  8), p);
            p = _mm256_fmadd_ps(cvt_i8x8_ps(v_hi),                      _mm256_loadu_ps(xb + 16), p);
            p = _mm256_fmadd_ps(cvt_i8x8_ps(_mm_srli_si128(v_hi, 8)), _mm256_loadu_ps(xb + 24), p);

            acc = _mm256_fmadd_ps(_mm256_set1_ps(dl), p, acc);

            qs += 16;
            xb += 32;
        }
    }
    return hsum256(acc);
}

static inline float dot_iq4_nl_avx2(const BlockIQ4_NL * w, const float * x, int64_t n) {
    const int64_t nb = n / 32;
    const __m128i lut = _mm_load_si128(reinterpret_cast<const __m128i *>(KVALUES_IQ4NL));
    const __m128i mask_lo = _mm_set1_epi8(0x0F);
    __m256 acc = _mm256_setzero_ps();

    for (int64_t b = 0; b < nb; ++b) {
        const float d = fp16_to_fp32(w[b].d);
        __m128i bytes = _mm_loadu_si128(reinterpret_cast<const __m128i *>(w[b].qs));
        __m128i v_lo = _mm_shuffle_epi8(lut, _mm_and_si128(bytes, mask_lo));
        __m128i v_hi = _mm_shuffle_epi8(lut, _mm_and_si128(_mm_srli_epi16(bytes, 4), mask_lo));

        const float * xb = x + b * 32;
        __m256 p = _mm256_mul_ps(cvt_i8x8_ps(v_lo), _mm256_loadu_ps(xb));
        p = _mm256_fmadd_ps(cvt_i8x8_ps(_mm_srli_si128(v_lo, 8)), _mm256_loadu_ps(xb +  8), p);
        p = _mm256_fmadd_ps(cvt_i8x8_ps(v_hi),                      _mm256_loadu_ps(xb + 16), p);
        p = _mm256_fmadd_ps(cvt_i8x8_ps(_mm_srli_si128(v_hi, 8)), _mm256_loadu_ps(xb + 24), p);
        acc = _mm256_fmadd_ps(_mm256_set1_ps(d), p, acc);
    }
    return hsum256(acc);
}

void quantize_row_bf16(const float * x, uint16_t * y, int64_t n) {
    for (int64_t i = 0; i < n; ++i) {
        y[i] = fp32_to_bf16_round(x[i]);
    }
}

void quantize_row_q8_0(const float * x, BlockQ8_0 * y, int64_t k) {
    assert(k % 32 == 0);
    const int64_t nb = k / 32;
    const __m256 sign_bit = _mm256_set1_ps(-0.0f);
    const __m256i perm = _mm256_setr_epi32(0, 4, 1, 5, 2, 6, 3, 7);

    for (int64_t i = 0; i < nb; ++i) {
        __m256 v0 = _mm256_loadu_ps(x + 0);
        __m256 v1 = _mm256_loadu_ps(x + 8);
        __m256 v2 = _mm256_loadu_ps(x + 16);
        __m256 v3 = _mm256_loadu_ps(x + 24);
        x += 32;

        __m256 max_abs = _mm256_andnot_ps(sign_bit, v0);
        max_abs = _mm256_max_ps(max_abs, _mm256_andnot_ps(sign_bit, v1));
        max_abs = _mm256_max_ps(max_abs, _mm256_andnot_ps(sign_bit, v2));
        max_abs = _mm256_max_ps(max_abs, _mm256_andnot_ps(sign_bit, v3));

        __m128 max4 = _mm_max_ps(_mm256_extractf128_ps(max_abs, 1), _mm256_castps256_ps128(max_abs));
        max4 = _mm_max_ps(max4, _mm_movehl_ps(max4, max4));
        max4 = _mm_max_ss(max4, _mm_movehdup_ps(max4));
        const float max_scalar = _mm_cvtss_f32(max4);

        const float d = max_scalar / 127.0f;
        y[i].d = fp32_to_fp16(d);
        const float id = (max_scalar != 0.0f) ? 127.0f / max_scalar : 0.0f;
        const __m256 mul = _mm256_set1_ps(id);

        v0 = _mm256_round_ps(_mm256_mul_ps(v0, mul), _MM_ROUND_NEAREST);
        v1 = _mm256_round_ps(_mm256_mul_ps(v1, mul), _MM_ROUND_NEAREST);
        v2 = _mm256_round_ps(_mm256_mul_ps(v2, mul), _MM_ROUND_NEAREST);
        v3 = _mm256_round_ps(_mm256_mul_ps(v3, mul), _MM_ROUND_NEAREST);

        __m256i i0 = _mm256_cvtps_epi32(v0);
        __m256i i1 = _mm256_cvtps_epi32(v1);
        __m256i i2 = _mm256_cvtps_epi32(v2);
        __m256i i3 = _mm256_cvtps_epi32(v3);

        i0 = _mm256_packs_epi32(i0, i1);
        i2 = _mm256_packs_epi32(i2, i3);
        i0 = _mm256_packs_epi16(i0, i2);
        i0 = _mm256_permutevar8x32_epi32(i0, perm);
        _mm256_storeu_si256(reinterpret_cast<__m256i *>(y[i].qs), i0);
    }
}

static inline int nearest_int_ggml(float fval) {
    float val = fval + 12582912.0f;
    int i;
    std::memcpy(&i, &val, sizeof(int));
    return (i & 0x007fffff) - 0x00400000;
}

void quantize_row_q8_K(const float * x, BlockQ8_K * y, int64_t k) {
    assert(k % 256 == 0);
    const int64_t nb = k / 256;

    for (int64_t i = 0; i < nb; ++i) {
        float max_val = 0.0f;
        float amax = 0.0f;
        for (int j = 0; j < 256; ++j) {
            const float ax = std::fabs(x[j]);
            if (ax > amax) {
                amax = ax;
                max_val = x[j];
            }
        }
        if (amax == 0.0f) {
            y[i].d = 0.0f;
            std::memset(y[i].qs, 0, sizeof(y[i].qs));
            std::memset(y[i].bsums, 0, sizeof(y[i].bsums));
            x += 256;
            continue;
        }
        const float iscale = -127.0f / max_val;
        for (int j = 0; j < 256; ++j) {
            const int v = nearest_int_ggml(iscale * x[j]);
            y[i].qs[j] = static_cast<int8_t>(std::min(127, v));
        }
        for (int j = 0; j < 16; ++j) {
            int sum = 0;
            for (int ii = 0; ii < 16; ++ii) {
                sum += y[i].qs[j * 16 + ii];
            }
            y[i].bsums[j] = static_cast<int16_t>(sum);
        }
        y[i].d = 1.0f / iscale;
        x += 256;
    }
}

static inline __m256i mul_add_epi8_avx2(__m256i x, __m256i y) {
    const __m256i ax = _mm256_sign_epi8(x, x);
    const __m256i sy = _mm256_sign_epi8(y, x);
    return _mm256_maddubs_epi16(ax, sy);
}

static inline __m256 mul_sum_i8_pairs_float_avx2(__m256i x, __m256i y) {
    const __m256i dot = mul_add_epi8_avx2(x, y);
    const __m256i ones = _mm256_set1_epi16(1);
    return _mm256_cvtepi32_ps(_mm256_madd_epi16(ones, dot));
}

static inline __m256i get_scale_shuffle_k4(int i) {
    alignas(32) static constexpr uint8_t k_shuffle[256] = {
         0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1,
         2, 3, 2, 3, 2, 3, 2, 3, 2, 3, 2, 3, 2, 3, 2, 3, 2, 3, 2, 3, 2, 3, 2, 3, 2, 3, 2, 3, 2, 3, 2, 3,
         4, 5, 4, 5, 4, 5, 4, 5, 4, 5, 4, 5, 4, 5, 4, 5, 4, 5, 4, 5, 4, 5, 4, 5, 4, 5, 4, 5, 4, 5, 4, 5,
         6, 7, 6, 7, 6, 7, 6, 7, 6, 7, 6, 7, 6, 7, 6, 7, 6, 7, 6, 7, 6, 7, 6, 7, 6, 7, 6, 7, 6, 7, 6, 7,
         8, 9, 8, 9, 8, 9, 8, 9, 8, 9, 8, 9, 8, 9, 8, 9, 8, 9, 8, 9, 8, 9, 8, 9, 8, 9, 8, 9, 8, 9, 8, 9,
        10,11,10,11,10,11,10,11,10,11,10,11,10,11,10,11,10,11,10,11,10,11,10,11,10,11,10,11,10,11,10,11,
        12,13,12,13,12,13,12,13,12,13,12,13,12,13,12,13,12,13,12,13,12,13,12,13,12,13,12,13,12,13,12,13,
        14,15,14,15,14,15,14,15,14,15,14,15,14,15,14,15,14,15,14,15,14,15,14,15,14,15,14,15,14,15,14,15
    };
    return _mm256_load_si256(reinterpret_cast<const __m256i *>(k_shuffle) + i);
}

static inline __m128i get_scale_shuffle_q6k(int i) {
    alignas(16) static constexpr uint8_t k_shuffle[128] = {
         0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1,
         2, 2, 2, 2, 2, 2, 2, 2, 3, 3, 3, 3, 3, 3, 3, 3,
         4, 4, 4, 4, 4, 4, 4, 4, 5, 5, 5, 5, 5, 5, 5, 5,
         6, 6, 6, 6, 6, 6, 6, 6, 7, 7, 7, 7, 7, 7, 7, 7,
         8, 8, 8, 8, 8, 8, 8, 8, 9, 9, 9, 9, 9, 9, 9, 9,
        10,10,10,10,10,10,10,10,11,11,11,11,11,11,11,11,
        12,12,12,12,12,12,12,12,13,13,13,13,13,13,13,13,
        14,14,14,14,14,14,14,14,15,15,15,15,15,15,15,15
    };
    return _mm_load_si128(reinterpret_cast<const __m128i *>(k_shuffle) + i);
}

float vec_dot_q8_0_q8_0(const void * vx, const void * vy, int64_t n) {
    const int64_t nb = n / 32;
    const auto * x = static_cast<const BlockQ8_0 *>(vx);
    const auto * y = static_cast<const BlockQ8_0 *>(vy);
    __m256 acc = _mm256_setzero_ps();
    for (int64_t ib = 0; ib < nb; ++ib) {
        const __m256 d = _mm256_set1_ps(fp16_to_fp32(x[ib].d) * fp16_to_fp32(y[ib].d));
        const __m256i qx = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(x[ib].qs));
        const __m256i qy = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(y[ib].qs));
        acc = _mm256_fmadd_ps(d, mul_sum_i8_pairs_float_avx2(qx, qy), acc);
    }
    return hsum256(acc);
}

float vec_dot_q4_K_q8_K(const void * vx, const void * vy, int64_t n) {
#if defined(__AVX512F__) && defined(__AVX512BW__) && defined(__AVX512VNNI__)
    const int64_t nb = n / 256;
    const auto * x = static_cast<const BlockQ4_K *>(vx);
    const auto * y = static_cast<const BlockQ8_K *>(vy);
    constexpr uint32_t kmask1 = 0x3f3f3f3fu;
    constexpr uint32_t kmask2 = 0x0f0f0f0fu;
    constexpr uint32_t kmask3 = 0x03030303u;
    uint32_t utmp[4];

    const __m256i m4 = _mm256_set1_epi8(0x0F);
    __m512 acc = _mm512_setzero_ps();
    __m128 acc_m = _mm_setzero_ps();

    for (int64_t i = 0; i < nb; ++i) {
        const float d = y[i].d * fp16_to_fp32(x[i].d);
        const float dmin = -y[i].d * fp16_to_fp32(x[i].dmin);

        std::memcpy(utmp, x[i].scales, 12);
        utmp[3] = ((utmp[2] >> 4) & kmask2) | (((utmp[1] >> 6) & kmask3) << 4);
        const uint32_t uaux = utmp[1] & kmask1;
        utmp[1] = (utmp[2] & kmask2) | (((utmp[0] >> 6) & kmask3) << 4);
        utmp[2] = uaux;
        utmp[0] &= kmask1;

        const uint8_t * sc_u8 = reinterpret_cast<const uint8_t *>(utmp);
        const __m128i mins_16 = _mm_cvtepu8_epi16(_mm_set_epi32(0, 0, static_cast<int>(utmp[3]), static_cast<int>(utmp[2])));
        const __m256i q8sums = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(y[i].bsums));
        const __m128i q8s = _mm_hadd_epi16(_mm256_extracti128_si256(q8sums, 0), _mm256_extracti128_si256(q8sums, 1));
        const __m128i prod = _mm_madd_epi16(mins_16, q8s);
        acc_m = _mm_fmadd_ps(_mm_set1_ps(dmin), _mm_cvtepi32_ps(prod), acc_m);

        const uint8_t * q4 = x[i].qs;
        const int8_t  * q8 = y[i].qs;
        __m512i sumi = _mm512_setzero_si512();
        for (int j = 0; j < 4; ++j) {
            const __m256i q4bits = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(q4)); q4 += 32;
            const __m256i q4l = _mm256_and_si256(q4bits, m4);
            const __m256i q4h = _mm256_and_si256(_mm256_srli_epi16(q4bits, 4), m4);
            const __m512i q4_64 = _mm512_inserti64x4(_mm512_castsi256_si512(q4l), q4h, 1);
            const __m512i q8_64 = _mm512_loadu_si512(q8); q8 += 64;
            const __m512i dp = _mm512_dpbusd_epi32(_mm512_setzero_si512(), q4_64, q8_64);
            const __m512i sc_v = _mm512_inserti64x4(
                _mm512_castsi256_si512(_mm256_set1_epi32(sc_u8[2 * j])),
                _mm256_set1_epi32(sc_u8[2 * j + 1]), 1);
            sumi = _mm512_add_epi32(sumi, _mm512_mullo_epi32(dp, sc_v));
        }
        acc = _mm512_fmadd_ps(_mm512_set1_ps(d), _mm512_cvtepi32_ps(sumi), acc);
    }

    acc_m = _mm_add_ps(acc_m, _mm_movehl_ps(acc_m, acc_m));
    acc_m = _mm_add_ss(acc_m, _mm_movehdup_ps(acc_m));
    return _mm512_reduce_add_ps(acc) + _mm_cvtss_f32(acc_m);
#else
    const int64_t nb = n / 256;
    const auto * x = static_cast<const BlockQ4_K *>(vx);
    const auto * y = static_cast<const BlockQ8_K *>(vy);
    constexpr uint32_t kmask1 = 0x3f3f3f3fu;
    constexpr uint32_t kmask2 = 0x0f0f0f0fu;
    constexpr uint32_t kmask3 = 0x03030303u;
    uint32_t utmp[4];

    const __m256i m4 = _mm256_set1_epi8(0x0F);
    __m256 acc = _mm256_setzero_ps();
    __m128 acc_m = _mm_setzero_ps();

    for (int64_t i = 0; i < nb; ++i) {
        const float d = y[i].d * fp16_to_fp32(x[i].d);
        const float dmin = -y[i].d * fp16_to_fp32(x[i].dmin);

        std::memcpy(utmp, x[i].scales, 12);
        utmp[3] = ((utmp[2] >> 4) & kmask2) | (((utmp[1] >> 6) & kmask3) << 4);
        const uint32_t uaux = utmp[1] & kmask1;
        utmp[1] = (utmp[2] & kmask2) | (((utmp[0] >> 6) & kmask3) << 4);
        utmp[2] = uaux;
        utmp[0] &= kmask1;

        const uint8_t * q4 = x[i].qs;
        const int8_t  * q8 = y[i].qs;

        const __m256i mins_and_scales = _mm256_cvtepu8_epi16(
            _mm_set_epi32(static_cast<int>(utmp[3]), static_cast<int>(utmp[2]),
                          static_cast<int>(utmp[1]), static_cast<int>(utmp[0])));

        const __m256i q8sums = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(y[i].bsums));
        const __m128i q8s = _mm_hadd_epi16(_mm256_extracti128_si256(q8sums, 0), _mm256_extracti128_si256(q8sums, 1));
        const __m128i prod = _mm_madd_epi16(_mm256_extracti128_si256(mins_and_scales, 1), q8s);
        acc_m = _mm_fmadd_ps(_mm_set1_ps(dmin), _mm_cvtepi32_ps(prod), acc_m);

        const __m128i sc128 = _mm256_extracti128_si256(mins_and_scales, 0);
        const __m256i scales = _mm256_set_m128i(sc128, sc128);

        __m256i sumi = _mm256_setzero_si256();
        for (int j = 0; j < 4; ++j) {
            const __m256i scale_l = _mm256_shuffle_epi8(scales, get_scale_shuffle_k4(2 * j + 0));
            const __m256i scale_h = _mm256_shuffle_epi8(scales, get_scale_shuffle_k4(2 * j + 1));

            const __m256i q4bits = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(q4)); q4 += 32;
            const __m256i q4l = _mm256_and_si256(q4bits, m4);
            const __m256i q4h = _mm256_and_si256(_mm256_srli_epi16(q4bits, 4), m4);

            const __m256i q8l = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(q8)); q8 += 32;
            __m256i p16l = _mm256_maddubs_epi16(q4l, q8l);
            p16l = _mm256_madd_epi16(scale_l, p16l);

            const __m256i q8h = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(q8)); q8 += 32;
            __m256i p16h = _mm256_maddubs_epi16(q4h, q8h);
            p16h = _mm256_madd_epi16(scale_h, p16h);

            sumi = _mm256_add_epi32(sumi, _mm256_add_epi32(p16l, p16h));
        }

        acc = _mm256_fmadd_ps(_mm256_set1_ps(d), _mm256_cvtepi32_ps(sumi), acc);
    }

    acc_m = _mm_add_ps(acc_m, _mm_movehl_ps(acc_m, acc_m));
    acc_m = _mm_add_ss(acc_m, _mm_movehdup_ps(acc_m));
    return hsum256(acc) + _mm_cvtss_f32(acc_m);
#endif
}

float vec_dot_q5_K_q8_K(const void * vx, const void * vy, int64_t n) {
    const int64_t nb = n / 256;
    const auto * x = static_cast<const BlockQ5_K *>(vx);
    const auto * y = static_cast<const BlockQ8_K *>(vy);
    constexpr uint32_t kmask1 = 0x3f3f3f3fu;
    constexpr uint32_t kmask2 = 0x0f0f0f0fu;
    constexpr uint32_t kmask3 = 0x03030303u;
    uint32_t utmp[4];

    const __m256i m4 = _mm256_set1_epi8(0x0F);
    const __m128i mzero = _mm_setzero_si128();
    const __m256i mone = _mm256_set1_epi8(1);

    __m256 acc = _mm256_setzero_ps();
    float summs = 0.0f;

    for (int64_t i = 0; i < nb; ++i) {
        const uint8_t * q5 = x[i].qs;
        const int8_t  * q8 = y[i].qs;

        const float d = y[i].d * fp16_to_fp32(x[i].d);
        const float dmin = -y[i].d * fp16_to_fp32(x[i].dmin);

        std::memcpy(utmp, x[i].scales, 12);
        utmp[3] = ((utmp[2] >> 4) & kmask2) | (((utmp[1] >> 6) & kmask3) << 4);
        const uint32_t uaux = utmp[1] & kmask1;
        utmp[1] = (utmp[2] & kmask2) | (((utmp[0] >> 6) & kmask3) << 4);
        utmp[2] = uaux;
        utmp[0] &= kmask1;

        const __m256i mins_and_scales = _mm256_cvtepu8_epi16(
            _mm_set_epi32(static_cast<int>(utmp[3]), static_cast<int>(utmp[2]),
                          static_cast<int>(utmp[1]), static_cast<int>(utmp[0])));

        const __m256i q8sums = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(y[i].bsums));
        const __m128i q8s = _mm_hadd_epi16(_mm256_extracti128_si256(q8sums, 0), _mm256_extracti128_si256(q8sums, 1));
        const __m128i prod = _mm_madd_epi16(_mm256_extracti128_si256(mins_and_scales, 1), q8s);
        const __m128i hsum = _mm_hadd_epi32(_mm_hadd_epi32(prod, mzero), mzero);
        summs += dmin * static_cast<float>(_mm_extract_epi32(hsum, 0));

        const __m128i sc128 = _mm256_extracti128_si256(mins_and_scales, 0);
        const __m256i scales = _mm256_set_m128i(sc128, sc128);

        const __m256i hbits = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(x[i].qh));
        __m256i hmask = mone;
        __m256i sumi = _mm256_setzero_si256();
        int bit = 0;

        for (int j = 0; j < 4; ++j) {
            const __m256i scale_0 = _mm256_shuffle_epi8(scales, get_scale_shuffle_k4(2 * j + 0));
            const __m256i scale_1 = _mm256_shuffle_epi8(scales, get_scale_shuffle_k4(2 * j + 1));

            const __m256i q5bits = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(q5)); q5 += 32;

            const __m256i q5l_0 = _mm256_and_si256(q5bits, m4);
            const __m256i q5h_0 = _mm256_slli_epi16(_mm256_srli_epi16(_mm256_and_si256(hbits, hmask), bit++), 4);
            const __m256i q5_0  = _mm256_add_epi8(q5l_0, q5h_0);
            hmask = _mm256_slli_epi16(hmask, 1);

            const __m256i q5l_1 = _mm256_and_si256(_mm256_srli_epi16(q5bits, 4), m4);
            const __m256i q5h_1 = _mm256_slli_epi16(_mm256_srli_epi16(_mm256_and_si256(hbits, hmask), bit++), 4);
            const __m256i q5_1  = _mm256_add_epi8(q5l_1, q5h_1);
            hmask = _mm256_slli_epi16(hmask, 1);

            const __m256i q8_0 = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(q8)); q8 += 32;
            const __m256i q8_1 = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(q8)); q8 += 32;

            __m256i p16_0 = _mm256_maddubs_epi16(q5_0, q8_0);
            __m256i p16_1 = _mm256_maddubs_epi16(q5_1, q8_1);
            p16_0 = _mm256_madd_epi16(scale_0, p16_0);
            p16_1 = _mm256_madd_epi16(scale_1, p16_1);

            sumi = _mm256_add_epi32(sumi, _mm256_add_epi32(p16_0, p16_1));
        }

        acc = _mm256_fmadd_ps(_mm256_set1_ps(d), _mm256_cvtepi32_ps(sumi), acc);
    }

    return hsum256(acc) + summs;
}

float vec_dot_q6_K_q8_K(const void * vx, const void * vy, int64_t n) {
    const int64_t nb = n / 256;
    const auto * x = static_cast<const BlockQ6_K *>(vx);
    const auto * y = static_cast<const BlockQ8_K *>(vy);

    const __m256i m3 = _mm256_set1_epi8(3);
    const __m256i m15 = _mm256_set1_epi8(15);
    __m256 acc = _mm256_setzero_ps();

    for (int64_t i = 0; i < nb; ++i) {
        const float d = y[i].d * fp16_to_fp32(x[i].d);

        const uint8_t * q4 = x[i].ql;
        const uint8_t * qh = x[i].qh;
        const int8_t  * q8 = y[i].qs;

        const __m256i q8sums = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(y[i].bsums));
        const __m128i scales = _mm_loadu_si128(reinterpret_cast<const __m128i *>(x[i].scales));
        const __m256i scales_16 = _mm256_cvtepi8_epi16(scales);
        const __m256i q8sclsub = _mm256_slli_epi32(_mm256_madd_epi16(q8sums, scales_16), 5);

        __m256i sumi = _mm256_setzero_si256();
        int is = 0;

        for (int j = 0; j < 2; ++j) {
            const __m256i q4bits1 = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(q4)); q4 += 32;
            const __m256i q4bits2 = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(q4)); q4 += 32;
            const __m256i q4bitsH = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(qh)); qh += 32;

            const __m256i q4h_0 = _mm256_slli_epi16(_mm256_and_si256(q4bitsH, m3), 4);
            const __m256i q4h_1 = _mm256_slli_epi16(_mm256_and_si256(q4bitsH, _mm256_set1_epi8(12)), 2);
            const __m256i q4h_2 = _mm256_and_si256(q4bitsH, _mm256_set1_epi8(48));
            const __m256i q4h_3 = _mm256_srli_epi16(_mm256_and_si256(q4bitsH, _mm256_set1_epi8(-64)), 2);

            const __m256i q4_0 = _mm256_or_si256(_mm256_and_si256(q4bits1, m15), q4h_0);
            const __m256i q4_1 = _mm256_or_si256(_mm256_and_si256(q4bits2, m15), q4h_1);
            const __m256i q4_2 = _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(q4bits1, 4), m15), q4h_2);
            const __m256i q4_3 = _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(q4bits2, 4), m15), q4h_3);

            const __m256i q8_0 = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(q8)); q8 += 32;
            const __m256i q8_1 = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(q8)); q8 += 32;
            const __m256i q8_2 = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(q8)); q8 += 32;
            const __m256i q8_3 = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(q8)); q8 += 32;

            __m256i p16_0 = _mm256_maddubs_epi16(q4_0, q8_0);
            __m256i p16_1 = _mm256_maddubs_epi16(q4_1, q8_1);
            __m256i p16_2 = _mm256_maddubs_epi16(q4_2, q8_2);
            __m256i p16_3 = _mm256_maddubs_epi16(q4_3, q8_3);

            const __m128i scale_0 = _mm_shuffle_epi8(scales, get_scale_shuffle_q6k(is + 0));
            const __m128i scale_1 = _mm_shuffle_epi8(scales, get_scale_shuffle_q6k(is + 1));
            const __m128i scale_2 = _mm_shuffle_epi8(scales, get_scale_shuffle_q6k(is + 2));
            const __m128i scale_3 = _mm_shuffle_epi8(scales, get_scale_shuffle_q6k(is + 3));
            is += 4;

            p16_0 = _mm256_madd_epi16(_mm256_cvtepi8_epi16(scale_0), p16_0);
            p16_1 = _mm256_madd_epi16(_mm256_cvtepi8_epi16(scale_1), p16_1);
            p16_2 = _mm256_madd_epi16(_mm256_cvtepi8_epi16(scale_2), p16_2);
            p16_3 = _mm256_madd_epi16(_mm256_cvtepi8_epi16(scale_3), p16_3);

            sumi = _mm256_add_epi32(sumi, _mm256_add_epi32(p16_0, p16_1));
            sumi = _mm256_add_epi32(sumi, _mm256_add_epi32(p16_2, p16_3));
        }

        sumi = _mm256_sub_epi32(sumi, q8sclsub);
        acc = _mm256_fmadd_ps(_mm256_set1_ps(d), _mm256_cvtepi32_ps(sumi), acc);
    }

    return hsum256(acc);
}

float vec_dot_iq4_xs_q8_K(const void * vx, const void * vy, int64_t n) {
#if defined(__AVX512F__) && defined(__AVX512BW__) && defined(__AVX512VNNI__)
    alignas(16) static constexpr uint8_t KVALUES_IQ4NL_U8[16] = {
        1, 24, 45, 63, 79, 93, 106, 118, 129, 141, 153, 166, 181, 197, 217, 241
    };
    const int64_t nb = n / 256;
    const auto * x = static_cast<const BlockIQ4_XS *>(vx);
    const auto * y = static_cast<const BlockQ8_K *>(vy);
    const __m512i values512 = _mm512_broadcast_i32x4(_mm_load_si128(reinterpret_cast<const __m128i *>(KVALUES_IQ4NL_U8)));
    const __m128i m4b = _mm_set1_epi8(0x0F);
    __m512 accum = _mm512_setzero_ps();
    float acc_bias = 0.0f;

    for (int64_t ibl = 0; ibl < nb; ++ibl) {
        const uint8_t * qs = x[ibl].qs;
        const int8_t  * q8 = y[ibl].qs;
        const int16_t * bs = y[ibl].bsums;
        uint16_t sh = x[ibl].scales_h;
        __m512i sumi = _mm512_setzero_si512();
        int32_t bias_i32 = 0;

        for (int ib = 0; ib < 8; ib += 2) {
            const __m128i q4bits_1 = _mm_loadu_si128(reinterpret_cast<const __m128i *>(qs)); qs += 16;
            const __m128i q4bits_2 = _mm_loadu_si128(reinterpret_cast<const __m128i *>(qs)); qs += 16;
            const __m256i nib1 = _mm256_set_m128i(_mm_and_si128(_mm_srli_epi16(q4bits_1, 4), m4b), _mm_and_si128(q4bits_1, m4b));
            const __m256i nib2 = _mm256_set_m128i(_mm_and_si128(_mm_srli_epi16(q4bits_2, 4), m4b), _mm_and_si128(q4bits_2, m4b));
            const __m512i u8_w64 = _mm512_shuffle_epi8(values512, _mm512_inserti64x4(_mm512_castsi256_si512(nib1), nib2, 1));
            const __m512i q8_64  = _mm512_loadu_si512(q8); q8 += 64;
            const __m512i dp     = _mm512_dpbusd_epi32(_mm512_setzero_si512(), u8_w64, q8_64);

            const int32_t ls1 = static_cast<int32_t>(((x[ibl].scales_l[ib / 2] & 0xf) | ((sh << 4) & 0x30)) - 32);
            const int32_t ls2 = static_cast<int32_t>(((x[ibl].scales_l[ib / 2] >>  4) | ((sh << 2) & 0x30)) - 32);
            sh >>= 4;
            const __m512i ls_v = _mm512_inserti64x4(
                _mm512_castsi256_si512(_mm256_set1_epi32(ls1)),
                _mm256_set1_epi32(ls2), 1);
            sumi = _mm512_add_epi32(sumi, _mm512_mullo_epi32(dp, ls_v));
            bias_i32 += ls1 * (static_cast<int32_t>(bs[2 * ib]) + bs[2 * ib + 1])
                      + ls2 * (static_cast<int32_t>(bs[2 * ib + 2]) + bs[2 * ib + 3]);
        }
        const float d = fp16_to_fp32(x[ibl].d) * y[ibl].d;
        accum = _mm512_fmadd_ps(_mm512_set1_ps(d), _mm512_cvtepi32_ps(sumi), accum);
        acc_bias -= d * static_cast<float>(bias_i32 * 128);
    }
    return _mm512_reduce_add_ps(accum) + acc_bias;
#else
    const int64_t nb = n / 256;
    const auto * x = static_cast<const BlockIQ4_XS *>(vx);
    const auto * y = static_cast<const BlockQ8_K *>(vy);

    const __m128i values128 = _mm_load_si128(reinterpret_cast<const __m128i *>(KVALUES_IQ4NL));
    const __m128i m4b = _mm_set1_epi8(0x0F);
    __m256 accum = _mm256_setzero_ps();

    for (int64_t ibl = 0; ibl < nb; ++ibl) {
        const uint8_t * qs = x[ibl].qs;
        const int8_t  * q8 = y[ibl].qs;
        uint16_t sh = x[ibl].scales_h;
        __m256i sumi1 = _mm256_setzero_si256();
        __m256i sumi2 = _mm256_setzero_si256();

        for (int ib = 0; ib < 8; ib += 2) {
            const __m128i q4bits_1 = _mm_loadu_si128(reinterpret_cast<const __m128i *>(qs)); qs += 16;
            const __m128i q4bits_2 = _mm_loadu_si128(reinterpret_cast<const __m128i *>(qs)); qs += 16;
            const __m256i q8b_1 = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(q8)); q8 += 32;
            const __m256i q8b_2 = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(q8)); q8 += 32;

            const __m256i q4b_1 = _mm256_set_m128i(
                _mm_shuffle_epi8(values128, _mm_and_si128(_mm_srli_epi16(q4bits_1, 4), m4b)),
                _mm_shuffle_epi8(values128, _mm_and_si128(q4bits_1, m4b)));
            const __m256i q4b_2 = _mm256_set_m128i(
                _mm_shuffle_epi8(values128, _mm_and_si128(_mm_srli_epi16(q4bits_2, 4), m4b)),
                _mm_shuffle_epi8(values128, _mm_and_si128(q4bits_2, m4b)));

            const __m256i p16_1 = mul_add_epi8_avx2(q4b_1, q8b_1);
            const __m256i p16_2 = mul_add_epi8_avx2(q4b_2, q8b_2);

            const int16_t ls1 = static_cast<int16_t>(((x[ibl].scales_l[ib / 2] & 0xf) | ((sh << 4) & 0x30)) - 32);
            const int16_t ls2 = static_cast<int16_t>(((x[ibl].scales_l[ib / 2] >>  4) | ((sh << 2) & 0x30)) - 32);
            sh >>= 4;

            sumi1 = _mm256_add_epi32(_mm256_madd_epi16(p16_1, _mm256_set1_epi16(ls1)), sumi1);
            sumi2 = _mm256_add_epi32(_mm256_madd_epi16(p16_2, _mm256_set1_epi16(ls2)), sumi2);
        }

        accum = _mm256_fmadd_ps(
            _mm256_set1_ps(fp16_to_fp32(x[ibl].d) * y[ibl].d),
            _mm256_cvtepi32_ps(_mm256_add_epi32(sumi1, sumi2)),
            accum);
    }

    return hsum256(accum);
#endif
}

namespace {

template <int NT>
void vec_dot_q4_K_q8_K_multi_t(const void * vx, const BlockQ8_K * const * vy_ptrs, int64_t n, float * out) {
#if defined(__AVX512F__) && defined(__AVX512BW__) && defined(__AVX512VNNI__)
    const int64_t nb = n / 256;
    const auto * x = static_cast<const BlockQ4_K *>(vx);
    constexpr uint32_t kmask1 = 0x3f3f3f3fu;
    constexpr uint32_t kmask2 = 0x0f0f0f0fu;
    constexpr uint32_t kmask3 = 0x03030303u;
    uint32_t utmp[4];

    const __m256i m4 = _mm256_set1_epi8(0x0F);
    __m512 acc[NT];
    __m128 acc_m[NT];
    for (int t = 0; t < NT; ++t) {
        acc[t]   = _mm512_setzero_ps();
        acc_m[t] = _mm_setzero_ps();
    }

    for (int64_t i = 0; i < nb; ++i) {
        const float dx     = fp16_to_fp32(x[i].d);
        const float dx_min = fp16_to_fp32(x[i].dmin);

        std::memcpy(utmp, x[i].scales, 12);
        utmp[3] = ((utmp[2] >> 4) & kmask2) | (((utmp[1] >> 6) & kmask3) << 4);
        const uint32_t uaux = utmp[1] & kmask1;
        utmp[1] = (utmp[2] & kmask2) | (((utmp[0] >> 6) & kmask3) << 4);
        utmp[2] = uaux;
        utmp[0] &= kmask1;

        const uint8_t * sc_u8 = reinterpret_cast<const uint8_t *>(utmp);
        const __m128i mins_16 = _mm_cvtepu8_epi16(_mm_set_epi32(0, 0, static_cast<int>(utmp[3]), static_cast<int>(utmp[2])));
        for (int t = 0; t < NT; ++t) {
            const BlockQ8_K & yt = vy_ptrs[t][i];
            const __m256i q8sums = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(yt.bsums));
            const __m128i q8s = _mm_hadd_epi16(_mm256_extracti128_si256(q8sums, 0), _mm256_extracti128_si256(q8sums, 1));
            const __m128i prod = _mm_madd_epi16(mins_16, q8s);
            acc_m[t] = _mm_fmadd_ps(_mm_set1_ps(-yt.d * dx_min), _mm_cvtepi32_ps(prod), acc_m[t]);
        }

        const uint8_t * q4 = x[i].qs;
        __m512i sumi[NT];
        for (int t = 0; t < NT; ++t) sumi[t] = _mm512_setzero_si512();

        for (int j = 0; j < 4; ++j) {
            const __m256i q4bits = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(q4)); q4 += 32;
            const __m256i q4l = _mm256_and_si256(q4bits, m4);
            const __m256i q4h = _mm256_and_si256(_mm256_srli_epi16(q4bits, 4), m4);
            const __m512i q4_64 = _mm512_inserti64x4(_mm512_castsi256_si512(q4l), q4h, 1);
            const __m512i sc_v = _mm512_inserti64x4(
                _mm512_castsi256_si512(_mm256_set1_epi32(sc_u8[2 * j])),
                _mm256_set1_epi32(sc_u8[2 * j + 1]), 1);
            for (int t = 0; t < NT; ++t) {
                const __m512i q8_64 = _mm512_loadu_si512(vy_ptrs[t][i].qs + j * 64);
                const __m512i dp = _mm512_dpbusd_epi32(_mm512_setzero_si512(), q4_64, q8_64);
                sumi[t] = _mm512_add_epi32(sumi[t], _mm512_mullo_epi32(dp, sc_v));
            }
        }
        for (int t = 0; t < NT; ++t) {
            acc[t] = _mm512_fmadd_ps(_mm512_set1_ps(vy_ptrs[t][i].d * dx), _mm512_cvtepi32_ps(sumi[t]), acc[t]);
        }
    }

    for (int t = 0; t < NT; ++t) {
        __m128 am = _mm_add_ps(acc_m[t], _mm_movehl_ps(acc_m[t], acc_m[t]));
        am = _mm_add_ss(am, _mm_movehdup_ps(am));
        out[t] = _mm512_reduce_add_ps(acc[t]) + _mm_cvtss_f32(am);
    }
#else
    const int64_t nb = n / 256;
    const auto * x = static_cast<const BlockQ4_K *>(vx);
    constexpr uint32_t kmask1 = 0x3f3f3f3fu;
    constexpr uint32_t kmask2 = 0x0f0f0f0fu;
    constexpr uint32_t kmask3 = 0x03030303u;
    uint32_t utmp[4];

    const __m256i m4 = _mm256_set1_epi8(0x0F);
    __m256 acc[NT];
    __m128 acc_m[NT];
    for (int t = 0; t < NT; ++t) {
        acc[t]   = _mm256_setzero_ps();
        acc_m[t] = _mm_setzero_ps();
    }

    for (int64_t i = 0; i < nb; ++i) {
        const float dx     = fp16_to_fp32(x[i].d);
        const float dx_min = fp16_to_fp32(x[i].dmin);

        std::memcpy(utmp, x[i].scales, 12);
        utmp[3] = ((utmp[2] >> 4) & kmask2) | (((utmp[1] >> 6) & kmask3) << 4);
        const uint32_t uaux = utmp[1] & kmask1;
        utmp[1] = (utmp[2] & kmask2) | (((utmp[0] >> 6) & kmask3) << 4);
        utmp[2] = uaux;
        utmp[0] &= kmask1;

        const uint8_t * q4 = x[i].qs;
        const __m256i mins_and_scales = _mm256_cvtepu8_epi16(
            _mm_set_epi32(static_cast<int>(utmp[3]), static_cast<int>(utmp[2]),
                          static_cast<int>(utmp[1]), static_cast<int>(utmp[0])));
        const __m128i mins_16 = _mm256_extracti128_si256(mins_and_scales, 1);
        const __m128i sc128   = _mm256_extracti128_si256(mins_and_scales, 0);
        const __m256i scales  = _mm256_set_m128i(sc128, sc128);

        for (int t = 0; t < NT; ++t) {
            const BlockQ8_K & yt = vy_ptrs[t][i];
            const __m256i q8sums = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(yt.bsums));
            const __m128i q8s = _mm_hadd_epi16(_mm256_extracti128_si256(q8sums, 0), _mm256_extracti128_si256(q8sums, 1));
            const __m128i prod = _mm_madd_epi16(mins_16, q8s);
            acc_m[t] = _mm_fmadd_ps(_mm_set1_ps(-yt.d * dx_min), _mm_cvtepi32_ps(prod), acc_m[t]);
        }

        __m256i sumi[NT];
        for (int t = 0; t < NT; ++t) sumi[t] = _mm256_setzero_si256();

        for (int j = 0; j < 4; ++j) {
            const __m256i scale_l = _mm256_shuffle_epi8(scales, get_scale_shuffle_k4(2 * j + 0));
            const __m256i scale_h = _mm256_shuffle_epi8(scales, get_scale_shuffle_k4(2 * j + 1));

            const __m256i q4bits = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(q4)); q4 += 32;
            const __m256i q4l = _mm256_and_si256(q4bits, m4);
            const __m256i q4h = _mm256_and_si256(_mm256_srli_epi16(q4bits, 4), m4);

            for (int t = 0; t < NT; ++t) {
                const int8_t * q8 = vy_ptrs[t][i].qs + j * 64;
                const __m256i q8l = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(q8));
                __m256i p16l = _mm256_maddubs_epi16(q4l, q8l);
                p16l = _mm256_madd_epi16(scale_l, p16l);

                const __m256i q8h = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(q8 + 32));
                __m256i p16h = _mm256_maddubs_epi16(q4h, q8h);
                p16h = _mm256_madd_epi16(scale_h, p16h);

                sumi[t] = _mm256_add_epi32(sumi[t], _mm256_add_epi32(p16l, p16h));
            }
        }

        for (int t = 0; t < NT; ++t) {
            acc[t] = _mm256_fmadd_ps(_mm256_set1_ps(vy_ptrs[t][i].d * dx), _mm256_cvtepi32_ps(sumi[t]), acc[t]);
        }
    }

    for (int t = 0; t < NT; ++t) {
        __m128 am = _mm_add_ps(acc_m[t], _mm_movehl_ps(acc_m[t], acc_m[t]));
        am = _mm_add_ss(am, _mm_movehdup_ps(am));
        out[t] = hsum256(acc[t]) + _mm_cvtss_f32(am);
    }
#endif
}

template <int NT>
void vec_dot_iq4_xs_q8_K_multi_t(const void * vx, const BlockQ8_K * const * vy_ptrs, int64_t n, float * out) {
#if defined(__AVX512F__) && defined(__AVX512BW__) && defined(__AVX512VNNI__)
    alignas(16) static constexpr uint8_t KVALUES_IQ4NL_U8[16] = {
        1, 24, 45, 63, 79, 93, 106, 118, 129, 141, 153, 166, 181, 197, 217, 241
    };
    const int64_t nb = n / 256;
    const auto * x = static_cast<const BlockIQ4_XS *>(vx);
    const __m512i values512 = _mm512_broadcast_i32x4(_mm_load_si128(reinterpret_cast<const __m128i *>(KVALUES_IQ4NL_U8)));
    const __m128i m4b = _mm_set1_epi8(0x0F);
    __m512 accum[NT];
    float acc_bias[NT];
    for (int t = 0; t < NT; ++t) {
        accum[t] = _mm512_setzero_ps();
        acc_bias[t] = 0.0f;
    }

    for (int64_t ibl = 0; ibl < nb; ++ibl) {
        const uint8_t * qs = x[ibl].qs;
        const float dx = fp16_to_fp32(x[ibl].d);
        uint16_t sh = x[ibl].scales_h;
        __m512i sumi[NT];
        int32_t bias_i32[NT];
        for (int t = 0; t < NT; ++t) {
            sumi[t] = _mm512_setzero_si512();
            bias_i32[t] = 0;
        }

        for (int ib = 0; ib < 8; ib += 2) {
            const __m128i q4bits_1 = _mm_loadu_si128(reinterpret_cast<const __m128i *>(qs)); qs += 16;
            const __m128i q4bits_2 = _mm_loadu_si128(reinterpret_cast<const __m128i *>(qs)); qs += 16;
            const __m256i nib1 = _mm256_set_m128i(_mm_and_si128(_mm_srli_epi16(q4bits_1, 4), m4b), _mm_and_si128(q4bits_1, m4b));
            const __m256i nib2 = _mm256_set_m128i(_mm_and_si128(_mm_srli_epi16(q4bits_2, 4), m4b), _mm_and_si128(q4bits_2, m4b));
            const __m512i u8_w64 = _mm512_shuffle_epi8(values512, _mm512_inserti64x4(_mm512_castsi256_si512(nib1), nib2, 1));

            const int32_t ls1 = static_cast<int32_t>(((x[ibl].scales_l[ib / 2] & 0xf) | ((sh << 4) & 0x30)) - 32);
            const int32_t ls2 = static_cast<int32_t>(((x[ibl].scales_l[ib / 2] >>  4) | ((sh << 2) & 0x30)) - 32);
            sh >>= 4;
            const __m512i ls_v = _mm512_inserti64x4(
                _mm512_castsi256_si512(_mm256_set1_epi32(ls1)),
                _mm256_set1_epi32(ls2), 1);

            for (int t = 0; t < NT; ++t) {
                const BlockQ8_K & yt = vy_ptrs[t][ibl];
                const __m512i q8_64 = _mm512_loadu_si512(yt.qs + ib * 32);
                const __m512i dp = _mm512_dpbusd_epi32(_mm512_setzero_si512(), u8_w64, q8_64);
                sumi[t] = _mm512_add_epi32(sumi[t], _mm512_mullo_epi32(dp, ls_v));
                bias_i32[t] += ls1 * (static_cast<int32_t>(yt.bsums[2 * ib]) + yt.bsums[2 * ib + 1])
                             + ls2 * (static_cast<int32_t>(yt.bsums[2 * ib + 2]) + yt.bsums[2 * ib + 3]);
            }
        }
        for (int t = 0; t < NT; ++t) {
            const float d = dx * vy_ptrs[t][ibl].d;
            accum[t] = _mm512_fmadd_ps(_mm512_set1_ps(d), _mm512_cvtepi32_ps(sumi[t]), accum[t]);
            acc_bias[t] -= d * static_cast<float>(bias_i32[t] * 128);
        }
    }
    for (int t = 0; t < NT; ++t) {
        out[t] = _mm512_reduce_add_ps(accum[t]) + acc_bias[t];
    }
#else
    const int64_t nb = n / 256;
    const auto * x = static_cast<const BlockIQ4_XS *>(vx);

    const __m128i values128 = _mm_load_si128(reinterpret_cast<const __m128i *>(KVALUES_IQ4NL));
    const __m128i m4b = _mm_set1_epi8(0x0F);
    __m256 accum[NT];
    for (int t = 0; t < NT; ++t) accum[t] = _mm256_setzero_ps();

    for (int64_t ibl = 0; ibl < nb; ++ibl) {
        const uint8_t * qs = x[ibl].qs;
        const float dx = fp16_to_fp32(x[ibl].d);
        uint16_t sh = x[ibl].scales_h;
        __m256i sumi1[NT], sumi2[NT];
        for (int t = 0; t < NT; ++t) {
            sumi1[t] = _mm256_setzero_si256();
            sumi2[t] = _mm256_setzero_si256();
        }

        for (int ib = 0; ib < 8; ib += 2) {
            const __m128i q4bits_1 = _mm_loadu_si128(reinterpret_cast<const __m128i *>(qs)); qs += 16;
            const __m128i q4bits_2 = _mm_loadu_si128(reinterpret_cast<const __m128i *>(qs)); qs += 16;

            const __m256i q4b_1 = _mm256_set_m128i(
                _mm_shuffle_epi8(values128, _mm_and_si128(_mm_srli_epi16(q4bits_1, 4), m4b)),
                _mm_shuffle_epi8(values128, _mm_and_si128(q4bits_1, m4b)));
            const __m256i q4b_2 = _mm256_set_m128i(
                _mm_shuffle_epi8(values128, _mm_and_si128(_mm_srli_epi16(q4bits_2, 4), m4b)),
                _mm_shuffle_epi8(values128, _mm_and_si128(q4bits_2, m4b)));
            const __m256i ax_1 = _mm256_sign_epi8(q4b_1, q4b_1);
            const __m256i ax_2 = _mm256_sign_epi8(q4b_2, q4b_2);

            const int16_t ls1 = static_cast<int16_t>(((x[ibl].scales_l[ib / 2] & 0xf) | ((sh << 4) & 0x30)) - 32);
            const int16_t ls2 = static_cast<int16_t>(((x[ibl].scales_l[ib / 2] >>  4) | ((sh << 2) & 0x30)) - 32);
            sh >>= 4;
            const __m256i ls1_v = _mm256_set1_epi16(ls1);
            const __m256i ls2_v = _mm256_set1_epi16(ls2);

            for (int t = 0; t < NT; ++t) {
                const int8_t * q8 = vy_ptrs[t][ibl].qs + ib * 32;
                const __m256i q8b_1 = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(q8));
                const __m256i q8b_2 = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(q8 + 32));
                const __m256i p16_1 = _mm256_maddubs_epi16(ax_1, _mm256_sign_epi8(q8b_1, q4b_1));
                const __m256i p16_2 = _mm256_maddubs_epi16(ax_2, _mm256_sign_epi8(q8b_2, q4b_2));
                sumi1[t] = _mm256_add_epi32(_mm256_madd_epi16(p16_1, ls1_v), sumi1[t]);
                sumi2[t] = _mm256_add_epi32(_mm256_madd_epi16(p16_2, ls2_v), sumi2[t]);
            }
        }

        for (int t = 0; t < NT; ++t) {
            accum[t] = _mm256_fmadd_ps(
                _mm256_set1_ps(dx * vy_ptrs[t][ibl].d),
                _mm256_cvtepi32_ps(_mm256_add_epi32(sumi1[t], sumi2[t])),
                accum[t]);
        }
    }

    for (int t = 0; t < NT; ++t) {
        out[t] = hsum256(accum[t]);
    }
#endif
}

} // namespace

void vec_dot_q4_K_q8_K_multi(const void * vx, const BlockQ8_K * const * vy_ptrs, int nt, int64_t n, float * out) {
    switch (nt) {
        case 1: vec_dot_q4_K_q8_K_multi_t<1>(vx, vy_ptrs, n, out); return;
        case 2: vec_dot_q4_K_q8_K_multi_t<2>(vx, vy_ptrs, n, out); return;
        case 3: vec_dot_q4_K_q8_K_multi_t<3>(vx, vy_ptrs, n, out); return;
        case 4: vec_dot_q4_K_q8_K_multi_t<4>(vx, vy_ptrs, n, out); return;
        default:
            for (int t = 0; t < nt; ++t) {
                out[t] = vec_dot_q4_K_q8_K(vx, vy_ptrs[t], n);
            }
            return;
    }
}

void vec_dot_iq4_xs_q8_K_multi(const void * vx, const BlockQ8_K * const * vy_ptrs, int nt, int64_t n, float * out) {
    switch (nt) {
        case 1: vec_dot_iq4_xs_q8_K_multi_t<1>(vx, vy_ptrs, n, out); return;
        case 2: vec_dot_iq4_xs_q8_K_multi_t<2>(vx, vy_ptrs, n, out); return;
        case 3: vec_dot_iq4_xs_q8_K_multi_t<3>(vx, vy_ptrs, n, out); return;
        case 4: vec_dot_iq4_xs_q8_K_multi_t<4>(vx, vy_ptrs, n, out); return;
        default:
            for (int t = 0; t < nt; ++t) {
                out[t] = vec_dot_iq4_xs_q8_K(vx, vy_ptrs[t], n);
            }
            return;
    }
}

float vec_dot_bf16(const void * vx, const void * vy, int64_t n) {
    const auto * x = static_cast<const uint16_t *>(vx);
    const auto * y = static_cast<const uint16_t *>(vy);
    auto load_bf16x8 = [](const uint16_t * p) -> __m256 {
        return _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu16_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i *>(p))), 16));
    };

    int64_t i = 0;
    __m256 c1 = _mm256_setzero_ps();
    __m256 c2 = _mm256_setzero_ps();
    __m256 c3 = _mm256_setzero_ps();
    __m256 c4 = _mm256_setzero_ps();
    for (; i + 32 <= n; i += 32) {
        c1 = _mm256_add_ps(_mm256_mul_ps(load_bf16x8(x + i +  0), load_bf16x8(y + i +  0)), c1);
        c2 = _mm256_add_ps(_mm256_mul_ps(load_bf16x8(x + i +  8), load_bf16x8(y + i +  8)), c2);
        c3 = _mm256_add_ps(_mm256_mul_ps(load_bf16x8(x + i + 16), load_bf16x8(y + i + 16)), c3);
        c4 = _mm256_add_ps(_mm256_mul_ps(load_bf16x8(x + i + 24), load_bf16x8(y + i + 24)), c4);
    }
    c1 = _mm256_add_ps(_mm256_add_ps(c1, c3), _mm256_add_ps(c2, c4));
    double sumf = static_cast<double>(hsum256(c1));
    for (; i < n; ++i) {
        sumf += static_cast<double>(bf16_to_fp32(x[i]) * bf16_to_fp32(y[i]));
    }
    return static_cast<float>(sumf);
}

float vec_dot_f32(GGMLType t, const void * row_ptr, const float * x, int64_t n_cols) {
    switch (t) {
        case GGMLType::F32:    return dot_f32_avx2(static_cast<const float *>(row_ptr), x, n_cols);
        case GGMLType::F16:    return dot_f16_avx2(static_cast<const uint16_t *>(row_ptr), x, n_cols);
        case GGMLType::BF16:   return dot_bf16_avx2(static_cast<const uint16_t *>(row_ptr), x, n_cols);
        case GGMLType::Q8_0:   return dot_q8_0_avx2(static_cast<const BlockQ8_0 *>(row_ptr), x, n_cols);
        case GGMLType::Q4_K:   return dot_q4_K_avx2(static_cast<const BlockQ4_K *>(row_ptr), x, n_cols);
        case GGMLType::Q5_K:   return dot_q5_K_avx2(static_cast<const BlockQ5_K *>(row_ptr), x, n_cols);
        case GGMLType::Q6_K:   return dot_q6_K_avx2(static_cast<const BlockQ6_K *>(row_ptr), x, n_cols);
        case GGMLType::IQ4_NL: return dot_iq4_nl_avx2(static_cast<const BlockIQ4_NL *>(row_ptr), x, n_cols);
        case GGMLType::IQ4_XS: return dot_iq4_xs_avx2(static_cast<const BlockIQ4_XS *>(row_ptr), x, n_cols);
        default:
            throw std::runtime_error("Unsupported GGMLType in vec_dot_f32");
    }
}

namespace {

template <typename QBlock, typename QuantFn, typename DotFn>
void matmul_quantized_act(
        const void * w_data,
        size_t row_bytes,
        int64_t n_in,
        int64_t n_out,
        const float * x,
        int64_t x_stride,
        float * y,
        int64_t y_stride,
        int64_t n_tokens,
        size_t q_units_per_row,
        bool use_omp,
        QuantFn quant_fn,
        DotFn dot_fn) {
    const uint8_t * base = static_cast<const uint8_t *>(w_data);

    if (n_tokens == 1 && n_in <= 8192) {
        // Stack buffer handles all single-token model projections (n_in <= 8192 -> at most 256 BlockQ8_0 / 32 BlockQ8_K / 8192 BF16) without heap allocation.
        constexpr size_t kMaxStackUnits = 8192;
        alignas(32) QBlock qx[kMaxStackUnits];
        assert(q_units_per_row <= kMaxStackUnits);
        quant_fn(x, qx, n_in);
        #pragma omp parallel for schedule(static) if(use_omp)
        for (int64_t r = 0; r < n_out; ++r) {
            y[r] = dot_fn(base + static_cast<size_t>(r) * row_bytes, qx, n_in);
        }
        return;
    }

    std::vector<QBlock> qx(static_cast<size_t>(n_tokens) * q_units_per_row);
    #pragma omp parallel for schedule(static) if(n_tokens >= 4)
    for (int64_t t = 0; t < n_tokens; ++t) {
        quant_fn(x + t * x_stride, qx.data() + static_cast<size_t>(t) * q_units_per_row, n_in);
    }

    constexpr int64_t TILE_T = 64;
    for (int64_t t0 = 0; t0 < n_tokens; t0 += TILE_T) {
        const int64_t t1 = std::min(t0 + TILE_T, n_tokens);
        #pragma omp parallel for schedule(static) if(use_omp)
        for (int64_t r = 0; r < n_out; ++r) {
            const uint8_t * row_ptr = base + static_cast<size_t>(r) * row_bytes;
            for (int64_t t = t0; t < t1; ++t) {
                y[t * y_stride + r] = dot_fn(row_ptr, qx.data() + static_cast<size_t>(t) * q_units_per_row, n_in);
            }
        }
    }
}

} // namespace

void matmul_f32(
        const void * w_data,
        GGMLType w_type,
        int64_t n_in,
        int64_t n_out,
        const float * x,
        int64_t x_stride,
        float * y,
        int64_t y_stride,
        int64_t n_tokens) {
    const size_t row_bytes = (static_cast<size_t>(n_in) / ggml_type_block_size(w_type)) * ggml_type_byte_size(w_type);
    const bool use_omp = (n_out * n_in * n_tokens) >= 65536;

    switch (w_type) {
        case GGMLType::Q8_0:
            matmul_quantized_act<BlockQ8_0>(
                w_data, row_bytes, n_in, n_out, x, x_stride, y, y_stride, n_tokens,
                static_cast<size_t>(n_in / 32), use_omp, quantize_row_q8_0, vec_dot_q8_0_q8_0);
            return;
        case GGMLType::Q4_K:
            matmul_quantized_act<BlockQ8_K>(
                w_data, row_bytes, n_in, n_out, x, x_stride, y, y_stride, n_tokens,
                static_cast<size_t>(n_in / 256), use_omp, quantize_row_q8_K, vec_dot_q4_K_q8_K);
            return;
        case GGMLType::Q5_K:
            matmul_quantized_act<BlockQ8_K>(
                w_data, row_bytes, n_in, n_out, x, x_stride, y, y_stride, n_tokens,
                static_cast<size_t>(n_in / 256), use_omp, quantize_row_q8_K, vec_dot_q5_K_q8_K);
            return;
        case GGMLType::Q6_K:
            matmul_quantized_act<BlockQ8_K>(
                w_data, row_bytes, n_in, n_out, x, x_stride, y, y_stride, n_tokens,
                static_cast<size_t>(n_in / 256), use_omp, quantize_row_q8_K, vec_dot_q6_K_q8_K);
            return;
        case GGMLType::IQ4_XS:
            matmul_quantized_act<BlockQ8_K>(
                w_data, row_bytes, n_in, n_out, x, x_stride, y, y_stride, n_tokens,
                static_cast<size_t>(n_in / 256), use_omp, quantize_row_q8_K, vec_dot_iq4_xs_q8_K);
            return;
        case GGMLType::BF16:
            matmul_quantized_act<uint16_t>(
                w_data, row_bytes, n_in, n_out, x, x_stride, y, y_stride, n_tokens,
                static_cast<size_t>(n_in), use_omp, quantize_row_bf16, vec_dot_bf16);
            return;
        default:
            break;
    }

    const uint8_t * base = static_cast<const uint8_t *>(w_data);
    if (n_tokens == 1) {
        #pragma omp parallel for schedule(static) if(use_omp)
        for (int64_t r = 0; r < n_out; ++r) {
            y[r] = vec_dot_f32(w_type, base + static_cast<size_t>(r) * row_bytes, x, n_in);
        }
        return;
    }

    if (n_tokens >= 4 && w_type == GGMLType::F16) {
        #pragma omp parallel if(use_omp)
        {
            std::vector<float> w_row(static_cast<size_t>(n_in));
            #pragma omp for schedule(static)
            for (int64_t r = 0; r < n_out; ++r) {
                dequantize_row(w_type, base + static_cast<size_t>(r) * row_bytes, w_row.data(), n_in);
                for (int64_t t = 0; t < n_tokens; ++t) {
                    y[t * y_stride + r] = dot_f32_avx2(w_row.data(), x + t * x_stride, n_in);
                }
            }
        }
        return;
    }

    #pragma omp parallel for schedule(static) if(use_omp)
    for (int64_t r = 0; r < n_out; ++r) {
        const uint8_t * row_ptr = base + static_cast<size_t>(r) * row_bytes;
        for (int64_t t = 0; t < n_tokens; ++t) {
            y[t * y_stride + r] = vec_dot_f32(w_type, row_ptr, x + t * x_stride, n_in);
        }
    }
}

void matvec_accum_f32(
        const void * w_data,
        GGMLType w_type,
        int64_t n_in,
        int64_t n_out,
        const float * x,
        float scale,
        float * y_accum) {
    std::vector<float> tmp(static_cast<size_t>(n_out));
    matmul_f32(w_data, w_type, n_in, n_out, x, n_in, tmp.data(), n_out, 1);
    for (int64_t r = 0; r < n_out; ++r) {
        y_accum[r] += scale * tmp[r];
    }
}

} // namespace qwen4
