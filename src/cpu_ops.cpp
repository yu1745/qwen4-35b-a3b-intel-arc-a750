#include "cpu_ops.hpp"
#include "quant.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <utility>
#include <vector>
#ifdef __linux__
#include <sys/mman.h>
#include <sys/syscall.h>
#include <sys/uio.h>
#include <unistd.h>
#endif
#include <immintrin.h>
#include <numeric>
#include <omp.h>
#include <vector>

namespace qwen4 {

static inline float silu_f32(float x) {
    return x / (1.0f + std::exp(-x));
}

// AVX2 fast expf/silu matching ggml-cpu/vec.h:1280-1327
static inline __m256 ggml_v_expf_avx2(__m256 x) {
    const __m256 r = _mm256_set1_ps(0x1.8p23f);
    const __m256 z = _mm256_fmadd_ps(x, _mm256_set1_ps(0x1.715476p+0f), r);
    const __m256 n = _mm256_sub_ps(z, r);
    const __m256 b = _mm256_fnmadd_ps(n, _mm256_set1_ps(0x1.7f7d1cp-20f),
                                      _mm256_fnmadd_ps(n, _mm256_set1_ps(0x1.62e4p-1f), x));
    const __m256i e = _mm256_slli_epi32(_mm256_castps_si256(z), 23);
    const __m256 k = _mm256_castsi256_ps(
        _mm256_add_epi32(e, _mm256_castps_si256(_mm256_set1_ps(1.0f))));
    const __m256i c = _mm256_castps_si256(
        _mm256_cmp_ps(_mm256_andnot_ps(_mm256_set1_ps(-0.0f), n),
                      _mm256_set1_ps(126.0f), _CMP_GT_OQ));
    const __m256 u = _mm256_mul_ps(b, b);
    const __m256 j = _mm256_fmadd_ps(
        _mm256_fmadd_ps(_mm256_fmadd_ps(_mm256_set1_ps(0x1.0e4020p-7f), b,
                                        _mm256_set1_ps(0x1.573e2ep-5f)), u,
                        _mm256_fmadd_ps(_mm256_set1_ps(0x1.555e66p-3f), b,
                                        _mm256_set1_ps(0x1.fffdb6p-2f))),
        u, _mm256_mul_ps(_mm256_set1_ps(0x1.ffffecp-1f), b));
    if (!_mm256_movemask_ps(_mm256_castsi256_ps(c)))
        return _mm256_fmadd_ps(j, k, k);
    const __m256i g = _mm256_and_si256(
        _mm256_castps_si256(_mm256_cmp_ps(n, _mm256_setzero_ps(), _CMP_LE_OQ)),
        _mm256_set1_epi32(static_cast<int>(0x82000000u)));
    const __m256 s1 =
        _mm256_castsi256_ps(_mm256_add_epi32(g, _mm256_set1_epi32(0x7f000000u)));
    const __m256 s2 = _mm256_castsi256_ps(_mm256_sub_epi32(e, g));
    const __m256i d = _mm256_castps_si256(
        _mm256_cmp_ps(_mm256_andnot_ps(_mm256_set1_ps(-0.0f), n),
                      _mm256_set1_ps(192.0f), _CMP_GT_OQ));
    return _mm256_or_ps(
        _mm256_and_ps(_mm256_castsi256_ps(d), _mm256_mul_ps(s1, s1)),
        _mm256_andnot_ps(
            _mm256_castsi256_ps(d),
            _mm256_or_ps(
                _mm256_and_ps(_mm256_castsi256_ps(c),
                              _mm256_mul_ps(_mm256_fmadd_ps(s2, j, s2), s1)),
                _mm256_andnot_ps(_mm256_castsi256_ps(c), _mm256_fmadd_ps(k, j, k)))));
}

static inline __m256 ggml_v_silu_avx2(__m256 x) {
    const __m256 one = _mm256_set1_ps(1.0f);
    const __m256 zero = _mm256_setzero_ps();
    const __m256 neg_x = _mm256_sub_ps(zero, x);
    const __m256 exp_neg_x = ggml_v_expf_avx2(neg_x);
    const __m256 one_plus_exp_neg_x = _mm256_add_ps(one, exp_neg_x);
    return _mm256_div_ps(x, one_plus_exp_neg_x);
}

static inline void silu_vec_f32(float * dst, const float * src, int64_t n) {
    const int64_t n8 = n & ~int64_t(7);
    for (int64_t i = 0; i < n8; i += 8) {
        _mm256_storeu_ps(dst + i, ggml_v_silu_avx2(_mm256_loadu_ps(src + i)));
    }
    for (int64_t i = n8; i < n; ++i) {
        dst[i] = silu_f32(src[i]);
    }
}

void swiglu_vec_f32(float * dst, const float * gate, const float * up, int64_t n) {
    const int64_t n8 = n & ~int64_t(7);
    for (int64_t i = 0; i < n8; i += 8) {
        _mm256_storeu_ps(dst + i, _mm256_mul_ps(ggml_v_silu_avx2(_mm256_loadu_ps(gate + i)),
                                                _mm256_loadu_ps(up + i)));
    }
    for (int64_t i = n8; i < n; ++i) {
        dst[i] = silu_f32(gate[i]) * up[i];
    }
}

static inline float sigmoid_f32(float x) {
    return 1.0f / (1.0f + std::exp(-x));
}

static inline float softplus_f32(float x) {
    return (x > 20.0f) ? x : std::log1p(std::exp(x));
}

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

static inline float dot_f32_vec(const float * a, const float * b, int64_t n) {
    __m256 acc0 = _mm256_setzero_ps();
    __m256 acc1 = _mm256_setzero_ps();
    __m256 acc2 = _mm256_setzero_ps();
    __m256 acc3 = _mm256_setzero_ps();
    int64_t i = 0;
    for (; i + 31 < n; i += 32) {
        acc0 = _mm256_fmadd_ps(_mm256_loadu_ps(a + i +  0), _mm256_loadu_ps(b + i +  0), acc0);
        acc1 = _mm256_fmadd_ps(_mm256_loadu_ps(a + i +  8), _mm256_loadu_ps(b + i +  8), acc1);
        acc2 = _mm256_fmadd_ps(_mm256_loadu_ps(a + i + 16), _mm256_loadu_ps(b + i + 16), acc2);
        acc3 = _mm256_fmadd_ps(_mm256_loadu_ps(a + i + 24), _mm256_loadu_ps(b + i + 24), acc3);
    }
    for (; i + 7 < n; i += 8) {
        acc0 = _mm256_fmadd_ps(_mm256_loadu_ps(a + i), _mm256_loadu_ps(b + i), acc0);
    }
    __m256 sum = _mm256_add_ps(_mm256_add_ps(acc0, acc1), _mm256_add_ps(acc2, acc3));
    float s = hsum256(sum);
    for (; i < n; ++i) s += a[i] * b[i];
    return s;
}

static inline void mad_f32_vec(int64_t n, float * dst, const float * src, float alpha) {
    __m256 va = _mm256_set1_ps(alpha);
    int64_t i = 0;
    for (; i + 15 < n; i += 16) {
        __m256 d0 = _mm256_loadu_ps(dst + i);
        __m256 d1 = _mm256_loadu_ps(dst + i + 8);
        _mm256_storeu_ps(dst + i,     _mm256_fmadd_ps(va, _mm256_loadu_ps(src + i),     d0));
        _mm256_storeu_ps(dst + i + 8, _mm256_fmadd_ps(va, _mm256_loadu_ps(src + i + 8), d1));
    }
    for (; i + 7 < n; i += 8) {
        __m256 d0 = _mm256_loadu_ps(dst + i);
        _mm256_storeu_ps(dst + i, _mm256_fmadd_ps(va, _mm256_loadu_ps(src + i), d0));
    }
    for (; i < n; ++i) dst[i] += alpha * src[i];
}

static inline void scale_f32_vec(int64_t n, float * dst, float alpha) {
    __m256 va = _mm256_set1_ps(alpha);
    int64_t i = 0;
    for (; i + 15 < n; i += 16) {
        _mm256_storeu_ps(dst + i,     _mm256_mul_ps(_mm256_loadu_ps(dst + i),     va));
        _mm256_storeu_ps(dst + i + 8, _mm256_mul_ps(_mm256_loadu_ps(dst + i + 8), va));
    }
    for (; i + 7 < n; i += 8) {
        _mm256_storeu_ps(dst + i, _mm256_mul_ps(_mm256_loadu_ps(dst + i), va));
    }
    for (; i < n; ++i) dst[i] *= alpha;
}

void rmsnorm_f32(const float * x, const float * w, float * dst, int64_t dim, float eps) {
    double sum_sq = 0.0;
    for (int64_t i = 0; i < dim; ++i) {
        sum_sq += static_cast<double>(x[i] * x[i]);
    }
    const float mean = static_cast<float>(sum_sq / static_cast<double>(dim));
    const float inv = 1.0f / std::sqrt(mean + eps);
    for (int64_t i = 0; i < dim; ++i) {
        dst[i] = (x[i] * inv) * w[i];
    }
}

void grouped_rmsnorm_f32(const float * x, const float * w, float * dst, int64_t n_tokens, int64_t n_groups, int64_t group_dim, float eps) {
    const int64_t total_dim = n_groups * group_dim;
    for (int64_t t = 0; t < n_tokens; ++t) {
        const float * xt = x + t * total_dim;
        float * dt = dst + t * total_dim;
        for (int64_t g = 0; g < n_groups; ++g) {
            rmsnorm_f32(xt + g * group_dim, w + g * group_dim, dt + g * group_dim, group_dim, eps);
        }
    }
}

void l2_norm_f32(float * x, int64_t dim, float eps) {
    double sum_sq = 0.0;
    for (int64_t i = 0; i < dim; ++i) {
        sum_sq += static_cast<double>(x[i] * x[i]);
    }
    const float inv = 1.0f / std::sqrt(static_cast<float>(sum_sq) + eps);
    for (int64_t i = 0; i < dim; ++i) {
        x[i] *= inv;
    }
}

void apply_imrope_1d_inplace(float * vec, int64_t dim, int32_t pos) {
    (void)dim;
    // qwen4exp uses IMROPE with n_rot = 64, freq_base = 10000000.0f, NeoX split-half pairs (0..31, 32..63).
    // For 1D text (p_t == p_h == p_w == pos) and sections {11,11,10,0}, all 32 sectors receive pos.
    static const float theta_scale = std::pow(ROPE_FREQ_BASE, -2.0f / static_cast<float>(ROPE_DIM));
    float theta = static_cast<float>(pos);
    constexpr int half = ROPE_DIM / 2; // 32
    for (int i = 0; i < half; ++i) {
        const float c = std::cos(theta);
        const float s = std::sin(theta);
        const float x0 = vec[i];
        const float x1 = vec[i + half];
        vec[i]        = x0 * c - x1 * s;
        vec[i + half] = x0 * s + x1 * c;
        theta *= theta_scale;
    }
}

// ============================================================================
// Hyper-Connections (4 parallel streams of D_MODEL = 2048 -> HC_DIM = 8192)
// ============================================================================

void hc_mix_f32(
        const float * res_hc,
        const TensorRef & w_norm,
        const TensorRef & w_down_inject,
        const TensorRef & w_up,
        bool has_inject,
        float * mixed_out,
        float * inject_out,
        Qwen4Scratch & scratch,
        int64_t n_tokens) {
    const float * wn = w_norm.as<float>();
    float * xn = scratch.hc_xn.data();
    grouped_rmsnorm_f32(res_hc, wn, xn, n_tokens, HC_MULT, D_MODEL, RMS_EPS);

    const int64_t down_rows = static_cast<int64_t>(w_down_inject.ne[1]);
    float * lo_inj = scratch.hc_lo_inject.data();
    matmul_f32(w_down_inject.data, w_down_inject.type, HC_DIM, down_rows,
               xn, HC_DIM, lo_inj, down_rows, n_tokens);

    float * lo_silu = scratch.hc_lo_silu.data();
    const float inv_hc = 1.0f / static_cast<float>(HC_MULT);
    for (int64_t t = 0; t < n_tokens; ++t) {
        const float * src = lo_inj + t * down_rows;
        float * dst = lo_silu + t * HC_LOW_RANK;
        for (int64_t i = 0; i < HC_LOW_RANK; ++i) {
            dst[i] = src[i] * inv_hc;
        }
        silu_vec_f32(dst, dst, HC_LOW_RANK);
        if (has_inject && inject_out) {
            for (int64_t c = 0; c < HC_MULT; ++c) {
                inject_out[t * HC_MULT + c] = src[HC_LOW_RANK + c] * inv_hc;
            }
        }
    }

    float * gate = scratch.hc_gate.data();
    matmul_f32(w_up.data, w_up.type, HC_LOW_RANK, HC_DIM,
               lo_silu, HC_LOW_RANK, gate, HC_DIM, n_tokens);

    for (int64_t t = 0; t < n_tokens; ++t) {
        const float * xnt = xn + t * HC_DIM;
        const float * gt  = gate + t * HC_DIM;
        float * mt = mixed_out + t * D_MODEL;
        for (int64_t d = 0; d < D_MODEL; ++d) {
            float sum = 0.0f;
            for (int64_t s = 0; s < HC_MULT; ++s) {
                const int64_t idx = s * D_MODEL + d;
                sum += xnt[idx] * sigmoid_f32(gt[idx]);
            }
            mt[d] = sum * inv_hc;
        }
    }
}

void hc_combine_f32(
        float * res_hc,
        const float * block_out,
        const float * inject,
        int64_t n_tokens) {
    for (int64_t t = 0; t < n_tokens; ++t) {
        float * rt = res_hc + t * HC_DIM;
        const float * bt = block_out + t * D_MODEL;
        const float * it = inject + t * HC_MULT;
        for (int64_t s = 0; s < HC_MULT; ++s) {
            const float w = 2.0f * sigmoid_f32(it[s]);
            float * rs = rt + s * D_MODEL;
            mad_f32_vec(D_MODEL, rs, bt, w);
        }
    }
}

// ============================================================================
// PLE (Per-Layer N-Gram Embedding) at Layer 1
// ============================================================================

void ple_hash_and_gather(
        const Qwen4Weights & weights,
        PleState & ple_state,
        const int32_t * tokens,
        int64_t n_tokens,
        float * ple_emb_out) {
    const auto & pm = weights.ple_meta;
    const int64_t eos = pm.eos_token_id;
    const size_t row_bytes = (static_cast<size_t>(PLE_HEAD_DIM) / 32) * sizeof(BlockIQ4_NL); // 72 bytes
    const uint8_t * table = weights.per_layer_token_embd.data;
    constexpr int64_t kTotalHeads = (PLE_NGRAM - 1) * PLE_HEADS_PER_NG;

    thread_local std::vector<uint64_t> row_ids;
    row_ids.resize(static_cast<size_t>(n_tokens * kTotalHeads));

    for (int64_t t = 0; t < n_tokens; ++t) {
        int64_t ctx[PLE_NGRAM]{};
        ctx[0] = tokens[t];
        bool cut = false;
        for (int64_t s = 1; s < PLE_NGRAM; ++s) {
            int32_t pred = -1;
            if (t >= s) {
                pred = tokens[t - s];
            } else {
                // prev_tokens[0] is oldest (2 back), prev_tokens[1] is newest (1 back)
                const int64_t hist_idx = (PLE_NGRAM - 1) - (s - t);
                pred = (hist_idx >= 0) ? ple_state.prev_tokens[hist_idx] : -1;
            }
            if (cut || pred < 0 || pred == eos) {
                cut = true;
                ctx[s] = eos;
            } else {
                ctx[s] = pred;
            }
        }
        uint64_t * dst_ids = row_ids.data() + static_cast<size_t>(t * kTotalHeads);
        for (int64_t n = 2; n <= PLE_NGRAM; ++n) {
            uint64_t mixed = static_cast<uint64_t>(ctx[0]) * pm.multipliers[0];
            for (int64_t j = 1; j < n; ++j) {
                mixed ^= static_cast<uint64_t>(ctx[j]) * pm.multipliers[j];
            }
            const int64_t base = (n - 2) * PLE_HEADS_PER_NG;
            for (int64_t g = 0; g < PLE_HEADS_PER_NG; ++g) {
                const int64_t h_i = base + g;
                dst_ids[h_i] = (mixed % pm.head_vocab_sizes[h_i]) + pm.head_offsets[h_i];
            }
        }
    }

#ifdef __linux__
    static const bool ple_prefetch_on = (std::getenv("QWEN4_NO_PLE_PREFETCH") == nullptr);
    if (ple_prefetch_on && n_tokens > 0 && table) {
        static const size_t page_size = []() -> size_t {
            const long p = ::sysconf(_SC_PAGESIZE);
            return (p > 0 && (p & (p - 1)) == 0) ? static_cast<size_t>(p) : size_t{4096};
        }();
        const uintptr_t page_mask = static_cast<uintptr_t>(page_size - 1);
        thread_local std::vector<std::pair<uintptr_t, uintptr_t>> ranges;
        ranges.clear();
        ranges.reserve(row_ids.size());
        for (uint64_t row : row_ids) {
            const uintptr_t addr = reinterpret_cast<uintptr_t>(table + row * row_bytes);
            const uintptr_t start = addr & ~page_mask;
            const uintptr_t end = (addr + row_bytes + page_mask) & ~page_mask;
            if (end > start) ranges.emplace_back(start, end);
        }
        if (!ranges.empty()) {
            std::sort(ranges.begin(), ranges.end());
            thread_local std::vector<struct iovec> iovs;
            iovs.clear();
            iovs.reserve(ranges.size());
            uintptr_t cur_s = ranges[0].first, cur_e = ranges[0].second;
            for (size_t i = 1; i < ranges.size(); ++i) {
                if (ranges[i].first <= cur_e) {
                    if (ranges[i].second > cur_e) cur_e = ranges[i].second;
                } else {
                    iovs.push_back({reinterpret_cast<void *>(cur_s), static_cast<size_t>(cur_e - cur_s)});
                    cur_s = ranges[i].first;
                    cur_e = ranges[i].second;
                }
            }
            iovs.push_back({reinterpret_cast<void *>(cur_s), static_cast<size_t>(cur_e - cur_s)});
#if defined(SYS_process_madvise) && defined(SYS_pidfd_open)
            static const int self_pidfd = static_cast<int>(::syscall(SYS_pidfd_open, ::getpid(), 0u));
            static bool use_proc_madvise = (self_pidfd >= 0);
            if (use_proc_madvise) {
                constexpr size_t kMaxIov = 1024;
                for (size_t i = 0; i < iovs.size(); i += kMaxIov) {
                    const size_t cnt = std::min(kMaxIov, iovs.size() - i);
                    const long rc = ::syscall(SYS_process_madvise, self_pidfd, iovs.data() + i, cnt, MADV_WILLNEED, 0u);
                    if (rc < 0) {
                        use_proc_madvise = false;
                        for (size_t j = i; j < iovs.size(); ++j) {
                            ::madvise(iovs[j].iov_base, iovs[j].iov_len, MADV_WILLNEED);
                        }
                        break;
                    }
                }
            } else
#endif
            {
                for (const auto & v : iovs) {
                    ::madvise(v.iov_base, v.iov_len, MADV_WILLNEED);
                }
            }
        }
    }
#endif

    const uint64_t * const row_ids_ptr = row_ids.data();
#pragma omp parallel for schedule(static) if(n_tokens >= 32)
    for (int64_t t = 0; t < n_tokens; ++t) {
        float * dst_tok = ple_emb_out + t * PLE_EMB_DIM;
        const uint64_t * src_ids = row_ids_ptr + static_cast<size_t>(t * kTotalHeads);
        for (int64_t h_i = 0; h_i < kTotalHeads; ++h_i) {
            dequantize_row(GGMLType::IQ4_NL, table + src_ids[h_i] * row_bytes, dst_tok + h_i * PLE_HEAD_DIM, PLE_HEAD_DIM);
        }
    }

    // Update last (PLE_NGRAM - 1) = 2 tokens
    if (n_tokens >= 2) {
        ple_state.prev_tokens[0] = tokens[n_tokens - 2];
        ple_state.prev_tokens[1] = tokens[n_tokens - 1];
    } else if (n_tokens == 1) {
        ple_state.prev_tokens[0] = ple_state.prev_tokens[1];
        ple_state.prev_tokens[1] = tokens[0];
    }
}

void ple_apply_layer1(
        const Qwen4LayerWeights & lw,
        PleState & ple_state,
        const float * ple_emb,
        float * res_hc,
        Qwen4Scratch & scratch,
        int64_t n_tokens,
        float * first_conv_hist) {
    float * key = scratch.ple_key.data();
    float * val = scratch.ple_val.data();
    matmul_f32(lw.ple_key.data,   lw.ple_key.type,   PLE_EMB_DIM, HC_DIM,  ple_emb, PLE_EMB_DIM, key, HC_DIM,  n_tokens);
    matmul_f32(lw.ple_value.data, lw.ple_value.type, PLE_EMB_DIM, D_MODEL, ple_emb, PLE_EMB_DIM, val, D_MODEL, n_tokens);

    // Group norm key & query in-place/scratch
    grouped_rmsnorm_f32(key, lw.ple_norm_key.as<float>(), key, n_tokens, HC_MULT, D_MODEL, RMS_EPS);

    float * query = scratch.hc_xn.data(); // temporary [T, HC_DIM]
    grouped_rmsnorm_f32(res_hc, lw.ple_norm_query.as<float>(), query, n_tokens, HC_MULT, D_MODEL, RMS_EPS);

    float * gated = scratch.ple_gated.data();
    const float inv_sqrt_d = 1.0f / std::sqrt(static_cast<float>(D_MODEL));
    for (int64_t t = 0; t < n_tokens; ++t) {
        const float * kt = key + t * HC_DIM;
        const float * qt = query + t * HC_DIM;
        const float * vt = val + t * D_MODEL;
        float * gt = gated + t * HC_DIM;
        for (int64_t s = 0; s < HC_MULT; ++s) {
            const float dot = dot_f32_vec(kt + s * D_MODEL, qt + s * D_MODEL, D_MODEL) * inv_sqrt_d;
            const float sgn = (dot > 0.0f) ? 1.0f : ((dot < 0.0f) ? -1.0f : 0.0f);
            const float mag = std::sqrt(std::max(std::abs(dot), 1e-6f));
            const float g = sigmoid_f32(sgn * mag);
            float * gs = gt + s * D_MODEL;
            for (int64_t d = 0; d < D_MODEL; ++d) {
                gs[d] = vt[d] * g;
            }
        }
    }

    float * normed = scratch.ple_normed.data();
    grouped_rmsnorm_f32(gated, lw.ple_norm_conv.as<float>(), normed, n_tokens, HC_MULT, D_MODEL, RMS_EPS);

    // Dilated causal depthwise conv1d: K = 4, dilation = 3, history = 9
    // ple_conv1d.weight is F16 [4, 8192]
    const uint16_t * w_f16 = lw.ple_conv1d.as<uint16_t>();
    float * conv_out = scratch.ple_conv_out.data();
    const float * hist = ple_state.conv_hist.data();

    #pragma omp parallel for schedule(static) if(n_tokens > 1)
    for (int64_t c = 0; c < HC_DIM; ++c) {
        const float w0 = fp16_to_fp32(w_f16[c * PLE_CONV_K + 0]);
        const float w1 = fp16_to_fp32(w_f16[c * PLE_CONV_K + 1]);
        const float w2 = fp16_to_fp32(w_f16[c * PLE_CONV_K + 2]);
        const float w3 = fp16_to_fp32(w_f16[c * PLE_CONV_K + 3]);

        auto sample = [&](int64_t idx) -> float {
            if (idx < 0) return hist[(PLE_CONV_HIST + idx) * HC_DIM + c];
            return normed[idx * HC_DIM + c];
        };

        for (int64_t t = 0; t < n_tokens; ++t) {
            const float acc =
                w0 * sample(t - 9) +
                w1 * sample(t - 6) +
                w2 * sample(t - 3) +
                w3 * sample(t);
            conv_out[t * HC_DIM + c] = acc;
        }
    }
    silu_vec_f32(conv_out, conv_out, n_tokens * HC_DIM);

    if (first_conv_hist) {
        const size_t kept = static_cast<size_t>(PLE_CONV_HIST - 1) * HC_DIM;
        std::memcpy(first_conv_hist, hist + HC_DIM, kept * sizeof(float));
        std::memcpy(first_conv_hist + kept, normed, HC_DIM * sizeof(float));
    }

    // Shift PLE conv history
    if (n_tokens >= PLE_CONV_HIST) {
        std::memcpy(ple_state.conv_hist.data(),
                    normed + (n_tokens - PLE_CONV_HIST) * HC_DIM,
                    static_cast<size_t>(PLE_CONV_HIST) * HC_DIM * sizeof(float));
    } else {
        const int64_t keep = PLE_CONV_HIST - n_tokens;
        std::memmove(ple_state.conv_hist.data(),
                     ple_state.conv_hist.data() + n_tokens * HC_DIM,
                     static_cast<size_t>(keep) * HC_DIM * sizeof(float));
        std::memcpy(ple_state.conv_hist.data() + keep * HC_DIM,
                    normed,
                    static_cast<size_t>(n_tokens) * HC_DIM * sizeof(float));
    }

    // res_hc += gated + conv_out
    const int64_t total = n_tokens * HC_DIM;
    for (int64_t i = 0; i < total; ++i) {
        res_hc[i] += gated[i] + conv_out[i];
    }
}

// ============================================================================
// Gated DeltaNet Recurrent Layer
// ============================================================================

void deltanet_layer(
        const Qwen4LayerWeights & lw,
        DeltaNetLayerState & st,
        const float * cur_in,
        float * block_out,
        Qwen4Scratch & scratch,
        int64_t n_tokens,
        DeltaNetLayerState * first_state) {
    float * qkvz = scratch.gdn_qkvz.data();
    float * ba   = scratch.gdn_ba.data();

    matmul_f32(lw.attn_qkv_gate.data, lw.attn_qkv_gate.type, D_MODEL, SSM_QKV_GATE_ROWS,
               cur_in, D_MODEL, qkvz, SSM_QKV_GATE_ROWS, n_tokens);
    matmul_f32(lw.ssm_beta_alpha.data, lw.ssm_beta_alpha.type, D_MODEL, 2 * SSM_DT_RANK,
               cur_in, D_MODEL, ba, 2 * SSM_DT_RANK, n_tokens);

    const float * conv_w = lw.ssm_conv1d.as<float>(); // [SSM_CONV_DIM, 4]
    float * conv_out = scratch.gdn_conv_out.data();
    const float * hist = st.conv_hist.data();

    // Depthwise causal conv1d + SiLU over [8192] channels
    #pragma omp parallel for schedule(static) if(n_tokens > 1)
    for (int64_t c = 0; c < SSM_CONV_DIM; ++c) {
        const float w0 = conv_w[c * 4 + 0];
        const float w1 = conv_w[c * 4 + 1];
        const float w2 = conv_w[c * 4 + 2];
        const float w3 = conv_w[c * 4 + 3];

        auto sample = [&](int64_t idx) -> float {
            if (idx < 0) return hist[(SSM_CONV_HIST + idx) * SSM_CONV_DIM + c];
            return qkvz[idx * SSM_QKV_GATE_ROWS + c];
        };

        for (int64_t t = 0; t < n_tokens; ++t) {
            const float sum = w0 * sample(t - 3) + w1 * sample(t - 2) + w2 * sample(t - 1) + w3 * sample(t);
            conv_out[t * SSM_CONV_DIM + c] = sum;
        }
    }
    silu_vec_f32(conv_out, conv_out, n_tokens * SSM_CONV_DIM);

    if (first_state) {
        const size_t kept = static_cast<size_t>(SSM_CONV_HIST - 1) * SSM_CONV_DIM;
        float * first_hist = first_state->conv_hist.data();
        std::memcpy(first_hist, hist + SSM_CONV_DIM, kept * sizeof(float));
        std::memcpy(first_hist + kept, qkvz, SSM_CONV_DIM * sizeof(float));
    }

    // Update conv_hist with last 3 tokens' raw qkv
    if (n_tokens >= SSM_CONV_HIST) {
        for (int64_t s = 0; s < SSM_CONV_HIST; ++s) {
            std::memcpy(st.conv_hist.data() + s * SSM_CONV_DIM,
                        qkvz + (n_tokens - SSM_CONV_HIST + s) * SSM_QKV_GATE_ROWS,
                        SSM_CONV_DIM * sizeof(float));
        }
    } else {
        const int64_t keep = SSM_CONV_HIST - n_tokens;
        std::memmove(st.conv_hist.data(),
                     st.conv_hist.data() + n_tokens * SSM_CONV_DIM,
                     static_cast<size_t>(keep) * SSM_CONV_DIM * sizeof(float));
        for (int64_t s = 0; s < n_tokens; ++s) {
            std::memcpy(st.conv_hist.data() + (keep + s) * SSM_CONV_DIM,
                        qkvz + s * SSM_QKV_GATE_ROWS,
                        SSM_CONV_DIM * sizeof(float));
        }
    }

    // L2 normalize Q and K per head (16 heads of 128)
    for (int64_t t = 0; t < n_tokens; ++t) {
        float * q_tok = conv_out + t * SSM_CONV_DIM;
        float * k_tok = q_tok + SSM_KEY_DIM;
        for (int64_t kh = 0; kh < SSM_N_GROUP; ++kh) {
            l2_norm_f32(q_tok + kh * SSM_D_STATE, SSM_D_STATE, RMS_EPS);
            l2_norm_f32(k_tok + kh * SSM_D_STATE, SSM_D_STATE, RMS_EPS);
        }
    }

    const float * dt_bias  = lw.ssm_dt_bias.as<float>();
    const float * ssm_a    = lw.ssm_a.as<float>();
    const float * ssm_norm = lw.ssm_norm.as<float>();
    float * attn_out = scratch.gdn_attn_out.data();
    const float q_scale = 1.0f / std::sqrt(static_cast<float>(SSM_D_STATE));

    // All 32 V-heads are completely independent across time!
    #pragma omp parallel for schedule(static)
    for (int64_t vh = 0; vh < SSM_DT_RANK; ++vh) {
        // Modulo broadcast verified from ggml-cpu/ops.cpp:11378-11379!
        const int64_t qh = vh % SSM_N_GROUP;
        const int64_t kh = vh % SSM_N_GROUP;
        float * S = st.ssm_state.data() + vh * SSM_D_STATE * SSM_D_STATE; // [128][128], row j contiguous
        float delta[SSM_D_STATE];
        float norm_buf[SSM_D_STATE];

        for (int64_t t = 0; t < n_tokens; ++t) {
            const float * q_d = conv_out + t * SSM_CONV_DIM + qh * SSM_D_STATE;
            const float * k_d = conv_out + t * SSM_CONV_DIM + SSM_KEY_DIM + kh * SSM_D_STATE;
            const float * v_d = conv_out + t * SSM_CONV_DIM + 2 * SSM_KEY_DIM + vh * SSM_D_STATE;

            const float beta_raw  = ba[t * 2 * SSM_DT_RANK + vh];
            const float alpha_raw = ba[t * 2 * SSM_DT_RANK + SSM_DT_RANK + vh];
            const float beta_val  = sigmoid_f32(beta_raw);
            const float g_val     = softplus_f32(alpha_raw + dt_bias[vh]) * ssm_a[vh];

            scale_f32_vec(SSM_D_STATE * SSM_D_STATE, S, std::exp(g_val));

            for (int64_t j = 0; j < SSM_D_STATE; ++j) {
                const float sum = dot_f32_vec(S + j * SSM_D_STATE, k_d, SSM_D_STATE);
                delta[j] = (v_d[j] - sum) * beta_val;
            }
            for (int64_t j = 0; j < SSM_D_STATE; ++j) {
                mad_f32_vec(SSM_D_STATE, S + j * SSM_D_STATE, k_d, delta[j]);
            }
            for (int64_t j = 0; j < SSM_D_STATE; ++j) {
                norm_buf[j] = dot_f32_vec(S + j * SSM_D_STATE, q_d, SSM_D_STATE) * q_scale;
            }

            if (first_state && t == 0) {
                constexpr size_t head_size = SSM_D_STATE * SSM_D_STATE;
                std::memcpy(first_state->ssm_state.data() + vh * head_size, S, head_size * sizeof(float));
            }

            // Gated RMSNorm with SIGMOID output gate
            rmsnorm_f32(norm_buf, ssm_norm, norm_buf, SSM_D_STATE, RMS_EPS);
            const float * z_d = qkvz + t * SSM_QKV_GATE_ROWS + SSM_CONV_DIM + vh * SSM_D_STATE;
            float * out_d = attn_out + t * SSM_VAL_DIM + vh * SSM_D_STATE;
            for (int64_t j = 0; j < SSM_D_STATE; ++j) {
                out_d[j] = norm_buf[j] * sigmoid_f32(z_d[j]);
            }
        }
    }

    matmul_f32(lw.ssm_out.data, lw.ssm_out.type, SSM_VAL_DIM, D_MODEL,
               attn_out, SSM_VAL_DIM, block_out, D_MODEL, n_tokens);
}

// ============================================================================
// QSA Sparse Attention Layer (Host-RAM Paged KV + Compact Pooled Indexer K)
// ============================================================================

void qsa_layer(
        const Qwen4LayerWeights & lw,
        QsaLayerState & st,
        int32_t start_pos,
        const float * cur_in,
        float * block_out,
        Qwen4Scratch & scratch,
        int64_t n_tokens) {
    float * q_full    = scratch.qsa_q_full.data();
    float * k_buf     = scratch.qsa_k.data();
    float * v_buf     = scratch.qsa_v.data();
    float * idx_q_buf = scratch.idx_q.data();
    float * idx_k_buf = scratch.idx_k_raw.data();
    float * kqv_out   = scratch.qsa_kqv_out.data();

    if (block_out) {
        matmul_f32(lw.attn_q.data,         lw.attn_q.type,         D_MODEL, N_Q_HEADS * HEAD_DIM * 2, cur_in, D_MODEL, q_full,    N_Q_HEADS * HEAD_DIM * 2, n_tokens);
    }
    matmul_f32(lw.attn_k.data,         lw.attn_k.type,         D_MODEL, N_KV_HEADS * HEAD_DIM,    cur_in, D_MODEL, k_buf,     N_KV_HEADS * HEAD_DIM,    n_tokens);
    matmul_f32(lw.attn_v.data,         lw.attn_v.type,         D_MODEL, N_KV_HEADS * HEAD_DIM,    cur_in, D_MODEL, v_buf,     N_KV_HEADS * HEAD_DIM,    n_tokens);
    if (block_out) {
        matmul_f32(lw.indexer_q_proj.data, lw.indexer_q_proj.type, D_MODEL, IDX_HEADS * IDX_DIM,      cur_in, D_MODEL, idx_q_buf, IDX_HEADS * IDX_DIM,      n_tokens);
    }
    matmul_f32(lw.indexer_k_proj.data, lw.indexer_k_proj.type, D_MODEL, IDX_DIM,                  cur_in, D_MODEL, idx_k_buf, IDX_DIM,                  n_tokens);

    const float * q_norm_w     = lw.attn_q_norm.as<float>();
    const float * k_norm_w     = lw.attn_k_norm.as<float>();
    const float * idx_q_norm_w = lw.indexer_q_norm.as<float>();
    const float * idx_k_norm_w = lw.indexer_k_norm.as<float>();

    for (int64_t t = 0; t < n_tokens; ++t) {
        const int32_t p = start_pos + static_cast<int32_t>(t);
        // Normalize, RoPE, and store K & V into Host-RAM paged FP16 cache
        float * k_tok = k_buf + t * (N_KV_HEADS * HEAD_DIM);
        const float * v_tok = v_buf + t * (N_KV_HEADS * HEAD_DIM);
        uint16_t * k_slot_fp16 = st.ensure_k_slot(p);
        uint16_t * v_slot_fp16 = st.ensure_v_slot(p);
        for (int64_t kh = 0; kh < N_KV_HEADS; ++kh) {
            float * kh_vec = k_tok + kh * HEAD_DIM;
            rmsnorm_f32(kh_vec, k_norm_w, kh_vec, HEAD_DIM, RMS_EPS);
            apply_imrope_1d_inplace(kh_vec, HEAD_DIM, p);
            const float * vh_vec = v_tok + kh * HEAD_DIM;
            for (int64_t d = 0; d < HEAD_DIM; ++d) {
                k_slot_fp16[kh * HEAD_DIM + d] = fp32_to_fp16(kh_vec[d]);
                v_slot_fp16[kh * HEAD_DIM + d] = fp32_to_fp16(vh_vec[d]);
            }
        }

        // Update QSA 4:1 Indexer K pool (pool raw keys BEFORE norm & RoPE, then norm + RoPE at first member pos 4*b)
        const float * ik_raw = idx_k_buf + t * IDX_DIM;
        const int32_t rem = p % IDX_KPOOL;
        if (rem < IDX_KPOOL - 1) {
            std::memcpy(st.tail_k_raw.data() + rem * IDX_DIM, ik_raw, IDX_DIM * sizeof(float));
        } else {
            const int32_t b = p / IDX_KPOOL;
            float pooled[IDX_DIM];
            const float inv_k = 1.0f / static_cast<float>(IDX_KPOOL);
            for (int64_t d = 0; d < IDX_DIM; ++d) {
                pooled[d] = (st.tail_k_raw[0 * IDX_DIM + d] +
                             st.tail_k_raw[1 * IDX_DIM + d] +
                             st.tail_k_raw[2 * IDX_DIM + d] +
                             ik_raw[d]) * inv_k;
            }
            rmsnorm_f32(pooled, idx_k_norm_w, pooled, IDX_DIM, RMS_EPS);
            apply_imrope_1d_inplace(pooled, IDX_DIM, b * IDX_KPOOL);
            uint16_t * dst_pool = st.pooled_k.data() + static_cast<size_t>(b) * IDX_DIM;
            for (int64_t d = 0; d < IDX_DIM; ++d) {
                dst_pool[d] = fp32_to_fp16(pooled[d]);
            }
        }

        if (!block_out) continue;

        float * q_tok = scratch.qsa_q.data() + t * (N_Q_HEADS * HEAD_DIM);
        float * g_tok = scratch.qsa_gate.data() + t * (N_Q_HEADS * HEAD_DIM);
        const float * qf_tok = q_full + t * (N_Q_HEADS * HEAD_DIM * 2);

        for (int64_t h = 0; h < N_Q_HEADS; ++h) {
            const float * qh_src = qf_tok + h * (HEAD_DIM * 2);
            const float * gh_src = qh_src + HEAD_DIM;
            float * qh_dst = q_tok + h * HEAD_DIM;
            rmsnorm_f32(qh_src, q_norm_w, qh_dst, HEAD_DIM, RMS_EPS);
            apply_imrope_1d_inplace(qh_dst, HEAD_DIM, p);
            std::memcpy(g_tok + h * HEAD_DIM, gh_src, HEAD_DIM * sizeof(float));
        }

        // Normalize & RoPE Indexer Q
        float * iq_tok = idx_q_buf + t * (IDX_HEADS * IDX_DIM);
        for (int64_t ih = 0; ih < IDX_HEADS; ++ih) {
            float * iqh = iq_tok + ih * IDX_DIM;
            rmsnorm_f32(iqh, idx_q_norm_w, iqh, IDX_DIM, RMS_EPS);
            apply_imrope_1d_inplace(iqh, IDX_DIM, p);
        }

        // QSA sparse block selection + OpenMP online-softmax GQA over Host-RAM paged FP16 KV
        qsa_sparse_gqa_cpu(
            st, p,
            scratch.qsa_q.data() + t * (N_Q_HEADS * HEAD_DIM),
            scratch.qsa_gate.data() + t * (N_Q_HEADS * HEAD_DIM),
            idx_q_buf + t * (IDX_HEADS * IDX_DIM),
            nullptr,
            kqv_out + t * (N_Q_HEADS * HEAD_DIM),
            scratch.idx_scores,
            scratch.idx_sel_pos);
    }

    if (block_out) {
        matmul_f32(lw.attn_output.data, lw.attn_output.type, N_Q_HEADS * HEAD_DIM, D_MODEL,
                   kqv_out, N_Q_HEADS * HEAD_DIM, block_out, D_MODEL, n_tokens);
    }
}

namespace {

int32_t qsa_select_positions_tok(
        const QsaLayerState & st,
        int32_t pos,
        const float * idx_q_tok,
        const float * external_scores,
        int32_t * sel_pos,
        std::vector<float> & idx_scores_scratch,
        std::vector<int32_t> & order_scratch,
        bool allow_omp_score) {
    const int32_t nv     = (pos + 1) / IDX_KPOOL;
    const int32_t n_tail = (pos + 1) % IDX_KPOOL;
    int32_t n_sel = 0;

    if (nv <= IDX_TOP_BLOCKS) {
        const int32_t n_all = nv * IDX_KPOOL + n_tail;
        for (int32_t i = 0; i < n_all; ++i) sel_pos[i] = i;
        return n_all;
    }

    const float * scores = external_scores;
    if (!scores) {
        const float idx_scale = 1.0f / std::sqrt(static_cast<float>(IDX_DIM));
        if (idx_scores_scratch.size() < static_cast<size_t>(nv)) {
            idx_scores_scratch.resize(static_cast<size_t>(nv));
        }
        float * sc_mut = idx_scores_scratch.data();
        #pragma omp parallel for schedule(static) if(allow_omp_score && nv >= 256)
        for (int32_t b = 0; b < nv; ++b) {
            const uint16_t * pk = st.pooled_k.data() + static_cast<size_t>(b) * IDX_DIM;
            float pk_f32[IDX_DIM];
            for (int64_t d = 0; d < IDX_DIM; d += 8) {
                __m256 v = _mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i *>(pk + d)));
                _mm256_storeu_ps(pk_f32 + d, v);
            }
            float sc = 0.0f;
            for (int64_t ih = 0; ih < IDX_HEADS; ++ih) {
                const float qk = dot_f32_vec(idx_q_tok + ih * IDX_DIM, pk_f32, IDX_DIM);
                if (qk > 0.0f) sc += qk;
            }
            sc_mut[b] = sc * idx_scale;
        }
        scores = sc_mut;
    }

    if (order_scratch.size() < static_cast<size_t>(nv)) {
        order_scratch.resize(static_cast<size_t>(nv));
    }
    std::iota(order_scratch.begin(), order_scratch.begin() + nv, 0);
    std::partial_sort(order_scratch.begin(), order_scratch.begin() + IDX_TOP_BLOCKS, order_scratch.begin() + nv,
                      [&](int32_t a, int32_t b) {
                          if (scores[a] != scores[b]) return scores[a] > scores[b];
                          return a < b;
                      });
    std::sort(order_scratch.begin(), order_scratch.begin() + IDX_TOP_BLOCKS);
    for (int32_t i = 0; i < IDX_TOP_BLOCKS; ++i) {
        const int32_t b = order_scratch[i];
        for (int32_t m = 0; m < IDX_KPOOL; ++m) {
            sel_pos[n_sel++] = b * IDX_KPOOL + m;
        }
    }
    const int32_t tail_start = nv * IDX_KPOOL;
    for (int32_t m = 0; m < n_tail; ++m) {
        sel_pos[n_sel++] = tail_start + m;
    }
    return n_sel;
}

inline void qsa_k_dots_tile(
        const QsaLayerState & st,
        const int32_t * sel_pos,
        int32_t t0,
        int32_t t1,
        int32_t kvh,
        const float * q_tok,
        float * scores_mat,
        int32_t stride,
        float kq_scale) {
    const float * qg_ptrs[GQA_GROUP];
    float * sc_ptrs[GQA_GROUP];
    for (int g = 0; g < GQA_GROUP; ++g) {
        const int32_t qh = kvh * GQA_GROUP + g;
        qg_ptrs[g] = q_tok + qh * HEAD_DIM;
        sc_ptrs[g] = scores_mat + static_cast<size_t>(qh) * stride;
    }
    for (int32_t idx = t0; idx < t1; ++idx) {
        if (idx + 2 < t1) {
            const uint16_t * kp = st.k_slot(sel_pos[idx + 2]) + kvh * HEAD_DIM;
            _mm_prefetch(reinterpret_cast<const char *>(kp), _MM_HINT_T0);
            _mm_prefetch(reinterpret_cast<const char *>(kp + 128), _MM_HINT_T0);
        }
        const uint16_t * k_fp16 = st.k_slot(sel_pos[idx]) + kvh * HEAD_DIM;
        __m256 a0 = _mm256_setzero_ps(), a1 = _mm256_setzero_ps();
        __m256 a2 = _mm256_setzero_ps(), a3 = _mm256_setzero_ps();
        __m256 a4 = _mm256_setzero_ps(), a5 = _mm256_setzero_ps();
        __m256 a6 = _mm256_setzero_ps(), a7 = _mm256_setzero_ps();
        for (int32_t d = 0; d < HEAD_DIM; d += 8) {
            const __m256 kv = _mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i *>(k_fp16 + d)));
            a0 = _mm256_fmadd_ps(_mm256_loadu_ps(qg_ptrs[0] + d), kv, a0);
            a1 = _mm256_fmadd_ps(_mm256_loadu_ps(qg_ptrs[1] + d), kv, a1);
            a2 = _mm256_fmadd_ps(_mm256_loadu_ps(qg_ptrs[2] + d), kv, a2);
            a3 = _mm256_fmadd_ps(_mm256_loadu_ps(qg_ptrs[3] + d), kv, a3);
            a4 = _mm256_fmadd_ps(_mm256_loadu_ps(qg_ptrs[4] + d), kv, a4);
            a5 = _mm256_fmadd_ps(_mm256_loadu_ps(qg_ptrs[5] + d), kv, a5);
            a6 = _mm256_fmadd_ps(_mm256_loadu_ps(qg_ptrs[6] + d), kv, a6);
            a7 = _mm256_fmadd_ps(_mm256_loadu_ps(qg_ptrs[7] + d), kv, a7);
        }
        sc_ptrs[0][idx] = hsum256(a0) * kq_scale;
        sc_ptrs[1][idx] = hsum256(a1) * kq_scale;
        sc_ptrs[2][idx] = hsum256(a2) * kq_scale;
        sc_ptrs[3][idx] = hsum256(a3) * kq_scale;
        sc_ptrs[4][idx] = hsum256(a4) * kq_scale;
        sc_ptrs[5][idx] = hsum256(a5) * kq_scale;
        sc_ptrs[6][idx] = hsum256(a6) * kq_scale;
        sc_ptrs[7][idx] = hsum256(a7) * kq_scale;
    }
}

inline void qsa_softmax_row(float * sc, int32_t n_sel) {
    float m_max = -1e30f;
    for (int32_t idx = 0; idx < n_sel; ++idx) {
        if (sc[idx] > m_max) m_max = sc[idx];
    }
    float l_sum = 0.0f;
    for (int32_t idx = 0; idx < n_sel; ++idx) {
        const float w = std::exp(sc[idx] - m_max);
        sc[idx] = w;
        l_sum += w;
    }
    const float inv_l = (l_sum > 0.0f) ? (1.0f / l_sum) : 0.0f;
    scale_f32_vec(n_sel, sc, inv_l);
}

inline void qsa_v_accum_tile(
        const QsaLayerState & st,
        const int32_t * sel_pos,
        int32_t t0,
        int32_t t1,
        int32_t kvh,
        const float * scores_mat,
        int32_t stride,
        float o_loc[GQA_GROUP][HEAD_DIM]) {
    const float * sc_ptrs[GQA_GROUP];
    for (int g = 0; g < GQA_GROUP; ++g) {
        sc_ptrs[g] = scores_mat + static_cast<size_t>(kvh * GQA_GROUP + g) * stride;
    }
    std::memset(o_loc, 0, sizeof(float) * GQA_GROUP * HEAD_DIM);
    alignas(32) float vf[HEAD_DIM];

    for (int32_t idx = t0; idx < t1; ++idx) {
        float p[GQA_GROUP];
        float max_p = 0.0f;
        for (int g = 0; g < GQA_GROUP; ++g) {
            p[g] = sc_ptrs[g][idx];
            if (p[g] > max_p) max_p = p[g];
        }
        if (max_p < 1e-9f) continue;

        const uint16_t * v_fp16 = st.v_slot(sel_pos[idx]) + kvh * HEAD_DIM;
        if (idx + 2 < t1) {
            const uint16_t * vp = st.v_slot(sel_pos[idx + 2]) + kvh * HEAD_DIM;
            _mm_prefetch(reinterpret_cast<const char *>(vp), _MM_HINT_T0);
            _mm_prefetch(reinterpret_cast<const char *>(vp + 128), _MM_HINT_T0);
        }
        for (int32_t d = 0; d < HEAD_DIM; d += 8) {
            _mm256_store_ps(vf + d, _mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i *>(v_fp16 + d))));
        }
        for (int g = 0; g < GQA_GROUP; ++g) {
            if (p[g] < 1e-9f) continue;
            const __m256 pg = _mm256_set1_ps(p[g]);
            float * dst = o_loc[g];
            for (int32_t d = 0; d < HEAD_DIM; d += 16) {
                __m256 d0 = _mm256_load_ps(dst + d);
                __m256 d1 = _mm256_load_ps(dst + d + 8);
                _mm256_store_ps(dst + d,     _mm256_fmadd_ps(pg, _mm256_load_ps(vf + d),     d0));
                _mm256_store_ps(dst + d + 8, _mm256_fmadd_ps(pg, _mm256_load_ps(vf + d + 8), d1));
            }
        }
    }
}

} // namespace

void qsa_sparse_gqa_cpu(
        const QsaLayerState & st,
        int32_t pos,
        const float * q_tok,
        const float * g_tok,
        const float * idx_q_tok,
        const float * external_scores,
        float * out_tok,
        std::vector<float> & idx_scores_scratch,
        std::vector<int32_t> & sel_pos_scratch) {
    const float kq_scale = 1.0f / std::sqrt(static_cast<float>(HEAD_DIM));
    if (sel_pos_scratch.size() < static_cast<size_t>(IDX_TOP_K + IDX_KPOOL)) {
        sel_pos_scratch.resize(static_cast<size_t>(IDX_TOP_K + IDX_KPOOL));
    }
    static thread_local std::vector<int32_t> tl_order;
    int32_t * sel_pos = sel_pos_scratch.data();
    const int32_t n_sel = qsa_select_positions_tok(
        st, pos, idx_q_tok, external_scores, sel_pos, idx_scores_scratch, tl_order, true);

    if (n_sel <= 0) {
        std::memset(out_tok, 0, static_cast<size_t>(N_Q_HEADS) * HEAD_DIM * sizeof(float));
        return;
    }

    const int32_t stride = (n_sel + 7) & ~7;
    static thread_local std::vector<float> tl_scores;
    const size_t need_scores = static_cast<size_t>(N_Q_HEADS) * stride;
    if (tl_scores.size() < need_scores) {
        tl_scores.resize(need_scores);
    }
    float * scores_mat = tl_scores.data();

    // 2 KV heads x 6 sel tiles = 12 balanced work items saturating 12 OpenMP threads
    const int n_tiles = (n_sel >= 384) ? 6 : ((n_sel >= 192) ? 3 : 1);
    alignas(32) float partial_out[N_KV_HEADS][6][GQA_GROUP][HEAD_DIM];

    #pragma omp parallel
    {
        #pragma omp for collapse(2) schedule(static)
        for (int32_t kvh = 0; kvh < N_KV_HEADS; ++kvh) {
            for (int32_t tile = 0; tile < n_tiles; ++tile) {
                const int32_t t0 = (tile * n_sel) / n_tiles;
                const int32_t t1 = ((tile + 1) * n_sel) / n_tiles;
                qsa_k_dots_tile(st, sel_pos, t0, t1, kvh, q_tok, scores_mat, stride, kq_scale);
            }
        }

        #pragma omp for schedule(static)
        for (int32_t qh = 0; qh < N_Q_HEADS; ++qh) {
            qsa_softmax_row(scores_mat + static_cast<size_t>(qh) * stride, n_sel);
        }

        #pragma omp for collapse(2) schedule(static)
        for (int32_t kvh = 0; kvh < N_KV_HEADS; ++kvh) {
            for (int32_t tile = 0; tile < n_tiles; ++tile) {
                const int32_t t0 = (tile * n_sel) / n_tiles;
                const int32_t t1 = ((tile + 1) * n_sel) / n_tiles;
                alignas(32) float o_loc[GQA_GROUP][HEAD_DIM];
                qsa_v_accum_tile(st, sel_pos, t0, t1, kvh, scores_mat, stride, o_loc);
                if (n_tiles == 1) {
                    for (int g = 0; g < GQA_GROUP; ++g) {
                        const int32_t qh = kvh * GQA_GROUP + g;
                        const float * gh_vec = g_tok + qh * HEAD_DIM;
                        float * oh_vec = out_tok + qh * HEAD_DIM;
                        for (int32_t d = 0; d < HEAD_DIM; ++d) {
                            oh_vec[d] = o_loc[g][d] * sigmoid_f32(gh_vec[d]);
                        }
                    }
                } else {
                    std::memcpy(partial_out[kvh][tile], o_loc, sizeof(o_loc));
                }
            }
        }

        if (n_tiles > 1) {
            #pragma omp for schedule(static)
            for (int32_t qh = 0; qh < N_Q_HEADS; ++qh) {
                const int32_t kvh = qh / GQA_GROUP;
                const int32_t g   = qh % GQA_GROUP;
                alignas(32) float acc[HEAD_DIM];
                std::memcpy(acc, partial_out[kvh][0][g], sizeof(acc));
                for (int tile = 1; tile < n_tiles; ++tile) {
                    const float * pt = partial_out[kvh][tile][g];
                    for (int32_t d = 0; d < HEAD_DIM; d += 8) {
                        __m256 v = _mm256_add_ps(_mm256_load_ps(acc + d), _mm256_load_ps(pt + d));
                        _mm256_store_ps(acc + d, v);
                    }
                }
                const float * gh_vec = g_tok + qh * HEAD_DIM;
                float * oh_vec = out_tok + qh * HEAD_DIM;
                for (int32_t d = 0; d < HEAD_DIM; ++d) {
                    oh_vec[d] = acc[d] * sigmoid_f32(gh_vec[d]);
                }
            }
        }
    }
}

void qsa_sparse_gqa_prefill_cpu(
        const QsaLayerState & st,
        int32_t start_pos,
        int32_t n_tokens,
        const float * q_all,
        const float * g_all,
        const float * ext_scores_all,
        int32_t score_stride,
        float * out_all) {
    if (n_tokens <= 0) return;
    const float kq_scale = 1.0f / std::sqrt(static_cast<float>(HEAD_DIM));

    #pragma omp parallel
    {
        std::vector<int32_t> tl_sel(static_cast<size_t>(IDX_TOP_K + IDX_KPOOL));
        std::vector<int32_t> tl_order;
        std::vector<float>   tl_scores;
        std::vector<float>   tl_idx_sc;

        #pragma omp for schedule(dynamic, 1)
        for (int32_t t = 0; t < n_tokens; ++t) {
            const int32_t pos = start_pos + t;
        const int32_t nv = (pos + 1) / IDX_KPOOL;
        const float * ext_sc = (ext_scores_all && nv > IDX_TOP_BLOCKS)
            ? (ext_scores_all + static_cast<size_t>(t) * score_stride)
            : nullptr;
        const int32_t n_sel = qsa_select_positions_tok(
            st, pos, nullptr, ext_sc, tl_sel.data(), tl_idx_sc, tl_order, false);

            const float * q_tok = q_all + static_cast<size_t>(t) * (N_Q_HEADS * HEAD_DIM);
            const float * g_tok = g_all + static_cast<size_t>(t) * (N_Q_HEADS * HEAD_DIM);
            float * out_tok     = out_all + static_cast<size_t>(t) * (N_Q_HEADS * HEAD_DIM);

            if (n_sel <= 0) {
                std::memset(out_tok, 0, static_cast<size_t>(N_Q_HEADS) * HEAD_DIM * sizeof(float));
                continue;
            }

            const int32_t stride = (n_sel + 7) & ~7;
            const size_t need_scores = static_cast<size_t>(N_Q_HEADS) * stride;
            if (tl_scores.size() < need_scores) {
                tl_scores.resize(need_scores);
            }
            float * scores_mat = tl_scores.data();

            for (int32_t kvh = 0; kvh < N_KV_HEADS; ++kvh) {
                qsa_k_dots_tile(st, tl_sel.data(), 0, n_sel, kvh, q_tok, scores_mat, stride, kq_scale);
            }
            for (int32_t qh = 0; qh < N_Q_HEADS; ++qh) {
                qsa_softmax_row(scores_mat + static_cast<size_t>(qh) * stride, n_sel);
            }
            for (int32_t kvh = 0; kvh < N_KV_HEADS; ++kvh) {
                alignas(32) float o_loc[GQA_GROUP][HEAD_DIM];
                qsa_v_accum_tile(st, tl_sel.data(), 0, n_sel, kvh, scores_mat, stride, o_loc);
                for (int g = 0; g < GQA_GROUP; ++g) {
                    const int32_t qh = kvh * GQA_GROUP + g;
                    const float * gh_vec = g_tok + qh * HEAD_DIM;
                    float * oh_vec = out_tok + qh * HEAD_DIM;
                    for (int32_t d = 0; d < HEAD_DIM; ++d) {
                        oh_vec[d] = o_loc[g][d] * sigmoid_f32(gh_vec[d]);
                    }
                }
            }
        }
    }
}

namespace {
constexpr int32_t MOE_CPU_CHUNK_M = 16;
}

void MoeCpuPrefillJob::setup(
        const Qwen4LayerWeights & lw,
        const float * h_x,
        const float * h_top_w,
        const CpuMoEBucket * buckets,
        int32_t n_buckets,
        const int32_t * toks,
        const int32_t * slots,
        int32_t n_tokens,
        float * h_accum_out) {
    lw_ = &lw;
    h_x_ = h_x;
    h_top_w_ = h_top_w;
    buckets_ = buckets;
    toks_ = toks;
    out_ = h_accum_out;
    n_tokens_ = std::max<int32_t>(n_tokens, 0);
    out_off_.resize(static_cast<size_t>(std::max<int32_t>(n_buckets, 0)));
    tok_row_.assign(static_cast<size_t>(n_tokens_) * N_EXPERTS_USED, -1);
    tiles_.clear();

    size_t total_rows = 0;
    for (int32_t bi = 0; bi < n_buckets; ++bi) {
        const auto & bp = buckets[bi];
        out_off_[bi] = static_cast<int32_t>(total_rows);
        for (int32_t i = 0; i < bp.count; ++i) {
            const int32_t tok  = toks[bp.offset + i];
            const int32_t slot = slots[bp.offset + i];
            tok_row_[static_cast<size_t>(tok) * N_EXPERTS_USED + slot] = out_off_[bi] + i;
        }
        for (int32_t c0 = 0; c0 < bp.count; c0 += MOE_CPU_CHUNK_M) {
            tiles_.push_back({bi, c0, std::min(MOE_CPU_CHUNK_M, bp.count - c0)});
        }
        total_rows += static_cast<size_t>(bp.count);
    }
    x_q8k_.resize(static_cast<size_t>(n_tokens_) * (D_MODEL / 256) * sizeof(BlockQ8_K));
    y_all_.resize(total_rows * D_MODEL);
}

void MoeCpuPrefillJob::quantize(int32_t t) {
    const int32_t * row = tok_row_.data() + static_cast<size_t>(t) * N_EXPERTS_USED;
    for (int k = 0; k < N_EXPERTS_USED; ++k) {
        if (row[k] >= 0) {
            auto * xq = reinterpret_cast<BlockQ8_K *>(x_q8k_.data());
            quantize_row_q8_K(h_x_ + static_cast<size_t>(t) * D_MODEL,
                              xq + static_cast<size_t>(t) * (D_MODEL / 256), D_MODEL);
            return;
        }
    }
}

void MoeCpuPrefillJob::run_tile(int32_t ti) {
    constexpr int32_t CHUNK_M = MOE_CPU_CHUNK_M;
    const size_t xq_units = static_cast<size_t>(D_MODEL) / 256;
    const size_t gate_row_bytes = (static_cast<size_t>(D_MODEL) / 256) * sizeof(BlockIQ4_XS);
    const size_t down_row_bytes = (static_cast<size_t>(D_FF_EXP) / 256) * sizeof(BlockQ4_K);
    const auto * x_q8k = reinterpret_cast<const BlockQ8_K *>(x_q8k_.data());
    const Tile tile = tiles_[ti];
    const CpuMoEBucket bp = buckets_[tile.bi];
    const int32_t e  = bp.exp;
    const int32_t c0 = tile.c0;
    const int32_t cm = tile.cm;

    alignas(32) float g_buf[CHUNK_M][D_FF_EXP];
    alignas(32) float u_buf[CHUNK_M][D_FF_EXP];
    alignas(32) BlockQ8_K h_q8k[CHUNK_M][D_FF_EXP / 256];
    const BlockQ8_K * x_ptrs[CHUNK_M];
    const BlockQ8_K * h_ptrs[CHUNK_M];
    for (int32_t s = 0; s < cm; ++s) {
        const int32_t tok = toks_[bp.offset + c0 + s];
        x_ptrs[s] = x_q8k + static_cast<size_t>(tok) * xq_units;
        h_ptrs[s] = h_q8k[s];
    }

    const uint8_t * g_base = lw_->ffn_gate_exps.expert_ptr(e, EXP_GATE_BYTES);
    const uint8_t * u_base = lw_->ffn_up_exps.expert_ptr(e, EXP_UP_BYTES);
    const uint8_t * d_base = lw_->ffn_down_exps.expert_ptr(e, EXP_DOWN_BYTES);

    for (int32_t r = 0; r < D_FF_EXP; ++r) {
        const uint8_t * g_row = g_base + static_cast<size_t>(r) * gate_row_bytes;
        const uint8_t * u_row = u_base + static_cast<size_t>(r) * gate_row_bytes;
        for (int32_t s = 0; s < cm; s += 4) {
            const int nt = std::min(4, cm - s);
            float gout[4], uout[4];
            vec_dot_iq4_xs_q8_K_multi(g_row, x_ptrs + s, nt, D_MODEL, gout);
            vec_dot_iq4_xs_q8_K_multi(u_row, x_ptrs + s, nt, D_MODEL, uout);
            for (int j = 0; j < nt; ++j) {
                g_buf[s + j][r] = gout[j];
                u_buf[s + j][r] = uout[j];
            }
        }
    }

    for (int32_t s = 0; s < cm; ++s) {
        swiglu_vec_f32(g_buf[s], g_buf[s], u_buf[s], D_FF_EXP);
        quantize_row_q8_K(g_buf[s], h_q8k[s], D_FF_EXP);
    }

    const int32_t y_base_row = out_off_[tile.bi] + c0;
    for (int32_t r = 0; r < D_MODEL; ++r) {
        const uint8_t * d_row = d_base + static_cast<size_t>(r) * down_row_bytes;
        for (int32_t s = 0; s < cm; s += 4) {
            const int nt = std::min(4, cm - s);
            float ytmp[4];
            vec_dot_q4_K_q8_K_multi(d_row, h_ptrs + s, nt, D_FF_EXP, ytmp);
            for (int j = 0; j < nt; ++j) {
                y_all_[static_cast<size_t>(y_base_row + s + j) * D_MODEL + r] = ytmp[j];
            }
        }
    }
}

void MoeCpuPrefillJob::accumulate(int32_t t) {
    float * acc = out_ + static_cast<size_t>(t) * D_MODEL;
    std::memset(acc, 0, static_cast<size_t>(D_MODEL) * sizeof(float));
    const float * tw = h_top_w_ + static_cast<size_t>(t) * N_EXPERTS_USED;
    for (int k = 0; k < N_EXPERTS_USED; ++k) {
        const int32_t row = tok_row_[static_cast<size_t>(t) * N_EXPERTS_USED + k];
        if (row >= 0) {
            mad_f32_vec(D_MODEL, acc, y_all_.data() + static_cast<size_t>(row) * D_MODEL, tw[k]);
        }
    }
}

// CPU experts of several token rows in one parallel region (the decode verification step has
// two). Task k applies expert exp_ids[k] to the activation row cur_in[token_of[k]] with the weight
// exp_weights[k] and accumulates into accum_out[token_of[k]]. A row keeps the accumulation order
// of its own tasks in list order, so its result is bit-identical to a separate call for that row
// alone, and the two rows share the region's start-up and barrier costs.
template <bool Mtp>
static void moe_cpu_subset_rows_quantized(
        const Qwen4LayerWeights & lw,
        const float * const * cur_in,
        int32_t n_rows,
        const int32_t * exp_ids,
        const int32_t * token_of,
        const float * exp_weights,
        int32_t n_tasks,
        float * const * accum_out) {
    if (n_tasks <= 0) return;
    constexpr size_t gate_row_bytes = (D_MODEL / 256) * (Mtp ? sizeof(BlockQ5_K) : sizeof(BlockIQ4_XS));
    constexpr size_t down_row_bytes = (D_FF_EXP / 256) * (Mtp ? sizeof(BlockQ5_K) : sizeof(BlockQ4_K));
    constexpr auto dot_gate_up = Mtp ? vec_dot_q5_K_q8_K : vec_dot_iq4_xs_q8_K;
    constexpr auto dot_down = Mtp ? vec_dot_q5_K_q8_K : vec_dot_q4_K_q8_K;
    constexpr int32_t MAX_TASKS = MOE_CPU_MAX_ROWS * N_EXPERTS_USED;

    alignas(32) BlockQ8_K x_q8k[MOE_CPU_MAX_ROWS][D_MODEL / 256];
    for (int32_t t = 0; t < n_rows; ++t) quantize_row_q8_K(cur_in[t], x_q8k[t], D_MODEL);

    float exp_gate_buf[MAX_TASKS][D_FF_EXP];
    float exp_up_buf[MAX_TASKS][D_FF_EXP];
    float exp_hidden[MAX_TASKS][D_FF_EXP];
    alignas(32) BlockQ8_K hidden_q8k[MAX_TASKS][D_FF_EXP / 256];
    const uint8_t * g_ptrs[MAX_TASKS];
    const uint8_t * u_ptrs[MAX_TASKS];
    const uint8_t * d_ptrs[MAX_TASKS];
    for (int k = 0; k < n_tasks; ++k) {
        const int32_t e = exp_ids[k];
        if (e < 0) {
            g_ptrs[k] = u_ptrs[k] = d_ptrs[k] = nullptr;
        } else {
            g_ptrs[k] = lw.ffn_gate_exps.expert_ptr(e, D_FF_EXP * gate_row_bytes);
            u_ptrs[k] = lw.ffn_up_exps.expert_ptr(e, D_FF_EXP * gate_row_bytes);
            d_ptrs[k] = lw.ffn_down_exps.expert_ptr(e, D_MODEL * down_row_bytes);
        }
    }

    alignas(32) float down_dot[MAX_TASKS][D_MODEL];
    const bool seq_down = (n_tasks >= 4);

    #pragma omp parallel
    {
        #pragma omp for collapse(2) schedule(static)
        for (int k = 0; k < n_tasks; ++k) {
            for (int r = 0; r < D_FF_EXP; ++r) {
                if (!g_ptrs[k]) continue;   // all-NaN router: nothing to accumulate for this slot
                const BlockQ8_K * xq = x_q8k[token_of[k]];
                const size_t roff = static_cast<size_t>(r) * gate_row_bytes;
                exp_gate_buf[k][r] = dot_gate_up(g_ptrs[k] + roff, xq, D_MODEL);
                exp_up_buf[k][r]   = dot_gate_up(u_ptrs[k] + roff, xq, D_MODEL);
            }
        }
        #pragma omp for schedule(static)
        for (int k = 0; k < n_tasks; ++k) {
            if (!g_ptrs[k]) continue;
            swiglu_vec_f32(exp_hidden[k], exp_gate_buf[k], exp_up_buf[k], D_FF_EXP);
            quantize_row_q8_K(exp_hidden[k], hidden_q8k[k], D_FF_EXP);
        }
        if (seq_down) {
            // Stream sequentially through one cold expert per core (optimal for Ryzen hardware prefetcher)
            // instead of opening 4-8 concurrent DRAM streams per core.
            #pragma omp for collapse(2) schedule(static)
            for (int k = 0; k < n_tasks; ++k) {
                for (int r = 0; r < D_MODEL; ++r) {
                    if (!d_ptrs[k]) continue;
                    down_dot[k][r] = dot_down(d_ptrs[k] + static_cast<size_t>(r) * down_row_bytes,
                                              hidden_q8k[k], D_FF_EXP);
                }
            }
            #pragma omp for schedule(static)
            for (int r = 0; r < D_MODEL; ++r) {
                float acc[MOE_CPU_MAX_ROWS]{};
                for (int k = 0; k < n_tasks; ++k) {
                    if (!d_ptrs[k]) continue;
                    const int32_t t = token_of[k];
                    acc[t] = std::fmaf(exp_weights[k], down_dot[k][r], acc[t]);
                }
                for (int32_t t = 0; t < n_rows; ++t) accum_out[t][r] += acc[t];
            }
        } else {
            #pragma omp for schedule(static)
            for (int r = 0; r < D_MODEL; ++r) {
                float acc[MOE_CPU_MAX_ROWS]{};
                const size_t roff = static_cast<size_t>(r) * down_row_bytes;
                for (int k = 0; k < n_tasks; ++k) {
                    if (!d_ptrs[k]) continue;
                    const int32_t t = token_of[k];
                    acc[t] = std::fmaf(exp_weights[k], dot_down(d_ptrs[k] + roff, hidden_q8k[k], D_FF_EXP), acc[t]);
                }
                for (int32_t t = 0; t < n_rows; ++t) accum_out[t][r] += acc[t];
            }
        }
    }
}

// Two-token variant that reads each distinct expert's weight row once and uses it for both
// tokens.  The gate/up and down dots of a task are exactly the same calls as above, and the
// final per-token accumulation still visits the tasks in list order, so the result is
// bit-identical to moe_cpu_subset_rows_quantized.  Only the weight traffic is reduced.
template <bool Mtp>
static void moe_cpu_subset_rows_quantized_dedup(
        const Qwen4LayerWeights & lw,
        const float * const * cur_in,
        int32_t n_rows,
        const int32_t * exp_ids,
        const int32_t * token_of,
        const float * exp_weights,
        int32_t n_tasks,
        float * const * accum_out) {
    if (n_tasks <= 0) return;
    constexpr size_t gate_row_bytes = (D_MODEL / 256) * (Mtp ? sizeof(BlockQ5_K) : sizeof(BlockIQ4_XS));
    constexpr size_t down_row_bytes = (D_FF_EXP / 256) * (Mtp ? sizeof(BlockQ5_K) : sizeof(BlockQ4_K));
    constexpr auto dot_gate_up = Mtp ? vec_dot_q5_K_q8_K : vec_dot_iq4_xs_q8_K;
    constexpr auto dot_down = Mtp ? vec_dot_q5_K_q8_K : vec_dot_q4_K_q8_K;
    constexpr int32_t MAX_TASKS = MOE_CPU_MAX_ROWS * N_EXPERTS_USED;

    alignas(32) BlockQ8_K x_q8k[MOE_CPU_MAX_ROWS][D_MODEL / 256];
    for (int32_t t = 0; t < n_rows; ++t) quantize_row_q8_K(cur_in[t], x_q8k[t], D_MODEL);

    int32_t uniq_e[MAX_TASKS];
    int32_t uniq_start[MAX_TASKS + 1];
    int32_t uniq_tasks[MAX_TASKS];
    int32_t n_uniq = 0;
    for (int32_t k = 0; k < n_tasks; ++k) {
        const int32_t e = exp_ids[k];
        if (e < 0) continue;
        int32_t u = 0;
        while (u < n_uniq && uniq_e[u] != e) ++u;
        if (u == n_uniq) uniq_e[n_uniq++] = e;
    }
    uniq_start[0] = 0;
    int32_t pos = 0;
    for (int32_t u = 0; u < n_uniq; ++u) {
        for (int32_t k = 0; k < n_tasks; ++k) {
            if (exp_ids[k] == uniq_e[u]) uniq_tasks[pos++] = k;
        }
        uniq_start[u + 1] = pos;
    }

    const uint8_t * g_base[MAX_TASKS];
    const uint8_t * u_base[MAX_TASKS];
    const uint8_t * d_base[MAX_TASKS];
    for (int32_t u = 0; u < n_uniq; ++u) {
        const int32_t e = uniq_e[u];
        g_base[u] = lw.ffn_gate_exps.expert_ptr(e, D_FF_EXP * gate_row_bytes);
        u_base[u] = lw.ffn_up_exps.expert_ptr(e, D_FF_EXP * gate_row_bytes);
        d_base[u] = lw.ffn_down_exps.expert_ptr(e, D_MODEL * down_row_bytes);
    }

    float exp_gate_buf[MAX_TASKS][D_FF_EXP];
    float exp_up_buf[MAX_TASKS][D_FF_EXP];
    float exp_hidden[MAX_TASKS][D_FF_EXP];
    alignas(32) BlockQ8_K hidden_q8k[MAX_TASKS][D_FF_EXP / 256];
    alignas(32) float down_dot[MAX_TASKS][D_MODEL];

    #pragma omp parallel
    {
        #pragma omp for collapse(2) schedule(static)
        for (int32_t u = 0; u < n_uniq; ++u) {
            for (int32_t r = 0; r < D_FF_EXP; ++r) {
                const size_t roff = static_cast<size_t>(r) * gate_row_bytes;
                const uint8_t * g_row = g_base[u] + roff;
                const uint8_t * u_row = u_base[u] + roff;
                const int32_t s = uniq_start[u];
                const int32_t cnt = uniq_start[u + 1] - s;
                if constexpr (!Mtp) {
                    if (cnt >= 2 && cnt <= MOE_CPU_MAX_ROWS) {
                        const BlockQ8_K * xps[MOE_CPU_MAX_ROWS];
                        float go[MOE_CPU_MAX_ROWS], uo[MOE_CPU_MAX_ROWS];
                        for (int32_t m = 0; m < cnt; ++m) xps[m] = x_q8k[token_of[uniq_tasks[s + m]]];
                        vec_dot_iq4_xs_q8_K_multi(g_row, xps, cnt, D_MODEL, go);
                        vec_dot_iq4_xs_q8_K_multi(u_row, xps, cnt, D_MODEL, uo);
                        for (int32_t m = 0; m < cnt; ++m) {
                            const int32_t km = uniq_tasks[s + m];
                            exp_gate_buf[km][r] = go[m];
                            exp_up_buf[km][r]   = uo[m];
                        }
                        continue;
                    }
                }
                for (int32_t ii = s; ii < s + cnt; ++ii) {
                    const int32_t k = uniq_tasks[ii];
                    const BlockQ8_K * xq = x_q8k[token_of[k]];
                    exp_gate_buf[k][r] = dot_gate_up(g_row, xq, D_MODEL);
                    exp_up_buf[k][r]   = dot_gate_up(u_row, xq, D_MODEL);
                }
            }
        }
        #pragma omp for schedule(static)
        for (int32_t k = 0; k < n_tasks; ++k) {
            if (exp_ids[k] < 0) continue;
            swiglu_vec_f32(exp_hidden[k], exp_gate_buf[k], exp_up_buf[k], D_FF_EXP);
            quantize_row_q8_K(exp_hidden[k], hidden_q8k[k], D_FF_EXP);
        }
        // When n_uniq <= 2, direct per-row down+accumulate keeps <= 2 DRAM streams/core and
        // eliminates the 128 KB down_dot write/read + 4th OMP barrier while staying bit-exact.
        // For n_uniq >= 3, collapse(2) over (u, r) keeps each core on 1 sequential cold stream.
        if (n_uniq <= 2) {
            #pragma omp for schedule(static)
            for (int32_t r = 0; r < D_MODEL; ++r) {
                const size_t roff = static_cast<size_t>(r) * down_row_bytes;
                float dots[MAX_TASKS];
                for (int32_t u = 0; u < n_uniq; ++u) {
                    const uint8_t * d_row = d_base[u] + roff;
                    const int32_t s = uniq_start[u];
                    const int32_t cnt = uniq_start[u + 1] - s;
                    if constexpr (!Mtp) {
                        if (cnt >= 2 && cnt <= MOE_CPU_MAX_ROWS) {
                            const BlockQ8_K * hps[MOE_CPU_MAX_ROWS];
                            float out_m[MOE_CPU_MAX_ROWS];
                            for (int32_t m = 0; m < cnt; ++m) hps[m] = hidden_q8k[uniq_tasks[s + m]];
                            vec_dot_q4_K_q8_K_multi(d_row, hps, cnt, D_FF_EXP, out_m);
                            for (int32_t m = 0; m < cnt; ++m) dots[uniq_tasks[s + m]] = out_m[m];
                            continue;
                        }
                    }
                    for (int32_t ii = s; ii < s + cnt; ++ii) {
                        const int32_t k = uniq_tasks[ii];
                        dots[k] = dot_down(d_row, hidden_q8k[k], D_FF_EXP);
                    }
                }
                float acc[MOE_CPU_MAX_ROWS]{};
                for (int32_t k = 0; k < n_tasks; ++k) {
                    if (exp_ids[k] < 0) continue;
                    const int32_t t = token_of[k];
                    acc[t] = std::fmaf(exp_weights[k], dots[k], acc[t]);
                }
                for (int32_t t = 0; t < n_rows; ++t) accum_out[t][r] += acc[t];
            }
        } else {
            #pragma omp for collapse(2) schedule(static)
            for (int32_t u = 0; u < n_uniq; ++u) {
                for (int32_t r = 0; r < D_MODEL; ++r) {
                    const uint8_t * d_row = d_base[u] + static_cast<size_t>(r) * down_row_bytes;
                    const int32_t s = uniq_start[u];
                    const int32_t cnt = uniq_start[u + 1] - s;
                    if constexpr (!Mtp) {
                        if (cnt >= 2 && cnt <= MOE_CPU_MAX_ROWS) {
                            const BlockQ8_K * hps[MOE_CPU_MAX_ROWS];
                            float out_m[MOE_CPU_MAX_ROWS];
                            for (int32_t m = 0; m < cnt; ++m) hps[m] = hidden_q8k[uniq_tasks[s + m]];
                            vec_dot_q4_K_q8_K_multi(d_row, hps, cnt, D_FF_EXP, out_m);
                            for (int32_t m = 0; m < cnt; ++m) down_dot[uniq_tasks[s + m]][r] = out_m[m];
                            continue;
                        }
                    }
                    for (int32_t ii = s; ii < s + cnt; ++ii) {
                        const int32_t k = uniq_tasks[ii];
                        down_dot[k][r] = dot_down(d_row, hidden_q8k[k], D_FF_EXP);
                    }
                }
            }
            #pragma omp for schedule(static)
            for (int32_t r = 0; r < D_MODEL; ++r) {
                float acc[MOE_CPU_MAX_ROWS]{};
                for (int32_t k = 0; k < n_tasks; ++k) {
                    if (exp_ids[k] < 0) continue;
                    const int32_t t = token_of[k];
                    acc[t] = std::fmaf(exp_weights[k], down_dot[k][r], acc[t]);
                }
                for (int32_t t = 0; t < n_rows; ++t) accum_out[t][r] += acc[t];
            }
        }
    }
}

template <bool Mtp>
static void moe_cpu_subset_quantized(
        const Qwen4LayerWeights & lw,
        const float * cur_in,
        const int32_t * exp_ids,
        const float * exp_weights,
        int32_t n_selected,
        float * accum_out) {
    const float * xs[1] = {cur_in};
    float * outs[1] = {accum_out};
    int32_t token_of[N_EXPERTS_USED] = {};
    moe_cpu_subset_rows_quantized<Mtp>(lw, xs, 1, exp_ids, token_of, exp_weights, n_selected, outs);
}

void moe_cpu_subset_rows_f32(
        const Qwen4LayerWeights & lw,
        const float * const * cur_in,
        int32_t n_rows,
        const int32_t * exp_ids,
        const int32_t * token_of,
        const float * exp_weights,
        int32_t n_tasks,
        float * const * accum_out) {
    if (lw.ffn_gate_exps.type == GGMLType::Q5_K) {
        if (n_rows >= 2 && n_rows <= MOE_CPU_MAX_ROWS && n_tasks > 1) {
            moe_cpu_subset_rows_quantized_dedup<true>(lw, cur_in, n_rows, exp_ids, token_of, exp_weights, n_tasks, accum_out);
        } else {
            moe_cpu_subset_rows_quantized<true>(lw, cur_in, n_rows, exp_ids, token_of, exp_weights, n_tasks, accum_out);
        }
    } else {
        if (n_rows >= 2 && n_rows <= MOE_CPU_MAX_ROWS && n_tasks > 1) {
            moe_cpu_subset_rows_quantized_dedup<false>(lw, cur_in, n_rows, exp_ids, token_of, exp_weights, n_tasks, accum_out);
        } else {
            moe_cpu_subset_rows_quantized<false>(lw, cur_in, n_rows, exp_ids, token_of, exp_weights, n_tasks, accum_out);
        }
    }
}

void moe_cpu_subset_f32(
        const Qwen4LayerWeights & lw,
        const float * cur_in,
        const int32_t * exp_ids,
        const float * exp_weights,
        int32_t n_selected,
        float * accum_out) {
    if (lw.ffn_gate_exps.type == GGMLType::Q5_K) {
        moe_cpu_subset_quantized<true>(lw, cur_in, exp_ids, exp_weights, n_selected, accum_out);
    } else {
        moe_cpu_subset_quantized<false>(lw, cur_in, exp_ids, exp_weights, n_selected, accum_out);
    }
}

// ============================================================================
// MoE + Shared Expert Layer
// ============================================================================

void moe_layer(
        const Qwen4LayerWeights & lw,
        const float * cur_in,
        float * block_out,
        Qwen4Scratch & scratch,
        int64_t n_tokens) {
    float * router_logits = scratch.moe_logits.data();
    matmul_f32(lw.ffn_gate_inp.data, lw.ffn_gate_inp.type, D_MODEL, N_EXPERTS,
               cur_in, D_MODEL, router_logits, N_EXPERTS, n_tokens);

    // Shared expert
    float * sh_gate = scratch.shexp_gate.data();
    float * sh_up   = scratch.shexp_up.data();
    float * sh_out  = scratch.shexp_out.data();
    matmul_f32(lw.ffn_gate_shexp.data, lw.ffn_gate_shexp.type, D_MODEL, D_FF_SHEXP, cur_in, D_MODEL, sh_gate, D_FF_SHEXP, n_tokens);
    matmul_f32(lw.ffn_up_shexp.data,   lw.ffn_up_shexp.type,   D_MODEL, D_FF_SHEXP, cur_in, D_MODEL, sh_up,   D_FF_SHEXP, n_tokens);
    swiglu_vec_f32(sh_gate, sh_gate, sh_up, n_tokens * D_FF_SHEXP);
    matmul_f32(lw.ffn_down_shexp.data, lw.ffn_down_shexp.type, D_FF_SHEXP, D_MODEL, sh_gate, D_FF_SHEXP, sh_out, D_MODEL, n_tokens);

    const float * sh_gate_inp_w = lw.ffn_gate_inp_shexp.as<float>();

    if (n_tokens == 1) {
        const float * xt = cur_in;
        float * bt = block_out;

        const float sg = sigmoid_f32(dot_f32_vec(sh_gate_inp_w, xt, D_MODEL));
        for (int64_t d = 0; d < D_MODEL; ++d) {
            bt[d] = sg * sh_out[d];
        }

        const float * rl = router_logits;
        float max_l = rl[0];
        for (int32_t e = 1; e < N_EXPERTS; ++e) max_l = std::max(max_l, rl[e]);
        float probs[N_EXPERTS];
        float sum_p = 0.0f;
        for (int32_t e = 0; e < N_EXPERTS; ++e) {
            probs[e] = std::exp(rl[e] - max_l);
            sum_p += probs[e];
        }
        const float inv_sp = 1.0f / sum_p;
        for (int32_t e = 0; e < N_EXPERTS; ++e) probs[e] *= inv_sp;

        int32_t top_idx[N_EXPERTS_USED];
        float top_w[N_EXPERTS_USED];
        for (int k = 0; k < N_EXPERTS_USED; ++k) {
            top_idx[k] = -1;
            top_w[k] = -1.0f;
        }
        for (int32_t e = 0; e < N_EXPERTS; ++e) {
            const float p = probs[e];
            if (p > top_w[N_EXPERTS_USED - 1]) {
                top_w[N_EXPERTS_USED - 1] = p;
                top_idx[N_EXPERTS_USED - 1] = e;
                for (int k = N_EXPERTS_USED - 1; k > 0 && top_w[k] > top_w[k - 1]; --k) {
                    std::swap(top_w[k], top_w[k - 1]);
                    std::swap(top_idx[k], top_idx[k - 1]);
                }
            }
        }
        float w_sum = 0.0f;
        for (int k = 0; k < N_EXPERTS_USED; ++k) w_sum += top_w[k];
        w_sum = std::max(w_sum, 6.103515625e-5f);
        const float inv_w = 1.0f / w_sum;
        for (int k = 0; k < N_EXPERTS_USED; ++k) top_w[k] *= inv_w;

        moe_cpu_subset_f32(lw, xt, top_idx, top_w, N_EXPERTS_USED, bt);
        return;
    }

    // Batched prefill path: group tokens by routed expert so each expert weight is read ONCE per batch,
    // then reduce across k = 0..7 in slot order with std::fmaf to keep exact batch-size invariance!
    struct BucketEntry {
        int32_t tok;
        int32_t slot;
    };
    std::array<std::vector<BucketEntry>, N_EXPERTS> buckets;
    std::vector<float> tok_w(static_cast<size_t>(n_tokens) * N_EXPERTS_USED, 0.0f);
    for (int64_t t = 0; t < n_tokens; ++t) {
        const float * xt = cur_in + t * D_MODEL;
        float * bt = block_out + t * D_MODEL;
        const float sg = sigmoid_f32(dot_f32_vec(sh_gate_inp_w, xt, D_MODEL));
        const float * sht = sh_out + t * D_MODEL;
        for (int64_t d = 0; d < D_MODEL; ++d) {
            bt[d] = sg * sht[d];
        }

        const float * rl = router_logits + t * N_EXPERTS;
        float max_l = rl[0];
        for (int32_t e = 1; e < N_EXPERTS; ++e) max_l = std::max(max_l, rl[e]);
        float probs[N_EXPERTS];
        float sum_p = 0.0f;
        for (int32_t e = 0; e < N_EXPERTS; ++e) {
            probs[e] = std::exp(rl[e] - max_l);
            sum_p += probs[e];
        }
        const float inv_sp = 1.0f / sum_p;
        for (int32_t e = 0; e < N_EXPERTS; ++e) probs[e] *= inv_sp;

        int32_t top_idx[N_EXPERTS_USED];
        float top_w[N_EXPERTS_USED];
        for (int k = 0; k < N_EXPERTS_USED; ++k) {
            top_idx[k] = -1;
            top_w[k] = -1.0f;
        }
        for (int32_t e = 0; e < N_EXPERTS; ++e) {
            const float p = probs[e];
            if (p > top_w[N_EXPERTS_USED - 1]) {
                top_w[N_EXPERTS_USED - 1] = p;
                top_idx[N_EXPERTS_USED - 1] = e;
                for (int k = N_EXPERTS_USED - 1; k > 0 && top_w[k] > top_w[k - 1]; --k) {
                    std::swap(top_w[k], top_w[k - 1]);
                    std::swap(top_idx[k], top_idx[k - 1]);
                }
            }
        }
        float w_sum = 0.0f;
        for (int k = 0; k < N_EXPERTS_USED; ++k) w_sum += top_w[k];
        w_sum = std::max(w_sum, 6.103515625e-5f);
        const float inv_w = 1.0f / w_sum;
        float * tw = tok_w.data() + static_cast<size_t>(t) * N_EXPERTS_USED;
        for (int k = 0; k < N_EXPERTS_USED; ++k) {
            tw[k] = top_w[k] * inv_w;
            buckets[top_idx[k]].push_back({static_cast<int32_t>(t), k});
        }
    }

    std::vector<float> tok_exp(static_cast<size_t>(n_tokens) * N_EXPERTS_USED * D_MODEL, 0.0f);
    std::vector<float> x_grp, g_grp, u_grp, y_grp;
    for (int32_t e = 0; e < N_EXPERTS; ++e) {
        const auto & bk = buckets[e];
        if (bk.empty()) continue;
        const int64_t m = static_cast<int64_t>(bk.size());
        x_grp.resize(static_cast<size_t>(m) * D_MODEL);
        g_grp.resize(static_cast<size_t>(m) * D_FF_EXP);
        u_grp.resize(static_cast<size_t>(m) * D_FF_EXP);
        y_grp.resize(static_cast<size_t>(m) * D_MODEL);

        for (int64_t i = 0; i < m; ++i) {
            std::memcpy(x_grp.data() + i * D_MODEL, cur_in + bk[i].tok * D_MODEL, D_MODEL * sizeof(float));
        }

        const uint8_t * g_ptr = lw.ffn_gate_exps.expert_ptr(e, lw.ffn_gate_exps.nbytes / N_EXPERTS);
        const uint8_t * u_ptr = lw.ffn_up_exps.expert_ptr(e, lw.ffn_up_exps.nbytes / N_EXPERTS);
        const uint8_t * d_ptr = lw.ffn_down_exps.expert_ptr(e, lw.ffn_down_exps.nbytes / N_EXPERTS);

        matmul_f32(g_ptr, lw.ffn_gate_exps.type, D_MODEL, D_FF_EXP, x_grp.data(), D_MODEL, g_grp.data(), D_FF_EXP, m);
        matmul_f32(u_ptr, lw.ffn_up_exps.type, D_MODEL, D_FF_EXP, x_grp.data(), D_MODEL, u_grp.data(), D_FF_EXP, m);
        swiglu_vec_f32(g_grp.data(), g_grp.data(), u_grp.data(), m * D_FF_EXP);
        matmul_f32(d_ptr, lw.ffn_down_exps.type, D_FF_EXP, D_MODEL, g_grp.data(), D_FF_EXP, y_grp.data(), D_MODEL, m);

        for (int64_t i = 0; i < m; ++i) {
            float * dst = tok_exp.data() + (static_cast<size_t>(bk[i].tok) * N_EXPERTS_USED + bk[i].slot) * D_MODEL;
            std::memcpy(dst, y_grp.data() + i * D_MODEL, D_MODEL * sizeof(float));
        }
    }

    for (int64_t t = 0; t < n_tokens; ++t) {
        float * bt = block_out + t * D_MODEL;
        const float * te = tok_exp.data() + static_cast<size_t>(t) * N_EXPERTS_USED * D_MODEL;
        const float * tw = tok_w.data() + static_cast<size_t>(t) * N_EXPERTS_USED;
        for (int64_t d = 0; d < D_MODEL; ++d) {
            float acc = 0.0f;
            for (int k = 0; k < N_EXPERTS_USED; ++k) {
                acc = std::fmaf(tw[k], te[static_cast<size_t>(k) * D_MODEL + d], acc);
            }
            bt[d] += acc;
        }
    }
}

} // namespace qwen4
