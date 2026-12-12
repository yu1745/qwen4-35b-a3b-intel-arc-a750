// ============================================================================
// gpu_mtp_draft.hpp -- the new kernels of the GPU MTP DRAFT step (blk.40).
//
// The draft layer is one hyper-connection input projection, ONE QSA attention
// layer with its own KV history, one MoE FFN and a head HC mix, then the shared
// lm_head.  Every weight of blk.40 is Q5_K (the trunk is Q8_0 / IQ4_XS / Q4_K), so
// the kernels that are shared with the decode graph are reused as they are and the
// Q5_K-shaped ones live here:
//
//   launch_mtp_eh_input        emb + rmsnorm(hnorm) -> eh rows of 2 * D_MODEL
//   launch_mtp_hc_down_q5_k    Q5_K [down_rows][HC_DIM] . xn  (float activations)
//   launch_mtp_hc_up_mix_q5_k  Q5_K [HC_DIM][HC_LOW_RANK] . lo -> sigmoid, stream mix
//   launch_mtp_shexp_hit_gate_up_q5_k / _down_q5_k   the MoE of the draft
//
// The Q5_K block layout of the engine is the GGUF layout (176 B), so nothing is
// repacked: the device rows are read straight from the uploaded tensor bytes.
// ============================================================================
#pragma once

#include "gpu_kernels.hpp"
#include "gemv_fast2.hpp"
#include "gemv_t2.hpp"

#include <sycl/sycl.hpp>
#include <cstdint>

namespace qwen4::gpu::mtp {

using fast::rd32;
using fast::static_for;
using fast::load_f16;

inline constexpr size_t Q5K_ROW_BYTES = 176;   // per 256 values, GGUF and device layout alike
inline constexpr size_t MTP_GATE_BYTES =
    static_cast<size_t>(D_MODEL / 256) * Q5K_ROW_BYTES * D_FF_EXP;
inline constexpr size_t MTP_UP_BYTES = MTP_GATE_BYTES;
inline constexpr size_t MTP_DOWN_BYTES =
    static_cast<size_t>(D_FF_EXP / 256) * Q5K_ROW_BYTES * D_MODEL;
inline constexpr size_t MTP_EXPERT_BYTES = MTP_GATE_BYTES + MTP_UP_BYTES + MTP_DOWN_BYTES;
static_assert(MTP_GATE_BYTES == 720896 && MTP_UP_BYTES == 720896 && MTP_DOWN_BYTES == 720896);
static_assert(MTP_EXPERT_BYTES == 2162688);

inline constexpr int ARGMAX_CHUNKS = 256;

inline constexpr int MTP_BUCKETS = VOCAB_SIZE / SG_SIZE;
inline constexpr int MTP_KEEP = 4;
inline constexpr int SIGN_GROUP = 128;
inline constexpr int SIGN_WORDS = D_MODEL / 32;
inline constexpr int SIGN_CANDIDATES = VOCAB_SIZE / SIGN_GROUP * MTP_KEEP;
static_assert(VOCAB_SIZE % SG_SIZE == 0 && D_MODEL == 2048);
static_assert(SIGN_WORDS == 4 * SG_SIZE && SIGN_CANDIDATES * SG_SIZE % WG_SIZE == 0);

template<int Group = SG_SIZE>
inline void launch_mtp_select_candidates(sycl::queue &queue, float *scores, int32_t *candidates) {
    constexpr int buckets = VOCAB_SIZE / Group;
    constexpr int slots = Group / SG_SIZE;
    static_assert(VOCAB_SIZE % Group == 0 && Group % SG_SIZE == 0);
    queue.parallel_for(sycl::nd_range<1>(buckets * SG_SIZE, 64),
        [=](sycl::nd_item<1> item) [[sycl::reqd_sub_group_size(SG_SIZE)]] {
            const auto group = item.get_sub_group();
            const int lane = group.get_local_linear_id();
            const int bucket = item.get_global_id(0) / SG_SIZE;
            float values[slots];
            static_for<slots>([&](auto slot) {
                const int token = (slot * SG_SIZE + lane) * buckets + bucket;
                values[slot] = sycl::isnan(scores[token]) ? -INFINITY : scores[token];
                scores[token] = -INFINITY;
            });
            static_for<MTP_KEEP>([&](auto index) {
                constexpr int rank = decltype(index)::value;
                float value = -INFINITY;
                int selected = Group;
                static_for<slots>([&](auto slot) {
                    if (!sycl::isnan(values[slot]) && (selected == Group || values[slot] > value)) {
                        selected = slot * SG_SIZE + lane;
                        value = values[slot];
                    }
                });
                const float peak = sycl::reduce_over_group(group, value, sycl::maximum<float>());
                const int winner = sycl::reduce_over_group(group, value == peak ? selected : Group, sycl::minimum<int>());
                if (lane == 0) candidates[bucket * MTP_KEEP + rank] = winner * buckets + bucket;
                static_for<slots>([&](auto slot) {
                    if (winner == slot * SG_SIZE + lane) values[slot] = NAN;
                });
            });
        });
}

inline void launch_mtp_pack_signs(sycl::queue &queue, const uint8_t *weights, uint32_t *packed, float *scales) {
    queue.parallel_for(sycl::nd_range<1>(VOCAB_SIZE * SIGN_WORDS, SIGN_WORDS),
        [=](sycl::nd_item<1> item) [[sycl::reqd_sub_group_size(SG_SIZE)]] {
            const int row = item.get_group(0);
            const int part = item.get_local_id(0);
            const auto *block = weights + (row * (D_MODEL / 256) + part / 8) * fast::DecQ6_K::BLK_BYTES;
            const auto *low = block + 64 * ((part / 4) % 2) + 32 * (part % 2);
            const auto *high = block + 128 + 32 * ((part / 4) % 2);
            const auto *coeff = reinterpret_cast<const int8_t *>(block + 192) + 2 * (part % 8);
            const float delta = load_f16(rd32(block + 208), 0);
            uint32_t signs = 0;
            int magnitude = 0;
            for (int index = 0; index < 32; ++index) {
                int code = (low[index] >> (4 * ((part / 2) % 2))) & 15;
                code |= ((high[index] >> (2 * (part % 4))) & 3) << 4;
                const int value = (code - 32) * coeff[index / 16];
                magnitude += sycl::abs(value);
                signs |= uint32_t(delta * value >= 0) << (8 * (index % 4) + index / 4);
            }
            packed[row * SIGN_WORDS + part] = signs;
            const float norm = sycl::reduce_over_group(item.get_group(), sycl::fabs(delta) * magnitude, sycl::plus<float>());
            if (part == 0) scales[row] = norm / D_MODEL;
        });
}

inline void launch_mtp_sign_scores(sycl::queue &queue, const uint32_t *packed, const float *scales,
                                   const BlockQ8_1 *input, float *scores) {
    constexpr int rows = 2;
    queue.parallel_for(sycl::nd_range<1>(VOCAB_SIZE * SG_SIZE / rows, WG_SIZE),
        [=](sycl::nd_item<1> item) [[sycl::reqd_sub_group_size(SG_SIZE)]] {
            const auto group = item.get_sub_group();
            const int lane = group.get_local_linear_id();
            const int first = item.get_global_id(0) / SG_SIZE * rows;
            sycl::uint4 values[rows];
            float result[rows]{};
            static_for<rows>([&](auto offset) {
                values[offset] = reinterpret_cast<const sycl::uint4 *>(packed)[(first + offset) * SG_SIZE + lane];
            });
            static_for<4>([&](auto part) {
                const auto &activation = input[4 * lane + part];
                static_for<rows>([&](auto offset) {
                    const uint32_t bits = values[offset][part];
                    int sum = 0;
                    static_for<8>([&](auto slot) {
                        sum = fast::dp4a_ss((bits >> slot) & 0x01010101u, activation.qs[slot], sum);
                    });
                    result[offset] += 2.0f * activation.d * sum - activation.s;
                });
            });
            static_for<rows>([&](auto offset) {
                const float value = sycl::reduce_over_group(group, result[offset], sycl::plus<float>());
                if (lane == 0) scores[first + offset] = value * scales[first + offset];
            });
        });
}

inline void launch_mtp_rescore(sycl::queue &queue, const uint8_t *weights, const BlockQ8_1 *input,
                               float *scores, const int32_t *candidates) {
    using Decoder = fast::DecQ6_K;
    queue.parallel_for(sycl::nd_range<1>(SIGN_CANDIDATES * SG_SIZE, WG_SIZE),
        [=](sycl::nd_item<1> item) [[sycl::reqd_sub_group_size(SG_SIZE)]] {
            const auto group = item.get_sub_group();
            const int lane = group.get_local_linear_id();
            const int token = candidates[item.get_global_id(0) / SG_SIZE];
            const auto *row = weights + token * (D_MODEL / 256) * Decoder::BLK_BYTES;
            uint32_t values[2][Decoder::NLOAD];
            static_for<2>([&](auto half) {
                const int block = lane / 4 + half * 4;
                Decoder::load(row + block * Decoder::BLK_BYTES, lane % 4, values[half]);
            });
            float sum = 0;
            static_for<2>([&](auto half) {
                const int block = lane / 4 + half * 4;
                float dot = Decoder::compute(values[half], row + block * Decoder::BLK_BYTES, lane % 4, input + block * Decoder::XBLK);
                dot += sycl::select_from_group(group, dot, lane ^ 1);
                dot += sycl::select_from_group(group, dot, lane ^ 2);
                if (lane % 4 == 0) sum += dot;
            });
            sum = sycl::reduce_over_group(group, sum, sycl::plus<float>());
            if (lane == 0) scores[token] = sum;
        });
}

template<bool Finish>
inline void launch_mtp_head_half(sycl::queue &queue, const uint8_t *weights, const BlockQ8_1 *input,
                                 float *scores, float *partials, const int32_t *candidates) {
    using Decoder = fast::DecQ6_K;
    constexpr int rows = Finish ? MTP_BUCKETS * MTP_KEEP : VOCAB_SIZE;
    queue.parallel_for(sycl::nd_range<1>(rows * SG_SIZE, WG_SIZE),
        [=](sycl::nd_item<1> item) [[sycl::reqd_sub_group_size(SG_SIZE)]] {
            const auto group = item.get_sub_group();
            const int lane = group.get_local_linear_id();
            const int row = item.get_global_id(0) / SG_SIZE;
            const int token = Finish ? candidates[row] : row;
            const int part = lane / 4;
            const int quarter = lane % 4;
            const int block = part + (Finish ? 4 : 0);
            const auto *weight = weights + (token * 8 + block) * Decoder::BLK_BYTES;
            uint32_t packed[Decoder::NLOAD];
            Decoder::load(weight, quarter, packed);
            float dot = Decoder::compute(packed, weight, quarter, input + block * Decoder::XBLK);
            dot += sycl::select_from_group(group, dot, lane ^ 1);
            dot += sycl::select_from_group(group, dot, lane ^ 2);
            if (quarter == 0) {
                if constexpr (Finish) dot += partials[token * 4 + part];
                else partials[token * 4 + part] = dot;
            }
            const float total = sycl::reduce_over_group(group, quarter == 0 ? dot : 0.0f, sycl::plus<float>());
            if (lane == 0) scores[token] = total;
        });
}

inline void launch_mtp_argmax(sycl::queue & q, const float * logits, TopKEntry * winners) {
    q.parallel_for(sycl::nd_range<1>(ARGMAX_CHUNKS * WG_SIZE, WG_SIZE),
        [=](sycl::nd_item<1> item) [[sycl::reqd_sub_group_size(SG_SIZE)]] {
            const int32_t chunk = item.get_group(0);
            const int32_t begin = chunk * VOCAB_SIZE / ARGMAX_CHUNKS;
            const int32_t end = (chunk + 1) * VOCAB_SIZE / ARGMAX_CHUNKS;
            TopKEntry best{INT32_MAX, -3.4e38f};
            for (int32_t i = begin + item.get_local_id(0); i < end; i += WG_SIZE) {
                const TopKEntry candidate{i, logits[i]};
                if (topk_better(candidate, best)) best = candidate;
            }
            const float value = sycl::reduce_over_group(item.get_group(), best.val, sycl::maximum<float>());
            const int32_t id = sycl::reduce_over_group(item.get_group(),
                best.val == value ? best.id : INT32_MAX, sycl::minimum<int32_t>());
            if (item.get_local_id(0) == 0) winners[chunk] = {id, value};
        });
}

// Q5_K sub-block j (0..7) of a block whose 12 scale bytes are s0/s1/s2 (three dwords).
// get_scale_min_k4 of ggml, as dwords.
inline void q5k_scale_min(int j, uint32_t s0, uint32_t s1, uint32_t s2, int & sc, int & mn) {
    if (j < 4) {
        sc = static_cast<int>((s0 >> (8 * j)) & 63u);
        mn = static_cast<int>((s1 >> (8 * j)) & 63u);
    } else {
        const int jj = j - 4;
        sc = static_cast<int>(((s2 >> (8 * jj)) & 0xFu) | (((s0 >> (6 + 8 * jj)) & 3u) << 4));
        mn = static_cast<int>(((s2 >> (8 * jj + 4)) & 0xFu) | (((s1 >> (6 + 8 * jj)) & 3u) << 4));
    }
}

// Layout of one Q5_K block (ggml): 256 values = 8 sub-blocks of 32.  Sub-block j reads the 32
// bytes ql[(j >> 1) * 32 ..] and, for its 32 values l = 0..31, the high bit of qh[l] selected by
// mask ((j & 1) ? 2 : 1) << (2 * (j >> 1)).  qh is NOT advanced between sub-block pairs.
// Sub-block j belongs to ql pair (j >> 1) and is the low (j even) or high (j odd) nibble of it.
// The 5th bit of its values comes from qh: bit (2*(j>>1)) for the LOW nibble of the pair and
// bit (2*(j>>1) + 1) for the HIGH nibble.  A kernel that dequantizes both nibbles of a ql pair
// therefore needs both masks.
inline uint32_t q5k_hmask_lo(int pair) { return 1u << (2 * pair); }
inline uint32_t q5k_hmask_hi(int pair) { return 2u << (2 * pair); }
inline uint32_t q5k_hmask(int j) {
    return ((j & 1) ? 2u : 1u) << (2 * (j >> 1));
}

// Dequantizes the 16 values of sub-block j owned by `half` (0: l = 0..15, 1: l = 16..31) of a
// Q5_K block into 16 floats.
inline void q5k_dequant16(const uint8_t * blk, uint32_t dd, uint32_t s0, uint32_t s1, uint32_t s2,
                          int j, int half, float * dst) {
    int sc, mn;
    q5k_scale_min(j, s0, s1, s2, sc, mn);
    const float d1 = load_f16(dd, 0) * static_cast<float>(sc);
    const float m1 = load_f16(dd, 16) * static_cast<float>(mn);
    const uint8_t * ql = blk + 48 + (j >> 1) * 32;
    const uint32_t hm = q5k_hmask(j);
    static_for<16>([&](auto ic) {
        constexpr int i = decltype(ic)::value;
        const int l = i + 16 * half;
        const uint32_t qb = ql[l];
        const uint32_t hb = rd32(blk + 16 + 4 * (l >> 2));
        const bool hi = ((hb >> (8 * (l & 3))) & hm) != 0u;
        const float nib = (j & 1) ? static_cast<float>(qb >> 4) : static_cast<float>(qb & 0xFu);
        dst[i] = d1 * (nib + (hi ? 16.0f : 0.0f)) - m1;
    });
}

// One Q5_K block against BlockQ8_1 activations (8 q8 blocks of 32 values).  16 lanes cover the
// 256 values, so lane lid owns sub-block j = lid >> 1, half = lid & 1, values l = 16*half..
// +15.  Sub-block j is the low (j even) or the high (j odd) nibble of ql pair (j >> 1), and its
// 5th bit is the qh bit q5k_hmask(j).  The two lanes of a sub-block each contribute half of the
// -dmin*mn*sum(x) term.
inline float q5k_block_q8(const uint8_t * blk, const BlockQ8_1 * x, int lid) {
    const uint32_t dd = rd32(blk);
    const float d    = load_f16(dd, 0);
    const float dmin = load_f16(dd, 16);
    const uint32_t s0 = rd32(blk + 4), s1 = rd32(blk + 8), s2 = rd32(blk + 12);
    const int j    = lid >> 1;
    const int half = lid & 1;
    const bool hi_nib = (j & 1) != 0;
    int sc, mn;
    q5k_scale_min(j, s0, s1, s2, sc, mn);
    const float d1 = d * static_cast<float>(sc);
    const float m1 = dmin * static_cast<float>(mn);
    const uint8_t * ql = blk + 48 + (j >> 1) * 32;
    const BlockQ8_1 & xb = x[j];
    int32_t sumi = 0;
    // 16 values = 4 dwords of ql; bit j of each byte in hb is the 5th bit for sub-block j.
    static_for<4>([&](auto dc) {
        constexpr int d4 = decltype(dc)::value;
        const int l0 = 16 * half + 4 * d4;
        const uint32_t qb = rd32(ql + l0);
        const uint32_t hb = rd32(blk + 16 + l0);
        const uint32_t nib4 = hi_nib ? ((qb >> 4) & 0x0F0F0F0Fu) : (qb & 0x0F0F0F0Fu);
        const uint32_t hi4  = ((hb >> j) & 0x01010101u) << 4;
        sumi = dp4a_ss(static_cast<int32_t>(nib4 | hi4), xb.qs[4 * half + d4], sumi);
    });
    // Two lanes share sub-block j: each adds half of the min term.
    return sycl::fma(d1 * xb.d, static_cast<float>(sumi), -0.5f * m1 * xb.s);
}

// The 16 dequantized weights of one lane of a Q5_K block, for a float-activation GEMV.
inline void q5k_lane_weights(const uint8_t * blk, int lid, float * w16) {
    const uint32_t dd = rd32(blk);
    const uint32_t s0 = rd32(blk + 4), s1 = rd32(blk + 8), s2 = rd32(blk + 12);
    q5k_dequant16(blk, dd, s0, s1, s2, lid >> 1, lid & 1, w16);
}

// ---------------------------------------------------------------------------
// Token embedding of the draft: rows tokens[0..n) of the Q5_K embedding table, dequantized
// and rmsnorm'd with enorm.  The embedding table stays in its GGUF layout on the device.
// One work-group per token: 256 threads x 8 blocks x 16 values, each thread dequantizing its
// own 128 values, so the sum of squares is reduced inside the group.
// ---------------------------------------------------------------------------
inline void launch_mtp_emb_rmsnorm_q5_k(
        sycl::queue & q,
        const uint8_t * emb_table,
        const int32_t * d_tokens,
        const float * enorm_w,
        float * out,
        int32_t n_tokens) {
    // 2048 values = 8 blocks of 256; 256 threads, so 32 threads per block and 8 values each:
    // thread tid owns block tid/32, sub-block 2*(tid%32)/... -> 8 of the 32 values of one
    // sub-block.  Each thread dequantizes 8 values, so the sum of squares is exact.
    constexpr int WG = 256;
    constexpr int NB_ROW = D_MODEL / 256;   // 8
    static_assert(D_MODEL == NB_ROW * 256, "one block per 32 threads");
    const size_t n_wgs = static_cast<size_t>(n_tokens);
    q.submit([&](sycl::handler & h) {
        sycl::local_accessor<float, 1> slm(sycl::range<1>(WG / SG_SIZE), h);
        h.parallel_for(
            sycl::nd_range<1>(n_wgs * WG, WG),
            [=](sycl::nd_item<1> item) [[sycl::reqd_sub_group_size(SG_SIZE)]] {
                auto sg = item.get_sub_group();
                const int t     = static_cast<int>(item.get_group(0));
                const int tid   = static_cast<int>(item.get_local_id(0));
                const int sg_id = tid / SG_SIZE;
                const int lid   = tid % SG_SIZE;
                const int b     = tid >> 5;            // block 0..7
                const int j     = (tid & 31) >> 2;     // sub-block 0..7
                const int l     = (tid & 3) * 8;       // 8 values of it
                const uint8_t * blk = emb_table + static_cast<size_t>(d_tokens[t]) * (NB_ROW * Q5K_ROW_BYTES)
                                    + static_cast<size_t>(b) * Q5K_ROW_BYTES;
                const uint32_t dd = rd32(blk);
                const uint32_t s0 = rd32(blk + 4), s1 = rd32(blk + 8), s2 = rd32(blk + 12);
                int sc, mn;
                q5k_scale_min(j, s0, s1, s2, sc, mn);
                const float d1 = load_f16(dd, 0) * static_cast<float>(sc);
                const float m1 = load_f16(dd, 16) * static_cast<float>(mn);
                const uint8_t * ql = blk + 48 + (j >> 1) * 32;
                const uint32_t hm = q5k_hmask(j);
                float v[8];
                float sq = 0.0f;
                static_for<8>([&](auto ic) {
                    constexpr int i = decltype(ic)::value;
                    const uint32_t qb = ql[l + i];
                    const uint32_t hb = rd32(blk + 16 + 4 * ((l + i) >> 2));
                    const bool hi = ((hb >> (8 * ((l + i) & 3))) & hm) != 0u;
                    const float nib = (j & 1) ? static_cast<float>(qb >> 4) : static_cast<float>(qb & 0xFu);
                    v[i] = d1 * (nib + (hi ? 16.0f : 0.0f)) - m1;
                    sq = sycl::fma(v[i], v[i], sq);
                });
                sq = sycl::reduce_over_group(sg, sq, sycl::plus<float>());
                if (lid == 0) slm[sg_id] = sq;
                sycl::group_barrier(item.get_group());
                float tot = 0.0f;
                static_for<WG / SG_SIZE>([&](auto ic) { tot += slm[decltype(ic)::value]; });
                const float inv = sycl::rsqrt(tot * (1.0f / static_cast<float>(D_MODEL)) + RMS_EPS);
                const int off = b * 256 + j * 32 + l;
                float * dst = out + static_cast<size_t>(t) * D_MODEL + off;
                const float * w = enorm_w + off;
                static_for<8>([&](auto ic) {
                    constexpr int i = decltype(ic)::value;
                    dst[i] = (v[i] * inv) * w[i];
                });
            });
    });
}

// rmsnorm of one float row per token, in place.
inline void launch_mtp_rmsnorm_row(
        sycl::queue & q,
        float * x,               // [n_tokens][D_MODEL], in place
        const float * w,         // [D_MODEL]
        int32_t n_tokens) {
    constexpr int WG = 256;
    q.submit([&](sycl::handler & h) {
        sycl::local_accessor<float, 1> slm(sycl::range<1>(WG / SG_SIZE), h);
        h.parallel_for(
            sycl::nd_range<1>(static_cast<size_t>(n_tokens) * WG, WG),
            [=](sycl::nd_item<1> item) [[sycl::reqd_sub_group_size(SG_SIZE)]] {
                auto sg = item.get_sub_group();
                const int t     = static_cast<int>(item.get_group(0));
                const int tid   = static_cast<int>(item.get_local_id(0));
                const int sg_id = tid / SG_SIZE;
                const int lid   = tid % SG_SIZE;
                float * row = x + static_cast<size_t>(t) * D_MODEL;
                float sq = 0.0f;
                for (int i = tid; i < D_MODEL; i += WG) sq = sycl::fma(row[i], row[i], sq);
                sq = sycl::reduce_over_group(sg, sq, sycl::plus<float>());
                if (lid == 0) slm[sg_id] = sq;
                sycl::group_barrier(item.get_group());
                float tot = 0.0f;
                static_for<WG / SG_SIZE>([&](auto ic) { tot += slm[decltype(ic)::value]; });
                const float inv = sycl::rsqrt(tot * (1.0f / static_cast<float>(D_MODEL)) + RMS_EPS);
                for (int i = tid; i < D_MODEL; i += WG) row[i] = (row[i] * inv) * w[i];
            });
    });
}

inline void launch_mtp_prepare_eh_q8(
        sycl::queue & queue, const float * embeddings, const float * residuals,
        const float * embedding_norm, const float * hidden_norm, BlockQ8_1 * output, int tokens) {
    constexpr int threads = 256;
    constexpr int blocks = D_MODEL / 32;
    constexpr int groups = threads / SG_SIZE;
    static_assert(D_MODEL % threads == 0 && blocks % groups == 0);
    queue.submit([&](sycl::handler & handler) {
        sycl::local_accessor<float, 1> partial(groups, handler);
        handler.parallel_for(sycl::nd_range<1>(tokens * (HC_MULT + 1) * threads, threads),
            [=](sycl::nd_item<1> item) [[sycl::reqd_sub_group_size(SG_SIZE)]] {
                const int group = item.get_group(0);
                const int token = group / (HC_MULT + 1);
                const int stream = group % (HC_MULT + 1);
                const bool embedding = stream == HC_MULT;
                const int row = token * HC_MULT + (embedding ? 0 : stream);
                const int thread = item.get_local_id(0);
                const auto subgroup = item.get_sub_group();
                const int lane = thread % SG_SIZE;
                const int part = thread / SG_SIZE;
                const float * values = embedding ? embeddings + token * D_MODEL : residuals + row * D_MODEL;
                const float * norm = embedding ? embedding_norm : hidden_norm + stream * D_MODEL;
                BlockQ8_1 * out = output + (2 * row + int(!embedding)) * blocks;
                float square = 0.0f;
                static_for<D_MODEL / threads>([&](auto offset) {
                    const float value = values[thread + offset * threads];
                    square = sycl::fma(value, value, square);
                });
                square = sycl::reduce_over_group(subgroup, square, sycl::plus<float>());
                if (lane == 0) partial[part] = square;
                sycl::group_barrier(item.get_group());
                float sum = 0.0f;
                static_for<groups>([&](auto offset) { sum += partial[offset]; });
                const float inv = sycl::rsqrt(sum * (1.0f / D_MODEL) + RMS_EPS);
                static_for<blocks / groups>([&](auto offset) {
                    const int block = part + offset * groups;
                    const int column = block * 32 + lane * 2;
                    const auto value = *reinterpret_cast<const sycl::float2 *>(values + column);
                    const auto weight = *reinterpret_cast<const sycl::float2 *>(norm + column);
                    const float left = sycl::fma(value.x(), weight.x(), 0.0f) * inv;
                    const float right = sycl::fma(value.y(), weight.y(), 0.0f) * inv;
                    quantize_block_q8_1_sg16(subgroup, lane, left, right, out + block);
                });
            });
    });
}

// ---------------------------------------------------------------------------
// Batched eh_proj: Q5_K [D_MODEL][2*D_MODEL] . eh_q8[NROWS][2*D_MODEL/32]
// ---------------------------------------------------------------------------
template <int NROWS>
inline void launch_mtp_eh_proj_q5_k_q8_batch(
        sycl::queue & q,
        const uint8_t * w,        // [D_MODEL][16 * 176] Q5_K
        const BlockQ8_1 * x_q8,   // [NROWS][4096 / 32]
        float * y) {              // [NROWS][D_MODEL]
    constexpr int K      = 2 * D_MODEL;            // 4096
    constexpr int NB     = K / 256;                // 16 Q5_K blocks/row
    constexpr int XT     = K / 32;                 // 128 BlockQ8_1 per row
    constexpr size_t RB  = static_cast<size_t>(NB) * Q5K_ROW_BYTES;
    static_assert(NROWS == HC_MULT || NROWS == 2 * HC_MULT);
    constexpr int GS = 2;
    constexpr int RWG = 2;
    constexpr int groups = 1 + NROWS / 2;
    constexpr int WG = RWG * groups * SG_SIZE;
    const size_t n_wgs   = static_cast<size_t>((D_MODEL + RWG - 1) / RWG);

    q.submit([&](sycl::handler & h) {
        sycl::local_accessor<float, 1> slm(sycl::range<1>(RWG * groups * 2), h);
        h.parallel_for(
            sycl::nd_range<1>(n_wgs * WG, WG),
            [=](sycl::nd_item<1> item) [[sycl::reqd_sub_group_size(SG_SIZE)]] {
                auto sg = item.get_sub_group();
                const int lz       = static_cast<int>(item.get_local_id(0));
                const int lid      = lz & 15;
                const int sg_in_wg = lz >> 4;
                const int local_r  = sg_in_wg / groups;
                const int part     = sg_in_wg % groups;
                const int base     = local_r * groups * 2;
                const bool embedding = part == 0;
                const int first = embedding ? 0 : (part - 1) * 2;
                const int stride = embedding ? NROWS - HC_MULT : 1;
                const int row      = static_cast<int>(item.get_group(0)) * RWG + local_r;
                const int m        = lid >> 2;  // block within 4-block group
                const int ql       = lid & 3;   // 2 dwords (8 values) per sub-block

                float acc[2]{};
                if (row < D_MODEL) {
                    const uint8_t * row_w = w + static_cast<size_t>(row) * RB;
                    static_for<GS>([&](auto sc) {
                        constexpr int s = decltype(sc)::value;
                        const int blk_i = (embedding ? 0 : 8) + 4 * s + m;
                        const uint8_t * bp = row_w + static_cast<size_t>(blk_i) * Q5K_ROW_BYTES;
                        uint32_t v[fast::Dec2Q5_K::NLOAD];
                        fast::Dec2Q5_K::load(bp, ql, v);

                        const float d    = load_f16(v[10], 0);
                        const float dmin = load_f16(v[10], 16);
                        const uint32_t s0 = v[11], s1 = v[12], s2 = v[13];
                        const uint32_t qh0 = v[8], qh1 = v[9];
                        const BlockQ8_1 * xb_base = x_q8 + static_cast<size_t>(blk_i) * 8;

                        static_for<4>([&](auto ac) {
                            constexpr int a  = decltype(ac)::value;
                            constexpr int jl = 2 * a, jh = 2 * a + 1;
                            int scl, mnl, sch, mnh;
                            fast::k4_scale_min<jl>(s0, s1, s2, scl, mnl);
                            fast::k4_scale_min<jh>(s0, s1, s2, sch, mnh);
                            const uint32_t qs0 = v[2 * a], qs1 = v[2 * a + 1];
                            const uint32_t hb0 = (qh0 >> (2 * a)) & 0x01010101u;
                            const uint32_t hb1 = (qh0 >> (2 * a + 1)) & 0x01010101u;
                            const uint32_t hc0 = (qh1 >> (2 * a)) & 0x01010101u;
                            const uint32_t hc1 = (qh1 >> (2 * a + 1)) & 0x01010101u;
                            const int32_t qlo0 = static_cast<int32_t>((qs0 & 0x0F0F0F0Fu) | (hb0 << 4));
                            const int32_t qlo1 = static_cast<int32_t>((qs1 & 0x0F0F0F0Fu) | (hc0 << 4));
                            const int32_t qhi0 = static_cast<int32_t>(((qs0 >> 4) & 0x0F0F0F0Fu) | (hb1 << 4));
                            const int32_t qhi1 = static_cast<int32_t>(((qs1 >> 4) & 0x0F0F0F0Fu) | (hc1 << 4));
                            const float cl = d * static_cast<float>(scl);
                            const float ch = d * static_cast<float>(sch);
                            static_for<2>([&](auto tc) {
                                constexpr int t = decltype(tc)::value;
                                const BlockQ8_1 * xt = xb_base + (first + t * stride) * XT;
                                const sycl::uint2 xl = *reinterpret_cast<const sycl::uint2 *>(&xt[jl].qs[2 * ql]);
                                const sycl::uint2 xh = *reinterpret_cast<const sycl::uint2 *>(&xt[jh].qs[2 * ql]);
                                const int32_t il = dp4a_ss(qlo0, static_cast<int32_t>(xl.x()),
                                                           dp4a_ss(qlo1, static_cast<int32_t>(xl.y()), 0));
                                const int32_t ih = dp4a_ss(qhi0, static_cast<int32_t>(xh.x()),
                                                           dp4a_ss(qhi1, static_cast<int32_t>(xh.y()), 0));
                                acc[t] += (cl * xt[jl].d) * static_cast<float>(il)
                                        + (ch * xt[jh].d) * static_cast<float>(ih);
                            });
                        });
                        if (ql == 0) {
                            static_for<2>([&](auto tc) {
                                constexpr int t = decltype(tc)::value;
                                const BlockQ8_1 * xt = xb_base + (first + t * stride) * XT;
                                float mn_acc = 0.0f;
                                static_for<8>([&](auto jc) {
                                    constexpr int j = decltype(jc)::value;
                                    int sc_, mn_;
                                    fast::k4_scale_min<j>(s0, s1, s2, sc_, mn_);
                                    mn_acc += static_cast<float>(mn_) * xt[j].s;
                                });
                                acc[t] -= dmin * mn_acc;
                            });
                        }
                    });
                }

                static_for<2>([&](auto tc) {
                    constexpr int t = decltype(tc)::value;
                    const float tot = sycl::reduce_over_group(sg, acc[t], sycl::plus<float>());
                    if (lid == 0) slm[base + part * 2 + t] = tot;
                });
                sycl::group_barrier(item.get_group());
                if (embedding && lid < NROWS && row < D_MODEL) {
                    y[static_cast<size_t>(lid) * D_MODEL + row] = slm[base + lid / HC_MULT] + slm[base + 2 + lid];
                }
            });
    });
}

// ---------------------------------------------------------------------------
// eh_proj: Q5_K [2*D_MODEL][HC_DIM] . eh, one sub-group per output row, 32 blocks of the
// 4096-long row over the 16 lanes (2 blocks each, K split in two halves).
// ---------------------------------------------------------------------------
inline void launch_mtp_eh_proj_q5_k(
        sycl::queue & q,
        const uint8_t * w,
        int32_t n_in,
        const float * x,
        float * y,
        int32_t n_out) {
    // A row of n_in values is n_in/256 Q5_K blocks.  16 lanes cover one block (2 lanes per
    // sub-block, 16 values each), so a sub-group handles 16 blocks = 4096 values and a 2048-long
    // row takes 8 lanes' worth of blocks split over two sub-groups.  TPR sub-groups per row, each
    // taking n_in/256/TPR blocks, reduced in local memory.
    constexpr int WG = 256;
    constexpr int SGS = WG / SG_SIZE;              // 16 sub-groups per work-group
    const int32_t nb_row = n_in / 256;
    int32_t tpr = 1;
    if (nb_row < 16) {
        tpr = (16 / nb_row) > 0 ? (16 / nb_row) : 1;
        while (tpr > 1 && (nb_row % tpr != 0 || SGS % tpr != 0)) tpr >>= 1;
    }
    const int32_t blks_per_sg = nb_row / tpr;
    const int32_t rows_per_wg = SGS / tpr;
    const size_t n_wgs = static_cast<size_t>((n_out + rows_per_wg - 1) / rows_per_wg);
    q.submit([&](sycl::handler & h) {
        sycl::local_accessor<float, 1> slm(sycl::range<1>(SGS), h);
        h.parallel_for(
            sycl::nd_range<1>(n_wgs * WG, WG),
            [=](sycl::nd_item<1> item) [[sycl::reqd_sub_group_size(SG_SIZE)]] {
                auto sg = item.get_sub_group();
                const int tid   = static_cast<int>(item.get_local_id(0));
                const int sg_id = tid / SG_SIZE;
                const int lid   = tid % SG_SIZE;
                const int part  = sg_id % tpr;
                const int row   = static_cast<int>(item.get_group(0)) * rows_per_wg + sg_id / tpr;
                float acc = 0.0f;
                if (row < n_out) {
                    const uint8_t * rp = w + static_cast<size_t>(row) * (nb_row * Q5K_ROW_BYTES);
                    float w16[16];
                    // Lane lid covers the 16 values of block (part*blks_per_sg + lid): one lane
                    // per block when blks_per_sg == 16, otherwise the lane's blocks are strided.
                    for (int32_t b = 0; b < blks_per_sg; ++b) {
                        const int32_t blk_i = part * blks_per_sg + b;
                        // 16 lanes x 16 values = 256 values = one block: lane lid takes sub-block
                        // (lid >> 1), half (lid & 1).
                        q5k_lane_weights(rp + static_cast<size_t>(blk_i) * Q5K_ROW_BYTES, lid, w16);
                        const float * xb = x + static_cast<size_t>(blk_i) * 256 + (lid >> 1) * 32 + (lid & 1) * 16;
                        static_for<16>([&](auto ic) {
                            acc = sycl::fma(w16[decltype(ic)::value], xb[decltype(ic)::value], acc);
                        });
                    }
                }
                const float p = sycl::reduce_over_group(sg, acc, sycl::plus<float>());
                if (lid == 0) slm[sg_id] = p;
                sycl::group_barrier(item.get_group());
                if (part == 0 && lid == 0 && row < n_out) {
                    float tot = 0.0f;
                    for (int i = 0; i < tpr; ++i) tot += slm[sg_id + i];
                    y[row] = tot;
                }
            });
    });
}

// ---------------------------------------------------------------------------
// eh rows: eh[t][s] = { emb[t], rmsnorm(prev_res[t][s], hnorm[s]) }, 2 * D_MODEL floats
// per stream row.  One work-group per stream row; the emb copy is done by stream 0.
// ---------------------------------------------------------------------------
inline void launch_mtp_eh_input(
        sycl::queue & q,
        const float * emb,
        const float * prev_res,
        const float * hnorm_w,
        float * eh_out,
        int32_t n_tokens) {
    constexpr int WG = 256;
    const size_t n_wgs = static_cast<size_t>(n_tokens) * HC_MULT;
    q.submit([&](sycl::handler & h) {
        sycl::local_accessor<float, 1> slm(sycl::range<1>(WG / SG_SIZE), h);
        h.parallel_for(
            sycl::nd_range<1>(n_wgs * WG, WG),
            [=](sycl::nd_item<1> item) [[sycl::reqd_sub_group_size(SG_SIZE)]] {
                auto sg = item.get_sub_group();
                const int32_t g = static_cast<int32_t>(item.get_group(0));
                const int32_t t = g / HC_MULT;
                const int32_t s = g % HC_MULT;
                const int tid   = static_cast<int>(item.get_local_id(0));
                const int sg_id = tid / SG_SIZE;
                const int lid   = tid % SG_SIZE;
                const float * src = prev_res + static_cast<size_t>(g) * D_MODEL;
                const float * w   = hnorm_w + static_cast<size_t>(s) * D_MODEL;
                float * dst = eh_out + static_cast<size_t>(g) * (2 * D_MODEL) + D_MODEL;
                float sq = 0.0f;
                for (int i = tid; i < D_MODEL; i += WG) {
                    const float v = src[i];
                    sq = sycl::fma(v, v, sq);
                }
                sq = sycl::reduce_over_group(sg, sq, sycl::plus<float>());
                if (lid == 0) slm[sg_id] = sq;
                sycl::group_barrier(item.get_group());
                float tot = 0.0f;
                static_for<WG / SG_SIZE>([&](auto ic) { tot += slm[decltype(ic)::value]; });
                const float inv = sycl::rsqrt(tot * (1.0f / static_cast<float>(D_MODEL)) + RMS_EPS);
                for (int i = tid; i < D_MODEL; i += WG) dst[i] = (src[i] * inv) * w[i];
                // Every stream row carries the token embedding in its first half.
                {
                    const float * em = emb + static_cast<size_t>(t) * D_MODEL;
                    float * d0 = eh_out + static_cast<size_t>(g) * (2 * D_MODEL);
                    for (int i = tid; i < D_MODEL; i += WG) d0[i] = em[i];
                }
            });
    });
}

// ---------------------------------------------------------------------------
// hc down projection with Q5_K weights and float activations:
//   lo[row] = silu(W_down[row] . xn / HC_MULT) for row < HC_LOW_RANK,
//   inject_out[row - HC_LOW_RANK] = W_down[row] . xn / HC_MULT otherwise.
// One work-group per output row (256 threads = 16 sub-groups x 2 Q5_K blocks each),
// vectorized 32-bit weight + float4 activation loads (F32 activations, exact numerics).
// ---------------------------------------------------------------------------
inline void launch_mtp_hc_down_q5_k(
        sycl::queue & q,
        const uint8_t * w_down,
        int32_t down_rows,
        const float * xn,
        float * lo_silu,
        float * inject_out,
        bool has_inject) {
    constexpr int DOWN_WG = 256;
    constexpr int TPR = DOWN_WG / SG_SIZE;          // 16 sub-groups per row
    constexpr int NB_ROW = HC_DIM / 256;            // 32 Q5_K blocks per row
    constexpr int BLKS_PER_SG = NB_ROW / TPR;       // 2 blocks per sub-group
    q.submit([&](sycl::handler & h) {
        sycl::local_accessor<float, 1> slm(sycl::range<1>(TPR), h);
        h.parallel_for(
            sycl::nd_range<1>(static_cast<size_t>(down_rows) * DOWN_WG, DOWN_WG),
            [=](sycl::nd_item<1> item) [[sycl::reqd_sub_group_size(SG_SIZE)]] {
                auto sg = item.get_sub_group();
                const int32_t row = static_cast<int32_t>(item.get_group(0));
                const int tid   = static_cast<int>(item.get_local_id(0));
                const int sg_id = tid / SG_SIZE;
                const int lid   = tid % SG_SIZE;
                const int j     = lid >> 1;
                const int half  = lid & 1;
                const bool hi_nib = (j & 1) != 0;
                const uint8_t * rp = w_down + static_cast<size_t>(row) * (NB_ROW * Q5K_ROW_BYTES);
                float acc = 0.0f;
                static_for<BLKS_PER_SG>([&](auto bc) {
                    const int blk_i = sg_id * BLKS_PER_SG + decltype(bc)::value;
                    const uint8_t * blk = rp + static_cast<size_t>(blk_i) * Q5K_ROW_BYTES;
                    const uint32_t dd = rd32(blk);
                    const uint32_t s0 = rd32(blk + 4), s1 = rd32(blk + 8), s2 = rd32(blk + 12);
                    int sc, mn;
                    q5k_scale_min(j, s0, s1, s2, sc, mn);
                    const float d1 = load_f16(dd, 0) * static_cast<float>(sc);
                    const float m1 = load_f16(dd, 16) * static_cast<float>(mn);
                    const uint8_t * ql = blk + 48 + (j >> 1) * 32;
                    const float * xb = xn + static_cast<size_t>(blk_i) * 256 + j * 32 + half * 16;
                    float sum_q = 0.0f, sum_x = 0.0f;
                    static_for<4>([&](auto dc) {
                        constexpr int d4 = decltype(dc)::value;
                        const int l0 = 16 * half + 4 * d4;
                        const uint32_t qb = rd32(ql + l0);
                        const uint32_t hb = rd32(blk + 16 + l0);
                        const uint32_t nib4 = hi_nib ? ((qb >> 4) & 0x0F0F0F0Fu) : (qb & 0x0F0F0F0Fu);
                        const uint32_t hi4  = ((hb >> j) & 0x01010101u) << 4;
                        const uint32_t q4   = nib4 | hi4;
                        const sycl::float4 xv = *reinterpret_cast<const sycl::float4 *>(xb + 4 * d4);
                        sum_q = sycl::fma(static_cast<float>(q4 & 0xFFu), xv.x(), sum_q);
                        sum_q = sycl::fma(static_cast<float>((q4 >> 8) & 0xFFu), xv.y(), sum_q);
                        sum_q = sycl::fma(static_cast<float>((q4 >> 16) & 0xFFu), xv.z(), sum_q);
                        sum_q = sycl::fma(static_cast<float>((q4 >> 24) & 0xFFu), xv.w(), sum_q);
                        sum_x += (xv.x() + xv.y()) + (xv.z() + xv.w());
                    });
                    acc = sycl::fma(d1, sum_q, sycl::fma(-m1, sum_x, acc));
                });
                const float p = sycl::reduce_over_group(sg, acc, sycl::plus<float>());
                if (lid == 0) slm[sg_id] = p;
                sycl::group_barrier(item.get_group());
                if (tid == 0) {
                    float tot = 0.0f;
                    static_for<TPR>([&](auto ic) { tot += slm[decltype(ic)::value]; });
                    const float val = tot * (1.0f / static_cast<float>(HC_MULT));
                    if (row < HC_LOW_RANK) lo_silu[row] = silu_dev(val);
                    else if (has_inject && inject_out) inject_out[row - HC_LOW_RANK] = val;
                }
            });
    });
}

// ---------------------------------------------------------------------------
// combine + rmsnorm of the draft's hyper-connection: one work-group per stream
//   xn[s] = rmsnorm(res[s] + 2*sigmoid(inject[s]) * block_out) * norm_w[s]
// with block_out / inject optional (the first mix of the draft has neither).
// ---------------------------------------------------------------------------
inline void launch_mtp_hc_combine_rmsnorm(
        sycl::queue & q,
        float * res_hc,
        const float * block_out,
        const float * inject,
        const float * norm_w,
        float * xn_out) {
    constexpr int NORM_WG = 256;
    constexpr int VECS = D_MODEL / (4 * NORM_WG);   // 2 float4 per thread
    q.submit([&](sycl::handler & h) {
        sycl::local_accessor<float, 1> slm(sycl::range<1>(NORM_WG / SG_SIZE), h);
        h.parallel_for(
            sycl::nd_range<1>(static_cast<size_t>(HC_MULT) * NORM_WG, NORM_WG),
            [=](sycl::nd_item<1> item) [[sycl::reqd_sub_group_size(SG_SIZE)]] {
                auto sg = item.get_sub_group();
                const int s     = static_cast<int>(item.get_group(0));
                const int tid   = static_cast<int>(item.get_local_id(0));
                const int sg_id = tid / SG_SIZE;
                const int lid   = tid % SG_SIZE;
                float * rs      = res_hc + static_cast<size_t>(s) * D_MODEL;
                const float * nw = norm_w + static_cast<size_t>(s) * D_MODEL;
                float * xns     = xn_out + static_cast<size_t>(s) * D_MODEL;
                const int off = 4 * VECS * tid;
                sycl::float4 r[VECS], w[VECS], b[VECS];
                static_for<VECS>([&](auto ec) {
                    constexpr int e = decltype(ec)::value;
                    r[e] = *reinterpret_cast<const sycl::float4 *>(rs + off + 4 * e);
                    w[e] = *reinterpret_cast<const sycl::float4 *>(nw + off + 4 * e);
                    if (block_out) b[e] = *reinterpret_cast<const sycl::float4 *>(block_out + off + 4 * e);
                });
                const bool combine = block_out != nullptr && inject != nullptr;
                const float w_inj = combine ? 2.0f * sigmoid_dev(inject[s]) : 0.0f;
                float sq = 0.0f;
                static_for<VECS>([&](auto ec) {
                    constexpr int e = decltype(ec)::value;
                    static_for<4>([&](auto cc) {
                        constexpr int c = decltype(cc)::value;
                        float rv = r[e][c];
                        if (combine) {
                            rv = sycl::fma(w_inj, b[e][c], rv);
                            r[e][c] = rv;
                        }
                        sq = sycl::fma(rv, rv, sq);
                    });
                });
                sq = sycl::reduce_over_group(sg, sq, sycl::plus<float>());
                if (lid == 0) slm[sg_id] = sq;
                sycl::group_barrier(item.get_group());
                float tot = 0.0f;
                static_for<NORM_WG / SG_SIZE>([&](auto ic) { tot += slm[decltype(ic)::value]; });
                const float inv = sycl::rsqrt(tot * (1.0f / static_cast<float>(D_MODEL)) + RMS_EPS);
                static_for<VECS>([&](auto ec) {
                    constexpr int e = decltype(ec)::value;
                    if (combine) *reinterpret_cast<sycl::float4 *>(rs + off + 4 * e) = r[e];
                    sycl::float4 xnv;
                    static_for<4>([&](auto cc) { constexpr int c = decltype(cc)::value; xnv[c] = (r[e][c] * inv) * w[e][c]; });
                    *reinterpret_cast<sycl::float4 *>(xns + off + 4 * e) = xnv;
                });
            });
    });
}

// ---------------------------------------------------------------------------
// hc up projection + stream mix with Q5_K weights:
//   gate[s][d] = W_up[s*D_MODEL + d] . lo            (one 256-value block per row)
//   mixed[d]   = (1/HC_MULT) * sum_s xn[s][d] * sigmoid(gate[s][d])
// One sub-group per output d, lane m = stream.  A 256-value row is one Q5_K block and the 16
// lanes of a sub-group cover it exactly (q5k_lane_weights), so no reduction across lanes beyond
// the sub-group sum.
// ---------------------------------------------------------------------------
inline void launch_mtp_hc_up_mix_q5_k(
        sycl::queue & q,
        const uint8_t * w_up,
        const float * lo,
        const float * xn,
        float * mixed_out,
        BlockQ8_1 * mixed_q8_out = nullptr) {
    // A 256-value row is one Q5_K block = 8 sub-blocks of 32 values. The 16 lanes of a sub-group
    // split into 4 streams x 4 lanes: lane (m, qq) owns sub-blocks 2*qq and 2*qq+1 (64 values),
    // using vectorized 32-bit weight + float4 SLM loads and direct sub-group stream reduction.
    constexpr int MIX_WG = 512;
    constexpr int MIX_SGS = MIX_WG / SG_SIZE;   // 32
    constexpr size_t UP_ROW_BYTES = (HC_LOW_RANK / 256) * Q5K_ROW_BYTES;
    q.submit([&](sycl::handler & h) {
        sycl::local_accessor<float, 1> slm_lo(sycl::range<1>(HC_LOW_RANK), h);
        sycl::local_accessor<float, 1> slm_mix(sycl::range<1>(MIX_SGS), h);
        h.parallel_for(
            sycl::nd_range<1>(static_cast<size_t>(D_MODEL / MIX_SGS) * MIX_WG, MIX_WG),
            [=](sycl::nd_item<1> item) [[sycl::reqd_sub_group_size(SG_SIZE)]] {
                auto sg = item.get_sub_group();
                const int wg_id = static_cast<int>(item.get_group(0));
                const int tid   = static_cast<int>(item.get_local_id(0));
                const int sg_id = tid / SG_SIZE;
                const int lid   = tid % SG_SIZE;
                const int m     = lid >> 2;      // stream 0..3
                const int qq    = lid & 3;       // which 2 of the 8 sub-blocks
                const int32_t d = wg_id * MIX_SGS + sg_id;
                auto lo_s = slm_lo.template get_multi_ptr<sycl::access::decorated::no>().get();
                if (tid < HC_LOW_RANK) lo_s[tid] = lo[tid];
                sycl::group_barrier(item.get_group());

                const uint8_t * blk = w_up + static_cast<size_t>(m * D_MODEL + d) * UP_ROW_BYTES;
                const uint32_t dd = rd32(blk);
                const float dw = load_f16(dd, 0), dmin = load_f16(dd, 16);
                const uint32_t s0 = rd32(blk + 4), s1 = rd32(blk + 8), s2 = rd32(blk + 12);
                const int jb0 = 2 * qq;
                const int jb1 = jb0 + 1;
                int sc0, mn0, sc1, mn1;
                q5k_scale_min(jb0, s0, s1, s2, sc0, mn0);
                q5k_scale_min(jb1, s0, s1, s2, sc1, mn1);
                const float d0 = dw * static_cast<float>(sc0), m0 = dmin * static_cast<float>(mn0);
                const float d1 = dw * static_cast<float>(sc1), m1 = dmin * static_cast<float>(mn1);
                const uint8_t * ql = blk + 48 + qq * 32;
                float sq0 = 0.0f, sx0 = 0.0f, sq1 = 0.0f, sx1 = 0.0f;
                static_for<8>([&](auto dc) {
                    constexpr int d4 = decltype(dc)::value;
                    const uint32_t qb = rd32(ql + 4 * d4);
                    const uint32_t hb = rd32(blk + 16 + 4 * d4);
                    const uint32_t qlo = (qb & 0x0F0F0F0Fu) | (((hb >> jb0) & 0x01010101u) << 4);
                    const uint32_t qhi = ((qb >> 4) & 0x0F0F0F0Fu) | (((hb >> jb1) & 0x01010101u) << 4);
                    const sycl::float4 x0 = *reinterpret_cast<const sycl::float4 *>(lo_s + jb0 * 32 + 4 * d4);
                    const sycl::float4 x1 = *reinterpret_cast<const sycl::float4 *>(lo_s + jb1 * 32 + 4 * d4);
                    sq0 = sycl::fma(static_cast<float>(qlo & 0xFFu), x0.x(), sq0);
                    sq0 = sycl::fma(static_cast<float>((qlo >> 8) & 0xFFu), x0.y(), sq0);
                    sq0 = sycl::fma(static_cast<float>((qlo >> 16) & 0xFFu), x0.z(), sq0);
                    sq0 = sycl::fma(static_cast<float>((qlo >> 24) & 0xFFu), x0.w(), sq0);
                    sx0 += (x0.x() + x0.y()) + (x0.z() + x0.w());
                    sq1 = sycl::fma(static_cast<float>(qhi & 0xFFu), x1.x(), sq1);
                    sq1 = sycl::fma(static_cast<float>((qhi >> 8) & 0xFFu), x1.y(), sq1);
                    sq1 = sycl::fma(static_cast<float>((qhi >> 16) & 0xFFu), x1.z(), sq1);
                    sq1 = sycl::fma(static_cast<float>((qhi >> 24) & 0xFFu), x1.w(), sq1);
                    sx1 += (x1.x() + x1.y()) + (x1.z() + x1.w());
                });
                const float acc = sycl::fma(d0, sq0, -m0 * sx0) + sycl::fma(d1, sq1, -m1 * sx1);
                float a = acc + sycl::select_from_group(sg, acc, lid ^ 1);
                a += sycl::select_from_group(sg, a, lid ^ 2);
                const float contrib = (qq == 0) ? (xn[static_cast<size_t>(m) * D_MODEL + d] * sigmoid_dev(a)) : 0.0f;
                const float mv = sycl::reduce_over_group(sg, contrib, sycl::plus<float>()) *
                                 (1.0f / static_cast<float>(HC_MULT));
                if (lid == 0) {
                    mixed_out[d] = mv;
                    slm_mix[sg_id] = mv;
                }
                if (mixed_q8_out) {
                    sycl::group_barrier(item.get_group());
                    if (sg_id == 0) {
                        quantize_block_q8_1_sg16(sg, lid, slm_mix[lid * 2], slm_mix[lid * 2 + 1], mixed_q8_out + wg_id);
                    }
                }
            });
    });
}

// ---------------------------------------------------------------------------
// The MoE of the draft: shared expert + the cached experts, all Q5_K.
// Same grid and output layout as gpu::launch_shexp_and_moe_hit_gate_up_q8_t1 /
// _down_q8_t1 so that launch_moe_router_top8_strata_t1's DeviceHitPlan can be reused.
// ---------------------------------------------------------------------------
inline void launch_mtp_shexp_hit_gate_up_q5_k(
        sycl::queue & q,
        const uint8_t * shexp_gate_w,
        const uint8_t * shexp_up_w,
        const DeviceHitPlan * plan,
        const BlockQ8_1 * x_q8,
        BlockQ8_1 * shexp_hid_q8_out,
        BlockQ8_1 * hit_hid_q8_out) {
    // One sub-group per output row of one expert: 512 hidden rows -> 512 sub-groups, i.e. 16
    // work-groups of 512 threads per expert.  A 2048-long Q5_K row is 8 blocks; the 16 lanes of a
    // sub-group cover one block (16 values each), so each lane walks the 8 blocks at its own
    // (sub-block, half) position.
    constexpr int WG = 512;
    constexpr int SGS = WG / SG_SIZE;                          // 32
    constexpr int WGS_PER_EXP = D_FF_EXP / SGS;                // 16
    constexpr int WGS_PER_TOKEN = (1 + N_EXPERTS_USED) * WGS_PER_EXP;
    constexpr int NB_ROW = D_MODEL / 256;                      // 8
    constexpr size_t ROW_BYTES = NB_ROW * Q5K_ROW_BYTES;
    q.submit([&](sycl::handler & h) {
        sycl::local_accessor<BlockQ8_1, 1> slm_x(sycl::range<1>(D_MODEL / 32), h);
        sycl::local_accessor<float, 1>     slm_hid(sycl::range<1>(SGS), h);
        h.parallel_for(
            sycl::nd_range<1>(static_cast<size_t>(WGS_PER_TOKEN) * WG, WG),
            [=](sycl::nd_item<1> item) [[sycl::reqd_sub_group_size(SG_SIZE)]] {
                auto sg = item.get_sub_group();
                const int wg_id  = static_cast<int>(item.get_group(0));
                const int wg_grp = wg_id / WGS_PER_EXP;        // 0 = shexp, 1..8 = hit k
                if (wg_grp > 0 && (wg_grp - 1) >= plan->hit_count) return;
                const int wg_blk = wg_id % WGS_PER_EXP;
                const int tid    = static_cast<int>(item.get_local_id(0));
                const int sg_id  = tid / SG_SIZE;
                const int lid    = static_cast<int>(sg.get_local_id()[0]);
                auto slm_x_ptr   = slm_x.template get_multi_ptr<sycl::access::decorated::no>().get();
                if (tid < (D_MODEL / 32)) slm_x_ptr[tid] = x_q8[tid];
                sycl::group_barrier(item.get_group());

                const int32_t r  = wg_blk * SGS + sg_id;
                const size_t off = static_cast<size_t>(r) * ROW_BYTES;
                float g = 0.0f, u = 0.0f;
                static_for<NB_ROW>([&](auto bc) {
                    constexpr int b = decltype(bc)::value;
                    const size_t boff = off + static_cast<size_t>(b) * Q5K_ROW_BYTES;
                    const BlockQ8_1 * xb = slm_x_ptr + static_cast<size_t>(b) * 8;
                    if (wg_grp == 0) {
                        g = sycl::fma(1.0f, q5k_block_q8(shexp_gate_w + boff, xb, lid), g);
                        u = sycl::fma(1.0f, q5k_block_q8(shexp_up_w + boff,   xb, lid), u);
                    } else {
                        const int k = wg_grp - 1;
                        g = sycl::fma(1.0f, q5k_block_q8(plan->gate_ptrs[k] + boff, xb, lid), g);
                        u = sycl::fma(1.0f, q5k_block_q8(plan->up_ptrs[k] + boff,   xb, lid), u);
                    }
                });
                const float rg = sycl::reduce_over_group(sg, g, sycl::plus<float>());
                const float ru = sycl::reduce_over_group(sg, u, sycl::plus<float>());
                if (lid == 0) slm_hid[sg_id] = silu_dev(rg) * ru;
                sycl::group_barrier(item.get_group());
                if (sg_id == 0) {
                    BlockQ8_1 * dst_blk = (wg_grp == 0)
                        ? (shexp_hid_q8_out + wg_blk)
                        : (hit_hid_q8_out + (wg_grp - 1) * WGS_PER_EXP + wg_blk);
                    quantize_block_q8_1_sg16(sg, lid, slm_hid[lid * 2], slm_hid[lid * 2 + 1], dst_blk);
                }
            });
    });
}

// The matching down projection: one sub-group per pair of output rows, K split in two.
// hidden (512 values = 2 Q5_K blocks) against the 2048-long down rows, weighted and summed
// over the cached experts, plus the shared expert scaled by sigmoid(gate_logit).
inline void launch_mtp_shexp_hit_down_q5_k(
        sycl::queue & q,
        const uint8_t * shexp_down_w,
        const BlockQ8_1 * shexp_hid_q8,
        const float * gate_logit_ptr,
        const DeviceHitPlan * plan,
        const BlockQ8_1 * hit_hid_q8,
        float * block_out) {
    constexpr int SPLIT_K = 2;
    constexpr int PAIRS_PER_WG = SGS_PER_WG / SPLIT_K;         // 4 pairs -> 8 rows / WG
    constexpr int BLKS_PER_EXP = D_FF_EXP / 32;                 // 16
    constexpr int NB_HID = D_FF_EXP / 256;                      // 2 blocks of 256 values
    constexpr size_t DOWN_ROW_BYTES = NB_HID * Q5K_ROW_BYTES;
    const size_t n_wgs = static_cast<size_t>(D_MODEL / (PAIRS_PER_WG * 2));
    q.submit([&](sycl::handler & h) {
        sycl::local_accessor<float, 1> slm(sycl::range<1>(PAIRS_PER_WG * 2 * SPLIT_K), h);
        h.parallel_for(
            sycl::nd_range<1>(n_wgs * WG_SIZE, WG_SIZE),
            [=](sycl::nd_item<1> item) [[sycl::reqd_sub_group_size(SG_SIZE)]] {
                auto sg = item.get_sub_group();
                const int sg_in_wg = static_cast<int>(item.get_local_id(0)) / SG_SIZE;
                const int lid      = static_cast<int>(sg.get_local_id()[0]);
                const int wg_id    = static_cast<int>(item.get_group(0));
                const int local_p  = sg_in_wg / SPLIT_K;
                const int k_split  = sg_in_wg & 1;
                const int32_t r0   = wg_id * (PAIRS_PER_WG * 2) + local_p * 2;

                // A 512-value hidden vector is 2 Q5_K blocks; the two K halves take one block each.
                const BlockQ8_1 * hx_sh = shexp_hid_q8 + static_cast<size_t>(k_split) * 8;
                float sa0 = q5k_block_q8(shexp_down_w + static_cast<size_t>(r0) * DOWN_ROW_BYTES
                                             + static_cast<size_t>(k_split) * Q5K_ROW_BYTES, hx_sh, lid);
                float sa1 = q5k_block_q8(shexp_down_w + static_cast<size_t>(r0 + 1) * DOWN_ROW_BYTES
                                             + static_cast<size_t>(k_split) * Q5K_ROW_BYTES, hx_sh, lid);
                const float sg_w = sigmoid_dev(gate_logit_ptr[0]);
                float tot0 = sg_w * sa0;
                float tot1 = sg_w * sa1;

                const int hit_cnt = plan->hit_count;
                for (int k = 0; k < hit_cnt; ++k) {
                    const uint8_t * dp = plan->down_ptrs[k] + static_cast<size_t>(r0) * DOWN_ROW_BYTES
                                       + static_cast<size_t>(k_split) * Q5K_ROW_BYTES;
                    const BlockQ8_1 * hx = hit_hid_q8 + (static_cast<size_t>(k) * BLKS_PER_EXP)
                                         + static_cast<size_t>(k_split) * 8;
                    const float ea0 = q5k_block_q8(dp, hx, lid);
                    const float ea1 = q5k_block_q8(dp + DOWN_ROW_BYTES, hx, lid);
                    const float wk = plan->weights[k];
                    tot0 = sycl::fma(wk, ea0, tot0);
                    tot1 = sycl::fma(wk, ea1, tot1);
                }

                const float s0 = sycl::reduce_over_group(sg, tot0, sycl::plus<float>());
                const float s1 = sycl::reduce_over_group(sg, tot1, sycl::plus<float>());
                if (lid == 0) {
                    slm[(local_p * 2 + 0) * SPLIT_K + k_split] = s0;
                    slm[(local_p * 2 + 1) * SPLIT_K + k_split] = s1;
                }
                sycl::group_barrier(item.get_group());
                if (k_split == 0 && lid == 0) {
                    const float y0 = slm[(local_p * 2 + 0) * SPLIT_K + 0] + slm[(local_p * 2 + 0) * SPLIT_K + 1];
                    const float y1 = slm[(local_p * 2 + 1) * SPLIT_K + 0] + slm[(local_p * 2 + 1) * SPLIT_K + 1];
                    *reinterpret_cast<sycl::float2 *>(block_out + r0) = sycl::float2(y0, y1);
                }
            });
    });
}

} // namespace qwen4::gpu::mtp
