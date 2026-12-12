#pragma once
// GPU sparse selection + sparse flash-decoding attention for the Qwen4 QSA layers.
//
// The decode and verify graphs read the current positions and selection counts from device
// memory so the same recorded kernels can replay at every step:
//
//   launch_qsa_indexer_score_t1  : block scores for the nv = (pos+1)/4 complete indexer blocks
//                                  (relu-sum over the IDX_HEADS indexer heads, scale 1/sqrt(128)).
//   launch_qsa_select_blocks_t1  : top-IDX_TOP_BLOCKS blocks by score, lower block id first on
//                                  equal scores, written out ascending; then the position list
//                                  (4 positions per selected block + the tail positions) and
//                                  n_sel. nv <= IDX_TOP_BLOCKS gives the identity list 0..pos.

#include "gpu_kernels.hpp"

#include <sycl/sycl.hpp>

#include <cstdint>

namespace qwen4::gpu {

// Splits per KV head of the sparse (and of the dense) decode attention. 16 work-groups per KV
// head = 32 work-groups left 26 of the 28 Xe cores idle at 2051 positions; 64 splits per KV
// head = 128 work-groups is the same flash-decoding structure with a much shorter per-group
// loop and a merge that still only reads 64 x 256 floats per query head.
inline constexpr int QSA_SPARSE_SPLITS = QSA_SPLITS_MAX;

// Position list capacity: 4 positions per selected block + up to 3 tail positions.
inline constexpr int QSA_SEL_MAX = IDX_TOP_K + IDX_KPOOL;

inline constexpr int QSA_HCACHE_WAYS = 8;

// Hybrid KV row source for sparse decode/verify attention up to 256K:
//   - current step token(s): read directly from VRAM cur_k{0,1}/cur_v{0,1} (no USM-host write!)
//   - pos < stage_rows:      read from fast VRAM stage (d_qsa_k_stage / d_qsa_v_stage)
//   - pos >= stage_rows:     read from lazy-allocated 4 MiB pinned USM-host pages via k_pages/v_pages
struct QsaKvSource {
    const uint16_t * k_stage = nullptr;
    const uint16_t * v_stage = nullptr;
    int32_t stage_rows = 0x7fffffff;
    const uint16_t * const * k_pages = nullptr;
    const uint16_t * const * v_pages = nullptr;
    int32_t cur_n = 0;
    const int32_t * cur_pos_dev = nullptr;
    const uint16_t * cur_k0 = nullptr;
    const uint16_t * cur_v0 = nullptr;
    const uint16_t * cur_k1 = nullptr;
    const uint16_t * cur_v1 = nullptr;
    const uint16_t * cache_k = nullptr;
    const uint16_t * cache_v = nullptr;
    const int32_t * cache_tags = nullptr;
    int32_t cache_blocks = 0;

    inline int32_t find_cached_way(int32_t set, int32_t block) const {
        static_assert(QSA_HCACHE_WAYS == 8);
        const auto * tags = reinterpret_cast<const sycl::int4 *>(cache_tags) + 2 * set;
        const sycl::int4 lo = tags[0];
        if (lo.x() == block) return 0;
        if (lo.y() == block) return 1;
        if (lo.z() == block) return 2;
        if (lo.w() == block) return 3;
        const sycl::int4 hi = tags[1];
        return hi.x() == block ? 4 : hi.y() == block ? 5 : hi.z() == block ? 6 : hi.w() == block ? 7 : -1;
    }

    struct Row {
        const uint16_t * key;
        const uint16_t * value;
    };

    template <bool Cached>
    inline Row row(int32_t pos, int32_t head) const {
        const size_t base = static_cast<size_t>(head) * HEAD_DIM;
        if (cur_n >= 1 && pos == cur_pos_dev[0]) return {cur_k0 + base, cur_v0 + base};
        if (cur_n >= 2 && pos == cur_pos_dev[1]) return {cur_k1 + base, cur_v1 + base};
        if (pos < stage_rows) {
            const size_t offset = static_cast<size_t>(pos) * N_KV_HEADS * HEAD_DIM + base;
            return {k_stage + offset, v_stage + offset};
        }
        if constexpr (Cached) {
            const int32_t block = pos / IDX_KPOOL;
            const int32_t set = block & (cache_blocks / QSA_HCACHE_WAYS - 1);
            const int32_t way = find_cached_way(set, block);
            if (way >= 0) {
                const int32_t slot = set * QSA_HCACHE_WAYS + way;
                const size_t offset = (static_cast<size_t>(slot) * IDX_KPOOL + pos % IDX_KPOOL) *
                                      N_KV_HEADS * HEAD_DIM + base;
                return {cache_k + offset, cache_v + offset};
            }
        }
        const int32_t page = pos / KV_PAGE_TOKENS;
        const size_t offset = static_cast<size_t>(pos % KV_PAGE_TOKENS) * N_KV_HEADS * HEAD_DIM + base;
        return {k_pages[page] + offset, v_pages[page] + offset};
    }
};

// ---------------------------------------------------------------------------
// (a) Indexer scores for one token (grid-strided, scales cleanly to 256K).
// ---------------------------------------------------------------------------
inline void launch_qsa_indexer_score_t1(
        sycl::queue & q,
        const float * idx_q,       // [IDX_HEADS][IDX_DIM]
        const uint16_t * pooled_k, // [max_blocks][IDX_DIM] fp16
        float * scores_out,        // [max_blocks]
        int32_t max_nv,            // upper bound of nv = (pos+1)/4
        int32_t pos_scalar,
        const int32_t * pos_dev) {
    if (max_nv <= 0) return;
    const float idx_scale = 1.0f / sycl::sqrt(static_cast<float>(IDX_DIM));
    const size_t n_wgs = std::min<size_t>(1024, static_cast<size_t>((max_nv + SGS_PER_WG - 1) / SGS_PER_WG));
    const int32_t total_sgs = static_cast<int32_t>(n_wgs) * SGS_PER_WG;
    q.parallel_for(
        sycl::nd_range<1>(n_wgs * WG_SIZE, WG_SIZE),
        [=](sycl::nd_item<1> item) [[sycl::reqd_sub_group_size(SG_SIZE)]] {
            auto sg = item.get_sub_group();
            const int32_t sg_g = static_cast<int32_t>(item.get_global_id(0)) / SG_SIZE;
            const int32_t pos = pos_dev ? pos_dev[0] : pos_scalar;
            const int32_t nv  = (pos + 1) / IDX_KPOOL;
            if (sg_g >= nv) return;
            const int lid = static_cast<int>(sg.get_local_id()[0]);

            float q0[8], q1[8], q2[8], q3[8];
            #pragma unroll
            for (int c = 0; c < 8; ++c) {
                const int d = c * SG_SIZE + lid;
                q0[c] = idx_q[0 * IDX_DIM + d];
                q1[c] = idx_q[1 * IDX_DIM + d];
                q2[c] = idx_q[2 * IDX_DIM + d];
                q3[c] = idx_q[3 * IDX_DIM + d];
            }

            for (int32_t b = sg_g; b < nv; b += total_sgs) {
                const uint16_t * pk = pooled_k + static_cast<size_t>(b) * IDX_DIM;
                float qk0 = 0.0f, qk1 = 0.0f, qk2 = 0.0f, qk3 = 0.0f;
                #pragma unroll
                for (int c = 0; c < 8; ++c) {
                    const float kv = static_cast<float>(sycl::bit_cast<sycl::half>(pk[c * SG_SIZE + lid]));
                    qk0 = sycl::fma(q0[c], kv, qk0);
                    qk1 = sycl::fma(q1[c], kv, qk1);
                    qk2 = sycl::fma(q2[c], kv, qk2);
                    qk3 = sycl::fma(q3[c], kv, qk3);
                }
                const float s0 = sycl::fmax(sycl::reduce_over_group(sg, qk0, sycl::plus<float>()), 0.0f);
                const float s1 = sycl::fmax(sycl::reduce_over_group(sg, qk1, sycl::plus<float>()), 0.0f);
                const float s2 = sycl::fmax(sycl::reduce_over_group(sg, qk2, sycl::plus<float>()), 0.0f);
                const float s3 = sycl::fmax(sycl::reduce_over_group(sg, qk3, sycl::plus<float>()), 0.0f);
                if (lid == 0) scores_out[b] = (s0 + s1 + s2 + s3) * idx_scale;
            }
        });
}

// Two-token batched indexer scores: loads each pooled_k[b] row ONCE for both verification tokens.
inline void launch_qsa_indexer_score_t2(
        sycl::queue & q,
        const float * idx_q,       // [2][IDX_HEADS][IDX_DIM]
        const uint16_t * pooled_k, // [max_blocks][IDX_DIM] fp16
        float * scores_out,        // [2][score_stride]
        int32_t score_stride,
        int32_t max_nv,
        const int32_t * pos_dev) { // [2]
    if (max_nv <= 0) return;
    const float idx_scale = 1.0f / sycl::sqrt(static_cast<float>(IDX_DIM));
    const size_t n_wgs = std::min<size_t>(1024, static_cast<size_t>((max_nv + SGS_PER_WG - 1) / SGS_PER_WG));
    const int32_t total_sgs = static_cast<int32_t>(n_wgs) * SGS_PER_WG;
    q.parallel_for(
        sycl::nd_range<1>(n_wgs * WG_SIZE, WG_SIZE),
        [=](sycl::nd_item<1> item) [[sycl::reqd_sub_group_size(SG_SIZE)]] {
            auto sg = item.get_sub_group();
            const int32_t sg_g = static_cast<int32_t>(item.get_global_id(0)) / SG_SIZE;
            const int32_t nv0 = (pos_dev[0] + 1) / IDX_KPOOL;
            const int32_t nv1 = (pos_dev[1] + 1) / IDX_KPOOL;
            if (sg_g >= nv1) return;
            const int lid = static_cast<int>(sg.get_local_id()[0]);
            const float * iq0 = idx_q;
            const float * iq1 = idx_q + static_cast<size_t>(IDX_HEADS) * IDX_DIM;
            float * sc0 = scores_out;
            float * sc1 = scores_out + score_stride;

            for (int32_t b = sg_g; b < nv1; b += total_sgs) {
                const uint16_t * pk = pooled_k + static_cast<size_t>(b) * IDX_DIM;
                float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
                float b0 = 0.0f, b1 = 0.0f, b2 = 0.0f, b3 = 0.0f;
                #pragma unroll
                for (int c = 0; c < 8; ++c) {
                    const int d = c * SG_SIZE + lid;
                    const float kv = static_cast<float>(sycl::bit_cast<sycl::half>(pk[d]));
                    a0 = sycl::fma(iq0[0 * IDX_DIM + d], kv, a0);
                    a1 = sycl::fma(iq0[1 * IDX_DIM + d], kv, a1);
                    a2 = sycl::fma(iq0[2 * IDX_DIM + d], kv, a2);
                    a3 = sycl::fma(iq0[3 * IDX_DIM + d], kv, a3);
                    b0 = sycl::fma(iq1[0 * IDX_DIM + d], kv, b0);
                    b1 = sycl::fma(iq1[1 * IDX_DIM + d], kv, b1);
                    b2 = sycl::fma(iq1[2 * IDX_DIM + d], kv, b2);
                    b3 = sycl::fma(iq1[3 * IDX_DIM + d], kv, b3);
                }
                if (b < nv0) {
                    const float s0 = sycl::fmax(sycl::reduce_over_group(sg, a0, sycl::plus<float>()), 0.0f);
                    const float s1 = sycl::fmax(sycl::reduce_over_group(sg, a1, sycl::plus<float>()), 0.0f);
                    const float s2 = sycl::fmax(sycl::reduce_over_group(sg, a2, sycl::plus<float>()), 0.0f);
                    const float s3 = sycl::fmax(sycl::reduce_over_group(sg, a3, sycl::plus<float>()), 0.0f);
                    if (lid == 0) sc0[b] = (s0 + s1 + s2 + s3) * idx_scale;
                }
                {
                    const float s0 = sycl::fmax(sycl::reduce_over_group(sg, b0, sycl::plus<float>()), 0.0f);
                    const float s1 = sycl::fmax(sycl::reduce_over_group(sg, b1, sycl::plus<float>()), 0.0f);
                    const float s2 = sycl::fmax(sycl::reduce_over_group(sg, b2, sycl::plus<float>()), 0.0f);
                    const float s3 = sycl::fmax(sycl::reduce_over_group(sg, b3, sycl::plus<float>()), 0.0f);
                    if (lid == 0) sc1[b] = (s0 + s1 + s2 + s3) * idx_scale;
                }
            }
        });
}

inline uint32_t qsa_score_key(float x) {
    // Monotone map float -> uint32 (works for negative scores as well; the scores of the
    // model are >= 0 because of the relu, but the unit test feeds arbitrary values).
    // -0.0f must map to the same key as +0.0f: the host comparator treats them as a tie
    // (score_a != score_b is false), so the kernel has to rank them by block id as well.
    uint32_t b = sycl::bit_cast<uint32_t>(x);
    if ((b & 0x7FFFFFFFu) == 0u) b = 0u;
    return (b & 0x80000000u) ? ~b : (b | 0x80000000u);
}

// ---------------------------------------------------------------------------
// (b) + (c) Radix top-512 block selection and position list.
// ---------------------------------------------------------------------------
// Each token gets one work-group. It finds the score cutoff with up to four 8-bit histograms,
// ranks ties by ascending block id, and emits the same ascending positions as the CPU
// selector. With at most 512 complete blocks it emits every causal position.
template <int NT = 1>
inline void launch_qsa_select_blocks_radix(
        sycl::queue & q,
        const float * scores,   // [NT][score_stride]
        int32_t score_stride,
        int32_t * sel_blocks,   // [NT][IDX_TOP_BLOCKS]
        int32_t * sel_pos,      // [NT][QSA_SEL_MAX]
        int32_t * n_sel_out,    // [NT]
        int32_t pos_scalar,
        const int32_t * pos_dev, int32_t token_count = NT) {
    constexpr int TOP     = IDX_TOP_BLOCKS; // 512
    constexpr int SEL_WG = 1024;
    constexpr int STRIPES = 16;
    constexpr int SCAN_SIZE = SG_SIZE * SG_SIZE;
    constexpr int MAX_MASKS = DEFAULT_MAX_CTX / IDX_KPOOL / SG_SIZE;
    constexpr uint32_t TIE_BIT = 1u << SG_SIZE;
    static_assert(SCAN_SIZE == 256 && MAX_MASKS >= 256 * STRIPES);
    constexpr int SMALL_BUCKET = 32;
    struct Bucket {
        uint32_t prefix;
        uint32_t rank;
        uint32_t count;
        uint32_t gathered;
    };
    using LocalCounter = sycl::atomic_ref<uint32_t, sycl::memory_order::relaxed,
                                          sycl::memory_scope::work_group,
                                          sycl::access::address_space::local_space>;
    q.submit([&](sycl::handler & h) {
        sycl::local_accessor<uint32_t, 1> slm_hist(sycl::range<1>(MAX_MASKS), h);
        sycl::local_accessor<uint32_t, 1> subtotals(sycl::range<1>(SG_SIZE), h);
        sycl::local_accessor<Bucket, 1> slm_bucket(sycl::range<1>(1), h);
        h.parallel_for(
            sycl::nd_range<1>(static_cast<size_t>(NT ? NT : token_count) * SEL_WG, SEL_WG),
            [=](sycl::nd_item<1> item) [[sycl::reqd_sub_group_size(SG_SIZE)]] {
                auto grp = item.get_group();
                const int32_t tok = static_cast<int32_t>(item.get_group(0));
                const int32_t pos = pos_dev ? pos_dev[tok] : pos_scalar + (NT ? 0 : tok);
                const int32_t nv  = (pos + 1) / IDX_KPOOL;
                const int32_t n_tail = (pos + 1) % IDX_KPOOL;
                const int tid   = static_cast<int>(item.get_local_id(0));

                const float * sc  = scores + static_cast<size_t>(tok) * score_stride;
                int32_t * sb_out  = sel_blocks + static_cast<size_t>(tok) * TOP;
                int32_t * sp_out  = sel_pos + static_cast<size_t>(tok) * QSA_SEL_MAX;
                int32_t * ns_out  = n_sel_out + tok;

                if (nv <= TOP) {
                    for (int32_t i = tid; i < pos + 1; i += SEL_WG) sp_out[i] = i;
                    if (tid == 0) ns_out[0] = pos + 1;
                    return;
                }

                uint32_t * hist  = slm_hist.template get_multi_ptr<sycl::access::decorated::no>().get();
                auto & bucket = slm_bucket[0];
                auto subgroup = item.get_sub_group();
                const int lane = subgroup.get_local_linear_id();
                auto scan256 = [&](uint32_t count) {
                    const uint32_t local = sycl::exclusive_scan_over_group(subgroup, count, sycl::plus<uint32_t>());
                    if (tid < SCAN_SIZE && lane == SG_SIZE - 1) subtotals[tid / SG_SIZE] = local + count;
                    sycl::group_barrier(grp);
                    if (tid >= SCAN_SIZE) return 0u;
                    const uint32_t prior = sycl::exclusive_scan_over_group(subgroup, subtotals[lane], sycl::plus<uint32_t>());
                    return local + sycl::select_from_group(subgroup, prior, tid / SG_SIZE);
                };
                uint32_t prefix = 0, mask = 0, rank = TOP;
                for (int shift = 24; shift >= 0; shift -= 8) {
                    for (int index = tid; index < 256 * STRIPES; index += SEL_WG) hist[index] = 0;
                    sycl::group_barrier(grp);
                    for (int32_t b = tid; b < nv; b += SEL_WG) {
                        const uint32_t key = qsa_score_key(sc[b]);
                        if ((key & mask) == prefix) {
                            LocalCounter(hist[((key >> shift) & 255) * STRIPES + tid % STRIPES]).fetch_add(1);
                        }
                    }
                    sycl::group_barrier(grp);
                    const int bin = 255 - tid;
                    uint32_t count = 0;
                    if (bin >= 0) {
                        #pragma unroll
                        for (int stripe = 0; stripe < STRIPES; ++stripe) count += hist[bin * STRIPES + stripe];
                    }
                    const uint32_t above = scan256(count);
                    if (above < rank && rank <= above + count) {
                        bucket.prefix = prefix | (static_cast<uint32_t>(bin) << shift);
                        bucket.rank = rank - above;
                        bucket.count = count;
                        bucket.gathered = 0;
                    }
                    sycl::group_barrier(grp);
                    prefix = bucket.prefix;
                    rank = bucket.rank;
                    const uint32_t bucket_size = bucket.count;
                    mask |= 0xFFu << shift;
                    if (shift > 0 && bucket_size <= SMALL_BUCKET) {
                        // Resolve the remaining bits exactly in local memory. This saves
                        // rescanning the entire context once a radix bucket is small.
                        for (int32_t b = tid; b < nv; b += SEL_WG) {
                            const uint32_t key = qsa_score_key(sc[b]);
                            if ((key & mask) == prefix) {
                                const uint32_t slot = LocalCounter(bucket.gathered).fetch_add(1);
                                hist[slot] = key;
                            }
                        }
                        sycl::group_barrier(grp);
                        if (static_cast<uint32_t>(tid) < bucket_size) {
                            const uint32_t key = hist[tid];
                            uint32_t greater = 0, earlier_equal = 0;
                            for (uint32_t j = 0; j < bucket_size; ++j) {
                                greater += hist[j] > key;
                                earlier_equal += hist[j] == key && j < static_cast<uint32_t>(tid);
                            }
                            if (greater + earlier_equal + 1 == rank) {
                                bucket.prefix = key;
                                bucket.rank = rank - greater;
                            }
                        }
                        sycl::group_barrier(grp);
                        prefix = bucket.prefix;
                        rank = bucket.rank;
                        break;
                    }
                }

                // rank now counts the positions tied at the cutoff that must be emitted.
                const uint32_t cutoff = prefix;
                const int mask_count = (nv + SG_SIZE - 1) / SG_SIZE;
                for (int index = tid / SG_SIZE; index < mask_count; index += SEL_WG / SG_SIZE) {
                    const int block = index * SG_SIZE + lane;
                    const uint32_t key = block < nv ? qsa_score_key(sc[block]) : 0;
                    const uint32_t bits = block >= nv ? 0u : key > cutoff ? 1u : key == cutoff ? TIE_BIT : 0u;
                    const uint32_t packed = sycl::reduce_over_group(subgroup, bits << lane, sycl::bit_or<uint32_t>());
                    if (lane == 0) hist[index] = packed;
                }
                sycl::group_barrier(grp);
                const int32_t chunk = (mask_count + SCAN_SIZE - 1) / SCAN_SIZE;
                const int32_t lo    = tid * chunk;
                const int32_t hi    = sycl::min(mask_count, lo + chunk);
                uint32_t my_gt = 0u, my_eq = 0u;
                for (int index = lo; index < hi; ++index) {
                    my_gt += sycl::popcount(hist[index] & (TIE_BIT - 1));
                    my_eq += sycl::popcount(hist[index] >> SG_SIZE);
                }
                static_assert(static_cast<uint64_t>(DEFAULT_MAX_CTX / IDX_KPOOL) * TOP <= UINT32_MAX);
                const uint32_t packed = scan256(my_eq * TOP + my_gt);
                const uint32_t eq_before = packed / TOP;
                const uint32_t take_eq = eq_before < rank ? sycl::min(my_eq, rank - eq_before) : 0;
                const uint32_t sel_before = packed % TOP + sycl::min(rank, eq_before);

                uint32_t out_idx  = sel_before;
                uint32_t remaining = take_eq;
                for (int index = lo; index < hi; ++index) {
                    uint32_t selected = hist[index] & (TIE_BIT - 1);
                    uint32_t ties = hist[index] >> SG_SIZE;
                    while (remaining && ties) {
                        selected |= ties & -ties;
                        ties &= ties - 1;
                        --remaining;
                    }
                    while (selected) {
                        const int block = index * SG_SIZE + sycl::ctz(selected);
                        sb_out[out_idx] = block;
                        #pragma unroll
                        for (int offset = 0; offset < IDX_KPOOL; ++offset)
                            sp_out[out_idx * IDX_KPOOL + offset] = block * IDX_KPOOL + offset;
                        ++out_idx;
                        selected &= selected - 1;
                    }
                }
                const int32_t tail_start = nv * IDX_KPOOL;
                for (int32_t j = tid; j < n_tail; j += SEL_WG) {
                    sp_out[TOP * IDX_KPOOL + j] = tail_start + j;
                }
                if (tid == 0) ns_out[0] = TOP * IDX_KPOOL + n_tail;
            });
    });
}

inline void launch_qsa_select_blocks_t1(
        sycl::queue & q,
        const float * scores,
        int32_t * sel_blocks,
        int32_t * sel_pos,
        int32_t * n_sel_out,
        int32_t pos_scalar,
        const int32_t * pos_dev) {
    launch_qsa_select_blocks_radix<1>(q, scores, 0, sel_blocks, sel_pos, n_sel_out, pos_scalar, pos_dev);
}

// ---------------------------------------------------------------------------
// Sparse flash-decoding attention over a position list (hybrid VRAM + pinned host KV).
// ---------------------------------------------------------------------------
template <int NT, int SPLITS, bool Cached>
inline void launch_qsa_sparse_attn_impl(
        sycl::queue & queue, const float * query0, const float * query1, QsaKvSource kv,
        const int32_t * positions, const int32_t * counts, float * partial, float * stats,
        int32_t token_count = NT) {
    constexpr int TILE = SG_SIZE;
    constexpr int VECTORS = HEAD_DIM / 8;
    static_assert(NT >= 0 && NT <= 2 && SG_SIZE == 16 && WG_SIZE == 128 && HEAD_DIM == 256);
    queue.submit([&](sycl::handler & handler) {
        sycl::local_accessor<sycl::half8, 1> keys(TILE * VECTORS, handler);
        sycl::local_accessor<sycl::half8, 1> values(TILE * VECTORS, handler);
        handler.parallel_for(
            sycl::nd_range<1>((NT ? NT : token_count) * N_KV_HEADS * SPLITS * WG_SIZE, WG_SIZE),
            [=](sycl::nd_item<1> item) [[sycl::reqd_sub_group_size(SG_SIZE)]] {
                auto subgroup = item.get_sub_group();
                const int group = item.get_group(0);
                const int token = group / (N_KV_HEADS * SPLITS);
                const int head = group / SPLITS % N_KV_HEADS;
                const int split = group % SPLITS;
                const int count = counts[token];
                const int begin = count * split / SPLITS;
                const int end = count * (split + 1) / SPLITS;
                const int thread = item.get_local_id(0);
                const int lane = subgroup.get_local_linear_id();
                const int sub = thread / SG_SIZE;
                const int row = group * GQA_GROUP + sub;
                const float * token_query = NT ? (token ? query1 : query0) : query0 + token * N_Q_HEADS * HEAD_DIM;
                const float * query = token_query + (head * GQA_GROUP + sub) * HEAD_DIM;
                const int32_t * selected = positions + token * QSA_SEL_MAX;
                auto * key_tile = keys.template get_multi_ptr<sycl::access::decorated::no>().get();
                auto * value_tile = values.template get_multi_ptr<sycl::access::decorated::no>().get();
                auto * key_data = reinterpret_cast<sycl::half *>(key_tile);
                float query_reg[16], acc[16]{};
                #pragma unroll
                for (int dim = 0; dim < 16; ++dim) query_reg[dim] = query[dim * SG_SIZE + lane];
                float maximum = -1e30f, sum = 0.0f;
                for (int start = begin; start < end; start += TILE) {
                    const int length = sycl::min(TILE, end - start);
                    const int slice = thread % VECTORS;
                    #pragma unroll
                    for (int offset = 0; offset < TILE; offset += WG_SIZE / VECTORS) {
                        const int index = offset + thread / VECTORS;
                        if (index < length) {
                            const auto source = kv.row<Cached>(selected[start + index], head);
                            const auto key = reinterpret_cast<const sycl::half8 *>(source.key)[slice];
                            const auto value = reinterpret_cast<const sycl::half8 *>(source.value)[slice];
                            #pragma unroll
                            for (int component = 0; component < 8; ++component) {
                                const int dim = slice * 8 + component;
                                const int vector = dim / (SG_SIZE * 8) * SG_SIZE + dim % SG_SIZE;
                                key_data[index * HEAD_DIM + vector * 8 + dim / SG_SIZE % 8] = key[component];
                            }
                            value_tile[index * VECTORS + slice] = value;
                        }
                    }
                    sycl::group_barrier(item.get_group());

                    float score = -1e30f;
                    #pragma unroll 1
                    for (int index = 0; index < length; ++index) {
                        float dot[4]{};
                        #pragma unroll
                        for (int vector = 0; vector < 2; ++vector) {
                            const auto key = key_tile[index * VECTORS + vector * SG_SIZE + lane].convert<float>();
                            #pragma unroll
                            for (int dim = 0; dim < 8; ++dim) {
                                dot[dim % 4] = sycl::fma(query_reg[vector * 8 + dim], key[dim], dot[dim % 4]);
                            }
                        }
                        const float product = (dot[0] + dot[1]) + (dot[2] + dot[3]);
                        const float result = sycl::reduce_over_group(subgroup, product, sycl::plus<float>()) / 16.0f;
                        if (index == lane) score = result;
                    }
                    const float tile_max = sycl::reduce_over_group(subgroup, score, sycl::maximum<float>());
                    const float next_max = sycl::fmax(maximum, tile_max);
                    const float scale = start == begin ? 0.0f : sycl::exp(maximum - next_max);
                    const float prob = lane < length ? sycl::exp(score - next_max) : 0.0f;
                    sum *= scale;
                    sum += sycl::reduce_over_group(subgroup, prob, sycl::plus<float>());
                    maximum = next_max;
                    #pragma unroll
                    for (int dim = 0; dim < 16; ++dim) acc[dim] *= scale;
                    #pragma unroll 1
                    for (int index = 0; index < length; ++index) {
                        const float weight = sycl::select_from_group(subgroup, prob, index);
                        #pragma unroll
                        for (int vector = 0; vector < 2; ++vector) {
                            const auto value = value_tile[index * VECTORS + vector * SG_SIZE + lane].convert<float>();
                            #pragma unroll
                            for (int dim = 0; dim < 8; ++dim) {
                                acc[vector * 8 + dim] = sycl::fma(weight, value[dim], acc[vector * 8 + dim]);
                            }
                        }
                    }
                    sycl::group_barrier(item.get_group());
                }
                if (lane == 0) {
                    stats[row * 2] = maximum;
                    stats[row * 2 + 1] = sum;
                }
                #pragma unroll
                for (int dim = 0; dim < 16; ++dim) {
                    const int dest = (dim / 8 * SG_SIZE + lane) * 8 + dim % 8;
                    partial[row * HEAD_DIM + dest] = acc[dim];
                }
            });
    });
}

template <int NT, int SPLITS = QSA_SPARSE_SPLITS>
inline void launch_qsa_sparse_attn(
        sycl::queue & queue, const float * query0, const float * query1, QsaKvSource kv,
        const int32_t * positions, const int32_t * counts, float * partial, float * stats,
        int32_t token_count = NT) {
    // Prefill uses host pages directly. Keep the two-row hot path free of tag
    // lookups when the optional host block cache is disabled.
    if constexpr (NT != 0) {
        if (kv.cache_blocks > 0) {
            return launch_qsa_sparse_attn_impl<NT, SPLITS, true>(
                queue, query0, query1, kv, positions, counts, partial, stats, token_count);
        }
    }
    launch_qsa_sparse_attn_impl<NT, SPLITS, false>(
        queue, query0, query1, kv, positions, counts, partial, stats, token_count);
}

template <int NT, int SPLITS = QSA_SPARSE_SPLITS>
inline void launch_qsa_sparse_merge(
        sycl::queue & queue, const float * partial, const float * stats,
        const float * gate0, const float * gate1, float * out, BlockQ8_1 * quant, int32_t token_count = NT) {
    constexpr int GROUPS = SPLITS / SG_SIZE;
    static_assert(SPLITS % SG_SIZE == 0 && HEAD_DIM == WG_SIZE * 2);
    queue.parallel_for(sycl::nd_range<1>((NT ? NT : token_count) * N_Q_HEADS * WG_SIZE, SG_SIZE),
        [=](sycl::nd_item<1> item) [[sycl::reqd_sub_group_size(SG_SIZE)]] {
            auto subgroup = item.get_sub_group();
            const int lane = subgroup.get_local_linear_id();
            const int head = item.get_global_id(0) / WG_SIZE;
            const int dim = item.get_global_id(0) % WG_SIZE * 2;
            const int base = head / GQA_GROUP * SPLITS * GQA_GROUP + head % GQA_GROUP;
            float maxima[GROUPS], sums[GROUPS], maximum = -1e30f;
            #pragma unroll
            for (int block = 0; block < GROUPS; ++block) {
                const int row = base + (block * SG_SIZE + lane) * GQA_GROUP;
                maxima[block] = stats[row * 2];
                sums[block] = stats[row * 2 + 1];
                maximum = sycl::fmax(maximum, maxima[block]);
            }
            maximum = sycl::reduce_over_group(subgroup, maximum, sycl::maximum<float>());
            float sum = 0.0f, even = 0.0f, odd = 0.0f;
            #pragma unroll
            for (int block = 0; block < GROUPS; ++block) {
                const float weight = sycl::exp(maxima[block] - maximum);
                #pragma unroll
                for (int index = 0; index < SG_SIZE; ++index) {
                    const int row = base + (block * SG_SIZE + index) * GQA_GROUP;
                    const float factor = sycl::group_broadcast(subgroup, weight, index);
                    sum = sycl::fma(factor, sycl::group_broadcast(subgroup, sums[block], index), sum);
                    even = sycl::fma(factor, partial[row * HEAD_DIM + dim], even);
                    odd = sycl::fma(factor, partial[row * HEAD_DIM + dim + 1], odd);
                }
            }
            const float norm = sum > 0.0f ? 1.0f / sum : 0.0f;
            const float * gate = NT ? (head >= N_Q_HEADS ? gate1 : gate0) + head % N_Q_HEADS * HEAD_DIM + dim
                                    : gate0 + head * HEAD_DIM + dim;
            even = (even * norm) * sigmoid_dev(gate[0]);
            odd = (odd * norm) * sigmoid_dev(gate[1]);
            out[head * HEAD_DIM + dim] = even;
            out[head * HEAD_DIM + dim + 1] = odd;
            if (quant) quantize_block_q8_1_sg16(subgroup, lane, even, odd, quant + (head * HEAD_DIM + dim) / 32);
        });
}

// Copies the selected, committed host-page blocks of NT query rows into the 8-way set
// associative VRAM block cache of kv before the sparse attention reads them. Consecutive
// steps select mostly the same blocks, so only new blocks cross PCIe. A block qualifies when
// it starts at or beyond the VRAM stage and ends before pos_dev[0]: its host rows are final.
// Ways whose block is wanted again stay; new blocks take the other ways, and a set with more
// than eight wanted blocks leaves the rest on the host. Work-group g owns the sets
// s % FILL_WGS == g, so no two work-groups write one set.
template <int NT>
inline void launch_qsa_host_cache_fill(
        sycl::queue & q,
        const int32_t * sel_blocks, // [NT][IDX_TOP_BLOCKS]
        const int32_t * pos_dev,    // [NT]
        QsaKvSource kv,
        uint16_t * cache_k,
        uint16_t * cache_v,
        int32_t * cache_tags) {
    constexpr int MAX_FILL_WGS = 64;
    constexpr int FILL_WG = 128;
    constexpr int WAYS = QSA_HCACHE_WAYS;
    constexpr int WANT = 2 * QSA_HCACHE_WAYS;     // wanted blocks remembered per set
    constexpr int N_ENT = NT * IDX_TOP_BLOCKS;
    constexpr int BLOCK_U4 = IDX_KPOOL * N_KV_HEADS * HEAD_DIM / 8; // 256 uint4 for K (or V) of one block
    const int32_t n_sets = kv.cache_blocks / WAYS;
    if (n_sets <= 0) return;
    const int32_t fill_wgs = std::min<int32_t>(n_sets, MAX_FILL_WGS);
    const int32_t wg_mask = fill_wgs - 1;
    const int32_t local_sets = (n_sets + fill_wgs - 1) / fill_wgs;
    using LocalInt = sycl::atomic_ref<int32_t, sycl::memory_order::relaxed, sycl::memory_scope::work_group,
                                      sycl::access::address_space::local_space>;
    q.submit([&](sycl::handler & h) {
        sycl::local_accessor<int32_t, 1> slm_cnt(sycl::range<1>(local_sets), h);
        sycl::local_accessor<int32_t, 1> slm_want(sycl::range<1>(local_sets * WANT), h);
        sycl::local_accessor<int32_t, 1> slm_jobs(sycl::range<1>(2 * local_sets * WAYS + 1), h);
        h.parallel_for(
            sycl::nd_range<1>(static_cast<size_t>(fill_wgs) * FILL_WG, FILL_WG),
            [=](sycl::nd_item<1> item) [[sycl::reqd_sub_group_size(SG_SIZE)]] {
                const int32_t pos0 = pos_dev[0];
                // All committed blocks are still in VRAM stage: skip SLM setup, barriers, and block scans.
                if (pos0 < kv.stage_rows + IDX_KPOOL) return;
                auto grp = item.get_group();
                const int wg  = static_cast<int>(item.get_group(0));
                const int tid = static_cast<int>(item.get_local_id(0));
                int32_t * cnt  = slm_cnt.template get_multi_ptr<sycl::access::decorated::no>().get();
                int32_t * want = slm_want.template get_multi_ptr<sycl::access::decorated::no>().get();
                int32_t * jobs = slm_jobs.template get_multi_ptr<sycl::access::decorated::no>().get();
                const int32_t set_mask = n_sets - 1;
                for (int i = tid; i < local_sets; i += FILL_WG) cnt[i] = 0;
                if (tid == 0) jobs[2 * local_sets * WAYS] = 0;
                sycl::group_barrier(grp);
                for (int i = tid; i < N_ENT; i += FILL_WG) {
                    const int t = i / IDX_TOP_BLOCKS;
                    if ((pos_dev[t] + 1) / IDX_KPOOL <= IDX_TOP_BLOCKS) continue; // dense: no list
                    const int32_t b = sel_blocks[i];
                    const int32_t first = b * IDX_KPOOL;
                    if (first < kv.stage_rows || first + IDX_KPOOL > pos0) continue;
                    const int32_t set = b & set_mask;
                    if ((set & wg_mask) != wg) continue;
                    const int32_t ls = set / fill_wgs;
                    const int32_t k = LocalInt(cnt[ls]).fetch_add(1);
                    if (k < WANT) want[ls * WANT + k] = b;
                }
                sycl::group_barrier(grp);
                // One thread per local set: keep the ways still wanted, give the others to new blocks.
                for (int32_t ls = tid; ls < local_sets; ls += FILL_WG) {
                    const int32_t set = ls * fill_wgs + wg;
                    if (set >= n_sets) continue;
                    const int32_t n = sycl::min(cnt[ls], WANT);
                    if (n == 0) continue;
                    int32_t tag[WAYS], age[WAYS];
                    bool keep[WAYS];
                    int32_t * ages = cache_tags + n_sets * WAYS;   // last position that wanted the way
                    for (int w = 0; w < WAYS; ++w) {
                        tag[w] = cache_tags[set * WAYS + w];
                        age[w] = ages[set * WAYS + w];
                        keep[w] = false;
                        for (int k = 0; k < n; ++k) keep[w] = keep[w] || want[ls * WANT + k] == tag[w];
                        if (keep[w]) ages[set * WAYS + w] = pos0;
                    }
                    for (int k = 0; k < n; ++k) {
                        const int32_t b = want[ls * WANT + k];
                        bool present = false;
                        for (int w = 0; w < WAYS; ++w) present = present || tag[w] == b;
                        if (present) continue;   // cached, or already given a way (token duplicate)
                        // Victim: an empty way, else the way wanted longest ago.
                        int fw = -1;
                        for (int w = 0; w < WAYS; ++w) {
                            if (keep[w]) continue;
                            if (fw < 0 || (tag[w] < 0) > (tag[fw] < 0) ||
                                ((tag[w] < 0) == (tag[fw] < 0) && age[w] < age[fw])) fw = w;
                        }
                        if (fw < 0) break;       // more than four wanted blocks
                        keep[fw] = true;
                        tag[fw] = b;
                        ages[set * WAYS + fw] = pos0;
                        const int32_t j = LocalInt(jobs[2 * local_sets * WAYS]).fetch_add(1);
                        jobs[2 * j] = set * WAYS + fw;
                        jobs[2 * j + 1] = b;
                        cache_tags[set * WAYS + fw] = -1;  // invalid until the copy below lands
                    }
                }
                sycl::group_barrier(grp);
                const int32_t n_jobs = jobs[2 * local_sets * WAYS];
                if (n_jobs == 0) return;
                for (int32_t j = tid; j < n_jobs * 2 * BLOCK_U4; j += FILL_WG) {
                    const int32_t e = j / (2 * BLOCK_U4);
                    const int32_t r = j % (2 * BLOCK_U4);
                    const bool is_v = r >= BLOCK_U4;
                    const int32_t u = is_v ? r - BLOCK_U4 : r;
                    const int32_t slot = jobs[2 * e];
                    const int32_t first = jobs[2 * e + 1] * IDX_KPOOL;
                    const uint16_t * page = (is_v ? kv.v_pages : kv.k_pages)[first / KV_PAGE_TOKENS];
                    const sycl::uint4 * src = reinterpret_cast<const sycl::uint4 *>(
                        page + static_cast<size_t>(first % KV_PAGE_TOKENS) * N_KV_HEADS * HEAD_DIM);
                    sycl::uint4 * dst = reinterpret_cast<sycl::uint4 *>(
                        (is_v ? cache_v : cache_k) + static_cast<size_t>(slot) * IDX_KPOOL * N_KV_HEADS * HEAD_DIM);
                    dst[u] = src[u];
                }
                sycl::group_barrier(grp);
                for (int32_t e = tid; e < n_jobs; e += FILL_WG) cache_tags[jobs[2 * e]] = jobs[2 * e + 1];
            });
    });
}

} // namespace qwen4::gpu
