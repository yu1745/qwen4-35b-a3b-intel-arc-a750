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
//   launch_qsa_decode_attn_sel_t1: the same flash-decoding structure as
//                                  launch_qsa_decode_attn_split_t1, but iterating over the
//                                  position list (gather) and reading n_sel from device memory.
//
// The merge kernel launch_qsa_decode_attn_merge_t1<SPLITS> is shared with the dense path.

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
// Per-32-element INT8 KV head format: 256 int8 values + 8 fp16 scales = 272 bytes/head (16B aligned).
inline constexpr size_t QSA_I8_HEAD_BYTES = HEAD_DIM + (HEAD_DIM / 32) * sizeof(uint16_t); // 272
inline constexpr size_t QSA_I8_ROW_BYTES  = N_KV_HEADS * QSA_I8_HEAD_BYTES;                // 544
inline constexpr size_t QSA_V4_HEAD_BYTES = (HEAD_DIM / 2) + (HEAD_DIM / 32) * sizeof(uint16_t); // 144
inline constexpr size_t QSA_V4_ROW_BYTES  = N_KV_HEADS * QSA_V4_HEAD_BYTES;                      // 288
static_assert(QSA_I8_HEAD_BYTES == 272 && QSA_I8_ROW_BYTES == 544);
static_assert(QSA_V4_HEAD_BYTES == 144 && QSA_V4_ROW_BYTES == 288);

// Hybrid KV row source for sparse decode/verify attention up to 256K:
//   - current step token(s): read directly from VRAM cur_k{0,1}/cur_v{0,1} (no USM-host write!)
//   - pos < stage_rows:      read from fast VRAM stage (d_qsa_k_stage / d_qsa_v_stage, FP16)
//   - pos >= stage_rows:     read from VRAM grow pages (< *vram_rows_dev) or pinned host pages
//                            via k_pages/v_pages (INT8 Q8_0 when i8_pages=true, else FP16)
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
    // Optional VRAM copy of recently selected host-page blocks (launch_qsa_host_cache_fill):
    const uint16_t * cache_k = nullptr;
    const uint16_t * cache_v = nullptr;
    const int32_t * cache_tags = nullptr;
    int32_t cache_blocks = 0;
    bool i8_pages = false;
    bool v4_pages = false;
    const int32_t * vram_rows_dev = nullptr; // device int: rows resident in VRAM (stage + grow pages)

    static inline sycl::uint4 dequant_i8_u4(const uint8_t * head_ptr, int d8) {
        const int8_t * q = reinterpret_cast<const int8_t *>(head_ptr) + d8 * 8;
        const uint16_t * sc_ptr = reinterpret_cast<const uint16_t *>(head_ptr + HEAD_DIM);
        const float sc = static_cast<float>(sycl::bit_cast<sycl::half>(sc_ptr[d8 >> 2]));
        auto pack2 = [sc](int8_t a, int8_t b) -> uint32_t {
            const uint16_t h0 = sycl::bit_cast<uint16_t>(sycl::half(static_cast<float>(a) * sc));
            const uint16_t h1 = sycl::bit_cast<uint16_t>(sycl::half(static_cast<float>(b) * sc));
            return static_cast<uint32_t>(h0) | (static_cast<uint32_t>(h1) << 16);
        };
        return sycl::uint4(
            pack2(q[0], q[1]),
            pack2(q[2], q[3]),
            pack2(q[4], q[5]),
            pack2(q[6], q[7]));
    }

    static inline sycl::uint4 dequant_v4_u4(const uint8_t * head_ptr, int d8) {
        const uint8_t * q = head_ptr + d8 * 4;
        const uint16_t * sc_ptr = reinterpret_cast<const uint16_t *>(head_ptr + (HEAD_DIM / 2));
        const float sc = static_cast<float>(sycl::bit_cast<sycl::half>(sc_ptr[d8 >> 2]));
        auto pack_byte = [sc](uint8_t byte) -> uint32_t {
            const int a = static_cast<int>(byte & 0x0Fu) - 8;
            const int b = static_cast<int>((byte >> 4) & 0x0Fu) - 8;
            const uint16_t h0 = sycl::bit_cast<uint16_t>(sycl::half(static_cast<float>(a) * sc));
            const uint16_t h1 = sycl::bit_cast<uint16_t>(sycl::half(static_cast<float>(b) * sc));
            return static_cast<uint32_t>(h0) | (static_cast<uint32_t>(h1) << 16);
        };
        return sycl::uint4(
            pack_byte(q[0]),
            pack_byte(q[1]),
            pack_byte(q[2]),
            pack_byte(q[3]));
    }

    inline void load_kv_u4(int32_t p, int32_t kvh, int32_t cp0, int32_t cp1, int d8,
                           sycl::uint4 & k_out, sycl::uint4 & v_out) const {
        if (!i8_pages || p == cp0 || p == cp1 || p < stage_rows) {
            const uint16_t * kp = nullptr;
            const uint16_t * vp = nullptr;
            kv_rows(p, kvh, cp0, cp1, kp, vp);
            k_out = reinterpret_cast<const sycl::uint4 *>(kp)[d8];
            v_out = reinterpret_cast<const sycl::uint4 *>(vp)[d8];
            return;
        }
        const int32_t vr = vram_rows_dev ? *vram_rows_dev : stage_rows;
        const uint8_t * kp_i8 = nullptr;
        const uint8_t * vp_i8 = nullptr;
        const size_t v_row_b  = v4_pages ? QSA_V4_ROW_BYTES  : QSA_I8_ROW_BYTES;
        const size_t v_head_b = v4_pages ? QSA_V4_HEAD_BYTES : QSA_I8_HEAD_BYTES;
        if (p >= vr && cache_blocks > 0) {
            const int32_t b = p / IDX_KPOOL;
            const int32_t set = b & (cache_blocks / QSA_HCACHE_WAYS - 1);
            const int32_t way = find_cached_way(set, b);
            if (way >= 0) {
                const int32_t slot = set * QSA_HCACHE_WAYS + way;
                const size_t row_idx = static_cast<size_t>(slot) * IDX_KPOOL + p % IDX_KPOOL;
                kp_i8 = reinterpret_cast<const uint8_t *>(cache_k) + row_idx * QSA_I8_ROW_BYTES + static_cast<size_t>(kvh) * QSA_I8_HEAD_BYTES;
                vp_i8 = reinterpret_cast<const uint8_t *>(cache_v) + row_idx * v_row_b + static_cast<size_t>(kvh) * v_head_b;
            }
        }
        if (!kp_i8) {
            const int32_t pg = p / KV_PAGE_TOKENS;
            const size_t row_idx = static_cast<size_t>(p % KV_PAGE_TOKENS);
            kp_i8 = reinterpret_cast<const uint8_t *>(k_pages[pg]) + row_idx * QSA_I8_ROW_BYTES + static_cast<size_t>(kvh) * QSA_I8_HEAD_BYTES;
            vp_i8 = reinterpret_cast<const uint8_t *>(v_pages[pg]) + row_idx * v_row_b + static_cast<size_t>(kvh) * v_head_b;
        }
        k_out = dequant_i8_u4(kp_i8, d8);
        v_out = v4_pages ? dequant_v4_u4(vp_i8, d8) : dequant_i8_u4(vp_i8, d8);
    }

    inline int32_t find_cached_way(int32_t set, int32_t b) const {
        const sycl::int4 * tags4 = reinterpret_cast<const sycl::int4 *>(cache_tags) + static_cast<size_t>(set) * 2;
        const sycl::int4 t0 = tags4[0];
        int32_t way = t0.x() == b ? 0 : t0.y() == b ? 1 : t0.z() == b ? 2 : t0.w() == b ? 3 : -1;
        if (way < 0) {
            const sycl::int4 t1 = tags4[1];
            way = t1.x() == b ? 4 : t1.y() == b ? 5 : t1.z() == b ? 6 : t1.w() == b ? 7 : -1;
        }
        return way;
    }

    inline const uint16_t * cached_row(const uint16_t * cache, int32_t p, int32_t kvh) const {
        if (cache_blocks == 0) return nullptr;
        const int32_t b = p / IDX_KPOOL;
        const int32_t set = b & (cache_blocks / QSA_HCACHE_WAYS - 1);
        const int32_t way = find_cached_way(set, b);
        if (way < 0) return nullptr;
        const int32_t slot = set * QSA_HCACHE_WAYS + way;
        return cache + ((static_cast<size_t>(slot) * IDX_KPOOL + p % IDX_KPOOL) * N_KV_HEADS + kvh) * HEAD_DIM;
    }

    inline void kv_rows(int32_t p, int32_t kvh, int32_t cp0, int32_t cp1,
                        const uint16_t *& kp, const uint16_t *& vp) const {
        if (p == cp0) {
            const size_t off = static_cast<size_t>(kvh) * HEAD_DIM;
            kp = cur_k0 + off;
            vp = cur_v0 + off;
            return;
        }
        if (p == cp1) {
            const size_t off = static_cast<size_t>(kvh) * HEAD_DIM;
            kp = cur_k1 + off;
            vp = cur_v1 + off;
            return;
        }
        if (p < stage_rows) {
            const size_t off = (static_cast<size_t>(p) * N_KV_HEADS + kvh) * HEAD_DIM;
            kp = k_stage + off;
            vp = v_stage + off;
            return;
        }
        if (cache_blocks > 0) {
            const int32_t b = p / IDX_KPOOL;
            const int32_t set = b & (cache_blocks / QSA_HCACHE_WAYS - 1);
            const int32_t way = find_cached_way(set, b);
            if (way >= 0) {
                const int32_t slot = set * QSA_HCACHE_WAYS + way;
                const size_t off = ((static_cast<size_t>(slot) * IDX_KPOOL + p % IDX_KPOOL) * N_KV_HEADS + kvh) * HEAD_DIM;
                kp = cache_k + off;
                vp = cache_v + off;
                return;
            }
        }
        const int32_t pg  = p / KV_PAGE_TOKENS;
        const size_t off  = (static_cast<size_t>(p % KV_PAGE_TOKENS) * N_KV_HEADS + kvh) * HEAD_DIM;
        kp = k_pages[pg] + off;
        vp = v_pages[pg] + off;
    }

    inline const uint16_t * k_row(int32_t p, int32_t kvh) const {
        if (cur_n >= 1 && p == cur_pos_dev[0]) return cur_k0 + static_cast<size_t>(kvh) * HEAD_DIM;
        if (cur_n >= 2 && p == cur_pos_dev[1]) return cur_k1 + static_cast<size_t>(kvh) * HEAD_DIM;
        if (p < stage_rows) return k_stage + (static_cast<size_t>(p) * N_KV_HEADS + kvh) * HEAD_DIM;
        if (const uint16_t * c = cached_row(cache_k, p, kvh)) return c;
        const int32_t pg  = p / KV_PAGE_TOKENS;
        const int32_t off = p % KV_PAGE_TOKENS;
        return k_pages[pg] + (static_cast<size_t>(off) * N_KV_HEADS + kvh) * HEAD_DIM;
    }

    inline const uint16_t * v_row(int32_t p, int32_t kvh) const {
        if (cur_n >= 1 && p == cur_pos_dev[0]) return cur_v0 + static_cast<size_t>(kvh) * HEAD_DIM;
        if (cur_n >= 2 && p == cur_pos_dev[1]) return cur_v1 + static_cast<size_t>(kvh) * HEAD_DIM;
        if (p < stage_rows) return v_stage + (static_cast<size_t>(p) * N_KV_HEADS + kvh) * HEAD_DIM;
        if (const uint16_t * c = cached_row(cache_v, p, kvh)) return c;
        const int32_t pg  = p / KV_PAGE_TOKENS;
        const int32_t off = p % KV_PAGE_TOKENS;
        return v_pages[pg] + (static_cast<size_t>(off) * N_KV_HEADS + kvh) * HEAD_DIM;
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
            {
                const int d0 = lid * 8;
                const sycl::float4 v0a = *reinterpret_cast<const sycl::float4 *>(idx_q + 0 * IDX_DIM + d0);
                const sycl::float4 v0b = *reinterpret_cast<const sycl::float4 *>(idx_q + 0 * IDX_DIM + d0 + 4);
                const sycl::float4 v1a = *reinterpret_cast<const sycl::float4 *>(idx_q + 1 * IDX_DIM + d0);
                const sycl::float4 v1b = *reinterpret_cast<const sycl::float4 *>(idx_q + 1 * IDX_DIM + d0 + 4);
                const sycl::float4 v2a = *reinterpret_cast<const sycl::float4 *>(idx_q + 2 * IDX_DIM + d0);
                const sycl::float4 v2b = *reinterpret_cast<const sycl::float4 *>(idx_q + 2 * IDX_DIM + d0 + 4);
                const sycl::float4 v3a = *reinterpret_cast<const sycl::float4 *>(idx_q + 3 * IDX_DIM + d0);
                const sycl::float4 v3b = *reinterpret_cast<const sycl::float4 *>(idx_q + 3 * IDX_DIM + d0 + 4);
                q0[0] = v0a.x(); q0[1] = v0a.y(); q0[2] = v0a.z(); q0[3] = v0a.w();
                q0[4] = v0b.x(); q0[5] = v0b.y(); q0[6] = v0b.z(); q0[7] = v0b.w();
                q1[0] = v1a.x(); q1[1] = v1a.y(); q1[2] = v1a.z(); q1[3] = v1a.w();
                q1[4] = v1b.x(); q1[5] = v1b.y(); q1[6] = v1b.z(); q1[7] = v1b.w();
                q2[0] = v2a.x(); q2[1] = v2a.y(); q2[2] = v2a.z(); q2[3] = v2a.w();
                q2[4] = v2b.x(); q2[5] = v2b.y(); q2[6] = v2b.z(); q2[7] = v2b.w();
                q3[0] = v3a.x(); q3[1] = v3a.y(); q3[2] = v3a.z(); q3[3] = v3a.w();
                q3[4] = v3b.x(); q3[5] = v3b.y(); q3[6] = v3b.z(); q3[7] = v3b.w();
            }

            for (int32_t b = sg_g; b < nv; b += total_sgs) {
                const sycl::uint4 pku = reinterpret_cast<const sycl::uint4 *>(
                    pooled_k + static_cast<size_t>(b) * IDX_DIM)[lid];
                const uint32_t w4[4] = {pku.x(), pku.y(), pku.z(), pku.w()};
                float qk0 = 0.0f, qk1 = 0.0f, qk2 = 0.0f, qk3 = 0.0f;
                #pragma unroll
                for (int i = 0; i < 4; ++i) {
                    const float kv0 = static_cast<float>(sycl::bit_cast<sycl::half>(static_cast<uint16_t>(w4[i] & 0xFFFFu)));
                    const float kv1 = static_cast<float>(sycl::bit_cast<sycl::half>(static_cast<uint16_t>(w4[i] >> 16)));
                    qk0 = sycl::fma(q0[2 * i + 0], kv0, qk0);
                    qk0 = sycl::fma(q0[2 * i + 1], kv1, qk0);
                    qk1 = sycl::fma(q1[2 * i + 0], kv0, qk1);
                    qk1 = sycl::fma(q1[2 * i + 1], kv1, qk1);
                    qk2 = sycl::fma(q2[2 * i + 0], kv0, qk2);
                    qk2 = sycl::fma(q2[2 * i + 1], kv1, qk2);
                    qk3 = sycl::fma(q3[2 * i + 0], kv0, qk3);
                    qk3 = sycl::fma(q3[2 * i + 1], kv1, qk3);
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

            float q0_0[8], q0_1[8], q0_2[8], q0_3[8];
            float q1_0[8], q1_1[8], q1_2[8], q1_3[8];
            {
                const int d0 = lid * 8;
                auto load8 = [&](const float * base, float (&dst)[8]) {
                    const sycl::float4 va = *reinterpret_cast<const sycl::float4 *>(base + d0);
                    const sycl::float4 vb = *reinterpret_cast<const sycl::float4 *>(base + d0 + 4);
                    dst[0] = va.x(); dst[1] = va.y(); dst[2] = va.z(); dst[3] = va.w();
                    dst[4] = vb.x(); dst[5] = vb.y(); dst[6] = vb.z(); dst[7] = vb.w();
                };
                load8(iq0 + 0 * IDX_DIM, q0_0);
                load8(iq0 + 1 * IDX_DIM, q0_1);
                load8(iq0 + 2 * IDX_DIM, q0_2);
                load8(iq0 + 3 * IDX_DIM, q0_3);
                load8(iq1 + 0 * IDX_DIM, q1_0);
                load8(iq1 + 1 * IDX_DIM, q1_1);
                load8(iq1 + 2 * IDX_DIM, q1_2);
                load8(iq1 + 3 * IDX_DIM, q1_3);
            }

            for (int32_t b = sg_g; b < nv1; b += total_sgs) {
                const sycl::uint4 pku = reinterpret_cast<const sycl::uint4 *>(
                    pooled_k + static_cast<size_t>(b) * IDX_DIM)[lid];
                const uint32_t w4[4] = {pku.x(), pku.y(), pku.z(), pku.w()};
                float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
                float b0 = 0.0f, b1 = 0.0f, b2 = 0.0f, b3 = 0.0f;
                #pragma unroll
                for (int i = 0; i < 4; ++i) {
                    const float kv0 = static_cast<float>(sycl::bit_cast<sycl::half>(static_cast<uint16_t>(w4[i] & 0xFFFFu)));
                    const float kv1 = static_cast<float>(sycl::bit_cast<sycl::half>(static_cast<uint16_t>(w4[i] >> 16)));
                    a0 = sycl::fma(q0_0[2 * i + 0], kv0, a0);
                    a0 = sycl::fma(q0_0[2 * i + 1], kv1, a0);
                    a1 = sycl::fma(q0_1[2 * i + 0], kv0, a1);
                    a1 = sycl::fma(q0_1[2 * i + 1], kv1, a1);
                    a2 = sycl::fma(q0_2[2 * i + 0], kv0, a2);
                    a2 = sycl::fma(q0_2[2 * i + 1], kv1, a2);
                    a3 = sycl::fma(q0_3[2 * i + 0], kv0, a3);
                    a3 = sycl::fma(q0_3[2 * i + 1], kv1, a3);
                    b0 = sycl::fma(q1_0[2 * i + 0], kv0, b0);
                    b0 = sycl::fma(q1_0[2 * i + 1], kv1, b0);
                    b1 = sycl::fma(q1_1[2 * i + 0], kv0, b1);
                    b1 = sycl::fma(q1_1[2 * i + 1], kv1, b1);
                    b2 = sycl::fma(q1_2[2 * i + 0], kv0, b2);
                    b2 = sycl::fma(q1_2[2 * i + 1], kv1, b2);
                    b3 = sycl::fma(q1_3[2 * i + 0], kv0, b3);
                    b3 = sycl::fma(q1_3[2 * i + 1], kv1, b3);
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
// Each token gets one work-group of 512 threads. It finds the score cutoff with a 12-bit
// (4096-bin) radix pass followed by up to two 10-bit passes (usually resolving after pass 0
// directly in SLM), then emits ascending block ids in a single coalesced float4 tile pass.
template <int NT = 1, int SEL_WG = 512>
inline void launch_qsa_select_blocks_radix(
        sycl::queue & q,
        const float * scores,   // [NT][score_stride]
        int32_t score_stride,
        int32_t * sel_blocks,   // [NT][IDX_TOP_BLOCKS]
        int32_t * sel_pos,      // [NT][QSA_SEL_MAX]
        int32_t * n_sel_out,    // [NT]
        int32_t pos_scalar,     // without pos_dev, token t is at pos_scalar + t
        const int32_t * pos_dev,
        int32_t n_tok = NT) {
    constexpr int TOP          = IDX_TOP_BLOCKS; // 512
    constexpr int MAX_BINS     = 4096;           // 12-bit initial histogram (16 KB SLM)
    constexpr int SMALL_BUCKET = 256;            // <= SEL_WG and <= MAX_BINS
    if (n_tok <= 0) return;
    static_assert(SEL_WG >= 256 && SEL_WG <= 1024 && (MAX_BINS % SEL_WG == 0) && (1024 % SEL_WG == 0));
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
        sycl::local_accessor<uint32_t, 1> slm_hist(sycl::range<1>(MAX_BINS), h);
        sycl::local_accessor<Bucket, 1> slm_bucket(sycl::range<1>(1), h);
        h.parallel_for(
            sycl::nd_range<1>(static_cast<size_t>(n_tok) * SEL_WG, SEL_WG),
            [=](sycl::nd_item<1> item) [[sycl::reqd_sub_group_size(SG_SIZE)]] {
                auto grp = item.get_group();
                const int32_t tok = static_cast<int32_t>(item.get_group(0));
                const int32_t pos = pos_dev ? pos_dev[tok] : pos_scalar + tok;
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

                const bool aligned4 = (reinterpret_cast<uintptr_t>(sc) & 15u) == 0u;
                const sycl::float4 * sc4 = reinterpret_cast<const sycl::float4 *>(sc);
                const int32_t nv4 = nv >> 2;
                auto load_keys4 = [&](int32_t idx4, uint32_t (&k)[4]) {
                    if (aligned4) {
                        const sycl::float4 v = sc4[idx4];
                        k[0] = qsa_score_key(v.x());
                        k[1] = qsa_score_key(v.y());
                        k[2] = qsa_score_key(v.z());
                        k[3] = qsa_score_key(v.w());
                    } else {
                        const int32_t b = idx4 << 2;
                        k[0] = qsa_score_key(sc[b + 0]);
                        k[1] = qsa_score_key(sc[b + 1]);
                        k[2] = qsa_score_key(sc[b + 2]);
                        k[3] = qsa_score_key(sc[b + 3]);
                    }
                };

                uint32_t * hist = slm_hist.template get_multi_ptr<sycl::access::decorated::no>().get();
                auto & bucket = slm_bucket[0];
                uint32_t prefix = 0, mask = 0, rank = TOP;

                for (int pass = 0; pass < 3; ++pass) {
                    const int shift  = (pass == 0) ? 20 : (pass == 1) ? 10 : 0;
                    const int n_bins = (pass == 0) ? 4096 : 1024;
                    const uint32_t bmask = static_cast<uint32_t>(n_bins - 1);

                    for (int i = tid; i < n_bins; i += SEL_WG) hist[i] = 0u;
                    sycl::group_barrier(grp);

                    if (pass == 0) {
                        for (int32_t i4 = tid; i4 < nv4; i4 += SEL_WG) {
                            uint32_t k[4];
                            load_keys4(i4, k);
                            const uint32_t b0 = k[0] >> 20, b1 = k[1] >> 20, b2 = k[2] >> 20, b3 = k[3] >> 20;
                            if (b0 == b1 && b1 == b2 && b2 == b3) {
                                LocalCounter(hist[b0]).fetch_add(4u);
                            } else {
                                LocalCounter(hist[b0]).fetch_add(1u);
                                LocalCounter(hist[b1]).fetch_add(1u);
                                LocalCounter(hist[b2]).fetch_add(1u);
                                LocalCounter(hist[b3]).fetch_add(1u);
                            }
                        }
                    } else {
                        for (int32_t i4 = tid; i4 < nv4; i4 += SEL_WG) {
                            uint32_t k[4];
                            load_keys4(i4, k);
                            #pragma unroll
                            for (int j = 0; j < 4; ++j) {
                                if ((k[j] & mask) == prefix) {
                                    LocalCounter(hist[(k[j] >> shift) & bmask]).fetch_add(1u);
                                }
                            }
                        }
                    }
                    for (int32_t b = (nv4 << 2) + tid; b < nv; b += SEL_WG) {
                        const uint32_t key = qsa_score_key(sc[b]);
                        if ((key & mask) == prefix) {
                            LocalCounter(hist[(key >> shift) & bmask]).fetch_add(1u);
                        }
                    }
                    sycl::group_barrier(grp);

                    // Descending prefix sum across n_bins (8 bins/thread on pass 0, 2 bins/thread on passes 1..2).
                    const int items = n_bins / SEL_WG;
                    uint32_t cnts[8];
                    uint32_t tsum = 0u;
                    for (int j = 0; j < items; ++j) {
                        const int bin = (n_bins - 1) - (tid * items + j);
                        cnts[j] = hist[bin];
                        tsum += cnts[j];
                    }
                    uint32_t above = sycl::exclusive_scan_over_group(grp, tsum, sycl::plus<uint32_t>());
                    for (int j = 0; j < items; ++j) {
                        const uint32_t c = cnts[j];
                        if (above < rank && rank <= above + c) {
                            const int bin = (n_bins - 1) - (tid * items + j);
                            bucket.prefix = prefix | (static_cast<uint32_t>(bin) << shift);
                            bucket.rank = rank - above;
                            bucket.count = c;
                            bucket.gathered = 0;
                        }
                        above += c;
                    }
                    sycl::group_barrier(grp);

                    prefix = bucket.prefix;
                    rank = bucket.rank;
                    const uint32_t bucket_size = bucket.count;
                    mask |= (bmask << shift);

                    if (shift > 0 && bucket_size <= SMALL_BUCKET) {
                        for (int32_t i4 = tid; i4 < nv4; i4 += SEL_WG) {
                            uint32_t k[4];
                            load_keys4(i4, k);
                            #pragma unroll
                            for (int j = 0; j < 4; ++j) {
                                if ((k[j] & mask) == prefix) {
                                    const uint32_t slot = LocalCounter(bucket.gathered).fetch_add(1u);
                                    if (slot < SMALL_BUCKET) hist[slot] = k[j];
                                }
                            }
                        }
                        for (int32_t b = (nv4 << 2) + tid; b < nv; b += SEL_WG) {
                            const uint32_t key = qsa_score_key(sc[b]);
                            if ((key & mask) == prefix) {
                                const uint32_t slot = LocalCounter(bucket.gathered).fetch_add(1u);
                                if (slot < SMALL_BUCKET) hist[slot] = key;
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

                // Phase 2: single coalesced float4 tile scan emitting sb_out in ascending block order.
                const uint32_t cutoff = prefix;
                uint32_t rank_left = rank;
                uint32_t out_base  = 0u;
                constexpr int32_t TILE = SEL_WG * 4;
                for (int32_t t0 = 0; t0 < nv && out_base < static_cast<uint32_t>(TOP); t0 += TILE) {
                    const int32_t b0 = t0 + tid * 4;
                    uint32_t k[4]{};
                    uint32_t my_gt = 0u, my_eq = 0u;
                    if (b0 + 3 < nv) {
                        load_keys4(b0 >> 2, k);
                        #pragma unroll
                        for (int j = 0; j < 4; ++j) {
                            if (k[j] > cutoff) ++my_gt;
                            else if (k[j] == cutoff) ++my_eq;
                        }
                    } else {
                        for (int j = 0; j < 4 && b0 + j < nv; ++j) {
                            k[j] = qsa_score_key(sc[b0 + j]);
                            if (k[j] > cutoff) ++my_gt;
                            else if (k[j] == cutoff) ++my_eq;
                        }
                    }
                    const uint32_t eq_before = sycl::exclusive_scan_over_group(grp, my_eq, sycl::plus<uint32_t>());
                    const uint32_t eq_total  = sycl::reduce_over_group(grp, my_eq, sycl::plus<uint32_t>());
                    const uint32_t take_eq   = (eq_before < rank_left) ? sycl::min(my_eq, rank_left - eq_before) : 0u;
                    const uint32_t my_take   = my_gt + take_eq;
                    const uint32_t sel_before = sycl::exclusive_scan_over_group(grp, my_take, sycl::plus<uint32_t>());
                    const uint32_t sel_total  = sycl::reduce_over_group(grp, my_take, sycl::plus<uint32_t>());

                    uint32_t out_idx  = out_base + sel_before;
                    uint32_t eq_taken = 0u;
                    for (int j = 0; j < 4 && b0 + j < nv; ++j) {
                        if (k[j] > cutoff) {
                            if (out_idx < static_cast<uint32_t>(TOP)) sb_out[out_idx] = b0 + j;
                            ++out_idx;
                        } else if (k[j] == cutoff && eq_taken < take_eq) {
                            if (out_idx < static_cast<uint32_t>(TOP)) sb_out[out_idx] = b0 + j;
                            ++out_idx;
                            ++eq_taken;
                        }
                    }
                    rank_left -= sycl::min(rank_left, eq_total);
                    out_base  += sel_total;
                }
                sycl::group_barrier(grp);

                // Phase 3: expand selected blocks into position list + tail positions.
                for (int32_t i = tid; i < TOP * IDX_KPOOL; i += SEL_WG) {
                    sp_out[i] = sb_out[i / IDX_KPOOL] * IDX_KPOOL + (i % IDX_KPOOL);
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
inline void launch_qsa_decode_attn_sel_t1_kv(
        sycl::queue & q,
        const float * q_in,
        QsaKvSource kv,
        const int32_t * sel_pos,
        const int32_t * n_sel_dev,
        float * part_o,   // [N_KV_HEADS * QSA_SPARSE_SPLITS * GQA_GROUP][HEAD_DIM]
        float * part_ml,  // [N_KV_HEADS * QSA_SPARSE_SPLITS * GQA_GROUP][2] = (max, sum)
        int32_t n_sel_scalar) {
    constexpr int KV_TILE = 16;
    constexpr int ROWS_PER_PASS = WG_SIZE / 32; // 4 rows of 256 halves per cooperative load
    const float kq_scale = 1.0f / sycl::sqrt(static_cast<float>(HEAD_DIM));

    q.submit([&](sycl::handler & h) {
        sycl::local_accessor<sycl::half, 1> slm_kv(sycl::range<1>(KV_TILE * HEAD_DIM), h);
        sycl::local_accessor<float, 1>      slm_s(sycl::range<1>(GQA_GROUP * KV_TILE), h);

        h.parallel_for(
            sycl::nd_range<1>(static_cast<size_t>(N_KV_HEADS * QSA_SPARSE_SPLITS) * WG_SIZE, WG_SIZE),
            [=](sycl::nd_item<1> item) [[sycl::reqd_sub_group_size(SG_SIZE)]] {
                auto sg = item.get_sub_group();
                const int32_t n_sel = n_sel_dev ? n_sel_dev[0] : n_sel_scalar;
                const int32_t w     = static_cast<int32_t>(item.get_group(0));
                const int32_t kvh   = w / QSA_SPARSE_SPLITS;
                const int32_t sp    = w % QSA_SPARSE_SPLITS;
                const int32_t lo    = static_cast<int32_t>((static_cast<int64_t>(n_sel) * sp) / QSA_SPARSE_SPLITS);
                const int32_t hi    = static_cast<int32_t>((static_cast<int64_t>(n_sel) * (sp + 1)) / QSA_SPARSE_SPLITS);
                const int tid    = static_cast<int>(item.get_local_id(0));
                const int sg_id  = tid / SG_SIZE; // 0..GQA_GROUP-1
                const int lid    = static_cast<int>(sg.get_local_id()[0]);
                const int32_t row = (kvh * QSA_SPARSE_SPLITS + sp) * GQA_GROUP + sg_id;

                if (lo >= hi) {
                    if (lid == 0) {
                        part_ml[row * 2 + 0] = -1e30f;
                        part_ml[row * 2 + 1] = 0.0f;
                    }
                    float * dst = part_o + static_cast<size_t>(row) * HEAD_DIM;
                    for (int c = 0; c < 16; ++c) {
                        dst[c * SG_SIZE + lid] = 0.0f;
                    }
                    return;
                }

                auto slm_kv_ptr = slm_kv.template get_multi_ptr<sycl::access::decorated::no>().get();
                auto slm_s_ptr  = slm_s.template get_multi_ptr<sycl::access::decorated::no>().get();

                float q_reg[16];
                const float * q_ptr = q_in + static_cast<size_t>(kvh * GQA_GROUP + sg_id) * HEAD_DIM;
                #pragma unroll
                for (int c = 0; c < 16; ++c) {
                    q_reg[c] = q_ptr[c * SG_SIZE + lid];
                }

                float o_reg[16]{};
                float m_max = -1e30f;
                float l_sum = 0.0f;

                const int k_row = tid >> 5; // 0..ROWS_PER_PASS-1
                const int d8    = tid & 31; // 32 lanes x 8 halves = one 256-half row

                for (int32_t j0 = lo; j0 < hi; j0 += KV_TILE) {
                    const int32_t cnt = sycl::min(KV_TILE, hi - j0);
                    for (int r = k_row; r < cnt; r += ROWS_PER_PASS) {
                        const int32_t p = sel_pos[j0 + r];
                        const sycl::uint4 * src4 = reinterpret_cast<const sycl::uint4 *>(kv.k_row(p, kvh));
                        reinterpret_cast<sycl::uint4 *>(slm_kv_ptr)[r * 32 + d8] = src4[d8];
                    }
                    sycl::group_barrier(item.get_group());

                    float tile_max = -1e30f;
                    for (int k = 0; k < cnt; ++k) {
                        float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
                        const sycl::half * krow = slm_kv_ptr + k * HEAD_DIM;
                        #pragma unroll
                        for (int c = 0; c < 16; c += 4) {
                            d0 = sycl::fma(q_reg[c + 0], static_cast<float>(krow[(c + 0) * SG_SIZE + lid]), d0);
                            d1 = sycl::fma(q_reg[c + 1], static_cast<float>(krow[(c + 1) * SG_SIZE + lid]), d1);
                            d2 = sycl::fma(q_reg[c + 2], static_cast<float>(krow[(c + 2) * SG_SIZE + lid]), d2);
                            d3 = sycl::fma(q_reg[c + 3], static_cast<float>(krow[(c + 3) * SG_SIZE + lid]), d3);
                        }
                        const float dot = (d0 + d1) + (d2 + d3);
                        const float s = sycl::reduce_over_group(sg, dot, sycl::plus<float>()) * kq_scale;
                        if (lid == 0) {
                            slm_s_ptr[sg_id * KV_TILE + k] = s;
                        }
                        if (s > tile_max) tile_max = s;
                    }

                    const float old_max = m_max;
                    const float new_max = sycl::fmax(old_max, tile_max);
                    const float alpha   = (j0 > lo) ? sycl::exp(old_max - new_max) : 0.0f;
                    l_sum *= alpha;
                    #pragma unroll
                    for (int c = 0; c < 16; ++c) {
                        o_reg[c] *= alpha;
                    }
                    sycl::group_barrier(sg);
                    float p_lane = 0.0f;
                    if (lid < cnt) {
                        p_lane = sycl::exp(slm_s_ptr[sg_id * KV_TILE + lid] - new_max);
                        slm_s_ptr[sg_id * KV_TILE + lid] = p_lane;
                    }
                    l_sum += sycl::reduce_over_group(sg, p_lane, sycl::plus<float>());
                    m_max = new_max;
                    sycl::group_barrier(item.get_group());

                    for (int r = k_row; r < cnt; r += ROWS_PER_PASS) {
                        const int32_t p = sel_pos[j0 + r];
                        const sycl::uint4 * src4 = reinterpret_cast<const sycl::uint4 *>(kv.v_row(p, kvh));
                        reinterpret_cast<sycl::uint4 *>(slm_kv_ptr)[r * 32 + d8] = src4[d8];
                    }
                    sycl::group_barrier(item.get_group());

                    for (int k = 0; k < cnt; ++k) {
                        const float p = slm_s_ptr[sg_id * KV_TILE + k];
                        #pragma unroll
                        for (int c = 0; c < 16; ++c) {
                            const int32_t d = c * SG_SIZE + lid;
                            o_reg[c] = sycl::fma(p, static_cast<float>(slm_kv_ptr[k * HEAD_DIM + d]), o_reg[c]);
                        }
                    }
                    sycl::group_barrier(item.get_group());
                }

                if (lid == 0) {
                    part_ml[row * 2 + 0] = m_max;
                    part_ml[row * 2 + 1] = l_sum;
                }
                float * dst = part_o + static_cast<size_t>(row) * HEAD_DIM;
                #pragma unroll
                for (int c = 0; c < 16; ++c) {
                    dst[c * SG_SIZE + lid] = o_reg[c];
                }
            });
    });
}

inline void launch_qsa_decode_attn_sel_t1(
        sycl::queue & q,
        const float * q_in,
        const uint16_t * k_fp16_all,
        const uint16_t * v_fp16_all,
        const int32_t * sel_pos,
        const int32_t * n_sel_dev,
        float * part_o,
        float * part_ml,
        int32_t n_sel_scalar,
        const int32_t * pos_dev) {
    (void)pos_dev;
    QsaKvSource kv{};
    kv.k_stage = k_fp16_all;
    kv.v_stage = v_fp16_all;
    launch_qsa_decode_attn_sel_t1_kv(q, q_in, kv, sel_pos, n_sel_dev, part_o, part_ml, n_sel_scalar);
}

// Two-token sparse flash-decoding attention for MTP verification up to 256K.
// Grid: 2 * N_KV_HEADS * QSA_SPARSE_SPLITS work-groups (256 WGs x 128 threads), one token's
// independent selected position list sel_pos[tok] per half of the grid.
// Output layout matches launch_qsa_verify_attn_merge_t2<QSA_SPARSE_SPLITS>.
inline void launch_qsa_verify_attn_sel_t2(
        sycl::queue & q,
        const float * q0_in,
        const float * q1_in,
        QsaKvSource kv,
        const int32_t * sel_pos,   // [2][QSA_SEL_MAX]
        const int32_t * n_sel_dev, // [2]
        float * part_o,            // [2][N_KV_HEADS * QSA_SPARSE_SPLITS * GQA_GROUP][HEAD_DIM]
        float * part_ml) {         // [2][N_KV_HEADS * QSA_SPARSE_SPLITS * GQA_GROUP][2]
    constexpr int KV_TILE = 16;
    constexpr int ROWS_PER_PASS = WG_SIZE / 32; // 4
    constexpr int T2_SPARSE_ROWS = N_KV_HEADS * QSA_SPARSE_SPLITS * GQA_GROUP;
    const float kq_scale = 1.0f / sycl::sqrt(static_cast<float>(HEAD_DIM));

    q.submit([&](sycl::handler & h) {
        sycl::local_accessor<sycl::half, 1> slm_kv(sycl::range<1>(KV_TILE * HEAD_DIM), h);
        sycl::local_accessor<float, 1>      slm_s(sycl::range<1>(GQA_GROUP * KV_TILE), h);

        h.parallel_for(
            sycl::nd_range<1>(static_cast<size_t>(2 * N_KV_HEADS * QSA_SPARSE_SPLITS) * WG_SIZE, WG_SIZE),
            [=](sycl::nd_item<1> item) [[sycl::reqd_sub_group_size(SG_SIZE)]] {
                auto sg = item.get_sub_group();
                const int32_t wg_all = static_cast<int32_t>(item.get_group(0));
                const int32_t tok    = wg_all / (N_KV_HEADS * QSA_SPARSE_SPLITS);
                const int32_t w      = wg_all % (N_KV_HEADS * QSA_SPARSE_SPLITS);
                const int32_t kvh    = w / QSA_SPARSE_SPLITS;
                const int32_t sp     = w % QSA_SPARSE_SPLITS;
                const int32_t n_sel  = n_sel_dev[tok];
                const int32_t lo     = static_cast<int32_t>((static_cast<int64_t>(n_sel) * sp) / QSA_SPARSE_SPLITS);
                const int32_t hi     = static_cast<int32_t>((static_cast<int64_t>(n_sel) * (sp + 1)) / QSA_SPARSE_SPLITS);
                const int tid   = static_cast<int>(item.get_local_id(0));
                const int sg_id = tid / SG_SIZE; // 0..GQA_GROUP-1
                const int lid   = static_cast<int>(sg.get_local_id()[0]);
                const int32_t row = tok * T2_SPARSE_ROWS + (kvh * QSA_SPARSE_SPLITS + sp) * GQA_GROUP + sg_id;

                if (lo >= hi) {
                    if (lid == 0) {
                        part_ml[row * 2 + 0] = -1e30f;
                        part_ml[row * 2 + 1] = 0.0f;
                    }
                    float * dst = part_o + static_cast<size_t>(row) * HEAD_DIM;
                    for (int c = 0; c < 16; ++c) {
                        dst[c * SG_SIZE + lid] = 0.0f;
                    }
                    return;
                }

                auto slm_kv_ptr = slm_kv.template get_multi_ptr<sycl::access::decorated::no>().get();
                auto slm_s_ptr  = slm_s.template get_multi_ptr<sycl::access::decorated::no>().get();
                const int32_t * sp_tok = sel_pos + static_cast<size_t>(tok) * QSA_SEL_MAX;

                float q_reg[16];
                const float * q_ptr = (tok == 0 ? q0_in : q1_in)
                    + static_cast<size_t>(kvh * GQA_GROUP + sg_id) * HEAD_DIM;
                #pragma unroll
                for (int c = 0; c < 16; ++c) {
                    q_reg[c] = q_ptr[c * SG_SIZE + lid];
                }

                float o_reg[16]{};
                float m_max = -1e30f;
                float l_sum = 0.0f;

                const int k_row = tid >> 5;
                const int d8    = tid & 31;

                for (int32_t j0 = lo; j0 < hi; j0 += KV_TILE) {
                    const int32_t cnt = sycl::min(KV_TILE, hi - j0);
                    for (int r = k_row; r < cnt; r += ROWS_PER_PASS) {
                        const int32_t p = sp_tok[j0 + r];
                        const sycl::uint4 * src4 = reinterpret_cast<const sycl::uint4 *>(kv.k_row(p, kvh));
                        reinterpret_cast<sycl::uint4 *>(slm_kv_ptr)[r * 32 + d8] = src4[d8];
                    }
                    sycl::group_barrier(item.get_group());

                    float tile_max = -1e30f;
                    for (int k = 0; k < cnt; ++k) {
                        float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
                        const sycl::half * krow = slm_kv_ptr + k * HEAD_DIM;
                        #pragma unroll
                        for (int c = 0; c < 16; c += 4) {
                            d0 = sycl::fma(q_reg[c + 0], static_cast<float>(krow[(c + 0) * SG_SIZE + lid]), d0);
                            d1 = sycl::fma(q_reg[c + 1], static_cast<float>(krow[(c + 1) * SG_SIZE + lid]), d1);
                            d2 = sycl::fma(q_reg[c + 2], static_cast<float>(krow[(c + 2) * SG_SIZE + lid]), d2);
                            d3 = sycl::fma(q_reg[c + 3], static_cast<float>(krow[(c + 3) * SG_SIZE + lid]), d3);
                        }
                        const float dot = (d0 + d1) + (d2 + d3);
                        const float s = sycl::reduce_over_group(sg, dot, sycl::plus<float>()) * kq_scale;
                        if (lid == 0) {
                            slm_s_ptr[sg_id * KV_TILE + k] = s;
                        }
                        if (s > tile_max) tile_max = s;
                    }

                    const float old_max = m_max;
                    const float new_max = sycl::fmax(old_max, tile_max);
                    const float alpha   = (j0 > lo) ? sycl::exp(old_max - new_max) : 0.0f;
                    l_sum *= alpha;
                    #pragma unroll
                    for (int c = 0; c < 16; ++c) {
                        o_reg[c] *= alpha;
                    }
                    sycl::group_barrier(sg);
                    float p_lane = 0.0f;
                    if (lid < cnt) {
                        p_lane = sycl::exp(slm_s_ptr[sg_id * KV_TILE + lid] - new_max);
                        slm_s_ptr[sg_id * KV_TILE + lid] = p_lane;
                    }
                    l_sum += sycl::reduce_over_group(sg, p_lane, sycl::plus<float>());
                    m_max = new_max;
                    sycl::group_barrier(item.get_group());

                    for (int r = k_row; r < cnt; r += ROWS_PER_PASS) {
                        const int32_t p = sp_tok[j0 + r];
                        const sycl::uint4 * src4 = reinterpret_cast<const sycl::uint4 *>(kv.v_row(p, kvh));
                        reinterpret_cast<sycl::uint4 *>(slm_kv_ptr)[r * 32 + d8] = src4[d8];
                    }
                    sycl::group_barrier(item.get_group());

                    for (int k = 0; k < cnt; ++k) {
                        const float p = slm_s_ptr[sg_id * KV_TILE + k];
                        #pragma unroll
                        for (int c = 0; c < 16; ++c) {
                            const int32_t d = c * SG_SIZE + lid;
                            o_reg[c] = sycl::fma(p, static_cast<float>(slm_kv_ptr[k * HEAD_DIM + d]), o_reg[c]);
                        }
                    }
                    sycl::group_barrier(item.get_group());
                }

                if (lid == 0) {
                    part_ml[row * 2 + 0] = m_max;
                    part_ml[row * 2 + 1] = l_sum;
                }
                float * dst = part_o + static_cast<size_t>(row) * HEAD_DIM;
                #pragma unroll
                for (int c = 0; c < 16; ++c) {
                    dst[c * SG_SIZE + lid] = o_reg[c];
                }
            });
    });
}

// Sub-group transpose reduction: lane l of the result holds sum over the 16 lanes of v[l].
// 15 exchanges instead of 16 separate 4-step reductions.
// Sparse flash-decoding attention of one or two query rows over their position lists.
// Each work-group (token, KV head, split) gathers a tile of 16 K and V rows into local memory
// with a single barrier. Every lane owns 16 contiguous head dims and reads them with two
// 16-byte loads per row; the eight sub-groups are the eight query heads of the KV head. The
// tile's 16 scores stay in registers. Partial layout as launch_qsa_verify_attn_sel_t2 with
// SPLITS splits; merge with launch_qsa_attn_merge_v2.
template <int NT, int SPLITS, int KV_TILE = 16>
inline void launch_qsa_attn_sel_v3(
        sycl::queue & q,
        const float * q0_in,
        const float * q1_in,
        QsaKvSource kv,
        const int32_t * sel_pos,   // [NT][QSA_SEL_MAX]
        const int32_t * n_sel_dev, // [NT]
        float * part_o,            // [NT][N_KV_HEADS * SPLITS * GQA_GROUP][HEAD_DIM]
        float * part_ml,           // [NT][N_KV_HEADS * SPLITS * GQA_GROUP][2]
        int32_t n_tok = NT) {      // NT == 0: n_tok tokens, token t's query at q0_in + t * Q row
    static_assert(KV_TILE % 4 == 0 && KV_TILE <= 16);
    if (n_tok <= 0) return;
    constexpr int ROWS = N_KV_HEADS * SPLITS * GQA_GROUP;
    constexpr int ROW_U4 = HEAD_DIM / 8; // 32 uint4 per K or V row of one KV head
    static_assert(SG_SIZE == 16 && WG_SIZE == 128 && HEAD_DIM == 256);
    const float kq_scale = 1.0f / sycl::sqrt(static_cast<float>(HEAD_DIM));

    q.submit([&](sycl::handler & h) {
        sycl::local_accessor<sycl::uint4, 1> slm_k(sycl::range<1>(KV_TILE * ROW_U4), h);
        sycl::local_accessor<sycl::uint4, 1> slm_v(sycl::range<1>(KV_TILE * ROW_U4), h);

        h.parallel_for(
            sycl::nd_range<1>(static_cast<size_t>(n_tok * N_KV_HEADS * SPLITS) * WG_SIZE, WG_SIZE),
            [=](sycl::nd_item<1> item) [[sycl::reqd_sub_group_size(SG_SIZE)]] {
                auto sg = item.get_sub_group();
                const int32_t wg_all = static_cast<int32_t>(item.get_group(0));
                const int32_t tok    = wg_all / (N_KV_HEADS * SPLITS);
                const int32_t w      = wg_all % (N_KV_HEADS * SPLITS);
                const int32_t kvh    = w / SPLITS;
                const int32_t sp     = w % SPLITS;
                const int32_t n_sel  = n_sel_dev[tok];
                const int32_t lo     = static_cast<int32_t>((static_cast<int64_t>(n_sel) * sp) / SPLITS);
                const int32_t hi     = static_cast<int32_t>((static_cast<int64_t>(n_sel) * (sp + 1)) / SPLITS);
                const int tid   = static_cast<int>(item.get_local_id(0));
                const int sg_id = tid / SG_SIZE;
                const int lid   = static_cast<int>(sg.get_local_id()[0]);
                const int32_t row = tok * ROWS + (kvh * SPLITS + sp) * GQA_GROUP + sg_id;
                float * dst = part_o + static_cast<size_t>(row) * HEAD_DIM + lid * 16;

                if (lo >= hi) {
                    if (lid == 0) {
                        part_ml[row * 2 + 0] = -1e30f;
                        part_ml[row * 2 + 1] = 0.0f;
                    }
                    #pragma unroll
                    for (int i = 0; i < 16; ++i) dst[i] = 0.0f;
                    return;
                }

                sycl::uint4 * kt = slm_k.template get_multi_ptr<sycl::access::decorated::no>().get();
                sycl::uint4 * vt = slm_v.template get_multi_ptr<sycl::access::decorated::no>().get();
                const int32_t * sp_tok = sel_pos + static_cast<size_t>(tok) * QSA_SEL_MAX;

                float q_reg[16];
                {
                    const sycl::float4 * q4 = reinterpret_cast<const sycl::float4 *>(
                        (NT == 0 ? q0_in + static_cast<size_t>(tok) * N_Q_HEADS * HEAD_DIM : tok == 0 ? q0_in : q1_in)
                        + static_cast<size_t>(kvh * GQA_GROUP + sg_id) * HEAD_DIM + lid * 16);
                    #pragma unroll
                    for (int v = 0; v < 4; ++v) {
                        const sycl::float4 x = q4[v];
                        q_reg[v * 4 + 0] = x.x() * kq_scale;
                        q_reg[v * 4 + 1] = x.y() * kq_scale;
                        q_reg[v * 4 + 2] = x.z() * kq_scale;
                        q_reg[v * 4 + 3] = x.w() * kq_scale;
                    }
                }

                float o_reg[16]{};
                float m_max = -1e30f;
                float l_sum = 0.0f;
                const int k_row = tid >> 5;  // 0..3
                const int d8    = tid & 31;
                const int32_t cp0 = (kv.cur_n >= 1 && kv.cur_pos_dev) ? kv.cur_pos_dev[0] : -1;
                const int32_t cp1 = (kv.cur_n >= 2 && kv.cur_pos_dev) ? kv.cur_pos_dev[1] : -1;


                auto halves = [](const sycl::uint4 & u, float * out) {
                    const uint32_t w4[4] = {u.x(), u.y(), u.z(), u.w()};
                    #pragma unroll
                    for (int i = 0; i < 4; ++i) {
                        out[2 * i + 0] = static_cast<float>(sycl::bit_cast<sycl::half>(static_cast<uint16_t>(w4[i] & 0xFFFFu)));
                        out[2 * i + 1] = static_cast<float>(sycl::bit_cast<sycl::half>(static_cast<uint16_t>(w4[i] >> 16)));
                    }
                };

                for (int32_t j0 = lo; j0 < hi; j0 += KV_TILE) {
                    const int32_t cnt = sycl::min(KV_TILE, hi - j0);
                    #pragma unroll
                    for (int r4 = 0; r4 < KV_TILE; r4 += 4) {
                        const int r = r4 + k_row;
                        if (r < cnt) {
                            const int32_t p = sp_tok[j0 + r];
                            sycl::uint4 ku, vu;
                            kv.load_kv_u4(p, kvh, cp0, cp1, d8, ku, vu);
                            kt[r * ROW_U4 + d8] = ku;
                            vt[r * ROW_U4 + d8] = vu;
                        }
                    }
                    sycl::group_barrier(item.get_group());

                    float s[KV_TILE];
                    float tile_max = -1e30f;
                    #pragma unroll
                    for (int k = 0; k < KV_TILE; ++k) {
                        s[k] = -1e30f;
                        if (k < cnt) {
                            float kf[16];
                            halves(kt[k * ROW_U4 + lid * 2 + 0], kf);
                            halves(kt[k * ROW_U4 + lid * 2 + 1], kf + 8);
                            float d0 = 0.0f, d1 = 0.0f;
                            #pragma unroll
                            for (int i = 0; i < 16; i += 2) {
                                d0 = sycl::fma(q_reg[i + 0], kf[i + 0], d0);
                                d1 = sycl::fma(q_reg[i + 1], kf[i + 1], d1);
                            }
                            s[k] = sycl::reduce_over_group(sg, d0 + d1, sycl::plus<float>());
                            tile_max = sycl::fmax(tile_max, s[k]);
                        }
                    }
                    const float new_max = sycl::fmax(m_max, tile_max);
                    const float alpha   = (j0 > lo) ? sycl::exp(m_max - new_max) : 0.0f;
                    m_max = new_max;
                    float psum = 0.0f;
                    #pragma unroll
                    for (int i = 0; i < 16; ++i) o_reg[i] *= alpha;
                    #pragma unroll
                    for (int k = 0; k < KV_TILE; ++k) {
                        if (k < cnt) {
                            const float pk = sycl::exp(s[k] - new_max);
                            psum += pk;
                            float vf[16];
                            halves(vt[k * ROW_U4 + lid * 2 + 0], vf);
                            halves(vt[k * ROW_U4 + lid * 2 + 1], vf + 8);
                            #pragma unroll
                            for (int i = 0; i < 16; ++i) o_reg[i] = sycl::fma(pk, vf[i], o_reg[i]);
                        }
                    }
                    l_sum = l_sum * alpha + psum;
                    sycl::group_barrier(item.get_group());
                }

                if (lid == 0) {
                    part_ml[row * 2 + 0] = m_max;
                    part_ml[row * 2 + 1] = l_sum;
                }
                sycl::float4 * d4 = reinterpret_cast<sycl::float4 *>(dst);
                #pragma unroll
                for (int v = 0; v < 4; ++v) d4[v] = sycl::float4(o_reg[v * 4], o_reg[v * 4 + 1], o_reg[v * 4 + 2], o_reg[v * 4 + 3]);
            });
    });
}

// Log-sum-exp merge of the per-split partials for NT tokens, gate, float KQV and q8_1.
// One work-group per (token, query head); its 8 sub-groups each fold SPLITS/8 splits with
// 16 contiguous dims per lane, then the work-group sums the 8 partial rows in a fixed order.
template <int NT, int SPLITS>
inline void launch_qsa_attn_merge_v2(
        sycl::queue & q,
        const float * part_o,
        const float * part_ml,
        const float * gate0_in,
        const float * gate1_in,
        float * kqv_out,
        BlockQ8_1 * kqv_q8_out,
        int32_t n_tok = NT) {      // NT == 0: n_tok tokens, token t's gate at gate0_in + t * Q row
    constexpr int ROWS = N_KV_HEADS * SPLITS * GQA_GROUP;
    constexpr int PER_SG = SPLITS / SGS_PER_WG;
    if (n_tok <= 0) return;
    static_assert(SPLITS % SGS_PER_WG == 0 && PER_SG <= SG_SIZE && HEAD_DIM == 16 * SG_SIZE);
    q.submit([&](sycl::handler & h) {
        sycl::local_accessor<float, 1> slm_o(sycl::range<1>(SGS_PER_WG * HEAD_DIM), h);
        sycl::local_accessor<float, 1> slm_m(sycl::range<1>(SPLITS + 2 * SGS_PER_WG), h);
        sycl::local_accessor<float, 1> slm_out(sycl::range<1>(HEAD_DIM + SGS_PER_WG * 32), h);
        h.parallel_for(
            sycl::nd_range<1>(static_cast<size_t>(n_tok * N_Q_HEADS) * WG_SIZE, WG_SIZE),
            [=](sycl::nd_item<1> item) [[sycl::reqd_sub_group_size(SG_SIZE)]] {
                auto sg = item.get_sub_group();
                auto grp = item.get_group();
                const int32_t w   = static_cast<int32_t>(item.get_group(0));
                const int32_t t   = w / N_Q_HEADS;
                const int32_t qh  = w % N_Q_HEADS;
                const int32_t kvh = qh / GQA_GROUP;
                const int32_t gh  = qh % GQA_GROUP;
                const int tid = static_cast<int>(item.get_local_id(0));
                const int sgi = tid / SG_SIZE;
                const int lid = static_cast<int>(sg.get_local_id()[0]);
                auto so  = slm_o.template get_multi_ptr<sycl::access::decorated::no>().get();
                auto sm  = slm_m.template get_multi_ptr<sycl::access::decorated::no>().get();
                auto out = slm_out.template get_multi_ptr<sycl::access::decorated::no>().get();
                const int32_t row_base = t * ROWS + kvh * SPLITS * GQA_GROUP + gh;

                // Global max and sum over all splits (every sub-group computes it redundantly).
                float m = -1e30f;
                float ml_m[(SPLITS + SG_SIZE - 1) / SG_SIZE], ml_l[(SPLITS + SG_SIZE - 1) / SG_SIZE];
                #pragma unroll
                for (int i = 0; i < (SPLITS + SG_SIZE - 1) / SG_SIZE; ++i) {
                    const int spl = i * SG_SIZE + lid;
                    ml_m[i] = -1e30f; ml_l[i] = 0.0f;
                    if (spl < SPLITS) {
                        const int32_t r = row_base + spl * GQA_GROUP;
                        ml_m[i] = part_ml[r * 2 + 0];
                        ml_l[i] = part_ml[r * 2 + 1];
                    }
                    m = sycl::fmax(m, ml_m[i]);
                }
                m = sycl::reduce_over_group(sg, m, sycl::maximum<float>());
                float l = 0.0f;
                #pragma unroll
                for (int i = 0; i < (SPLITS + SG_SIZE - 1) / SG_SIZE; ++i) {
                    const int spl = i * SG_SIZE + lid;
                    const float wgt = sycl::exp(ml_m[i] - m);
                    l = sycl::fma(ml_l[i], wgt, l);
                    if (sgi == 0 && spl < SPLITS) sm[spl] = wgt;
                }
                l = sycl::reduce_over_group(sg, l, sycl::plus<float>());
                sycl::group_barrier(grp);

                float acc[16]{};
                #pragma unroll
                for (int i = 0; i < PER_SG; ++i) {
                    const int spl = sgi * PER_SG + i;
                    const float wgt = sm[spl];
                    const sycl::float4 * src = reinterpret_cast<const sycl::float4 *>(
                        part_o + static_cast<size_t>(row_base + spl * GQA_GROUP) * HEAD_DIM) + lid * 4;
                    #pragma unroll
                    for (int v = 0; v < 4; ++v) {
                        const sycl::float4 x = src[v];
                        acc[v * 4 + 0] = sycl::fma(wgt, x.x(), acc[v * 4 + 0]);
                        acc[v * 4 + 1] = sycl::fma(wgt, x.y(), acc[v * 4 + 1]);
                        acc[v * 4 + 2] = sycl::fma(wgt, x.z(), acc[v * 4 + 2]);
                        acc[v * 4 + 3] = sycl::fma(wgt, x.w(), acc[v * 4 + 3]);
                    }
                }
                #pragma unroll
                for (int i = 0; i < 16; ++i) so[sgi * HEAD_DIM + lid * 16 + i] = acc[i];
                sycl::group_barrier(grp);

                const float inv_l = (l > 0.0f) ? (1.0f / l) : 0.0f;
                const float * g_in = (NT == 0 ? gate0_in + static_cast<size_t>(t) * N_Q_HEADS * HEAD_DIM
                                              : t == 0 ? gate0_in : gate1_in) + static_cast<size_t>(qh) * HEAD_DIM;
                float * oh = kqv_out + (static_cast<size_t>(t) * N_Q_HEADS + qh) * HEAD_DIM;
                #pragma unroll
                for (int i = 0; i < HEAD_DIM / WG_SIZE; ++i) {
                    const int d = tid * (HEAD_DIM / WG_SIZE) + i;
                    float o = 0.0f;
                    #pragma unroll
                    for (int g = 0; g < SGS_PER_WG; ++g) o += so[g * HEAD_DIM + d];
                    const float v = (o * inv_l) * sigmoid_dev(g_in[d]);
                    oh[d] = v;
                    out[d] = v;
                }
                if (kqv_q8_out) {
                    sycl::group_barrier(grp);
                    const int blk = sgi;
                    float * tmp = out + HEAD_DIM + blk * 32;
                    tmp[lid]      = out[blk * 32 + lid];
                    tmp[16 + lid] = out[blk * 32 + 16 + lid];
                    sycl::group_barrier(sg);
                    quantize_block_q8_1_sg16(
                        sg, lid, tmp[lid * 2], tmp[lid * 2 + 1],
                        kqv_q8_out + (static_cast<size_t>(t) * N_Q_HEADS + qh) * (HEAD_DIM / 32) + blk);
                }
            });
    });
}

// Production sparse attention of the decode graph (NT = 1), the verification graph (NT = 2)
// and the GPU draft. Eight-row tiles keep enough work-groups resident per Xe core.
inline constexpr int QSA_SPARSE_TILE = 8;

template <int NT>
inline void launch_qsa_sparse_attn(sycl::queue & q, const float * q0_in, const float * q1_in, QsaKvSource kv,
                                   const int32_t * sel_pos, const int32_t * n_sel_dev,
                                   float * part_o, float * part_ml) {
    launch_qsa_attn_sel_v3<NT, QSA_SPARSE_SPLITS, QSA_SPARSE_TILE>(q, q0_in, q1_in, kv, sel_pos, n_sel_dev, part_o, part_ml);
}

template <int NT>
inline void launch_qsa_sparse_merge(sycl::queue & q, const float * part_o, const float * part_ml,
                                    const float * gate0_in, const float * gate1_in,
                                    float * kqv_out, BlockQ8_1 * kqv_q8_out) {
    launch_qsa_attn_merge_v2<NT, QSA_SPARSE_SPLITS>(q, part_o, part_ml, gate0_in, gate1_in, kqv_out, kqv_q8_out);
}

// Copies the selected, committed host-page blocks of NT query rows into the 4-way set
// associative VRAM block cache of kv before the sparse attention reads them. Consecutive
// steps select mostly the same blocks, so only new blocks cross PCIe. A block qualifies when
// it starts at or beyond the VRAM stage and ends before pos_dev[0]: its host rows are final.
// Ways whose block is wanted again stay; new blocks take the other ways, and a set with more
// than four wanted blocks leaves the rest on the host. Work-group g owns the sets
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
                // All committed blocks are still in VRAM (stage + grow pages): skip SLM setup, barriers, and block scans.
                const int32_t vrows = kv.vram_rows_dev ? *kv.vram_rows_dev : kv.stage_rows;
                if (pos0 < vrows + IDX_KPOOL) return;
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
                    const int32_t vr = kv.vram_rows_dev ? *kv.vram_rows_dev : kv.stage_rows;
                    if (first < vr || first + IDX_KPOOL > pos0) continue;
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
                const size_t k_row_bytes = kv.i8_pages ? QSA_I8_ROW_BYTES : (static_cast<size_t>(N_KV_HEADS) * HEAD_DIM * sizeof(uint16_t));
                const size_t v_row_bytes = (kv.i8_pages && kv.v4_pages) ? QSA_V4_ROW_BYTES : k_row_bytes;
                const int32_t k_u4 = static_cast<int32_t>(IDX_KPOOL * k_row_bytes / sizeof(sycl::uint4));
                const int32_t v_u4 = static_cast<int32_t>(IDX_KPOOL * v_row_bytes / sizeof(sycl::uint4));
                const int32_t tot_u4 = k_u4 + v_u4;
                for (int32_t j = tid; j < n_jobs * tot_u4; j += FILL_WG) {
                    const int32_t e = j / tot_u4;
                    const int32_t r = j % tot_u4;
                    const bool is_v = r >= k_u4;
                    const int32_t u = is_v ? (r - k_u4) : r;
                    const size_t rb = is_v ? v_row_bytes : k_row_bytes;
                    const int32_t slot = jobs[2 * e];
                    const int32_t first = jobs[2 * e + 1] * IDX_KPOOL;
                    const uint8_t * page = reinterpret_cast<const uint8_t *>((is_v ? kv.v_pages : kv.k_pages)[first / KV_PAGE_TOKENS]);
                    const sycl::uint4 * src = reinterpret_cast<const sycl::uint4 *>(
                        page + static_cast<size_t>(first % KV_PAGE_TOKENS) * rb);
                    sycl::uint4 * dst = reinterpret_cast<sycl::uint4 *>(
                        reinterpret_cast<uint8_t *>(is_v ? cache_v : cache_k) + static_cast<size_t>(slot) * IDX_KPOOL * rb);
                    dst[u] = src[u];
                }
                sycl::group_barrier(grp);
                for (int32_t e = tid; e < n_jobs; e += FILL_WG) cache_tags[jobs[2 * e]] = jobs[2 * e + 1];
            });
    });
}


// Prefill sibling of launch_qsa_host_cache_fill: samples up to 4 evenly-spaced tokens in a
// prefill idx_score_chunk (cnt <= 128) and pulls their selected host-page KV blocks into the
// already-allocated VRAM hcache ONCE over PCIe before all cnt tokens run launch_qsa_attn_sel_v3.
// Eliminates redundant PCIe reads across consecutive prefill tokens beyond the VRAM KV window
// and leaves hcache prewarmed for the first decode step. Bit-exact with direct host-page reads.
inline void launch_qsa_host_cache_fill_pf(
        sycl::queue & q,
        const int32_t * sel_blocks, // [cnt][IDX_TOP_BLOCKS]
        int32_t cnt,
        int32_t pos_base,
        QsaKvSource kv,
        uint16_t * cache_k,
        uint16_t * cache_v,
        int32_t * cache_tags) {
    if (cnt <= 0) return;
    constexpr int MAX_FILL_WGS = 64;
    constexpr int FILL_WG = 128;
    constexpr int WAYS = QSA_HCACHE_WAYS;
    constexpr int WANT = 2 * QSA_HCACHE_WAYS;
    const int32_t n_sets = kv.cache_blocks / WAYS;
    if (n_sets <= 0) return;
    static const int32_t samp_cfg = [] {
        const char * v = std::getenv("QWEN4_PF_HC_SAMP");
        const int x = v ? std::atoi(v) : 4;
        return std::clamp(x, 1, 32);
    }();
    const int32_t n_samp = std::min<int32_t>(cnt, samp_cfg);
    const int32_t n_ent  = n_samp * IDX_TOP_BLOCKS;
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
                const int32_t pos_hi = pos_base + cnt - 1;
                const int32_t vrows = kv.vram_rows_dev ? *kv.vram_rows_dev : kv.stage_rows;
                if (pos_hi < vrows + IDX_KPOOL) return;
                auto grp = item.get_group();
                const int wg  = static_cast<int>(item.get_group(0));
                const int tid = static_cast<int>(item.get_local_id(0));
                int32_t * cnt_s = slm_cnt.template get_multi_ptr<sycl::access::decorated::no>().get();
                int32_t * want  = slm_want.template get_multi_ptr<sycl::access::decorated::no>().get();
                int32_t * jobs  = slm_jobs.template get_multi_ptr<sycl::access::decorated::no>().get();
                const int32_t set_mask = n_sets - 1;
                for (int i = tid; i < local_sets; i += FILL_WG) cnt_s[i] = 0;
                if (tid == 0) jobs[2 * local_sets * WAYS] = 0;
                sycl::group_barrier(grp);
                for (int i = tid; i < n_ent; i += FILL_WG) {
                    const int s_idx = i / IDX_TOP_BLOCKS;
                    const int k_idx = i % IDX_TOP_BLOCKS;
                    const int32_t t = (n_samp <= 1) ? 0 : (s_idx * (cnt - 1)) / (n_samp - 1);
                    const int32_t pos_t = pos_base + t;
                    if ((pos_t + 1) / IDX_KPOOL <= IDX_TOP_BLOCKS) continue;
                    const int32_t b = sel_blocks[static_cast<size_t>(t) * IDX_TOP_BLOCKS + k_idx];
                    const int32_t first = b * IDX_KPOOL;
                    if (first < vrows || first + IDX_KPOOL > pos_t) continue;
                    const int32_t set = b & set_mask;
                    if ((set & wg_mask) != wg) continue;
                    const int32_t ls = set / fill_wgs;
                    const int32_t k = LocalInt(cnt_s[ls]).fetch_add(1);
                    if (k < WANT) want[ls * WANT + k] = b;
                }
                sycl::group_barrier(grp);
                for (int32_t ls = tid; ls < local_sets; ls += FILL_WG) {
                    const int32_t set = ls * fill_wgs + wg;
                    if (set >= n_sets) continue;
                    const int32_t n = sycl::min(cnt_s[ls], WANT);
                    if (n == 0) continue;
                    int32_t tag[WAYS], age[WAYS];
                    bool keep[WAYS];
                    int32_t * ages = cache_tags + n_sets * WAYS;
                    for (int w = 0; w < WAYS; ++w) {
                        tag[w] = cache_tags[set * WAYS + w];
                        age[w] = ages[set * WAYS + w];
                        keep[w] = false;
                        for (int k = 0; k < n; ++k) keep[w] = keep[w] || want[ls * WANT + k] == tag[w];
                        if (keep[w]) ages[set * WAYS + w] = pos_hi;
                    }
                    for (int k = 0; k < n; ++k) {
                        const int32_t b = want[ls * WANT + k];
                        bool present = false;
                        for (int w = 0; w < WAYS; ++w) present = present || tag[w] == b;
                        if (present) continue;
                        int fw = -1;
                        for (int w = 0; w < WAYS; ++w) {
                            if (keep[w]) continue;
                            if (fw < 0 || (tag[w] < 0) > (tag[fw] < 0) ||
                                ((tag[w] < 0) == (tag[fw] < 0) && age[w] < age[fw])) fw = w;
                        }
                        if (fw < 0) break;
                        keep[fw] = true;
                        tag[fw] = b;
                        ages[set * WAYS + fw] = pos_hi;
                        const int32_t j = LocalInt(jobs[2 * local_sets * WAYS]).fetch_add(1);
                        jobs[2 * j] = set * WAYS + fw;
                        jobs[2 * j + 1] = b;
                        cache_tags[set * WAYS + fw] = -1;
                    }
                }
                sycl::group_barrier(grp);
                const int32_t n_jobs = jobs[2 * local_sets * WAYS];
                if (n_jobs == 0) return;
                const size_t k_row_bytes = kv.i8_pages ? QSA_I8_ROW_BYTES : (static_cast<size_t>(N_KV_HEADS) * HEAD_DIM * sizeof(uint16_t));
                const size_t v_row_bytes = (kv.i8_pages && kv.v4_pages) ? QSA_V4_ROW_BYTES : k_row_bytes;
                const int32_t k_u4 = static_cast<int32_t>(IDX_KPOOL * k_row_bytes / sizeof(sycl::uint4));
                const int32_t v_u4 = static_cast<int32_t>(IDX_KPOOL * v_row_bytes / sizeof(sycl::uint4));
                const int32_t tot_u4 = k_u4 + v_u4;
                for (int32_t j = tid; j < n_jobs * tot_u4; j += FILL_WG) {
                    const int32_t e = j / tot_u4;
                    const int32_t r = j % tot_u4;
                    const bool is_v = r >= k_u4;
                    const int32_t u = is_v ? (r - k_u4) : r;
                    const size_t rb = is_v ? v_row_bytes : k_row_bytes;
                    const int32_t slot = jobs[2 * e];
                    const int32_t first = jobs[2 * e + 1] * IDX_KPOOL;
                    const uint8_t * page = reinterpret_cast<const uint8_t *>((is_v ? kv.v_pages : kv.k_pages)[first / KV_PAGE_TOKENS]);
                    const sycl::uint4 * src = reinterpret_cast<const sycl::uint4 *>(
                        page + static_cast<size_t>(first % KV_PAGE_TOKENS) * rb);
                    sycl::uint4 * dst = reinterpret_cast<sycl::uint4 *>(
                        reinterpret_cast<uint8_t *>(is_v ? cache_v : cache_k) + static_cast<size_t>(slot) * IDX_KPOOL * rb);
                    dst[u] = src[u];
                }
                sycl::group_barrier(grp);
                for (int32_t e = tid; e < n_jobs; e += FILL_WG) cache_tags[jobs[2 * e]] = jobs[2 * e + 1];
            });
    });
}

} // namespace qwen4::gpu
