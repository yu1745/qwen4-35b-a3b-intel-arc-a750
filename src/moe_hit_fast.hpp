// ============================================================================
// moe_hit_fast.hpp -- faster drop-in replacements for the two fused
// single-token MoE decode kernels of Qwen4-35B-A3B on Intel Arc (DG2 / A750).
//
//   qwen4::gpu::moehit::launch_shexp_and_moe_hit_gate_up_q8_t1_fast<NT>
//   qwen4::gpu::moehit::launch_shexp_and_moe_hit_down_q8_t1_fast<NT>
//
// Same parameter lists / output buffers / layouts / grids as the engine
// kernels in gpu_kernels.hpp, and bit-exact with them (verified in lab.cpp on
// the real blk.0 weights at 0/3/7/8 hits).
//
// gate_up decodes all eight IQ4_XS codebook indices in a packed weight word together.
// The dp4a products and floating-point reductions use the engine's ordering.
//
//   _fast_b<NT,MODE> is a variant that maps one row (gate *or* up) per
//   sub-group instead of one (gate, up) pair, which needs 1024-thread
//   work-groups so that a group still fills one BlockQ8_1.  It is not faster
//   at 0 and 8 hits; see REPORT.md.
//
// down: the only change is the work decomposition.  The engine gives each
//   sub-group a *pair* of rows (SPLIT_K = 2), i.e. 256 work-groups of 128
//   threads.  Here each sub-group takes a single row, which doubles the
//   number of threads (512 work-groups) for the same per-thread arithmetic
//   and the same two-way K split, so the result is bit-identical.
//
//   _fast2 adds a two-deep software pipeline over the cached experts and
//   _fast3 replaces the four scalar header loads by one uint4; neither is
//   faster than the plain version.
// ============================================================================
#pragma once

#include "gpu_kernels.hpp"

#include <sycl/sycl.hpp>
#include <cstdint>
#include <utility>

namespace qwen4::gpu::moehit {

using qwen4::gpu::BlockQ8_1;
using qwen4::gpu::DeviceHitPlan;
using qwen4::gpu::SG_SIZE;

// ---------------------------------------------------------------- helpers ---
inline uint32_t rd32(const uint8_t * p) { return *reinterpret_cast<const uint32_t *>(p); }

template <class F, size_t... Is>
inline void unroll_impl(F && f, std::index_sequence<Is...>) {
    (f(std::integral_constant<int, static_cast<int>(Is)>{}), ...);
}
// compile-time unrolled loop: f(std::integral_constant<int,k>) for k in [0,N)
template <int N, class F>
inline void static_for(F && f) { unroll_impl(f, std::make_index_sequence<N>{}); }

inline float f16u(uint32_t w, int shift = 0) {
    return static_cast<float>(sycl::bit_cast<sycl::half>(static_cast<uint16_t>((w >> shift) & 0xFFFFu)));
}

inline int32_t dp4a(int32_t a, int32_t b, int32_t c) {
    const auto va = sycl::vec<int32_t, 1>(a).as<sycl::vec<int8_t, 4>>().convert<int32_t>();
    const auto vb = sycl::vec<int32_t, 1>(b).as<sycl::vec<int8_t, 4>>().convert<int32_t>();
    return c + va[0] * vb[0] + va[1] * vb[1] + va[2] * vb[2] + va[3] * vb[3];
}

// ------------------------------------------------------------ IQ4_XS LUT ----
// Each byte contains two indices. Return four signed bytes for the low nibbles
// and four for the high nibbles, in the order consumed by dp4a.
// KVALUES_IQ4NL as bytes: 81 98 ad bf cf dd ea f6 01 0d 19 26 35 45 59 71.
inline sycl::uint2 decode_iq4_xs_word(uint32_t indices) {
    constexpr uint32_t ones = 0x11111111u;
    // The low bit of each nibble in a, b, c and d holds the respective index bit.
    const uint32_t a = indices, b = indices >> 1, c = indices >> 2, d = indices >> 3;
    const uint32_t mixed = (a ^ b) | (a ^ c);  // low three bits are neither 000 nor 111

    // The high nibble is (index ^ 8), decremented for indices 9 through 14.
    // Those six nibbles are positive before the decrement, so it stays within each nibble.
    const uint32_t high = (indices ^ 0x88888888u) - (d & mixed & ones);

    // Low-nibble truth tables indexed by (c,b,a). Each pair gives the masks
    // for indices 0..7 and 8..15. Select with d and retain one bit per nibble.
    auto select_bit = [&](uint32_t lower, uint32_t upper) {
        return (lower ^ (d & (lower ^ upper))) & ones;
    };
    const uint32_t bit0 = select_bit(~b ^ ((a | b) & ~c), c | ~(a & b)); // 3d/f7
    const uint32_t bit1 = select_bit(c ^ (a & (b ^ c)), a & b & ~c);    // d8/08
    const uint32_t bit2 = select_bit((a & b) | (b ^ c), (a | c) ^ (b & c)); // bc/3a
    const uint32_t bit3 = select_bit(mixed, a ^ (b | (a & c)));          // 7e/46
    const uint32_t low = bit0 | (bit1 << 1) | (bit2 << 2) | (bit3 << 3);
    return {(low & 0x0f0f0f0fu) | ((high << 4) & 0xf0f0f0f0u),
            ((low >> 4) & 0x0f0f0f0fu) | (high & 0xf0f0f0f0u)};
}

// ------------------------------------------------------- row dot kernels ---
// Bit-exact re-implementation of
//   row_dot_quant_q8_1_2row_sg16<Q8_0>(r0, r1, x, D_MODEL, lid, 0, 1, a0, a1)
inline void rowpair_q8_0(const uint8_t * r0, const uint8_t * r1,
                         const BlockQ8_1 * x, int lid, float & a0, float & a1) {
    constexpr int NB4 = (D_MODEL / 32) >> 2; // 16
    const int blk_in_sg = lid >> 2;
    const int q_pair    = lid & 3;
    float acc0 = 0.0f, acc1 = 0.0f;
    for (int b4 = 0; b4 < NB4; ++b4) {
        const int b = b4 * 4 + blk_in_sg;
        const BlockQ8_1 & xb = x[b];
        const int32_t xq0 = xb.qs[q_pair * 2 + 0];
        const int32_t xq1 = xb.qs[q_pair * 2 + 1];
        const float   xd  = xb.d;
        const uint8_t * p0 = r0 + static_cast<size_t>(b) * 36;
        const uint8_t * p1 = r1 + static_cast<size_t>(b) * 36;
        acc0 = sycl::fma(f16u(rd32(p0), 0) * xd,
                         static_cast<float>(dp4a(static_cast<int32_t>(rd32(p0 + 8 + q_pair * 8)),
                                                 xq1,
                                                 dp4a(static_cast<int32_t>(rd32(p0 + 4 + q_pair * 8)), xq0, 0))),
                         acc0);
        acc1 = sycl::fma(f16u(rd32(p1), 0) * xd,
                         static_cast<float>(dp4a(static_cast<int32_t>(rd32(p1 + 8 + q_pair * 8)),
                                                 xq1,
                                                 dp4a(static_cast<int32_t>(rd32(p1 + 4 + q_pair * 8)), xq0, 0))),
                         acc1);
    }
    a0 = acc0;
    a1 = acc1;
}

// Single row, Q8_0, same per-lane mapping as the 2-row engine kernel.
inline float row_q8_0(const uint8_t * r0, const BlockQ8_1 * x, int lid) {
    constexpr int NB4 = (D_MODEL / 32) >> 2; // 16
    const int blk_in_sg = lid >> 2;
    const int q_pair    = lid & 3;
    float acc0 = 0.0f;
    for (int b4 = 0; b4 < NB4; ++b4) {
        const int b = b4 * 4 + blk_in_sg;
        const BlockQ8_1 & xb = x[b];
        const uint8_t * p0 = r0 + static_cast<size_t>(b) * 36;
        acc0 = sycl::fma(f16u(rd32(p0), 0) * xb.d,
                         static_cast<float>(dp4a(static_cast<int32_t>(rd32(p0 + 8 + q_pair * 8)),
                                                 xb.qs[q_pair * 2 + 1],
                                                 dp4a(static_cast<int32_t>(rd32(p0 + 4 + q_pair * 8)),
                                                      xb.qs[q_pair * 2 + 0], 0))),
                         acc0);
    }
    return acc0;
}



// Single row, IQ4_XS, engine-style select-tree codebook (control variant).
static constexpr uint8_t KVAL_U8_SEL[16] = {
    0x81u, 0x98u, 0xADu, 0xBFu, 0xCFu, 0xDDu, 0xEAu, 0xF6u,
    1u, 13u, 25u, 38u, 53u, 69u, 89u, 113u
};
inline uint32_t iq4_sel_lo(uint32_t qw) {
    return static_cast<uint32_t>(KVAL_U8_SEL[(qw >>  0) & 0x0Fu]) |
           (static_cast<uint32_t>(KVAL_U8_SEL[(qw >>  8) & 0x0Fu]) << 8) |
           (static_cast<uint32_t>(KVAL_U8_SEL[(qw >> 16) & 0x0Fu]) << 16) |
           (static_cast<uint32_t>(KVAL_U8_SEL[(qw >> 24) & 0x0Fu]) << 24);
}
inline uint32_t iq4_sel_hi(uint32_t qw) {
    return static_cast<uint32_t>(KVAL_U8_SEL[(qw >>  4) & 0x0Fu]) |
           (static_cast<uint32_t>(KVAL_U8_SEL[(qw >> 12) & 0x0Fu]) << 8) |
           (static_cast<uint32_t>(KVAL_U8_SEL[(qw >> 20) & 0x0Fu]) << 16) |
           (static_cast<uint32_t>(KVAL_U8_SEL[(qw >> 28) & 0x0Fu]) << 24);
}
inline float row_iq4xs_sel(const uint8_t * r0, const BlockQ8_1 * x, int lid) {
    constexpr int NB = D_MODEL / 256; // 8
    const int ib   = lid >> 1;
    const int half = lid & 1;
    float acc0 = 0.0f;
    for (int b = 0; b < NB; ++b) {
        const BlockQ8_1 & xb = x[b * 8 + ib];
        const uint8_t * p = r0 + static_cast<size_t>(b) * 136;
        const uint32_t hdr0 = rd32(p);
        const uint32_t hdr1 = rd32(p + 4);
        const int ls = static_cast<int>(((hdr1 >> (4 * ib)) & 0x0Fu) |
                                        (((hdr0 >> 16) >> (2 * ib)) & 3u) << 4);
        const float dl = f16u(hdr0, 0) * static_cast<float>(ls - 32);
        const sycl::uint2 q8 = *reinterpret_cast<const sycl::uint2 *>(p + 8 + ib * 16 + half * 8);
        int32_t sumi = dp4a(static_cast<int32_t>(iq4_sel_lo(q8.x())), xb.qs[half * 2 + 0], 0);
        sumi = dp4a(static_cast<int32_t>(iq4_sel_hi(q8.x())), xb.qs[4 + half * 2 + 0], sumi);
        sumi = dp4a(static_cast<int32_t>(iq4_sel_lo(q8.y())), xb.qs[half * 2 + 1], sumi);
        sumi = dp4a(static_cast<int32_t>(iq4_sel_hi(q8.y())), xb.qs[4 + half * 2 + 1], sumi);
        acc0 = sycl::fma(dl * xb.d, static_cast<float>(sumi), acc0);
    }
    return acc0;
}


// Single row, IQ4_XS, packed codebook lookup with signed bytes.
inline float row_iq4xs_v(const uint8_t * r0, const BlockQ8_1 * x, int lid) {
    constexpr int NB = D_MODEL / 256; // 8
    const int ib   = lid >> 1;
    const int half = lid & 1;
    float acc0 = 0.0f;
    for (int b = 0; b < NB; ++b) {
        const BlockQ8_1 & xb = x[b * 8 + ib];
        const uint8_t * p = r0 + static_cast<size_t>(b) * 136;
        const uint32_t hdr0 = rd32(p);
        const uint32_t hdr1 = rd32(p + 4);
        const int ls = static_cast<int>(((hdr1 >> (4 * ib)) & 0x0Fu) |
                                        (((hdr0 >> 16) >> (2 * ib)) & 3u) << 4);
        const float dl = f16u(hdr0, 0) * static_cast<float>(ls - 32);
        const sycl::uint2 q8 = *reinterpret_cast<const sycl::uint2 *>(p + 8 + ib * 16 + half * 8);
        const auto first = decode_iq4_xs_word(q8.x());
        const auto second = decode_iq4_xs_word(q8.y());
        int32_t sumi = dp4a(static_cast<int32_t>(first.x()), xb.qs[half * 2 + 0], 0);
        sumi = dp4a(static_cast<int32_t>(first.y()), xb.qs[4 + half * 2 + 0], sumi);
        sumi = dp4a(static_cast<int32_t>(second.x()), xb.qs[half * 2 + 1], sumi);
        sumi = dp4a(static_cast<int32_t>(second.y()), xb.qs[4 + half * 2 + 1], sumi);
        acc0 = sycl::fma(dl * xb.d, static_cast<float>(sumi), acc0);
    }
    return acc0;
}



// ============================================================================
// 1a. gate|up -- engine grid, packed IQ4_XS lookup
// ============================================================================
// Bit-exact re-implementation of
//   row_dot_quant_q8_1_2row_sg16<IQ4_XS> with the packed codebook lookup.
inline void rowpair_iq4xs_v(const uint8_t * r0, const uint8_t * r1,
                            const BlockQ8_1 * x, int lid, float & a0, float & a1) {
    constexpr int NB = D_MODEL / 256; // 8
    const int ib   = lid >> 1;
    const int half = lid & 1;
    float acc0 = 0.0f, acc1 = 0.0f;
    for (int b = 0; b < NB; ++b) {
        const BlockQ8_1 & xb = x[b * 8 + ib];
        const int32_t xq0 = xb.qs[half * 2 + 0];
        const int32_t xq1 = xb.qs[half * 2 + 1];
        const int32_t xq2 = xb.qs[4 + half * 2 + 0];
        const int32_t xq3 = xb.qs[4 + half * 2 + 1];
        const float   xd  = xb.d;
        for (int w = 0; w < 2; ++w) {
            const uint8_t * p = (w ? r1 : r0) + static_cast<size_t>(b) * 136;
            const uint32_t hdr0 = rd32(p);
            const uint32_t hdr1 = rd32(p + 4);
            const int ls = static_cast<int>(((hdr1 >> (4 * ib)) & 0x0Fu) |
                                            (((hdr0 >> 16) >> (2 * ib)) & 3u) << 4);
            const float dl = f16u(hdr0, 0) * static_cast<float>(ls - 32);
            const sycl::uint2 q8 = *reinterpret_cast<const sycl::uint2 *>(p + 8 + ib * 16 + half * 8);
            const auto first = decode_iq4_xs_word(q8.x());
            const auto second = decode_iq4_xs_word(q8.y());
            int32_t sumi = dp4a(static_cast<int32_t>(first.x()), xq0, 0);
            sumi = dp4a(static_cast<int32_t>(first.y()), xq2, sumi);
            sumi = dp4a(static_cast<int32_t>(second.x()), xq1, sumi);
            sumi = dp4a(static_cast<int32_t>(second.y()), xq3, sumi);
            if (w) acc1 = sycl::fma(dl * xd, static_cast<float>(sumi), acc1);
            else   acc0 = sycl::fma(dl * xd, static_cast<float>(sumi), acc0);
        }
    }
    a0 = acc0;
    a1 = acc1;
}


// ============================================================================
// 1b. gate|up -- one row per sub-group (2x the threads), packed IQ4_XS
// ============================================================================
// MODE 1: x staged in SLM, engine select-tree codebook (control)
// MODE 4: x staged in SLM, packed codebook lookup
// MODE 5: x read straight from global memory, packed codebook lookup
template <int NT = 1, int MODE = 0>
inline void launch_shexp_and_moe_hit_gate_up_q8_t1_fast_b(
        sycl::queue & q,
        const uint8_t * shexp_gate_w,
        const uint8_t * shexp_up_w,
        const DeviceHitPlan * plan,
        const BlockQ8_1 * x_q8,
        BlockQ8_1 * shexp_hid_q8_out,
        BlockQ8_1 * hit_hid_q8_out) {
    // 32 hidden rows per WG need 32 gate + 32 up row-dots; with one row per
    // sub-group that is 64 sub-groups, i.e. a 1024-thread work-group.
    constexpr int FUSED_WG = 1024;
    constexpr int ROWS_PER_WG = 32;                  // rows per WG (= 1 q8_1 block)
    constexpr int HALF = ROWS_PER_WG;                // 32 gate SGs + 32 up SGs
    constexpr int WGS_PER_EXP = D_FF_EXP / ROWS_PER_WG; // 16
    constexpr int WGS_PER_TOKEN = (1 + N_EXPERTS_USED) * WGS_PER_EXP;
    constexpr size_t Q8_ROW_BYTES   = (D_MODEL / 32) * 36;
    constexpr size_t GATE_ROW_BYTES = (D_MODEL / 256) * 136;

    q.submit([&](sycl::handler & h) {
        sycl::local_accessor<BlockQ8_1, 1> slm_x(sycl::range<1>((MODE == 5) ? 1 : (D_MODEL / 32)), h);
        sycl::local_accessor<float, 1>     slm_g(sycl::range<1>(HALF), h);
        sycl::local_accessor<float, 1>     slm_u(sycl::range<1>(HALF), h);
        h.parallel_for(
            sycl::nd_range<1>(static_cast<size_t>(NT * WGS_PER_TOKEN) * FUSED_WG, FUSED_WG),
            [=](sycl::nd_item<1> item) [[sycl::reqd_sub_group_size(SG_SIZE)]] {
                auto sg = item.get_sub_group();
                const int group  = static_cast<int>(item.get_group(0));
                const int row    = group / WGS_PER_TOKEN;
                const int wg_id  = group % WGS_PER_TOKEN;
                const DeviceHitPlan & hits = plan[row];
                const int wg_grp = wg_id / WGS_PER_EXP;
                if (wg_grp > 0 && (wg_grp - 1) >= hits.hit_count) return;

                const int wg_blk = wg_id % WGS_PER_EXP;
                const int tid    = static_cast<int>(item.get_local_id(0));
                const int sg_id  = tid / SG_SIZE;
                const int lid    = static_cast<int>(sg.get_local_id()[0]);
                auto slm_x_ptr   = slm_x.template get_multi_ptr<sycl::access::decorated::no>().get();

                if (MODE != 5) {
                    if (tid < (D_MODEL / 32)) {
                        slm_x_ptr[tid] = x_q8[row * (D_MODEL / 32) + tid];
                    }
                    sycl::group_barrier(item.get_group());
                }
                const BlockQ8_1 * xp = (MODE == 5) ? (x_q8 + row * (D_MODEL / 32)) : slm_x_ptr;

                // sg_id 0..31 -> gate rows, 32..63 -> up rows (same row index)
                const int rr = wg_blk * ROWS_PER_WG + (sg_id & (HALF - 1));
                const bool is_up = (sg_id >= HALF);
                float acc;
                if (wg_grp == 0) {
                    const size_t off = static_cast<size_t>(rr) * Q8_ROW_BYTES;
                    const uint8_t * wp = (is_up ? shexp_up_w : shexp_gate_w) + off;
                    acc = row_q8_0(wp, xp, lid);
                } else {
                    const int k = wg_grp - 1;
                    const size_t off = static_cast<size_t>(rr) * GATE_ROW_BYTES;
                    const uint8_t * wp = (is_up ? hits.up_ptrs[k] : hits.gate_ptrs[k]) + off;
                    acc = (MODE == 1) ? row_iq4xs_sel(wp, xp, lid) : row_iq4xs_v(wp, xp, lid);
                }
                const float tot = sycl::reduce_over_group(sg, acc, sycl::plus<float>());
                if (lid == 0) {
                    if (is_up) slm_u[sg_id - HALF] = tot;
                    else       slm_g[sg_id] = tot;
                }
                sycl::group_barrier(item.get_group());
                if (sg_id == 0) {
                    BlockQ8_1 * dst_blk = (wg_grp == 0)
                        ? (shexp_hid_q8_out + row * WGS_PER_EXP + wg_blk)
                        : (hit_hid_q8_out + (row * N_EXPERTS_USED + wg_grp - 1) * WGS_PER_EXP + wg_blk);
                    qwen4::gpu::quantize_block_q8_1_sg16(
                        sg, lid,
                        qwen4::gpu::silu_dev(slm_g[lid * 2 + 0]) * slm_u[lid * 2 + 0],
                        qwen4::gpu::silu_dev(slm_g[lid * 2 + 1]) * slm_u[lid * 2 + 1],
                        dst_blk);
                }
            });
    });
}

// ============================================================================
// 2. down -- one row per sub-group pair instead of one row pair per
//    sub-group pair (2x the threads).  Same per-lane arithmetic and the same
//    2-way K split, so bit-exact with the engine kernel.
// ============================================================================
template <int NT = 1>
inline void launch_shexp_and_moe_hit_down_q8_t1_fast(
        sycl::queue & q,
        const uint8_t * shexp_down_w,
        const BlockQ8_1 * shexp_hid_q8,
        const float * gate_logit_ptr,
        const DeviceHitPlan * plan,
        const BlockQ8_1 * hit_hid_q8,
        float * block_out) {
    constexpr int SPLIT_K = 2;
    constexpr int ROWS_PER_WG = qwen4::gpu::SGS_PER_WG / SPLIT_K; // 4 rows/WG
    constexpr int BLKS_PER_EXP = D_FF_EXP / 32;                   // 16
    constexpr size_t SHEXP_DOWN_ROW_BYTES = (D_FF_SHEXP / 32) * 36;
    constexpr size_t EXP_DOWN_ROW_BYTES   = (D_FF_EXP / 256) * 144;
    const size_t n_wgs = static_cast<size_t>(D_MODEL / ROWS_PER_WG); // 512 WGs

    q.submit([&](sycl::handler & h) {
        sycl::local_accessor<float, 1> slm(sycl::range<1>(ROWS_PER_WG * SPLIT_K), h);
        h.parallel_for(
            sycl::nd_range<1>(NT * n_wgs * qwen4::gpu::WG_SIZE, qwen4::gpu::WG_SIZE),
            [=](sycl::nd_item<1> item) [[sycl::reqd_sub_group_size(SG_SIZE)]] {
                auto sg = item.get_sub_group();
                const int sg_in_wg = static_cast<int>(item.get_local_id(0)) / SG_SIZE;
                const int lid      = static_cast<int>(sg.get_local_id()[0]);
                const size_t group = item.get_group(0);
                const int row   = static_cast<int>(group / n_wgs);
                const int wg_id = static_cast<int>(group % n_wgs);
                const DeviceHitPlan & hits = plan[row];
                const int local_r = sg_in_wg / SPLIT_K;
                const int k_split = sg_in_wg & 1;
                const int32_t r   = wg_id * ROWS_PER_WG + local_r;

                const float sa = qwen4::gpu::row_dot_quant_q8_1_sg16<GGMLType::Q8_0>(
                    shexp_down_w + static_cast<size_t>(r) * SHEXP_DOWN_ROW_BYTES,
                    shexp_hid_q8 + row * (D_FF_SHEXP / 32), D_FF_SHEXP, lid, k_split, SPLIT_K);
                float tot = qwen4::gpu::sigmoid_dev(gate_logit_ptr[row * (N_EXPERTS + 1)]) * sa;

                const int32_t hit_cnt = hits.hit_count;
                const size_t eoff = static_cast<size_t>(r) * EXP_DOWN_ROW_BYTES;
                for (int k = 0; k < hit_cnt; ++k) {
                    const float ea = qwen4::gpu::row_dot_quant_q8_1_sg16<GGMLType::Q4_K>(
                        hits.down_ptrs[k] + eoff,
                        hit_hid_q8 + (row * N_EXPERTS_USED + k) * BLKS_PER_EXP,
                        D_FF_EXP, lid, k_split, SPLIT_K);
                    tot = sycl::fma(hits.weights[k], ea, tot);
                }

                const float s0 = sycl::reduce_over_group(sg, tot, sycl::plus<float>());
                if (lid == 0) {
                    slm[local_r * SPLIT_K + k_split] = s0;
                }
                sycl::group_barrier(item.get_group());
                if (k_split == 0 && lid == 0) {
                    block_out[row * D_MODEL + r] = slm[local_r * SPLIT_K + 0] + slm[local_r * SPLIT_K + 1];
                }
            });
    });
}

// ============================================================================
// 2b. down -- same as 2, plus a two-deep software pipeline over the cached
//     experts: the loads of hit k+1 are issued before the arithmetic of hit k.
//     Bit-exact (identical integer and float operations in the same order).
// ============================================================================
struct Q4KSlot {
    uint32_t dd, s0, s1, s2;
    sycl::uint2 q;
};

inline void q4k_load(Q4KSlot & s, const uint8_t * blk) {
    s.dd = rd32(blk);
    s.s0 = rd32(blk + 4);
    s.s1 = rd32(blk + 8);
    s.s2 = rd32(blk + 12);
}

template <int NT = 1>
inline void launch_shexp_and_moe_hit_down_q8_t1_fast2(
        sycl::queue & q,
        const uint8_t * shexp_down_w,
        const BlockQ8_1 * shexp_hid_q8,
        const float * gate_logit_ptr,
        const DeviceHitPlan * plan,
        const BlockQ8_1 * hit_hid_q8,
        float * block_out) {
    constexpr int SPLIT_K = 2;
    constexpr int ROWS_PER_WG = qwen4::gpu::SGS_PER_WG / SPLIT_K; // 4 rows/WG
    constexpr int BLKS_PER_EXP = D_FF_EXP / 32;                   // 16
    constexpr size_t SHEXP_DOWN_ROW_BYTES = (D_FF_SHEXP / 32) * 36;
    constexpr size_t EXP_DOWN_ROW_BYTES   = (D_FF_EXP / 256) * 144;
    const size_t n_wgs = static_cast<size_t>(D_MODEL / ROWS_PER_WG); // 512 WGs

    q.submit([&](sycl::handler & h) {
        sycl::local_accessor<float, 1> slm(sycl::range<1>(ROWS_PER_WG * SPLIT_K), h);
        h.parallel_for(
            sycl::nd_range<1>(NT * n_wgs * qwen4::gpu::WG_SIZE, qwen4::gpu::WG_SIZE),
            [=](sycl::nd_item<1> item) [[sycl::reqd_sub_group_size(SG_SIZE)]] {
                auto sg = item.get_sub_group();
                const int sg_in_wg = static_cast<int>(item.get_local_id(0)) / SG_SIZE;
                const int lid      = static_cast<int>(sg.get_local_id()[0]);
                const size_t group = item.get_group(0);
                const int row   = static_cast<int>(group / n_wgs);
                const int wg_id = static_cast<int>(group % n_wgs);
                const DeviceHitPlan & hits = plan[row];
                const int local_r = sg_in_wg / SPLIT_K;
                const int k_split = sg_in_wg & 1;
                const int32_t r   = wg_id * ROWS_PER_WG + local_r;
                const int c  = lid >> 2;
                const int l8 = lid & 3;

                const float sa = qwen4::gpu::row_dot_quant_q8_1_sg16<GGMLType::Q8_0>(
                    shexp_down_w + static_cast<size_t>(r) * SHEXP_DOWN_ROW_BYTES,
                    shexp_hid_q8 + row * (D_FF_SHEXP / 32), D_FF_SHEXP, lid, k_split, SPLIT_K);
                float tot = qwen4::gpu::sigmoid_dev(gate_logit_ptr[row * (N_EXPERTS + 1)]) * sa;

                const int32_t hit_cnt = hits.hit_count;
                const size_t eoff = static_cast<size_t>(r) * EXP_DOWN_ROW_BYTES;
                if (hit_cnt > 0) {
                    Q4KSlot cur, nxt;
                    q4k_load(cur, hits.down_ptrs[0] + eoff + static_cast<size_t>(k_split) * 144);
                    cur.q = *reinterpret_cast<const sycl::uint2 *>(
                        hits.down_ptrs[0] + eoff + static_cast<size_t>(k_split) * 144 + 16 + c * 32 + l8 * 8);
                    for (int k = 0; k < hit_cnt; ++k) {
                        if (k + 1 < hit_cnt) {
                            const uint8_t * nb = hits.down_ptrs[k + 1] + eoff + static_cast<size_t>(k_split) * 144;
                            q4k_load(nxt, nb);
                            nxt.q = *reinterpret_cast<const sycl::uint2 *>(nb + 16 + c * 32 + l8 * 8);
                        }
                        const float d    = f16u(cur.dd, 0);
                        const float dmin = f16u(cur.dd, 16);
                        float d1, min1, d2, min2;
                        qwen4::gpu::unpack_k4_scales(c, cur.s0, cur.s1, cur.s2, d, dmin, d1, min1, d2, min2);
                        const BlockQ8_1 * xk = hit_hid_q8 + (row * N_EXPERTS_USED + k) * BLKS_PER_EXP
                                               + k_split * 8;
                        const BlockQ8_1 & xlo = xk[c * 2 + 0];
                        const BlockQ8_1 & xhi = xk[c * 2 + 1];
                        const int32_t sl = dp4a(static_cast<int32_t>(cur.q.y() & 0x0F0F0F0Fu), xlo.qs[l8 * 2 + 1],
                                                 dp4a(static_cast<int32_t>(cur.q.x() & 0x0F0F0F0Fu), xlo.qs[l8 * 2 + 0], 0));
                        const int32_t sh = dp4a(static_cast<int32_t>((cur.q.y() >> 4) & 0x0F0F0F0Fu), xhi.qs[l8 * 2 + 1],
                                                 dp4a(static_cast<int32_t>((cur.q.x() >> 4) & 0x0F0F0F0Fu), xhi.qs[l8 * 2 + 0], 0));
                        const float ea = sycl::fma(-0.25f, sycl::fma(min1, xlo.s, min2 * xhi.s),
                                                   sycl::fma(d1 * xlo.d, static_cast<float>(sl),
                                                             sycl::fma(d2 * xhi.d, static_cast<float>(sh), 0.0f)));
                        tot = sycl::fma(hits.weights[k], ea, tot);
                        cur = nxt;
                    }
                }

                const float s0f = sycl::reduce_over_group(sg, tot, sycl::plus<float>());
                if (lid == 0) {
                    slm[local_r * SPLIT_K + k_split] = s0f;
                }
                sycl::group_barrier(item.get_group());
                if (k_split == 0 && lid == 0) {
                    block_out[row * D_MODEL + r] = slm[local_r * SPLIT_K + 0] + slm[local_r * SPLIT_K + 1];
                }
            });
    });
}

// ============================================================================
// 2c. down -- 2b plus fewer, wider loads: the 16-byte Q4_K block header comes
//     in as one uint4 instead of four scalars and the two halves of each
//     activation block as one uint2 each.  Bit-exact.
// ============================================================================
template <int NT = 1>
inline void launch_shexp_and_moe_hit_down_q8_t1_fast3(
        sycl::queue & q,
        const uint8_t * shexp_down_w,
        const BlockQ8_1 * shexp_hid_q8,
        const float * gate_logit_ptr,
        const DeviceHitPlan * plan,
        const BlockQ8_1 * hit_hid_q8,
        float * block_out) {
    constexpr int SPLIT_K = 2;
    constexpr int ROWS_PER_WG = qwen4::gpu::SGS_PER_WG / SPLIT_K; // 4 rows/WG
    constexpr int BLKS_PER_EXP = D_FF_EXP / 32;                   // 16
    constexpr size_t SHEXP_DOWN_ROW_BYTES = (D_FF_SHEXP / 32) * 36;
    constexpr size_t EXP_DOWN_ROW_BYTES   = (D_FF_EXP / 256) * 144;
    const size_t n_wgs = static_cast<size_t>(D_MODEL / ROWS_PER_WG); // 512 WGs

    q.submit([&](sycl::handler & h) {
        sycl::local_accessor<float, 1> slm(sycl::range<1>(ROWS_PER_WG * SPLIT_K), h);
        h.parallel_for(
            sycl::nd_range<1>(NT * n_wgs * qwen4::gpu::WG_SIZE, qwen4::gpu::WG_SIZE),
            [=](sycl::nd_item<1> item) [[sycl::reqd_sub_group_size(SG_SIZE)]] {
                auto sg = item.get_sub_group();
                const int sg_in_wg = static_cast<int>(item.get_local_id(0)) / SG_SIZE;
                const int lid      = static_cast<int>(sg.get_local_id()[0]);
                const size_t group = item.get_group(0);
                const int row   = static_cast<int>(group / n_wgs);
                const int wg_id = static_cast<int>(group % n_wgs);
                const DeviceHitPlan & hits = plan[row];
                const int local_r = sg_in_wg / SPLIT_K;
                const int k_split = sg_in_wg & 1;
                const int32_t r   = wg_id * ROWS_PER_WG + local_r;
                const int c  = lid >> 2;
                const int l8 = lid & 3;

                // ---- shared expert (Q8_0), one row, vector loads ----
                {
                    const int blk_in_sg = lid >> 2;
                    const int q_pair    = lid & 3;
                    float sa = 0.0f;
                    const uint8_t * rp = shexp_down_w + static_cast<size_t>(r) * SHEXP_DOWN_ROW_BYTES;
                    const BlockQ8_1 * xs = shexp_hid_q8 + row * (D_FF_SHEXP / 32);
                    for (int b4 = k_split; b4 < 4; b4 += SPLIT_K) {
                        const int b = b4 * 4 + blk_in_sg;
                        const BlockQ8_1 & xb = xs[b];
                        const uint8_t * p0 = rp + static_cast<size_t>(b) * 36;
                        const sycl::uint2 w = *reinterpret_cast<const sycl::uint2 *>(p0 + 4 + q_pair * 8);
                        const sycl::uint2 xa = *reinterpret_cast<const sycl::uint2 *>(&xb.qs[q_pair * 2]);
                        sa = sycl::fma(f16u(rd32(p0), 0) * xb.d,
                                       static_cast<float>(dp4a(static_cast<int32_t>(w.y()), static_cast<int32_t>(xa.y()),
                                                               dp4a(static_cast<int32_t>(w.x()), static_cast<int32_t>(xa.x()), 0))),
                                       sa);
                    }
                    const float tot0 = qwen4::gpu::sigmoid_dev(gate_logit_ptr[row * (N_EXPERTS + 1)]) * sa;
                    const int32_t hit_cnt = hits.hit_count;
                    const size_t eoff = static_cast<size_t>(r) * EXP_DOWN_ROW_BYTES;
                    float tot = tot0;
                    for (int k = 0; k < hit_cnt; ++k) {
                        const uint8_t * blk = hits.down_ptrs[k] + eoff + static_cast<size_t>(k_split) * 144;
                        const sycl::uint4 hdr = *reinterpret_cast<const sycl::uint4 *>(blk);
                        const sycl::uint2 q8  = *reinterpret_cast<const sycl::uint2 *>(blk + 16 + c * 32 + l8 * 8);
                        const float d    = f16u(hdr.x(), 0);
                        const float dmin = f16u(hdr.x(), 16);
                        float d1, min1, d2, min2;
                        qwen4::gpu::unpack_k4_scales(c, hdr.y(), hdr.z(), hdr.w(), d, dmin, d1, min1, d2, min2);
                        const BlockQ8_1 * xk = hit_hid_q8 + (row * N_EXPERTS_USED + k) * BLKS_PER_EXP
                                               + k_split * 8;
                        const BlockQ8_1 & xlo = xk[c * 2 + 0];
                        const BlockQ8_1 & xhi = xk[c * 2 + 1];
                        const sycl::uint2 xal = *reinterpret_cast<const sycl::uint2 *>(&xlo.qs[l8 * 2]);
                        const sycl::uint2 xah = *reinterpret_cast<const sycl::uint2 *>(&xhi.qs[l8 * 2]);
                        const int32_t sl = dp4a(static_cast<int32_t>(q8.y() & 0x0F0F0F0Fu), static_cast<int32_t>(xal.y()),
                                                 dp4a(static_cast<int32_t>(q8.x() & 0x0F0F0F0Fu), static_cast<int32_t>(xal.x()), 0));
                        const int32_t sh = dp4a(static_cast<int32_t>((q8.y() >> 4) & 0x0F0F0F0Fu), static_cast<int32_t>(xah.y()),
                                                 dp4a(static_cast<int32_t>((q8.x() >> 4) & 0x0F0F0F0Fu), static_cast<int32_t>(xah.x()), 0));
                        const float ea = sycl::fma(-0.25f, sycl::fma(min1, xlo.s, min2 * xhi.s),
                                                   sycl::fma(d1 * xlo.d, static_cast<float>(sl),
                                                             sycl::fma(d2 * xhi.d, static_cast<float>(sh), 0.0f)));
                        tot = sycl::fma(hits.weights[k], ea, tot);
                    }
                    const float s0f = sycl::reduce_over_group(sg, tot, sycl::plus<float>());
                    if (lid == 0) {
                        slm[local_r * SPLIT_K + k_split] = s0f;
                    }
                }
                sycl::group_barrier(item.get_group());
                if (k_split == 0 && lid == 0) {
                    block_out[row * D_MODEL + r] = slm[local_r * SPLIT_K + 0] + slm[local_r * SPLIT_K + 1];
                }
            });
    });
}


// ============================================================================
// 1c. gate|up -- engine grid (2 rows per sub-group, 512-thread WGs) with
//     eight IQ4_XS indices decoded per lookup.
// ============================================================================
template <int NT = 1, int XGLOBAL = 0>
inline void launch_shexp_and_moe_hit_gate_up_q8_t1_fast(
        sycl::queue & q,
        const uint8_t * shexp_gate_w,
        const uint8_t * shexp_up_w,
        const DeviceHitPlan * plan,
        const BlockQ8_1 * x_q8,
        BlockQ8_1 * shexp_hid_q8_out,
        BlockQ8_1 * hit_hid_q8_out) {
    constexpr int FUSED_WG = 512;
    constexpr int FUSED_SGS = FUSED_WG / SG_SIZE; // 32
    constexpr int WGS_PER_EXP = D_FF_EXP / FUSED_SGS; // 16
    constexpr int WGS_PER_TOKEN = (1 + N_EXPERTS_USED) * WGS_PER_EXP;
    constexpr size_t Q8_ROW_BYTES   = (D_MODEL / 32) * 36;
    constexpr size_t GATE_ROW_BYTES = (D_MODEL / 256) * 136;

    q.submit([&](sycl::handler & h) {
        sycl::local_accessor<BlockQ8_1, 1> slm_x(sycl::range<1>(XGLOBAL ? 1 : (D_MODEL / 32)), h);
        sycl::local_accessor<float, 1>     slm_hid(sycl::range<1>(FUSED_SGS), h);
        h.parallel_for(
            sycl::nd_range<1>(static_cast<size_t>(NT * WGS_PER_TOKEN) * FUSED_WG, FUSED_WG),
            [=](sycl::nd_item<1> item) [[sycl::reqd_sub_group_size(SG_SIZE)]] {
                auto sg = item.get_sub_group();
                const int group  = static_cast<int>(item.get_group(0));
                const int row    = group / WGS_PER_TOKEN;
                const int wg_id  = group % WGS_PER_TOKEN;
                const DeviceHitPlan & hits = plan[row];
                const int wg_grp = wg_id / WGS_PER_EXP;
                if (wg_grp > 0 && (wg_grp - 1) >= hits.hit_count) return;

                const int wg_blk = wg_id % WGS_PER_EXP;
                const int tid    = static_cast<int>(item.get_local_id(0));
                const int sg_id  = tid / SG_SIZE;
                const int lid    = static_cast<int>(sg.get_local_id()[0]);
                auto slm_x_ptr   = slm_x.template get_multi_ptr<sycl::access::decorated::no>().get();

                if (!XGLOBAL) {
                    if (tid < (D_MODEL / 32)) {
                        slm_x_ptr[tid] = x_q8[row * (D_MODEL / 32) + tid];
                    }
                    sycl::group_barrier(item.get_group());
                }
                const BlockQ8_1 * xp = XGLOBAL ? (x_q8 + row * (D_MODEL / 32)) : slm_x_ptr;

                const int32_t r = wg_blk * FUSED_SGS + sg_id;
                float g = 0.0f, u = 0.0f;
                if (wg_grp == 0) {
                    const size_t off = static_cast<size_t>(r) * Q8_ROW_BYTES;
                    rowpair_q8_0(shexp_gate_w + off, shexp_up_w + off, xp, lid, g, u);
                } else {
                    const int k = wg_grp - 1;
                    const size_t off = static_cast<size_t>(r) * GATE_ROW_BYTES;
                    rowpair_iq4xs_v(hits.gate_ptrs[k] + off, hits.up_ptrs[k] + off, xp, lid, g, u);
                }

                const float rg = sycl::reduce_over_group(sg, g, sycl::plus<float>());
                const float ru = sycl::reduce_over_group(sg, u, sycl::plus<float>());
                if (lid == 0) {
                    slm_hid[sg_id] = qwen4::gpu::silu_dev(rg) * ru;
                }
                sycl::group_barrier(item.get_group());
                if (sg_id == 0) {
                    BlockQ8_1 * dst_blk = (wg_grp == 0)
                        ? (shexp_hid_q8_out + row * WGS_PER_EXP + wg_blk)
                        : (hit_hid_q8_out + (row * N_EXPERTS_USED + wg_grp - 1) * WGS_PER_EXP + wg_blk);
                    qwen4::gpu::quantize_block_q8_1_sg16(sg, lid, slm_hid[lid * 2], slm_hid[lid * 2 + 1], dst_blk);
                }
            });
    });
}


// ============================================================================
// 3. True 2-token (verify2 / NT=2) weight-sharing MoE hit kernels
//    Reads shared expert weights AND overlapping routed expert weights ONCE
//    for both tokens (bit-exact with NT=2 independent launches).
// ============================================================================
inline void rowpair_q8_0_t2(const uint8_t * r0, const uint8_t * r1,
                            const BlockQ8_1 * x0, const BlockQ8_1 * x1,
                            int lid,
                            float & a00, float & a01,
                            float & a10, float & a11) {
    constexpr int NB4 = (D_MODEL / 32) >> 2; // 16
    const int blk_in_sg = lid >> 2;
    const int q_pair    = lid & 3;
    float acc00 = 0.0f, acc01 = 0.0f, acc10 = 0.0f, acc11 = 0.0f;
    for (int b4 = 0; b4 < NB4; ++b4) {
        const int b = b4 * 4 + blk_in_sg;
        const BlockQ8_1 & xb0 = x0[b];
        const BlockQ8_1 & xb1 = x1[b];
        const int32_t x0q0 = xb0.qs[q_pair * 2 + 0], x0q1 = xb0.qs[q_pair * 2 + 1];
        const int32_t x1q0 = xb1.qs[q_pair * 2 + 0], x1q1 = xb1.qs[q_pair * 2 + 1];
        const float   x0d  = xb0.d, x1d = xb1.d;

        const uint8_t * p0 = r0 + static_cast<size_t>(b) * 36;
        const float   w0d  = f16u(rd32(p0), 0);
        const int32_t w0q0 = static_cast<int32_t>(rd32(p0 + 4 + q_pair * 8));
        const int32_t w0q1 = static_cast<int32_t>(rd32(p0 + 8 + q_pair * 8));
        acc00 = sycl::fma(w0d * x0d, static_cast<float>(dp4a(w0q1, x0q1, dp4a(w0q0, x0q0, 0))), acc00);
        acc10 = sycl::fma(w0d * x1d, static_cast<float>(dp4a(w0q1, x1q1, dp4a(w0q0, x1q0, 0))), acc10);

        const uint8_t * p1 = r1 + static_cast<size_t>(b) * 36;
        const float   w1d  = f16u(rd32(p1), 0);
        const int32_t w1q0 = static_cast<int32_t>(rd32(p1 + 4 + q_pair * 8));
        const int32_t w1q1 = static_cast<int32_t>(rd32(p1 + 8 + q_pair * 8));
        acc01 = sycl::fma(w1d * x0d, static_cast<float>(dp4a(w1q1, x0q1, dp4a(w1q0, x0q0, 0))), acc01);
        acc11 = sycl::fma(w1d * x1d, static_cast<float>(dp4a(w1q1, x1q1, dp4a(w1q0, x1q0, 0))), acc11);
    }
    a00 = acc00; a01 = acc01;
    a10 = acc10; a11 = acc11;
}

inline void rowpair_iq4xs_v_t2(const uint8_t * r0, const uint8_t * r1,
                               const BlockQ8_1 * x0, const BlockQ8_1 * x1,
                               int lid,
                               float & a00, float & a01,
                               float & a10, float & a11) {
    constexpr int NB = D_MODEL / 256; // 8
    const int ib   = lid >> 1;
    const int half = lid & 1;
    float acc00 = 0.0f, acc01 = 0.0f, acc10 = 0.0f, acc11 = 0.0f;
    for (int b = 0; b < NB; ++b) {
        const BlockQ8_1 & xb0 = x0[b * 8 + ib];
        const int32_t x0q0 = xb0.qs[half * 2 + 0], x0q1 = xb0.qs[half * 2 + 1];
        const int32_t x0q2 = xb0.qs[4 + half * 2 + 0], x0q3 = xb0.qs[4 + half * 2 + 1];
        const float   x0d  = xb0.d;

        const BlockQ8_1 & xb1 = x1[b * 8 + ib];
        const int32_t x1q0 = xb1.qs[half * 2 + 0], x1q1 = xb1.qs[half * 2 + 1];
        const int32_t x1q2 = xb1.qs[4 + half * 2 + 0], x1q3 = xb1.qs[4 + half * 2 + 1];
        const float   x1d  = xb1.d;

        for (int w = 0; w < 2; ++w) {
            const uint8_t * p = (w ? r1 : r0) + static_cast<size_t>(b) * 136;
            const uint32_t hdr0 = rd32(p);
            const uint32_t hdr1 = rd32(p + 4);
            const int ls = static_cast<int>(((hdr1 >> (4 * ib)) & 0x0Fu) |
                                            (((hdr0 >> 16) >> (2 * ib)) & 3u) << 4);
            const float dl = f16u(hdr0, 0) * static_cast<float>(ls - 32);
            const sycl::uint2 q8 = *reinterpret_cast<const sycl::uint2 *>(p + 8 + ib * 16 + half * 8);
            const auto first  = decode_iq4_xs_word(q8.x());
            const auto second = decode_iq4_xs_word(q8.y());
            const int32_t fx = static_cast<int32_t>(first.x()),  fy = static_cast<int32_t>(first.y());
            const int32_t sx = static_cast<int32_t>(second.x()), sy = static_cast<int32_t>(second.y());

            int32_t s0 = dp4a(fx, x0q0, 0);
            s0 = dp4a(fy, x0q2, s0);
            s0 = dp4a(sx, x0q1, s0);
            s0 = dp4a(sy, x0q3, s0);

            int32_t s1 = dp4a(fx, x1q0, 0);
            s1 = dp4a(fy, x1q2, s1);
            s1 = dp4a(sx, x1q1, s1);
            s1 = dp4a(sy, x1q3, s1);

            if (w) {
                acc01 = sycl::fma(dl * x0d, static_cast<float>(s0), acc01);
                acc11 = sycl::fma(dl * x1d, static_cast<float>(s1), acc11);
            } else {
                acc00 = sycl::fma(dl * x0d, static_cast<float>(s0), acc00);
                acc10 = sycl::fma(dl * x1d, static_cast<float>(s1), acc10);
            }
        }
    }
    a00 = acc00; a01 = acc01;
    a10 = acc10; a11 = acc11;
}

inline void launch_shexp_and_moe_hit_gate_up_q8_t2_reuse(
        sycl::queue & q,
        const uint8_t * shexp_gate_w,
        const uint8_t * shexp_up_w,
        const DeviceHitPlan * plan,
        const BlockQ8_1 * x_q8,
        BlockQ8_1 * shexp_hid_q8_out,
        BlockQ8_1 * hit_hid_q8_out) {
    constexpr int FUSED_WG = 512;
    constexpr int FUSED_SGS = FUSED_WG / SG_SIZE; // 32
    constexpr int WGS_PER_EXP = D_FF_EXP / FUSED_SGS; // 16
    constexpr int N_GROUPS = 1 + 2 * N_EXPERTS_USED;  // 17 (0=shexp, 1..8=tok0, 9..16=tok1-only)
    constexpr int X_BLKS = D_MODEL / 32;              // 64
    constexpr size_t Q8_ROW_BYTES   = X_BLKS * 36;
    constexpr size_t GATE_ROW_BYTES = (D_MODEL / 256) * 136;

    q.submit([&](sycl::handler & h) {
        sycl::local_accessor<BlockQ8_1, 1> slm_x(sycl::range<1>(2 * X_BLKS), h);
        sycl::local_accessor<float, 1>     slm_hid(sycl::range<1>(2 * FUSED_SGS), h);
        h.parallel_for(
            sycl::nd_range<1>(static_cast<size_t>(N_GROUPS * WGS_PER_EXP) * FUSED_WG, FUSED_WG),
            [=](sycl::nd_item<1> item) [[sycl::reqd_sub_group_size(SG_SIZE)]] {
                auto sg = item.get_sub_group();
                const int group  = static_cast<int>(item.get_group(0));
                const int wg_grp = group / WGS_PER_EXP;
                const int wg_blk = group % WGS_PER_EXP;
                const DeviceHitPlan & h0 = plan[0];
                const DeviceHitPlan & h1 = plan[1];

                int mode = 0; // 0=both(shexp), 1=both(routed), 2=tok0-only, 3=tok1-only
                int k0 = -1, k1 = -1;
                if (wg_grp == 0) {
                    mode = 0;
                } else if (wg_grp <= N_EXPERTS_USED) {
                    k0 = wg_grp - 1;
                    if (k0 >= h0.hit_count) return;
                    const uint8_t * gp = h0.gate_ptrs[k0];
                    for (int j = 0; j < h1.hit_count; ++j) {
                        if (h1.gate_ptrs[j] == gp) { k1 = j; break; }
                    }
                    mode = (k1 >= 0) ? 1 : 2;
                } else {
                    k1 = wg_grp - 1 - N_EXPERTS_USED;
                    if (k1 >= h1.hit_count) return;
                    const uint8_t * gp = h1.gate_ptrs[k1];
                    for (int j = 0; j < h0.hit_count; ++j) {
                        if (h0.gate_ptrs[j] == gp) return; // handled by tok0 group
                    }
                    mode = 3;
                }

                const int tid   = static_cast<int>(item.get_local_id(0));
                const int sg_id = tid / SG_SIZE;
                const int lid   = static_cast<int>(sg.get_local_id()[0]);
                auto slm_x_ptr  = slm_x.template get_multi_ptr<sycl::access::decorated::no>().get();

                if (mode <= 1) {
                    if (tid < 2 * X_BLKS) {
                        slm_x_ptr[tid] = x_q8[tid];
                    }
                } else if (mode == 2) {
                    if (tid < X_BLKS) {
                        slm_x_ptr[tid] = x_q8[tid];
                    }
                } else {
                    if (tid < X_BLKS) {
                        slm_x_ptr[tid] = x_q8[X_BLKS + tid];
                    }
                }
                sycl::group_barrier(item.get_group());

                const int32_t r = wg_blk * FUSED_SGS + sg_id;
                if (mode <= 1) {
                    float g0 = 0.0f, u0 = 0.0f, g1 = 0.0f, u1 = 0.0f;
                    if (mode == 0) {
                        const size_t off = static_cast<size_t>(r) * Q8_ROW_BYTES;
                        rowpair_q8_0_t2(shexp_gate_w + off, shexp_up_w + off,
                                        slm_x_ptr, slm_x_ptr + X_BLKS, lid,
                                        g0, u0, g1, u1);
                    } else {
                        const size_t off = static_cast<size_t>(r) * GATE_ROW_BYTES;
                        rowpair_iq4xs_v_t2(h0.gate_ptrs[k0] + off, h0.up_ptrs[k0] + off,
                                           slm_x_ptr, slm_x_ptr + X_BLKS, lid,
                                           g0, u0, g1, u1);
                    }
                    const float rg0 = sycl::reduce_over_group(sg, g0, sycl::plus<float>());
                    const float ru0 = sycl::reduce_over_group(sg, u0, sycl::plus<float>());
                    const float rg1 = sycl::reduce_over_group(sg, g1, sycl::plus<float>());
                    const float ru1 = sycl::reduce_over_group(sg, u1, sycl::plus<float>());
                    if (lid == 0) {
                        slm_hid[sg_id]             = qwen4::gpu::silu_dev(rg0) * ru0;
                        slm_hid[FUSED_SGS + sg_id] = qwen4::gpu::silu_dev(rg1) * ru1;
                    }
                    sycl::group_barrier(item.get_group());
                    if (sg_id == 0) {
                        BlockQ8_1 * dst0 = (mode == 0)
                            ? (shexp_hid_q8_out + 0 * WGS_PER_EXP + wg_blk)
                            : (hit_hid_q8_out + (0 * N_EXPERTS_USED + k0) * WGS_PER_EXP + wg_blk);
                        qwen4::gpu::quantize_block_q8_1_sg16(sg, lid, slm_hid[lid * 2], slm_hid[lid * 2 + 1], dst0);
                    } else if (sg_id == 1) {
                        BlockQ8_1 * dst1 = (mode == 0)
                            ? (shexp_hid_q8_out + 1 * WGS_PER_EXP + wg_blk)
                            : (hit_hid_q8_out + (1 * N_EXPERTS_USED + k1) * WGS_PER_EXP + wg_blk);
                        qwen4::gpu::quantize_block_q8_1_sg16(
                            sg, lid, slm_hid[FUSED_SGS + lid * 2], slm_hid[FUSED_SGS + lid * 2 + 1], dst1);
                    }
                } else {
                    float g = 0.0f, u = 0.0f;
                    const size_t off = static_cast<size_t>(r) * GATE_ROW_BYTES;
                    if (mode == 2) {
                        rowpair_iq4xs_v(h0.gate_ptrs[k0] + off, h0.up_ptrs[k0] + off, slm_x_ptr, lid, g, u);
                    } else {
                        rowpair_iq4xs_v(h1.gate_ptrs[k1] + off, h1.up_ptrs[k1] + off, slm_x_ptr, lid, g, u);
                    }
                    const float rg = sycl::reduce_over_group(sg, g, sycl::plus<float>());
                    const float ru = sycl::reduce_over_group(sg, u, sycl::plus<float>());
                    if (lid == 0) {
                        slm_hid[sg_id] = qwen4::gpu::silu_dev(rg) * ru;
                    }
                    sycl::group_barrier(item.get_group());
                    if (sg_id == 0) {
                        BlockQ8_1 * dst = (mode == 2)
                            ? (hit_hid_q8_out + (0 * N_EXPERTS_USED + k0) * WGS_PER_EXP + wg_blk)
                            : (hit_hid_q8_out + (1 * N_EXPERTS_USED + k1) * WGS_PER_EXP + wg_blk);
                        qwen4::gpu::quantize_block_q8_1_sg16(sg, lid, slm_hid[lid * 2], slm_hid[lid * 2 + 1], dst);
                    }
                }
            });
    });
}

inline void q4k_eval_one(const uint8_t * blk, const BlockQ8_1 * xk, int c, int l8, float & ea) {
    const sycl::uint4 hdr = *reinterpret_cast<const sycl::uint4 *>(blk);
    const sycl::uint2 q   = *reinterpret_cast<const sycl::uint2 *>(blk + 16 + c * 32 + l8 * 8);
    const float d    = f16u(hdr.x(), 0);
    const float dmin = f16u(hdr.x(), 16);
    float d1, min1, d2, min2;
    qwen4::gpu::unpack_k4_scales(c, hdr.y(), hdr.z(), hdr.w(), d, dmin, d1, min1, d2, min2);
    const BlockQ8_1 & xlo = xk[c * 2 + 0];
    const BlockQ8_1 & xhi = xk[c * 2 + 1];
    const int32_t ql0 = static_cast<int32_t>(q.x() & 0x0F0F0F0Fu);
    const int32_t ql1 = static_cast<int32_t>(q.y() & 0x0F0F0F0Fu);
    const int32_t qh0 = static_cast<int32_t>((q.x() >> 4) & 0x0F0F0F0Fu);
    const int32_t qh1 = static_cast<int32_t>((q.y() >> 4) & 0x0F0F0F0Fu);
    const int32_t sl  = dp4a(ql1, xlo.qs[l8 * 2 + 1], dp4a(ql0, xlo.qs[l8 * 2 + 0], 0));
    const int32_t sh  = dp4a(qh1, xhi.qs[l8 * 2 + 1], dp4a(qh0, xhi.qs[l8 * 2 + 0], 0));
    ea = sycl::fma(-0.25f, sycl::fma(min1, xlo.s, min2 * xhi.s),
                   sycl::fma(d1 * xlo.d, static_cast<float>(sl),
                             sycl::fma(d2 * xhi.d, static_cast<float>(sh), 0.0f)));
}

inline void q4k_eval_two(const uint8_t * blk,
                         const BlockQ8_1 * xk0, const BlockQ8_1 * xk1,
                         int c, int l8,
                         float & ea0, float & ea1) {
    const sycl::uint4 hdr = *reinterpret_cast<const sycl::uint4 *>(blk);
    const sycl::uint2 q   = *reinterpret_cast<const sycl::uint2 *>(blk + 16 + c * 32 + l8 * 8);
    const float d    = f16u(hdr.x(), 0);
    const float dmin = f16u(hdr.x(), 16);
    float d1, min1, d2, min2;
    qwen4::gpu::unpack_k4_scales(c, hdr.y(), hdr.z(), hdr.w(), d, dmin, d1, min1, d2, min2);
    const int32_t ql0 = static_cast<int32_t>(q.x() & 0x0F0F0F0Fu);
    const int32_t ql1 = static_cast<int32_t>(q.y() & 0x0F0F0F0Fu);
    const int32_t qh0 = static_cast<int32_t>((q.x() >> 4) & 0x0F0F0F0Fu);
    const int32_t qh1 = static_cast<int32_t>((q.y() >> 4) & 0x0F0F0F0Fu);

    const BlockQ8_1 & x0lo = xk0[c * 2 + 0];
    const BlockQ8_1 & x0hi = xk0[c * 2 + 1];
    const int32_t sl0 = dp4a(ql1, x0lo.qs[l8 * 2 + 1], dp4a(ql0, x0lo.qs[l8 * 2 + 0], 0));
    const int32_t sh0 = dp4a(qh1, x0hi.qs[l8 * 2 + 1], dp4a(qh0, x0hi.qs[l8 * 2 + 0], 0));
    ea0 = sycl::fma(-0.25f, sycl::fma(min1, x0lo.s, min2 * x0hi.s),
                    sycl::fma(d1 * x0lo.d, static_cast<float>(sl0),
                              sycl::fma(d2 * x0hi.d, static_cast<float>(sh0), 0.0f)));

    const BlockQ8_1 & x1lo = xk1[c * 2 + 0];
    const BlockQ8_1 & x1hi = xk1[c * 2 + 1];
    const int32_t sl1 = dp4a(ql1, x1lo.qs[l8 * 2 + 1], dp4a(ql0, x1lo.qs[l8 * 2 + 0], 0));
    const int32_t sh1 = dp4a(qh1, x1hi.qs[l8 * 2 + 1], dp4a(qh0, x1hi.qs[l8 * 2 + 0], 0));
    ea1 = sycl::fma(-0.25f, sycl::fma(min1, x1lo.s, min2 * x1hi.s),
                    sycl::fma(d1 * x1lo.d, static_cast<float>(sl1),
                              sycl::fma(d2 * x1hi.d, static_cast<float>(sh1), 0.0f)));
}

inline void launch_shexp_and_moe_hit_down_q8_t2_reuse(
        sycl::queue & q,
        const uint8_t * shexp_down_w,
        const BlockQ8_1 * shexp_hid_q8,
        const float * gate_logit_ptr,
        const DeviceHitPlan * plan,
        const BlockQ8_1 * hit_hid_q8,
        float * block_out) {
    constexpr int SPLIT_K = 2;
    constexpr int ROWS_PER_WG = qwen4::gpu::SGS_PER_WG / SPLIT_K; // 4 rows/WG
    constexpr int BLKS_PER_EXP = D_FF_EXP / 32;                   // 16
    constexpr int SHEXP_BLKS   = D_FF_SHEXP / 32;                 // 16
    constexpr size_t SHEXP_DOWN_ROW_BYTES = SHEXP_BLKS * 36;
    constexpr size_t EXP_DOWN_ROW_BYTES   = (D_FF_EXP / 256) * 144;
    const size_t n_wgs = static_cast<size_t>(D_MODEL / ROWS_PER_WG); // 512 WGs

    q.submit([&](sycl::handler & h) {
        sycl::local_accessor<float, 1> slm(sycl::range<1>(2 * ROWS_PER_WG * SPLIT_K), h);
        h.parallel_for(
            sycl::nd_range<1>(n_wgs * qwen4::gpu::WG_SIZE, qwen4::gpu::WG_SIZE),
            [=](sycl::nd_item<1> item) [[sycl::reqd_sub_group_size(SG_SIZE)]] {
                auto sg = item.get_sub_group();
                const int sg_in_wg = static_cast<int>(item.get_local_id(0)) / SG_SIZE;
                const int lid      = static_cast<int>(sg.get_local_id()[0]);
                const size_t wg_id = item.get_group(0);
                const DeviceHitPlan & h0 = plan[0];
                const DeviceHitPlan & h1 = plan[1];
                const int local_r = sg_in_wg / SPLIT_K;
                const int k_split = sg_in_wg & 1;
                const int32_t r   = static_cast<int32_t>(wg_id) * ROWS_PER_WG + local_r;
                const int c  = lid >> 2;
                const int l8 = lid & 3;

                // 1. Shared expert (Q8_0): read weights ONCE for both tokens
                const uint8_t * sh_row = shexp_down_w + static_cast<size_t>(r) * SHEXP_DOWN_ROW_BYTES;
                const BlockQ8_1 * sx0  = shexp_hid_q8;
                const BlockQ8_1 * sx1  = shexp_hid_q8 + SHEXP_BLKS;
                float sa0 = 0.0f, sa1 = 0.0f;
                const int blk_in_sg = lid >> 2;
                const int q_pair    = lid & 3;
                for (int b4 = k_split; b4 < (SHEXP_BLKS >> 2); b4 += SPLIT_K) {
                    const int b = b4 * 4 + blk_in_sg;
                    const uint8_t * p = sh_row + static_cast<size_t>(b) * 36;
                    const float   wd  = f16u(rd32(p), 0);
                    const int32_t wq0 = static_cast<int32_t>(rd32(p + 4 + q_pair * 8));
                    const int32_t wq1 = static_cast<int32_t>(rd32(p + 8 + q_pair * 8));
                    const BlockQ8_1 & xb0 = sx0[b];
                    const BlockQ8_1 & xb1 = sx1[b];
                    sa0 = sycl::fma(wd * xb0.d,
                                    static_cast<float>(dp4a(wq1, xb0.qs[q_pair * 2 + 1], dp4a(wq0, xb0.qs[q_pair * 2 + 0], 0))),
                                    sa0);
                    sa1 = sycl::fma(wd * xb1.d,
                                    static_cast<float>(dp4a(wq1, xb1.qs[q_pair * 2 + 1], dp4a(wq0, xb1.qs[q_pair * 2 + 0], 0))),
                                    sa1);
                }
                float tot0 = qwen4::gpu::sigmoid_dev(gate_logit_ptr[0]) * sa0;
                float tot1 = qwen4::gpu::sigmoid_dev(gate_logit_ptr[N_EXPERTS + 1]) * sa1;

                // 2. Routed experts (Q4_K): deduplicate between h0 and h1
                const size_t eoff = static_cast<size_t>(r) * EXP_DOWN_ROW_BYTES + static_cast<size_t>(k_split) * 144;
                uint32_t done1_mask = 0u;
                for (int k0 = 0; k0 < h0.hit_count; ++k0) {
                    const uint8_t * dp = h0.down_ptrs[k0];
                    int k1 = -1;
                    for (int j = 0; j < h1.hit_count; ++j) {
                        if (h1.down_ptrs[j] == dp) { k1 = j; break; }
                    }
                    const BlockQ8_1 * xk0 = hit_hid_q8 + (0 * N_EXPERTS_USED + k0) * BLKS_PER_EXP + k_split * 8;
                    if (k1 >= 0) {
                        done1_mask |= (1u << k1);
                        const BlockQ8_1 * xk1 = hit_hid_q8 + (1 * N_EXPERTS_USED + k1) * BLKS_PER_EXP + k_split * 8;
                        float ea0, ea1;
                        q4k_eval_two(dp + eoff, xk0, xk1, c, l8, ea0, ea1);
                        tot0 = sycl::fma(h0.weights[k0], ea0, tot0);
                        tot1 = sycl::fma(h1.weights[k1], ea1, tot1);
                    } else {
                        float ea0;
                        q4k_eval_one(dp + eoff, xk0, c, l8, ea0);
                        tot0 = sycl::fma(h0.weights[k0], ea0, tot0);
                    }
                }
                for (int k1 = 0; k1 < h1.hit_count; ++k1) {
                    if (done1_mask & (1u << k1)) continue;
                    const BlockQ8_1 * xk1 = hit_hid_q8 + (1 * N_EXPERTS_USED + k1) * BLKS_PER_EXP + k_split * 8;
                    float ea1;
                    q4k_eval_one(h1.down_ptrs[k1] + eoff, xk1, c, l8, ea1);
                    tot1 = sycl::fma(h1.weights[k1], ea1, tot1);
                }

                const float s0 = sycl::reduce_over_group(sg, tot0, sycl::plus<float>());
                const float s1 = sycl::reduce_over_group(sg, tot1, sycl::plus<float>());
                if (lid == 0) {
                    slm[local_r * SPLIT_K + k_split] = s0;
                    slm[ROWS_PER_WG * SPLIT_K + local_r * SPLIT_K + k_split] = s1;
                }
                sycl::group_barrier(item.get_group());
                if (k_split == 0 && lid == 0) {
                    block_out[0 * D_MODEL + r] = slm[local_r * SPLIT_K + 0] + slm[local_r * SPLIT_K + 1];
                    block_out[1 * D_MODEL + r] = slm[ROWS_PER_WG * SPLIT_K + local_r * SPLIT_K + 0]
                                               + slm[ROWS_PER_WG * SPLIT_K + local_r * SPLIT_K + 1];
                }
            });
    });
}

} // namespace qwen4::gpu::moehit
