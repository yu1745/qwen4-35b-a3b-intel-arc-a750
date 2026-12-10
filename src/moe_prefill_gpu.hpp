#pragma once

// Prefill MoE expert kernels with one work-item per output row.
//
// A work-group takes a tile of up to T tokens routed to one expert. It stages the tile's
// Q8_1 activations in local memory once, and every work-item decodes the 4-bit weights of
// its row a single time and applies them to all T tokens (the activations are broadcast
// reads). The earlier kernels (moe_tile_*_impl) decoded the weights again for every four
// tokens and synchronized the work-group for every 256 input columns.

#include "gpu_kernels.hpp"
#include "dense_prefill_xmx.hpp"

namespace qwen4::gpu {

inline constexpr int MOE_PF_WG = 256;

// The eight 4-bit IQ4_XS codes of a weight word as two words of four int8 values:
// lo holds the low nibbles (elements 0..3 of the word), hi the high nibbles.
inline void iq4_decode_word(uint32_t q, int32_t & lo, int32_t & hi) {
    static constexpr uint8_t KVAL_U8[16] = {
        0x81u, 0x98u, 0xADu, 0xBFu, 0xCFu, 0xDDu, 0xEAu, 0xF6u,
        1u, 13u, 25u, 38u, 53u, 69u, 89u, 113u
    };
    lo = static_cast<int32_t>(
        static_cast<uint32_t>(KVAL_U8[(q >>  0) & 0x0Fu]) |
        (static_cast<uint32_t>(KVAL_U8[(q >>  8) & 0x0Fu]) << 8) |
        (static_cast<uint32_t>(KVAL_U8[(q >> 16) & 0x0Fu]) << 16) |
        (static_cast<uint32_t>(KVAL_U8[(q >> 24) & 0x0Fu]) << 24));
    hi = static_cast<int32_t>(
        static_cast<uint32_t>(KVAL_U8[(q >>  4) & 0x0Fu]) |
        (static_cast<uint32_t>(KVAL_U8[(q >> 12) & 0x0Fu]) << 8) |
        (static_cast<uint32_t>(KVAL_U8[(q >> 20) & 0x0Fu]) << 16) |
        (static_cast<uint32_t>(KVAL_U8[(q >> 28) & 0x0Fu]) << 24));
}

// gate/up (IQ4_XS, D_MODEL -> D_FF_EXP) + SwiGLU + Q8_1 quantization of the hidden row.
// Grid: tiles x 2 halves of the D_FF_EXP rows. Tile t covers tok_list[offset .. offset+count).
template <int T>
inline void launch_moe_pf_gate_up(
        sycl::queue & q,
        const PrefillBucketTile * tiles,
        int32_t n_tiles,
        const int32_t * tok_list,
        const BlockQ8_1 * x_q8,
        BlockQ8_1 * hid_q8_all) {
    if (n_tiles <= 0) return;
    constexpr int WG = MOE_PF_WG;
    static_assert(D_FF_EXP == 2 * WG, "two work-groups cover the expert's hidden rows");
    constexpr int XB = D_MODEL / 32;                       // Q8_1 blocks per token: 64
    constexpr int XW = D_MODEL / 4;                        // int8x4 words per token: 512
    constexpr size_t ROW_BYTES = (D_MODEL / 256) * 136;    // IQ4_XS row: 1088
    q.submit([&](sycl::handler & h) {
        sycl::local_accessor<int32_t, 1> slm_x(sycl::range<1>(T * XW), h);
        sycl::local_accessor<float, 1> slm_d(sycl::range<1>(T * XB), h);
        sycl::local_accessor<float, 1> slm_h(sycl::range<1>(T * WG), h);
        h.parallel_for(
            sycl::nd_range<2>(sycl::range<2>(static_cast<size_t>(n_tiles), 2 * WG), sycl::range<2>(1, WG)),
            [=](sycl::nd_item<2> item) [[sycl::reqd_sub_group_size(SG_SIZE)]] {
                const PrefillBucketTile tile = tiles[item.get_group(0)];
                const int half = static_cast<int>(item.get_group(1));
                const int lid = static_cast<int>(item.get_local_id(1));
                int32_t * sx = slm_x.template get_multi_ptr<sycl::access::decorated::no>().get();
                float * sd = slm_d.template get_multi_ptr<sycl::access::decorated::no>().get();
                for (int u = lid; u < T * XB * 8; u += WG) {
                    const int w = u & 7;
                    const int tb = u >> 3;
                    const int t = tb / XB, b = tb % XB;
                    const int tt = sycl::min(t, tile.count - 1);
                    const BlockQ8_1 * xb = x_q8 + static_cast<size_t>(tok_list[tile.offset + tt]) * XB + b;
                    sx[t * XW + b * 8 + w] = xb->qs[w];
                    if (w == 0) sd[tb] = xb->d;
                }
                sycl::group_barrier(item.get_group());

                const int r = half * WG + lid;
                float * sh = slm_h.template get_multi_ptr<sycl::access::decorated::no>().get();  // T x WG
                #pragma unroll 1
                for (int pass = 0; pass < 2; ++pass) {
                    const uint8_t * w_row = tile.exp_ptr + (pass ? EXP_GATE_BYTES : 0) + static_cast<size_t>(r) * ROW_BYTES;
                    float acc[T];
                    #pragma unroll
                    for (int t = 0; t < T; ++t) acc[t] = 0.0f;
                    #pragma unroll 1
                    for (int kb = 0; kb < D_MODEL / 256; ++kb) {
                        const uint8_t * wb = w_row + kb * 136;
                        const sycl::uint2 wh = *reinterpret_cast<const sycl::uint2 *>(wb);
                        const float wd = load_f16_from_u32(wh.x(), 0);
                        #pragma unroll 1
                        for (int ib = 0; ib < 8; ++ib) {
                            const int ls = static_cast<int>(((wh.y() >> (4 * ib)) & 0x0Fu) | (((wh.x() >> (16 + 2 * ib)) & 3u) << 4));
                            const float dl = wd * static_cast<float>(ls - 32);
                            const sycl::uint2 q0 = *reinterpret_cast<const sycl::uint2 *>(wb + 8 + ib * 16);
                            const sycl::uint2 q1 = *reinterpret_cast<const sycl::uint2 *>(wb + 16 + ib * 16);
                            int32_t w[8];
                            iq4_decode_word(q0.x(), w[0], w[4]);
                            iq4_decode_word(q0.y(), w[1], w[5]);
                            iq4_decode_word(q1.x(), w[2], w[6]);
                            iq4_decode_word(q1.y(), w[3], w[7]);
                            const int blk = kb * 8 + ib;
                            #pragma unroll
                            for (int t = 0; t < T; ++t) {
                                const sycl::int4 xa = *reinterpret_cast<const sycl::int4 *>(sx + t * XW + blk * 8);
                                const sycl::int4 xc = *reinterpret_cast<const sycl::int4 *>(sx + t * XW + blk * 8 + 4);
                                int32_t si = dp4a_ss(w[0], xa.x(), 0);
                                si = dp4a_ss(w[1], xa.y(), si);
                                si = dp4a_ss(w[2], xa.z(), si);
                                si = dp4a_ss(w[3], xa.w(), si);
                                si = dp4a_ss(w[4], xc.x(), si);
                                si = dp4a_ss(w[5], xc.y(), si);
                                si = dp4a_ss(w[6], xc.z(), si);
                                si = dp4a_ss(w[7], xc.w(), si);
                                acc[t] = sycl::fma(dl * sd[t * XB + blk], static_cast<float>(si), acc[t]);
                            }
                        }
                    }
                    #pragma unroll
                    for (int t = 0; t < T; ++t) {
                        if (pass == 0) sh[t * WG + lid] = acc[t];
                        else sh[t * WG + lid] = silu_dev(sh[t * WG + lid]) * acc[t];
                    }
                }
                sycl::group_barrier(item.get_group());
                auto sg = item.get_sub_group();
                const int sg_id = lid / SG_SIZE;
                const int lane = lid % SG_SIZE;
                constexpr int N_SG = WG / SG_SIZE;
                constexpr int BLK_PER_WG = WG / 32;
                for (int qb = sg_id; qb < T * BLK_PER_WG; qb += N_SG) {
                    const int t = qb / BLK_PER_WG, b = qb % BLK_PER_WG;
                    if (t >= tile.count) break;
                    const float v0 = sh[t * WG + b * 32 + lane * 2];
                    const float v1 = sh[t * WG + b * 32 + lane * 2 + 1];
                    quantize_block_q8_1_sg16(
                        sg, lane, v0, v1,
                        hid_q8_all + static_cast<size_t>(tile.offset + t) * (D_FF_EXP / 32) + half * BLK_PER_WG + b);
                }
            });
    });
}

// down (Q4_K, D_FF_EXP -> D_MODEL), written to tok_exp[(tok * 8 + slot) * D_MODEL + row].
// Grid: tiles x D_MODEL / 256 row groups.
template <int T, typename OutT = float>
inline void launch_moe_pf_down(
        sycl::queue & q,
        const PrefillBucketTile * tiles,
        int32_t n_tiles,
        const int32_t * tok_list,
        const int32_t * slot_list,
        const BlockQ8_1 * hid_q8_all,
        OutT * tok_exp) {
    if (n_tiles <= 0) return;
    constexpr int WG = MOE_PF_WG;
    constexpr int HB = D_FF_EXP / 32;                      // 16 blocks per hidden row
    constexpr int HW = D_FF_EXP / 4;                       // 128 words
    constexpr size_t ROW_BYTES = (D_FF_EXP / 256) * 144;   // Q4_K row: 288
    q.submit([&](sycl::handler & h) {
        sycl::local_accessor<int32_t, 1> slm_x(sycl::range<1>(T * HW), h);
        sycl::local_accessor<float, 1> slm_d(sycl::range<1>(T * HB), h);
        sycl::local_accessor<float, 1> slm_s(sycl::range<1>(T * HB), h);
        sycl::local_accessor<int32_t, 1> slm_dst(sycl::range<1>(T), h);
        h.parallel_for(
            sycl::nd_range<2>(sycl::range<2>(static_cast<size_t>(n_tiles), static_cast<size_t>(D_MODEL)),
                              sycl::range<2>(1, WG)),
            [=](sycl::nd_item<2> item) [[sycl::reqd_sub_group_size(SG_SIZE)]] {
                const PrefillBucketTile tile = tiles[item.get_group(0)];
                const int lid = static_cast<int>(item.get_local_id(1));
                const int row = static_cast<int>(item.get_group(1)) * WG + lid;
                int32_t * sx = slm_x.template get_multi_ptr<sycl::access::decorated::no>().get();
                float * sd = slm_d.template get_multi_ptr<sycl::access::decorated::no>().get();
                float * ss = slm_s.template get_multi_ptr<sycl::access::decorated::no>().get();
                int32_t * sdst = slm_dst.template get_multi_ptr<sycl::access::decorated::no>().get();
                for (int u = lid; u < T * HB * 8; u += WG) {
                    const int w = u & 7;
                    const int tb = u >> 3;
                    const int t = tb / HB, b = tb % HB;
                    const int tt = sycl::min(t, tile.count - 1);
                    const BlockQ8_1 * xb = hid_q8_all + static_cast<size_t>(tile.offset + tt) * HB + b;
                    sx[t * HW + b * 8 + w] = xb->qs[w];
                    if (w == 0) { sd[tb] = xb->d; ss[tb] = xb->s; }
                }
                if (lid < T) {
                    const int tt = sycl::min(lid, tile.count - 1);
                    sdst[lid] = tok_list[tile.offset + tt] * N_EXPERTS_USED + slot_list[tile.offset + tt];
                }
                sycl::group_barrier(item.get_group());

                const uint8_t * base = tile.exp_ptr + EXP_GATE_BYTES + EXP_UP_BYTES + static_cast<size_t>(row) * ROW_BYTES;
                float acc[T];
                #pragma unroll
                for (int t = 0; t < T; ++t) acc[t] = 0.0f;
                for (int kb = 0; kb < D_FF_EXP / 256; ++kb) {
                    const uint8_t * blk = base + kb * 144;
                    const sycl::uint4 hdr = *reinterpret_cast<const sycl::uint4 *>(blk);
                    const float d    = load_f16_from_u32(hdr.x(), 0);
                    const float dmin = load_f16_from_u32(hdr.x(), 16);
                    #pragma unroll 1
                    for (int c = 0; c < 4; ++c) {
                        float d1, min1, d2, min2;
                        unpack_k4_scales(c, hdr.y(), hdr.z(), hdr.w(), d, dmin, d1, min1, d2, min2);
                        const sycl::uint4 qa = *reinterpret_cast<const sycl::uint4 *>(blk + 16 + c * 32);
                        const sycl::uint4 qb = *reinterpret_cast<const sycl::uint4 *>(blk + 32 + c * 32);
                        const uint32_t qw[8] = {qa.x(), qa.y(), qa.z(), qa.w(), qb.x(), qb.y(), qb.z(), qb.w()};
                        int32_t lo[8], hi[8];
                        #pragma unroll
                        for (int i = 0; i < 8; ++i) {
                            lo[i] = static_cast<int32_t>(qw[i] & 0x0F0F0F0Fu);
                            hi[i] = static_cast<int32_t>((qw[i] >> 4) & 0x0F0F0F0Fu);
                        }
                        const int b_lo = kb * 8 + c * 2;
                        #pragma unroll
                        for (int t = 0; t < T; ++t) {
                            const int32_t * xl = sx + t * HW + b_lo * 8;
                            const sycl::int4 x0 = *reinterpret_cast<const sycl::int4 *>(xl);
                            const sycl::int4 x1 = *reinterpret_cast<const sycl::int4 *>(xl + 4);
                            const sycl::int4 x2 = *reinterpret_cast<const sycl::int4 *>(xl + 8);
                            const sycl::int4 x3 = *reinterpret_cast<const sycl::int4 *>(xl + 12);
                            int32_t il = dp4a_ss(lo[0], x0.x(), 0);
                            il = dp4a_ss(lo[1], x0.y(), il);
                            il = dp4a_ss(lo[2], x0.z(), il);
                            il = dp4a_ss(lo[3], x0.w(), il);
                            il = dp4a_ss(lo[4], x1.x(), il);
                            il = dp4a_ss(lo[5], x1.y(), il);
                            il = dp4a_ss(lo[6], x1.z(), il);
                            il = dp4a_ss(lo[7], x1.w(), il);
                            int32_t ih = dp4a_ss(hi[0], x2.x(), 0);
                            ih = dp4a_ss(hi[1], x2.y(), ih);
                            ih = dp4a_ss(hi[2], x2.z(), ih);
                            ih = dp4a_ss(hi[3], x2.w(), ih);
                            ih = dp4a_ss(hi[4], x3.x(), ih);
                            ih = dp4a_ss(hi[5], x3.y(), ih);
                            ih = dp4a_ss(hi[6], x3.z(), ih);
                            ih = dp4a_ss(hi[7], x3.w(), ih);
                            const int bt = t * HB + b_lo;
                            float a = acc[t];
                            a = sycl::fma(d1 * sd[bt], static_cast<float>(il), a);
                            a = sycl::fma(d2 * sd[bt + 1], static_cast<float>(ih), a);
                            a = sycl::fma(-min1, ss[bt], a);
                            a = sycl::fma(-min2, ss[bt + 1], a);
                            acc[t] = a;
                        }
                    }
                }
                #pragma unroll
                for (int t = 0; t < T; ++t) {
                    if (t < tile.count) tok_exp[static_cast<size_t>(sdst[t]) * D_MODEL + row] = static_cast<OutT>(acc[t]);
                }
            });
    });
}


// ---------------- INT8 XMX MoE prefill kernels (32*TM tokens x 64 rows, 8x8x32 DPAS) ----------------
// Uses Intel Arc A750 native INT8 XMX (234 TOPS, 2x FP16 XMX): IQ4_XS and Q4_K weights decode
// directly to VNNI-4 int8x4 words matching BlockQ8_1 activations with zero fp16 conversion, and
// per-block scales are applied directly in registers via get_wi_data().

inline constexpr int MOE_PF_XMX_TILE64 = 64;
inline constexpr int MOE_PF_XMX_MIN64  = 40;
inline constexpr int MOE_PF_XMX_TILE32 = 32;
inline constexpr int MOE_PF_XMX_MIN32  = 16;

template <int TM>
inline void launch_moe_pf_gate_up_xmx_i8(
        sycl::queue & q,
        const PrefillBucketTile * tiles,
        int32_t n_tiles,
        const int32_t * tok_list,
        const BlockQ8_1 * x_q8,
        BlockQ8_1 * hid_q8_all) {
    if (n_tiles <= 0) return;
    namespace jm = sycl::ext::oneapi::experimental::matrix;
    constexpr int T       = 32 * TM;                   // 32 or 64 tokens
    constexpr int BN      = 64;                        // 64 hidden rows per WG
    constexpr int WG      = 128;                       // 16 sub-groups of 8 (4x4)
    constexpr int XB      = D_MODEL / 32;              // 64 Q8_1 blocks per token
    constexpr size_t ROW_BYTES = (D_MODEL / 256) * 136; // 1088 bytes per IQ4_XS row
    constexpr int N_RBLKS = D_FF_EXP / BN;             // 8

    q.submit([&](sycl::handler & h) {
        sycl::local_accessor<int8_t, 1> slm_a(sycl::range<1>(2 * T * 32), h);
        sycl::local_accessor<float, 1>  slm_xd(sycl::range<1>(2 * T), h);
        sycl::local_accessor<int8_t, 1> slm_b(sycl::range<1>(2 * 8 * BN * 4), h);
        sycl::local_accessor<float, 1>  slm_dl(sycl::range<1>(2 * BN), h);
        sycl::local_accessor<float, 1>  slm_h(sycl::range<1>(T * BN), h);

        h.parallel_for(
            sycl::nd_range<2>(sycl::range<2>(static_cast<size_t>(n_tiles), static_cast<size_t>(N_RBLKS) * WG),
                              sycl::range<2>(1, WG)),
            [=](sycl::nd_item<2> item) [[sycl::reqd_sub_group_size(8)]] {
                const PrefillBucketTile tile = tiles[item.get_group(0)];
                const int r_blk  = static_cast<int>(item.get_group(1));
                const int r_base = r_blk * BN;
                const int lid    = static_cast<int>(item.get_local_id(1));
                auto sg = item.get_sub_group();
                const int sg_id = lid >> 3;
                const int lane  = lid & 7;
                const int sg_m  = sg_id >> 2;          // 0..3 (each covers 8*TM tokens)
                const int sg_n  = sg_id & 3;           // 0..3 (each covers 16 rows)

                auto a_mp = slm_a.template get_multi_ptr<sycl::access::decorated::no>();
                auto b_mp = slm_b.template get_multi_ptr<sycl::access::decorated::no>();
                int32_t * a_i32 = reinterpret_cast<int32_t *>(a_mp.get());
                int32_t * b_i32 = reinterpret_cast<int32_t *>(b_mp.get());
                float * xd_ptr  = slm_xd.template get_multi_ptr<sycl::access::decorated::no>().get();
                float * dl_ptr  = slm_dl.template get_multi_ptr<sycl::access::decorated::no>().get();

                float acc_g0[TM][8] = {}, acc_g1[TM][8] = {};
                float acc_u0[TM][8] = {}, acc_u1[TM][8] = {};

                // Precompute token indices for this thread's TM activation loads
                const int a_blk  = lid >> 1;           // 0..63
                const int a_sub  = a_blk >> 5;         // 0..1
                const int a_t0   = a_blk & 31;         // 0..31
                const int a_half = lid & 1;            // 0..1
                int32_t a_tok[TM];
                #pragma unroll
                for (int mi = 0; mi < TM; ++mi) {
                    const int a_t = mi * 32 + a_t0;
                    const int a_tt = sycl::min(a_t, tile.count - 1);
                    a_tok[mi] = tok_list[tile.offset + a_tt];
                }

                const int b_row_l = lid >> 1;          // 0..63
                const int b_sub   = lid & 1;           // 0..1
                const uint8_t * gate_row = tile.exp_ptr + static_cast<size_t>(r_base + b_row_l) * ROW_BYTES;
                const uint8_t * up_row   = gate_row + EXP_GATE_BYTES;

                #pragma unroll 1
                for (int k0 = 0; k0 < XB; k0 += 2) {
                    // 1. Copy Q8_1 int8x4 blocks directly into SLM
                    #pragma unroll
                    for (int mi = 0; mi < TM; ++mi) {
                        const int a_t = mi * 32 + a_t0;
                        const BlockQ8_1 * xb = x_q8 + static_cast<size_t>(a_tok[mi]) * XB + k0 + a_sub;
                        const sycl::int4 v = *reinterpret_cast<const sycl::int4 *>(xb->qs + a_half * 4);
                        *reinterpret_cast<sycl::int4 *>(a_i32 + (a_sub * T + a_t) * 8 + a_half * 4) = v;
                        if (a_half == 0) xd_ptr[a_sub * T + a_t] = xb->d;
                    }

                    const int kb32 = k0 + b_sub;
                    const int kb   = kb32 >> 3;
                    const int ib   = kb32 & 7;

                    // 2. Gate weights (IQ4_XS) -> VNNI-4 int8 SLM + INT8 XMX
                    {
                        const uint8_t * wb = gate_row + kb * 136;
                        const sycl::uint2 wh = *reinterpret_cast<const sycl::uint2 *>(wb);
                        const float wd = load_f16_from_u32(wh.x(), 0);
                        const int ls = static_cast<int>(((wh.y() >> (4 * ib)) & 0x0Fu) | (((wh.x() >> (16 + 2 * ib)) & 3u) << 4));
                        dl_ptr[b_sub * BN + b_row_l] = wd * static_cast<float>(ls - 32);
                        const sycl::uint2 q0 = *reinterpret_cast<const sycl::uint2 *>(wb + 8 + ib * 16);
                        const sycl::uint2 q1 = *reinterpret_cast<const sycl::uint2 *>(wb + 16 + ib * 16);
                        int32_t wi[8];
                        iq4_decode_word(q0.x(), wi[0], wi[4]);
                        iq4_decode_word(q0.y(), wi[1], wi[5]);
                        iq4_decode_word(q1.x(), wi[2], wi[6]);
                        iq4_decode_word(q1.y(), wi[3], wi[7]);
                        int32_t * bdst = b_i32 + b_sub * (8 * BN) + b_row_l;
                        #pragma unroll
                        for (int p = 0; p < 8; ++p) bdst[p * BN] = wi[p];
                    }
                    sycl::group_barrier(item.get_group());
                    #pragma unroll
                    for (int sub = 0; sub < 2; ++sub) {
                        jm::joint_matrix<sycl::sub_group, int8_t, jm::use::b, 32, 8, jm::layout::ext_intel_packed> tb0, tb1;
                        jm::joint_matrix_load(sg, tb0, b_mp + sub * (8 * BN * 4) + (sg_n * 16) * 4, BN * 4);
                        jm::joint_matrix_load(sg, tb1, b_mp + sub * (8 * BN * 4) + (sg_n * 16 + 8) * 4, BN * 4);
                        const float dl0 = dl_ptr[sub * BN + sg_n * 16 + lane];
                        const float dl1 = dl_ptr[sub * BN + sg_n * 16 + 8 + lane];
                        #pragma unroll
                        for (int mi = 0; mi < TM; ++mi) {
                            const int t_off = (sg_m * TM + mi) * 8;
                            jm::joint_matrix<sycl::sub_group, int8_t, jm::use::a, 8, 32, jm::layout::row_major> ta;
                            jm::joint_matrix<sycl::sub_group, int32_t, jm::use::accumulator, 8, 8> tc0, tc1;
                            jm::joint_matrix_fill(sg, tc0, 0);
                            jm::joint_matrix_fill(sg, tc1, 0);
                            jm::joint_matrix_load(sg, ta, a_mp + (sub * T + t_off) * 32, 32);
                            jm::joint_matrix_mad(sg, tc0, ta, tb0, tc0);
                            jm::joint_matrix_mad(sg, tc1, ta, tb1, tc1);
                            auto d0 = sycl::ext::oneapi::detail::get_wi_data(sg, tc0);
                            auto d1 = sycl::ext::oneapi::detail::get_wi_data(sg, tc1);
                            #pragma unroll
                            for (int e = 0; e < 8; ++e) {
                                const float xd = xd_ptr[sub * T + t_off + e];
                                acc_g0[mi][e] = sycl::fma(dl0 * xd, static_cast<float>(d0[e]), acc_g0[mi][e]);
                                acc_g1[mi][e] = sycl::fma(dl1 * xd, static_cast<float>(d1[e]), acc_g1[mi][e]);
                            }
                        }
                    }
                    sycl::group_barrier(item.get_group());

                    // 3. Up weights (IQ4_XS) -> VNNI-4 int8 SLM + INT8 XMX
                    {
                        const uint8_t * wb = up_row + kb * 136;
                        const sycl::uint2 wh = *reinterpret_cast<const sycl::uint2 *>(wb);
                        const float wd = load_f16_from_u32(wh.x(), 0);
                        const int ls = static_cast<int>(((wh.y() >> (4 * ib)) & 0x0Fu) | (((wh.x() >> (16 + 2 * ib)) & 3u) << 4));
                        dl_ptr[b_sub * BN + b_row_l] = wd * static_cast<float>(ls - 32);
                        const sycl::uint2 q0 = *reinterpret_cast<const sycl::uint2 *>(wb + 8 + ib * 16);
                        const sycl::uint2 q1 = *reinterpret_cast<const sycl::uint2 *>(wb + 16 + ib * 16);
                        int32_t wi[8];
                        iq4_decode_word(q0.x(), wi[0], wi[4]);
                        iq4_decode_word(q0.y(), wi[1], wi[5]);
                        iq4_decode_word(q1.x(), wi[2], wi[6]);
                        iq4_decode_word(q1.y(), wi[3], wi[7]);
                        int32_t * bdst = b_i32 + b_sub * (8 * BN) + b_row_l;
                        #pragma unroll
                        for (int p = 0; p < 8; ++p) bdst[p * BN] = wi[p];
                    }
                    sycl::group_barrier(item.get_group());
                    #pragma unroll
                    for (int sub = 0; sub < 2; ++sub) {
                        jm::joint_matrix<sycl::sub_group, int8_t, jm::use::b, 32, 8, jm::layout::ext_intel_packed> tb0, tb1;
                        jm::joint_matrix_load(sg, tb0, b_mp + sub * (8 * BN * 4) + (sg_n * 16) * 4, BN * 4);
                        jm::joint_matrix_load(sg, tb1, b_mp + sub * (8 * BN * 4) + (sg_n * 16 + 8) * 4, BN * 4);
                        const float dl0 = dl_ptr[sub * BN + sg_n * 16 + lane];
                        const float dl1 = dl_ptr[sub * BN + sg_n * 16 + 8 + lane];
                        #pragma unroll
                        for (int mi = 0; mi < TM; ++mi) {
                            const int t_off = (sg_m * TM + mi) * 8;
                            jm::joint_matrix<sycl::sub_group, int8_t, jm::use::a, 8, 32, jm::layout::row_major> ta;
                            jm::joint_matrix<sycl::sub_group, int32_t, jm::use::accumulator, 8, 8> tc0, tc1;
                            jm::joint_matrix_fill(sg, tc0, 0);
                            jm::joint_matrix_fill(sg, tc1, 0);
                            jm::joint_matrix_load(sg, ta, a_mp + (sub * T + t_off) * 32, 32);
                            jm::joint_matrix_mad(sg, tc0, ta, tb0, tc0);
                            jm::joint_matrix_mad(sg, tc1, ta, tb1, tc1);
                            auto d0 = sycl::ext::oneapi::detail::get_wi_data(sg, tc0);
                            auto d1 = sycl::ext::oneapi::detail::get_wi_data(sg, tc1);
                            #pragma unroll
                            for (int e = 0; e < 8; ++e) {
                                const float xd = xd_ptr[sub * T + t_off + e];
                                acc_u0[mi][e] = sycl::fma(dl0 * xd, static_cast<float>(d0[e]), acc_u0[mi][e]);
                                acc_u1[mi][e] = sycl::fma(dl1 * xd, static_cast<float>(d1[e]), acc_u1[mi][e]);
                            }
                        }
                    }
                    sycl::group_barrier(item.get_group());
                }

                float * hp = slm_h.template get_multi_ptr<sycl::access::decorated::no>().get();
                #pragma unroll
                for (int mi = 0; mi < TM; ++mi) {
                    const int t_off = (sg_m * TM + mi) * 8;
                    #pragma unroll
                    for (int e = 0; e < 8; ++e) {
                        const int t = t_off + e;
                        hp[t * BN + sg_n * 16 + lane]     = silu_dev(acc_g0[mi][e]) * acc_u0[mi][e];
                        hp[t * BN + sg_n * 16 + 8 + lane] = silu_dev(acc_g1[mi][e]) * acc_u1[mi][e];
                    }
                }
                sycl::group_barrier(item.get_group());

                for (int qb = sg_id; qb < tile.count * 2; qb += 16) {
                    const int t = qb >> 1;
                    const int b = qb & 1;
                    const int col0 = b * 32 + lane * 4;
                    float v[4];
                    float amax = 0.0f;
                    #pragma unroll
                    for (int k = 0; k < 4; ++k) {
                        v[k] = hp[t * BN + col0 + k];
                        amax = sycl::fmax(amax, sycl::fabs(v[k]));
                    }
                    amax = sycl::reduce_over_group(sg, amax, sycl::maximum<float>());
                    const float d  = amax / 127.0f;
                    const float id = (d > 0.0f) ? (127.0f / amax) : 0.0f;
                    int32_t qv[4];
                    int32_t sum4 = 0;
                    #pragma unroll
                    for (int k = 0; k < 4; ++k) {
                        qv[k] = sycl::clamp(static_cast<int32_t>(sycl::rint(v[k] * id)), -127, 127);
                        sum4 += qv[k];
                    }
                    const int32_t packed =
                        (qv[0] & 0xFF) | ((qv[1] & 0xFF) << 8) |
                        ((qv[2] & 0xFF) << 16) | ((qv[3] & 0xFF) << 24);
                    const int32_t isum = sycl::reduce_over_group(sg, sum4, sycl::plus<int32_t>());
                    BlockQ8_1 * dst = hid_q8_all + static_cast<size_t>(tile.offset + t) * (D_FF_EXP / 32) + r_blk * 2 + b;
                    dst->qs[lane] = packed;
                    if (lane == 0) {
                        dst->d = d;
                        dst->s = d * static_cast<float>(isum);
                    }
                }
            });
    });
}

template <int TM, typename OutT = float>
inline void launch_moe_pf_down_xmx_i8(
        sycl::queue & q,
        const PrefillBucketTile * tiles,
        int32_t n_tiles,
        const int32_t * tok_list,
        const int32_t * slot_list,
        const BlockQ8_1 * hid_q8_all,
        OutT * tok_exp) {
    if (n_tiles <= 0) return;
    namespace jm = sycl::ext::oneapi::experimental::matrix;
    constexpr int T       = 32 * TM;                   // 32 or 64 tokens
    constexpr int BN      = 64;                        // 64 output rows per WG
    constexpr int WG      = 128;                       // 16 sub-groups of 8 (4x4)
    constexpr int HB      = D_FF_EXP / 32;             // 16 Q8_1 blocks per hidden row
    constexpr size_t ROW_BYTES = (D_FF_EXP / 256) * 144; // 288 bytes per Q4_K row
    constexpr int N_RBLKS = D_MODEL / BN;              // 32

    q.submit([&](sycl::handler & h) {
        sycl::local_accessor<int8_t, 1>  slm_a(sycl::range<1>(2 * T * 32), h);
        sycl::local_accessor<float, 1>   slm_xd(sycl::range<1>(2 * T), h);
        sycl::local_accessor<float, 1>   slm_xs(sycl::range<1>(2 * T), h);
        sycl::local_accessor<int8_t, 1>  slm_b(sycl::range<1>(2 * 8 * BN * 4), h);
        sycl::local_accessor<float, 1>   slm_dl(sycl::range<1>(2 * BN), h);
        sycl::local_accessor<float, 1>   slm_ml(sycl::range<1>(2 * BN), h);
        sycl::local_accessor<int32_t, 1> slm_dst(sycl::range<1>(T), h);

        h.parallel_for(
            sycl::nd_range<2>(sycl::range<2>(static_cast<size_t>(n_tiles), static_cast<size_t>(N_RBLKS) * WG),
                              sycl::range<2>(1, WG)),
            [=](sycl::nd_item<2> item) [[sycl::reqd_sub_group_size(8)]] {
                const PrefillBucketTile tile = tiles[item.get_group(0)];
                const int r_blk  = static_cast<int>(item.get_group(1));
                const int r_base = r_blk * BN;
                const int lid    = static_cast<int>(item.get_local_id(1));
                auto sg = item.get_sub_group();
                const int sg_id = lid >> 3;
                const int lane  = lid & 7;
                const int sg_m  = sg_id >> 2;          // 0..3
                const int sg_n  = sg_id & 3;           // 0..3

                int32_t * sdst = slm_dst.template get_multi_ptr<sycl::access::decorated::no>().get();
                if (lid < T) {
                    const int tt = sycl::min(lid, tile.count - 1);
                    sdst[lid] = tok_list[tile.offset + tt] * N_EXPERTS_USED + slot_list[tile.offset + tt];
                }

                auto a_mp = slm_a.template get_multi_ptr<sycl::access::decorated::no>();
                auto b_mp = slm_b.template get_multi_ptr<sycl::access::decorated::no>();
                int32_t * a_i32 = reinterpret_cast<int32_t *>(a_mp.get());
                int32_t * b_i32 = reinterpret_cast<int32_t *>(b_mp.get());
                float * xd_ptr  = slm_xd.template get_multi_ptr<sycl::access::decorated::no>().get();
                float * xs_ptr  = slm_xs.template get_multi_ptr<sycl::access::decorated::no>().get();
                float * dl_ptr  = slm_dl.template get_multi_ptr<sycl::access::decorated::no>().get();
                float * ml_ptr  = slm_ml.template get_multi_ptr<sycl::access::decorated::no>().get();

                float acc0[TM][8] = {}, acc1[TM][8] = {};

                const int a_blk  = lid >> 1;           // 0..63
                const int a_sub  = a_blk >> 5;         // 0..1
                const int a_t0   = a_blk & 31;         // 0..31
                const int a_half = lid & 1;            // 0..1

                const int b_row_l = lid >> 1;          // 0..63
                const int b_sub   = lid & 1;           // 0..1
                const uint8_t * down_row = tile.exp_ptr + EXP_GATE_BYTES + EXP_UP_BYTES +
                                           static_cast<size_t>(r_base + b_row_l) * ROW_BYTES;

                #pragma unroll 1
                for (int k0 = 0; k0 < HB; k0 += 2) {
                    #pragma unroll
                    for (int mi = 0; mi < TM; ++mi) {
                        const int a_t  = mi * 32 + a_t0;
                        const int a_tt = sycl::min(a_t, tile.count - 1);
                        const BlockQ8_1 * xb = hid_q8_all + static_cast<size_t>(tile.offset + a_tt) * HB + k0 + a_sub;
                        const sycl::int4 v = *reinterpret_cast<const sycl::int4 *>(xb->qs + a_half * 4);
                        *reinterpret_cast<sycl::int4 *>(a_i32 + (a_sub * T + a_t) * 8 + a_half * 4) = v;
                        if (a_half == 0) {
                            xd_ptr[a_sub * T + a_t] = xb->d;
                            xs_ptr[a_sub * T + a_t] = xb->s;
                        }
                    }
                    {
                        const int kb = k0 >> 3;
                        const int c  = (k0 >> 1) & 3;
                        const uint8_t * blk = down_row + kb * 144;
                        const sycl::uint4 hdr = *reinterpret_cast<const sycl::uint4 *>(blk);
                        const float d    = load_f16_from_u32(hdr.x(), 0);
                        const float dmin = load_f16_from_u32(hdr.x(), 16);
                        float d1, min1, d2, min2;
                        unpack_k4_scales(c, hdr.y(), hdr.z(), hdr.w(), d, dmin, d1, min1, d2, min2);
                        dl_ptr[b_sub * BN + b_row_l] = b_sub ? d2 : d1;
                        ml_ptr[b_sub * BN + b_row_l] = b_sub ? min2 : min1;
                        const sycl::uint4 qa = *reinterpret_cast<const sycl::uint4 *>(blk + 16 + c * 32);
                        const sycl::uint4 qb = *reinterpret_cast<const sycl::uint4 *>(blk + 32 + c * 32);
                        const uint32_t qw[8] = {qa.x(), qa.y(), qa.z(), qa.w(), qb.x(), qb.y(), qb.z(), qb.w()};
                        const int shift = b_sub * 4;
                        int32_t * bdst = b_i32 + b_sub * (8 * BN) + b_row_l;
                        #pragma unroll
                        for (int p = 0; p < 8; ++p) {
                            bdst[p * BN] = static_cast<int32_t>((qw[p] >> shift) & 0x0F0F0F0Fu);
                        }
                    }
                    sycl::group_barrier(item.get_group());
                    #pragma unroll
                    for (int sub = 0; sub < 2; ++sub) {
                        jm::joint_matrix<sycl::sub_group, int8_t, jm::use::b, 32, 8, jm::layout::ext_intel_packed> tb0, tb1;
                        jm::joint_matrix_load(sg, tb0, b_mp + sub * (8 * BN * 4) + (sg_n * 16) * 4, BN * 4);
                        jm::joint_matrix_load(sg, tb1, b_mp + sub * (8 * BN * 4) + (sg_n * 16 + 8) * 4, BN * 4);
                        const float dl0 = dl_ptr[sub * BN + sg_n * 16 + lane];
                        const float dl1 = dl_ptr[sub * BN + sg_n * 16 + 8 + lane];
                        const float ml0 = ml_ptr[sub * BN + sg_n * 16 + lane];
                        const float ml1 = ml_ptr[sub * BN + sg_n * 16 + 8 + lane];
                        #pragma unroll
                        for (int mi = 0; mi < TM; ++mi) {
                            const int t_off = (sg_m * TM + mi) * 8;
                            jm::joint_matrix<sycl::sub_group, int8_t, jm::use::a, 8, 32, jm::layout::row_major> ta;
                            jm::joint_matrix<sycl::sub_group, int32_t, jm::use::accumulator, 8, 8> tc0, tc1;
                            jm::joint_matrix_fill(sg, tc0, 0);
                            jm::joint_matrix_fill(sg, tc1, 0);
                            jm::joint_matrix_load(sg, ta, a_mp + (sub * T + t_off) * 32, 32);
                            jm::joint_matrix_mad(sg, tc0, ta, tb0, tc0);
                            jm::joint_matrix_mad(sg, tc1, ta, tb1, tc1);
                            auto d0 = sycl::ext::oneapi::detail::get_wi_data(sg, tc0);
                            auto d1 = sycl::ext::oneapi::detail::get_wi_data(sg, tc1);
                            #pragma unroll
                            for (int e = 0; e < 8; ++e) {
                                const float xd = xd_ptr[sub * T + t_off + e];
                                const float xs = xs_ptr[sub * T + t_off + e];
                                acc0[mi][e] = sycl::fma(dl0 * xd, static_cast<float>(d0[e]), sycl::fma(-ml0, xs, acc0[mi][e]));
                                acc1[mi][e] = sycl::fma(dl1 * xd, static_cast<float>(d1[e]), sycl::fma(-ml1, xs, acc1[mi][e]));
                            }
                        }
                    }
                    sycl::group_barrier(item.get_group());
                }

                const int row0 = r_base + sg_n * 16 + lane;
                const int row1 = row0 + 8;
                #pragma unroll
                for (int mi = 0; mi < TM; ++mi) {
                    const int t_off = (sg_m * TM + mi) * 8;
                    #pragma unroll
                    for (int e = 0; e < 8; ++e) {
                        const int t = t_off + e;
                        if (t < tile.count) {
                            const size_t base_out = static_cast<size_t>(sdst[t]) * D_MODEL;
                            tok_exp[base_out + row0] = static_cast<OutT>(acc0[mi][e]);
                            tok_exp[base_out + row1] = static_cast<OutT>(acc1[mi][e]);
                        }
                    }
                }
            });
    });
}

} // namespace qwen4::gpu
