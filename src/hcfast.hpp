// ============================================================================
// hcfast.hpp -- the hyper-connection mix of one decode token, with float activations.
//
//   xn[s]    = rmsnorm(res[s] + 2*sigmoid(inject[s])*block_out[s]) * norm_w[s]   (s < HC_MULT)
//   lo       = silu(W_down_inject . xn / HC_MULT),  inject' = (inject rows) . xn / HC_MULT
//   mixed[d] = (1/HC_MULT) * sum_s xn[s][d] * sigmoid(W_up[s*D_MODEL + d] . lo)
//
// The engine kernels feed the two GEMVs with int8-quantized activations. Both reference
// implementations (llama.cpp and the CPU path) use float activations here, and the gate
// logits are sensitive to it: with int8 activations the GPU gate logits differed from both
// references by ~1.5 % rms before any other kernel ran. These kernels read the activations
// as floats; at 4.1 MB of weights per mix they stay bandwidth bound.
// ============================================================================
#pragma once
#include "gpu_kernels.hpp"
#include "gemv_fast2.hpp"

namespace qwen4::gpu { namespace hcfast {

using fast::rd32;
using fast::sc_i8;
using fast::static_for;

// ---- 1. combine + rmsnorm: one work-group per (token, stream), every load issued up front ----
// Optional host wait-flag fusion: when wait_flag != nullptr, each work-group's tid 0 spins on
// wait_flag before reading extra_add (the host CPU MoE output rows), eliminating the separate
// launch_host_wait_add{,2}_f32 kernel and its d_block_out read-modify-write.
template <int NT = 1>
inline void launch_hc_combine_rmsnorm_f32_batch(
        sycl::queue & q,
        float * res_hc,
        const float * block_out,
        const float * extra_add,
        const float * inject,
        const float * norm_w,
        float * xn_out,
        const uint32_t * wait_flag = nullptr,
        uint32_t wait_bound = 0,
        uint32_t * spins_out = nullptr,
        uint32_t * tmo_out = nullptr,
        const DeviceHitPlan * plan = nullptr) {
    constexpr int HC_WG = 256;
    constexpr int VECS  = D_MODEL / (4 * HC_WG);   // float4 per thread and stream
    q.submit([&](sycl::handler & h) {
        sycl::local_accessor<float, 1> slm(sycl::range<1>(HC_WG / SG_SIZE), h);
        sycl::local_accessor<uint32_t, 1> slm_flag(sycl::range<1>(1), h);
        h.parallel_for(
            sycl::nd_range<1>(static_cast<size_t>(NT * HC_MULT) * HC_WG, HC_WG),
            [=](sycl::nd_item<1> item) [[sycl::reqd_sub_group_size(SG_SIZE)]] {
                auto sg = item.get_sub_group();
                const int g     = static_cast<int>(item.get_group(0));
                const int tok   = (NT == 1) ? 0 : (g / HC_MULT);
                const int s     = (NT == 1) ? g : (g % HC_MULT);
                const int tid   = static_cast<int>(item.get_local_id(0));
                const int sg_id = tid / SG_SIZE;
                const int lid   = tid % SG_SIZE;
                // The router has already established whether this token needs CPU expert rows.
                const bool needs_rows = !plan || plan[tok].miss_count > 0;
                const bool wait_for_rows = wait_flag && needs_rows;
                if (wait_for_rows) {
                    if (tid == 0) {
                        uint32_t i = 0;
                        uint32_t fv = 0u;
                        for (; i < wait_bound; ++i) {
                            fv = host_flag_load(wait_flag);
                            if (fv != 0u) break;
                        }
                        slm_flag[0] = fv;
                        if (s == 0 && (NT == 4 || tok == 0 || (plan && plan[0].miss_count == 0))) {
                            const int slot = NT == 4 ? tok : 0;
                            if (spins_out) host_flag_store(spins_out + slot, i + 1);
                            if (tmo_out)   host_flag_store(tmo_out + slot, (i == wait_bound) ? 1u : 0u);
                        }
                    }
                    sycl::atomic_fence(sycl::memory_order::acquire, sycl::memory_scope::system);
                    sycl::group_barrier(item.get_group());
                }
                const size_t h_off = static_cast<size_t>(tok) * HC_DIM;
                const size_t m_off = static_cast<size_t>(tok) * D_MODEL;
                const size_t i_off = static_cast<size_t>(tok) * HC_MULT;
                float * __restrict__ rs       = res_hc + h_off + static_cast<size_t>(s) * D_MODEL;
                const float * __restrict__ nw = norm_w + static_cast<size_t>(s) * D_MODEL;
                float * __restrict__ xns      = xn_out + h_off + static_cast<size_t>(s) * D_MODEL;
                const float * bo              = block_out ? (block_out + m_off) : nullptr;
                const uint32_t fv             = wait_for_rows ? slm_flag[0] : 1u;
                const bool has_ea             = needs_rows && (bo != nullptr) && (extra_add != nullptr) &&
                                                ((fv == 1u) || ((fv & (2u << tok)) != 0u));
                const float * ea              = has_ea ? (extra_add + m_off) : nullptr;
                const float * inj             = inject ? (inject + i_off) : nullptr;
                const int32_t off = 4 * VECS * tid;      // this thread's 2 float4 = elements off .. off+7

                sycl::float4 r[VECS], w[VECS], b[VECS], eav[VECS];
                static_for<VECS>([&](auto ec) {
                    constexpr int e = decltype(ec)::value;
                    r[e] = *reinterpret_cast<const sycl::float4 *>(rs + off + 4 * e);
                    w[e] = *reinterpret_cast<const sycl::float4 *>(nw + off + 4 * e);
                    if (bo) b[e] = *reinterpret_cast<const sycl::float4 *>(bo + off + 4 * e);
                    if (ea) eav[e] = *reinterpret_cast<const sycl::float4 *>(ea + off + 4 * e);
                });
                const float w_inj = (bo && inj) ? 2.0f * sigmoid_dev(inj[s]) : 0.0f;
                float sq = 0.0f;
                static_for<VECS>([&](auto ec) {
                    constexpr int e = decltype(ec)::value;
                    static_for<4>([&](auto cc) {
                        constexpr int c = decltype(cc)::value;
                        float rv = r[e][c];
                        if (bo) {
                            float bv = b[e][c];
                            if (ea) bv += eav[e][c];
                            rv = sycl::fma(w_inj, bv, rv);
                            r[e][c] = rv;
                        }
                        sq = sycl::fma(rv, rv, sq);
                    });
                });
                sq = sycl::reduce_over_group(sg, sq, sycl::plus<float>());
                if (lid == 0) slm[sg_id] = sq;
                sycl::group_barrier(item.get_group());
                float tot = 0.0f;
                static_for<HC_WG / SG_SIZE>([&](auto ic) { tot += slm[decltype(ic)::value]; });
                const float inv = sycl::rsqrt(tot * (1.0f / static_cast<float>(D_MODEL)) + RMS_EPS);
                static_for<VECS>([&](auto ec) {
                    constexpr int e = decltype(ec)::value;
                    if (bo) *reinterpret_cast<sycl::float4 *>(rs + off + 4 * e) = r[e];
                    sycl::float4 xn;
                    static_for<4>([&](auto cc) { constexpr int c = decltype(cc)::value; xn[c] = (r[e][c] * inv) * w[e][c]; });
                    *reinterpret_cast<sycl::float4 *>(xns + off + 4 * e) = xn;
                });
            });
    });
}

inline void launch_hc_combine_rmsnorm_f32(
        sycl::queue & q,
        float * res_hc,
        const float * block_out,
        const float * extra_add,
        const float * inject,
        const float * norm_w,
        float * xn_out) {
    launch_hc_combine_rmsnorm_f32_batch<1>(q, res_hc, block_out, extra_add, inject, norm_w, xn_out);
}

// ---- 2. low-rank down projection: Q8_0 [down_rows x HC_DIM] . xn, one work-group per row ----
// Eight sub-groups cover a row (32 quant blocks each); a thread owns eight blocks and, inside
// a block, the eight values 8q..8q+7, so each 4-lane group reads 16 contiguous bytes.
inline void launch_hc_down_f32(
        sycl::queue & q,
        const uint8_t * w_down_inject,
        int32_t down_rows,
        bool has_inject,
        const float * xn,
        float * lo_silu,
        float * inject_out) {
    constexpr int HC_WG = 256;
    constexpr int TPR   = HC_WG / SG_SIZE;                 // sub-groups per row
    constexpr int GS    = HC_DIM / 32 / (4 * TPR);         // blocks per thread = 8
    constexpr size_t Q8_ROW_BYTES = (HC_DIM / 32) * 36;
    q.submit([&](sycl::handler & h) {
        sycl::local_accessor<float, 1> slm(sycl::range<1>(TPR), h);
        h.parallel_for(
            sycl::nd_range<1>(static_cast<size_t>(down_rows) * HC_WG, HC_WG),
            [=](sycl::nd_item<1> item) [[sycl::reqd_sub_group_size(SG_SIZE)]] {
                auto sg = item.get_sub_group();
                const int32_t row = static_cast<int32_t>(item.get_group(0));
                const int tid   = static_cast<int>(item.get_local_id(0));
                const int tpr   = tid / SG_SIZE;
                const int lid   = tid % SG_SIZE;
                const int m     = lid >> 2;
                const int qq    = lid & 3;
                const uint8_t * base = w_down_inject + static_cast<size_t>(row) * Q8_ROW_BYTES;

                uint32_t v[GS][3];
                float x[GS][8];
                static_for<GS>([&](auto sc) {
                    constexpr int s = decltype(sc)::value;
                    const int32_t blk = 4 * s + m;             // relative to this sub-group's 32 blocks
                    const uint8_t * bp = base + static_cast<size_t>(tpr * 4 * GS + blk) * 36;
                    v[s][0] = rd32(bp + 4 + 8 * qq);
                    v[s][1] = rd32(bp + 8 + 8 * qq);
                    v[s][2] = rd32(bp);
                    const int32_t xoff = (tpr * 4 * GS + blk) * 32 + 8 * qq;
                    *reinterpret_cast<sycl::float4 *>(x[s])     = *reinterpret_cast<const sycl::float4 *>(xn + xoff);
                    *reinterpret_cast<sycl::float4 *>(x[s] + 4) = *reinterpret_cast<const sycl::float4 *>(xn + xoff + 4);
                });

                float acc = 0.0f;
                static_for<GS>([&](auto sc) {
                    constexpr int s = decltype(sc)::value;
                    const float d = load_f16_from_u32(v[s][2], 0);
                    float t = 0.0f;
                    static_for<4>([&](auto ic) {
                        constexpr int i = decltype(ic)::value;
                        t = sycl::fma(static_cast<float>(static_cast<int8_t>((v[s][0] >> (8 * i)) & 0xFFu)), x[s][i], t);
                        t = sycl::fma(static_cast<float>(static_cast<int8_t>((v[s][1] >> (8 * i)) & 0xFFu)), x[s][4 + i], t);
                    });
                    acc = sycl::fma(d, t, acc);
                });
                // four lanes of a block group, then the whole sub-group
                float a = acc + sycl::select_from_group(sg, acc, lid ^ 1);
                a += sycl::select_from_group(sg, a, lid ^ 2);
                const float tot = sycl::reduce_over_group(sg, (qq == 0) ? a : 0.0f, sycl::plus<float>());
                if (lid == 0) slm[tpr] = tot;
                sycl::group_barrier(item.get_group());
                if (tid == 0) {
                    float sum = 0.0f;
                    static_for<TPR>([&](auto ic) { sum += slm[decltype(ic)::value]; });
                    const float val = sum * (1.0f / static_cast<float>(HC_MULT));
                    if (row < HC_LOW_RANK) {
                        lo_silu[row] = silu_dev(val);
                    } else if (has_inject && inject_out) {
                        inject_out[row - HC_LOW_RANK] = val;
                    }
                }
            });
    });
}

// Two-token variant: the same Q8 weight row is loaded once and used for both xn rows.
// Keeps HC_WG = 256 so the floating-point reduction order matches single-token launch_hc_down_f32.
template<int Pairs = 1>
inline void launch_hc_down_f32_t2(
        sycl::queue & q,
        const uint8_t * w_down_inject,
        int32_t down_rows,
        bool has_inject,
        const float * xn0,
        const float * xn1,
        float * lo_silu0,
        float * lo_silu1,
        float * inject_out0,
        float * inject_out1) {
    constexpr int HC_WG = 256;
    constexpr int TPR   = HC_WG / SG_SIZE;
    constexpr int GS    = HC_DIM / 32 / (4 * TPR);
    constexpr size_t Q8_ROW_BYTES = (HC_DIM / 32) * 36;
    q.submit([&](sycl::handler & h) {
        sycl::local_accessor<float, 1> slm0(sycl::range<1>(TPR), h);
        sycl::local_accessor<float, 1> slm1(sycl::range<1>(TPR), h);
        h.parallel_for(
            sycl::nd_range<1>(static_cast<size_t>(Pairs) * down_rows * HC_WG, HC_WG),
            [=](sycl::nd_item<1> item) [[sycl::reqd_sub_group_size(SG_SIZE)]] {
                auto sg = item.get_sub_group();
                const int32_t group = static_cast<int32_t>(item.get_group(0));
                const int32_t row = Pairs == 1 ? group : group % down_rows;
                const int32_t offset = Pairs == 1 ? 0 : 2 * (group / down_rows);
                const int tid   = static_cast<int>(item.get_local_id(0));
                const int tpr   = tid / SG_SIZE;
                const int lid   = tid % SG_SIZE;
                const int m     = lid >> 2;
                const int qq    = lid & 3;
                const uint8_t * base = w_down_inject + static_cast<size_t>(row) * Q8_ROW_BYTES;

                uint32_t v[GS][3];
                static_for<GS>([&](auto sc) {
                    constexpr int s = decltype(sc)::value;
                    const int32_t blk = 4 * s + m;
                    const uint8_t * bp = base + static_cast<size_t>(tpr * 4 * GS + blk) * 36;
                    v[s][0] = rd32(bp + 4 + 8 * qq);
                    v[s][1] = rd32(bp + 8 + 8 * qq);
                    v[s][2] = rd32(bp);
                });

                // Decode each Q8_0 weight once for both tokens. Each dot keeps
                // its single-token FMA and subgroup reduction order.
                float acc0 = 0.0f, acc1 = 0.0f;
                static_for<GS>([&](auto sc) {
                    constexpr int s = decltype(sc)::value;
                    const int32_t blk = 4 * s + m;
                    const int32_t xoff = (tpr * 4 * GS + blk) * 32 + 8 * qq;
                    const auto * x0 = reinterpret_cast<const sycl::float4 *>(xn0 + offset * HC_DIM + xoff);
                    const auto * x1 = reinterpret_cast<const sycl::float4 *>(xn1 + offset * HC_DIM + xoff);
                    const sycl::float4 lo0 = x0[0], hi0 = x0[1];
                    const sycl::float4 lo1 = x1[0], hi1 = x1[1];
                    float t0 = 0.0f, t1 = 0.0f;
                    static_for<4>([&](auto ic) {
                        constexpr int i = decltype(ic)::value;
                        const float w0 = static_cast<int8_t>(v[s][0] >> (8 * i));
                        const float w1 = static_cast<int8_t>(v[s][1] >> (8 * i));
                        t0 = sycl::fma(w0, lo0[i], t0);
                        t1 = sycl::fma(w0, lo1[i], t1);
                        t0 = sycl::fma(w1, hi0[i], t0);
                        t1 = sycl::fma(w1, hi1[i], t1);
                    });
                    const float scale = load_f16_from_u32(v[s][2], 0);
                    acc0 = sycl::fma(scale, t0, acc0);
                    acc1 = sycl::fma(scale, t1, acc1);
                });
                auto reduce_row = [&](float acc) {
                    float a = acc + sycl::select_from_group(sg, acc, lid ^ 1);
                    a += sycl::select_from_group(sg, a, lid ^ 2);
                    return sycl::reduce_over_group(sg, (qq == 0) ? a : 0.0f, sycl::plus<float>());
                };

                const float tot0 = reduce_row(acc0);
                if (lid == 0) slm0[tpr] = tot0;
                const float tot1 = reduce_row(acc1);
                if (lid == 0) slm1[tpr] = tot1;
                sycl::group_barrier(item.get_group());
                if (tid == 0) {
                    float sum0 = 0.0f, sum1 = 0.0f;
                    static_for<TPR>([&](auto ic) {
                        sum0 += slm0[decltype(ic)::value];
                        sum1 += slm1[decltype(ic)::value];
                    });
                    const float val0 = sum0 * (1.0f / static_cast<float>(HC_MULT));
                    const float val1 = sum1 * (1.0f / static_cast<float>(HC_MULT));
                    if (row < HC_LOW_RANK) {
                        lo_silu0[offset * HC_LOW_RANK + row] = silu_dev(val0);
                        lo_silu1[offset * HC_LOW_RANK + row] = silu_dev(val1);
                    } else if (has_inject && inject_out0 && inject_out1) {
                        inject_out0[offset * HC_MULT + row - HC_LOW_RANK] = val0;
                        inject_out1[offset * HC_MULT + row - HC_LOW_RANK] = val1;
                    }
                }
            });
    });
}

// ---- 3. up projection + stream mix + q8 of the result ----
// One work-group produces 32 consecutive outputs (one BlockQ8_1). A sub-group owns one
// output d and its four streams; lane m takes stream m, the four lanes of a stream split
// the row so that every load reads 16 contiguous bytes per lane.
template <GGMLType UpType, int NT = 1>
inline void launch_hc_up_stream_mix_f32(
        sycl::queue & q,
        const uint8_t * w_up,
        const float * lo_silu,
        const float * xn,
        float * mixed_out,
        BlockQ8_1 * mixed_q8_out) {
    constexpr int MIX_WG  = 512;
    constexpr int MIX_SGS = MIX_WG / SG_SIZE;                  // 32
    constexpr int WGS_PER_TOK = D_MODEL / MIX_SGS;             // 64
    constexpr size_t UP_ROW_BYTES = (UpType == GGMLType::Q6_K) ? 212 : ((HC_LOW_RANK / 32) * 36);
    q.submit([&](sycl::handler & h) {
        sycl::local_accessor<float, 1> slm_lo(sycl::range<1>(HC_LOW_RANK), h);
        sycl::local_accessor<float, 1> slm_mix(sycl::range<1>(MIX_SGS), h);
        h.parallel_for(
            sycl::nd_range<1>(static_cast<size_t>(NT * WGS_PER_TOK) * MIX_WG, MIX_WG),
            [=](sycl::nd_item<1> item) [[sycl::reqd_sub_group_size(SG_SIZE)]] {
                auto sg = item.get_sub_group();
                const int g     = static_cast<int>(item.get_group(0));
                const int tok   = (NT == 1) ? 0 : (g / WGS_PER_TOK);
                const int wg_id = (NT == 1) ? g : (g % WGS_PER_TOK);
                const int tid   = static_cast<int>(item.get_local_id(0));
                const int sg_id = tid / SG_SIZE;
                const int lid   = tid % SG_SIZE;
                const int m     = lid >> 2;        // stream
                const int qq    = lid & 3;         // quarter of the row
                const int32_t d  = wg_id * MIX_SGS + sg_id;
                const float * lo_t  = lo_silu + static_cast<size_t>(tok) * HC_LOW_RANK;
                const float * xn_t  = xn + static_cast<size_t>(tok) * HC_DIM;
                float * mix_t       = mixed_out + static_cast<size_t>(tok) * D_MODEL;
                BlockQ8_1 * q8_t    = mixed_q8_out + static_cast<size_t>(tok) * (D_MODEL / 32);
                auto lo = slm_lo.template get_multi_ptr<sycl::access::decorated::no>().get();
                if (tid < HC_LOW_RANK) lo[tid] = lo_t[tid];

                const uint8_t * blk = w_up + static_cast<size_t>(m * D_MODEL + d) * UP_ROW_BYTES;
                float acc = 0.0f;
                if constexpr (UpType == GGMLType::Q6_K) {
                    uint32_t v[14], sw[4];
                    static_for<13>([&](auto ac) { constexpr int a = decltype(ac)::value; v[a] = rd32(blk + 16 * a + 4 * qq); });
                    v[13] = rd32(blk + 208);
                    static_for<4>([&](auto ic) { constexpr int i = decltype(ic)::value; sw[i] = rd32(blk + 192 + 4 * i); });
                    const float dw = load_f16_from_u32(v[13], 0);
                    sycl::group_barrier(item.get_group());      // lo is staged
                    // per sub-block sb: elements 4q..4q+3 and 16+4q..16+4q+3
                    float x[8][8];
                    static_for<8>([&](auto bc) {
                        constexpr int sb = decltype(bc)::value;
                        *reinterpret_cast<sycl::float4 *>(x[sb]) =
                            *reinterpret_cast<const sycl::float4 *>(lo + 32 * sb + 4 * qq);
                        *reinterpret_cast<sycl::float4 *>(x[sb] + 4) =
                            *reinterpret_cast<const sycl::float4 *>(lo + 32 * sb + 16 + 4 * qq);
                    });
                    static_for<8>([&](auto jc) {
                        constexpr int j = decltype(jc)::value;
                        constexpr int hh = (j >> 1) & 1;
                        constexpr int jlo = 4 * (j >> 2) + hh, jhi = jlo + 2;
                        constexpr int slo = (j & 4) ? j + 4 : j, shi = slo + 4;
                        const uint32_t ql = v[j], qh = v[8 + 2 * (j >> 2) + (j & 1)];
                        const float sclo = dw * static_cast<float>(sc_i8(sw[slo >> 2], slo & 3));
                        const float schi = dw * static_cast<float>(sc_i8(sw[shi >> 2], shi & 3));
                        float tl = 0.0f, th = 0.0f;
                        static_for<4>([&](auto ic) {
                            constexpr int i = decltype(ic)::value;
                            const uint32_t lo_b = ((ql >> (8 * i)) & 0x0Fu) | (((qh >> (8 * i)) & (hh ? 0x0Cu : 0x03u)) << (hh ? 2 : 4));
                            const uint32_t hi_b = ((ql >> (8 * i + 4)) & 0x0Fu) | (((qh >> (8 * i + (hh ? 2 : 0))) & 0x30u));
                            tl = sycl::fma(static_cast<float>(static_cast<int32_t>(lo_b) - 32), x[jlo][4 * (j & 1) + i], tl);
                            th = sycl::fma(static_cast<float>(static_cast<int32_t>(hi_b) - 32), x[jhi][4 * (j & 1) + i], th);
                        });
                        acc = sycl::fma(sclo, tl, acc);
                        acc = sycl::fma(schi, th, acc);
                    });
                } else {
                    // Q8_0 row: eight 36-byte blocks; lane q takes blocks 2q and 2q+1 whole.
                    uint32_t v[2][9];
                    static_for<2>([&](auto bc) {
                        constexpr int b = decltype(bc)::value;
                        static_for<9>([&](auto ic) { constexpr int i = decltype(ic)::value; v[b][i] = rd32(blk + 36 * (2 * qq + b) + 4 * i); });
                    });
                    sycl::group_barrier(item.get_group());
                    float x[2][32];
                    static_for<2>([&](auto bc) {
                        constexpr int b = decltype(bc)::value;
                        static_for<8>([&](auto ic) {
                            constexpr int i = decltype(ic)::value;
                            *reinterpret_cast<sycl::float4 *>(x[b] + 4 * i) = *reinterpret_cast<const sycl::float4 *>(lo + 32 * (2 * qq + b) + 4 * i);
                        });
                    });
                    static_for<2>([&](auto bc) {
                        constexpr int b = decltype(bc)::value;
                        const float dw = load_f16_from_u32(v[b][0], 0);
                        float t = 0.0f;
                        static_for<8>([&](auto ic) {
                            constexpr int i = decltype(ic)::value;
                            t = sycl::fma(static_cast<float>(static_cast<int8_t>((v[b][1 + i] & 0xFFu))), x[b][4 * i], t);
                            t = sycl::fma(static_cast<float>(static_cast<int8_t>(((v[b][1 + i] >> 8) & 0xFFu))), x[b][4 * i + 1], t);
                            t = sycl::fma(static_cast<float>(static_cast<int8_t>(((v[b][1 + i] >> 16) & 0xFFu))), x[b][4 * i + 2], t);
                            t = sycl::fma(static_cast<float>(static_cast<int8_t>(((v[b][1 + i] >> 24) & 0xFFu))), x[b][4 * i + 3], t);
                        });
                        acc = sycl::fma(dw, t, acc);
                    });
                }
                float g_val = acc + sycl::select_from_group(sg, acc, lid ^ 1);
                g_val += sycl::select_from_group(sg, g_val, lid ^ 2);
                const float contrib = (qq == 0) ? xn_t[static_cast<size_t>(m) * D_MODEL + d] * sigmoid_dev(g_val) : 0.0f;
                const float mixed = sycl::reduce_over_group(sg, contrib, sycl::plus<float>()) *
                                    (1.0f / static_cast<float>(HC_MULT));
                if (lid == 0) {
                    mix_t[d] = mixed;
                    slm_mix[sg_id] = mixed;
                }
                sycl::group_barrier(item.get_group());
                if (sg_id == 0) {
                    quantize_block_q8_1_sg16(sg, lid, slm_mix[lid * 2], slm_mix[lid * 2 + 1], q8_t + wg_id);
                }
            });
    });
}

} }   // namespace qwen4::gpu::hcfast
