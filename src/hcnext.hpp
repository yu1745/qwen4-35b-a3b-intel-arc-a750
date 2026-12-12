// ============================================================================
// hcfast.hpp (hcnext) -- tuned replacements for the three hyper-connection mix
// kernels of Qwen4-35B-A3B on Intel Arc A750 (ACM-G10), single token.
//
//   xn[s]    = rmsnorm(res[s] + 2*sigmoid(inject[s])*block_out[s]) * norm_w[s]
//   lo       = silu(W_down_inject . xn / HC_MULT),  inject' = (inject rows) . xn / HC_MULT
//   mixed[d] = (1/HC_MULT) * sum_s xn[s][d] * sigmoid(W_up[s*D_MODEL + d] . lo)
//
// Same signatures / semantics as qwen4::gpu::hcfast::launch_hc_*_f32, same
// accumulation order (bit-exact on the measured cases).  Only repo headers are
// included.  Tunables are template parameters so the lab can sweep them; the
// wrappers at the bottom use the measured-best configuration.
// ============================================================================
#pragma once
#include "gpu_kernels.hpp"
#include "gemv_fast2.hpp"

namespace qwen4 { namespace gpu { namespace hcnext {

using fast::rd32;
using fast::sc_i8;
using fast::static_for;

// Measured-best configuration (see REPORT.md).  Override with -D for sweeps.
#ifndef HCX_NORM_WG
#define HCX_NORM_WG 256
#endif
#ifndef HCX_DOWN_WG
#define HCX_DOWN_WG 512
#endif
#ifndef HCX_DOWN_R
#define HCX_DOWN_R 1
#endif
#ifndef HCX_UP_WG
#define HCX_UP_WG 512
#endif
#ifndef HCX_UP_LO_SLM
#define HCX_UP_LO_SLM 0
#endif
#ifndef HCX_UP_OPSG
#define HCX_UP_OPSG 1
#endif

// ---- 1. combine + rmsnorm ----------------------------------------------------
// NORM_WG threads per stream, 4 work-groups total.  Only the work-group shape
// changed relative to the engine kernel: one float4 per thread with a 512
// thread group issues the same number of load instructions with twice the
// parallelism per group, and the reduction is still 16-lane + slm.
template <int NORM_WG, bool NORM_GUARD = true>
inline void launch_hc_combine_rmsnorm_f32_fast(
        sycl::queue & q,
        float * res_hc,
        const float * block_out,
        const float * extra_add,
        const float * inject,
        const float * norm_w,
        float * xn_out) {
    constexpr int VECS = D_MODEL / (4 * NORM_WG);   // float4 per thread and stream
    static_assert(VECS >= 1, "NORM_WG too large");
    constexpr int NSG = NORM_WG / SG_SIZE;
    q.submit([&](sycl::handler & h) {
        sycl::local_accessor<float, 1> slm(sycl::range<1>(NSG), h);
        h.parallel_for(
            sycl::nd_range<1>(static_cast<size_t>(HC_MULT) * NORM_WG, NORM_WG),
            [=](sycl::nd_item<1> item) [[sycl::reqd_sub_group_size(SG_SIZE)]] {
                auto sg = item.get_sub_group();
                const int s     = static_cast<int>(item.get_group(0));
                const int tid   = static_cast<int>(item.get_local_id(0));
                const int sg_id = tid / SG_SIZE;
                const int lid   = tid % SG_SIZE;
                float * __restrict__ rs       = res_hc + static_cast<size_t>(s) * D_MODEL;
                const float * __restrict__ nw = norm_w + static_cast<size_t>(s) * D_MODEL;
                float * __restrict__ xns      = xn_out + static_cast<size_t>(s) * D_MODEL;
                const int32_t off = 4 * VECS * tid;

                sycl::float4 r[VECS], w[VECS], b[VECS];
                static_for<VECS>([&](auto ec) {
                    constexpr int e = decltype(ec)::value;
                    r[e] = *reinterpret_cast<const sycl::float4 *>(rs + off + 4 * e);
                    w[e] = *reinterpret_cast<const sycl::float4 *>(nw + off + 4 * e);
                    if (block_out) b[e] = *reinterpret_cast<const sycl::float4 *>(block_out + off + 4 * e);
                });
                // The engine kernel dereferences `inject` whenever block_out != nullptr; the
                // output-layer call site passes block_out with inject == nullptr.
                const float w_inj = (block_out && (!NORM_GUARD || inject))
                                        ? 2.0f * sigmoid_dev(inject[s]) : 0.0f;
                float sq = 0.0f;
                static_for<VECS>([&](auto ec) {
                    constexpr int e = decltype(ec)::value;
                    static_for<4>([&](auto cc) {
                        constexpr int c = decltype(cc)::value;
                        float rv = r[e][c];
                        if (block_out) {
                            float bv = b[e][c];
                            if (extra_add) bv += extra_add[off + 4 * e + c];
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
                static_for<NSG>([&](auto ic) { tot += slm[decltype(ic)::value]; });
                const float inv = sycl::rsqrt(tot * (1.0f / static_cast<float>(D_MODEL)) + RMS_EPS);
                static_for<VECS>([&](auto ec) {
                    constexpr int e = decltype(ec)::value;
                    if (block_out) *reinterpret_cast<sycl::float4 *>(rs + off + 4 * e) = r[e];
                    sycl::float4 xn;
                    static_for<4>([&](auto cc) { constexpr int c = decltype(cc)::value; xn[c] = (r[e][c] * inv) * w[e][c]; });
                    *reinterpret_cast<sycl::float4 *>(xns + off + 4 * e) = xn;
                });
            });
    });
}

// ---- 2. down projection: R rows per work-group, xn read once per work-group ---
// The engine kernel uses one work-group per row, so the 32 KB activation vector
// is re-read by every one of the 260 work-groups.  Here a work-group owns
// DOWN_R rows and keeps its slice of xn in registers across them, which cuts
// the xn traffic by DOWN_R.  Per-row accumulation order is unchanged.
template <int DOWN_WG, int DOWN_R, bool DOWN_XFIRST = true, bool DOWN_X8 = false,
          bool DOWN_ILV = true>
inline void launch_hc_down_f32_fast(
        sycl::queue & q,
        const uint8_t * w_down_inject,
        int32_t down_rows,
        bool has_inject,
        const float * xn,
        float * lo_silu,
        float * inject_out) {
    constexpr int SGS  = DOWN_WG / SG_SIZE;                // sub-groups per work-group
    constexpr int SGR  = SGS / DOWN_R;                     // sub-groups per row
    constexpr int B    = (HC_DIM / 32) / SGR;              // quant blocks per sub-group
    constexpr int GS   = B / 4;                            // blocks per lane
    static_assert(SGS % DOWN_R == 0 && B % 4 == 0 && GS >= 1, "bad DOWN_WG/DOWN_R");
    // SGR == 16 with GS == 4 reproduces the engine's mapping exactly (16 sub-groups per row,
    // 4 blocks per lane, slm summed in the same order) and is therefore bit-exact; that holds
    // for (DOWN_WG, DOWN_R) = (256,1), (512,2), (1024,4).  SGR == 32 (GS == 2) is ~13 % faster
    // but re-associates the final 32-term sum, so it is not bit-exact.
    constexpr size_t Q8_ROW_BYTES = (HC_DIM / 32) * 36;
    const int32_t n_wg = (down_rows + DOWN_R - 1) / DOWN_R;
    q.submit([&](sycl::handler & h) {
        sycl::local_accessor<float, 1> slm(sycl::range<1>(DOWN_R * SGR), h);
        h.parallel_for(
            sycl::nd_range<1>(static_cast<size_t>(n_wg) * DOWN_WG, DOWN_WG),
            [=](sycl::nd_item<1> item) [[sycl::reqd_sub_group_size(SG_SIZE)]] {
                auto sg = item.get_sub_group();
                const int32_t wg  = static_cast<int32_t>(item.get_group(0));
                const int tid   = static_cast<int>(item.get_local_id(0));
                const int tpr   = tid / SG_SIZE;
                const int lid   = tid % SG_SIZE;
                const int m     = lid >> 2;
                const int qq    = lid & 3;
                const int rw    = tpr / SGR;                 // row inside this work-group
                const int sgr   = tpr % SGR;                 // sub-group inside that row
                const int32_t row = wg * DOWN_R + rw;
                const int32_t rr  = (DOWN_R > 1 && row >= down_rows) ? (down_rows - 1) : row;
                const uint8_t * base = w_down_inject + static_cast<size_t>(rr) * Q8_ROW_BYTES;

                float x[GS][8];
                uint32_t v[GS][3];
                auto load_x1 = [&](auto sc) {
                    constexpr int s = decltype(sc)::value;
                    const int32_t xoff = (sgr * B + 4 * s + m) * 32 + 8 * qq;
                    if constexpr (DOWN_X8) {
                        *reinterpret_cast<sycl::float8 *>(x[s]) =
                            *reinterpret_cast<const sycl::float8 *>(xn + xoff);
                    } else {
                        *reinterpret_cast<sycl::float4 *>(x[s])     = *reinterpret_cast<const sycl::float4 *>(xn + xoff);
                        *reinterpret_cast<sycl::float4 *>(x[s] + 4) = *reinterpret_cast<const sycl::float4 *>(xn + xoff + 4);
                    }
                };
                auto load_w1 = [&](auto sc) {
                    constexpr int s = decltype(sc)::value;
                    const uint8_t * bp = base + static_cast<size_t>(sgr * B + 4 * s + m) * 36;
                    v[s][0] = rd32(bp + 4 + 8 * qq);
                    v[s][1] = rd32(bp + 8 + 8 * qq);
                    v[s][2] = rd32(bp);
                };
                if constexpr (DOWN_ILV) {
                    // weight loads interleaved with the activation loads, block by block: this
                    // is the engine's order and it is ~1.2 us faster than x-then-w on this GPU.
                    static_for<GS>([&](auto sc) { load_w1(sc); load_x1(sc); });
                } else if constexpr (DOWN_XFIRST) {
                    static_for<GS>([&](auto sc) { load_x1(sc); });
                    static_for<GS>([&](auto sc) { load_w1(sc); });
                } else {
                    static_for<GS>([&](auto sc) { load_w1(sc); });
                    static_for<GS>([&](auto sc) { load_x1(sc); });
                }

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

                float a = acc + sycl::select_from_group(sg, acc, lid ^ 1);
                a += sycl::select_from_group(sg, a, lid ^ 2);
                const float tot = sycl::reduce_over_group(sg, (qq == 0) ? a : 0.0f, sycl::plus<float>());
                if (lid == 0) slm[rw * SGR + sgr] = tot;
                sycl::group_barrier(item.get_group());
                if (tid < DOWN_R) {
                    const int32_t r2 = wg * DOWN_R + tid;
                    if (DOWN_R == 1 || r2 < down_rows) {
                        float sum = 0.0f;
                        static_for<SGR>([&](auto ic) { sum += slm[tid * SGR + decltype(ic)::value]; });
                        const float val = sum * (1.0f / static_cast<float>(HC_MULT));
                        if (r2 < HC_LOW_RANK) {
                            lo_silu[r2] = silu_dev(val);
                        } else if (has_inject && inject_out) {
                            inject_out[r2 - HC_LOW_RANK] = val;
                        }
                    }
                }
            });
    });
}

// ---- diagnostic: byte-for-byte copy of the engine's down kernel body ---------
template <int DOWN_WG>
inline void launch_hc_down_f32_engcopy(
        sycl::queue & q, const uint8_t * w_down_inject, int32_t down_rows, bool has_inject,
        const float * xn, float * lo_silu, float * inject_out) {
    constexpr int TPR   = DOWN_WG / SG_SIZE;
    constexpr int GS    = HC_DIM / 32 / (4 * TPR);
    constexpr size_t Q8_ROW_BYTES = (HC_DIM / 32) * 36;
    q.submit([&](sycl::handler & h) {
        sycl::local_accessor<float, 1> slm(sycl::range<1>(TPR), h);
        h.parallel_for(
            sycl::nd_range<1>(static_cast<size_t>(down_rows) * DOWN_WG, DOWN_WG),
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
                    const int32_t blk = 4 * s + m;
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

// ---- 3. up projection + stream mix + q8 of the result -------------------------
// One sub-group owns UP_OPSG consecutive outputs; lane m = lid>>2 takes stream m and the
// four lanes of a stream split the row, so every weight load reads 16 contiguous bytes per
// lane.  The `lo` slice a lane needs does not depend on the output, so with UP_OPSG > 1 the
// same 64 floats are reused for every output of the sub-group and only the weight loads
// scale.  UP_LO_SLM = false reads `lo` straight from global memory (1 KB, stays in L1) and
// removes one group barrier.
template <GGMLType UpType, int UP_WG, bool UP_LO_SLM, bool UP_NOX = false, int UP_OPSG = 1, int NT = 1>
inline void launch_hc_up_stream_mix_f32_fast(
        sycl::queue & q,
        const uint8_t * w_up,
        const float * lo_silu,
        const float * xn,
        float * mixed_out,
        BlockQ8_1 * mixed_q8_out) {
    constexpr int MIX_SGS = UP_WG / SG_SIZE;                  // sub-groups per work-group
    constexpr int OUT_PER_WG = MIX_SGS * UP_OPSG;             // outputs per work-group
    constexpr int WGS_PER_TOK = D_MODEL / OUT_PER_WG;
    static_assert(D_MODEL % OUT_PER_WG == 0 && OUT_PER_WG % 32 == 0, "bad UP_WG/UP_OPSG");
    constexpr size_t UP_ROW_BYTES = (UpType == GGMLType::Q6_K) ? 212 : ((HC_LOW_RANK / 32) * 36);
    q.submit([&](sycl::handler & h) {
        sycl::local_accessor<float, 1> slm_lo(sycl::range<1>(UP_LO_SLM ? HC_LOW_RANK : 1), h);
        sycl::local_accessor<float, 1> slm_mix(sycl::range<1>(OUT_PER_WG), h);
        h.parallel_for(
            sycl::nd_range<1>(static_cast<size_t>(NT * WGS_PER_TOK) * UP_WG, UP_WG),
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
                const int32_t d0 = wg_id * OUT_PER_WG + sg_id * UP_OPSG;
                const float * lo_t = lo_silu + static_cast<size_t>(tok) * HC_LOW_RANK;
                const float * xn_t = xn + static_cast<size_t>(tok) * HC_DIM;
                float * mix_t      = mixed_out + static_cast<size_t>(tok) * D_MODEL;
                BlockQ8_1 * q8_t   = mixed_q8_out + static_cast<size_t>(tok) * (D_MODEL / 32);
                auto lo = slm_lo.template get_multi_ptr<sycl::access::decorated::no>().get();
                if constexpr (UP_LO_SLM) { if (tid < HC_LOW_RANK) lo[tid] = lo_t[tid]; }
                const float * lo_src = UP_LO_SLM ? lo : lo_t;

                // every weight load of every output up front
                uint32_t v[UP_OPSG][18], sw[UP_OPSG][4];
                static_for<UP_OPSG>([&](auto oc) {
                    constexpr int o = decltype(oc)::value;
                    const uint8_t * blk = w_up + static_cast<size_t>(m * D_MODEL + d0 + o) * UP_ROW_BYTES;
                    if constexpr (UpType == GGMLType::Q6_K) {
                        static_for<12>([&](auto ac) { constexpr int a = decltype(ac)::value; v[o][a] = rd32(blk + 16 * a + 4 * qq); });
                        v[o][13] = rd32(blk + 208);
                        static_for<4>([&](auto ic) { constexpr int i = decltype(ic)::value; sw[o][i] = rd32(blk + 192 + 4 * i); });
                    } else {
                        // Q8_0 row: eight 36-byte blocks; lane q takes blocks 2q and 2q+1 whole.
                        static_for<2>([&](auto bc) {
                            constexpr int b = decltype(bc)::value;
                            static_for<9>([&](auto ic) { constexpr int i = decltype(ic)::value; v[o][b * 9 + i] = rd32(blk + 36 * (2 * qq + b) + 4 * i); });
                        });
                    }
                });
                if constexpr (UP_LO_SLM) sycl::group_barrier(item.get_group());   // lo is staged

                // the lo slice, shared by every output of this sub-group
                float xq[2][32];
                if constexpr (UpType != GGMLType::Q6_K) {
                    static_for<2>([&](auto bc) {
                        constexpr int b = decltype(bc)::value;
                        if constexpr (UP_NOX) {
                            static_for<32>([&](auto ic) { constexpr int i = decltype(ic)::value; xq[b][i] = 1.0f + 0.01f * (float)(i + b); });
                        } else {
                            static_for<8>([&](auto ic) {
                                constexpr int i = decltype(ic)::value;
                                *reinterpret_cast<sycl::float4 *>(xq[b] + 4 * i) =
                                    *reinterpret_cast<const sycl::float4 *>(lo_src + 32 * (2 * qq + b) + 4 * i);
                            });
                        }
                    });
                }

                static_for<UP_OPSG>([&](auto oc) {
                    constexpr int o = decltype(oc)::value;
                    float acc = 0.0f;
                    if constexpr (UpType == GGMLType::Q6_K) {
                        const float dw = load_f16_from_u32(v[o][13], 0);
                        static_for<8>([&](auto jc) {
                            constexpr int j = decltype(jc)::value;
                            constexpr int hh = (j >> 1) & 1;
                            constexpr int jlo = 4 * (j >> 2) + hh, jhi = jlo + 2;
                            constexpr int slo = (j & 4) ? j + 4 : j, shi = slo + 4;
                            auto activation = [&](int block) {
                                if constexpr (UP_NOX) {
                                    const float base = static_cast<float>(block + 4 * (j & 1));
                                    return 1.0f + 0.01f * (base + sycl::float4(0.f, 1.f, 2.f, 3.f));
                                } else {
                                    return *reinterpret_cast<const sycl::float4 *>(
                                        lo_src + 32 * block + 4 * qq + 16 * (j & 1));
                                }
                            };
                            const sycl::float4 left = activation(jlo), right = activation(jhi);
                            const uint32_t ql = v[o][j], qh = v[o][8 + 2 * (j >> 2) + (j & 1)];
                            const float sclo = dw * static_cast<float>(sc_i8(sw[o][slo >> 2], slo & 3));
                            const float schi = dw * static_cast<float>(sc_i8(sw[o][shi >> 2], shi & 3));
                            float tl = 0.0f, th = 0.0f;
                            static_for<4>([&](auto ic) {
                                constexpr int i = decltype(ic)::value;
                                const uint32_t lo_b = ((ql >> (8 * i)) & 0x0Fu) | (((qh >> (8 * i)) & (hh ? 0x0Cu : 0x03u)) << (hh ? 2 : 4));
                                const uint32_t hi_b = ((ql >> (8 * i + 4)) & 0x0Fu) | (((qh >> (8 * i + (hh ? 2 : 0))) & 0x30u));
                                tl = sycl::fma(static_cast<float>(static_cast<int32_t>(lo_b) - 32), left[i], tl);
                                th = sycl::fma(static_cast<float>(static_cast<int32_t>(hi_b) - 32), right[i], th);
                            });
                            acc = sycl::fma(sclo, tl, acc);
                            acc = sycl::fma(schi, th, acc);
                        });
                    } else {
                        static_for<2>([&](auto bc) {
                            constexpr int b = decltype(bc)::value;
                            const float dw = load_f16_from_u32(v[o][b * 9], 0);
                            float t = 0.0f;
                            static_for<8>([&](auto ic) {
                                constexpr int i = decltype(ic)::value;
                                t = sycl::fma(static_cast<float>(static_cast<int8_t>((v[o][b * 9 + 1 + i] & 0xFFu))), xq[b][4 * i], t);
                                t = sycl::fma(static_cast<float>(static_cast<int8_t>(((v[o][b * 9 + 1 + i] >> 8) & 0xFFu))), xq[b][4 * i + 1], t);
                                t = sycl::fma(static_cast<float>(static_cast<int8_t>(((v[o][b * 9 + 1 + i] >> 16) & 0xFFu))), xq[b][4 * i + 2], t);
                                t = sycl::fma(static_cast<float>(static_cast<int8_t>(((v[o][b * 9 + 1 + i] >> 24) & 0xFFu))), xq[b][4 * i + 3], t);
                            });
                            acc = sycl::fma(dw, t, acc);
                        });
                    }
                    float g_val = acc + sycl::select_from_group(sg, acc, lid ^ 1);
                    g_val += sycl::select_from_group(sg, g_val, lid ^ 2);
                    const float contrib = (qq == 0) ? xn_t[static_cast<size_t>(m) * D_MODEL + d0 + o] * sigmoid_dev(g_val) : 0.0f;
                    const float mixed = sycl::reduce_over_group(sg, contrib, sycl::plus<float>()) *
                                        (1.0f / static_cast<float>(HC_MULT));
                    if (lid == 0) {
                        mix_t[d0 + o] = mixed;
                        slm_mix[sg_id * UP_OPSG + o] = mixed;
                    }
                });
                sycl::group_barrier(item.get_group());
                constexpr int NQ = OUT_PER_WG / 32;             // q8 blocks per work-group
                for (int b = 0; b < NQ; ++b) {
                    if (sg_id == b) {
                        quantize_block_q8_1_sg16(sg, lid, slm_mix[b * 32 + lid * 2], slm_mix[b * 32 + lid * 2 + 1],
                                                 q8_t + wg_id * NQ + b);
                    }
                }
            });
    });
}

// ---- drop-in wrappers (measured-best configuration) --------------------------
inline void launch_hc_combine_rmsnorm_f32(
        sycl::queue & q, float * res_hc, const float * block_out, const float * extra_add,
        const float * inject, const float * norm_w, float * xn_out) {
    launch_hc_combine_rmsnorm_f32_fast<HCX_NORM_WG>(q, res_hc, block_out, extra_add, inject, norm_w, xn_out);
}
inline void launch_hc_down_f32(
        sycl::queue & q, const uint8_t * w_down_inject, int32_t down_rows, bool has_inject,
        const float * xn, float * lo_silu, float * inject_out) {
    launch_hc_down_f32_fast<HCX_DOWN_WG, HCX_DOWN_R>(q, w_down_inject, down_rows, has_inject, xn, lo_silu, inject_out);
}
template <GGMLType UpType, int NT = 1>
inline void launch_hc_up_stream_mix_f32(
        sycl::queue & q, const uint8_t * w_up, const float * lo_silu, const float * xn,
        float * mixed_out, BlockQ8_1 * mixed_q8_out) {
    launch_hc_up_stream_mix_f32_fast<UpType, HCX_UP_WG, HCX_UP_LO_SLM, false, HCX_UP_OPSG, NT>(q, w_up, lo_silu, xn, mixed_out, mixed_q8_out);
}

} } }   // namespace qwen4::gpu::hcnext
