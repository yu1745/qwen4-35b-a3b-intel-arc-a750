// ============================================================================
// gemv_t2.hpp -- two-token (NT = 2) versions of the bandwidth-bound GEMV
// kernels of gemv_fast2.hpp, namespace qwen4::gpu::fast.
//
//   y[t * n_out + r] = sum_k W[r][k] * x_t[k]     for t in {0, 1}
//
// Purpose: a speculative-decoding "verify" step.  The weight bytes of a row are
// read exactly once and used for both tokens, so NT = 2 costs the same memory
// traffic as NT = 1 and only doubles the arithmetic.
//
// Structure (identical to gemv_fast2.hpp, so the per-token results are
// bit-identical to the NT = 1 kernel):
//   * one sub-group (16 lanes) owns a chunk of BLK = 4*GS quant blocks,
//   * lane m = lid>>2 owns block m of the chunk, lane q = lid&3 owns dwords of
//     that block, so every 16-lane load instruction reads four contiguous
//     16-byte pieces,
//   * every weight load of the thread is issued before any arithmetic
//     (bytes-in-flight bound),
//   * Dec::compute() is then called once per token with the *same* register
//     copy of the weights (v[]), which is the whole point of NT = 2.
//
// x layouts
//   q8_1 : token-major, block b of token t at x_q8[t * (n_in/32) + b]
//          (same as gpu::launch_matmul_q8_1_batch)
//   bf16 : two float rows, row t at x + t * n_in   (same as gpu::launch_matmul)
// y layout: row t at y + t * n_out.
// ============================================================================
#pragma once
#include "gemv_fast2.hpp"
#include <sycl/sycl.hpp>
#include <cstdint>
#include <type_traits>

namespace qwen4::gpu { namespace fast {

// --------------------------------------------------------------- tuning -----
// Blocks per thread (GS) per shape; overridable with -D for sweeps.
#ifndef GEMVT2_GS_Q8_0_2048
#define GEMVT2_GS_Q8_0_2048 4
#endif
#ifndef GEMVT2_GS_Q8_0_4096
#define GEMVT2_GS_Q8_0_4096 4
#endif
#ifndef GEMVT2_GS_Q5_K_2048
#define GEMVT2_GS_Q5_K_2048 1
#endif
#ifndef GEMVT2_GS_Q6_K_2048
#define GEMVT2_GS_Q6_K_2048 2
#endif
#ifndef GEMVT2_WG
#define GEMVT2_WG 128
#endif
#ifndef GEMVT2_BA_GS
#define GEMVT2_BA_GS 4
#endif
#ifndef GEMVT2_BF16_UNROLL
#define GEMVT2_BF16_UNROLL 4
#endif

// ====================================================== NT=2 decoders =======
// The NT = 1 decoders of gemv_fast2.hpp give every lane two *scalar* dwords of
// x per quant block; with two tokens that is 4 scalar loads per block and the
// kernel stops being bandwidth bound (measured: ssm_out 76.7 us with the two
// tokens really loaded, 33.3 us when both tokens read the same buffer, against
// 31.9 us for NT = 1).
//
// The decoders below keep the same 4-lanes-per-block structure but move each
// lane from "dwords 16a+4q" to "dwords 32a'+8q'" (a' = a/2, q' = q/2 for the
// same a).  The two dwords a lane then owns are the *adjacent* x words 2q' and
// 2q'+1, so one 8-byte load replaces two 4-byte loads per token per block, and
// the per-token scale unpacking is shared.  Per-lane instruction counts:
//   Q8_0  7 -> 5      Q5_K  46 -> 25      Q6_K  50 -> 31
// Results stay bit-identical to the NT = 1 kernel (same dp4a order, same
// (scale * x.d) * int form, same 4-lane and sub-group reductions).
//
// x alignment: every 8-byte activation load is at offset 8 + 8q' inside a
// 40-byte BlockQ8_1, i.e. 8-byte aligned for any buffer whose base is.
struct Dec2Q8_0 {
    static constexpr int KBLK = 32, BLK_BYTES = 36, XBLK = 1, NLOAD = 3;
    static inline void load(const uint8_t * blk, int q, uint32_t * v) {
        v[0] = rd32(blk + 4 + 8 * q);
        v[1] = rd32(blk + 8 + 8 * q);
        v[2] = rd32(blk);
    }
    static inline void compute2(const uint32_t * v, const uint8_t *, int q,
                                const BlockQ8_1 * x0, const BlockQ8_1 * x1, float out[2]) {
        const float d = load_f16(v[2], 0);
        const sycl::uint2 a = *reinterpret_cast<const sycl::uint2 *>(&x0[0].qs[2 * q]);
        const sycl::uint2 b = *reinterpret_cast<const sycl::uint2 *>(&x1[0].qs[2 * q]);
        const int32_t s0 = dp4a_ss(static_cast<int32_t>(v[0]), a.x(), dp4a_ss(static_cast<int32_t>(v[1]), a.y(), 0));
        const int32_t s1 = dp4a_ss(static_cast<int32_t>(v[0]), b.x(), dp4a_ss(static_cast<int32_t>(v[1]), b.y(), 0));
        out[0] = (d * x0[0].d) * static_cast<float>(s0);
        out[1] = (d * x1[0].d) * static_cast<float>(s1);
    }
};

template<int Inputs, int Rows>
struct PackedProjectionQ8 {
    static constexpr int blocks = Inputs / Dec2Q8_0::KBLK;
    static constexpr int parts = blocks / SGL;
    static constexpr int words = Dec2Q8_0::BLK_BYTES / sizeof(uint32_t);
    static constexpr int tile_words = SGL * words;
    static_assert((Inputs == 4096 || Inputs == 2048) && SGL == 16 && words == 9);

    static void layout(sycl::queue & queue, uint8_t * weights, bool pack) {
        constexpr int threads = 128;
        queue.submit([&](sycl::handler & handler) {
            sycl::local_accessor<uint32_t, 1> scratch(tile_words, handler);
            handler.parallel_for(sycl::nd_range<1>(Rows * parts * threads, threads),
                [=](sycl::nd_item<1> item) {
                    auto * tile = reinterpret_cast<uint32_t *>(weights) + item.get_group(0) * tile_words;
                    const int thread = item.get_local_id(0);
                    for (int index = thread; index < tile_words; index += threads) scratch[index] = tile[index];
                    sycl::group_barrier(item.get_group());
                    for (int index = thread; index < tile_words; index += threads) {
                        const int block = index / words, word = index % words;
                        const int packed = word == 0 ? 8 * SGL + block :
                            ((word - 1) / 4 * SGL + block) * 4 + (word - 1) % 4;
                        tile[pack ? packed : index] = scratch[pack ? index : packed];
                    }
                });
        });
    }

    template<int Tokens = 2>
    static void project(sycl::queue & queue, const uint8_t * weights, const BlockQ8_1 * input, float * out) {
        static_assert(Tokens == 2 || Tokens == 4);
        using Sums = sycl::vec<float, Tokens>;
        constexpr int threads = 256;
        static_assert(Rows * blocks % threads == 0 && threads % blocks == 0);
        queue.submit([&](sycl::handler & handler) {
            sycl::local_accessor<Sums, 1> partial(threads / SGL, handler);
            handler.parallel_for(sycl::nd_range<1>(Rows * blocks, threads),
                [=](sycl::nd_item<1> item) [[sycl::reqd_sub_group_size(SGL)]] {
                    const auto subgroup = item.get_sub_group();
                    const int lane = subgroup.get_local_linear_id();
                    const int group = item.get_global_id(0) / SGL;
                    const int row = group / parts, part = group % parts;
                    const int local = item.get_local_id(0) / SGL;
                    const auto * tile = weights + group * tile_words * sizeof(uint32_t);
                    const auto * vectors = reinterpret_cast<const sycl::int4 *>(tile);
                    const sycl::int4 data[] = {vectors[lane], vectors[SGL + lane]};
                    const float scale = load_f16(rd32(tile + (8 * SGL + lane) * sizeof(uint32_t)), 0);
                    Sums total;
                    static_for<Tokens>([&](auto token) {
                        constexpr int slot = decltype(token)::value;
                        const auto & activation = input[slot * blocks + part * SGL + lane];
                        const float factor = scale * activation.d;
                        float dots[4];
                        static_for<4>([&](auto quarter) {
                            constexpr int pair = decltype(quarter)::value;
                            const auto vec = *reinterpret_cast<const sycl::int2 *>(&activation.qs[2 * pair]);
                            const auto packed = data[pair / 2];
                            dots[pair] = static_cast<float>(dp4a_ss(packed[2 * (pair % 2)], vec.x(),
                                dp4a_ss(packed[2 * (pair % 2) + 1], vec.y(), 0)));
                        });
                        const float product = sycl::fma(factor, dots[0], sycl::fma(factor, dots[1], 0.0f)) +
                                              sycl::fma(factor, dots[2], sycl::fma(factor, dots[3], 0.0f));
                        float sum = 0.0f;
                        static_for<4>([&](auto block) {
                            sum += sycl::select_from_group(subgroup, product, lane / 4 + 4 * decltype(block)::value);
                        });
                        total[slot] = sycl::reduce_over_group(subgroup, lane % 4 == 0 ? sum : 0.0f, sycl::plus<float>());
                    });
                    if (lane == 0) partial[local] = total;
                    sycl::group_barrier(item.get_group());
                    if (lane == 0 && part == 0) {
                        Sums sum(0.0f);
                        static_for<parts>([&](auto index) { sum += partial[local + decltype(index)::value]; });
                        static_for<Tokens>([&](auto token) {
                            constexpr int slot = decltype(token)::value;
                            out[slot * Rows + row] = sum[slot];
                        });
                    }
                });
        });
    }
};

static_assert(SSM_VAL_DIM == N_Q_HEADS * HEAD_DIM);
using PackedOutputQ8 = PackedProjectionQ8<SSM_VAL_DIM, D_MODEL>;
using PackedQkvQ8 = PackedProjectionQ8<D_MODEL, 2 * (N_Q_HEADS + N_KV_HEADS) * HEAD_DIM>;

// ---- Q5_K: 176 B.  v[0..7] = qs (4 x uint2), v[8..9] = qh (1 x uint2),
//      v[10..13] = [d|dmin][s0][s1][s2].  Lane q owns sub-block pair (2a, 2a+1).
struct Dec2Q5_K {
    static constexpr int KBLK = 256, BLK_BYTES = 176, XBLK = 8, NLOAD = 14;
    static inline void load(const uint8_t * blk, int q, uint32_t * v) {
        static_for<4>([&](auto ac) {
            constexpr int a = decltype(ac)::value;
            const sycl::uint2 t = *reinterpret_cast<const sycl::uint2 *>(blk + 48 + 32 * a + 8 * q);
            v[2 * a] = t.x(); v[2 * a + 1] = t.y();
        });
        const sycl::uint2 h = *reinterpret_cast<const sycl::uint2 *>(blk + 16 + 8 * q);
        v[8] = h.x(); v[9] = h.y();
        static_for<4>([&](auto ac) { constexpr int a = decltype(ac)::value; v[10 + a] = rd32(blk + 4 * a); });
    }
    static inline void compute2(const uint32_t * v, const uint8_t *, int q,
                                const BlockQ8_1 * x0, const BlockQ8_1 * x1, float out[2]) {
        const float d = load_f16(v[10], 0), dmin = load_f16(v[10], 16);
        const uint32_t s0 = v[11], s1 = v[12], s2 = v[13];
        const uint32_t qh0 = v[8], qh1 = v[9];
        float a0 = 0.0f, a1 = 0.0f;
        static_for<4>([&](auto ac) {
            constexpr int a = decltype(ac)::value;
            constexpr int jl = 2 * a, jh = 2 * a + 1;
            int scl, mnl, sch, mnh;
            k4_scale_min<jl>(s0, s1, s2, scl, mnl);
            k4_scale_min<jh>(s0, s1, s2, sch, mnh);
            const uint32_t qs0 = v[2 * a], qs1 = v[2 * a + 1];
            const uint32_t hb0 = (qh0 >> (2 * a)) & 0x01010101u, hb1 = (qh0 >> (2 * a + 1)) & 0x01010101u;
            const uint32_t hc0 = (qh1 >> (2 * a)) & 0x01010101u, hc1 = (qh1 >> (2 * a + 1)) & 0x01010101u;
            const int32_t qlo0 = static_cast<int32_t>((qs0 & 0x0F0F0F0Fu) | (hb0 << 4));
            const int32_t qlo1 = static_cast<int32_t>((qs1 & 0x0F0F0F0Fu) | (hc0 << 4));
            const int32_t qhi0 = static_cast<int32_t>(((qs0 >> 4) & 0x0F0F0F0Fu) | (hb1 << 4));
            const int32_t qhi1 = static_cast<int32_t>(((qs1 >> 4) & 0x0F0F0F0Fu) | (hc1 << 4));
            const float cl = d * static_cast<float>(scl), ch = d * static_cast<float>(sch);
            const sycl::uint2 xl0 = *reinterpret_cast<const sycl::uint2 *>(&x0[jl].qs[2 * q]);
            const sycl::uint2 xh0 = *reinterpret_cast<const sycl::uint2 *>(&x0[jh].qs[2 * q]);
            const sycl::uint2 xl1 = *reinterpret_cast<const sycl::uint2 *>(&x1[jl].qs[2 * q]);
            const sycl::uint2 xh1 = *reinterpret_cast<const sycl::uint2 *>(&x1[jh].qs[2 * q]);
            const int32_t i0 = dp4a_ss(qlo0, xl0.x(), dp4a_ss(qlo1, xl0.y(), 0));
            const int32_t i1 = dp4a_ss(qhi0, xh0.x(), dp4a_ss(qhi1, xh0.y(), 0));
            const int32_t j0 = dp4a_ss(qlo0, xl1.x(), dp4a_ss(qlo1, xl1.y(), 0));
            const int32_t j1 = dp4a_ss(qhi0, xh1.x(), dp4a_ss(qhi1, xh1.y(), 0));
            a0 += (cl * x0[jl].d) * static_cast<float>(i0) + (ch * x0[jh].d) * static_cast<float>(i1);
            a1 += (cl * x1[jl].d) * static_cast<float>(j0) + (ch * x1[jh].d) * static_cast<float>(j1);
        });
        if (q == 0) {   // -dmin * sum_j m_j * sum(x_j), counted once per block
            float mn0 = 0.0f, mn1 = 0.0f;
            static_for<8>([&](auto jc) {
                constexpr int j = decltype(jc)::value;
                int sc_, mn_;
                k4_scale_min<j>(s0, s1, s2, sc_, mn_);
                mn0 += static_cast<float>(mn_) * x0[j].s;
                mn1 += static_cast<float>(mn_) * x1[j].s;
            });
            a0 -= dmin * mn0;
            a1 -= dmin * mn1;
        }
        out[0] = a0; out[1] = a1;
    }
};

struct GdnPackedQ5 : Dec2Q5_K {
    static constexpr int blocks = D_MODEL / KBLK;
    static constexpr int lanes = blocks * 4;
    static constexpr int high_offset = blocks * 128;
    static constexpr int header_offset = high_offset + blocks * 32;
    static_assert(blocks == 8 && header_offset + 16 * blocks == BLK_BYTES * blocks);

    static inline void load_row(const uint8_t * row, int block, int quarter, uint32_t * values) {
        const int lane = block * 4 + quarter;
        const auto * low = reinterpret_cast<const sycl::uint4 *>(row);
        const sycl::uint4 first = low[lane], second = low[lanes + lane];
        const auto high = reinterpret_cast<const sycl::uint2 *>(row + high_offset)[lane];
        static_for<4>([&](auto index) {
            constexpr int word = decltype(index)::value;
            values[word] = first[word];
            values[word + 4] = second[word];
            values[word + 10] = rd32(row + header_offset + 16 * block + 4 * word);
        });
        values[8] = high.x();
        values[9] = high.y();
    }
};

inline void launch_gdn_q5_layout(sycl::queue & queue, uint8_t * weights, bool pack) {
    constexpr int words = GdnPackedQ5::BLK_BYTES / sizeof(uint32_t);
    constexpr int row_words = GdnPackedQ5::blocks * words;
    constexpr int threads = 128;
    queue.submit([&](sycl::handler & handler) {
        sycl::local_accessor<uint32_t, 1> scratch(sycl::range<1>(row_words), handler);
        handler.parallel_for(sycl::nd_range<1>(SSM_QKV_GATE_ROWS * threads, threads),
            [=](sycl::nd_item<1> item) {
                auto * row = reinterpret_cast<uint32_t *>(weights) + item.get_group(0) * row_words;
                const int thread = item.get_local_id(0);
                for (int index = thread; index < row_words; index += threads) scratch[index] = row[index];
                sycl::group_barrier(item.get_group());
                for (int index = thread; index < row_words; index += threads) {
                    const int block = index / words, part = index % words;
                    int packed;
                    if (part < 4) {
                        packed = GdnPackedQ5::header_offset / 4 + block * 4 + part;
                    } else if (part < 12) {
                        packed = GdnPackedQ5::high_offset / 4 + block * 8 + part - 4;
                    } else {
                        const int low = part - 12;
                        const int lane = block * 4 + (low / 2) % 4;
                        packed = ((low / 16) * GdnPackedQ5::lanes + lane) * 4 + 2 * ((low / 8) % 2) + low % 2;
                    }
                    row[pack ? packed : index] = scratch[pack ? index : packed];
                }
            });
    });
}

// ---- Q6_K: 212 B.  v[0..7] = ql dwords, v[8..11] = qh dwords, v[12..15] =
//      scales dwords, v[16] = d.  (The weight dwords stay scalar: a 212-byte
//      block stride puts every odd block on a 4-byte boundary.)
struct Dec2Q6_K {
    static constexpr int KBLK = 256, BLK_BYTES = 212, XBLK = 8, NLOAD = 17;
    static inline void load(const uint8_t * blk, int q, uint32_t * v) {
        static_for<8>([&](auto ac) { constexpr int a = decltype(ac)::value; v[a] = rd32(blk + 32 * (a >> 1) + 8 * q + 4 * (a & 1)); });
        // qh dword index = 2*(a'>>1) + (q>>1); the two ql dwords of the lane use
        // adjacent qh dwords (old q and old q+1).
        const int base = 128 + 16 * (q >> 1) + 8 * (q & 1);
        v[8]  = rd32(blk + base);
        v[9]  = rd32(blk + base + 4);
        v[10] = rd32(blk + base + 32);
        v[11] = rd32(blk + base + 36);
        static_for<4>([&](auto ac) { constexpr int a = decltype(ac)::value; v[12 + a] = rd32(blk + 192 + 4 * a); });
        v[16] = rd32(blk + 208);
    }
    static inline void compute2(const uint32_t * v, const uint8_t *, int q,
                                const BlockQ8_1 * x0, const BlockQ8_1 * x1, float out[2]) {
        const float d = load_f16(v[16], 0);
        float a0 = 0.0f, a1 = 0.0f;
        static_for<4>([&](auto ac) {
            constexpr int a = decltype(ac)::value;      // = old j>>1 = g
            constexpr int h = a & 1;
            const uint32_t ql0 = v[2 * a], ql1 = v[2 * a + 1];
            const uint32_t qh0 = v[8 + 2 * (a >> 1)], qh1 = v[9 + 2 * (a >> 1)];
            const uint32_t mlo = h ? 0x0C0C0C0Cu : 0x03030303u;
            const int32_t vlo0 = byte_sub_4((ql0 & 0x0F0F0F0Fu) | ((qh0 & mlo) << (h ? 2 : 4)), 0x20202020u);
            const int32_t vlo1 = byte_sub_4((ql1 & 0x0F0F0F0Fu) | ((qh1 & mlo) << (h ? 2 : 4)), 0x20202020u);
            const int32_t vhi0 = byte_sub_4(((ql0 >> 4) & 0x0F0F0F0Fu) | ((qh0 >> (h ? 2 : 0)) & 0x30303030u), 0x20202020u);
            const int32_t vhi1 = byte_sub_4(((ql1 >> 4) & 0x0F0F0F0Fu) | ((qh1 >> (h ? 2 : 0)) & 0x30303030u), 0x20202020u);
            constexpr int jlo = 4 * (a >> 1) + h, jhi = jlo + 2;
            // old j = 2a + (q>>1); slo = (j&4) ? j+4 : j
            const int j = 2 * a + (q >> 1);
            const int slo = (j & 4) ? j + 4 : j, shi = slo + 4;
            const float sclo = d * static_cast<float>(sc_i8(v[12 + (slo >> 2)], slo & 3));
            const float schi = d * static_cast<float>(sc_i8(v[12 + (shi >> 2)], shi & 3));
            const sycl::uint2 xl0 = *reinterpret_cast<const sycl::uint2 *>(&x0[jlo].qs[2 * q]);
            const sycl::uint2 xh0 = *reinterpret_cast<const sycl::uint2 *>(&x0[jhi].qs[2 * q]);
            const sycl::uint2 xl1 = *reinterpret_cast<const sycl::uint2 *>(&x1[jlo].qs[2 * q]);
            const sycl::uint2 xh1 = *reinterpret_cast<const sycl::uint2 *>(&x1[jhi].qs[2 * q]);
            const int32_t i0 = dp4a_ss(vlo0, xl0.x(), dp4a_ss(vlo1, xl0.y(), 0));
            const int32_t i1 = dp4a_ss(vhi0, xh0.x(), dp4a_ss(vhi1, xh0.y(), 0));
            const int32_t j0 = dp4a_ss(vlo0, xl1.x(), dp4a_ss(vlo1, xl1.y(), 0));
            const int32_t j1 = dp4a_ss(vhi0, xh1.x(), dp4a_ss(vhi1, xh1.y(), 0));
            a0 += (sclo * x0[jlo].d) * static_cast<float>(i0) + (schi * x0[jhi].d) * static_cast<float>(i1);
            a1 += (sclo * x1[jlo].d) * static_cast<float>(j0) + (schi * x1[jhi].d) * static_cast<float>(j1);
        });
        out[0] = a0; out[1] = a1;
    }
};

// Adapter: run a plain NT = 1 decoder twice (used with -DGEMVT2_GENERIC to A/B
// the vectorised decoders above against the naive NT = 2 path).
template <class Dec>
struct Dec2Naive {
    static constexpr int KBLK = Dec::KBLK, BLK_BYTES = Dec::BLK_BYTES, XBLK = Dec::XBLK, NLOAD = Dec::NLOAD;
    static inline void load(const uint8_t * blk, int q, uint32_t * v) { Dec::load(blk, q, v); }
    static inline void compute2(const uint32_t * v, const uint8_t * blk, int q,
                                const BlockQ8_1 * x0, const BlockQ8_1 * x1, float out[2]) {
        out[0] = Dec::compute(v, blk, q, x0);
        out[1] = Dec::compute(v, blk, q, x1);
    }
};

template <GGMLType W> struct FastDec2 { using Dec = void; };
template <> struct FastDec2<GGMLType::Q8_0> { using Dec = Dec2Q8_0; };
template <> struct FastDec2<GGMLType::Q5_K> { using Dec = Dec2Q5_K; };
template <> struct FastDec2<GGMLType::Q6_K> { using Dec = Dec2Q6_K; };
template <> struct FastDec2<GGMLType::Q4_K> { using Dec = Dec2Naive<DecQ4_K>; };
template <> struct FastDec2<GGMLType::IQ4_XS> { using Dec = Dec2Naive<DecIQ4_XS>; };
#ifdef GEMVT2_GENERIC
template <> struct FastDec2<GGMLType::Q8_0> { using Dec = Dec2Naive<DecQ8_0>; };
template <> struct FastDec2<GGMLType::Q5_K> { using Dec = Dec2Naive<DecQ5_K>; };
template <> struct FastDec2<GGMLType::Q6_K> { using Dec = Dec2Naive<DecQ6_K>; };
#endif

// ---- NT = 4 Q6_K (lm_head shared by the main model and a draft head) ----
struct Dec4Q6_K {
    static constexpr int KBLK = 256, BLK_BYTES = 212, XBLK = 8, NLOAD = 17;
    static inline void load(const uint8_t * blk, int q, uint32_t * v) { Dec2Q6_K::load(blk, q, v); }
    static inline void compute4(const uint32_t * v, const uint8_t *, int q,
                                const BlockQ8_1 * x0, const BlockQ8_1 * x1,
                                const BlockQ8_1 * x2, const BlockQ8_1 * x3, float out[4]) {
        const float d = load_f16(v[16], 0);
        float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
        static_for<4>([&](auto ac) {
            constexpr int a = decltype(ac)::value;
            constexpr int h = a & 1;
            const uint32_t ql0 = v[2 * a], ql1 = v[2 * a + 1];
            const uint32_t qh0 = v[8 + 2 * (a >> 1)], qh1 = v[9 + 2 * (a >> 1)];
            const uint32_t mlo = h ? 0x0C0C0C0Cu : 0x03030303u;
            const int32_t vlo0 = byte_sub_4((ql0 & 0x0F0F0F0Fu) | ((qh0 & mlo) << (h ? 2 : 4)), 0x20202020u);
            const int32_t vlo1 = byte_sub_4((ql1 & 0x0F0F0F0Fu) | ((qh1 & mlo) << (h ? 2 : 4)), 0x20202020u);
            const int32_t vhi0 = byte_sub_4(((ql0 >> 4) & 0x0F0F0F0Fu) | ((qh0 >> (h ? 2 : 0)) & 0x30303030u), 0x20202020u);
            const int32_t vhi1 = byte_sub_4(((ql1 >> 4) & 0x0F0F0F0Fu) | ((qh1 >> (h ? 2 : 0)) & 0x30303030u), 0x20202020u);
            constexpr int jlo = 4 * (a >> 1) + h, jhi = jlo + 2;
            const int j = 2 * a + (q >> 1);
            const int slo = (j & 4) ? j + 4 : j, shi = slo + 4;
            const float sclo = d * static_cast<float>(sc_i8(v[12 + (slo >> 2)], slo & 3));
            const float schi = d * static_cast<float>(sc_i8(v[12 + (shi >> 2)], shi & 3));
            const sycl::uint2 xl0 = *reinterpret_cast<const sycl::uint2 *>(&x0[jlo].qs[2 * q]);
            const sycl::uint2 xh0 = *reinterpret_cast<const sycl::uint2 *>(&x0[jhi].qs[2 * q]);
            const sycl::uint2 xl1 = *reinterpret_cast<const sycl::uint2 *>(&x1[jlo].qs[2 * q]);
            const sycl::uint2 xh1 = *reinterpret_cast<const sycl::uint2 *>(&x1[jhi].qs[2 * q]);
            const sycl::uint2 xl2 = *reinterpret_cast<const sycl::uint2 *>(&x2[jlo].qs[2 * q]);
            const sycl::uint2 xh2 = *reinterpret_cast<const sycl::uint2 *>(&x2[jhi].qs[2 * q]);
            const sycl::uint2 xl3 = *reinterpret_cast<const sycl::uint2 *>(&x3[jlo].qs[2 * q]);
            const sycl::uint2 xh3 = *reinterpret_cast<const sycl::uint2 *>(&x3[jhi].qs[2 * q]);
            a0 += (sclo * x0[jlo].d) * static_cast<float>(dp4a_ss(vlo0, xl0.x(), dp4a_ss(vlo1, xl0.y(), 0)))
                + (schi * x0[jhi].d) * static_cast<float>(dp4a_ss(vhi0, xh0.x(), dp4a_ss(vhi1, xh0.y(), 0)));
            a1 += (sclo * x1[jlo].d) * static_cast<float>(dp4a_ss(vlo0, xl1.x(), dp4a_ss(vlo1, xl1.y(), 0)))
                + (schi * x1[jhi].d) * static_cast<float>(dp4a_ss(vhi0, xh1.x(), dp4a_ss(vhi1, xh1.y(), 0)));
            a2 += (sclo * x2[jlo].d) * static_cast<float>(dp4a_ss(vlo0, xl2.x(), dp4a_ss(vlo1, xl2.y(), 0)))
                + (schi * x2[jhi].d) * static_cast<float>(dp4a_ss(vhi0, xh2.x(), dp4a_ss(vhi1, xh2.y(), 0)));
            a3 += (sclo * x3[jlo].d) * static_cast<float>(dp4a_ss(vlo0, xl3.x(), dp4a_ss(vlo1, xl3.y(), 0)))
                + (schi * x3[jhi].d) * static_cast<float>(dp4a_ss(vhi0, xh3.x(), dp4a_ss(vhi1, xh3.y(), 0)));
        });
        out[0] = a0; out[1] = a1; out[2] = a2; out[3] = a3;
    }
};

// NT = 4 driver (same tiling as GemvT2, four accumulators, one SLM barrier).
template <class Dec, int K, int GS, int WG = 128>
struct GemvT4 {
    static constexpr int KBLK = Dec::KBLK;
    static constexpr int NB   = K / KBLK;
    static constexpr int BLK  = 4 * GS;
    static_assert((NB % BLK == 0) || (BLK % NB == 0), "thread blocks must tile the row");
    static constexpr int TPR  = (NB % BLK == 0) ? NB / BLK : 1;
    static constexpr int RPT  = (NB % BLK == 0) ? 1 : BLK / NB;
    static constexpr int SGW  = TPR * SGL;
    static constexpr int RWG  = WG / SGW;
    static constexpr int SLMSZ = (TPR > 1) ? RWG * TPR : 1;
    static constexpr int XT   = K / 32;

    template <class Item>
    static inline void body(const Item & it, int wg, const uint8_t * w,
                            const BlockQ8_1 * xq, float * y, int32_t n_out, float * slm) {
        constexpr size_t RB = (size_t)NB * Dec::BLK_BYTES;
        const int lz = (int)it.get_local_id(0);
        const int lid = lz & 15, sg_in_wg = lz >> 4;
        const int local_r = sg_in_wg / TPR;
        const int tpr = sg_in_wg % TPR;
        const int row0 = wg * RWG + local_r;
        const int rowc = (row0 < n_out) ? row0 : (n_out - 1);
        const int m = lid >> 2, q = lid & 3;
        auto sgr = it.get_sub_group();

        const uint8_t * bp[GS];
        int bi[GS];
        static_for<GS>([&](auto sc) {
            constexpr int s = decltype(sc)::value;
            const int idx = 4 * s + m;
            int row, b;
            if constexpr (TPR > 1) { row = rowc; b = tpr * BLK + idx; }
            else { row = rowc + idx / NB; b = idx % NB; if (row > n_out - 1) row = n_out - 1; }
            bi[s] = b;
            bp[s] = w + (size_t)row * RB + (size_t)b * Dec::BLK_BYTES;
        });

        uint32_t v[GS][Dec::NLOAD];
        static_for<GS>([&](auto chunk) {
            constexpr int index = decltype(chunk)::value;
            if constexpr (std::is_same_v<Dec, GdnPackedQ5>) {
                static_assert(NB == GdnPackedQ5::blocks && RPT == 1);
                Dec::load_row(w + rowc * RB, bi[index], q, v[index]);
            } else {
                Dec::load(bp[index], q, v[index]);
            }
        });

        float acc[GS][4];
        static_for<GS>([&](auto sc) {
            constexpr int s = decltype(sc)::value;
            const BlockQ8_1 * xb = xq + (size_t)bi[s] * Dec::XBLK;
            if constexpr (std::is_same_v<Dec, Dec4Q6_K>) {
                Dec::compute4(v[s], bp[s], q, xb, xb + XT, xb + 2 * XT, xb + 3 * XT, acc[s]);
            } else {
                Dec::compute2(v[s], bp[s], q, xb, xb + XT, acc[s]);
                Dec::compute2(v[s], bp[s], q, xb + 2 * XT, xb + 3 * XT, acc[s] + 2);
            }
        });

        static_for<4>([&](auto tc) {
            constexpr int t = decltype(tc)::value;
            static_for<GS>([&](auto sc) {
                constexpr int s = decltype(sc)::value;
                float a = acc[s][t] + sycl::select_from_group(sgr, acc[s][t], lid ^ 1);
                a += sycl::select_from_group(sgr, a, lid ^ 2);
                acc[s][t] = a;
            });
        });

        float tot[4][RPT];
        static_for<4>([&](auto tc) {
            constexpr int t = decltype(tc)::value;
            static_for<RPT>([&](auto rc) {
                constexpr int r = decltype(rc)::value;
                float part = 0.0f;
                static_for<GS>([&](auto sc) {
                    constexpr int s = decltype(sc)::value;
                    if constexpr (TPR > 1) { if (q == 0) part += acc[s][t]; }
                    else { if (q == 0 && ((4 * s + m) / NB == r)) part += acc[s][t]; }
                });
                tot[t][r] = sycl::reduce_over_group(sgr, part, sycl::plus<float>());
            });
        });

        if constexpr (TPR > 1) {
            if (lid == 0) {
                static_for<4>([&](auto tc) {
                    constexpr int t = decltype(tc)::value;
                    slm[(local_r * TPR + tpr) * 4 + t] = tot[t][0];
                });
            }
            sycl::group_barrier(it.get_group());
            if (tpr == 0 && lid == 0 && row0 < n_out) {
                float s[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                for (int u = 0; u < TPR; ++u)
                    static_for<4>([&](auto tc) { constexpr int t = decltype(tc)::value; s[t] += slm[(local_r * TPR + u) * 4 + t]; });
                static_for<4>([&](auto tc) { constexpr int t = decltype(tc)::value; y[(size_t)t * n_out + row0] = s[t]; });
            }
        } else {
            static_for<4>([&](auto tc) {
                constexpr int t = decltype(tc)::value;
                static_for<RPT>([&](auto rc) {
                    constexpr int r = decltype(rc)::value;
                    const int row = row0 + r;
                    if (lid == 0 && row < n_out) y[(size_t)t * n_out + row] = tot[t][r];
                });
            });
        }
    }
};

template <class Dec, int K, int GS, int WG = 128>
inline void launch_gemv_t4(sycl::queue & q, const uint8_t * w, int32_t n_out,
                           const BlockQ8_1 * xq, float * y) {
    using Krn = GemvT4<Dec, K, GS, WG>;
    const size_t n_wg = ((size_t)n_out + Krn::RWG - 1) / Krn::RWG;
    q.submit([&](sycl::handler & h) {
        sycl::local_accessor<float, 1> slm(sycl::range<1>(Krn::SLMSZ * 4), h);
        h.parallel_for(sycl::nd_range<1>(n_wg * WG, WG),
            [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(SGL)]] {
                Krn::body(it, (int)it.get_group(0), w, xq, y, n_out,
                          slm.template get_multi_ptr<sycl::access::decorated::no>().get());
            });
    });
}

// y[t * n_out + r] for t in {0,1,2,3}; x_q8 token-major.  Only Q6_K (the
// lm_head) is implemented; everything else falls back to the engine batch
// kernel with n_tokens = 4.
template <GGMLType W>
inline void launch_matmul_q8_1_t4_fast(sycl::queue & q, const uint8_t * w, int32_t n_in, int32_t n_out,
                                       const BlockQ8_1 * x_q8, float * y) {
    if constexpr (W == GGMLType::Q6_K) {
        if (n_in == 2048) {
            launch_gemv_t4<Dec4Q6_K, 2048, GEMVT2_GS_Q6_K_2048, GEMVT2_WG>(q, w, n_out, x_q8, y);
            return;
        }
    }
    gpu::launch_matmul_q8_1_batch<W>(q, w, n_in, n_out, reinterpret_cast<const gpu::BlockQ8_1 *>(x_q8),
                                     y, n_out, 4);
}

// ============================================================ NT=2 GEMV =====
// Same tiling rules as GemvT1:
//   NB % BLK == 0 : TPR = NB/BLK sub-groups cooperate on one row (SLM reduce)
//   BLK % NB == 0 : RPT = BLK/NB rows per sub-group, no SLM
template <class Dec, int K, int GS, int WG = 128>
struct GemvT2 {
    static constexpr int KBLK = Dec::KBLK;
    static constexpr int NB   = K / KBLK;                 // quant blocks per row
    static constexpr int BLK  = 4 * GS;                   // blocks per thread
    static_assert((NB % BLK == 0) || (BLK % NB == 0), "thread blocks must tile the row");
    static constexpr int TPR  = (NB % BLK == 0) ? NB / BLK : 1;
    static constexpr int RPT  = (NB % BLK == 0) ? 1 : BLK / NB;
    static constexpr int SGW  = TPR * SGL;
    static constexpr int RWG  = WG / SGW;                 // rows per work-group
    static_assert(RWG >= 1 && WG % SGW == 0, "WG must be a multiple of TPR*16");
    static constexpr int SLMSZ = (TPR > 1) ? RWG * TPR : 1;
    static constexpr int XT   = K / 32;                   // BlockQ8_1 blocks per token

    // `wg` is the work-group index *within this kernel's own row space* (the
    // fused qkvz+ba kernel passes a shifted value); `slm` must hold SLMSZ*2
    // floats.
    template <class Item>
    static inline void body(const Item & it, int wg, const uint8_t * w,
                            const BlockQ8_1 * xq, float * y, int32_t n_out, float * slm) {
        constexpr size_t RB = (size_t)NB * Dec::BLK_BYTES;
        const int lz = (int)it.get_local_id(0);
        const int lid = lz & 15, sg_in_wg = lz >> 4;
        const int local_r = sg_in_wg / TPR;
        const int tpr = sg_in_wg % TPR;
        const int row0 = wg * RWG + local_r;
        const int rowc = (row0 < n_out) ? row0 : (n_out - 1);
        const int m = lid >> 2, q = lid & 3;
        auto sgr = it.get_sub_group();

        const uint8_t * bp[GS];
        int bi[GS];
        static_for<GS>([&](auto sc) {
            constexpr int s = decltype(sc)::value;
            const int idx = 4 * s + m;
            int row, b;
            if constexpr (TPR > 1) { row = rowc; b = tpr * BLK + idx; }
            else { row = rowc + idx / NB; b = idx % NB; if (row > n_out - 1) row = n_out - 1; }
            bi[s] = b;
            bp[s] = w + (size_t)row * RB + (size_t)b * Dec::BLK_BYTES;
        });

        // ---- every weight load first (bytes in flight) ----
        uint32_t v[GS][Dec::NLOAD];
        static_for<GS>([&](auto sc) {
            constexpr int slot = decltype(sc)::value;
            if constexpr (std::is_same_v<Dec, GdnPackedQ5>) {
                static_assert(NB == GdnPackedQ5::blocks && RPT == 1);
                Dec::load_row(w + static_cast<size_t>(rowc) * RB, bi[slot], q, v[slot]);
            } else {
                Dec::load(bp[slot], q, v[slot]);
            }
        });

        // ---- then both tokens off the same registers ----
        float acc[GS][2];
        static_for<GS>([&](auto sc) {
            constexpr int s = decltype(sc)::value;
            const BlockQ8_1 * xb = xq + (size_t)bi[s] * Dec::XBLK;
            Dec::compute2(v[s], bp[s], q, xb, xb + XT, acc[s]);
        });

        // ---- sum the four lanes of each block (same order as GemvT1) ----
        static_for<2>([&](auto tc) {
            constexpr int t = decltype(tc)::value;
            static_for<GS>([&](auto sc) {
                constexpr int s = decltype(sc)::value;
                float a = acc[s][t] + sycl::select_from_group(sgr, acc[s][t], lid ^ 1);
                a += sycl::select_from_group(sgr, a, lid ^ 2);
                acc[s][t] = a;
            });
        });

        float tot[2][RPT];
        static_for<2>([&](auto tc) {
            constexpr int t = decltype(tc)::value;
            static_for<RPT>([&](auto rc) {
                constexpr int r = decltype(rc)::value;
                float part = 0.0f;
                static_for<GS>([&](auto sc) {
                    constexpr int s = decltype(sc)::value;
                    if constexpr (TPR > 1) { if (q == 0) part += acc[s][t]; }
                    else { if (q == 0 && ((4 * s + m) / NB == r)) part += acc[s][t]; }
                });
                tot[t][r] = sycl::reduce_over_group(sgr, part, sycl::plus<float>());
            });
        });

        if constexpr (TPR > 1) {
            // one barrier for both tokens (two SLM slots per sub-group)
            if (lid == 0) {
                slm[(local_r * TPR + tpr) * 2 + 0] = tot[0][0];
                slm[(local_r * TPR + tpr) * 2 + 1] = tot[1][0];
            }
            sycl::group_barrier(it.get_group());
            if (tpr == 0 && lid == 0 && row0 < n_out) {
                float s0 = 0.0f, s1 = 0.0f;
                for (int u = 0; u < TPR; ++u) {
                    s0 += slm[(local_r * TPR + u) * 2 + 0];
                    s1 += slm[(local_r * TPR + u) * 2 + 1];
                }
                y[row0] = s0;
                y[(size_t)n_out + row0] = s1;
            }
        } else {
            static_for<2>([&](auto tc) {
                constexpr int t = decltype(tc)::value;
                static_for<RPT>([&](auto rc) {
                    constexpr int r = decltype(rc)::value;
                    const int row = row0 + r;
                    if (lid == 0 && row < n_out) y[(size_t)t * n_out + row] = tot[t][r];
                });
            });
        }
    }
};

template <class Dec, int K, int GS, int WG = 128>
inline void launch_gemv_t2(sycl::queue & q, const uint8_t * w, int32_t n_out,
                           const BlockQ8_1 * xq, float * y) {
    using Krn = GemvT2<Dec, K, GS, WG>;
    const size_t n_wg = ((size_t)n_out + Krn::RWG - 1) / Krn::RWG;
    q.submit([&](sycl::handler & h) {
        sycl::local_accessor<float, 1> slm(sycl::range<1>(Krn::SLMSZ * 2), h);
        h.parallel_for(sycl::nd_range<1>(n_wg * WG, WG),
            [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(SGL)]] {
                Krn::body(it, (int)it.get_group(0), w, xq, y, n_out,
                          slm.template get_multi_ptr<sycl::access::decorated::no>().get());
            });
    });
}

// ===================================================== fused qkvz + ba ======
// Q5_K D_MODEL -> SSM_QKV_GATE_ROWS and Q8_0 D_MODEL -> 2*SSM_DT_RANK share
// the same x, so one launch covers both (saves a ~4 us launch floor).
template<bool Packed = false, int Tokens = 2>
inline void launch_gdn_qkvz_ba_q8_t2_fast(sycl::queue & q, const uint8_t * qkvz_w, const uint8_t * ba_w,
                                          const BlockQ8_1 * x_q8,
                                          float * qkvz_out, float * ba_out) {
    static_assert(Tokens == 2 || Tokens == 4);
    constexpr int WG = 64;
    using Decoder = std::conditional_t<Packed, GdnPackedQ5, typename FastDec2<GGMLType::Q5_K>::Dec>;
    using BetaDecoder = typename FastDec2<GGMLType::Q8_0>::Dec;
    using KQ = std::conditional_t<Tokens == 4, GemvT4<Decoder, D_MODEL, GEMVT2_GS_Q5_K_2048, WG>,
                                  GemvT2<Decoder, D_MODEL, GEMVT2_GS_Q5_K_2048, WG>>;
    using KB = std::conditional_t<Tokens == 4, GemvT4<BetaDecoder, D_MODEL, GEMVT2_BA_GS, WG>,
                                  GemvT2<BetaDecoder, D_MODEL, GEMVT2_BA_GS, WG>>;
    constexpr int QKV_WGS = (SSM_QKV_GATE_ROWS + KQ::RWG - 1) / KQ::RWG;
    constexpr int BA_WGS  = (2 * SSM_DT_RANK + KB::RWG - 1) / KB::RWG;
    constexpr int SLMSZ   = (KB::SLMSZ > KQ::SLMSZ ? KB::SLMSZ : KQ::SLMSZ) * Tokens;
    q.submit([&](sycl::handler & h) {
        sycl::local_accessor<float, 1> slm(sycl::range<1>(SLMSZ), h);
        h.parallel_for(sycl::nd_range<1>((size_t)(QKV_WGS + BA_WGS) * WG, WG),
            [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(SGL)]] {
                const int wg = (int)it.get_group(0);
                float * s = slm.template get_multi_ptr<sycl::access::decorated::no>().get();
                if (wg < QKV_WGS) {
                    KQ::body(it, wg, qkvz_w, x_q8, qkvz_out, SSM_QKV_GATE_ROWS, s);
                } else {
                    KB::body(it, wg - QKV_WGS, ba_w, x_q8, ba_out, 2 * SSM_DT_RANK, s);
                }
            });
    });
}

// ============================================================ drop-in API ===
template <GGMLType W>
inline void launch_matmul_q8_1_t2_fast(sycl::queue & q, const uint8_t * w, int32_t n_in, int32_t n_out,
                                       const BlockQ8_1 * x_q8, float * y) {
    using Dec = typename FastDec2<W>::Dec;
    if constexpr (std::is_void_v<Dec>) {
        gpu::launch_matmul_q8_1_batch<W>(q, w, n_in, n_out, reinterpret_cast<const gpu::BlockQ8_1 *>(x_q8),
                                         y, n_out, 2);
        return;
    }
    if constexpr (W == GGMLType::Q8_0) {
        switch (n_in) {
            case 2048: launch_gemv_t2<Dec, 2048, GEMVT2_GS_Q8_0_2048, GEMVT2_WG>(q, w, n_out, x_q8, y); return;
            case 4096: launch_gemv_t2<Dec, 4096, GEMVT2_GS_Q8_0_4096, GEMVT2_WG>(q, w, n_out, x_q8, y); return;
            default: break;
        }
    } else if constexpr (W == GGMLType::Q6_K) {
        switch (n_in) {
            case 2048: launch_gemv_t2<Dec, 2048, GEMVT2_GS_Q6_K_2048, GEMVT2_WG>(q, w, n_out, x_q8, y); return;
            default: break;
        }
    } else if constexpr (W == GGMLType::Q5_K) {
        switch (n_in) {
            case 2048: launch_gemv_t2<Dec, 2048, GEMVT2_GS_Q5_K_2048, GEMVT2_WG>(q, w, n_out, x_q8, y); return;
            default: break;
        }
    }
    gpu::launch_matmul_q8_1_batch<W>(q, w, n_in, n_out, reinterpret_cast<const gpu::BlockQ8_1 *>(x_q8),
                                     y, n_out, 2);
}

// ================================================================== BF16 ====
// y[t*n_out + r] = dot(BF16 row r, x row t).  Element order per lane and the
// fma nesting are identical to gpu::row_dot_quant_sg16<BF16, TM>, so the result
// is bit-exact with gpu::launch_matmul(..., n_tokens = 2); only the loads are
// issued in groups of UNROLL instead of one dependent load at a time.
inline void launch_matmul_bf16_t2_fast(sycl::queue & q, const uint8_t * w, int32_t n_in, int32_t n_out,
                                       const float * x /*2 rows, stride n_in*/,
                                       float * y /*2 rows, stride n_out*/,
                                       const uint8_t * extra_w = nullptr, int32_t extra_rows = 0, float * extra_y = nullptr) {
    constexpr int WG = GEMVT2_WG;
    constexpr int U  = GEMVT2_BF16_UNROLL;
    constexpr int RWG = WG / SGL;
    const int32_t n4 = n_in / 4;
    const size_t n_wg = ((size_t)n_out + extra_rows + RWG - 1) / RWG;
    const float * x0 = x;
    const float * x1 = x + n_in;
    q.parallel_for(sycl::nd_range<1>(n_wg * WG, WG),
        [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(SGL)]] {
            auto sg = it.get_sub_group();
            const int sg_in_wg = (int)it.get_local_id(0) >> 4;
            const int lid = (int)sg.get_local_id()[0];
            const int global_row = (int)it.get_group(0) * RWG + sg_in_wg;
            if (global_row >= n_out + extra_rows) return;
            const bool extra = global_row >= n_out;
            const int row = extra ? global_row - n_out : global_row;
            const sycl::uint2 * wb = reinterpret_cast<const sycl::uint2 *>(
                (extra ? extra_w : w) + (size_t)row * (size_t)n_in * 2);
            float a0 = 0.0f, a1 = 0.0f;
            int v = lid;
            for (; v + SGL * (U - 1) < n4; v += SGL * U) {
                sycl::uint2 bw[U];
#pragma unroll
                for (int k = 0; k < U; ++k) bw[k] = wb[v + SGL * k];
#pragma unroll
                for (int k = 0; k < U; ++k) {
                    const int k0 = (v + SGL * k) * 4;
                    const float w0 = sycl::bit_cast<float>((bw[k].x() & 0xFFFFu) << 16);
                    const float w1 = sycl::bit_cast<float>(bw[k].x() & 0xFFFF0000u);
                    const float w2 = sycl::bit_cast<float>((bw[k].y() & 0xFFFFu) << 16);
                    const float w3 = sycl::bit_cast<float>(bw[k].y() & 0xFFFF0000u);
                    const sycl::float4 xa = *reinterpret_cast<const sycl::float4 *>(x0 + k0);
                    const sycl::float4 xb = *reinterpret_cast<const sycl::float4 *>(x1 + k0);
                    a0 = sycl::fma(w0, xa.x(), sycl::fma(w1, xa.y(), sycl::fma(w2, xa.z(), sycl::fma(w3, xa.w(), a0))));
                    a1 = sycl::fma(w0, xb.x(), sycl::fma(w1, xb.y(), sycl::fma(w2, xb.z(), sycl::fma(w3, xb.w(), a1))));
                }
            }
            for (; v < n4; v += SGL) {
                const sycl::uint2 bw = wb[v];
                const int k0 = v * 4;
                const float w0 = sycl::bit_cast<float>((bw.x() & 0xFFFFu) << 16);
                const float w1 = sycl::bit_cast<float>(bw.x() & 0xFFFF0000u);
                const float w2 = sycl::bit_cast<float>((bw.y() & 0xFFFFu) << 16);
                const float w3 = sycl::bit_cast<float>(bw.y() & 0xFFFF0000u);
                const sycl::float4 xa = *reinterpret_cast<const sycl::float4 *>(x0 + k0);
                const sycl::float4 xb = *reinterpret_cast<const sycl::float4 *>(x1 + k0);
                a0 = sycl::fma(w0, xa.x(), sycl::fma(w1, xa.y(), sycl::fma(w2, xa.z(), sycl::fma(w3, xa.w(), a0))));
                a1 = sycl::fma(w0, xb.x(), sycl::fma(w1, xb.y(), sycl::fma(w2, xb.z(), sycl::fma(w3, xb.w(), a1))));
            }
            const float s0 = sycl::reduce_over_group(sg, a0, sycl::plus<float>());
            const float s1 = sycl::reduce_over_group(sg, a1, sycl::plus<float>());
            if (lid == 0) {
                float * dst = extra ? extra_y : y;
                dst[row] = s0;
                dst[(extra ? extra_rows : n_out) + row] = s1;
            }
        });
}

} }   // namespace qwen4::gpu::fast
