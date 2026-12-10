// ============================================================================
// qsa_verify_t2.hpp -- two-token (NT = 2) sparse-attention of the MTP verification
// step, on the GPU. namespace qwen4::gpu.
//
// A verification step attends two query rows: token 0 at position p over the keys
// 0..p, token 1 at position p+1 over the keys 0..p+1. Both rows read the same K/V
// of the device stage (d_qsa_k_stage / d_qsa_v_stage), so the two tokens are served
// by ONE split-KV kernel that loads every K/V tile once and evaluates both query
// rows against it. The only asymmetry is the mask: key p+1 must not contribute to
// token 0.
//
// This is the NT = 2 sibling of launch_qsa_decode_attn_split_t1 /
// launch_qsa_decode_attn_merge_t1 (gpu_kernels.hpp); the single-token kernels are
// untouched. Every per-step value (the position) comes from device memory, so the
// kernels can be recorded once into a command graph.
// ============================================================================
#pragma once
#include "gpu_kernels.hpp"
#include "qwen4_config.hpp"

#include <sycl/sycl.hpp>
#include <cstdint>

namespace qwen4 { namespace gpu {

// Rows of the partial buffers per token: [N_KV_HEADS * QSA_DECODE_SPLITS * GQA_GROUP].
// The verify partials are the decode partials of token 0 followed by those of token 1.
inline constexpr int QSA_VERIFY_T2_ROWS = N_KV_HEADS * QSA_DECODE_SPLITS * GQA_GROUP;

// Copies the fp16 K/V of BOTH verification tokens out of the two packages
// launch_qsa_prep_pack_t1 filled: row d_v_pos[t] of the device KV stage and the two rows of
// the per-layer step buffer (which goes back to the host). One work-group per token, so both
// rows cost one graph node instead of two. pos_dev holds [p, p+1].
inline void launch_qsa_kv_fanout_t2(
        sycl::queue & q,
        const uint16_t * k_src0,   // one row of N_KV_HEADS * HEAD_DIM halves per token
        const uint16_t * v_src0,
        const uint16_t * k_src1,
        const uint16_t * v_src1,
        uint16_t * k_stage,
        uint16_t * v_stage,
        uint16_t * k_step,         // [2][2][N_KV_HEADS * HEAD_DIM]: token, then K row / V row
        uint16_t * v_step,
        const int32_t * pos_dev,
        int32_t stage_rows = 0x7fffffff,
        const uint16_t * const * k_pages = nullptr,
        const uint16_t * const * v_pages = nullptr,
        const int32_t * vram_rows_dev = nullptr,
        bool i8_pages = false,
        bool v4_pages = false) {
    constexpr int ROW = N_KV_HEADS * HEAD_DIM; // 512 halves = 1024 B
    constexpr int I8_HEAD_BYTES = HEAD_DIM + (HEAD_DIM / 32) * 2;       // 272 B
    constexpr int I8_ROW_BYTES  = N_KV_HEADS * I8_HEAD_BYTES;           // 544 B
    constexpr int V4_HEAD_BYTES = (HEAD_DIM / 2) + (HEAD_DIM / 32) * 2; // 144 B
    constexpr int V4_ROW_BYTES  = N_KV_HEADS * V4_HEAD_BYTES;           // 288 B
    q.parallel_for(
        sycl::nd_range<1>(2 * WG_SIZE, WG_SIZE),
        [=](sycl::nd_item<1> item) [[sycl::reqd_sub_group_size(SG_SIZE)]] {
            auto sg = item.get_sub_group();
            const int32_t t   = static_cast<int32_t>(item.get_group(0));
            const int32_t pos = pos_dev[t];
            const int tid = static_cast<int>(item.get_local_id(0));
            const bool write_stage = (k_stage != nullptr) && (pos < stage_rows);
            const size_t base  = static_cast<size_t>(pos) * ROW;
            const size_t sbase = static_cast<size_t>(t) * 2 * ROW;
            const uint16_t * ks = (t == 0) ? k_src0 : k_src1;
            const uint16_t * vs = (t == 0) ? v_src0 : v_src1;
            for (int i = tid * 8; i < ROW; i += WG_SIZE * 8) {
                const sycl::uint4 kv = reinterpret_cast<const sycl::uint4 *>(ks)[i / 8];
                const sycl::uint4 vv = reinterpret_cast<const sycl::uint4 *>(vs)[i / 8];
                if (write_stage) {
                    reinterpret_cast<sycl::uint4 *>(k_stage + base)[i / 8] = kv;
                    reinterpret_cast<sycl::uint4 *>(v_stage + base)[i / 8] = vv;
                }
                if (k_step) reinterpret_cast<sycl::uint4 *>(k_step + sbase)[i / 8] = kv;
                if (v_step) reinterpret_cast<sycl::uint4 *>(v_step + sbase)[i / 8] = vv;
            }
            if (!write_stage && k_pages && v_pages && vram_rows_dev && pos < *vram_rows_dev) {
                const int32_t pg  = pos / KV_PAGE_TOKENS;
                const int32_t off = pos % KV_PAGE_TOKENS;
                uint8_t * kp = reinterpret_cast<uint8_t *>(const_cast<uint16_t *>(k_pages[pg]));
                uint8_t * vp = reinterpret_cast<uint8_t *>(const_cast<uint16_t *>(v_pages[pg]));
                if (kp && vp) {
                    if (i8_pages) {
                        // WG_SIZE = 128 = 8 subgroups = HEAD_DIM/32 groups; loop over N_KV_HEADS.
                        const int g   = tid / SG_SIZE; // 0..7
                        const int lid = static_cast<int>(sg.get_local_id()[0]); // 0..15
                        auto quant_one = [&](const uint16_t * src_row, uint8_t * page_base, int h) {
                            const uint16_t * sh = src_row + h * HEAD_DIM + g * 32;
                            const float v0 = static_cast<float>(sycl::bit_cast<sycl::half>(sh[lid]));
                            const float v1 = static_cast<float>(sycl::bit_cast<sycl::half>(sh[lid + 16]));
                            const float amax = sycl::reduce_over_group(
                                sg, sycl::fmax(sycl::fabs(v0), sycl::fabs(v1)), sycl::maximum<float>());
                            const float sc  = amax > 0.0f ? (amax / 127.0f) : 0.0f;
                            const float inv = sc > 0.0f ? (127.0f / amax) : 0.0f;
                            uint8_t * dh = page_base + static_cast<size_t>(off) * I8_ROW_BYTES + h * I8_HEAD_BYTES;
                            int8_t * dq = reinterpret_cast<int8_t *>(dh) + g * 32;
                            const int q0 = sycl::clamp(static_cast<int>(sycl::rint(v0 * inv)), -127, 127);
                            const int q1 = sycl::clamp(static_cast<int>(sycl::rint(v1 * inv)), -127, 127);
                            dq[lid]      = static_cast<int8_t>(q0);
                            dq[lid + 16] = static_cast<int8_t>(q1);
                            if (lid == 0) {
                                reinterpret_cast<uint16_t *>(dh + HEAD_DIM)[g] =
                                    sycl::bit_cast<uint16_t>(static_cast<sycl::half>(sc));
                            }
                        };
                        auto quant_v4 = [&](const uint16_t * src_row, uint8_t * page_base, int h) {
                            const uint16_t * sh = src_row + h * HEAD_DIM + g * 32;
                            const float v0 = static_cast<float>(sycl::bit_cast<sycl::half>(sh[lid * 2 + 0]));
                            const float v1 = static_cast<float>(sycl::bit_cast<sycl::half>(sh[lid * 2 + 1]));
                            const float amax = sycl::reduce_over_group(
                                sg, sycl::fmax(sycl::fabs(v0), sycl::fabs(v1)), sycl::maximum<float>());
                            const float sc  = amax > 0.0f ? (amax / 7.0f) : 0.0f;
                            const float inv = sc > 0.0f ? (7.0f / amax) : 0.0f;
                            uint8_t * dh = page_base + static_cast<size_t>(off) * V4_ROW_BYTES + h * V4_HEAD_BYTES;
                            const int q0 = sycl::clamp(static_cast<int>(sycl::rint(v0 * inv)), -7, 7) + 8;
                            const int q1 = sycl::clamp(static_cast<int>(sycl::rint(v1 * inv)), -7, 7) + 8;
                            dh[g * 16 + lid] = static_cast<uint8_t>((q0 & 0x0Fu) | ((q1 & 0x0Fu) << 4));
                            if (lid == 0) {
                                reinterpret_cast<uint16_t *>(dh + (HEAD_DIM / 2))[g] =
                                    sycl::bit_cast<uint16_t>(static_cast<sycl::half>(sc));
                            }
                        };
                        for (int h = 0; h < N_KV_HEADS; ++h) {
                            quant_one(ks, kp, h);
                            if (v4_pages) quant_v4(vs, vp, h);
                            else quant_one(vs, vp, h);
                        }
                    } else {
                        uint16_t * kd = reinterpret_cast<uint16_t *>(kp) + static_cast<size_t>(off) * ROW;
                        uint16_t * vd = reinterpret_cast<uint16_t *>(vp) + static_cast<size_t>(off) * ROW;
                        for (int i = tid * 8; i < ROW; i += WG_SIZE * 8) {
                            reinterpret_cast<sycl::uint4 *>(kd)[i / 8] = reinterpret_cast<const sycl::uint4 *>(ks)[i / 8];
                            reinterpret_cast<sycl::uint4 *>(vd)[i / 8] = reinterpret_cast<const sycl::uint4 *>(vs)[i / 8];
                        }
                    }
                }
            }
        });
}

// Split-KV dense GQA attention of the two verification rows.
//   q0_in / q1_in : the prepared (normed + roped) query rows, [N_Q_HEADS][HEAD_DIM]
//   k_fp16_all / v_fp16_all : the per-layer stage, [row][N_KV_HEADS][HEAD_DIM] fp16
//   part_o / part_ml : [2][QSA_VERIFY_T2_ROWS][HEAD_DIM] and [2][...][2] = (max, sum)
//   pos_dev[0] is the position p of token 0; token 1 sits at p+1 (its own row is
//   written into the stage by the caller before this kernel runs).
//
// Layout: one work-group of QSA_T2_WG = 2 * GQA_GROUP sub-groups per (kv head, split).
// Sub-group s handles query row (token s / GQA_GROUP, head s % GQA_GROUP) of that kv head,
// so the 16 query rows of the two tokens share every K/V tile load and each thread keeps
// only the registers of ONE row (the two-rows-per-thread variant spilled 78 registers).
inline constexpr int QSA_T2_WG = 2 * GQA_GROUP * SG_SIZE; // 256

inline void launch_qsa_verify_attn_split_t2(
        sycl::queue & q,
        const float * q0_in,
        const float * q1_in,
        const uint16_t * k_fp16_all,
        const uint16_t * v_fp16_all,
        float * part_o,
        float * part_ml,
        int32_t pos_scalar,
        const int32_t * pos_dev = nullptr) {
    constexpr int KV_TILE = 16;
    constexpr int ROWS_PER_PASS = QSA_T2_WG / 32; // 8 rows of 256 halves per cooperative load
    const float kq_scale = 1.0f / sycl::sqrt(static_cast<float>(HEAD_DIM));

    q.submit([&](sycl::handler & h) {
        sycl::local_accessor<sycl::half, 1> slm_kv(sycl::range<1>(KV_TILE * HEAD_DIM), h);
        sycl::local_accessor<float, 1>      slm_s(sycl::range<1>(2 * GQA_GROUP * KV_TILE), h);

        h.parallel_for(
            sycl::nd_range<1>(static_cast<size_t>(N_KV_HEADS * QSA_DECODE_SPLITS) * QSA_T2_WG, QSA_T2_WG),
            [=](sycl::nd_item<1> item) [[sycl::reqd_sub_group_size(SG_SIZE)]] {
                auto sg = item.get_sub_group();
                const int32_t pos   = pos_dev ? pos_dev[0] : pos_scalar;
                const int32_t n_pos = pos + 2; // keys 0..pos+1: token 1 sees all of them
                const int32_t w     = static_cast<int32_t>(item.get_group(0));
                const int32_t kvh   = w / QSA_DECODE_SPLITS;
                const int32_t sp    = w % QSA_DECODE_SPLITS;
                const int32_t lo    = static_cast<int32_t>((static_cast<int64_t>(n_pos) * sp) / QSA_DECODE_SPLITS);
                const int32_t hi    = static_cast<int32_t>((static_cast<int64_t>(n_pos) * (sp + 1)) / QSA_DECODE_SPLITS);
                const int tid    = static_cast<int>(item.get_local_id(0));
                const int sg_id  = tid / SG_SIZE; // 0..2*GQA_GROUP-1: the query row of this sub-group
                const int32_t tok = sg_id / GQA_GROUP;
                const int32_t gh  = sg_id % GQA_GROUP;
                const int lid    = static_cast<int>(sg.get_local_id()[0]);
                const int32_t row  = tok * QSA_VERIFY_T2_ROWS + (kvh * QSA_DECODE_SPLITS + sp) * GQA_GROUP + gh;

                if (lo >= hi) {
                    // An empty split contributes nothing to the merge.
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
                float * s_ptr = slm_s_ptr + sg_id * KV_TILE;

                float q_reg[16];
                const float * q_ptr = (tok == 0 ? q0_in : q1_in)
                    + static_cast<size_t>(kvh * GQA_GROUP + gh) * HEAD_DIM;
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
                        const sycl::uint4 * src4 = reinterpret_cast<const sycl::uint4 *>(
                            k_fp16_all + (static_cast<size_t>(j0 + r) * N_KV_HEADS + kvh) * HEAD_DIM);
                        reinterpret_cast<sycl::uint4 *>(slm_kv_ptr)[r * 32 + d8] = src4[d8];
                    }
                    sycl::group_barrier(item.get_group());

                    float tile_max = -1e30f;
                    for (int k = 0; k < cnt; ++k) {
                        // Four partial sums per query row: one accumulator over 16 lanes'
                        // 16 products each would be a 16-long FMA dependency chain.
                        float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
                        const sycl::half * krow = slm_kv_ptr + k * HEAD_DIM;
                        #pragma unroll
                        for (int c = 0; c < 16; c += 4) {
                            d0 = sycl::fma(q_reg[c + 0], static_cast<float>(krow[(c + 0) * SG_SIZE + lid]), d0);
                            d1 = sycl::fma(q_reg[c + 1], static_cast<float>(krow[(c + 1) * SG_SIZE + lid]), d1);
                            d2 = sycl::fma(q_reg[c + 2], static_cast<float>(krow[(c + 2) * SG_SIZE + lid]), d2);
                            d3 = sycl::fma(q_reg[c + 3], static_cast<float>(krow[(c + 3) * SG_SIZE + lid]), d3);
                        }
                        float s = ((d0 + d1) + (d2 + d3));
                        s = sycl::reduce_over_group(sg, s, sycl::plus<float>()) * kq_scale;
                        // Key p+1 exists for token 1 only: -inf before the running max.
                        if (tok == 0 && j0 + k > pos) s = -1e30f;
                        if (lid == 0) {
                            s_ptr[k] = s;
                        }
                        if (s > tile_max) tile_max = s;
                    }

                    const float new_max = sycl::fmax(m_max, tile_max);
                    const float alpha   = (j0 > lo) ? sycl::exp(m_max - new_max) : 0.0f;
                    l_sum *= alpha;
                    #pragma unroll
                    for (int c = 0; c < 16; ++c) {
                        o_reg[c] *= alpha;
                    }
                    sycl::group_barrier(sg);
                    float p_lane = 0.0f;
                    if (lid < cnt) {
                        // A masked key keeps s == -1e30; exp() of that against a max of
                        // -1e30 would be 1, so it is zeroed explicitly.
                        const float sv = s_ptr[lid];
                        p_lane = (sv > -1e29f) ? sycl::exp(sv - new_max) : 0.0f;
                        s_ptr[lid] = p_lane;
                    }
                    l_sum += sycl::reduce_over_group(sg, p_lane, sycl::plus<float>());
                    m_max = new_max;
                    sycl::group_barrier(item.get_group());

                    for (int r = k_row; r < cnt; r += ROWS_PER_PASS) {
                        const sycl::uint4 * src4 = reinterpret_cast<const sycl::uint4 *>(
                            v_fp16_all + (static_cast<size_t>(j0 + r) * N_KV_HEADS + kvh) * HEAD_DIM);
                        reinterpret_cast<sycl::uint4 *>(slm_kv_ptr)[r * 32 + d8] = src4[d8];
                    }
                    sycl::group_barrier(item.get_group());

                    for (int k = 0; k < cnt; ++k) {
                        const float p = s_ptr[k];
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

// Log-sum-exp merge of the per-split partials of both tokens, then the gate, the
// float KQV and its q8_1 quantization. One work-group per (token, query head).
// kqv_out / kqv_q8_out are token-major: row t at t * N_Q_HEADS * HEAD_DIM and
// t * (N_Q_HEADS * HEAD_DIM / 32) blocks, i.e. exactly what
// launch_matmul_q8_1_batch / mm_t2 read.
template <int SPLITS = QSA_DECODE_SPLITS>
inline void launch_qsa_verify_attn_merge_t2(
        sycl::queue & q,
        const float * part_o,
        const float * part_ml,
        const float * gate0_in,
        const float * gate1_in,
        float * kqv_out,
        BlockQ8_1 * kqv_q8_out) {
    constexpr int THREADS = WG_SIZE;                 // 128 threads x 2 dims = HEAD_DIM
    constexpr int DIMS_PER_THREAD = HEAD_DIM / THREADS;
    constexpr int T2_ROWS = N_KV_HEADS * SPLITS * GQA_GROUP;
    q.submit([&](sycl::handler & h) {
        sycl::local_accessor<float, 1> slm_out(sycl::range<1>(HEAD_DIM + GQA_GROUP * 32), h);
        h.parallel_for(
            sycl::nd_range<1>(static_cast<size_t>(2 * N_Q_HEADS) * WG_SIZE, WG_SIZE),
            [=](sycl::nd_item<1> item) [[sycl::reqd_sub_group_size(SG_SIZE)]] {
                auto sg = item.get_sub_group();
                const int32_t w   = static_cast<int32_t>(item.get_group(0));
                const int32_t t   = w / N_Q_HEADS;
                const int32_t qh  = w % N_Q_HEADS;
                const int32_t kvh = qh / GQA_GROUP;
                const int32_t gh  = qh % GQA_GROUP;
                const int tid = static_cast<int>(item.get_local_id(0));
                const int lid = static_cast<int>(sg.get_local_id()[0]);
                auto slm = slm_out.template get_multi_ptr<sycl::access::decorated::no>().get();

                const int32_t row_base = t * T2_ROWS + gh;
                float m = -1e30f;
                for (int sp = 0; sp < SPLITS; ++sp) {
                    const int32_t row = row_base + (kvh * SPLITS + sp) * GQA_GROUP;
                    m = sycl::fmax(m, part_ml[row * 2 + 0]);
                }
                float l = 0.0f;
                float o[DIMS_PER_THREAD]{};
                for (int sp = 0; sp < SPLITS; ++sp) {
                    const int32_t row = row_base + (kvh * SPLITS + sp) * GQA_GROUP;
                    const float wgt = sycl::exp(part_ml[row * 2 + 0] - m); // 0 for an empty split
                    l = sycl::fma(part_ml[row * 2 + 1], wgt, l);
                    const float * src = part_o + static_cast<size_t>(row) * HEAD_DIM;
                    #pragma unroll
                    for (int i = 0; i < DIMS_PER_THREAD; ++i) {
                        o[i] = sycl::fma(wgt, src[tid * DIMS_PER_THREAD + i], o[i]);
                    }
                }

                const float inv_l = (l > 0.0f) ? (1.0f / l) : 0.0f;
                const float * g_in = (t == 0 ? gate0_in : gate1_in) + static_cast<size_t>(qh) * HEAD_DIM;
                float * oh = kqv_out + (static_cast<size_t>(t) * N_Q_HEADS + qh) * HEAD_DIM;
                #pragma unroll
                for (int i = 0; i < DIMS_PER_THREAD; ++i) {
                    const int d = tid * DIMS_PER_THREAD + i;
                    const float v = (o[i] * inv_l) * sigmoid_dev(g_in[d]);
                    oh[d] = v;
                    slm[d] = v;
                }
                if (kqv_q8_out) {
                    sycl::group_barrier(item.get_group());
                    // 8 blocks of 32 values, one per sub-group of this work-group.
                    const int blk = tid / SG_SIZE;
                    float * tmp = slm + HEAD_DIM + blk * 32;
                    tmp[lid]      = slm[blk * 32 + lid];
                    tmp[16 + lid] = slm[blk * 32 + 16 + lid];
                    sycl::group_barrier(sg);
                    quantize_block_q8_1_sg16(
                        sg, lid, tmp[lid * 2], tmp[lid * 2 + 1],
                        kqv_q8_out + (static_cast<size_t>(t) * N_Q_HEADS + qh) * (HEAD_DIM / 32) + blk);
                }
            });
    });
}

}} // namespace qwen4::gpu
