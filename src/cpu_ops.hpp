#pragma once

#include "gguf_loader.hpp"
#include "state.hpp"

#include <cstdint>
#include <vector>

namespace qwen4 {

void rmsnorm_f32(const float * x, const float * w, float * dst, int64_t dim, float eps = RMS_EPS);
void grouped_rmsnorm_f32(const float * x, const float * w, float * dst, int64_t n_tokens, int64_t n_groups, int64_t group_dim, float eps = RMS_EPS);
void l2_norm_f32(float * x, int64_t dim, float eps = RMS_EPS);

// dst[i] = silu(gate[i]) * up[i]
void swiglu_vec_f32(float * dst, const float * gate, const float * up, int64_t n);

// Applies 1D text IMRoPE in-place (rotates dims 0..63 via split-half pairs, leaves 64..dim-1 untouched).
void apply_imrope_1d_inplace(float * vec, int64_t dim, int32_t pos);

// Hyper-Connection mix & combine
void hc_mix_f32(
    const float * res_hc,
    const TensorRef & w_norm,
    const TensorRef & w_down_inject,
    const TensorRef & w_up,
    bool has_inject,
    float * mixed_out,
    float * inject_out,
    Qwen4Scratch & scratch,
    int64_t n_tokens);

void hc_combine_f32(
    float * res_hc,
    const float * block_out,
    const float * inject,
    int64_t n_tokens);

// PLE / Engram (pre-gather & layer 1 apply)
void ple_hash_and_gather(
    const Qwen4Weights & weights,
    PleState & ple_state,
    const int32_t * tokens,
    int64_t n_tokens,
    float * ple_emb_out);

void ple_apply_layer1(
    const Qwen4LayerWeights & lw,
    PleState & ple_state,
    const float * ple_emb,
    float * res_hc,
    Qwen4Scratch & scratch,
    int64_t n_tokens,
    float * first_conv_hist = nullptr);

// Gated DeltaNet recurrent layer
void deltanet_layer(
    const Qwen4LayerWeights & lw,
    DeltaNetLayerState & st,
    const float * cur_in,
    float * block_out,
    Qwen4Scratch & scratch,
    int64_t n_tokens,
    DeltaNetLayerState * first_state = nullptr);

// Append one raw index key, including an incomplete four-token group across calls.
void qsa_append_index_key(QsaLayerState & st, int32_t p, const float * ik_raw, const float * idx_k_norm_w);

// QSA sparse attention layer (Host-RAM paged FP16 KV + compact FP16 pooled Indexer K)
void qsa_layer(
    const Qwen4LayerWeights & lw,
    QsaLayerState & st,
    int32_t start_pos,
    const float * cur_in,
    float * block_out,
    Qwen4Scratch & scratch,
    int64_t n_tokens);

// Shared CPU sparse QSA attention (over Host-RAM paged FP16 KV) and partial/full MoE subset execution
void qsa_sparse_gqa_cpu(
    const QsaLayerState & st,
    int32_t pos,
    const float * q_tok,
    const float * g_tok,
    const float * idx_q_tok,     // used only when external_scores == nullptr && nv > IDX_TOP_BLOCKS
    const float * external_scores,// optional precomputed [nv] indexer scores from GPU
    float * out_tok,
    std::vector<float> & idx_scores_scratch,
    std::vector<int32_t> & sel_pos_scratch);

void qsa_sparse_gqa_prefill_cpu(
    const QsaLayerState & st,
    int32_t start_pos,
    int32_t n_tokens,
    const float * q_all,
    const float * g_all,
    const float * ext_scores_all,
    int32_t score_stride,
    float * out_all);

struct CpuMoEBucket {
    int32_t exp;
    int32_t offset;
    int32_t count;
};

// The CPU share of a prefill MoE layer: expert e of bucket b applied to the tokens
// toks[b.offset ..] (routing slots slots[..]), weighted by h_top_w and summed per token into
// h_accum_out (zero for tokens without a CPU expert). The work is split into phases so the
// caller can run it on any set of threads next to other work:
//   setup (one thread), quantize(t) for every token, run_tile(i) for every tile,
//   accumulate(t) for every token; each phase must finish before the next starts.
class MoeCpuPrefillJob {
public:
    void setup(const Qwen4LayerWeights & lw, const float * h_x, const float * h_top_w,
               const CpuMoEBucket * buckets, int32_t n_buckets, const int32_t * toks,
               const int32_t * slots, int32_t n_tokens, float * h_accum_out);
    int32_t n_tokens() const { return n_tokens_; }
    int32_t n_tiles() const { return static_cast<int32_t>(tiles_.size()); }
    void quantize(int32_t t);
    void run_tile(int32_t ti);
    void accumulate(int32_t t);

private:
    struct Tile { int32_t bi, c0, cm; };
    const Qwen4LayerWeights * lw_ = nullptr;
    const float * h_x_ = nullptr;
    const float * h_top_w_ = nullptr;
    const CpuMoEBucket * buckets_ = nullptr;
    const int32_t * toks_ = nullptr;
    float * out_ = nullptr;
    int32_t n_tokens_ = 0;
    std::vector<int32_t> out_off_, tok_row_;
    std::vector<Tile> tiles_;
    std::vector<uint8_t> x_q8k_; // BlockQ8_K per token, D_MODEL / 256 blocks
    std::vector<float> y_all_;
};

void moe_cpu_subset_f32(
    const Qwen4LayerWeights & lw,
    const float * cur_in,
    const int32_t * exp_ids,
    const float * exp_weights,
    int32_t n_selected,
    float * accum_out);

// Token rows one call of moe_cpu_subset_rows_f32 can hold.
inline constexpr int32_t MOE_CPU_MAX_ROWS = 4;

// The CPU experts of several token rows in one parallel region: task k applies expert
// exp_ids[k] to cur_in[token_of[k]] with weight exp_weights[k] and accumulates into
// accum_out[token_of[k]]. n_tasks <= MOE_CPU_MAX_ROWS * N_EXPERTS_USED. Each row's result is
// bit-identical to a separate moe_cpu_subset_f32 call for that row.
void moe_cpu_subset_rows_f32(
    const Qwen4LayerWeights & lw,
    const float * const * cur_in,
    int32_t n_rows,
    const int32_t * exp_ids,
    const int32_t * token_of,
    const float * exp_weights,
    int32_t n_tasks,
    float * const * accum_out);


// MoE + shared expert FFN layer
void moe_layer(
    const Qwen4LayerWeights & lw,
    const float * cur_in,
    float * block_out,
    Qwen4Scratch & scratch,
    int64_t n_tokens);

} // namespace qwen4
