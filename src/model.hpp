#pragma once

#include "gguf_loader.hpp"
#include "state.hpp"

#include <string>
#include <vector>

namespace qwen4 {

struct DebugDumpOpts {
    std::string dir;
    int step = 0;
};

struct TopK5 {
    int32_t id[5] = {};
    float val[5] = {};
};

struct ForwardCapture {
    float * residuals = nullptr;    // [n_tokens, HC_DIM], before the output mixer
    // GPU prefill for the MTP draft: given the trunk residual before the chunk (mtp_prev,
    // [HC_DIM]), the engine also computes the draft's eh_proj rows of the chunk into mtp_res
    // ([n_tokens, HC_DIM], see Qwen4MtpDraft::forward_prefill) and sets mtp_res_filled.
    const float * mtp_prev = nullptr;
    float * mtp_res = nullptr;
    bool mtp_res_filled = false;
    // When provided, GPU prefill can append draft KV directly to the host history.
    // The caller advances the draft position only after the whole chunk succeeds.
    QsaLayerState * mtp_qsa = nullptr;
    int32_t mtp_pos = 0;
    bool mtp_qsa_filled = false;
    float * first_logits = nullptr; // [VOCAB_SIZE], first row of a two-token verification
    // Greedy decoding only needs the five best tokens. With the decode command graph the GPU
    // computes them: the engine fills `topk` and sets `topk_filled`, and `out_logits` is not
    // written. Otherwise the caller takes the top-5 from `out_logits` itself.
    TopK5 * topk = nullptr;
    // Two-token verification (MTP) through the command graph: the five best tokens of the second
    // row, filled together with `topk` (the first row).
    TopK5 * topk2 = nullptr;
    bool topk_filled = false;
};

class Qwen4Model {
public:
    bool load(const std::string & shard1_path, std::string & err, bool load_mtp = false);

    const Qwen4Weights & weights() const { return weights_; }

    // Runs forward pass for `n_tokens` sequential tokens starting at `state.n_pos`.
    // If out_logits is provided, computes logits for the last token.
    // Requesting first_logits saves the state after token 0 for reject_second_token().
    void forward(
        Qwen4State & state,
        const int32_t * tokens,
        int32_t n_tokens,
        float * out_logits,
        const DebugDumpOpts * dbg = nullptr,
        ForwardCapture capture = {}) const;

private:
    Qwen4Weights weights_;
};

} // namespace qwen4
