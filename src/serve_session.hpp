#pragma once

#include "model.hpp"
#include "mtp.hpp"
#include "tokenizer.hpp"

#ifdef QWEN4_ENABLE_SYCL
#include "gpu_backend.hpp"
#endif

#include <array>
#include <atomic>
#include <functional>
#include <mutex>
#include <optional>

namespace qwen4 {

struct ServeOptions {
    std::string model_path;
    std::string device = "auto";
    int32_t max_ctx = DEFAULT_MAX_CTX;
    int32_t batch = 512;
    int32_t threads = 0;
    int32_t qsa_ctx = DEFAULT_QSA_CTX;
    size_t vram_cache_mb = 4480;
    bool mtp = false;
};

struct ChatPrompt {
    std::vector<int32_t> tokens;
    // Sorted prefix lengths at which to retain a checkpoint, including the full prompt.
    std::vector<int32_t> checkpoints;
};

struct GenerateOptions {
    int32_t max_tokens = 0;
    bool cache_prompt = true;
};

enum class FinishReason { stop, length, cancelled };

struct GenerateResult {
    int32_t prompt_tokens = 0;
    int32_t cached_tokens = 0;
    int32_t completion_tokens = 0;
    FinishReason finish = FinishReason::stop;
};

struct InferenceRates {
    std::optional<double> prefill;
    std::optional<double> decode;
};

enum class InferencePhase { idle, prefill, decode };

struct InferenceSpeed {
    static constexpr std::array<size_t, 3> windows{1, 5, 15};
    InferencePhase phase;
    InferenceRates live;
    size_t completed_requests;
    std::array<InferenceRates, windows.size()> averages{};
};

class ServeSession {
public:
    explicit ServeSession(const ServeOptions & opts);

    const Tokenizer & tokenizer() const { return tokenizer_; }
    const char * backend() const { return use_gpu_ ? "gpu" : "cpu"; }
    const std::string & gpu_name() const { return gpu_name_; }
    const std::string & gpu_pci_address() const { return gpu_pci_address_; }
    uint64_t gpu_memory_bytes() const { return gpu_memory_bytes_; }
    size_t vram_mib() const { return vram_mib_.load(); }
    int waiting_requests() const { return waiting_requests_.load(); }
    InferenceSpeed inference_speed() const;

    // emit returns false when a stop sequence is found or the client disconnects.
    GenerateResult generate(const ChatPrompt & prompt, const GenerateOptions & options,
                            const std::function<bool(int32_t)> & emit,
                            const std::function<bool()> & alive);

private:
    struct Checkpoint {
        Qwen4PrefixState trunk;
        Qwen4MtpDraft::Checkpoint draft;
        std::array<float, HC_DIM> last_residual{};
    };

    Qwen4Model model_;
#ifdef QWEN4_ENABLE_SYCL
    Qwen4GpuEngine gpu_;
#endif
    Qwen4State state_;
    Tokenizer tokenizer_;
    std::optional<Qwen4MtpDraft> draft_;
    std::vector<float> logits_;
    std::vector<float> first_logits_;
    std::vector<float> residuals_;
    std::vector<float> draft_res_; // a prefill chunk's draft eh_proj rows from the GPU
    std::vector<float> prompt_logits_;
    // Checkpoints share the retained KV along this token path. After a branch, only
    // checkpoints in its common prefix can be restored.
    std::vector<int32_t> history_;
    std::vector<Checkpoint> checkpoints_;
    int32_t last_prompt_size_ = 0;
    int32_t gpu_draft_prefix_ = 0;
    int32_t batch_;
    int32_t threads_;
    bool use_gpu_ = false;
    std::string gpu_name_;
    std::string gpu_pci_address_;
    uint64_t gpu_memory_bytes_ = 0;
    std::atomic<size_t> vram_mib_{0};
    std::atomic<int> waiting_requests_{0};
    mutable std::mutex speed_mutex_;
    InferencePhase phase_ = InferencePhase::idle;
    InferenceRates live_rates_;
    std::array<InferenceRates, InferenceSpeed::windows.back()> recent_rates_{};
    size_t completed_requests_ = 0;
    std::timed_mutex mutex_;

    void forward(const int32_t * tokens, int32_t count, float * logits, ForwardCapture & capture);
    void forget_cache();
    int32_t prefill(const ChatPrompt & prompt, bool cache, const std::function<bool()> & alive);
    int32_t propose_on_host(const int32_t * tokens, int32_t count);
};

} // namespace qwen4
