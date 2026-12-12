#include "serve_session.hpp"

#include "quant.hpp"
#include "runtime_env.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <omp.h>
#include <stdexcept>

namespace qwen4 {

namespace {

using Clock = std::chrono::steady_clock;

double tokens_per_second(int32_t tokens, Clock::time_point started) {
    const double seconds = std::chrono::duration<double>(Clock::now() - started).count();
    return tokens / std::max(seconds, 1e-9);
}

int32_t greedy_token(const std::vector<float> & logits) {
    int32_t best = -1;
    float maximum = -INFINITY;
    for (int32_t id = 0; id < VOCAB_SIZE; ++id) {
        const float value = logits[id];
        if (std::isfinite(value) && value > maximum) {
            best = id;
            maximum = value;
        }
    }
    if (best < 0) throw std::runtime_error("the model returned no finite token scores");
    return best;
}

} // namespace

ServeSession::ServeSession(const ServeOptions & opts)
    : logits_(VOCAB_SIZE), batch_(opts.batch), threads_(opts.threads) {
    std::string error;
    if (!model_.load(opts.model_path, error, opts.mtp)) throw std::runtime_error(error);
    const int available_threads = std::max(1, omp_get_num_procs());
#ifdef QWEN4_ENABLE_SYCL
    if (opts.device != "cpu") {
        if (Qwen4GpuEngine::is_available()) {
            GpuOptions gpu_opts;
            gpu_opts.max_ctx = opts.max_ctx;
            gpu_opts.max_batch = opts.mtp ? std::max(opts.batch, 2) : opts.batch;
            gpu_opts.qsa_ctx = opts.qsa_ctx;
            gpu_opts.vram_cache_mb = opts.vram_cache_mb;
            gpu_opts.threads = threads_;
            gpu_opts.bridge = 0;
            const int gpu_threads = threads_ > 0 ? threads_ : default_gpu_threads(available_threads);
            use_gpu_ = gpu_.init(model_.weights(), gpu_opts, error);
            if (use_gpu_) {
                threads_ = gpu_threads;
                gpu_name_ = gpu_.device_name();
                gpu_pci_address_ = gpu_.pci_address();
                gpu_memory_bytes_ = gpu_.device_memory_bytes();
                vram_mib_.store(gpu_.stats().vram_total_mb);
            } else {
                if (opts.device == "gpu") throw std::runtime_error(error);
                std::fprintf(stderr, "GPU initialization failed. Using CPU inference (%s)\n", error.c_str());
            }
        } else if (opts.device == "gpu") {
            throw std::runtime_error("no Level Zero GPU device is available");
        }
    }
#else
    if (opts.device == "gpu") throw std::runtime_error("the server was built without QWEN4_ENABLE_SYCL");
#endif
    if (threads_ == 0) threads_ = available_threads;
    tokenizer_.init(model_.weights().tokenizer);
    state_.init(opts.max_ctx, model_.weights().ple_meta.eos_token_id);
    if (opts.mtp) {
        if (!model_.weights().mtp) throw std::runtime_error("the model has no MTP weights");
        draft_.emplace(model_.weights(), opts.max_ctx);
        residuals_.resize((static_cast<size_t>(std::max(batch_, 2)) + 1) * HC_DIM);
        if (use_gpu_) draft_res_.resize(static_cast<size_t>(batch_) * HC_DIM);
        first_logits_.resize(VOCAB_SIZE);
    }
}

void ServeSession::forward(const int32_t * tokens, int32_t count, float * logits, ForwardCapture & capture) {
#ifdef QWEN4_ENABLE_SYCL
    if (use_gpu_) {
        gpu_.forward(state_, tokens, count, logits, nullptr, capture);
        return;
    }
#endif
    model_.forward(state_, tokens, count, logits, nullptr, capture);
}

InferenceSpeed ServeSession::inference_speed() const {
    std::lock_guard lock(speed_mutex_);
    InferenceSpeed speed{phase_, live_rates_, completed_requests_};
    for (size_t i = 0; i < speed.windows.size(); ++i) {
        const size_t count = std::min(speed.windows[i], completed_requests_);
        if (!count) continue;
        double prefill_sum = 0.0, decode_sum = 0.0;
        size_t decode_count = 0;
        for (size_t j = 0; j < count; ++j) {
            const auto & rates = recent_rates_[j];
            prefill_sum += rates.prefill.value();
            if (rates.decode) {
                decode_sum += *rates.decode;
                ++decode_count;
            }
        }
        speed.averages[i].prefill = prefill_sum / count;
        if (decode_count) speed.averages[i].decode = decode_sum / decode_count;
    }
    return speed;
}

void ServeSession::forget_cache() {
    checkpoints_.clear();
    history_.clear();
    last_prompt_size_ = 0;
    gpu_draft_prefix_ = 0;
}

int32_t ServeSession::prefill(const ChatPrompt & prompt, bool cache, const std::function<bool()> & alive) {
    const auto started = Clock::now();
    const int32_t size = static_cast<int32_t>(prompt.tokens.size());
    const auto match = std::mismatch(history_.begin(), history_.end(), prompt.tokens.begin(), prompt.tokens.end());
    const int32_t common = cache ? static_cast<int32_t>(match.first - history_.begin()) : 0;
    const bool full_match = common == size && last_prompt_size_ == size;
    const Checkpoint * saved = nullptr;
    int32_t reused = 0;
    if (state_.n_pos <= common && (state_.n_pos < size || full_match)) {
        reused = state_.n_pos;
    }
    for (const auto & checkpoint : checkpoints_) {
        const int32_t pos = checkpoint.trunk.n_pos;
        if (pos > reused && pos <= common && (pos < size || full_match)) {
            reused = pos;
            saved = &checkpoint;
        }
    }
    gpu_draft_prefix_ = std::min(gpu_draft_prefix_, reused);
    if (saved) {
#ifdef QWEN4_ENABLE_SYCL
        if (use_gpu_) gpu_.restore_prefix(state_, saved->trunk);
        else
#endif
            state_.restore_prefix(saved->trunk);
        if (draft_) {
            draft_->restore(saved->draft);
            std::copy(saved->last_residual.begin(), saved->last_residual.end(), residuals_.begin());
        }
    } else if (reused == 0) {
#ifdef QWEN4_ENABLE_SYCL
        if (use_gpu_) gpu_.reset_state(state_);
        else
#endif
            state_.reset();
        if (draft_) {
            draft_->restore({});
            std::fill_n(residuals_.begin(), HC_DIM, 0.0f);
        }
#ifdef QWEN4_ENABLE_SYCL
    } else if (use_gpu_ && draft_ && draft_->position() < reused) {
        auto & attention = draft_->mutable_qsa_state();
        gpu_.mtp_draft_download(attention, draft_->position(), reused, residuals_.data());
        draft_->restore({reused, attention.tail_k_raw});
        gpu_draft_prefix_ = reused;
#endif
    }

    std::erase_if(checkpoints_, [&](const auto & checkpoint) {
        const int32_t pos = checkpoint.trunk.n_pos;
        return !cache || pos > reused ||
               !std::binary_search(prompt.checkpoints.begin(), prompt.checkpoints.end(), pos);
    });

    if (reused == size) {
        logits_ = prompt_logits_;
    }
    for (const int32_t end : prompt.checkpoints) {
        if (end <= reused) continue;
        while (state_.n_pos < end) {
            if (!alive()) {
                forget_cache();
                return -1;
            }
            const int32_t count = std::min(batch_, end - state_.n_pos);
            const auto * next = prompt.tokens.data() + state_.n_pos;
            ForwardCapture capture;
            if (draft_) {
                capture.residuals = residuals_.data() + HC_DIM;
                if (!draft_res_.empty()) {
                    capture.mtp_prev = residuals_.data();
                    capture.mtp_res = draft_res_.data();
                    capture.mtp_qsa = &draft_->mutable_qsa_state();
                    capture.mtp_pos = draft_->position();
                }
            }
            forward(next, count, state_.n_pos + count == size ? logits_.data() : nullptr, capture);
            if (draft_) {
                if (capture.mtp_qsa_filled) draft_->set_position(capture.mtp_pos + count);
                else if (capture.mtp_res_filled) draft_->forward_prefill(draft_res_.data(), count);
                else draft_->forward(next, residuals_.data(), count);
                std::copy_n(residuals_.data() + static_cast<size_t>(count) * HC_DIM,
                            HC_DIM, residuals_.data());
            }
            std::lock_guard lock(speed_mutex_);
            live_rates_.prefill = tokens_per_second(state_.n_pos - reused, started);
        }
        if (cache) {
            Checkpoint checkpoint;
#ifdef QWEN4_ENABLE_SYCL
            if (use_gpu_) checkpoint.trunk = gpu_.save_prefix(state_);
            else
#endif
                checkpoint.trunk = state_.save_prefix();
            if (draft_) {
                checkpoint.draft = draft_->checkpoint();
                std::copy_n(residuals_.begin(), HC_DIM, checkpoint.last_residual.begin());
            }
            checkpoints_.push_back(std::move(checkpoint));
        }
    }
    if (cache) {
        last_prompt_size_ = size;
        history_ = prompt.tokens;
        prompt_logits_ = logits_;
    } else {
        forget_cache();
    }
    {
        std::lock_guard lock(speed_mutex_);
        live_rates_.prefill = tokens_per_second(size - reused, started);
    }
    return reused;
}

int32_t ServeSession::propose_on_host(const int32_t * tokens, int32_t count) {
    std::array<float, D_MODEL> mixed;
    draft_->forward(tokens, residuals_.data(), count, mixed.data());
#ifdef QWEN4_ENABLE_SYCL
    if (use_gpu_) gpu_.mtp_logits(mixed.data(), first_logits_.data());
    else
#endif
        matmul_f32(model_.weights().output, mixed.data(), first_logits_.data(), 1);
    return static_cast<int32_t>(std::max_element(first_logits_.begin(), first_logits_.end()) - first_logits_.begin());
}

GenerateResult ServeSession::generate(const ChatPrompt & prompt, const GenerateOptions & options,
                                      const std::function<bool(int32_t)> & emit,
                                      const std::function<bool()> & alive) {
    GenerateResult result;
    result.prompt_tokens = static_cast<int32_t>(prompt.tokens.size());
    std::unique_lock lock(mutex_, std::defer_lock);
    {
        ++waiting_requests_;
        struct LeaveQueue {
            std::atomic<int> & count;
            ~LeaveQueue() { --count; }
        } leave{waiting_requests_};
        while (alive() && !lock.try_lock_for(std::chrono::milliseconds(100))) {}
    }
    if (!lock.owns_lock() || !alive()) {
        result.finish = FinishReason::cancelled;
        return result;
    }
    omp_set_num_threads(threads_);
    {
        std::lock_guard lock(speed_mutex_);
        live_rates_ = {};
        phase_ = InferencePhase::prefill;
    }
    struct FinishInference {
        ServeSession & session;
        bool completed = false;
        ~FinishInference() {
            std::lock_guard lock(session.speed_mutex_);
            session.phase_ = InferencePhase::idle;
            if (completed) {
                auto & recent = session.recent_rates_;
                std::move_backward(recent.begin(), recent.end() - 1, recent.end());
                recent.front() = session.live_rates_;
                session.completed_requests_ = std::min(session.completed_requests_ + 1, recent.size());
            }
        }
    } finish_inference{*this};

    try {
        result.cached_tokens = prefill(prompt, options.cache_prompt, alive);
        if (result.cached_tokens < 0 || !alive()) {
            result.finish = FinishReason::cancelled;
            return result;
        }

        {
            std::lock_guard lock(speed_mutex_);
            phase_ = InferencePhase::decode;
        }
        const bool speculating = draft_ && options.max_tokens > 1;
        bool gpu_draft = false;
#ifdef QWEN4_ENABLE_SYCL
        bool verified_on_gpu = false;
        if (speculating && use_gpu_ && !std::getenv("QWEN4_NO_MTP_GPU")) {
            gpu_draft = gpu_.mtp_draft_sync(draft_->qsa_state(), draft_->position(), gpu_draft_prefix_);
            gpu_draft_prefix_ = gpu_draft ? draft_->position() : 0;
            vram_mib_.store(gpu_.stats().vram_total_mb);
        }
#endif

        Clock::time_point decode_started;
        auto publish = [&](int32_t id) {
            if (id < 0 || id >= VOCAB_SIZE) throw std::runtime_error("the model returned an invalid token");
            if (!alive()) {
                result.finish = FinishReason::cancelled;
                return false;
            }
            ++result.completion_tokens;
            if (result.completion_tokens == 1) {
                decode_started = Clock::now();
            } else {
                std::lock_guard lock(speed_mutex_);
                live_rates_.decode = tokens_per_second(result.completion_tokens - 1, decode_started);
            }
            if (tokenizer_.is_eog(id) || !emit(id)) {
                result.finish = alive() ? FinishReason::stop : FinishReason::cancelled;
                return false;
            }
            if (result.completion_tokens >= options.max_tokens) {
                result.finish = FinishReason::length;
                return false;
            }
            return true;
        };

        auto reject_second = [&] {
#ifdef QWEN4_ENABLE_SYCL
            if (use_gpu_) gpu_.reject_second_token(state_);
            else
#endif
                state_.reject_second_token();
        };
        int32_t next = greedy_token(logits_);
#ifdef QWEN4_ENABLE_SYCL
        if (gpu_draft && gpu_.adaptive_mtp()) {
            std::array<int32_t, 4> inputs{next};
            int32_t count = 1;
            int32_t pairs = 0, wide = 0, full = 0;
            bool active = publish(next);
            while (active) {
                const auto window = gpu_.mtp_verify_window(
                    state_, inputs.data(), count, verified_on_gpu ? nullptr : residuals_.data(),
                    options.max_tokens - result.completion_tokens);
                verified_on_gpu = true;
                pairs += window.width == 2;
                wide += window.width == 4;
                full += window.kept == 4;
                if (options.cache_prompt) history_.insert(history_.end(), inputs.begin(), inputs.begin() + count);
                for (int32_t row = 1; active && row < window.kept; ++row) active = publish(window.tokens[row]);
                if (active) active = publish(window.next);
                gpu_.mtp_commit_window(state_, window, !active);
                count = window.kept;
                std::copy_n(window.tokens.begin() + 1, count - 1, inputs.begin());
                inputs[count - 1] = window.next;
            }
            if (std::getenv("QWEN4_MTP_REPORT")) {
                std::fprintf(stderr, "MTP input=%d pairs=%d wide=%d full_wide=%d\n",
                             result.prompt_tokens, pairs, wide, full);
            }
            if (result.finish == FinishReason::cancelled) history_.resize(last_prompt_size_);
            finish_inference.completed = result.finish != FinishReason::cancelled;
            return result;
        }
        const bool report_pairs = gpu_draft && std::getenv("QWEN4_MTP_REPORT");
        const auto initial = report_pairs ? gpu_.stats() : GpuStats{};
#endif
        int32_t pending = -1;
        while (publish(next)) {
            ForwardCapture capture;
            TopK5 first, second;
            capture.topk = &first;
            if (!speculating) {
                forward(&next, 1, logits_.data(), capture);
                if (options.cache_prompt && !draft_) history_.push_back(next);
                next = capture.topk_filled ? first.id[0] : greedy_token(logits_);
                continue;
            }

            const int32_t draft_input[] = {pending >= 0 ? pending : next, next};
            const int32_t draft_count = pending >= 0 ? 2 : 1;
            int32_t proposal;
#ifdef QWEN4_ENABLE_SYCL
            if (gpu_draft) {
                const float * residuals = verified_on_gpu ? nullptr : residuals_.data();
                proposal = gpu_.mtp_draft_step(draft_input, residuals, draft_count);
                if (proposal < 0) throw std::runtime_error("the GPU MTP draft failed");
                verified_on_gpu = true;
            } else
#endif
            {
                proposal = propose_on_host(draft_input, draft_count);
            }
            const int32_t pair[] = {next, proposal};
            capture.first_logits = first_logits_.data();
            if (!gpu_draft) capture.residuals = residuals_.data() + HC_DIM;
            capture.topk2 = &second;
            forward(pair, 2, logits_.data(), capture);
            if (options.cache_prompt) {
                history_.insert(history_.end(), draft_input, draft_input + draft_count);
            }
            const int32_t verified = capture.topk_filled ? first.id[0] : greedy_token(first_logits_);
            if (proposal == verified && !std::getenv("QWEN4_MTP_FORCE_REJECT")) {
                pending = proposal;
                if (!gpu_draft) {
                    std::memmove(residuals_.data(), residuals_.data() + HC_DIM, 2 * HC_DIM * sizeof(float));
                }
                if (!publish(proposal)) break;
                next = capture.topk_filled ? second.id[0] : greedy_token(logits_);
            } else {
                reject_second();
                next = verified;
                pending = -1;
                if (!gpu_draft) std::copy_n(residuals_.data() + HC_DIM, HC_DIM, residuals_.data());
            }
        }
#ifdef QWEN4_ENABLE_SYCL
        if (report_pairs) {
            const auto stats = gpu_.stats();
            const auto windows = stats.verify_steps - initial.verify_steps;
            // Before the final rollback a verified pair advances the state by
            // two positions on acceptance and one position on rejection.
            const int32_t kept = state_.n_pos - result.prompt_tokens;
            if (windows && kept >= 0 && static_cast<uint64_t>(kept) >= windows &&
                static_cast<uint64_t>(kept) <= 2 * windows) {
                std::fprintf(stderr,
                    "MTP input=%d pairs=%llu accepted=%llu hits=%llu lookups=%llu slots=%d timeouts=%llu\n",
                    result.prompt_tokens, static_cast<unsigned long long>(windows),
                    static_cast<unsigned long long>(kept - windows),
                    static_cast<unsigned long long>(stats.moe_hits - initial.moe_hits),
                    static_cast<unsigned long long>(stats.moe_lookups - initial.moe_lookups),
                    stats.cache_slots, static_cast<unsigned long long>(stats.verify_timeouts - initial.verify_timeouts));
            }
        }
#endif
        if (options.cache_prompt && pending >= 0) reject_second();
        if (result.finish == FinishReason::cancelled) history_.resize(last_prompt_size_);
        finish_inference.completed = result.finish != FinishReason::cancelled;
        return result;
    } catch (...) {
        forget_cache();
        throw;
    }
}

} // namespace qwen4
