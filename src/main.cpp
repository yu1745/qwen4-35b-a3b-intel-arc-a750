#include "model.hpp"
#include "mtp.hpp"
#include "quant.hpp"
#include "runtime_env.hpp"
#include "tokenizer.hpp"

#ifdef QWEN4_ENABLE_SYCL
#include "gpu_backend.hpp"
#endif

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iterator>
#include <omp.h>
#include <sstream>
#include <string>
#include <vector>

using namespace qwen4;

static std::vector<int32_t> parse_tokens_csv(const std::string & s) {
    std::vector<int32_t> out;
    std::stringstream ss(s);
    std::string item;
    while (std::getline(ss, item, ',')) {
        if (!item.empty()) {
            out.push_back(std::stoi(item));
        }
    }
    return out;
}

static long read_proc_rss_mb() {
    std::ifstream f("/proc/self/status");
    std::string line;
    while (std::getline(f, line)) {
        if (line.rfind("VmRSS:", 0) == 0) {
            long kb = 0;
            std::sscanf(line.c_str(), "VmRSS: %ld kB", &kb);
            return kb / 1024;
        }
    }
    return -1;
}

static long read_proc_hwm_mb() {
    std::ifstream f("/proc/self/status");
    std::string line;
    while (std::getline(f, line)) {
        if (line.rfind("VmHWM:", 0) == 0) {
            long kb = 0;
            std::sscanf(line.c_str(), "VmHWM: %ld kB", &kb);
            return kb / 1024;
        }
    }
    return -1;
}

static void print_top5(const Tokenizer & tok, const TopK5 & top, int step) {
    std::printf("STEP %d TOP5:", step);
    for (int k = 0; k < 5; ++k) {
        std::string ps = tok.decode_token(top.id[k]);
        for (char & c : ps) if (c == '\n') c = ' ';
        std::printf(" %d(%.5f:\"%s\")", top.id[k], top.val[k], ps.c_str());
    }
    std::printf("\n");
}

static int32_t print_top5_and_argmax(const Tokenizer & tok, const float * logits, int step) {
    struct Cand { int32_t id; float val; };
    std::vector<Cand> top(5, {-1, -1e30f});
    for (int32_t id = 0; id < VOCAB_SIZE; ++id) {
        float v = logits[id];
        if (v > top[4].val) {
            top[4] = {id, v};
            for (int k = 4; k > 0 && top[k].val > top[k - 1].val; --k) {
                std::swap(top[k], top[k - 1]);
            }
        }
    }
    std::printf("STEP %d TOP5:", step);
    for (int k = 0; k < 5; ++k) {
        std::string ps = tok.decode_token(top[k].id);
        for (char & c : ps) if (c == '\n') c = ' ';
        std::printf(" %d(%.5f:\"%s\")", top[k].id, top[k].val, ps.c_str());
    }
    std::printf("\n");
    return top[0].id;
}

int main(int argc, char ** argv) {
    configure_runtime_env();

    std::string model_path = model_path_from_env();
    std::string prompt;
    std::string tokens_csv;
    std::string prompt_file;
    std::string tokens_file;
    std::string dump_logits_path;
    std::string dump_logits_all_path;
    std::string dump_debug_dir;
    std::string save_state_path;
    std::string load_state_path;
    std::string device_mode = "auto";
    size_t vram_cache_mb = 6144;
    bool use_profile = false;
    bool use_trace = false;
    std::string routing_dump_path;
    std::string routing_replay_path;
    bool use_mtp = false;
    int32_t bridge_mode = 0;
    int32_t bridge_workers = -1;
    uint32_t bridge_spin_us = 20000;
    bool use_graph_decode = true;
    int32_t n_predict = 0;
    int32_t max_ctx = DEFAULT_MAX_CTX;
    int32_t n_batch = 512;
    int32_t qsa_ctx = DEFAULT_QSA_CTX;
    int32_t threads = std::max(1, omp_get_num_procs());
    [[maybe_unused]] bool threads_explicit = false;

    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--model" && i + 1 < argc) model_path = argv[++i];
        else if (a == "--prompt" && i + 1 < argc) prompt = argv[++i];
        else if (a == "--prompt-file" && i + 1 < argc) prompt_file = argv[++i];
        else if (a == "--tokens" && i + 1 < argc) tokens_csv = argv[++i];
        else if (a == "--tokens-file" && i + 1 < argc) tokens_file = argv[++i];
        else if (a == "--n-predict" && i + 1 < argc) n_predict = std::stoi(argv[++i]);
        else if (a == "--max-ctx" && i + 1 < argc) max_ctx = std::stoi(argv[++i]);
        else if (a == "--n-batch" && i + 1 < argc) n_batch = std::stoi(argv[++i]);
        else if (a == "--qsa-ctx" && i + 1 < argc) qsa_ctx = std::stoi(argv[++i]);
        else if (a == "--threads" && i + 1 < argc) { threads = std::stoi(argv[++i]); threads_explicit = true; }
        else if (a == "--device" && i + 1 < argc) device_mode = argv[++i];
        else if (a == "--vram-cache-mb" && i + 1 < argc) vram_cache_mb = static_cast<size_t>(std::stoull(argv[++i]));
        else if (a == "--profile") use_profile = true;
        else if (a == "--trace") use_trace = true;
        else if (a == "--dump-routing" && i + 1 < argc) routing_dump_path = argv[++i];
        else if (a == "--replay-routing" && i + 1 < argc) routing_replay_path = argv[++i];
        else if (a == "--mtp") use_mtp = true;
        else if (a == "--no-bridge") bridge_mode = 0;
        else if (a == "--no-graph") use_graph_decode = false;
        else if (a == "--bridge-workers" && i + 1 < argc) bridge_workers = std::stoi(argv[++i]);
        else if (a == "--bridge-spin-us" && i + 1 < argc) bridge_spin_us = static_cast<uint32_t>(std::stoul(argv[++i]));
        else if (a == "--dump-logits" && i + 1 < argc) dump_logits_path = argv[++i];
        else if (a == "--dump-logits-all" && i + 1 < argc) dump_logits_all_path = argv[++i];
        else if (a == "--dump-debug-dir" && i + 1 < argc) dump_debug_dir = argv[++i];
        else if (a == "--save-state" && i + 1 < argc) save_state_path = argv[++i];
        else if (a == "--load-state" && i + 1 < argc) load_state_path = argv[++i];
        else {
            std::fprintf(stderr, "Unknown arg: %s\n", a.c_str());
            return 1;
        }
    }

    if (device_mode != "auto" && device_mode != "gpu" && device_mode != "cpu") {
        std::fprintf(stderr, "Invalid --device '%s' (expected auto|gpu|cpu)\n", device_mode.c_str());
        return 1;
    }
    if (n_predict < 0) {
        std::fprintf(stderr, "--n-predict must be >= 0 (got %d)\n", n_predict);
        return 1;
    }
    if (max_ctx < 1 || max_ctx > DEFAULT_MAX_CTX) {
        std::fprintf(stderr, "--max-ctx must be in [1, %d] (got %d)\n", DEFAULT_MAX_CTX, max_ctx);
        return 1;
    }
    if (n_batch <= 0) {
        std::fprintf(stderr, "--n-batch must be > 0 (got %d)\n", n_batch);
        return 1;
    }

    if (!prompt_file.empty() || !tokens_file.empty()) {
        if ((!prompt_file.empty() && !tokens_file.empty()) || !prompt.empty() || !tokens_csv.empty()) {
            std::fprintf(stderr, "Specify one input source with --prompt, --prompt-file, --tokens or --tokens-file\n");
            return 1;
        }
        const std::string & path = tokens_file.empty() ? prompt_file : tokens_file;
        std::ifstream input(path, std::ios::binary);
        if (!input) {
            std::fprintf(stderr, "Could not open input file %s\n", path.c_str());
            return 1;
        }
        std::string & content = tokens_file.empty() ? prompt : tokens_csv;
        content.assign(std::istreambuf_iterator<char>(input), std::istreambuf_iterator<char>());
    }

    if (prompt.empty() && tokens_csv.empty() && load_state_path.empty()) {
        std::fprintf(stderr,
                     "Usage: %s [--model path] (--prompt text | --prompt-file path | --tokens csv | --tokens-file path) [--n-predict N] [--max-ctx N] [--qsa-ctx N] [--n-batch N] [--threads N] [--device auto|gpu|cpu] [--vram-cache-mb N] [--profile] [--trace] [--dump-routing path] [--mtp] [--no-bridge] [--no-graph] [--bridge-workers N] [--bridge-spin-us N] [--dump-logits path] [--dump-debug-dir dir]\n",
                     argv[0]);
        return 1;
    }

    if (model_path.empty()) {
        std::fprintf(stderr, "Specify a GGUF model with --model or QWEN4_MODEL_PATH\n");
        return 1;
    }
    if (threads < 1) {
        std::fprintf(stderr, "--threads must be positive\n");
        return 1;
    }

#ifdef QWEN4_ENABLE_SYCL
    const int gpu_threads = threads_explicit || device_mode == "cpu"
        ? threads : default_gpu_threads(threads);
#endif
    omp_set_num_threads(threads);
    {
        // Create the OpenMP team while the process still has its full affinity
        // mask: threads created after the main thread is pinned to one core
        // would inherit that single-CPU mask. The side effect keeps the
        // compiler from dropping the empty region.
        std::atomic<uint64_t> team_mask{0};
        #pragma omp parallel
        {
            team_mask.fetch_or(uint64_t(1) << (omp_get_thread_num() & 63), std::memory_order_relaxed);
        }
        if (team_mask.load(std::memory_order_relaxed) == 0) std::fprintf(stderr, "WARN: OpenMP team was not created\n");
    }

    auto t0 = std::chrono::steady_clock::now();
    Qwen4Model model;
    std::string err;
    if (!model.load(model_path, err, use_mtp)) {
        std::fprintf(stderr, "Model load error: %s\n", err.c_str());
        return 1;
    }
    auto t1 = std::chrono::steady_clock::now();
    double load_s = std::chrono::duration<double>(t1 - t0).count();

    bool use_gpu = false;
#ifdef QWEN4_ENABLE_SYCL
    Qwen4GpuEngine gpu_engine;
    double gpu_init_s = 0.0;
    if (device_mode == "gpu" || device_mode == "auto") {
        if (!Qwen4GpuEngine::is_available()) {
            if (device_mode == "gpu") {
                std::fprintf(stderr, "GPU backend requested, but no Level Zero GPU device is available.\n");
                return 1;
            }
        } else {
            auto tg0 = std::chrono::steady_clock::now();
            GpuOptions gopts;
            gopts.max_ctx = max_ctx;
            gopts.max_batch = use_mtp ? std::max(n_batch, 2) : n_batch;
            gopts.qsa_ctx = qsa_ctx;
            gopts.vram_cache_mb = vram_cache_mb;
            gopts.profile = use_profile;
            gopts.trace = use_trace;
            gopts.routing_dump_path = routing_dump_path;
            gopts.routing_replay_path = routing_replay_path;
            gopts.bridge = bridge_mode;
            gopts.bridge_workers = bridge_workers;
            gopts.bridge_spin_us = bridge_spin_us;
            gopts.graph_decode = use_graph_decode;
            if (!gpu_engine.init(model.weights(), gopts, err)) {
                if (device_mode == "gpu") {
                    std::fprintf(stderr, "GPU init error: %s\n", err.c_str());
                    return 1;
                }
                std::fprintf(stderr, "GPU auto-init failed (%s), falling back to CPU.\n", err.c_str());
            } else {
                use_gpu = true;
                threads = gpu_threads;
                omp_set_num_threads(threads);
            }
            auto tg1 = std::chrono::steady_clock::now();
            gpu_init_s = std::chrono::duration<double>(tg1 - tg0).count();
        }
    }
#else
    if (device_mode == "gpu") {
        std::fprintf(stderr, "GPU backend requested, but binary was built without QWEN4_ENABLE_SYCL.\n");
        return 1;
    }
#endif

    Tokenizer tok;
    tok.init(model.weights().tokenizer);

    Qwen4State state;
    state.init(max_ctx, model.weights().ple_meta.eos_token_id);

    std::vector<int32_t> tokens;
    if (!tokens_csv.empty()) {
        tokens = parse_tokens_csv(tokens_csv);
    } else if (!prompt.empty()) {
        tokens = tok.encode(prompt, true);
    }
    // A snapshot written by --save-state replaces the prompt prefill. It carries its tokens.
    std::FILE * snapshot_in = nullptr;
    if (!load_state_path.empty()) {
#ifdef QWEN4_ENABLE_SYCL
        snapshot_in = use_gpu ? std::fopen(load_state_path.c_str(), "rb") : nullptr;
#endif
        char magic[8] = {};
        uint32_t n = 0;
        std::vector<int32_t> saved;
        bool ok = snapshot_in && std::fread(magic, 1, 8, snapshot_in) == 8 && std::memcmp(magic, "Q4SNAP02", 8) == 0 &&
                  std::fread(&n, sizeof(n), 1, snapshot_in) == 1 && n > 0 && n <= static_cast<uint32_t>(max_ctx);
        if (ok) {
            saved.resize(n);
            ok = std::fread(saved.data(), sizeof(int32_t), n, snapshot_in) == n;
        }
        if (!ok) {
            std::fprintf(stderr, "Could not read the GPU snapshot %s\n", load_state_path.c_str());
            return 1;
        }
        if (!tokens.empty() && tokens != saved) {
            std::fprintf(stderr, "The input tokens differ from the snapshot's prompt\n");
            return 1;
        }
        tokens = std::move(saved);
    }
    for (const int32_t t : tokens) {
        if (t < 0 || t >= VOCAB_SIZE) {
            std::fprintf(stderr, "Input token id %d is outside [0, %d)\n", t, VOCAB_SIZE);
            return 1;
        }
    }

    if (n_predict > max_ctx || tokens.size() > static_cast<size_t>(max_ctx - n_predict)) {
        std::fprintf(stderr, "Input + n_predict exceeds max_ctx (%d)\n", max_ctx);
        return 1;
    }

    std::printf("INPUT_TOKENS (%zu):", tokens.size());
    for (size_t i = 0; i < tokens.size(); ++i) {
        std::printf("%s%d", i == 0 ? " " : ",", tokens[i]);
    }
    std::printf("\n");

    static ForwardCapture no_capture;
    auto run_forward = [&](const int32_t * toks, int32_t cnt, float * out_l, const DebugDumpOpts * d,
                           ForwardCapture * capture) {
        ForwardCapture & cap = capture ? *capture : no_capture;
#ifdef QWEN4_ENABLE_SYCL
        if (use_gpu) {
            gpu_engine.forward(state, toks, cnt, out_l, d, cap);
            return;
        }
#endif
        model.forward(state, toks, cnt, out_l, d, cap);
    };

    std::vector<float> logits(VOCAB_SIZE);
    // One handle for --dump-logits-all: the greedy and the MTP branches used to keep separate
    // static FILE* with the same path, and each opened it with "wb", truncating the other's rows.
    FILE * logits_all = nullptr;
    DebugDumpOpts dbg{dump_debug_dir, 0};
    std::optional<Qwen4MtpDraft> mtp;
    std::vector<float> mtp_residuals;
    std::vector<float> first_logits;
    std::vector<float> mtp_res; // a prefill chunk's draft eh_proj rows from the GPU
    if (use_mtp && n_predict >= 2) {
        mtp.emplace(model.weights(), max_ctx);
        // Row 0 carries the previous batch's last trunk residual. The remaining
        // rows are filled by the next batch before the draft consumes the shifted input.
        mtp_residuals.resize((static_cast<size_t>(std::max(n_batch, 2)) + 1) * HC_DIM);
        first_logits.resize(VOCAB_SIZE);
        if (use_gpu) mtp_res.resize(static_cast<size_t>(n_batch) * HC_DIM);
    }
    auto carry_residual = [&](int32_t row) {
        std::copy_n(mtp_residuals.data() + static_cast<size_t>(row) * HC_DIM, HC_DIM, mtp_residuals.data());
    };

#ifdef QWEN4_ENABLE_SYCL
    // The draft step can run on the GPU; it takes over after the prompt, from the state the host
    // draft built over it.  QWEN4_NO_MTP_GPU=1 keeps every draft on the host.
    const bool mtp_gpu_wanted = use_gpu && mtp && std::getenv("QWEN4_NO_MTP_GPU") == nullptr;
#else
    const bool mtp_gpu_wanted = false;
#endif
    auto tp0 = std::chrono::steady_clock::now();
    for (size_t off = 0; !snapshot_in && off < tokens.size(); off += static_cast<size_t>(n_batch)) {
        int32_t chunk = static_cast<int32_t>(std::min<size_t>(n_batch, tokens.size() - off));
        bool is_last_chunk = (off + static_cast<size_t>(chunk) == tokens.size());
        ForwardCapture prefill_capture;
        prefill_capture.residuals = mtp ? mtp_residuals.data() + HC_DIM : nullptr;
        if (mtp && !mtp_res.empty()) {
            prefill_capture.mtp_prev = mtp_residuals.data();
            prefill_capture.mtp_res = mtp_res.data();
            prefill_capture.mtp_qsa = &mtp->mutable_qsa_state();
            prefill_capture.mtp_pos = mtp->position();
        }
        run_forward(tokens.data() + off, chunk,
                    is_last_chunk ? logits.data() : nullptr,
                    (!dump_debug_dir.empty() && is_last_chunk) ? &dbg : nullptr,
                    mtp ? &prefill_capture : nullptr);
        if (mtp) {
            if (prefill_capture.mtp_qsa_filled) mtp->set_position(mtp->position() + chunk);
            else if (prefill_capture.mtp_res_filled) mtp->forward_prefill(mtp_res.data(), chunk);
            else mtp->forward(tokens.data() + off, mtp_residuals.data(), chunk);
            carry_residual(chunk);
        }
        dbg.step++;
    }
#ifdef QWEN4_ENABLE_SYCL
    if (snapshot_in) {
        bool ok = std::fread(logits.data(), sizeof(float), VOCAB_SIZE, snapshot_in) == VOCAB_SIZE;
        uint8_t has_draft = 0;
        ok = ok && std::fread(&has_draft, 1, 1, snapshot_in) == 1;
        if (ok && mtp && !has_draft) {
            std::fprintf(stderr, "The snapshot has no MTP draft state; save it with --mtp\n");
            return 1;
        }
        if (ok && has_draft) {
            int32_t pos = 0;
            ok = std::fread(&pos, sizeof(pos), 1, snapshot_in) == 1 && pos >= 0 && pos <= max_ctx;
            std::vector<float> row0(HC_DIM);
            QsaLayerState scratch_state;
            QsaLayerState * dq = nullptr;
            if (mtp) {
                dq = &mtp->mutable_qsa_state();
            } else {
                scratch_state.init(max_ctx);
                dq = &scratch_state;
            }
            const size_t pooled = static_cast<size_t>(pos / IDX_KPOOL) * IDX_DIM;
            ok = ok && std::fread(row0.data(), sizeof(float), HC_DIM, snapshot_in) == HC_DIM &&
                 std::fread(dq->tail_k_raw.data(), sizeof(float), dq->tail_k_raw.size(), snapshot_in) == dq->tail_k_raw.size() &&
                 std::fread(dq->pooled_k.data(), sizeof(uint16_t), pooled, snapshot_in) == pooled &&
                 dq->read_kv(snapshot_in, pos);
            if (ok && mtp) {
                mtp->set_position(pos);
                std::copy(row0.begin(), row0.end(), mtp_residuals.begin());
            }
        }
        ok = ok && gpu_engine.load_snapshot(snapshot_in, state);
        std::fclose(snapshot_in);
        if (!ok || state.n_pos != static_cast<int32_t>(tokens.size())) {
            std::fprintf(stderr, "Could not restore the GPU snapshot %s\n", load_state_path.c_str());
            return 1;
        }
    }
    if (!save_state_path.empty() && use_gpu) {
        const std::string tmp = save_state_path + ".tmp";
        std::FILE * f = std::fopen(tmp.c_str(), "wb");
        const uint32_t n = static_cast<uint32_t>(tokens.size());
        bool ok = f && std::fwrite("Q4SNAP02", 1, 8, f) == 8 && std::fwrite(&n, sizeof(n), 1, f) == 1 &&
                  std::fwrite(tokens.data(), sizeof(int32_t), n, f) == n &&
                  std::fwrite(logits.data(), sizeof(float), VOCAB_SIZE, f) == VOCAB_SIZE;
        const uint8_t has_draft = mtp ? 1 : 0;
        ok = ok && std::fwrite(&has_draft, 1, 1, f) == 1;
        if (ok && mtp) {
            const int32_t pos = mtp->position();
            const QsaLayerState & dq = mtp->qsa_state();
            const size_t pooled = static_cast<size_t>(pos / IDX_KPOOL) * IDX_DIM;
            ok = std::fwrite(&pos, sizeof(pos), 1, f) == 1 &&
                 std::fwrite(mtp_residuals.data(), sizeof(float), HC_DIM, f) == HC_DIM &&
                 std::fwrite(dq.tail_k_raw.data(), sizeof(float), dq.tail_k_raw.size(), f) == dq.tail_k_raw.size() &&
                 std::fwrite(dq.pooled_k.data(), sizeof(uint16_t), pooled, f) == pooled &&
                 dq.write_kv(f, pos);
        }
        ok = ok && gpu_engine.save_snapshot(f, state);
        if (f) ok = std::fclose(f) == 0 && ok;
        if (!ok || std::rename(tmp.c_str(), save_state_path.c_str()) != 0) {
            std::fprintf(stderr, "Could not write the GPU snapshot %s\n", save_state_path.c_str());
            std::remove(tmp.c_str());
            return 1;
        }
        std::fprintf(stderr, "SNAPSHOT: wrote %zu prompt tokens to %s\n", tokens.size(), save_state_path.c_str());
    }
#endif
    auto tp1 = std::chrono::steady_clock::now();
    double prefill_s = std::chrono::duration<double>(tp1 - tp0).count();
    bool mtp_gpu = false;
#ifdef QWEN4_ENABLE_SYCL
    if (mtp_gpu_wanted) {
        mtp_gpu = gpu_engine.mtp_draft_sync(mtp->qsa_state(), mtp->position());
        if (!mtp_gpu) std::fprintf(stderr, "MTP: could not sync the GPU draft; using the host draft\n");
    }
#endif

    const bool mtp_debug = std::getenv("QWEN4_MTP_DEBUG") != nullptr;
    const bool keep_host_residuals = !mtp_gpu || mtp_debug;
    int32_t next_tok = print_top5_and_argmax(tok, logits.data(), 0);

    std::vector<int32_t> gen_tokens;
    // False once the draft was given up (the GPU draft left its range): plain greedy from then on.
    bool mtp_active = mtp.has_value();
    int32_t drafted = 0;
    int32_t accepted = 0;
    int32_t pending_mtp_token = -1;
    double draft_s = 0.0;
    double verify_s = 0.0;
    double sample_fwd_ms = 0.0, sample_arg_ms = 0.0;
    auto td0 = std::chrono::steady_clock::now();
    bool aborted = false;
    try {
    while (static_cast<int32_t>(gen_tokens.size()) < n_predict) {
        const int32_t step = static_cast<int32_t>(gen_tokens.size());
        const DebugDumpOpts * debug = dump_debug_dir.empty() ? nullptr : &dbg;
        gen_tokens.push_back(next_tok);
        if (!mtp_active || step + 1 == n_predict) {
            // Greedy decoding: let the GPU hand back the five best tokens when it can.
            ForwardCapture cap;
            TopK5 topk5;
            if (dump_logits_all_path.empty() && dump_logits_path.empty()) cap.topk = &topk5;
            const auto ts0 = std::chrono::steady_clock::now();
            run_forward(&next_tok, 1, logits.data(), debug, &cap);
            sample_fwd_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - ts0).count();
            ++dbg.step;
            if (!dump_logits_all_path.empty()) {
                // Every decode step's logits: lets two execution paths be compared before
                // their first differing token.
                if (!logits_all) logits_all = std::fopen(dump_logits_all_path.c_str(), "wb");
                if (logits_all) std::fwrite(logits.data(), sizeof(float), VOCAB_SIZE, logits_all);
            }
            const auto ts1 = std::chrono::steady_clock::now();
            if (cap.topk_filled) {
                print_top5(tok, topk5, step + 1);
                next_tok = topk5.id[0];
            } else {
                next_tok = print_top5_and_argmax(tok, logits.data(), step + 1);
            }
            sample_arg_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - ts1).count();
            continue;
        }

        const auto draft_start = std::chrono::steady_clock::now();
        std::array<float, D_MODEL> mixed;
        int32_t proposal = -1;
#ifdef QWEN4_ENABLE_SYCL
        if (mtp_gpu) {
            const int32_t draft_input[2] = {pending_mtp_token >= 0 ? pending_mtp_token : next_tok, next_tok};
            const int32_t draft_n = pending_mtp_token >= 0 ? 2 : 1;
            pending_mtp_token = -1;
            const float * residuals = keep_host_residuals || drafted == 0 ? mtp_residuals.data() : nullptr;
            proposal = gpu_engine.mtp_draft_step(draft_input, residuals, draft_n);
            if (proposal == -1) throw std::runtime_error("the GPU MTP draft step failed");
            if (proposal == -2) {
                mtp_gpu = false;
                mtp_active = false;
                gen_tokens.pop_back();
                continue;
            }
            if (mtp_debug) {
                std::array<float, D_MODEL> cmixed;
                if (draft_n == 2) mtp->forward(draft_input, mtp_residuals.data(), 2, cmixed.data());
                else              mtp->forward(&next_tok, mtp_residuals.data(), 1, cmixed.data());
                std::vector<float> clogits(VOCAB_SIZE);
                matmul_f32(model.weights().output, cmixed.data(), clogits.data(), 1);
                int32_t cbest = 0, csecond = 0;
                for (int32_t i = 1; i < VOCAB_SIZE; ++i) if (clogits[i] > clogits[cbest]) cbest = i;
                for (int32_t i = 0; i < VOCAB_SIZE; ++i) if (i != cbest && clogits[i] > clogits[csecond]) csecond = i;
                std::fprintf(stderr, "MTPDBG step=%d n=%d gpu=%d cpu=%d margin=%.4f %s\n",
                             step, draft_n, proposal, cbest, clogits[cbest] - clogits[csecond],
                             proposal == cbest ? "SAME" : "DIFF");
            }
            const auto draft_end = std::chrono::steady_clock::now();
            draft_s += std::chrono::duration<double>(draft_end - draft_start).count();
            ++drafted;
        } else
#endif
        {
            if (pending_mtp_token >= 0) {
                const int32_t draft_input[] = {pending_mtp_token, next_tok};
                mtp->forward(draft_input, mtp_residuals.data(), 2, mixed.data());
                pending_mtp_token = -1;
            } else {
                mtp->forward(&next_tok, mtp_residuals.data(), 1, mixed.data());
            }
#ifdef QWEN4_ENABLE_SYCL
            if (use_gpu) {
                gpu_engine.mtp_logits(mixed.data(), first_logits.data());
            } else
#endif
            {
                matmul_f32(model.weights().output, mixed.data(), first_logits.data(), 1);
            }
            proposal = static_cast<int32_t>(
                std::max_element(first_logits.begin(), first_logits.end()) - first_logits.begin());
            const auto draft_end = std::chrono::steady_clock::now();
            draft_s += std::chrono::duration<double>(draft_end - draft_start).count();
            ++drafted;
        }
        const auto verify_start = std::chrono::steady_clock::now();

        const int32_t pair[] = {next_tok, proposal};
        ForwardCapture verify_capture;
        TopK5 topk0, topk1;
        if (keep_host_residuals) verify_capture.residuals = mtp_residuals.data() + HC_DIM;
        verify_capture.first_logits = first_logits.data();
        // With the verification graph the GPU hands back the five best tokens of both rows.
        if (dump_logits_all_path.empty() && dump_logits_path.empty()) {
            verify_capture.topk  = &topk0;
            verify_capture.topk2 = &topk1;
        }
        run_forward(pair, 2, logits.data(), debug, &verify_capture);
        verify_s += std::chrono::duration<double>(std::chrono::steady_clock::now() - verify_start).count();
        static std::FILE * step_log = std::getenv("QWEN4_STEP_LOG") ? std::fopen(std::getenv("QWEN4_STEP_LOG"), "w") : nullptr;
        if (step_log) {
#ifdef QWEN4_ENABLE_SYCL
            if (use_gpu) {
                const GpuStats gs = gpu_engine.stats();
                std::fprintf(step_log, "%llu %llu ", static_cast<unsigned long long>(gs.moe_hits),
                             static_cast<unsigned long long>(gs.moe_lookups));
            }
#endif
            std::fprintf(step_log, "%d %.3f %.3f\n", step,
                         std::chrono::duration<double, std::milli>(verify_start - draft_start).count(),
                         std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - verify_start).count());
            std::fflush(step_log);
        }
        ++dbg.step;
        if (!dump_logits_all_path.empty()) {
            // Row 0 of every verification: the distribution of the token that was actually kept.
            if (!logits_all) logits_all = std::fopen(dump_logits_all_path.c_str(), "wb");
            if (logits_all) std::fwrite(first_logits.data(), sizeof(float), VOCAB_SIZE, logits_all);
        }
        int32_t verified;
        if (verify_capture.topk_filled) {
            print_top5(tok, topk0, step + 1);
            verified = topk0.id[0];
        } else {
            verified = print_top5_and_argmax(tok, first_logits.data(), step + 1);
        }
        static const bool force_reject = std::getenv("QWEN4_MTP_FORCE_REJECT") != nullptr;

        if (proposal == verified && !force_reject) {
            ++accepted;
            gen_tokens.push_back(proposal);
            if (verify_capture.topk_filled) {
                print_top5(tok, topk1, step + 2);
                next_tok = topk1.id[0];
            } else {
                next_tok = print_top5_and_argmax(tok, logits.data(), step + 2);
            }
            pending_mtp_token = proposal;
            if (keep_host_residuals) {
                std::memmove(mtp_residuals.data(), mtp_residuals.data() + HC_DIM, 2 * HC_DIM * sizeof(float));
            }
        } else {
#ifdef QWEN4_ENABLE_SYCL
            if (use_gpu) {
                gpu_engine.reject_second_token(state);
            } else
#endif
            {
                state.reject_second_token();
            }
            logits.swap(first_logits);
            next_tok = verified;
            if (keep_host_residuals) carry_residual(1);
        }
    }
    } catch (const std::exception & e) {
        // A failed step leaves the model state inconsistent; the reason was printed by the engine.
        // The token whose step failed was appended before the step ran, so it is not a result.
        if (!gen_tokens.empty()) gen_tokens.pop_back();
        aborted = true;
        std::fprintf(stderr, "ERROR: generation aborted after %zu tokens (%s)\n", gen_tokens.size(), e.what());
    }
    auto td1 = std::chrono::steady_clock::now();
    double decode_s = std::chrono::duration<double>(td1 - td0).count();

    if (n_predict > 0) {
        std::printf("GENERATED_TOKENS:");
        for (size_t i = 0; i < gen_tokens.size(); ++i) {
            std::printf("%s%d", i == 0 ? " " : ",", gen_tokens[i]);
        }
        std::printf("\nGENERATED_TEXT: %s\n", tok.decode(gen_tokens).c_str());
    }

    if (use_mtp) {
        std::fprintf(stderr,
                     "MTP: drafted=%d accepted=%d rejected=%d acceptance=%.1f%% draft=%.3fs verify=%.3fs\n",
                     drafted, accepted, drafted - accepted, drafted > 0 ? 100.0 * accepted / drafted : 0.0,
                     draft_s, verify_s);
    }

    if (!dump_logits_path.empty()) {
        FILE * f = std::fopen(dump_logits_path.c_str(), "wb");
        if (!f) {
            std::fprintf(stderr, "Failed to write %s\n", dump_logits_path.c_str());
            if (logits_all) { std::fclose(logits_all); logits_all = nullptr; }
            return 1;
        }
        std::fwrite(logits.data(), sizeof(float), VOCAB_SIZE, f);
        std::fclose(f);
    }

#ifdef QWEN4_ENABLE_SYCL
    if (use_gpu) {
        const GpuStats gs = gpu_engine.stats();
        const double hit_pct = gs.moe_lookups > 0
            ? (100.0 * static_cast<double>(gs.moe_hits) / static_cast<double>(gs.moe_lookups))
            : 0.0;
        std::fprintf(stderr,
                     "STATS: backend=gpu  load=%.3fs  gpu_init=%.3fs  prefill=%zu tok in %.3fs (%.2f tok/s)  decode=%d tok in %.3fs (%.2f tok/s)  RSS=%ld MB  HWM=%ld MB | VRAM=%zu MB (dense=%zu,state=%zu,cache=%zu,slots=%d) | MoE hits=%llu/%llu (%.1f%%) promo=%llu prefill_gpu=%llu cpu=%llu\n",
                     load_s, gpu_init_s, tokens.size(), prefill_s, tokens.size() / std::max(prefill_s, 1e-9),
                     n_predict, decode_s, n_predict > 0 ? (n_predict / std::max(decode_s, 1e-9)) : 0.0,
                     read_proc_rss_mb(), read_proc_hwm_mb(),
                     gs.vram_total_mb, gs.vram_dense_mb, gs.vram_state_mb, gs.vram_cache_mb, gs.cache_slots,
                     static_cast<unsigned long long>(gs.moe_hits),
                     static_cast<unsigned long long>(gs.moe_lookups),
                     hit_pct,
                     static_cast<unsigned long long>(gs.moe_promotions),
                     static_cast<unsigned long long>(gs.prefill_gpu_experts),
                     static_cast<unsigned long long>(gs.prefill_cpu_experts));
        if (use_mtp) {
            std::fprintf(stderr, "MTP-CACHE: hits=%llu/%llu (%.1f%%) promo=%llu\n",
                         static_cast<unsigned long long>(gs.mtp_hits),
                         static_cast<unsigned long long>(gs.mtp_lookups),
                         gs.mtp_lookups ? 100.0 * static_cast<double>(gs.mtp_hits) / static_cast<double>(gs.mtp_lookups) : 0.0,
                         static_cast<unsigned long long>(gs.mtp_promotions));
        }
        if (gs.bridge_threads > 0) {
            std::fprintf(stderr,
                         "BRIDGE: threads=%d jobs=%llu experts=%llu busy=%.1fms errors=%u\n",
                         gs.bridge_threads,
                         static_cast<unsigned long long>(gs.bridge_jobs),
                         static_cast<unsigned long long>(gs.bridge_experts),
                         gs.bridge_busy_ms, gs.bridge_errors);
        }
        std::fprintf(stderr, "PROMODBG: calls=%llu ring=%llu freq=%llu slot=%llu done=%llu k=%u\n",
                     (unsigned long long)gs.promo_calls, (unsigned long long)gs.promo_ring,
                     (unsigned long long)gs.promo_freq, (unsigned long long)gs.promo_slot,
                     (unsigned long long)gs.promo_done, gs.promo_k);
        if (gs.verify_steps > 0) {
            const double nv = static_cast<double>(gs.verify_steps);
            std::fprintf(stderr,
                         "VERIFY-PRE: ple=%.3f promo=%.3f kv_sync=%.3f ms/step\n",
                         gs.verify_pre_ple_ms / nv, gs.verify_pre_promo_ms / nv, gs.verify_pre_kv_ms / nv);
            if (std::getenv("QWEN4_LAYER_TIMES") && gs.verify_layer_us[0] > 0.0) {
                double gdn_sum = 0.0, qsa_sum = 0.0; int gdn_n = 0, qsa_n = 0;
                std::fprintf(stderr, "VERIFY-LAYERTIMES us/step: pre=%.0f", gs.verify_layer_us[0] / nv);
                for (int32_t i = 0; i < N_LAYERS; ++i) {
                    const double v = gs.verify_layer_us[i + 1] / nv;
                    std::fprintf(stderr, " L%d=%.0f", i, v);
                    if (i < N_LAYERS - 1) {
                        if (is_recr_layer(i + 1)) { gdn_sum += v; ++gdn_n; }
                        else { qsa_sum += v; ++qsa_n; }
                    }
                }
                std::fprintf(stderr, " | avg GDN=%.0f us (x%d) QSA=%.0f us (x%d)\n",
                             gdn_n ? gdn_sum / gdn_n : 0.0, gdn_n, qsa_n ? qsa_sum / qsa_n : 0.0, qsa_n);
            }
            std::fprintf(stderr,
                         "VERIFY: steps=%llu timeouts=%llu | per-step ms: pre=%.3f hostloop=%.3f tail=%.3f post=%.3f "
                         "(moe_host=%.3f qsa_host=%.3f) gpu-wait moe=%.3f qsa=%.3f\n",
                         static_cast<unsigned long long>(gs.verify_steps),
                         static_cast<unsigned long long>(gs.verify_timeouts),
                         gs.verify_pre_ms / nv, gs.verify_host_ms / nv, gs.verify_tail_ms / nv, gs.verify_post_ms / nv,
                         gs.verify_moe_host_ms / nv, gs.verify_qsa_host_ms / nv,
                         gs.verify_wait_moe_ms / nv, gs.verify_wait_qsa_ms / nv);
            if (gs.verify_qsa_selfcheck_n > 0) {
                std::fprintf(stderr, "QSA_SELFCHECK: steps=%llu maxdiff=%.3e scale=%.3e rel=%.3e\n",
                             static_cast<unsigned long long>(gs.verify_qsa_selfcheck_n),
                             gs.verify_qsa_selfcheck_maxdiff, gs.verify_qsa_selfcheck_scale,
                             gs.verify_qsa_selfcheck_maxdiff / std::max(gs.verify_qsa_selfcheck_scale, 1e-30));
            }
        }
        if (gs.graph_steps > 0) {
            const double nt = static_cast<double>(gs.graph_steps);
            std::fprintf(stderr, "HOST: forward %.3f ms/tok, argmax+print %.3f ms/tok, graph pre %.3f post %.3f ms/tok\n",
                         sample_fwd_ms / nt, sample_arg_ms / nt, gs.graph_pre_ms / nt, gs.graph_post_ms / nt);
            std::fprintf(stderr,
                         "GRAPH: steps=%llu timeouts=%llu promos=%llu | per-tok ms: submit=%.3f hostloop=%.3f tail=%.3f "
                         "(moe_host=%.3f qsa_host=%.3f) gpu-wait moe=%.3f qsa=%.3f\n",
                         static_cast<unsigned long long>(gs.graph_steps),
                         static_cast<unsigned long long>(gs.graph_timeouts),
                         static_cast<unsigned long long>(gs.graph_promos),
                         gs.graph_submit_ms / nt, gs.graph_host_ms / nt, gs.graph_tail_ms / nt,
                         gs.graph_moe_host_ms / nt, gs.graph_qsa_host_ms / nt,
                         gs.graph_wait_moe_ms / nt, gs.graph_wait_qsa_ms / nt);
            std::fprintf(stderr,
                         "GRAPH-PROMO: %.1f swaps/tok, quota-limited %llu, ring-limited %llu, step-start wait %.3f ms/tok, "
                         "pack %.3f dma %.3f submit %.3f ms/tok\n",
                         static_cast<double>(gs.graph_promos) / nt,
                         static_cast<unsigned long long>(gs.promo_freq),
                         static_cast<unsigned long long>(gs.promo_ring),
                         gs.graph_promo_wait_ms / nt, gs.promo_pack_ms / nt, gs.promo_dma_ms / nt, gs.promo_queue_ms / nt);
            std::fprintf(stderr, "GRAPH-CPU: moe_cpu_subset_f32 per call: 1 miss %.1f us x%llu, 2 misses %.1f us x%llu, 3+ misses %.1f us x%llu\n",
                         gs.moe_cpu_n[0] ? gs.moe_cpu_us[0] / gs.moe_cpu_n[0] : 0.0, static_cast<unsigned long long>(gs.moe_cpu_n[0]),
                         gs.moe_cpu_n[1] ? gs.moe_cpu_us[1] / gs.moe_cpu_n[1] : 0.0, static_cast<unsigned long long>(gs.moe_cpu_n[1]),
                         gs.moe_cpu_n[2] ? gs.moe_cpu_us[2] / gs.moe_cpu_n[2] : 0.0, static_cast<unsigned long long>(gs.moe_cpu_n[2]));
            if (std::getenv("QWEN4_LAYER_TIMES") && gs.graph_layer_us[0] > 0.0) {
                // Li = rows of layer i raised -> router of layer i+1 ready (layer i's MoE and
                // layer i+1's attention); the last one ends when the host loop is done.
                std::fprintf(stderr, "LAYERTIMES us per step: pre=%.0f", gs.graph_layer_us[0] / nt);
                for (int32_t i = 0; i < N_LAYERS; ++i) {
                    std::fprintf(stderr, " L%d=%.0f", i, gs.graph_layer_us[i + 1] / nt);
                }
                std::fprintf(stderr, "\n");
            }
        }
        if (use_profile && gs.decode_profile_tokens > 0) {
            const double nt = static_cast<double>(gs.decode_profile_tokens);
            const double sum_ms = gs.prof_emb_ple_ms + gs.prof_hc_ms + gs.prof_deltanet_proj_ms +
                                  gs.prof_deltanet_core_ms + gs.prof_qsa_proj_ms + gs.prof_qsa_cpu_ms +
                                  gs.prof_moe_router_shexp_ms + gs.prof_moe_d2h_sync_ms + gs.prof_moe_gpu_hits_ms +
                                  gs.prof_moe_cpu_misses_ms + gs.prof_moe_promo_ms + gs.prof_lm_head_ms;
            std::fprintf(stderr,
                         "PROFILE (%d decode tok, per-tok ms): emb_ple=%.2f hc=%.2f gdn_proj=%.2f gdn_core=%.2f qsa_proj=%.2f qsa_cpu=%.2f moe_r_sh=%.2f moe_d2h=%.2f moe_gpu=%.2f moe_cpu=%.2f moe_promo=%.2f lm_head=%.2f | SUM=%.2f ms/tok\n",
                         gs.decode_profile_tokens,
                         gs.prof_emb_ple_ms / nt, gs.prof_hc_ms / nt, gs.prof_deltanet_proj_ms / nt,
                         gs.prof_deltanet_core_ms / nt, gs.prof_qsa_proj_ms / nt, gs.prof_qsa_cpu_ms / nt,
                         gs.prof_moe_router_shexp_ms / nt, gs.prof_moe_d2h_sync_ms / nt, gs.prof_moe_gpu_hits_ms / nt,
                         gs.prof_moe_cpu_misses_ms / nt, gs.prof_moe_promo_ms / nt, gs.prof_lm_head_ms / nt,
                         sum_ms / nt);
        }
        if (use_profile && gs.prefill_profile_tokens > 0) {
            const double sum_pf = gs.prof_pf_emb_ple_ms + gs.prof_pf_hc_ms + gs.prof_pf_gdn_proj_ms +
                                  gs.prof_pf_gdn_core_ms + gs.prof_pf_qsa_proj_ms + gs.prof_pf_qsa_cpu_ms +
                                  gs.prof_pf_moe_r_sh_ms + gs.prof_pf_moe_gpu_cached_ms +
                                  gs.prof_pf_moe_gpu_stream_ms + gs.prof_pf_moe_cpu_ms + gs.prof_pf_lm_head_ms;
            std::fprintf(stderr,
                         "PREFILL PROFILE (%d prefill tok, total ms): emb_ple=%.1f hc=%.1f gdn_proj=%.1f gdn_core=%.1f qsa_proj=%.1f qsa_cpu=%.1f moe_r_sh=%.1f moe_cached=%.1f moe_stream=%.1f moe_cpu=%.1f lm_head=%.1f | SUM=%.1f ms (%.2f tok/s)\n",
                         gs.prefill_profile_tokens,
                         gs.prof_pf_emb_ple_ms, gs.prof_pf_hc_ms, gs.prof_pf_gdn_proj_ms, gs.prof_pf_gdn_core_ms,
                         gs.prof_pf_qsa_proj_ms, gs.prof_pf_qsa_cpu_ms, gs.prof_pf_moe_r_sh_ms,
                         gs.prof_pf_moe_gpu_cached_ms, gs.prof_pf_moe_gpu_stream_ms, gs.prof_pf_moe_cpu_ms,
                         gs.prof_pf_lm_head_ms,
                         sum_pf, gs.prefill_profile_tokens / std::max(sum_pf / 1000.0, 1e-9));
        }
        if (logits_all) { std::fclose(logits_all); logits_all = nullptr; }
        return aborted ? 3 : 0;
    }
#endif

    std::fprintf(stderr,
                 "STATS: backend=cpu  load=%.3fs  prefill=%zu tok in %.3fs (%.2f tok/s)  decode=%d tok in %.3fs (%.2f tok/s)  RSS=%ld MB  HWM=%ld MB\n",
                 load_s, tokens.size(), prefill_s, tokens.size() / std::max(prefill_s, 1e-9),
                 n_predict, decode_s, n_predict > 0 ? (n_predict / std::max(decode_s, 1e-9)) : 0.0,
                 read_proc_rss_mb(), read_proc_hwm_mb());

    if (logits_all) { std::fclose(logits_all); logits_all = nullptr; }
    return 0;
}
