#include <level_zero/ze_api.h>
#include "gpu_backend.hpp"
#include "cpu_ops.hpp"
#include "moe_bridge.hpp"
#include "gpu_kernels.hpp"
#include "qsa_sparse_gpu.hpp"
#include "moe_prefill_gpu.hpp"
#include "gemv_fast2.hpp"
#include "gemv_next.hpp"
#include "gemv_t2.hpp"
#include "q8_soa.hpp"
#include "moe_hit_fast.hpp"
#include "hcnext.hpp"
#include "plefast.hpp"
#include "hcfast.hpp"
#include "qsa_verify_t2.hpp"
#include "quant.hpp"
#include "gpu_mtp_draft.hpp"
#include "runtime_env.hpp"

#include <sycl/sycl.hpp>
#include <sycl/ext/oneapi/experimental/graph.hpp>

#include <algorithm>
#include <array>
#include <atomic>
#include <cassert>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <filesystem>
#include <immintrin.h>
#include <map>
#include <mutex>
#include <condition_variable>
#include <numeric>
#include <omp.h>
#include <pthread.h>
#include <sched.h>
#include <semaphore>
#include <stdexcept>
#include <thread>
#include <utility>
#include <vector>

namespace fs = std::filesystem;

namespace qwen4 {

namespace {

inline constexpr int32_t QSA_GPU_DENSE_MAX = (IDX_TOP_BLOCKS + 1) * IDX_KPOOL; // 2052 (indices 0..2051)
inline constexpr int32_t QSA_GPU_STAGE_MAX = 32768;

inline bool qsa_dense_fits(int32_t end_pos, int32_t stage_rows) {
    return end_pos <= stage_rows && end_pos / IDX_KPOOL <= IDX_TOP_BLOCKS;
}

inline size_t align_up(size_t v, size_t align = 64) {
    return (v + align - 1) & ~(align - 1);
}

void dump_gpu_f32_tensor(
        sycl::queue & q,
        uint8_t * h_stage,
        size_t h_stage_bytes,
        const DebugDumpOpts * dbg,
        const char * name,
        const float * d_ptr,
        int32_t ne0,
        int32_t ne1,
        int32_t ne2) {
    if (!dbg || dbg->dir.empty()) return;
    fs::create_directories(dbg->dir);
    const size_t n_floats = static_cast<size_t>(ne0) * ne1 * ne2;
    const size_t nb = n_floats * sizeof(float);
    std::vector<float> host(n_floats);
    const uint8_t * src = reinterpret_cast<const uint8_t *>(d_ptr);
    uint8_t * dst = reinterpret_cast<uint8_t *>(host.data());
    size_t done = 0;
    while (done < nb) {
        const size_t chunk = std::min(h_stage_bytes, nb - done);
        q.memcpy(h_stage, src + done, chunk).wait_and_throw();
        std::memcpy(dst + done, h_stage, chunk);
        done += chunk;
    }
    const std::string path = dbg->dir + "/step" + std::to_string(dbg->step) + "_" + name + ".bin";
    FILE * f = std::fopen(path.c_str(), "wb");
    if (!f) return;
    int32_t hdr[6] = {0, ne0, ne1, ne2, 1, static_cast<int32_t>(nb)};
    std::fwrite(hdr, sizeof(int32_t), 6, f);
    std::fwrite(host.data(), 1, nb, f);
    std::fclose(f);
}

void dump_host_f32_tensor(
        const DebugDumpOpts * dbg,
        const char * name,
        const float * data,
        int32_t ne0,
        int32_t ne1,
        int32_t ne2) {
    if (!dbg || dbg->dir.empty()) return;
    fs::create_directories(dbg->dir);
    const size_t nb = static_cast<size_t>(ne0) * ne1 * ne2 * sizeof(float);
    const std::string path = dbg->dir + "/step" + std::to_string(dbg->step) + "_" + name + ".bin";
    FILE * f = std::fopen(path.c_str(), "wb");
    if (!f) return;
    int32_t hdr[6] = {0, ne0, ne1, ne2, 1, static_cast<int32_t>(nb)};
    std::fwrite(hdr, sizeof(int32_t), 6, f);
    std::fwrite(data, 1, nb, f);
    std::fclose(f);
}

struct DenseLayerPtrs {
    const float *   hc_attn_norm = nullptr;
    const uint8_t * hc_attn_down_inject = nullptr;
    const uint8_t * hc_attn_up = nullptr;
    const float *   hc_ffn_norm = nullptr;
    const uint8_t * hc_ffn_down_inject = nullptr;
    const uint8_t * hc_ffn_up = nullptr;

    // DeltaNet
    const uint8_t * attn_qkv_gate = nullptr;
    const uint8_t * ssm_beta_alpha = nullptr;
    const float *   ssm_conv1d = nullptr;
    const float *   ssm_dt_bias = nullptr;
    const float *   ssm_a = nullptr;
    const float *   ssm_norm = nullptr;
    const uint8_t * ssm_out = nullptr;

    // QSA
    const uint8_t * attn_q = nullptr;
    const uint8_t * attn_k = nullptr;
    const uint8_t * attn_v = nullptr;
    const float *   attn_q_norm = nullptr;
    const float *   attn_k_norm = nullptr;
    const uint8_t * attn_output = nullptr;
    const uint8_t * indexer_q_proj = nullptr;
    const uint8_t * indexer_k_proj = nullptr;
    const float *   indexer_q_norm = nullptr;
    const float *   indexer_k_norm = nullptr;

    // PLE (layer 1)
    const uint8_t * ple_key = nullptr;
    const uint8_t * ple_value = nullptr;
    const float *   ple_norm_key = nullptr;
    const float *   ple_norm_query = nullptr;
    const float *   ple_norm_conv = nullptr;
    const uint8_t * ple_conv1d = nullptr;

    // MoE dense
    const uint8_t * ffn_gate_inp = nullptr;
    const uint8_t * ffn_gate_inp_shexp = nullptr;
    const uint8_t * ffn_gate_shexp = nullptr;
    const uint8_t * ffn_up_shexp = nullptr;
    const uint8_t * ffn_down_shexp = nullptr;
};

enum class SlotState : uint8_t { FREE = 0, PROMOTING = 1, READY = 2 };

struct SlotMeta {
    uint8_t * ptr = nullptr;
    SlotState state = SlotState::FREE;
    int16_t layer = -1;
    int16_t exp = -1;
    uint32_t freq = 0;
    uint64_t last_use_fwd = 0;
    int8_t promo_buf_idx = -1;
    sycl::event dma_ev;
};

void pack_expert_bytes(const Qwen4LayerWeights & lw, int32_t e, uint8_t * dst) {
    std::memcpy(dst,
                lw.ffn_gate_exps.expert_ptr(e, EXP_GATE_BYTES),
                EXP_GATE_BYTES);
    std::memcpy(dst + EXP_GATE_BYTES,
                lw.ffn_up_exps.expert_ptr(e, EXP_UP_BYTES),
                EXP_UP_BYTES);
    std::memcpy(dst + EXP_GATE_BYTES + EXP_UP_BYTES,
                lw.ffn_down_exps.expert_ptr(e, EXP_DOWN_BYTES),
                EXP_DOWN_BYTES);
}

inline double host_now_us() {
    return std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

// Device-timestamp timeline. Every mark enqueues a barrier whose event carries
// GPU timestamps, so each stage is attributed on the GPU clock without adding
// a host synchronisation point (the legacy --profile path serialises the
// pipeline and distorts what it measures).
struct GpuTracer {
    struct Mark {
        const char * label;
        int32_t il;
        sycl::event ev;
        double host_us;
    };
    struct Agg {
        double gpu_us = 0.0;
        double host_us = 0.0;
        double max_gpu_us = 0.0;
        int64_t n = 0;
    };

    bool on = false;
    bool recording = false;
    bool broken = false;
    int32_t skip_steps = 24;
    int32_t steps_wanted = 12;
    int32_t steps_left = 0;
    int64_t step_index = 0;
    std::vector<Mark> marks;
    std::map<std::string, Agg> agg;
    int64_t agg_steps = 0;
    int64_t miss_rows = 0;
    double total_gpu_us = 0.0;
    double total_host_us = 0.0;

    void begin_step() {
        ++step_index;
        recording = on && !broken && steps_left > 0 && step_index > skip_steps;
        if (!recording) return;
        marks.clear();
    }

    void mark(sycl::queue & q, const char * label, int32_t il) {
        if (!recording) return;
        marks.push_back({label, il, q.ext_oneapi_submit_barrier(), host_now_us()});
    }

    // Accumulates a host-only duration (no GPU segment) into the same table.
    void host_us(const char * label, double us) {
        if (!recording) return;
        Agg & a = agg[label];
        a.host_us += us;
        a.max_gpu_us = std::max(a.max_gpu_us, us);
        ++a.n;
    }

    template <typename Param>
    static double stamp_us(const sycl::event & ev) {
        try {
            return static_cast<double>(ev.get_profiling_info<Param>()) / 1000.0;
        } catch (...) {
            return -1.0;
        }
    }

    // Call once the step's last GPU command has completed on the host.
    struct HostTimer {
        GpuTracer * t;
        const char * label;
        double t0;
        HostTimer(GpuTracer & tr, const char * l) : t(&tr), label(l), t0(tr.recording ? host_now_us() : 0.0) {}
        ~HostTimer() {
            if (t->recording && t0 > 0.0) t->host_us(label, host_now_us() - t0);
        }
    };

    void end_step() {
        if (!recording) return;
        recording = false;
        if (marks.size() < 2) return;
        const bool verbose = (steps_left == steps_wanted);
        std::vector<double> start(marks.size()), end(marks.size());
        for (size_t i = 0; i < marks.size(); ++i) {
            start[i] = stamp_us<sycl::info::event_profiling::command_start>(marks[i].ev);
            end[i]   = stamp_us<sycl::info::event_profiling::command_end>(marks[i].ev);
            if (start[i] < 0.0 || end[i] < 0.0) {
                std::fprintf(stderr, "TRACE: event profiling unavailable on this backend (%s)\n", marks[i].label);
                broken = true;
                return;
            }
        }
        if (verbose) {
            std::fprintf(stderr, "TRACE step %lld: segment gpu_us host_us (host > gpu means the GPU went idle)\n",
                         static_cast<long long>(step_index));
        }
        for (size_t i = 1; i < marks.size(); ++i) {
            const double gpu_us = start[i] - end[i - 1];
            const double host_us = marks[i].host_us - marks[i - 1].host_us;
            if (verbose) {
                std::fprintf(stderr, "TRACE   L%-2d %-6s gpu %8.1f  host %8.1f\n",
                             marks[i].il, marks[i].label, gpu_us, host_us);
            }
            Agg & a = agg[marks[i].label];
            a.gpu_us += gpu_us;
            a.host_us += host_us;
            a.max_gpu_us = std::max(a.max_gpu_us, gpu_us);
            ++a.n;
        }
        total_gpu_us += end.back() - start.front();
        total_host_us += marks.back().host_us - marks.front().host_us;
        ++agg_steps;
        if (--steps_left == 0) report();
    }

    void report() const {
        if (agg_steps == 0) return;
        std::fprintf(stderr, "TRACE SUMMARY over %lld steps: gpu busy %.1f us/step, wall %.1f us/step\n",
                     static_cast<long long>(agg_steps), total_gpu_us / agg_steps, total_host_us / agg_steps);
        std::vector<const std::pair<const std::string, Agg> *> rows;
        for (const auto & kv : agg) rows.push_back(&kv);
        std::sort(rows.begin(), rows.end(), [](auto * a, auto * b) { return a->second.gpu_us > b->second.gpu_us; });
        if (miss_rows > 0) {
            std::fprintf(stderr, "TRACE misses: %lld layer-visits with CPU misses over %lld steps\n",
                         static_cast<long long>(miss_rows), static_cast<long long>(agg_steps));
        }
        std::fprintf(stderr, "TRACE %-8s %12s %12s %12s %9s\n", "stage", "gpu us/step", "host us/step", "max gpu us", "n/step");
        for (const auto * row : rows) {
            const Agg & a = row->second;
            std::fprintf(stderr, "TRACE %-8s %12.1f %12.1f %12.1f %9.1f\n", row->first.c_str(),
                         a.gpu_us / agg_steps, a.host_us / agg_steps, a.max_gpu_us,
                         static_cast<double>(a.n) / agg_steps);
        }
        std::fflush(stderr);
    }
};

} // namespace

struct Qwen4GpuEngine::Impl {
    const Qwen4Weights * weights = nullptr;
    GpuOptions opts{};
    GpuStats st{};
    GpuTracer trace;
    FILE * routing_dump = nullptr;

    sycl::device dev;
    sycl::context ctx;
    sycl::queue q_compute;
    sycl::queue q_dma;
    sycl::queue q_mtp;

    uint8_t * d_dense = nullptr;
    size_t dense_bytes = 0;

    uint8_t * d_state_scratch = nullptr;
    size_t state_scratch_bytes = 0;

    std::array<uint8_t *, 3> d_moe_chunks{};
    std::array<size_t, 3> moe_chunk_bytes{};

    uint8_t * h_io_stage = nullptr;
    size_t h_io_bytes = 0;
    uint8_t * h_moe_meta = nullptr;
    size_t h_moe_meta_bytes = 0;
    float * h_decode_cout = nullptr;
    uint8_t * h_ctrl_pkg = nullptr;
    // Per-layer handshake buffers of the decode command graph: the flag the wait kernel polls,
    // the rows the CPU experts are written to, and the routing package the in-graph copy lands in.
    std::vector<uint32_t *> h_g_flag;
    std::vector<float *> h_g_rows;
    std::vector<uint8_t *> h_g_pkg;

    // ---- decode step as one command graph (opts.graph_decode) ----
    // Every kernel argument is baked at record time, so the per-step inputs travel through
    // memory: the embedding, the position and the conv ring position are uploaded before the
    // replay; routing packages and sparse-attention packages reach the host through in-graph
    // copy nodes plus a "ready" word, and the host answers through flags that bounded wait
    // kernels poll.
    using ExecGraph = sycl::ext::oneapi::experimental::command_graph<
        sycl::ext::oneapi::experimental::graph_state::executable>;

    // Level Zero can block submitting the completion command list after the GPU
    // has started the graph. The inference thread must service its host flags
    // even while that submission is waiting on a GPU fence.
    class GraphSubmitter {
    public:
        explicit GraphSubmitter(sycl::queue & queue) : queue_(queue) {}
        ~GraphSubmitter() {
            if (worker_.joinable()) {
                graph_ = nullptr;
                start_.release();
                worker_.join();
            }
        }

        class Replay {
        public:
            explicit Replay(GraphSubmitter & submitter) : owner_(&submitter) {}
            Replay(const Replay &) = delete;
            Replay & operator=(const Replay &) = delete;
            ~Replay() {
                if (owner_) owner_->done_.acquire();
            }
            void wait_and_throw() {
                auto & owner = *std::exchange(owner_, nullptr);
                owner.done_.acquire();
                if (owner.error_) std::rethrow_exception(owner.error_);
            }

        private:
            GraphSubmitter * owner_;
        };

        // The serialized inference loop owns one Replay through completion.
        [[nodiscard]] Replay submit(ExecGraph & graph) {
            if (!worker_.joinable()) worker_ = std::thread(&GraphSubmitter::run, this);
            graph_ = &graph;
            start_.release();
            return Replay(*this);
        }

    private:
        void run() {
            for (;;) {
                start_.acquire();
                if (!graph_) return;
                try {
                    queue_.ext_oneapi_graph(*graph_).wait_and_throw();
                    error_ = nullptr;
                } catch (...) {
                    error_ = std::current_exception();
                }
                done_.release();
            }
        }

        sycl::queue & queue_;
        std::thread worker_;
        std::binary_semaphore start_{0}, done_{0};
        ExecGraph * graph_ = nullptr;
        std::exception_ptr error_;
    };
    GraphSubmitter host_graphs{q_compute};
    std::unique_ptr<ExecGraph> g_exec;
    // The single-token graph bakes the same swapped PLE / recurrent-state pointers as the
    // verify graph, so it needs the same mirror for a decode step after a rejection (the last
    // token of an MTP run is exactly such a step).
    std::unique_ptr<ExecGraph> g_exec_alt;
    float * g_ple_main = nullptr;
    // The long-context variant of the decode graph (GPU block selection + sparse attention over
    // the position list) and its MTP mirror. Recorded once, replayed for every step whose
    // position is beyond the dense range of the selector.
    std::unique_ptr<ExecGraph> g_exec_sparse;
    std::unique_ptr<ExecGraph> g_exec_sparse_alt;
    float * g_ple_main_sparse = nullptr;
    bool g_sparse_recorded = false;
    std::vector<uint32_t *> h_g_ready;                    // per layer: routing package has landed
    std::vector<uint32_t *> h_g_spins, h_g_tmo;           // per layer: MoE wait kernel report
    std::vector<uint8_t *> h_g_qpkg;                      // per sparse-attention layer: package
    std::vector<uint32_t *> h_g_qready, h_g_qflag, h_g_qspins, h_g_qtmo;
    int32_t * d_g_pos = nullptr;   int32_t * h_g_pos_p = nullptr;   // sequence position
    int32_t * d_g_ring = nullptr;  int32_t * h_g_ring_p = nullptr;  // GDN conv ring position
    // Greedy sampling on the device: per-chunk top-5 candidates, merged on the host.
    static constexpr int32_t G_TOPK_CHUNKS = 64;
    gpu::TopKEntry * d_g_topk = nullptr;
    gpu::TopKEntry * h_g_topk = nullptr;
    // Routing replay: [N_LAYERS * N_EXPERTS_USED] expert ids of the current step, then a flag.
    static constexpr int32_t G_REPLAY_WORDS = N_LAYERS * N_EXPERTS_USED + 1;
    int32_t * d_g_replay = nullptr;
    int32_t * h_g_replay = nullptr;
    std::map<uint64_t, std::vector<int32_t>> replay_table;   // forward id -> 40 * 8 expert ids (row 0; then row 1)
    // ---- two-token verification step (MTP) as one command graph ----
    // The handshake of the single-token graph with two rows everywhere: token t of the pair is at
    // row offset t (residuals, mixed activations, control packages, CPU-expert rows). The dense
    // projections read their weights once for both tokens (gemv_t2.hpp). Token 1 is computed from
    // the state after token 0, and what a rejection of token 1 must restore is kept on the way:
    // the recurrent state of each DeltaNet layer and the PLE convolution history.
    std::unique_ptr<ExecGraph> g2_exec;
    // The verification graph bakes the PLE / recurrent-state pointers in at record time, so a
    // rejection cannot make it read the checkpoint by swapping host pointers. Record the same
    // graph once more with the two roles exchanged: after a rejection the swapped pointers match
    // this mirror, and the two graphs alternate without any state copy.
    std::unique_ptr<ExecGraph> g2_exec_alt;
    float * g2_ple_main = nullptr;
    // Long-context sparse MTP verification graph (2K..256K) and its rollback mirror.
    std::unique_ptr<ExecGraph> g2_exec_sparse;
    std::unique_ptr<ExecGraph> g2_exec_sparse_alt;
    float * g2_ple_main_sparse = nullptr;
    bool g2_sparse_recorded = false;
    std::vector<uint32_t *> h_v_ready, h_v_flag;             // per layer
    std::vector<uint32_t *> h_v_spins, h_v_tmo;              // 2 per layer: wait-kernel report per token
    std::vector<uint8_t *> h_v_pkg;                          // per layer: 2 control packages
    std::vector<float *> h_v_rows;                           // per layer: 2 x D_MODEL
    std::vector<uint8_t *> h_v_qpkg;                         // per sparse-attention layer: 2 packages
    std::vector<uint32_t *> h_v_qready, h_v_qflag, h_v_qspins, h_v_qtmo;
    uint8_t * d_v_qsa_pkg = nullptr;                         // 2 x QSA_PKG_BYTES
    // GPU sparse attention of the verification step (QWEN4_NO_QSA_GPU=1 keeps the host round
    // trip): the K/V of both tokens of every sparse-attention layer, [layer][token][K,V][row].
    uint16_t * d_v_qsa_kv_step = nullptr;
    uint16_t * h_v_qsa_kv_step = nullptr;
    // Diagnostics: the float KQV the GPU attention produced (the host path keeps its own copy
    // in h_v_qkqv, so a QWEN4_QSA_SELFCHECK compare of the two is possible), and the device
    // position the verification graph last saw.
    float *   h_v_kqv_gpu = nullptr;
    int32_t * h_v_pos_dbg = nullptr;
    uint64_t v_qsa_calls = 0;
    double   v_qsa_maxdiff = 0.0, v_qsa_scale = 0.0;
    int32_t * d_v_pos = nullptr;   int32_t * h_v_pos_p = nullptr;    // [2] sequence positions
    int32_t * d_v_ring = nullptr;  int32_t * h_v_ring_p = nullptr;   // [2] GDN conv ring positions
    int32_t * d_v_replay = nullptr; int32_t * h_v_replay_p = nullptr; // routing replay of token 1
    float * h_v_emb_pin = nullptr;  float * h_v_ple_pin = nullptr;   // 2 rows each
    float * h_v_qkqv = nullptr;
    gpu::BlockQ8_1 * h_v_qkqv_q8 = nullptr;
    gpu::TopKEntry * d_v_topk = nullptr;
    gpu::TopKEntry * h_v_topk = nullptr;
    struct PromoJob { int32_t slot; int32_t buf; int32_t layer; int32_t exp; uint8_t * dst; uint64_t batch; };
    struct PromoFlight { int32_t slot; int32_t buf; uint64_t batch; double t_submit; sycl::event ev; };
    static constexpr uint32_t G_SPIN_BOUND = 700000;      // ~1 s per wait kernel
    static constexpr size_t QSA_PKG_BYTES =
        2 * static_cast<size_t>(N_Q_HEADS) * HEAD_DIM * sizeof(float) +
        2 * static_cast<size_t>(N_KV_HEADS) * HEAD_DIM * sizeof(uint16_t);
    static constexpr int32_t N_QSA_LAYERS = N_LAYERS - N_RECR_LAYERS;

    static bool host_flag_up(const uint32_t * p) {
        return std::atomic_ref<const uint32_t>(*p).load(std::memory_order_relaxed) != 0u;
    }
    // QWEN4_DBG_TENSORS=<dir>: copies of intermediate tensors of the first decode step
    // (forward id 2), taken at the same points of both decode paths, written to <dir>.
    bool dbg_t = false;
    std::string dbg_dir;
    struct DbgSlot { const char * name; uint8_t * h; size_t bytes; };
    std::vector<DbgSlot> dbg_slots;
    void dbg_setup() {
        const char * d = std::getenv("QWEN4_DBG_TENSORS");
        if (!d) return;
        dbg_t = true;
        dbg_dir = d;
        for (const char * name : {"l0_attn", "l0_moe", "l0_cpu", "l0_mixed", "l1_attn", "l1_mixed", "l1_hcamix"}) {
            dbg_slots.push_back(DbgSlot{name, host_new<uint8_t>(D_MODEL * 4), D_MODEL * 4});
        }
        for (const char * name : {"ple_val"}) {
            dbg_slots.push_back(DbgSlot{name, host_new<uint8_t>(D_MODEL * 4), D_MODEL * 4});
        }
        dbg_slots.push_back(DbgSlot{"ple_emb", host_new<uint8_t>(PLE_EMB_DIM * 4),
                                    static_cast<size_t>(PLE_EMB_DIM) * 4});
        for (const char * name : {"l0_res", "ple_res", "ple_gated", "ple_normed", "ple_conv"}) {
            dbg_slots.push_back(DbgSlot{name, host_new<uint8_t>(HC_DIM * 4), HC_DIM * 4});
        }
        // Per-layer MoE outputs of the first decode step: finds the first layer where two
        // kernel variants disagree (use with --replay-routing so that both see one routing).
        for (const int32_t il : DBG_LAYERS) {
            for (const char * suffix : {"_moe", "_attn"}) {
                char name[16];
                std::snprintf(name, sizeof(name), "l%d%s", il, suffix);
                char * name_heap = new char[std::strlen(name) + 1];
                std::strcpy(name_heap, name);
                dbg_slots.push_back(DbgSlot{name_heap, host_new<uint8_t>(D_MODEL * 4), D_MODEL * 4});
            }
        }
    }
    static constexpr int32_t DBG_LAYERS[] = {0, 1, 2, 3, 4, 5, 6, 7, 8, 10, 12, 15, 20, 25, 30, 35, 39};
    void dbg_layer_copy(int32_t il, const char * suffix, const void * dev) {
        if (!dbg_t) return;
        for (const int32_t l : DBG_LAYERS) {
            if (l == il) {
                char name[16];
                std::snprintf(name, sizeof(name), "l%d%s", il, suffix);
                dbg_copy(name, dev);
                return;
            }
        }
    }
    void dbg_copy(const char * name, const void * dev) {
        if (!dbg_t) return;
        for (const auto & s : dbg_slots) {
            if (std::strcmp(s.name, name) == 0) {
                q_compute.memcpy(s.h, dev, s.bytes);
                return;
            }
        }
    }
    void dbg_flush(const char * mode) {
        if (!dbg_t) return;
        for (const auto & s : dbg_slots) {
            const std::string p = dbg_dir + "/" + s.name + "." + mode + ".bin";
            if (FILE * f = std::fopen(p.c_str(), "wb")) {
                std::fwrite(s.h, 1, s.bytes, f);
                std::fclose(f);
            }
        }
    }
    void dbg_free() {
        for (auto & s : dbg_slots) {
            host_free(s.h);
        }
        dbg_slots.clear();
    }
    static void host_publish() {
        std::atomic_thread_fence(std::memory_order_seq_cst);
        _mm_sfence();
    }
    static void host_flag_raise_val(uint32_t * p, uint32_t v) {
        std::atomic_ref<uint32_t>(*p).store(v, std::memory_order_relaxed);
    }
    static void host_flag_raise(uint32_t * p) {
        host_flag_raise_val(p, 1u);
    }
    // Spins until the GPU raises `flag`; gives up when the wait kernel reports a timeout or
    // after 3 s (a graph that failed to run must not hang the host).
    static bool host_wait_flag(const uint32_t * flag, const uint32_t * tmo) {
        const auto t0 = std::chrono::steady_clock::now();
        for (uint64_t i = 0;; ++i) {
            if (host_flag_up(flag)) return true;
            if ((i & 0x3ff) == 0x3ff) {
                if (host_flag_up(tmo)) return false;
                if (std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count() > 3000.0) return false;
            }
            _mm_pause();
        }
    }

    // ---------------- pinned host arena ----------------
    // The host cost of a command-graph replay grows with the number of live pinned USM-host
    // allocations (about 0.46 us each on this A750, measured), not with their bytes: the ~900
    // separate malloc_host calls of the engine cost every replay ~0.4 ms of host time.  One
    // arena serves them all; its chunks are released together in cleanup().
    struct HostArena {
        struct Chunk { uint8_t * ptr; size_t bytes; bool ze_alloc; };
        std::vector<Chunk> chunks;
        size_t off = 0;
        size_t used_bytes() const {
            size_t total = 0;
            for (const auto & c : chunks) total += c.bytes;
            return total;
        }
        void * get(size_t bytes, size_t align, sycl::queue & q) {
            for (;;) {
                if (!chunks.empty()) {
                    uint8_t * base = chunks.back().ptr;
                    const size_t cap = chunks.back().bytes;
                    const size_t a = (off + align - 1) & ~(align - 1);
                    if (a + bytes <= cap) {
                        void * p = base + a;
                        off = a + bytes;
                        return p;
                    }
                }
                const size_t need = std::max<size_t>(bytes + align, size_t(32) << 20);
                uint8_t * b = nullptr;
                bool ze_alloc = false;
                {
                    ze_context_handle_t zctx = sycl::get_native<sycl::backend::ext_oneapi_level_zero>(q.get_context());
                    ze_host_mem_alloc_desc_t hdesc{};
                    hdesc.stype = ZE_STRUCTURE_TYPE_HOST_MEM_ALLOC_DESC;
                    hdesc.flags = ZE_HOST_MEM_ALLOC_FLAG_BIAS_UNCACHED;
                    void * zp = nullptr;
                    if (zeMemAllocHost(zctx, &hdesc, need, 64, &zp) == ZE_RESULT_SUCCESS) {
                        b = static_cast<uint8_t *>(zp);
                        ze_alloc = true;
                    } else {
                        b = static_cast<uint8_t *>(sycl::malloc_host(need, q));
                    }
                }
                if (!b) return nullptr;
                chunks.push_back({b, need, ze_alloc});
                off = 0;
            }
        }
        bool owns(const void * p) const {
            for (const auto & c : chunks) {
                if (p >= c.ptr && p < c.ptr + c.bytes) return true;
            }
            return false;
        }
        void clear(sycl::context & ctx) {
            ze_context_handle_t zctx = sycl::get_native<sycl::backend::ext_oneapi_level_zero>(ctx);
            for (auto & c : chunks) {
                if (c.ze_alloc) zeMemFree(zctx, c.ptr);
                else sycl::free(c.ptr, ctx);
            }
            chunks.clear();
            off = 0;
        }
    };
    HostArena host_arena;

    template <class T>
    T * host_new(size_t n) {
        // QWEN4_NO_PINNED_ARENA=1 keeps one allocation per buffer (A/B switch for validation).
        static const bool off = std::getenv("QWEN4_NO_PINNED_ARENA") != nullptr;
        if (!off) {
            if (void * p = host_arena.get(n * sizeof(T), 64, q_compute)) return static_cast<T *>(p);
        }
        return sycl::malloc_host<T>(n, q_compute);   // arena off or exhausted: the old path
    }
    void host_free(void * p) {
        if (p && !host_arena.owns(p)) sycl::free(p, q_compute);
    }

    // ---------------- command-graph decode step ----------------

    bool setup_graph_buffers(std::string & err) {
        auto alloc16 = [&](std::vector<uint32_t *> & v, int32_t n) {
            v.assign(n, nullptr);
            for (auto & p : v) {
                p = host_new<uint32_t>(16);
                if (p) std::memset(p, 0, 16 * sizeof(uint32_t));
            }
        };
        alloc16(h_g_ready, N_LAYERS);
        alloc16(h_g_spins, N_LAYERS);
        alloc16(h_g_tmo, N_LAYERS);
        alloc16(h_g_qready, N_QSA_LAYERS);
        alloc16(h_g_qflag, N_QSA_LAYERS);
        alloc16(h_g_qspins, N_QSA_LAYERS);
        alloc16(h_g_qtmo, N_QSA_LAYERS);
        h_g_qpkg.assign(N_QSA_LAYERS, nullptr);
        for (auto & p : h_g_qpkg) p = host_new<uint8_t>(QSA_PKG_BYTES);
        d_g_pos     = sycl::malloc_device<int32_t>(1, q_compute);
        h_g_pos_p   = host_new<int32_t>(1);
        d_g_ring    = sycl::malloc_device<int32_t>(1, q_compute);
        h_g_ring_p  = host_new<int32_t>(1);
        d_g_topk    = sycl::malloc_device<gpu::TopKEntry>(G_TOPK_CHUNKS * 5, q_compute);
        h_g_topk    = host_new<gpu::TopKEntry>(G_TOPK_CHUNKS * 5);
        if (!opts.routing_replay_path.empty()) {
            d_g_replay = sycl::malloc_device<int32_t>(G_REPLAY_WORDS, q_compute);
            h_g_replay = host_new<int32_t>(G_REPLAY_WORDS);
        }
        bool ok = d_g_pos && h_g_pos_p && d_g_ring && h_g_ring_p;
        ok = ok && d_g_topk && h_g_topk;
        if (!opts.routing_replay_path.empty()) ok = ok && d_g_replay && h_g_replay;
        for (const auto * v : {&h_g_ready, &h_g_spins, &h_g_tmo, &h_g_qready, &h_g_qflag, &h_g_qspins, &h_g_qtmo}) {
            for (const uint32_t * p : *v) ok = ok && p;
        }
        for (const uint8_t * p : h_g_qpkg) ok = ok && p;
        if (!ok) {
            err = "sycl::malloc_host failed for the command-graph handshake buffers";
            return false;
        }
        return true;
    }

    void free_graph_buffers() {
        for (auto * v : {&h_g_ready, &h_g_spins, &h_g_tmo, &h_g_qready, &h_g_qflag, &h_g_qspins, &h_g_qtmo}) {
            for (uint32_t *& p : *v) {
                host_free(p);
                p = nullptr;
            }
            v->clear();
        }
        for (uint8_t *& p : h_g_qpkg) {
            host_free(p);
            p = nullptr;
        }
        h_g_qpkg.clear();
        if (d_g_pos) sycl::free(d_g_pos, ctx);
        host_free(h_g_pos_p);
        if (d_g_ring) sycl::free(d_g_ring, ctx);
        host_free(h_g_ring_p);
        d_g_pos = nullptr; h_g_pos_p = nullptr; d_g_ring = nullptr; h_g_ring_p = nullptr;
        if (d_g_topk) sycl::free(d_g_topk, ctx);
        host_free(h_g_topk);
        d_g_topk = nullptr; h_g_topk = nullptr;
        if (d_g_replay) sycl::free(d_g_replay, ctx);
        host_free(h_g_replay);
        d_g_replay = nullptr; h_g_replay = nullptr;
    }

    // Records one decode token. Same command sequence as forward() for n_tokens == 1 without
    // debug dumps or profiling, with the host round trips replaced by in-graph copies, a ready
    // word and a bounded wait kernel. Must be called on an idle queue.
    // `sparse` selects the long-context variant: the block scores, the top-512 block selection
    // and the position list are computed on the GPU inside the graph and the attention walks
    // that list (64 splits per KV head). The dense variant is the original graph, unchanged
    // down to the split count, so a short context keeps its exact kernels.
    bool record_decode_graph(std::string & err, std::unique_ptr<ExecGraph> & out, bool sparse = false) {
        namespace syclx = sycl::ext::oneapi::experimental;
        try {
            syclx::command_graph<syclx::graph_state::modifiable> g(q_compute.get_context(), q_compute.get_device());
            g.begin_recording(q_compute);
            constexpr int32_t NT = 1;
            constexpr size_t Q1_BYTES  = static_cast<size_t>(N_Q_HEADS) * HEAD_DIM * sizeof(float);
            constexpr size_t KV1_BYTES = static_cast<size_t>(N_KV_HEADS) * HEAD_DIM * sizeof(uint16_t);
            constexpr int32_t Q_RAW_ROWS    = N_Q_HEADS * HEAD_DIM * 2;
            constexpr int32_t KV_RAW_ROWS   = N_KV_HEADS * HEAD_DIM;
            constexpr int32_t TOTAL_QKV_ROW = Q_RAW_ROWS + 2 * KV_RAW_ROWS;
            constexpr int32_t TOTAL_IDX_ROW = (IDX_HEADS + 1) * IDX_DIM;
            constexpr size_t Q8_KQV_BYTES   = (static_cast<size_t>(N_Q_HEADS) * HEAD_DIM / 32) * sizeof(gpu::BlockQ8_1);
            constexpr size_t CTRL_BYTES     = gpu::CTRL_PKG_HDR_BYTES + D_MODEL * sizeof(float);
            constexpr size_t QSA_PKG        = 2 * Q1_BYTES + 2 * KV1_BYTES;
            static_assert(QSA_PKG == QSA_PKG_BYTES);

            // The pinned inputs are filled before each replay of either graph mirror.
            q_compute.memcpy(d_emb, h_emb_pin, static_cast<size_t>(D_MODEL) * sizeof(float));
            q_compute.memcpy(d_ple_emb, h_ple_pin, static_cast<size_t>(PLE_EMB_DIM) * sizeof(float));
            q_compute.memcpy(d_g_pos, h_g_pos_p, sizeof(int32_t));
            q_compute.memcpy(d_g_ring, h_g_ring_p, sizeof(int32_t));
            gpu::launch_expand_emb_to_hc(q_compute, d_emb, d_res_hc, NT);
            dbg_copy("ple_emb", d_ple_emb);
            for (int32_t il = 0; il < N_LAYERS; ++il) {
                const auto & dl = d_layers[il];
                if (il == PLE_LAYER) {
                    bf16_t1(dl.ple_key,   PLE_EMB_DIM, HC_DIM,  d_ple_emb, PLE_EMB_DIM, d_ple_key, HC_DIM,  NT);
                    bf16_t1(dl.ple_value, PLE_EMB_DIM, D_MODEL, d_ple_emb, PLE_EMB_DIM, d_ple_val, D_MODEL, NT);
                    dbg_copy("ple_val", d_ple_val);
                    ple_rmsnorm(d_ple_key, dl.ple_norm_key,   d_ple_key, NT * HC_MULT, HC_MULT, D_MODEL);
                    ple_rmsnorm(d_res_hc,  dl.ple_norm_query, d_hc_xn,   NT * HC_MULT, HC_MULT, D_MODEL);
                    ple_gate(d_ple_key, d_hc_xn, d_ple_val, d_ple_gated, NT);
                    dbg_copy("ple_gated", d_ple_gated);
                    ple_rmsnorm(d_ple_gated, dl.ple_norm_conv, d_ple_normed, NT * HC_MULT, HC_MULT, D_MODEL);
                    dbg_copy("ple_normed", d_ple_normed);
                    gpu::launch_ple_conv1d_silu_update_add(q_compute, d_ple_normed, dl.ple_conv1d, d_ple_conv_hist,
                                                           d_ple_gated, d_ple_conv_out, d_res_hc, NT, nullptr);
                    dbg_copy("ple_conv", d_ple_conv_out);
                    dbg_copy("ple_res", d_res_hc);
                }
                // Attention-side mix; the previous layer's MoE output is folded in here.
                // Layer 0's output was already combined right after its wait kernel (PLE reads
                // the updated stream), so layer 1 has nothing pending either.
                const bool fuse_wait_prev = !dbg_t && !fast_disabled("hcwait") && !fast_disabled("hc") && (il > PLE_LAYER);
                hc_mix_fused_t1(d_res_hc, (il == 0 || il == PLE_LAYER) ? nullptr : d_block_out,
                                fuse_wait_prev ? h_g_rows[il - 1] : nullptr, d_hc_inject,
                                dl.hc_attn_norm, dl.hc_attn_down_inject, dl.hc_attn_up,
                                true, d_hc_mixed, d_hc_mixed_q8, d_hc_inject, NT,
                                fuse_wait_prev ? h_g_flag[il - 1] : nullptr,
                                G_SPIN_BOUND,
                                fuse_wait_prev ? h_g_spins[il - 1] : nullptr,
                                fuse_wait_prev ? h_g_tmo[il - 1] : nullptr);
                dbg_copy(il == 1 ? "l1_hcamix" : "none", d_hc_mixed);
                if (is_recr_layer(il)) {
                    const int32_t ri = recr_layer_index(il);
                    gdn_qkvz_ba(dl.attn_qkv_gate, dl.ssm_beta_alpha, d_hc_mixed_q8, d_gdn_qkvz, d_gdn_ba);
                    gpu::launch_deltanet_conv_recurrent_t1(
                        q_compute, d_gdn_qkvz, d_gdn_ba, dl.ssm_conv1d, dl.ssm_dt_bias, dl.ssm_a, dl.ssm_norm,
                        d_recr_conv_hist[ri], 0, d_recr_ssm_state[ri],
                        d_gdn_attn_out, d_gdn_attn_q8, d_g_ring);
                    mm_q8_soa_t1(dl.ssm_out, SSM_VAL_DIM, D_MODEL, d_gdn_attn_q8, d_block_out);
                    dbg_copy(il == 0 ? "l0_attn" : (il == 1 ? "l1_attn" : "none"), d_block_out);
                    dbg_layer_copy(il, "_attn", d_block_out);
                } else {
                    const int32_t qi = qsa_layer_index(il);
                    float *    d_pq = reinterpret_cast<float *>(d_qsa_d2h_pkg);
                    float *    d_pg = reinterpret_cast<float *>(d_qsa_d2h_pkg + Q1_BYTES);
                    uint16_t * d_pk = reinterpret_cast<uint16_t *>(d_qsa_d2h_pkg + 2 * Q1_BYTES);
                    uint16_t * d_pv = reinterpret_cast<uint16_t *>(d_qsa_d2h_pkg + 2 * Q1_BYTES + KV1_BYTES);
                    mm_q8_soa_t1(
                        dl.attn_q, D_MODEL, TOTAL_QKV_ROW, d_hc_mixed_q8, d_qsa_qkv_raw);
                    const bool need_idx_q = sparse || fast_disabled("skipidxq");
                    if (need_idx_q) {
                        bf16_t1(dl.indexer_q_proj, D_MODEL, TOTAL_IDX_ROW, d_hc_mixed, D_MODEL, d_idx_qk_raw, TOTAL_IDX_ROW, NT);
                    } else {
                        bf16_t1(dl.indexer_k_proj, D_MODEL, IDX_DIM, d_hc_mixed, D_MODEL,
                                d_idx_qk_raw + IDX_HEADS * IDX_DIM, IDX_DIM, NT);
                    }
                    if (qsa_gpu_off()) {
                        gpu::launch_qsa_prep_pack_t1(
                            q_compute, d_qsa_qkv_raw, d_qsa_qkv_raw + Q_RAW_ROWS, d_qsa_qkv_raw + Q_RAW_ROWS + KV_RAW_ROWS,
                            dl.attn_q_norm, dl.attn_k_norm, d_pq, d_pg, d_pk, d_pv,
                            need_idx_q ? d_idx_qk_raw : nullptr, d_idx_qk_raw + IDX_HEADS * IDX_DIM,
                            dl.indexer_q_norm, dl.indexer_k_norm,
                            d_qsa_tail_k_raw[qi], d_qsa_pooled_k[qi], 0, d_g_pos, d_mrope_delta);
                        // The attention itself runs on the host: package -> ready -> wait -> result.
                        q_compute.memcpy(h_g_qpkg[qi], d_qsa_d2h_pkg, QSA_PKG);
                        gpu::launch_host_flag_wait_ready(q_compute, h_g_qflag[qi], G_SPIN_BOUND, h_g_qspins[qi],
                                                         h_g_qtmo[qi], h_g_qready[qi]);
                        q_compute.memcpy(d_qsa_kqv_q8, h_qsa_kqv_q8, Q8_KQV_BYTES);
                    } else {
                        // The K/V of this token also goes to row `pos` of the device stage and to
                        // this layer's slot of the step buffer; the attention runs on the GPU.
                        // Beyond the dense range of the selector (nv > IDX_TOP_BLOCKS) the block
                        // scores, the top-512 block selection and the position list are computed
                        // here as well, so the attention kernel only ever walks 2048 + 3 rows.
                        uint16_t * d_k_step = d_qsa_kv_step + static_cast<size_t>(qi) * 2 * KV1_BYTES / sizeof(uint16_t);
                        uint16_t * d_v_step = d_k_step + N_KV_HEADS * HEAD_DIM;
                        gpu::launch_qsa_prep_pack_t1(
                            q_compute, d_qsa_qkv_raw, d_qsa_qkv_raw + Q_RAW_ROWS, d_qsa_qkv_raw + Q_RAW_ROWS + KV_RAW_ROWS,
                            dl.attn_q_norm, dl.attn_k_norm, d_pq, d_pg, d_pk, d_pv,
                            need_idx_q ? d_idx_qk_raw : nullptr, d_idx_qk_raw + IDX_HEADS * IDX_DIM,
                            dl.indexer_q_norm, dl.indexer_k_norm,
                            d_qsa_tail_k_raw[qi], d_qsa_pooled_k[qi], 0, d_g_pos, d_mrope_delta);
                        gpu::launch_qsa_kv_fanout_t1(
                            q_compute, d_pk, d_pv, d_qsa_k_stage[qi], d_qsa_v_stage[qi],
                            d_k_step, d_v_step, 0, d_g_pos, qsa_stage_rows);
                        if (sparse) {
                            // Sparse selection: nv is read from d_g_pos inside the kernels (up to 256K).
                            gpu::launch_qsa_indexer_score_t1(
                                q_compute, d_idx_qk_raw, d_qsa_pooled_k[qi], d_qsa_sel_scores,
                                max_blocks, 0, d_g_pos);
                            gpu::launch_qsa_select_blocks_t1(
                                q_compute, d_qsa_sel_scores, d_qsa_sel_blocks,
                                d_qsa_sel_pos, d_qsa_sel_n, 0, d_g_pos);
                            gpu::QsaKvSource kv{};
                            kv.k_stage = d_qsa_k_stage[qi]; kv.v_stage = d_qsa_v_stage[qi];
                            kv.stage_rows = qsa_stage_rows;
                            kv.k_pages = d_qsa_k_pages[qi]; kv.v_pages = d_qsa_v_pages[qi];
                            kv.cur_n = 1; kv.cur_pos_dev = d_g_pos;
                            kv.cur_k0 = d_pk; kv.cur_v0 = d_pv;
                            kv = with_hcache(kv, qi);
                            gpu::launch_qsa_host_cache_fill<1>(q_compute, d_qsa_sel_blocks, d_g_pos, kv,
                                                               d_qsa_hc_k[qi], d_qsa_hc_v[qi], d_qsa_hc_tags[qi]);
                            gpu::launch_qsa_sparse_attn<1>(
                                q_compute, d_pq, nullptr, kv, d_qsa_sel_pos, d_qsa_sel_n,
                                d_qsa_part_o, d_qsa_part_ml);
                            gpu::launch_qsa_sparse_merge<1>(
                                q_compute, d_qsa_part_o, d_qsa_part_ml, d_pg, nullptr, d_qsa_kqv_out, d_qsa_kqv_q8);
                        } else {
                            gpu::launch_qsa_decode_attn_split_t1<>(
                                q_compute, d_pq, d_qsa_k_stage[qi], d_qsa_v_stage[qi],
                                d_qsa_part_o, d_qsa_part_ml, 0, d_g_pos);
                            gpu::launch_qsa_decode_attn_merge_t1<>(
                                q_compute, d_qsa_part_o, d_qsa_part_ml, d_pg, d_qsa_kqv_out, d_qsa_kqv_q8);
                        }
                        if (sparse && qsa_selfcheck()) {
                            // Numeric gate (QWEN4_QSA_SELFCHECK=1): the package, the indexer query
                            // and the attention output of this layer go to host ring buffers that
                            // run_graph_step compares against qsa_sparse_gqa_cpu.
                            q_compute.memcpy(h_sc_pkg[qi], d_qsa_d2h_pkg, QSA_PKG);
                            q_compute.memcpy(h_sc_idxq[qi], d_idx_qk_raw,
                                             static_cast<size_t>(IDX_HEADS) * IDX_DIM * sizeof(float));
                            q_compute.memcpy(h_sc_out[qi], d_qsa_kqv_out,
                                             static_cast<size_t>(N_Q_HEADS) * HEAD_DIM * sizeof(float));
                        }
                    }
                    mm_q8_soa_t1(
                        dl.attn_output, N_Q_HEADS * HEAD_DIM, D_MODEL, d_qsa_kqv_q8, d_block_out);
                }
                // Feed-forward-side mix.
                hc_mix_fused_t1(d_res_hc, d_block_out, nullptr, d_hc_inject,
                                dl.hc_ffn_norm, dl.hc_ffn_down_inject, dl.hc_ffn_up,
                                true, d_hc_mixed, d_hc_mixed_q8, d_hc_inject, NT);
                dbg_copy(il == 0 ? "l0_mixed" : (il == 1 ? "l1_mixed" : "none"), d_hc_mixed);
                // MoE: router -> package to the host -> shared expert and cache hits -> CPU experts.
                if (!fast_disabled("routerf32")) {
                    gpu::launch_matmul_f32_fast<NT>(q_compute, dl.ffn_gate_inp, D_MODEL, N_EXPERTS + 1,
                                                    d_hc_mixed, d_moe_logits);
                } else {
                    gpu::launch_matmul(q_compute, GGMLType::F32, dl.ffn_gate_inp, D_MODEL, N_EXPERTS + 1,
                                       d_hc_mixed, D_MODEL, d_moe_logits, N_EXPERTS + 1, NT);
                }
                gpu::launch_moe_router_top8_strata_t1<NT>(
                    q_compute, d_moe_logits, d_hc_mixed, d_slot_ptrs, il, gpu::SlotPtrUpdates{},
                    d_hit_plan, d_moe_ctrl_pkg, d_g_replay);
                q_compute.memcpy(h_g_pkg[il], d_moe_ctrl_pkg, CTRL_BYTES);
                gpu::launch_host_flag_set(q_compute, h_g_ready[il]);
                moe_hit_gate_up<NT>(dl.ffn_gate_shexp, dl.ffn_up_shexp, d_hit_plan, d_hc_mixed_q8, d_shexp_hidden_q8, d_hit_hidden_q8);
                moe_hit_down<NT>(dl.ffn_down_shexp, d_shexp_hidden_q8, d_moe_logits + N_EXPERTS, d_hit_plan, d_hit_hidden_q8, d_block_out);
                const bool fuse_wait_this = !dbg_t && !fast_disabled("hcwait") && !fast_disabled("hc") && (il >= PLE_LAYER);
                if (!fuse_wait_this) {
                    gpu::launch_host_wait_add_f32(q_compute, d_block_out, h_g_rows[il], h_g_flag[il],
                                                  G_SPIN_BOUND, h_g_spins[il], h_g_tmo[il], D_MODEL);
                }
                dbg_copy(il == 0 ? "l0_moe" : "none", d_block_out);
                dbg_layer_copy(il, "_moe", d_block_out);
                if (il == 0) {
                    // Layer 1 (PLE) reads the updated residual stream before the next mix.
                    gpu::launch_hc_combine_add_t1(q_compute, d_res_hc, d_block_out, nullptr, d_hc_inject);
                    dbg_copy("l0_res", d_res_hc);
                }
            }
            {
                const bool fuse_wait_last = !dbg_t && !fast_disabled("hcwait") && !fast_disabled("hc");
                hc_mix_fused_t1(d_res_hc, d_block_out,
                                fuse_wait_last ? h_g_rows[N_LAYERS - 1] : nullptr, d_hc_inject,
                                d_output_hc_norm, d_output_hc_down, d_output_hc_up,
                                false, d_hc_mixed, d_hc_mixed_q8, nullptr, NT,
                                fuse_wait_last ? h_g_flag[N_LAYERS - 1] : nullptr,
                                G_SPIN_BOUND,
                                fuse_wait_last ? h_g_spins[N_LAYERS - 1] : nullptr,
                                fuse_wait_last ? h_g_tmo[N_LAYERS - 1] : nullptr);
            }
            if (lm_head_q4) mm_t1<GGMLType::Q4_K>(d_output, D_MODEL, VOCAB_SIZE, d_hc_mixed_q8, d_logits);
            else mm_t1<GGMLType::Q6_K>(d_output, D_MODEL, VOCAB_SIZE, d_hc_mixed_q8, d_logits);
            // Greedy decoding needs five tokens, not a megabyte of logits.
            gpu::launch_topk5_f32(q_compute, d_logits, VOCAB_SIZE, d_g_topk, G_TOPK_CHUNKS);
            q_compute.memcpy(h_g_topk, d_g_topk, static_cast<size_t>(G_TOPK_CHUNKS) * 5 * sizeof(gpu::TopKEntry));
            if (!qsa_gpu_off()) {
                // One D2H for the K/V of every sparse-attention layer of this token: the host
                // KV cache (used by the verification graph and the launch-by-launch paths) is
                // refreshed from it after the graph has run.
                q_compute.memcpy(h_qsa_kv_step, d_qsa_kv_step,
                                 static_cast<size_t>(N_QSA_LAYERS) * 2 * N_KV_HEADS * HEAD_DIM * sizeof(uint16_t));
            }
            g.end_recording();
            out.reset(new ExecGraph(g.finalize()));
            return true;
        } catch (const std::exception & e) {
            err = std::string("recording the decode command graph failed: ") + e.what();
            return false;
        }
    }

    bool record_decode_graph_pair(std::string & err, bool sparse = false) {
        std::unique_ptr<ExecGraph> & main = sparse ? g_exec_sparse : g_exec;
        std::unique_ptr<ExecGraph> & alt  = sparse ? g_exec_sparse_alt : g_exec_alt;
        float *& ple_main = sparse ? g_ple_main_sparse : g_ple_main;
        if (!record_decode_graph(err, main, sparse)) return false;
        // Without MTP there is no rejection and d_first_ple_hist / d_first_ssm were never
        // allocated: do not bake null state pointers into a mirror that cannot be reached.
        if (!d_first_ple_hist) return true;
        ple_main = d_ple_conv_hist;
        std::swap(d_ple_conv_hist, d_first_ple_hist);
        d_recr_ssm_state.swap(d_first_ssm);
        const bool ok = record_decode_graph(err, alt, sparse);
        std::swap(d_ple_conv_hist, d_first_ple_hist);
        d_recr_ssm_state.swap(d_first_ssm);
        return ok;
    }

    // The host half of a sparse-attention layer for the command graph (see qsa_layer_gpu):
    // the package has landed in h_g_qpkg[qi]; the attention runs on the CPU state and the
    // result goes back through the pinned q8 buffer the graph reads after its wait kernel.
    // Returns false when the GPU's wait for this attention result had already been given up:
    // the step is then inconsistent and must not be continued (see run_graph_step).
    bool graph_qsa_host(Qwen4State & host_state, int32_t qi, int32_t start_pos) {
        if (!host_wait_flag(h_g_qready[qi], h_g_qtmo[qi])) return false;
        const uint8_t * pkg = h_g_qpkg[qi];
        constexpr size_t Q1_BYTES  = static_cast<size_t>(N_Q_HEADS) * HEAD_DIM * sizeof(float);
        constexpr size_t KV1_BYTES = static_cast<size_t>(N_KV_HEADS) * HEAD_DIM * sizeof(uint16_t);
        const float *    h_q  = reinterpret_cast<const float *>(pkg);
        const float *    h_g  = reinterpret_cast<const float *>(pkg + Q1_BYTES);
        const uint16_t * h_kf = reinterpret_cast<const uint16_t *>(pkg + 2 * Q1_BYTES);
        const uint16_t * h_vf = reinterpret_cast<const uint16_t *>(pkg + 2 * Q1_BYTES + KV1_BYTES);
        auto & qsa_st = host_state.qsa[qi];
        std::memcpy(qsa_st.ensure_k_slot(start_pos), h_kf, KV1_BYTES);
        std::memcpy(qsa_st.ensure_v_slot(start_pos), h_vf, KV1_BYTES);
        qsa_sparse_gqa_cpu(qsa_st, start_pos, h_q, h_g, nullptr, nullptr, h_qsa_kqv,
                           host_state.scratch.idx_scores, host_state.scratch.idx_sel_pos);
        gpu::quantize_row_q8_1_host(h_qsa_kqv, h_qsa_kqv_q8, N_Q_HEADS * HEAD_DIM);
        host_publish();
        host_flag_raise(h_g_qflag[qi]);
        return true;
    }

    // One decode token through the recorded graph, plus the host work the graph waits for.
    void run_graph_step(Qwen4State & host_state, int32_t token, float * out_logits, ForwardCapture & capture) {
        using clk = std::chrono::steady_clock;
        const auto us = [](clk::time_point a, clk::time_point b) {
            return std::chrono::duration<double, std::micro>(b - a).count();
        };
        const int32_t start_pos = host_state.n_pos;
        const auto t_pre = clk::now();

        // Inputs the graph reads from memory.
        const size_t emb_row_bytes = (static_cast<size_t>(D_MODEL) / 256) * sizeof(BlockQ5_K);
        dequantize_row(GGMLType::Q5_K,
                       weights->token_embd.data + static_cast<size_t>(token) * emb_row_bytes,
                       h_emb_pin, D_MODEL);
        float * h_ple = host_state.scratch.ple_emb.data();
        ple_hash_and_gather(*weights, host_state.ple, &token, 1, h_ple);
        std::memcpy(h_ple_pin, h_ple, static_cast<size_t>(PLE_EMB_DIM) * sizeof(float));
        *h_g_pos_p  = start_pos;
        *h_g_ring_p = recr_conv_ring_pos[0];
        // Every swap decided up to two steps ago is in the table from now on, and nothing younger.
        if (promo_batch >= 2) {
            const uint64_t visible = promo_batch - 2;
            promo_wait_batch(visible);
            promo_apply_upto(visible);
        }
        for (int32_t il = 0; il < N_LAYERS; ++il) {
            std::memset(h_g_flag[il], 0, 64 * sizeof(uint32_t));
            std::memset(h_g_ready[il], 0, 16 * sizeof(uint32_t));
            std::memset(h_g_spins[il], 0, 16 * sizeof(uint32_t));
            std::memset(h_g_tmo[il], 0, 16 * sizeof(uint32_t));
        }
        for (int32_t qi = 0; qi < N_QSA_LAYERS; ++qi) {
            std::memset(h_g_qready[qi], 0, 16 * sizeof(uint32_t));
            std::memset(h_g_qflag[qi], 0, 16 * sizeof(uint32_t));
            std::memset(h_g_qspins[qi], 0, 16 * sizeof(uint32_t));
            std::memset(h_g_qtmo[qi], 0, 16 * sizeof(uint32_t));
        }
        host_publish();
        if (h_g_replay) {
            const auto it = replay_table.find(current_fwd_id);
            if (it == replay_table.end()) {
                std::fflush(stdout);
                std::fprintf(stderr, "ERROR: the routing replay file has no entry for decode step %lld\n",
                             static_cast<long long>(current_fwd_id));
                throw std::runtime_error("routing replay entry missing");
            }
            std::memcpy(h_g_replay, it->second.data(), static_cast<size_t>(N_LAYERS * N_EXPERTS_USED) * sizeof(int32_t));
            h_g_replay[N_LAYERS * N_EXPERTS_USED] = 1;
            q_compute.memcpy(d_g_replay, h_g_replay, static_cast<size_t>(G_REPLAY_WORDS) * sizeof(int32_t));
        }
        if (slot_ptrs_full_sync_needed) {
            q_compute.memcpy(d_slot_ptrs, h_slot_ptrs, static_cast<size_t>(N_LAYERS) * N_EXPERTS * sizeof(uint8_t *));
            slot_ptrs_full_sync_needed = false;
        }
        decode_ptr_updates.count = 0;
        g_promo_jobs.clear();
        adapt_promo_k(1);
        token_promos = 0;
        // Aged frequency: hit counters decay by half every few tokens.
        if (current_fwd_id % PROMO_AGING_TOKENS == 0) {
            for (auto & sm : slots) {
                if (sm.state == SlotState::READY && sm.layer >= 0 && sm.exp >= 0 && sm.freq > 0) {
                    profile_counts[sm.layer][sm.exp] += sm.freq;
                }
                sm.freq >>= 1;
            }
            if (!expert_profile_path.empty() && current_fwd_id >= profile_last_save_fwd + 1000) {
                profile_last_save_fwd = current_fwd_id;
                save_expert_profile();
            }
        }
        if (promo_window() > 0 && current_fwd_id % promo_window() == 0) {
            std::memset(miss_freq, 0, sizeof(miss_freq));
        }

        if (!qsa_gpu_off()) {
            // Sync VRAM stage [0, min(start_pos, qsa_stage_rows)) and lazy pinned host pages
            // [qsa_stage_rows, start_pos) so sparse decode works seamlessly up to 256K.
            for (int32_t qi = 0; qi < N_QSA_LAYERS; ++qi) {
                if (!qsa_kv_sync(host_state, qi, start_pos)) {
                    throw std::runtime_error("the KV cache of the sparse attention could not be synced");
                }
            }
        }

        const auto t0 = clk::now();
        // Beyond the dense range of the selector the sparse graph is the one that attends over
        // the GPU-built position list; it is recorded lazily, the first time a step needs it.
        const bool want_sparse = !qsa_gpu_off() && qsa_sel_gpu() &&
                                 !qsa_dense_fits(start_pos + 1, qsa_stage_rows);
        if (want_sparse && !g_sparse_recorded) {
            // Recording needs an idle queue and the full state of the engine, so it happens
            // here, between two steps, and only once.
            q_compute.wait_and_throw();
            std::string rerr;
            // The self-check ring buffers are the destinations of copies inside the recorded
            // graph, so they have to exist before it is recorded.
            if (qsa_selfcheck()) selfcheck_alloc();
            if (!record_decode_graph_pair(rerr, true)) {
                throw std::runtime_error("recording the sparse decode command graph failed: " + rerr);
            }
            g_sparse_recorded = true;
        }
        const bool use_sparse = want_sparse && g_sparse_recorded;
        ExecGraph & graph = use_sparse
            ? ((g_exec_sparse_alt && d_ple_conv_hist != g_ple_main_sparse) ? *g_exec_sparse_alt : *g_exec_sparse)
            : ((g_exec_alt && d_ple_conv_hist != g_ple_main) ? *g_exec_alt : *g_exec);
        auto ev = host_graphs.submit(graph);
        st.graph_pre_ms += us(t_pre, t0) * 1e-3;
        const auto t1 = clk::now();

        // The host half of the step, in queue order.
        double moe_us = 0.0, qsa_us = 0.0;
        // Once a wait kernel has been given up on, the step is wrong from that layer on: no
        // more CPU work is done for it, only the remaining flags are raised at once so the graph
        // runs out quickly, and the step is reported as failed instead of yielding a token.
        int32_t qi = 0;
        bool    failed = false;
        int32_t failed_layer = -1;
        const char * failed_what = nullptr;
        clk::time_point t_mark = t1;
        for (int32_t il = 0; il < N_LAYERS; ++il) {
            if (!is_recr_layer(il)) {
                const auto ta = clk::now();
                if (!qsa_gpu_off()) {
                    // The attention of this layer ran on the GPU inside the graph.
                } else if (!failed) {
                    if (!graph_qsa_host(host_state, qi, start_pos)) {
                        failed = true; failed_layer = il; failed_what = "the sparse attention";
                    }
                } else {
                    host_publish();
                    host_flag_raise(h_g_qflag[qi]);
                }
                ++qi;
                qsa_us += us(ta, clk::now());
            }
            const auto tb = clk::now();
            if (failed) {
                host_publish();
                host_flag_raise(h_g_flag[il]);
                continue;
            }
            if (fault_inject() == Fault::LateHost && current_fwd_id == 5 && il == 5) {
                // Fault injection (QWEN4_FAULT_INJECT=late_host): stall the host past the spin bound.
                std::this_thread::sleep_for(std::chrono::milliseconds(1300));
            }
            if (!host_wait_flag(h_g_ready[il], h_g_tmo[il])) {
                failed = true; failed_layer = il; failed_what = "the CPU experts";
                host_publish();
                host_flag_raise(h_g_flag[il]);
                continue;
            }
            st.graph_layer_us[il] += us(t_mark, clk::now());
            moe_host_service(il, pending_promo_il, pending_promo_e);
            // Rows first, flag last: the wait kernel reads the rows after it has seen the flag.
            // Encode bitmask so zero-miss layers skip all PCIe reads of h_g_rows[il].
            {
                const int32_t n_misses = reinterpret_cast<const int32_t *>(h_g_pkg[il] + 68)[0];
                if (n_misses > 0) host_publish();
                host_flag_raise_val(h_g_flag[il], 0x80u | (n_misses > 0 ? 2u : 0u));
            }
            t_mark = clk::now();
            moe_us += us(tb, clk::now());
            // Every miss becomes a swap (up to the per-step quota), in routing order.
            {
                const int32_t   n_misses = reinterpret_cast<const int32_t *>(h_g_pkg[il] + 68)[0];
                const int32_t * miss_ids = reinterpret_cast<const int32_t *>(h_g_pkg[il] + 72);
                for (int32_t m = 0; m < n_misses; ++m) graph_promotion(il, miss_ids[m]);
            }
            pending_promo_il = -1;
            pending_promo_e  = -1;
        }
        const auto t2 = clk::now();
        if (!failed) st.graph_layer_us[N_LAYERS] += us(t_mark, t2);
        ev.wait_and_throw();
        const auto t3 = clk::now();
        if (failed || promo_copy_failed()) {
            // The device state of the layers after the failure was computed from incomplete
            // input, so continuing would silently corrupt everything that follows.
            std::fflush(stdout);
            std::fprintf(stderr,
                         "ERROR: decode step %lld is inconsistent (the host was more than ~1 s late with %s "
                         "of layer %d, or a swap copy failed); the model state is unusable from here. "
                         "Stopping instead of emitting a wrong token. Re-run with --no-graph or without "
                         "other CPU/GPU jobs.\n",
                         static_cast<long long>(current_fwd_id), failed_what ? failed_what : "its input",
                         failed_layer);
            throw std::runtime_error("decode graph step failed");
        }
        if (!qsa_gpu_off()) {
            // The graph wrote the K/V of every sparse-attention layer of this token into
            // h_qsa_kv_step; bring the host KV cache (and pinned host pages if >= stage) up to date.
            constexpr size_t KV1_BYTES = static_cast<size_t>(N_KV_HEADS) * HEAD_DIM * sizeof(uint16_t);
            for (int32_t k = 0; k < N_QSA_LAYERS; ++k) {
                qsa_stage_written(k, start_pos, start_pos + 1);
                const uint16_t * src = h_qsa_kv_step + static_cast<size_t>(k) * 2 * N_KV_HEADS * HEAD_DIM;
                auto & qsa_st = host_state.qsa[k];
                std::memcpy(qsa_st.ensure_k_slot(start_pos), src, KV1_BYTES);
                std::memcpy(qsa_st.ensure_v_slot(start_pos), src + N_KV_HEADS * HEAD_DIM, KV1_BYTES);
                if (!qsa_kv_write_host_row(k, start_pos, src, src + QSA_KV_ROW)) {
                    throw std::runtime_error("allocating a sparse attention KV page failed");
                }
            }
            if (start_pos >= qsa_stage_rows) host_publish();
        }
        if (use_sparse && qsa_selfcheck()) {
            // The host KV cache now holds this token too: the reference can run.
            selfcheck_compare(host_state, start_pos);
        }
        if (capture.topk) {
            gpu::TopKEntry best[5];
            for (int k = 0; k < 5; ++k) best[k] = gpu::TopKEntry{0x7fffffff, -3.4e38f};
            for (int32_t i = 0; i < G_TOPK_CHUNKS * 5; ++i) {
                const gpu::TopKEntry e = h_g_topk[i];
                if (gpu::topk_better(e, best[4])) {
                    int k = 4;
                    while (k > 0 && gpu::topk_better(e, best[k - 1])) {
                        best[k] = best[k - 1];
                        --k;
                    }
                    best[k] = e;
                }
            }
            for (int k = 0; k < 5; ++k) {
                capture.topk->id[k]  = best[k].id;
                capture.topk->val[k] = best[k].val;
            }
            capture.topk_filled = true;
        } else {
            // A caller that wants the whole distribution pays one more copy.
            q_compute.memcpy(h_io_stage, d_logits, static_cast<size_t>(VOCAB_SIZE) * sizeof(float)).wait_and_throw();
            if (out_logits) std::memcpy(out_logits, h_io_stage, static_cast<size_t>(VOCAB_SIZE) * sizeof(float));
        }
        if (current_fwd_id == 2) dbg_flush("graph");

        for (int32_t & pos : recr_conv_ring_pos) pos = (pos + 1) & gpu::SSM_CONV_RING_MASK;
        ++st.graph_steps;
        st.graph_submit_ms += us(t0, t1) * 1e-3;
        st.graph_host_ms   += us(t1, t2) * 1e-3;
        st.graph_tail_ms   += us(t2, t3) * 1e-3;
        st.graph_moe_host_ms += moe_us * 1e-3;
        st.graph_qsa_host_ms += qsa_us * 1e-3;
        double wait_moe = 0.0, wait_qsa = 0.0;
        bool timed_out = false;
        for (int32_t il = 0; il < N_LAYERS; ++il) {
            wait_moe += h_g_spins[il][0];
            timed_out = timed_out || h_g_tmo[il][0] != 0;
        }
        for (int32_t k = 0; k < N_QSA_LAYERS; ++k) {
            wait_qsa += h_g_qspins[k][0];
            timed_out = timed_out || h_g_qtmo[k][0] != 0;
        }
        st.graph_wait_moe_ms += wait_moe * 1.43e-3;
        st.graph_wait_qsa_ms += wait_qsa * 1.43e-3;
        if (timed_out) {
            ++st.graph_timeouts;
            // The host only sees a timeout it slept through; one that hit while it was busy with
            // an earlier layer shows up here, after the graph has run on without those rows.
            std::fflush(stdout);
            std::fprintf(stderr,
                         "ERROR: a wait kernel of the decode graph gave up in step %lld: the host was more "
                         "than ~1 s late, the layer ran without its CPU experts and the model state is "
                         "unusable from here. Stopping instead of emitting a wrong token. Re-run with "
                         "--no-graph or without other CPU/GPU jobs.\n",
                         static_cast<long long>(current_fwd_id));
            throw std::runtime_error("decode graph wait kernel timed out");
        }

        // The graph is done, so no router can still reference the slot being rewritten; the
        // table upload of the next step already carries the evictions made above.
        promo_submit(g_promo_jobs);
        ghost_submit();
        st.graph_post_ms += us(t3, clk::now()) * 1e-3;
    }

    // ---------------- two-token verification step (MTP) as one command graph ----------------

    bool setup_verify_buffers(std::string & err) {
        auto alloc16 = [&](std::vector<uint32_t *> & v, int32_t n) {
            v.assign(n, nullptr);
            for (auto & p : v) {
                p = host_new<uint32_t>(16);
                if (p) std::memset(p, 0, 16 * sizeof(uint32_t));
            }
        };
        alloc16(h_v_ready, N_LAYERS);
        alloc16(h_v_flag, N_LAYERS);
        alloc16(h_v_spins, 2 * N_LAYERS);
        alloc16(h_v_tmo, 2 * N_LAYERS);
        alloc16(h_v_qready, N_QSA_LAYERS);
        alloc16(h_v_qflag, N_QSA_LAYERS);
        alloc16(h_v_qspins, N_QSA_LAYERS);
        alloc16(h_v_qtmo, N_QSA_LAYERS);
        h_v_pkg.assign(N_LAYERS, nullptr);
        h_v_rows.assign(N_LAYERS, nullptr);
        for (int32_t il = 0; il < N_LAYERS; ++il) {
            h_v_pkg[il]  = host_new<uint8_t>(2 * (gpu::CTRL_PKG_HDR_BYTES + D_MODEL * sizeof(float)));
            h_v_rows[il] = host_new<float>(2 * D_MODEL);
        }
        h_v_qpkg.assign(N_QSA_LAYERS, nullptr);
        for (int32_t qi = 0; qi < N_QSA_LAYERS; ++qi) {
            h_v_qpkg[qi] = host_new<uint8_t>(2 * QSA_PKG_BYTES);
        }
        d_v_qsa_pkg  = sycl::malloc_device<uint8_t>(2 * QSA_PKG_BYTES, q_compute);
        d_v_qsa_kv_step = sycl::malloc_device<uint16_t>(
            static_cast<size_t>(N_QSA_LAYERS) * 2 * 2 * N_KV_HEADS * HEAD_DIM, q_compute);
        h_v_qsa_kv_step = host_new<uint16_t>(
            static_cast<size_t>(N_QSA_LAYERS) * 2 * 2 * N_KV_HEADS * HEAD_DIM);
        h_v_kqv_gpu  = host_new<float>(2 * N_Q_HEADS * HEAD_DIM);
        h_v_pos_dbg  = host_new<int32_t>(2);
        d_v_pos      = sycl::malloc_device<int32_t>(2, q_compute);
        h_v_pos_p    = host_new<int32_t>(2);
        d_v_ring     = sycl::malloc_device<int32_t>(2, q_compute);
        h_v_ring_p   = host_new<int32_t>(2);
        d_v_replay   = sycl::malloc_device<int32_t>(G_REPLAY_WORDS, q_compute);
        h_v_replay_p = host_new<int32_t>(G_REPLAY_WORDS);
        q_compute.memset(d_v_replay, 0, static_cast<size_t>(G_REPLAY_WORDS) * sizeof(int32_t));
        h_v_emb_pin  = host_new<float>(2 * D_MODEL);
        h_v_ple_pin  = host_new<float>(2 * PLE_EMB_DIM);
        h_v_qkqv     = host_new<float>(2 * N_Q_HEADS * HEAD_DIM);
        h_v_qkqv_q8  = host_new<gpu::BlockQ8_1>(2 * (N_Q_HEADS * HEAD_DIM / 32));
        d_v_topk     = sycl::malloc_device<gpu::TopKEntry>(2 * G_TOPK_CHUNKS * 5, q_compute);
        h_v_topk     = host_new<gpu::TopKEntry>(2 * G_TOPK_CHUNKS * 5);
        bool ok = d_v_qsa_pkg && d_v_qsa_kv_step && h_v_qsa_kv_step && h_v_kqv_gpu && h_v_pos_dbg
                  && d_v_pos && h_v_pos_p && d_v_ring && h_v_ring_p && d_v_replay && h_v_replay_p;
        ok = ok && h_v_emb_pin && h_v_ple_pin && h_v_qkqv && h_v_qkqv_q8 && d_v_topk && h_v_topk;
        for (const auto * v : {&h_v_ready, &h_v_flag, &h_v_spins, &h_v_tmo, &h_v_qready, &h_v_qflag, &h_v_qspins, &h_v_qtmo}) {
            for (const uint32_t * p : *v) ok = ok && p;
        }
        for (const auto * p : h_v_pkg) ok = ok && p;
        for (const auto * p : h_v_rows) ok = ok && p;
        for (const auto * p : h_v_qpkg) ok = ok && p;
        if (!ok) {
            err = "sycl allocation failed for the verification-graph handshake buffers";
            return false;
        }
        return true;
    }

    void free_verify_buffers() {
        g2_exec.reset();
        g2_exec_alt.reset();
        g2_exec_sparse.reset();
        g2_exec_sparse_alt.reset();
        g2_ple_main = nullptr;
        g2_ple_main_sparse = nullptr;
        g2_sparse_recorded = false;
        for (auto * v : {&h_v_ready, &h_v_flag, &h_v_spins, &h_v_tmo, &h_v_qready, &h_v_qflag, &h_v_qspins, &h_v_qtmo}) {
            for (uint32_t *& p : *v) {
                host_free(p);
                p = nullptr;
            }
            v->clear();
        }
        for (auto * p : h_v_pkg) host_free(p);
        for (auto * p : h_v_rows) host_free(p);
        for (auto * p : h_v_qpkg) host_free(p);
        h_v_pkg.clear(); h_v_rows.clear(); h_v_qpkg.clear();
        auto free_dev = [&](auto *& p) { if (p) sycl::free(p, ctx); p = nullptr; };
        auto free_host = [&](auto *& p) { host_free(p); p = nullptr; };
        free_dev(d_v_qsa_pkg); free_dev(d_v_qsa_kv_step); free_dev(d_v_pos); free_dev(d_v_ring);
        free_dev(d_v_replay); free_dev(d_v_topk);
        free_host(h_v_qsa_kv_step); free_host(h_v_kqv_gpu); free_host(h_v_pos_dbg);
        free_host(h_v_pos_p); free_host(h_v_ring_p); free_host(h_v_replay_p); free_host(h_v_emb_pin);
        free_host(h_v_ple_pin); free_host(h_v_qkqv); free_host(h_v_qkqv_q8); free_host(h_v_topk);
    }

    // Records the two-token verification of the MTP head (tokens[0] is final, tokens[1] is the
    // draft). Same layer sequence as the single-token graph, with two rows: the hyper-connection
    // mixes, the PLE kernels, the router and the MoE hit kernels run once per row, the dense
    // projections run once for both rows. Token 1 is computed from the state after token 0, and
    // what a rejection of token 1 restores is written on the way (see reject_second_token).
    // Must be called on an idle queue.
    bool record_verify_graph(std::string & err, std::unique_ptr<ExecGraph> & out, bool sparse = false) {
        namespace syclx = sycl::ext::oneapi::experimental;
        try {
            syclx::command_graph<syclx::graph_state::modifiable> g(q_compute.get_context(), q_compute.get_device());
            g.begin_recording(q_compute);
            constexpr int32_t NT = 2;
            constexpr size_t Q1_BYTES  = static_cast<size_t>(N_Q_HEADS) * HEAD_DIM * sizeof(float);
            constexpr size_t KV1_BYTES = static_cast<size_t>(N_KV_HEADS) * HEAD_DIM * sizeof(uint16_t);
            constexpr size_t PKG_BYTES = 2 * Q1_BYTES + 2 * KV1_BYTES;
            constexpr size_t CTRL_BYTES = gpu::CTRL_PKG_HDR_BYTES + D_MODEL * sizeof(float);
            constexpr int32_t Q_RAW_ROWS    = N_Q_HEADS * HEAD_DIM * 2;
            constexpr int32_t KV_RAW_ROWS   = N_KV_HEADS * HEAD_DIM;
            constexpr int32_t TOTAL_QKV_ROW = Q_RAW_ROWS + 2 * KV_RAW_ROWS;
            constexpr size_t NS_FLOATS   = static_cast<size_t>(SSM_DT_RANK) * SSM_D_STATE * SSM_D_STATE;
            constexpr size_t HID_BLOCKS  = D_FF_SHEXP / 32;
            constexpr size_t KQV_BLOCKS  = static_cast<size_t>(N_Q_HEADS) * HEAD_DIM / 32;
            static_assert(PKG_BYTES == QSA_PKG_BYTES && D_FF_SHEXP == D_FF_EXP);

            q_compute.memcpy(d_emb, h_v_emb_pin, static_cast<size_t>(2) * D_MODEL * sizeof(float));
            q_compute.memcpy(d_ple_emb, h_v_ple_pin, static_cast<size_t>(2) * PLE_EMB_DIM * sizeof(float));
            q_compute.memcpy(d_v_pos, h_v_pos_p, 2 * sizeof(int32_t));
            q_compute.memcpy(d_v_ring, h_v_ring_p, 2 * sizeof(int32_t));
            gpu::launch_expand_emb_to_hc(q_compute, d_emb, d_res_hc, NT);
            for (int32_t il = 0; il < N_LAYERS; ++il) {
                const auto & dl = d_layers[il];
                if (il == PLE_LAYER) {
                    bf16_t2(dl.ple_key,   PLE_EMB_DIM, HC_DIM,  d_ple_emb, d_ple_key);
                    bf16_t2(dl.ple_value, PLE_EMB_DIM, D_MODEL, d_ple_emb, d_ple_val);
                    ple_rmsnorm(d_ple_key, dl.ple_norm_key,   d_ple_key, NT * HC_MULT, HC_MULT, D_MODEL);
                    ple_rmsnorm(d_res_hc,  dl.ple_norm_query, d_hc_xn,   NT * HC_MULT, HC_MULT, D_MODEL);
                    ple_gate(d_ple_key, d_hc_xn, d_ple_val, d_ple_gated, NT);
                    ple_rmsnorm(d_ple_gated, dl.ple_norm_conv, d_ple_normed, NT * HC_MULT, HC_MULT, D_MODEL);
                    // Both tokens in one launch; first_hist receives the history after token 0.
                    gpu::launch_ple_conv1d_silu_update_add(q_compute, d_ple_normed, dl.ple_conv1d, d_ple_conv_hist,
                                                           d_ple_gated, d_ple_conv_out, d_res_hc, NT, d_first_ple_hist);
                }
                const bool fuse_wait_prev = !fast_disabled("hcwait") && !fast_disabled("hc") && !fast_disabled("hccomb2") && (il > PLE_LAYER);
                hc_mix_fused_t1(d_res_hc, (il == 0 || il == PLE_LAYER) ? nullptr : d_block_out,
                                fuse_wait_prev ? h_v_rows[il - 1] : nullptr, d_hc_inject,
                                dl.hc_attn_norm, dl.hc_attn_down_inject, dl.hc_attn_up,
                                true, d_hc_mixed, d_hc_mixed_q8, d_hc_inject, NT,
                                fuse_wait_prev ? h_v_flag[il - 1] : nullptr,
                                G_SPIN_BOUND,
                                fuse_wait_prev ? h_v_spins[2 * (il - 1)] : nullptr,
                                fuse_wait_prev ? h_v_tmo[2 * (il - 1)] : nullptr);
                if (is_recr_layer(il)) {
                    const int32_t ri = recr_layer_index(il);
                    if (fast_disabled("t2")) {
                        gpu::launch_matmul_q8_1_batch<GGMLType::Q5_K>(
                            q_compute, dl.attn_qkv_gate, D_MODEL, SSM_QKV_GATE_ROWS, d_hc_mixed_q8, d_gdn_qkvz, SSM_QKV_GATE_ROWS, NT, true);
                        gpu::launch_matmul_q8_1_batch<GGMLType::Q8_0>(
                            q_compute, dl.ssm_beta_alpha, D_MODEL, 2 * SSM_DT_RANK, d_hc_mixed_q8, d_gdn_ba, 2 * SSM_DT_RANK, NT, true);
                    } else {
                        gpu::fast::launch_gdn_qkvz_ba_q8_t2_fast(
                            q_compute, dl.attn_qkv_gate, dl.ssm_beta_alpha, d_hc_mixed_q8, d_gdn_qkvz, d_gdn_ba);
                    }
                    if (!fast_disabled("gdn2")) {
                        gpu::launch_deltanet_conv_recurrent_t2(
                            q_compute, d_gdn_qkvz, d_gdn_ba,
                            dl.ssm_conv1d, dl.ssm_dt_bias, dl.ssm_a, dl.ssm_norm,
                            d_recr_conv_hist[ri], 0, d_recr_ssm_state[ri], d_first_ssm[ri],
                            d_gdn_attn_out, d_gdn_attn_q8, d_v_ring);
                    } else {
                        for (int32_t t = 0; t < NT; ++t) {
                            if (t == 1) {
                                // Token 0 is final either way: its recurrent state is what a rejection restores.
                                q_compute.memcpy(d_first_ssm[ri], d_recr_ssm_state[ri], NS_FLOATS * sizeof(float));
                            }
                            gpu::launch_deltanet_conv_recurrent_t1(
                                q_compute,
                                d_gdn_qkvz + static_cast<size_t>(t) * SSM_QKV_GATE_ROWS,
                                d_gdn_ba + static_cast<size_t>(t) * 2 * SSM_DT_RANK,
                                dl.ssm_conv1d, dl.ssm_dt_bias, dl.ssm_a, dl.ssm_norm,
                                d_recr_conv_hist[ri], 0, d_recr_ssm_state[ri],
                                d_gdn_attn_out + static_cast<size_t>(t) * SSM_VAL_DIM,
                                d_gdn_attn_q8 + static_cast<size_t>(t) * (SSM_VAL_DIM / 32), d_v_ring + t);
                        }
                    }
                    mm_q8_soa_t2(dl.ssm_out, SSM_VAL_DIM, D_MODEL, d_gdn_attn_q8, d_block_out);
                } else {
                    const int32_t qi = qsa_layer_index(il);
                    mm_q8_soa_t2(dl.attn_q, D_MODEL, TOTAL_QKV_ROW, d_hc_mixed_q8, d_qsa_qkv_raw);
                    const bool need_idx_q = sparse || fast_disabled("skipidxq");
                    if (need_idx_q) {
                        bf16_t2(dl.indexer_q_proj, D_MODEL, IDX_HEADS * IDX_DIM, d_hc_mixed, d_idx_q);
                    }
                    bf16_t2(dl.indexer_k_proj, D_MODEL, IDX_DIM, d_hc_mixed, d_idx_k_raw);
                    if (!fast_disabled("qsaprep2")) {
                        gpu::launch_qsa_prep_pack_t2(
                            q_compute, d_qsa_qkv_raw, dl.attn_q_norm, dl.attn_k_norm,
                            d_v_qsa_pkg, need_idx_q ? d_idx_q : nullptr, d_idx_k_raw,
                            dl.indexer_q_norm, dl.indexer_k_norm,
                            d_qsa_tail_k_raw[qi], d_qsa_pooled_k[qi], d_v_pos, d_mrope_delta);
                    } else {
                        for (int32_t t = 0; t < NT; ++t) {
                            uint8_t * pkg = d_v_qsa_pkg + static_cast<size_t>(t) * PKG_BYTES;
                            gpu::launch_qsa_prep_pack_t1(
                                q_compute,
                                d_qsa_qkv_raw + static_cast<size_t>(t) * TOTAL_QKV_ROW,
                                d_qsa_qkv_raw + static_cast<size_t>(t) * TOTAL_QKV_ROW + Q_RAW_ROWS,
                                d_qsa_qkv_raw + static_cast<size_t>(t) * TOTAL_QKV_ROW + Q_RAW_ROWS + KV_RAW_ROWS,
                                dl.attn_q_norm, dl.attn_k_norm,
                                reinterpret_cast<float *>(pkg),
                                reinterpret_cast<float *>(pkg + Q1_BYTES),
                                reinterpret_cast<uint16_t *>(pkg + 2 * Q1_BYTES),
                                reinterpret_cast<uint16_t *>(pkg + 2 * Q1_BYTES + KV1_BYTES),
                                need_idx_q ? (d_idx_q + static_cast<size_t>(t) * IDX_HEADS * IDX_DIM) : nullptr,
                                d_idx_k_raw + static_cast<size_t>(t) * IDX_DIM,
                                dl.indexer_q_norm, dl.indexer_k_norm,
                                d_qsa_tail_k_raw[qi], d_qsa_pooled_k[qi], 0, d_v_pos + t);
                        }
                    }
                    if (qsa_gpu_off()) {
                        // The attention of both positions runs on the host: packages -> ready -> wait.
                        q_compute.memcpy(h_v_qpkg[qi], d_v_qsa_pkg, NT * PKG_BYTES);
                        gpu::launch_host_flag_wait_ready(q_compute, h_v_qflag[qi], G_SPIN_BOUND,
                                                         h_v_qspins[qi], h_v_qtmo[qi], h_v_qready[qi]);
                        q_compute.memcpy(d_qsa_kqv_q8, h_v_qkqv_q8, NT * KQV_BLOCKS * sizeof(gpu::BlockQ8_1));
                    } else {
                        // Both query rows attend over the device stage in one split-KV kernel;
                        // token 0 does not see key p+1. No host round trip, no wait kernel.
                        // The K/V of both tokens goes to rows d_v_pos[0] / d_v_pos[1] of the
                        // stage the attention reads, and to this layer's slot of the step
                        // buffer that goes back to the host.
                        uint16_t * d_k_step = d_v_qsa_kv_step
                            + static_cast<size_t>(qi) * 2 * 2 * N_KV_HEADS * HEAD_DIM;
                        const uint16_t * cur_k0 = reinterpret_cast<const uint16_t *>(d_v_qsa_pkg + 2 * Q1_BYTES);
                        const uint16_t * cur_v0 = reinterpret_cast<const uint16_t *>(d_v_qsa_pkg + 2 * Q1_BYTES + KV1_BYTES);
                        const uint16_t * cur_k1 = reinterpret_cast<const uint16_t *>(d_v_qsa_pkg + PKG_BYTES + 2 * Q1_BYTES);
                        const uint16_t * cur_v1 = reinterpret_cast<const uint16_t *>(d_v_qsa_pkg + PKG_BYTES + 2 * Q1_BYTES + KV1_BYTES);
                        gpu::launch_qsa_kv_fanout_t2(
                            q_compute, cur_k0, cur_v0, cur_k1, cur_v1,
                            d_qsa_k_stage[qi], d_qsa_v_stage[qi],
                            d_k_step, d_k_step + N_KV_HEADS * HEAD_DIM, d_v_pos, qsa_stage_rows,
                            d_qsa_k_pages[qi], d_qsa_v_pages[qi], d_qsa_vram_rows, kv_i8_on, kv_v4_on);
                        if (sparse) {
                            gpu::launch_qsa_indexer_score_t2(
                                q_compute, d_idx_q, d_qsa_pooled_k[qi], d_qsa_sel_scores,
                                max_blocks, max_blocks, d_v_pos);
                            gpu::launch_qsa_select_blocks_radix<2>(
                                q_compute, d_qsa_sel_scores, max_blocks,
                                d_qsa_sel_blocks, d_qsa_sel_pos, d_qsa_sel_n, 0, d_v_pos);
                            gpu::QsaKvSource kv{};
                            kv.k_stage = d_qsa_k_stage[qi]; kv.v_stage = d_qsa_v_stage[qi];
                            kv.stage_rows = qsa_stage_rows;
                            kv.k_pages = d_qsa_k_pages[qi]; kv.v_pages = d_qsa_v_pages[qi];
                            kv.cur_n = 2; kv.cur_pos_dev = d_v_pos;
                            kv.cur_k0 = cur_k0; kv.cur_v0 = cur_v0;
                            kv.cur_k1 = cur_k1; kv.cur_v1 = cur_v1;
                            kv = with_hcache(kv, qi);
                            gpu::launch_qsa_host_cache_fill<2>(q_compute, d_qsa_sel_blocks, d_v_pos, kv,
                                                               d_qsa_hc_k[qi], d_qsa_hc_v[qi], d_qsa_hc_tags[qi]);
                            gpu::launch_qsa_sparse_attn<2>(
                                q_compute,
                                reinterpret_cast<const float *>(d_v_qsa_pkg),
                                reinterpret_cast<const float *>(d_v_qsa_pkg + PKG_BYTES),
                                kv, d_qsa_sel_pos, d_qsa_sel_n, d_qsa_part_o, d_qsa_part_ml);
                            gpu::launch_qsa_sparse_merge<2>(
                                q_compute, d_qsa_part_o, d_qsa_part_ml,
                                reinterpret_cast<const float *>(d_v_qsa_pkg + Q1_BYTES),
                                reinterpret_cast<const float *>(d_v_qsa_pkg + PKG_BYTES + Q1_BYTES),
                                d_qsa_kqv_out, d_qsa_kqv_q8);
                        } else {
                            gpu::launch_qsa_verify_attn_split_t2(
                                q_compute,
                                reinterpret_cast<const float *>(d_v_qsa_pkg),
                                reinterpret_cast<const float *>(d_v_qsa_pkg + PKG_BYTES),
                                d_qsa_k_stage[qi], d_qsa_v_stage[qi],
                                d_qsa_part_o, d_qsa_part_ml, 0, d_v_pos);
                            gpu::launch_qsa_verify_attn_merge_t2<>(
                                q_compute, d_qsa_part_o, d_qsa_part_ml,
                                reinterpret_cast<const float *>(d_v_qsa_pkg + Q1_BYTES),
                                reinterpret_cast<const float *>(d_v_qsa_pkg + PKG_BYTES + Q1_BYTES),
                                d_qsa_kqv_out, d_qsa_kqv_q8);
                        }
                    }
                    mm_q8_soa_t2(dl.attn_output, N_Q_HEADS * HEAD_DIM, D_MODEL, d_qsa_kqv_q8, d_block_out);
                }
                hc_mix_fused_t1(d_res_hc, d_block_out, nullptr, d_hc_inject,
                                dl.hc_ffn_norm, dl.hc_ffn_down_inject, dl.hc_ffn_up,
                                true, d_hc_mixed, d_hc_mixed_q8, d_hc_inject, NT);
                if (!fast_disabled("routerf32")) {
                    gpu::launch_matmul_f32_fast<NT>(q_compute, dl.ffn_gate_inp, D_MODEL, N_EXPERTS + 1,
                                                    d_hc_mixed, d_moe_logits);
                } else {
                    gpu::launch_matmul(q_compute, GGMLType::F32, dl.ffn_gate_inp, D_MODEL, N_EXPERTS + 1,
                                       d_hc_mixed, D_MODEL, d_moe_logits, N_EXPERTS + 1, NT);
                }
                if (h_g_replay) {
                    for (int32_t t = 0; t < NT; ++t) {
                        gpu::launch_moe_router_top8_strata_t1<1>(
                            q_compute, d_moe_logits + static_cast<size_t>(t) * (N_EXPERTS + 1),
                            d_hc_mixed + static_cast<size_t>(t) * D_MODEL, d_slot_ptrs, il, gpu::SlotPtrUpdates{},
                            d_hit_plan + t, d_moe_ctrl_pkg + static_cast<size_t>(t) * CTRL_BYTES,
                            t == 0 ? d_g_replay : d_v_replay);
                    }
                } else {
                    gpu::launch_moe_router_top8_strata_t1<NT>(
                        q_compute, d_moe_logits, d_hc_mixed, d_slot_ptrs, il, gpu::SlotPtrUpdates{},
                        d_hit_plan, d_moe_ctrl_pkg, nullptr);
                }
                q_compute.memcpy(h_v_pkg[il], d_moe_ctrl_pkg, NT * CTRL_BYTES);
                gpu::launch_host_flag_set(q_compute, h_v_ready[il]);
                if (!fast_disabled("moehit2")) {
                    // Both tokens in one launch: the same per-row arithmetic, but the work of
                    // the second token is resident while the first still runs.
                    moe_hit_gate_up<NT>(dl.ffn_gate_shexp, dl.ffn_up_shexp, d_hit_plan,
                                        d_hc_mixed_q8, d_shexp_hidden_q8, d_hit_hidden_q8);
                    moe_hit_down<NT>(dl.ffn_down_shexp, d_shexp_hidden_q8,
                                     d_moe_logits + N_EXPERTS, d_hit_plan, d_hit_hidden_q8, d_block_out);
                } else {
                    for (int32_t t = 0; t < NT; ++t) {
                        moe_hit_gate_up<1>(dl.ffn_gate_shexp, dl.ffn_up_shexp, d_hit_plan + t,
                                           d_hc_mixed_q8 + static_cast<size_t>(t) * (D_MODEL / 32),
                                           d_shexp_hidden_q8 + static_cast<size_t>(t) * HID_BLOCKS,
                                           d_hit_hidden_q8 + static_cast<size_t>(t) * N_EXPERTS_USED * HID_BLOCKS);
                        moe_hit_down<1>(dl.ffn_down_shexp, d_shexp_hidden_q8 + static_cast<size_t>(t) * HID_BLOCKS,
                                        d_moe_logits + static_cast<size_t>(t) * (N_EXPERTS + 1) + N_EXPERTS,
                                        d_hit_plan + t,
                                        d_hit_hidden_q8 + static_cast<size_t>(t) * N_EXPERTS_USED * HID_BLOCKS,
                                        d_block_out + static_cast<size_t>(t) * D_MODEL);
                    }
                }
                const bool fuse_wait_this = !fast_disabled("hcwait") && !fast_disabled("hc") && !fast_disabled("hccomb2") && (il >= PLE_LAYER);
                if (!fuse_wait_this) {
                    gpu::launch_host_wait_add2_f32(q_compute, d_block_out, d_block_out + D_MODEL,
                                                   h_v_rows[il], h_v_rows[il] + D_MODEL, h_v_flag[il],
                                                   G_SPIN_BOUND, h_v_spins[2 * il], h_v_spins[2 * il + 1],
                                                   h_v_tmo[2 * il], h_v_tmo[2 * il + 1], D_MODEL);
                }
                if (il == 0) {
                    // Layer 1 (PLE) reads the updated residual stream before the next mix.
                    gpu::launch_hc_combine_add(q_compute, d_res_hc, d_block_out, d_hc_inject, NT);
                }
            }
            {
                const bool fuse_wait_last = !fast_disabled("hcwait") && !fast_disabled("hc") && !fast_disabled("hccomb2");
                hc_mix_fused_t1(d_res_hc, d_block_out,
                                fuse_wait_last ? h_v_rows[N_LAYERS - 1] : nullptr, d_hc_inject,
                                d_output_hc_norm, d_output_hc_down, d_output_hc_up,
                                false, d_hc_mixed, d_hc_mixed_q8, nullptr, NT,
                                fuse_wait_last ? h_v_flag[N_LAYERS - 1] : nullptr,
                                G_SPIN_BOUND,
                                fuse_wait_last ? h_v_spins[2 * (N_LAYERS - 1)] : nullptr,
                                fuse_wait_last ? h_v_tmo[2 * (N_LAYERS - 1)] : nullptr);
            }
            if (lm_head_q4) mm_t2<GGMLType::Q4_K>(d_output, D_MODEL, VOCAB_SIZE, d_hc_mixed_q8, d_logits);
            else mm_t2<GGMLType::Q6_K>(d_output, D_MODEL, VOCAB_SIZE, d_hc_mixed_q8, d_logits);
            gpu::launch_topk5_f32_t2(q_compute, d_logits, VOCAB_SIZE, d_v_topk, G_TOPK_CHUNKS);
            q_compute.memcpy(h_v_topk, d_v_topk, static_cast<size_t>(NT) * G_TOPK_CHUNKS * 5 * sizeof(gpu::TopKEntry));
            if (!qsa_gpu_off()) {
                // One D2H for the K/V of both tokens of every sparse-attention layer: the host
                // KV cache (used by the launch-by-launch paths and by a later stage top-up) is
                // refreshed from it after the graph has run.
                q_compute.memcpy(h_v_qsa_kv_step, d_v_qsa_kv_step,
                                 static_cast<size_t>(N_QSA_LAYERS) * NT * 2 * N_KV_HEADS * HEAD_DIM * sizeof(uint16_t));
                if (std::getenv("QWEN4_QSA_SELFCHECK")) {
                    // Diagnostics only: the last layer's float KQV of both tokens and the
                    // position the graph ran at, compared with the host attention afterwards.
                    q_compute.memcpy(h_v_kqv_gpu, d_qsa_kqv_out, static_cast<size_t>(NT) * N_Q_HEADS * HEAD_DIM * sizeof(float));
                    q_compute.memcpy(h_v_pos_dbg, d_v_pos, 2 * sizeof(int32_t));
                }
            }
            g.end_recording();
            out.reset(new ExecGraph(g.finalize()));
            return true;
        } catch (const std::exception & e) {
            err = std::string("recording the verification command graph failed: ") + e.what();
            return false;
        }
    }

    bool record_verify_graph_pair(std::string & err, bool sparse = false) {
        std::unique_ptr<ExecGraph> & main = sparse ? g2_exec_sparse : g2_exec;
        std::unique_ptr<ExecGraph> & alt  = sparse ? g2_exec_sparse_alt : g2_exec_alt;
        float *& ple_main = sparse ? g2_ple_main_sparse : g2_ple_main;
        if (!record_verify_graph(err, main, sparse)) return false;
        ple_main = d_ple_conv_hist;
        std::swap(d_ple_conv_hist, d_first_ple_hist);
        d_recr_ssm_state.swap(d_first_ssm);
        const bool ok = record_verify_graph(err, alt, sparse);
        std::swap(d_ple_conv_hist, d_first_ple_hist);
        d_recr_ssm_state.swap(d_first_ssm);
        return ok;
    }

    // Host half of the sparse attention of the verification step: both packages have landed in
    // h_v_qpkg[qi]; position start_pos is attended first, its K/V slot is filled before position
    // start_pos + 1 is attended. Returns false when the GPU had already given up on this layer.
    bool verify_qsa_host(Qwen4State & host_state, int32_t qi, int32_t start_pos) {
        if (!host_wait_flag(h_v_qready[qi], h_v_qtmo[qi])) return false;
        constexpr size_t Q1_BYTES  = static_cast<size_t>(N_Q_HEADS) * HEAD_DIM * sizeof(float);
        constexpr size_t KV1_BYTES = static_cast<size_t>(N_KV_HEADS) * HEAD_DIM * sizeof(uint16_t);
        constexpr size_t PKG_BYTES = 2 * Q1_BYTES + 2 * KV1_BYTES;
        constexpr int32_t KQV = N_Q_HEADS * HEAD_DIM;
        auto & qsa_st = host_state.qsa[qi];
        for (int32_t t = 0; t < 2; ++t) {
            const uint8_t * pkg = h_v_qpkg[qi] + static_cast<size_t>(t) * PKG_BYTES;
            const float *    h_q  = reinterpret_cast<const float *>(pkg);
            const float *    h_g  = reinterpret_cast<const float *>(pkg + Q1_BYTES);
            const uint16_t * h_kf = reinterpret_cast<const uint16_t *>(pkg + 2 * Q1_BYTES);
            const uint16_t * h_vf = reinterpret_cast<const uint16_t *>(pkg + 2 * Q1_BYTES + KV1_BYTES);
            const int32_t pos = start_pos + t;
            std::memcpy(qsa_st.ensure_k_slot(pos), h_kf, KV1_BYTES);
            std::memcpy(qsa_st.ensure_v_slot(pos), h_vf, KV1_BYTES);
            qsa_sparse_gqa_cpu(qsa_st, pos, h_q, h_g, nullptr, nullptr,
                               h_v_qkqv + static_cast<size_t>(t) * KQV,
                               host_state.scratch.idx_scores, host_state.scratch.idx_sel_pos);
            gpu::quantize_row_q8_1_host(h_v_qkqv + static_cast<size_t>(t) * KQV,
                                        h_v_qkqv_q8 + static_cast<size_t>(t) * (KQV / 32), KQV);
        }
        host_publish();
        host_flag_raise(h_v_qflag[qi]);
        return true;
    }

    // One two-token verification through the recorded graph, plus the host work it waits for.
    // Fills capture.topk (row 0: the token after tokens[0]) and capture.topk2 (row 1: after
    // tokens[1]) when given, else copies both logit rows; capture.residuals gets both rows.
    void run_verify_step(Qwen4State & host_state, const int32_t * tokens, float * out_logits, ForwardCapture & capture) {
        using clk = std::chrono::steady_clock;
        const auto us = [](clk::time_point a, clk::time_point b) {
            return std::chrono::duration<double, std::micro>(b - a).count();
        };
        constexpr size_t CTRL_BYTES = gpu::CTRL_PKG_HDR_BYTES + D_MODEL * sizeof(float);
        const int32_t start_pos = host_state.n_pos;
        const auto t_pre = clk::now();

        const size_t emb_row_bytes = (static_cast<size_t>(D_MODEL) / 256) * sizeof(BlockQ5_K);
        for (int32_t t = 0; t < 2; ++t) {
            dequantize_row(GGMLType::Q5_K,
                           weights->token_embd.data + static_cast<size_t>(tokens[t]) * emb_row_bytes,
                           h_v_emb_pin + static_cast<size_t>(t) * D_MODEL, D_MODEL);
        }
        const auto t_ple0 = clk::now();
        float * h_ple = host_state.scratch.ple_emb.data();
        ple_hash_and_gather(*weights, host_state.ple, tokens, 2, h_ple);
        std::memcpy(h_v_ple_pin, h_ple, static_cast<size_t>(2) * PLE_EMB_DIM * sizeof(float));
        st.verify_pre_ple_ms += us(t_ple0, clk::now()) * 1e-3;
        h_v_pos_p[0]  = start_pos;
        h_v_pos_p[1]  = start_pos + 1;
        h_v_ring_p[0] = recr_conv_ring_pos[0];
        h_v_ring_p[1] = (recr_conv_ring_pos[0] + 1) & gpu::SSM_CONV_RING_MASK;
        // Every swap decided up to two steps ago is in the table from now on, and nothing younger.
        const auto t_pr0 = clk::now();
        if (promo_batch >= 2) {
            const uint64_t visible = promo_batch - 2;
            promo_wait_batch(visible);
            promo_apply_upto(visible);
        }
        st.verify_pre_promo_ms += us(t_pr0, clk::now()) * 1e-3;
        for (int32_t il = 0; il < N_LAYERS; ++il) {
            std::memset(h_v_flag[il], 0, 16 * sizeof(uint32_t));
            std::memset(h_v_ready[il], 0, 16 * sizeof(uint32_t));
            for (int32_t t = 0; t < 2; ++t) {
                std::memset(h_v_spins[2 * il + t], 0, 16 * sizeof(uint32_t));
                std::memset(h_v_tmo[2 * il + t], 0, 16 * sizeof(uint32_t));
            }
        }
        for (int32_t qi = 0; qi < N_QSA_LAYERS; ++qi) {
            std::memset(h_v_qready[qi], 0, 16 * sizeof(uint32_t));
            std::memset(h_v_qflag[qi], 0, 16 * sizeof(uint32_t));
            std::memset(h_v_qspins[qi], 0, 16 * sizeof(uint32_t));
            std::memset(h_v_qtmo[qi], 0, 16 * sizeof(uint32_t));
        }
        host_publish();
        if (h_g_replay) {
            const auto it = replay_table.find(current_fwd_id);
            if (it == replay_table.end() ||
                it->second.size() < static_cast<size_t>(N_LAYERS * N_EXPERTS_USED)) {
                std::fflush(stdout);
                std::fprintf(stderr, "ERROR: the routing replay file has no entry for verification step %lld\n",
                             static_cast<long long>(current_fwd_id));
                throw std::runtime_error("routing replay entry missing");
            }
            std::memcpy(h_g_replay, it->second.data(), static_cast<size_t>(N_LAYERS * N_EXPERTS_USED) * sizeof(int32_t));
            h_g_replay[N_LAYERS * N_EXPERTS_USED] = 1;
            std::memset(h_v_replay_p, 0, static_cast<size_t>(G_REPLAY_WORDS) * sizeof(int32_t));
            if (it->second.size() >= 2 * static_cast<size_t>(N_LAYERS * N_EXPERTS_USED)) {
                std::memcpy(h_v_replay_p, it->second.data() + N_LAYERS * N_EXPERTS_USED,
                            static_cast<size_t>(N_LAYERS * N_EXPERTS_USED) * sizeof(int32_t));
                h_v_replay_p[N_LAYERS * N_EXPERTS_USED] = 1;
            }
            q_compute.memcpy(d_g_replay, h_g_replay, static_cast<size_t>(G_REPLAY_WORDS) * sizeof(int32_t));
            q_compute.memcpy(d_v_replay, h_v_replay_p, static_cast<size_t>(G_REPLAY_WORDS) * sizeof(int32_t));
        }
        if (slot_ptrs_full_sync_needed) {
            q_compute.memcpy(d_slot_ptrs, h_slot_ptrs, static_cast<size_t>(N_LAYERS) * N_EXPERTS * sizeof(uint8_t *));
            slot_ptrs_full_sync_needed = false;
        }
        decode_ptr_updates.count = 0;
        g_promo_jobs.clear();
        adapt_promo_k(2);
        token_promos = 0;
        if (current_fwd_id % PROMO_AGING_TOKENS == 0) {
            for (auto & sm : slots) {
                if (sm.state == SlotState::READY && sm.layer >= 0 && sm.exp >= 0 && sm.freq > 0) {
                    profile_counts[sm.layer][sm.exp] += sm.freq;
                }
                sm.freq >>= 1;
            }
            if (!expert_profile_path.empty() && current_fwd_id >= profile_last_save_fwd + 1000) {
                profile_last_save_fwd = current_fwd_id;
                save_expert_profile();
            }
        }
        if (promo_window() > 0 && current_fwd_id % promo_window() == 0) {
            std::memset(miss_freq, 0, sizeof(miss_freq));
        }

        if (!qsa_gpu_off()) {
            const auto t_kv0 = clk::now();
            // Sync VRAM stage [0, min(start_pos, qsa_stage_rows)) and pinned host pages
            // [qsa_stage_rows, start_pos) so verification works seamlessly up to 256K.
            for (int32_t qi = 0; qi < N_QSA_LAYERS; ++qi) {
                if (!qsa_kv_sync(host_state, qi, start_pos)) {
                    throw std::runtime_error("the KV cache of the verification sparse attention could not be synced");
                }
                if (start_pos + 1 >= qsa_stage_rows) {
                    const int32_t pg_end = (start_pos + 1) / KV_PAGE_TOKENS;
                    if (!qsa_ensure_host_page(qi, pg_end)) {
                        throw std::runtime_error("allocating next verification KV page failed");
                    }
                }
            }
            st.verify_pre_kv_ms += us(t_kv0, clk::now()) * 1e-3;
        }

        const auto t0 = clk::now();
        const bool want_sparse = !qsa_gpu_off() && qsa_sel_gpu() &&
                                 !qsa_dense_fits(start_pos + 2, qsa_stage_rows);
        if (want_sparse && !g2_sparse_recorded) {
            q_compute.wait_and_throw();
            std::string rerr;
            if (!record_verify_graph_pair(rerr, true)) {
                throw std::runtime_error("recording the sparse verification command graph failed: " + rerr);
            }
            g2_sparse_recorded = true;
        }
        const bool use_sparse = want_sparse && g2_sparse_recorded;
        ExecGraph & graph = use_sparse
            ? ((g2_exec_sparse_alt && d_ple_conv_hist != g2_ple_main_sparse) ? *g2_exec_sparse_alt : *g2_exec_sparse)
            : ((g2_exec_alt && d_ple_conv_hist != g2_ple_main) ? *g2_exec_alt : *g2_exec);
        auto ev = host_graphs.submit(graph);
        st.verify_pre_ms += us(t_pre, t0) * 1e-3;
        const auto t1 = clk::now();
        auto t_vmark = t1;

        // The host half of the step, in queue order. Once a wait kernel has been given up on the
        // step is wrong from that layer on: the remaining flags are raised at once so the graph
        // runs out quickly, and the step is reported as failed instead of yielding tokens.
        double moe_us = 0.0, qsa_us = 0.0;
        int32_t qi = 0;
        bool failed = false;
        int32_t failed_layer = -1;
        const char * failed_what = nullptr;
        for (int32_t il = 0; il < N_LAYERS; ++il) {
            if (!is_recr_layer(il)) {
                const auto ta = clk::now();
                if (!qsa_gpu_off()) {
                    // The attention of both rows ran on the GPU inside the graph.
                } else if (!failed) {
                    if (!verify_qsa_host(host_state, qi, start_pos)) {
                        failed = true; failed_layer = il; failed_what = "the sparse attention";
                    }
                } else {
                    host_publish();
                    host_flag_raise(h_v_qflag[qi]);
                }
                ++qi;
                qsa_us += us(ta, clk::now());
            }
            const auto tb = clk::now();
            if (failed) {
                host_publish();
                host_flag_raise(h_v_flag[il]);
                continue;
            }
            if (!host_wait_flag(h_v_ready[il], h_v_tmo[2 * il])) {
                failed = true; failed_layer = il; failed_what = "the CPU experts";
                host_publish();
                host_flag_raise(h_v_flag[il]);
                continue;
            }
            st.verify_layer_us[il] += us(t_vmark, clk::now());
            for (int32_t t = 0; t < 2; ++t) {
                moe_host_service_pkg(il, t, h_v_pkg[il] + static_cast<size_t>(t) * CTRL_BYTES,
                                     h_v_rows[il] + static_cast<size_t>(t) * D_MODEL,
                                     pending_promo_il, pending_promo_e, false);
            }
            {
                // The CPU experts of both tokens in one parallel region; each row keeps the
                // accumulation order of its own routing (bit-identical to two separate calls).
                const uint8_t * pkg0 = h_v_pkg[il];
                const uint8_t * pkg1 = pkg0 + CTRL_BYTES;
                const int32_t n0 = reinterpret_cast<const int32_t *>(pkg0 + 68)[0];
                const int32_t n1 = reinterpret_cast<const int32_t *>(pkg1 + 68)[0];
                const int32_t n_tasks = n0 + n1;
                float * rows_out[2] = {h_v_rows[il], h_v_rows[il] + D_MODEL};
                if (n0 > 0) std::memset(rows_out[0], 0, D_MODEL * sizeof(float));
                if (n1 > 0) std::memset(rows_out[1], 0, D_MODEL * sizeof(float));
                if (n_tasks > 0) {
                    const float * xs[2] = {
                        reinterpret_cast<const float *>(pkg0 + gpu::CTRL_PKG_HDR_BYTES),
                        reinterpret_cast<const float *>(pkg1 + gpu::CTRL_PKG_HDR_BYTES)};
                    int32_t ids[2 * N_EXPERTS_USED], tok[2 * N_EXPERTS_USED];
                    float w[2 * N_EXPERTS_USED];
                    for (int32_t m = 0; m < n0; ++m) {
                        ids[m] = reinterpret_cast<const int32_t *>(pkg0 + 72)[m];
                        tok[m] = 0;
                        w[m]   = reinterpret_cast<const float *>(pkg0 + 104)[m];
                    }
                    for (int32_t m = 0; m < n1; ++m) {
                        ids[n0 + m] = reinterpret_cast<const int32_t *>(pkg1 + 72)[m];
                        tok[n0 + m] = 1;
                        w[n0 + m]   = reinterpret_cast<const float *>(pkg1 + 104)[m];
                    }
                    const auto tc = clk::now();
                    moe_cpu_subset_rows_f32(weights->layers[il], xs, 2, ids, tok, w, n_tasks, rows_out);
                    const int32_t bin = n_tasks >= 3 ? 2 : n_tasks - 1;
                    st.moe_cpu_us[bin] += us(tc, clk::now());
                    ++st.moe_cpu_n[bin];
                }
                // Rows of both tokens first, the flag last: the wait kernels read after they see it.
                if (n_tasks > 0) host_publish();
                host_flag_raise_val(h_v_flag[il], 0x80u | (n0 > 0 ? 2u : 0u) | (n1 > 0 ? 4u : 0u));
                t_vmark = clk::now();
            }
            moe_us += us(tb, clk::now());
            for (int32_t t = 0; t < 2; ++t) {
                const uint8_t * pkg = h_v_pkg[il] + static_cast<size_t>(t) * CTRL_BYTES;
                const int32_t   n_misses = reinterpret_cast<const int32_t *>(pkg + 68)[0];
                const int32_t * miss_ids = reinterpret_cast<const int32_t *>(pkg + 72);
                for (int32_t m = 0; m < n_misses; ++m) graph_promotion(il, miss_ids[m]);
            }
            pending_promo_il = -1;
            pending_promo_e  = -1;
        }
        const auto t2 = clk::now();
        if (!failed) st.verify_layer_us[N_LAYERS] += us(t_vmark, t2);
        ev.wait_and_throw();
        const auto t3 = clk::now();
        if (failed || promo_copy_failed()) {
            std::fflush(stdout);
            std::fprintf(stderr,
                         "ERROR: verification step %lld is inconsistent (the host was more than ~1 s late with %s "
                         "of layer %d, or a swap copy failed); the model state is unusable from here. "
                         "Stopping instead of emitting wrong tokens.\n",
                         static_cast<long long>(current_fwd_id), failed_what ? failed_what : "its input", failed_layer);
            throw std::runtime_error("verification graph step failed");
        }
        if (!qsa_gpu_off()) {
            // The graph wrote the K/V of both tokens of every sparse-attention layer into
            // h_v_qsa_kv_step; bring the host KV cache (and pinned host pages if >= stage) up to date.
            constexpr size_t KV1_BYTES = static_cast<size_t>(N_KV_HEADS) * HEAD_DIM * sizeof(uint16_t);
            for (int32_t k = 0; k < N_QSA_LAYERS; ++k) {
                qsa_stage_written(k, start_pos, start_pos + 2);
                const uint16_t * src = h_v_qsa_kv_step
                    + static_cast<size_t>(k) * 2 * 2 * N_KV_HEADS * HEAD_DIM;
                auto & qsa_st = host_state.qsa[k];
                for (int32_t t = 0; t < 2; ++t) {
                    const uint16_t * row = src + static_cast<size_t>(t) * 2 * N_KV_HEADS * HEAD_DIM;
                    std::memcpy(qsa_st.ensure_k_slot(start_pos + t), row, KV1_BYTES);
                    std::memcpy(qsa_st.ensure_v_slot(start_pos + t), row + N_KV_HEADS * HEAD_DIM, KV1_BYTES);
                    const int32_t p_row = start_pos + t;
                    if (p_row >= qsa_stage_rows && p_row < qsa_vram_rows) {
                        if (kv_host_valid[k] < p_row + 1) kv_host_valid[k] = p_row + 1;
                    } else if (!qsa_kv_write_host_row(k, p_row, row, row + QSA_KV_ROW)) {
                        throw std::runtime_error("allocating a verification KV page failed");
                    }
                }
            }
            if (start_pos + 1 >= qsa_stage_rows) host_publish();
        }
        if (!qsa_gpu_off() && qsa_selfcheck()) {
            // Compare the last layer's two causal attention rows with the CPU selector and
            // attention. Use the GPU's scores so rounding at the top-k cutoff is shared.
            constexpr int32_t KQV = N_Q_HEADS * HEAD_DIM;
            std::vector<float> query_gate(2 * KQV), ref(KQV), scores;
            const auto & qsa_st = host_state.qsa[N_QSA_LAYERS - 1];
            for (int32_t t = 0; t < 2; ++t) {
                const int32_t pos = h_v_pos_dbg[t];
                const int32_t nv = (pos + 1) / IDX_KPOOL;
                q_compute.memcpy(query_gate.data(), d_v_qsa_pkg + t * QSA_PKG_BYTES,
                                 query_gate.size() * sizeof(float));
                scores.resize(use_sparse && nv > IDX_TOP_BLOCKS ? nv : 0);
                if (!scores.empty()) {
                    q_compute.memcpy(scores.data(), d_qsa_sel_scores + static_cast<size_t>(t) * max_blocks,
                                     scores.size() * sizeof(float));
                }
                q_compute.wait_and_throw();
                qsa_sparse_gqa_cpu(qsa_st, pos, query_gate.data(), query_gate.data() + KQV,
                                   nullptr, scores.empty() ? nullptr : scores.data(), ref.data(),
                                   host_state.scratch.idx_scores, host_state.scratch.idx_sel_pos);
                for (int32_t i = 0; i < KQV; ++i) {
                    const double diff = std::fabs(static_cast<double>(ref[i]) - h_v_kqv_gpu[t * KQV + i]);
                    v_qsa_maxdiff = std::max(v_qsa_maxdiff, std::isfinite(diff) ? diff : HUGE_VAL);
                    v_qsa_scale   = std::max(v_qsa_scale, std::fabs(static_cast<double>(ref[i])));
                }
            }
            ++v_qsa_calls;
            st.verify_qsa_selfcheck_n       = v_qsa_calls;
            st.verify_qsa_selfcheck_maxdiff = v_qsa_maxdiff;
            st.verify_qsa_selfcheck_scale   = v_qsa_scale;
        }
        bool timed_out = false;
        double wait_moe = 0.0, wait_qsa = 0.0;
        for (int32_t il = 0; il < N_LAYERS; ++il) {
            wait_moe += h_v_spins[2 * il][0];
            for (int32_t t = 0; t < 2; ++t) timed_out = timed_out || h_v_tmo[2 * il + t][0] != 0;
        }
        for (int32_t k = 0; k < N_QSA_LAYERS; ++k) {
            wait_qsa += h_v_qspins[k][0];
            timed_out = timed_out || h_v_qtmo[k][0] != 0;
        }
        if (timed_out) {
            ++st.verify_timeouts;
            std::fflush(stdout);
            std::fprintf(stderr,
                         "ERROR: a wait kernel of the verification graph gave up in step %lld; the model state "
                         "is unusable from here. Stopping instead of emitting wrong tokens.\n",
                         static_cast<long long>(current_fwd_id));
            throw std::runtime_error("verification graph wait kernel timed out");
        }

        if (qsa_poison_stage()) {
            // Numeric gate (QWEN4_QSA_POISON_STAGE=1): every stage row that a later single-token
            // step has to top up from the host cache is filled with fp16 NaN after each
            // verification step, so a missing or short top-up produces garbage instead of
            // passing silently because the row happened to hold older, valid data.
            for (int32_t k = 0; k < N_QSA_LAYERS; ++k) {
                const size_t n = static_cast<size_t>(qsa_stage_rows - stage_valid[k]) * QSA_KV_ROW * sizeof(uint16_t);
                if (n == 0) continue;
                q_compute.memset(d_qsa_k_stage[k] + static_cast<size_t>(stage_valid[k]) * QSA_KV_ROW, 0xFF, n);
                q_compute.memset(d_qsa_v_stage[k] + static_cast<size_t>(stage_valid[k]) * QSA_KV_ROW, 0xFF, n);
            }
        }

        auto merge_topk = [&](const gpu::TopKEntry * h, TopK5 & out) {
            gpu::TopKEntry best[5];
            for (int k = 0; k < 5; ++k) best[k] = gpu::TopKEntry{0x7fffffff, -3.4e38f};
            for (int32_t i = 0; i < G_TOPK_CHUNKS * 5; ++i) {
                const gpu::TopKEntry e = h[i];
                if (gpu::topk_better(e, best[4])) {
                    int k = 4;
                    while (k > 0 && gpu::topk_better(e, best[k - 1])) {
                        best[k] = best[k - 1];
                        --k;
                    }
                    best[k] = e;
                }
            }
            for (int k = 0; k < 5; ++k) {
                out.id[k]  = best[k].id;
                out.val[k] = best[k].val;
            }
        };
        if (capture.topk && capture.topk2) {
            merge_topk(h_v_topk, *capture.topk);
            merge_topk(h_v_topk + G_TOPK_CHUNKS * 5, *capture.topk2);
            capture.topk_filled = true;
        } else {
            // A caller that wants the whole distributions pays one more copy.
            q_compute.memcpy(h_io_stage, d_logits, 2 * static_cast<size_t>(VOCAB_SIZE) * sizeof(float)).wait_and_throw();
            if (capture.first_logits) std::memcpy(capture.first_logits, h_io_stage, static_cast<size_t>(VOCAB_SIZE) * sizeof(float));
            if (out_logits) std::memcpy(out_logits, h_io_stage + static_cast<size_t>(VOCAB_SIZE) * sizeof(float),
                                       static_cast<size_t>(VOCAB_SIZE) * sizeof(float));
        }
        if (capture.residuals) {
            constexpr size_t bytes = 2 * static_cast<size_t>(HC_DIM) * sizeof(float);
            q_compute.memcpy(h_io_stage, d_res_hc, bytes).wait_and_throw();
            std::memcpy(capture.residuals, h_io_stage, bytes);
        }
        for (int32_t & pos : recr_conv_ring_pos) pos = (pos + 2) & gpu::SSM_CONV_RING_MASK;
        ++st.verify_steps;
        st.verify_host_ms += us(t1, t2) * 1e-3;
        st.verify_tail_ms += us(t2, t3) * 1e-3;
        st.verify_moe_host_ms += moe_us * 1e-3;
        st.verify_qsa_host_ms += qsa_us * 1e-3;
        st.verify_wait_moe_ms += wait_moe * 1.43e-3;
        st.verify_wait_qsa_ms += wait_qsa * 1.43e-3;

        // The graph is done, so no router can still reference the slot being rewritten.
        promo_submit(g_promo_jobs);
        ghost_submit();
        st.verify_post_ms += us(t3, clk::now()) * 1e-3;
    }

    // ---------------- background submitter for expert swaps ----------------

    void promo_thread_loop() {
        std::vector<PromoJob> jobs;
        std::vector<PromoFlight> flying;
        // `failed` copies are recorded as such: the slot then goes back to the free list and
        // the expert stays on the CPU path. A failed copy is never reported as landed.
        const auto report = [&](const PromoFlight & f, bool failed) {
            std::lock_guard<std::mutex> lk(promo_mu);
            promo_dones.push_back(f.slot);
            promo_dones.push_back(f.buf);
            promo_dones.push_back(static_cast<int32_t>(f.batch));
            promo_dones.push_back(failed ? 1 : 0);
            --promo_flying;
            ++promo_donec[f.batch & 3];
            if (failed) ++promo_failc;
        };
        const auto now_us = []() {
            return std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now().time_since_epoch()).count();
        };
        uint32_t failing_rounds = 0;   // consecutive rounds in which a copy failed
        for (;;) {
            {
                std::unique_lock<std::mutex> lk(promo_mu);
                promo_cv.wait_for(lk, std::chrono::microseconds(flying.empty() ? 10000000 : 200),
                                  [&] { return promo_stop || !promo_jobs.empty(); });
                if (promo_stop && promo_jobs.empty() && flying.empty()) return;
                jobs.swap(promo_jobs);
                promo_jobs.clear();
                promo_flying += static_cast<int32_t>(jobs.size());
            }
            bool failed_this_round = false;
            auto poll_flying = [&]() {
                for (size_t i = 0; i < flying.size();) {
                    bool done = false, failed = false;
                    try {
                        done = flying[i].ev.get_info<sycl::info::event::command_execution_status>() ==
                               sycl::info::event_command_status::complete;
                    } catch (...) {
                        // A copy that failed reports an error status, and so does an event that was
                        // never created (the submit threw): neither is a completion.
                        done = true;
                        failed = true;
                    }
                    if (!done && now_us() - flying[i].t_submit > PROMO_COPY_TIMEOUT_US) {
                        done = true;
                        failed = true;
                    }
                    if (done) {
                        failed_this_round = failed_this_round || failed;
                        {
                            std::lock_guard<std::mutex> lk(promo_mu);
                            promo_dma_us += now_us() - flying[i].t_submit;
                        }
                        report(flying[i], failed);
                        flying[i] = flying.back();
                        flying.pop_back();
                    } else {
                        ++i;
                    }
                }
            };
            poll_flying();
            // A swap is copied in pieces of QWEN4_PROMO_PIECE_KB (32; 0 = whole). Copied whole, a
            // 1.625 MiB transfer costs the kernels of the next step ~120 us whatever the engine,
            // the pacing or its timing (reproduced in a standalone DMA benchmark); in pieces of at
            // most 32 KB the same bytes cost a few times less. Cumulative wall-clock pacing at
            // QWEN4_PROMO_RATE_MBPS (0 = unpaced; capped by MAX_BATCH_US so promo_wait_batch never
            // stalls the step start) avoids bursting PCIe against long-context host KV and bridge I/O.
            const size_t promo_piece = promo_piece_kb() > 0 ? static_cast<size_t>(promo_piece_kb()) * 1024 : EXP_TOTAL_BYTES;
            const size_t n_jobs = jobs.size();
            const int32_t cfg_rate = promo_piece_kb() > 0 ? promo_rate() : 0;
            constexpr double MAX_BATCH_US = 11000.0;
            const double total_batch_bytes = static_cast<double>(n_jobs) * static_cast<double>(EXP_TOTAL_BYTES);
            const double eff_rate_mbps = cfg_rate > 0
                ? std::max(static_cast<double>(cfg_rate), total_batch_bytes / MAX_BATCH_US)
                : 0.0;
            const auto batch_t0 = std::chrono::steady_clock::now();
            size_t bytes_sent = 0;
            for (size_t ji = 0; ji < n_jobs; ++ji) {
                const PromoJob & j = jobs[ji];
                const double t0 = now_us();
                pack_expert_bytes(weights->layers[j.layer], j.exp, h_promo_ring[j.buf]);
                const double t1 = now_us();
                PromoFlight f{j.slot, j.buf, j.batch, t1, sycl::event()};
                bool failed = fault_inject() == Fault::CopyFail;   // QWEN4_FAULT_INJECT=copy_fail
                if (!failed) {
                    try {
                        for (size_t off = 0; off < EXP_TOTAL_BYTES; off += promo_piece) {
                            const size_t len = std::min(promo_piece, EXP_TOTAL_BYTES - off);
                            f.ev = q_promo->memcpy(j.dst + off, h_promo_ring[j.buf] + off, len);
                            bytes_sent += len;
                            if (eff_rate_mbps > 0.0 && promo_jobs_size() == 0) {
                                const double want_us = static_cast<double>(bytes_sent) / eff_rate_mbps;
                                const double got_us = std::chrono::duration<double, std::micro>(
                                    std::chrono::steady_clock::now() - batch_t0).count();
                                const double ahead_us = want_us - got_us;
                                if (ahead_us >= 85.0) {
                                    std::this_thread::sleep_for(
                                        std::chrono::microseconds(static_cast<int64_t>(ahead_us - 45.0)));
                                }
                            }
                        }
                    } catch (...) {
                        failed = true;
                    }
                }
                failed_this_round = failed_this_round || failed;
                if (failed) report(f, true);
                else       flying.push_back(f);
                {
                    std::lock_guard<std::mutex> lk(promo_mu);
                    promo_pack_us += t1 - t0;
                    promo_queue_us += now_us() - t1;
                }
                poll_flying();
            }
            jobs.clear();
            // Copies that keep failing mean the device or its copy queue is gone.
            failing_rounds = failed_this_round ? failing_rounds + 1 : 0;
            if (failing_rounds >= 3) promo_broken.store(true, std::memory_order_relaxed);
        }
    }

    void promo_thread_start() {
        if (promo_th.joinable()) return;
        q_promo = std::make_unique<sycl::queue>(ctx, dev, sycl::property::queue::in_order{});
        promo_th = std::thread(&Impl::promo_thread_loop, this);
    }

    void promo_thread_stop() {
        if (!promo_th.joinable()) return;
        ghost_stop_and_report();
        {
            std::lock_guard<std::mutex> lk(promo_mu);
            promo_stop = true;
        }
        promo_cv.notify_one();
        promo_th.join();
        if (d_ghost) {
            sycl::free(d_ghost, q_compute);
            d_ghost = nullptr;
        }
        q_promo.reset();
    }

    size_t promo_jobs_size() {
        std::lock_guard<std::mutex> lk(promo_mu);
        return promo_jobs.size();
    }
    static int32_t promo_piece_kb() { return env_int("QWEN4_PROMO_PIECE_KB", 32); }
    static int32_t promo_rate() { return env_int("QWEN4_PROMO_RATE_MBPS", 0); }
    // A miss is promoted at its k-th occurrence (see promotion_choose). QWEN4_PROMO_K fixes k.
    // Otherwise k adapts to the swap traffic: a decode text whose experts do not fit the cache
    // (long agent contexts) promotes ~14 experts per token row at k = 3, more than the paced
    // swap thread copies in a step, and evicts them again before they pay for their copies.
    static constexpr uint32_t PROMO_K_MIN = 3, PROMO_K_MAX = 8;
    static constexpr double PROMO_ROW_HIGH = 10.0, PROMO_ROW_LOW = 5.0;
    static constexpr int32_t PROMO_ADAPT_STEPS = 32;
    uint32_t promo_k_dyn = PROMO_K_MIN;
    double promo_row_ema = 0.0;
    int32_t promo_adapt_age = 0;
    int32_t promo_rows_last = 0;
    static int32_t promo_k_fixed() {
        static const int32_t k = env_int("QWEN4_PROMO_K", 0);
        return k;
    }
    uint32_t promo_k() const {
        return promo_k_fixed() > 0 ? static_cast<uint32_t>(promo_k_fixed()) : promo_k_dyn;
    }
    // Called at the start of a graph step with its token rows; token_promos still counts the
    // swaps decided during the previous step.
    void adapt_promo_k(int32_t rows) {
        if (promo_rows_last > 0) {
            const double per_row = static_cast<double>(token_promos) / promo_rows_last;
            promo_row_ema += (per_row - promo_row_ema) / PROMO_ADAPT_STEPS;
            if (++promo_adapt_age >= PROMO_ADAPT_STEPS) {
                if (promo_row_ema > PROMO_ROW_HIGH && promo_k_dyn < PROMO_K_MAX) {
                    ++promo_k_dyn;
                    promo_adapt_age = 0;
                } else if (promo_row_ema < PROMO_ROW_LOW && promo_k_dyn > PROMO_K_MIN) {
                    --promo_k_dyn;
                    promo_adapt_age = 0;
                }
            }
        }
        promo_rows_last = rows;
    }
    void reset_promo_k() {
        promo_k_dyn = PROMO_K_MIN;
        promo_row_ema = 0.0;
        promo_adapt_age = 0;
        promo_rows_last = 0;
    }
    // A miss counts towards promotion only inside this window (0 = since the last promotion).
    // The cache study's traffic-lean variant uses 32 tokens: k=2 inside the window.
    static uint32_t promo_window() {
        static const uint32_t w = static_cast<uint32_t>(std::max(0, env_int("QWEN4_PROMO_WINDOW", 0)));
        return w;
    }
    static int32_t env_int(const char * name, int32_t dflt) {
        const char * e = std::getenv(name);
        return e ? std::atoi(e) : dflt;
    }
    static bool env_is(const char * name, const char * value) {
        const char * e = std::getenv(name);
        return e && std::strcmp(e, value) == 0;
    }
    // QWEN4_GHOST_PROMOS=<n>: after every step, queue n copies of the size of one expert swap
    // to a scratch buffer, without touching the cache. With a frozen cache
    // (QWEN4_STATIC_DECODE_CACHE=1) two runs then differ only in that traffic, which measures
    // what the swap copies cost the kernels of the following step. QWEN4_GHOST_PIECE_KB=<kb> and
    // QWEN4_GHOST_RATE_MBPS=<MB/s> issue them in paced pieces instead of whole;
    // QWEN4_GHOST_GAP_US=<us> spaces whole copies.
    // A worker thread keeps this off the decode thread and never blocks it: when it falls more
    // than two steps behind it copies without pauses and says so (GRAPH-GHOST).
    static int32_t ghost_promos() { return env_int("QWEN4_GHOST_PROMOS", 0); }
    void ghost_start() {
        if (ghost_worker.joinable()) return;
        if (!d_ghost) d_ghost = sycl::malloc_device<uint8_t>(EXP_TOTAL_BYTES, q_compute);
        ghost_worker = std::thread(&Impl::ghost_worker_loop, this);
    }
    void ghost_submit() {
        const int32_t n = ghost_promos();
        if (n <= 0) return;
        ghost_start();
        {
            std::lock_guard<std::mutex> lk(ghost_mu);
            ghost_backlog += n;
            ghost_max_backlog = std::max(ghost_max_backlog, ghost_backlog);
        }
        ghost_cv.notify_one();
    }
    void ghost_worker_loop() {
        const int32_t n       = ghost_promos();
        const int32_t piece_kb = env_int("QWEN4_GHOST_PIECE_KB", 0);
        const int32_t rate     = env_int("QWEN4_GHOST_RATE_MBPS", 2000);
        const int32_t gap      = env_int("QWEN4_GHOST_GAP_US", 0);
        const size_t  piece    = piece_kb > 0 ? static_cast<size_t>(piece_kb) * 1024 : EXP_TOTAL_BYTES;
        // Pause after a piece (0 = whole copies back-to-back).
        const double pause_us = piece_kb > 0 ? static_cast<double>(piece) / static_cast<double>(rate) : gap;
        for (;;) {
            bool paced = true;
            {
                std::unique_lock<std::mutex> lk(ghost_mu);
                ghost_cv.wait_for(lk, std::chrono::milliseconds(100), [&] { return ghost_stop || ghost_backlog > 0; });
                if (ghost_stop && ghost_backlog <= 0) return;
                paced = ghost_backlog <= 2 * n;
            }
            for (size_t off = 0; off < EXP_TOTAL_BYTES; off += piece) {
                const size_t len = std::min(piece, EXP_TOTAL_BYTES - off);
                const auto t0 = std::chrono::steady_clock::now();
                q_promo->memcpy(d_ghost + off, h_promo_ring[0] + off, len);
                if (paced && pause_us > 0.0) {
                    const double left = pause_us - std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count();
                    if (left > 0.0) std::this_thread::sleep_for(std::chrono::microseconds(static_cast<int64_t>(left)));
                }
            }
            std::lock_guard<std::mutex> lk(ghost_mu);
            --ghost_backlog;
            if (!paced) ++ghost_unpaced;
            ++ghost_issued;
        }
    }
    void ghost_stop_and_report() {
        if (!ghost_worker.joinable()) return;
        {
            std::lock_guard<std::mutex> lk(ghost_mu);
            ghost_stop = true;
        }
        ghost_cv.notify_one();
        ghost_worker.join();
        std::fprintf(stderr, "GRAPH-GHOST: %llu copies issued, %llu without pauses, worst backlog %d copies\n",
                     static_cast<unsigned long long>(ghost_issued), static_cast<unsigned long long>(ghost_unpaced), ghost_max_backlog);
    }
    uint8_t * d_ghost = nullptr;
    std::thread ghost_worker;
    std::mutex ghost_mu;
    std::condition_variable ghost_cv;
    int32_t ghost_backlog = 0;
    int32_t ghost_max_backlog = 0;
    uint64_t ghost_issued = 0, ghost_unpaced = 0;
    bool ghost_stop = false;

    // Hands the swaps decided during the last graph to the swap thread as one batch.
    void promo_submit(std::vector<PromoJob> & job_list) {
        {
            std::lock_guard<std::mutex> lk(promo_mu);
            const uint64_t b = promo_batch++;
            promo_total[b & 3] = job_list.size();
            promo_donec[b & 3] = 0;
            for (PromoJob & j : job_list) promo_jobs.push_back(j);
        }
        job_list.clear();
        promo_cv.notify_one();
    }

    // Waits until every copy of batch `b` has landed (earlier batches landed before it: the
    // copy queue is in order). Normally returns at once: the batch was issued a whole step ago.
    void promo_wait_batch(uint64_t b) {
        if (b >= promo_batch) return;
        const auto t0 = std::chrono::steady_clock::now();
        for (;;) {
            {
                std::lock_guard<std::mutex> lk(promo_mu);
                if (promo_donec[b & 3] >= promo_total[b & 3]) break;
            }
            // A 1.6 MB copy takes ~150 us. One that is many seconds late means the device or the
            // driver is gone: say so instead of hanging without a word.
            if (std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count() > PROMO_COPY_TIMEOUT_US) {
                throw_promo_timeout();
            }
            std::this_thread::sleep_for(std::chrono::microseconds(50));
        }
        st.graph_promo_wait_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    }

    // Applies the swaps of batches up to `b` whose copy has landed: the slot is READY and the
    // table upload of the next step points its expert at the slot. Later batches stay unapplied
    // even when their copy is already done, so what step s sees never depends on copy timing.
    void promo_apply_upto(uint64_t b) {
        std::vector<int32_t> dones;   // (slot, ring buffer, failed) triples
        {
            std::lock_guard<std::mutex> lk(promo_mu);
            std::vector<int32_t> later;
            later.reserve(promo_dones.size());
            for (size_t i = 0; i + 3 < promo_dones.size(); i += 4) {
                if (static_cast<uint64_t>(promo_dones[i + 2]) <= b) {
                    dones.push_back(promo_dones[i]);
                    dones.push_back(promo_dones[i + 1]);
                    dones.push_back(promo_dones[i + 3]);
                } else {
                    later.insert(later.end(), promo_dones.begin() + static_cast<long>(i), promo_dones.begin() + static_cast<long>(i) + 4);
                }
            }
            promo_dones.swap(later);
        }
        for (size_t i = 0; i + 2 < dones.size(); i += 3) {
            auto & sm = slots[dones[i]];
            sm.promo_buf_idx = -1;
            h_promo_busy[dones[i + 1]] = false;
            if (dones[i + 2]) {
                promo_abandon_slot(dones[i]);
                continue;
            }
            sm.state = SlotState::READY;
            record_slot_ptr(sm.layer, sm.exp, sm.ptr, false);
        }
    }

    // A swap whose copy failed leaves the slot holding the victim's weights. The victim was
    // dropped from the routing table when the slot was picked and the new expert was never put
    // in, so nothing references the slot: it goes back to the free list and the expert keeps
    // being computed on the CPU until a later promotion succeeds.
    void promo_abandon_slot(int32_t slot) {
        auto & sm = slots[slot];
        if (sm.layer >= 0 && sm.exp >= 0) {
            if (slot_of[sm.layer][sm.exp] == slot) slot_of[sm.layer][sm.exp] = -1;
            if (layer_cached_cnt[sm.layer] > 0) --layer_cached_cnt[sm.layer];
        }
        sm.state = SlotState::FREE;
        sm.layer = -1;
        sm.exp   = -1;
        ++n_free_slots;
    }

    static void throw_promo_timeout() {
        std::fflush(stdout);
        std::fprintf(stderr, "ERROR: an expert swap copy did not complete within %d s (GPU or driver hang?); stopping.\n",
                     static_cast<int>(PROMO_COPY_TIMEOUT_US / 1000000));
        throw std::runtime_error("expert swap copy timed out");
    }

    // True when the swap copies keep failing (the device or its copy queue is gone).
    bool promo_copy_failed() {
        std::lock_guard<std::mutex> lk(promo_mu);
        if (promo_failc > promo_failc_reported) {
            std::fprintf(stderr, "WARN: %llu expert swap copies failed; those experts stay on the CPU path\n",
                         static_cast<unsigned long long>(promo_failc - promo_failc_reported));
            promo_failc_reported = promo_failc;
        }
        return promo_broken.load(std::memory_order_relaxed);
    }

    void promo_drain() {
        const auto t0 = std::chrono::steady_clock::now();
        for (;;) {
            {
                std::lock_guard<std::mutex> lk(promo_mu);
                if (promo_jobs.empty() && promo_flying == 0) break;
            }
            if (std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count() > PROMO_COPY_TIMEOUT_US) {
                throw_promo_timeout();
            }
            std::this_thread::sleep_for(std::chrono::microseconds(100));
        }
        // Consume completion records only after the worker stops adding to them.
        promo_apply_upto(UINT64_MAX);
    }

    // Command-graph decoding: same choice as trigger_decode_promotion, but the expert is packed
    // on the main thread while the GPU works on the next layers and the copy is issued by the
    // swap thread once the graph has finished.
    void graph_promotion(int32_t il, int32_t e) {
        int32_t r = -1;
        const int32_t cand = promotion_choose(il, e, -1, r);
        if (cand < 0) return;
        // No sync-path event owns this copy: the swap thread reports its completion.
        h_promo_slot[r] = -1;
        g_promo_jobs.push_back(PromoJob{cand, r, il, e, slots[cand].ptr, promo_batch});
        ++st.moe_promotions;
        ++st.graph_promos;
    }
    float * h_emb_pin = nullptr;
    float * h_ple_pin = nullptr;
    float * h_qsa_kqv = nullptr;
    gpu::BlockQ8_1 * h_qsa_kqv_q8 = nullptr;
    // Per-QSA-layer K/V of the current decode token: the GPU graph writes it, the host KV cache
 // is refreshed from it once the whole graph has run (see run_graph_step).
    uint16_t * h_qsa_kv_step = nullptr;
    uint8_t ** h_slot_ptrs = nullptr;

    static constexpr int PROMO_RING_ENTRIES = 128;
    std::array<uint8_t *, PROMO_RING_ENTRIES> h_promo_ring{};
    std::array<bool, PROMO_RING_ENTRIES> h_promo_busy{};
    std::array<int32_t, PROMO_RING_ENTRIES> h_promo_slot;

    // Background submitter for expert swaps (command-graph decoding). The main thread picks
    // the slot and packs the expert into a ring buffer; this thread only issues the device copy
    // and reports its completion, so no driver call sits on the decode critical path. A copy is
    // only issued after the graph has finished: every router of the running step still sees the
    // evicted expert in the table it was launched with.
    std::mutex promo_mu;
    std::condition_variable promo_cv;
    std::vector<PromoJob> promo_jobs;      // guarded by promo_mu
    std::vector<int32_t> promo_dones;      // guarded by promo_mu: slots whose copy has landed
    int32_t promo_flying = 0;              // guarded by promo_mu
    uint64_t promo_total[4]{};             // guarded by promo_mu: jobs of batch b
    uint64_t promo_donec[4]{};             // guarded by promo_mu: finished (landed or failed) copies of batch b
    uint64_t promo_failc = 0;              // guarded by promo_mu: failed copies
    uint64_t promo_failc_reported = 0;     // main thread only: failures already reported
    std::atomic<bool> promo_broken{false}; // copies keep failing: the device is gone
    static constexpr double PROMO_COPY_TIMEOUT_US = 10.0e6;
    // QWEN4_FAULT_INJECT=<name> exercises the failure paths of the decode graph on purpose.
    enum class Fault : uint8_t { None = 0, LateHost = 1, CopyFail = 2 };
    static Fault fault_inject() {
        static const Fault f = []() {
            const char * e = std::getenv("QWEN4_FAULT_INJECT");
            if (!e) return Fault::None;
            if (std::strcmp(e, "late_host") == 0) return Fault::LateHost;
            if (std::strcmp(e, "copy_fail") == 0) return Fault::CopyFail;
            return Fault::None;
        }();
        return f;
    }
    double promo_pack_us = 0.0, promo_dma_us = 0.0, promo_queue_us = 0.0; // guarded by promo_mu
    std::thread promo_th;
    std::unique_ptr<sycl::queue> q_promo;
    bool promo_stop = false;
    // Swaps are handed over once per step. A step may start at most PROMO_QUOTA swaps, which is
    // at most half the ring, so a swap is never dropped for a timing reason, and the table of
    // step s always contains exactly the swaps decided up to step s-1: the cache evolution does
    // not depend on how fast the copies happen to land.
    std::vector<PromoJob> g_promo_jobs;
    uint64_t promo_batch = 0;
    int32_t token_promos = 0;
    static constexpr int32_t PROMO_QUOTA = PROMO_RING_ENTRIES / 2;
    static constexpr int32_t PROMO_AGE_TOKENS = 8;    // never evict an entry used this recently
    static constexpr int32_t PROMO_AGING_TOKENS = 96; // halve the hit counters this often

    // Prefill expert streaming: two alternating sets of PF_STREAM_GROUP pinned buffers packed
    // in parallel, and PF_DEV_STAGES device buffers for experts that are not promoted.
    static constexpr int PF_STREAM_GROUP = 16;
    static constexpr int PF_DEV_STAGES = 2 * PF_STREAM_GROUP;
    std::array<uint8_t *, 2 * PF_STREAM_GROUP> h_prefill_exp{};
    std::array<uint8_t *, PF_DEV_STAGES> d_stage_exp{};

    // CPU experts of a prefill MoE layer (buffers reused across layers), and the CPU set the
    // process had before setup_bridge pinned this thread to one core: the prefill region gives
    // its OpenMP threads that full mask, since a thread created after the pinning inherits the
    // single core.
    MoeCpuPrefillJob cpu_job;
    cpu_set_t pf_full_mask{};
    bool pf_have_mask = false;
    int pf_n_cpus = 0;

    static void cpu_relax() { _mm_pause(); }

    void pf_widen_affinity() const {
        if (pf_have_mask) pthread_setaffinity_np(pthread_self(), sizeof(pf_full_mask), &pf_full_mask);
    }

    // Barrier for a subset of an OpenMP team (the pack threads); the others keep working.
    struct PfSpinBarrier {
        std::atomic<int> arrived{0};
        std::atomic<int> generation{0};
        int n = 1;
        void reset(int count) {
            n = std::max(count, 1);
            arrived.store(0, std::memory_order_relaxed);
        }
        void wait() {
            const int gen = generation.load(std::memory_order_acquire);
            if (arrived.fetch_add(1, std::memory_order_acq_rel) + 1 == n) {
                arrived.store(0, std::memory_order_relaxed);
                generation.fetch_add(1, std::memory_order_release);
            } else {
                while (generation.load(std::memory_order_acquire) == gen) cpu_relax();
            }
        }
    };

    // Dense weight device pointers
    const float *   d_output_hc_norm = nullptr;
    const uint8_t * d_output_hc_down = nullptr;
    const uint8_t * d_output_hc_up   = nullptr;
    const uint8_t * d_output         = nullptr;
    std::array<DenseLayerPtrs, N_LAYERS> d_layers{};

    // State device pointers (Pool 2)
    float * d_ple_conv_hist = nullptr;
    std::array<float *, N_RECR_LAYERS> d_recr_conv_hist{};
    std::array<int32_t, N_RECR_LAYERS> recr_conv_ring_pos{};
    std::array<float *, N_RECR_LAYERS> d_recr_ssm_state{};
    float * d_first_ple_hist = nullptr;
    std::array<float *, N_RECR_LAYERS> d_first_ssm{};
    std::array<int32_t, PLE_NGRAM - 1> first_ple_tokens{};
    std::array<float *, N_QSA_LAYERS> d_qsa_tail_k_raw{};
    std::array<uint16_t *, N_QSA_LAYERS> d_qsa_pooled_k{};
    int32_t max_blocks = 0;

    // Non-aliased scratch (Pool 2)
    float * d_emb          = nullptr;
    float * d_res_hc       = nullptr;
    float * d_hc_xn        = nullptr;
    gpu::BlockQ8_1 * d_hc_xn_q8 = nullptr;
    float * d_hc_lo_inject = nullptr;
    float * d_hc_lo_silu   = nullptr;
    gpu::BlockQ8_1 * d_hc_lo_silu_q8 = nullptr;
    float * d_hc_gate      = nullptr;
    float * d_hc_mixed     = nullptr;
    gpu::BlockQ8_1 * d_hc_mixed_q8 = nullptr;
    uint8_t ** d_slot_ptrs = nullptr;
    float * d_hc_inject    = nullptr;
    float * d_block_out    = nullptr;
    float * d_ple_emb      = nullptr;
    float * d_logits       = nullptr;

    // Union scratch views inside Pool 2 (or aliased over d_output during prefill)
    uint8_t * d_union_base = nullptr;
    size_t d_union_bytes = 0;
    bool head_alias_on = false;
    bool output_dirty = false;
    size_t output_dirty_bytes = 0;
    // Multimodal 3D M-RoPE state (nullptr / 0 for pure text)
    int32_t * d_mrope_tab = nullptr;
    int32_t mrope_tab_cap = 0;
    int32_t mrope_cells = 0;
    int32_t mrope_delta = 0;
    int32_t * d_mrope_delta = nullptr;
    std::vector<int32_t> h_mrope_tab;
    size_t d_output_bytes = 0;
    size_t d_output_alloc_bytes = 0;
    bool lm_head_q4 = false;
    bool q8_soa_on = false;
    std::vector<uint8_t> h_output_packed;
    uint8_t * d_decode_union_base = nullptr;
    struct UnionOffsets {
        size_t total_bytes = 0;
        std::array<size_t, PF_DEV_STAGES> u_stage_exp{};
        size_t u_pf_hc_xn = 0, u_pf_hc_xn_q8 = 0, u_pf_hc_lo_inj = 0, u_pf_hc_lo_silu = 0, u_pf_hc_lo_silu_q8 = 0, u_pf_hc_gate = 0;
        size_t u_ple_key = 0, u_ple_val = 0, u_ple_gated = 0, u_ple_normed = 0, u_ple_conv_out = 0, u_pf_ple_emb = 0, u_pf_ple_query = 0;
        size_t u_gdn_qkvz = 0, u_gdn_ba = 0, u_gdn_attn_q8 = 0, u_gdn_attn_out = 0, u_gdn_conv_out = 0;
        size_t u_qsa_q = 0, u_qsa_gate = 0, u_idx_q = 0, u_idx_k_raw = 0, u_idx_qk_raw = 0, u_qsa_d2h_pkg = 0;
        size_t u_qsa_k_scratch = 0, u_qsa_v_scratch = 0, u_qsa_qkv_raw = 0, u_idx_scores = 0, u_qsa_kqv_out = 0, u_qsa_kqv_q8 = 0;
        size_t u_pf_sel_pos = 0, u_pf_sel_blk = 0, u_pf_sel_n = 0, u_pf_part_o = 0, u_pf_part_ml = 0;
        size_t u_moe_logits = 0, u_top_idx = 0, u_top_w = 0, u_ctrl_pkg = 0, u_hit_plan = 0, u_sh_glogit = 0;
        size_t u_sh_gate = 0, u_sh_up = 0, u_sh_out = 0, u_hit_hid = 0, u_sh_hid_q8 = 0, u_hit_hid_q8 = 0, u_cpu_out = 0;
        size_t u_moe_hid_q8 = 0, u_bucket_tiles = 0, u_gpu_slot_msk = 0, u_tok_list = 0, u_slot_list = 0;
        size_t u_pf_sh_gate = 0, u_pf_sh_up = 0, u_pf_sh_out = 0, u_pf_sh_hid_q8 = 0, u_tok_exp = 0, u_pf_cpu_out = 0;
    };
    UnionOffsets decode_uoff{}, prefill_uoff{}, prefill_uoff_small{}, prefill_uoff_med{};

    void bind_union(uint8_t * base, const UnionOffsets & u) {
        d_union_base  = base;
        d_union_bytes = u.total_bytes;
        auto uf = [&](size_t uo) -> float *    { return reinterpret_cast<float *>(base + uo); };
        auto ui = [&](size_t uo) -> int32_t *  { return reinterpret_cast<int32_t *>(base + uo); };
        auto uu = [&](size_t uo) -> uint16_t * { return reinterpret_cast<uint16_t *>(base + uo); };
        for (int b = 0; b < PF_DEV_STAGES; ++b) d_stage_exp[b] = base + u.u_stage_exp[b];
        d_pf_hc_xn         = uf(u.u_pf_hc_xn);
        d_pf_hc_xn_q8      = reinterpret_cast<gpu::BlockQ8_1 *>(base + u.u_pf_hc_xn_q8);
        d_pf_hc_lo_inject  = uf(u.u_pf_hc_lo_inj);
        d_pf_hc_lo_silu    = uf(u.u_pf_hc_lo_silu);
        d_pf_hc_lo_silu_q8 = reinterpret_cast<gpu::BlockQ8_1 *>(base + u.u_pf_hc_lo_silu_q8);
        d_pf_hc_gate       = uf(u.u_pf_hc_gate);
        d_ple_key          = uf(u.u_ple_key);
        d_ple_val          = uf(u.u_ple_val);
        d_ple_gated        = uf(u.u_ple_gated);
        d_ple_normed       = uf(u.u_ple_normed);
        d_ple_conv_out     = uf(u.u_ple_conv_out);
        d_pf_ple_emb       = uf(u.u_pf_ple_emb);
        d_pf_ple_query     = uf(u.u_pf_ple_query);
        d_gdn_qkvz         = uf(u.u_gdn_qkvz);
        d_gdn_ba           = uf(u.u_gdn_ba);
        d_gdn_conv_out     = uf(u.u_gdn_conv_out);
        d_gdn_attn_out     = uf(u.u_gdn_attn_out);
        d_gdn_attn_q8      = reinterpret_cast<gpu::BlockQ8_1 *>(base + u.u_gdn_attn_q8);
        d_qsa_q            = uf(u.u_qsa_q);
        d_qsa_gate         = uf(u.u_qsa_gate);
        d_qsa_qkv_raw      = uf(u.u_qsa_qkv_raw);
        d_idx_q            = uf(u.u_idx_q);
        d_idx_k_raw        = uf(u.u_idx_k_raw);
        d_idx_qk_raw       = uf(u.u_idx_qk_raw);
        d_idx_scores       = uf(u.u_idx_scores);
        d_qsa_kqv_out      = uf(u.u_qsa_kqv_out);
        d_qsa_kqv_q8       = reinterpret_cast<gpu::BlockQ8_1 *>(base + u.u_qsa_kqv_q8);
        d_qsa_d2h_pkg      = base + u.u_qsa_d2h_pkg;
        d_qsa_k_scratch    = uu(u.u_qsa_k_scratch);
        d_qsa_v_scratch    = uu(u.u_qsa_v_scratch);
        d_pf_sel_pos       = ui(u.u_pf_sel_pos);
        d_pf_sel_blocks    = ui(u.u_pf_sel_blk);
        d_pf_sel_n         = ui(u.u_pf_sel_n);
        d_pf_part_o        = uf(u.u_pf_part_o);
        d_pf_part_ml       = uf(u.u_pf_part_ml);
        d_moe_logits       = uf(u.u_moe_logits);
        d_top_idx          = ui(u.u_top_idx);
        d_top_w            = uf(u.u_top_w);
        d_moe_ctrl_pkg     = base + u.u_ctrl_pkg;
        d_hit_plan         = reinterpret_cast<gpu::DeviceHitPlan *>(base + u.u_hit_plan);
        d_shexp_gate_logit = uf(u.u_sh_glogit);
        d_shexp_gate       = uf(u.u_sh_gate);
        d_shexp_up         = uf(u.u_sh_up);
        d_shexp_out        = uf(u.u_sh_out);
        d_hit_hidden       = uf(u.u_hit_hid);
        d_shexp_hidden_q8  = reinterpret_cast<gpu::BlockQ8_1 *>(base + u.u_sh_hid_q8);
        d_hit_hidden_q8    = reinterpret_cast<gpu::BlockQ8_1 *>(base + u.u_hit_hid_q8);
        d_moe_hid_q8       = reinterpret_cast<gpu::BlockQ8_1 *>(base + u.u_moe_hid_q8);
        d_bucket_tiles     = reinterpret_cast<gpu::PrefillBucketTile *>(base + u.u_bucket_tiles);
        d_gpu_slot_mask    = base + u.u_gpu_slot_msk;
        d_cpu_moe_out      = uf(u.u_cpu_out);
        d_tok_list         = ui(u.u_tok_list);
        d_slot_list        = ui(u.u_slot_list);
        d_tok_exp          = reinterpret_cast<sycl::ext::oneapi::bfloat16 *>(base + u.u_tok_exp);
        d_pf_shexp_gate    = uf(u.u_pf_sh_gate);
        d_pf_shexp_up      = uf(u.u_pf_sh_up);
        d_pf_shexp_out     = uf(u.u_pf_sh_out);
        d_pf_shexp_hidden_q8 = reinterpret_cast<gpu::BlockQ8_1 *>(base + u.u_pf_sh_hid_q8);
        d_pf_cpu_moe_out   = uf(u.u_pf_cpu_out);
    }

    static uint16_t f32_to_f16_bits(float v) noexcept {
        const sycl::half h = static_cast<sycl::half>(v);
        return sycl::bit_cast<uint16_t>(h);
    }

    static void convert_q6k_to_q4k(const uint8_t * src_q6k, uint8_t * dst_q4k, size_t n_blocks) {
#pragma omp parallel for schedule(static)
        for (size_t b = 0; b < n_blocks; ++b) {
            float vals[256];
            dequantize_row(GGMLType::Q6_K, src_q6k + b * 210, vals, 256);
            uint8_t * out = dst_q4k + b * 144;
            float sc[8], mn[8];
            float max_sc = 0.0f, max_mn = 0.0f;
            for (int j = 0; j < 8; ++j) {
                float lo = vals[j * 32], hi = vals[j * 32];
                for (int i = 1; i < 32; ++i) {
                    const float x = vals[j * 32 + i];
                    if (x < lo) lo = x;
                    if (x > hi) hi = x;
                }
                const float m = lo < 0.0f ? -lo : 0.0f;
                const float span = hi + m;
                sc[j] = span / 15.0f;
                mn[j] = m;
                if (sc[j] > max_sc) max_sc = sc[j];
                if (mn[j] > max_mn) max_mn = mn[j];
            }
            const float d_f    = max_sc / 63.0f;
            const float dmin_f = max_mn / 63.0f;
            const uint16_t d_h    = f32_to_f16_bits(d_f);
            const uint16_t dmin_h = f32_to_f16_bits(dmin_f);
            std::memcpy(out + 0, &d_h, 2);
            std::memcpy(out + 2, &dmin_h, 2);
            const float d_act    = static_cast<float>(sycl::bit_cast<sycl::half>(d_h));
            const float dmin_act = static_cast<float>(sycl::bit_cast<sycl::half>(dmin_h));
            uint8_t qsc[8], qmn[8];
            for (int j = 0; j < 8; ++j) {
                qsc[j] = d_act > 0.0f ? static_cast<uint8_t>(std::clamp<int>(static_cast<int>(std::lround(sc[j] / d_act)), 0, 63)) : 0;
                qmn[j] = dmin_act > 0.0f ? static_cast<uint8_t>(std::clamp<int>(static_cast<int>(std::lround(mn[j] / dmin_act)), 0, 63)) : 0;
            }
            uint8_t * scales = out + 4;
            for (int j = 0; j < 4; ++j) {
                scales[j]     = static_cast<uint8_t>((qsc[j] & 63) | ((qsc[j + 4] >> 4) << 6));
                scales[j + 4] = static_cast<uint8_t>((qmn[j] & 63) | ((qmn[j + 4] >> 4) << 6));
                scales[j + 8] = static_cast<uint8_t>((qsc[j + 4] & 15) | ((qmn[j + 4] & 15) << 4));
            }
            uint8_t * qs = out + 16;
            for (int c = 0; c < 4; ++c) {
                const float dl0 = d_act * qsc[2 * c + 0], ml0 = dmin_act * qmn[2 * c + 0];
                const float dl1 = d_act * qsc[2 * c + 1], ml1 = dmin_act * qmn[2 * c + 1];
                const float inv0 = dl0 > 0.0f ? (1.0f / dl0) : 0.0f;
                const float inv1 = dl1 > 0.0f ? (1.0f / dl1) : 0.0f;
                for (int i = 0; i < 32; ++i) {
                    const int q0 = std::clamp<int>(static_cast<int>(std::lround((vals[(2 * c + 0) * 32 + i] + ml0) * inv0)), 0, 15);
                    const int q1 = std::clamp<int>(static_cast<int>(std::lround((vals[(2 * c + 1) * 32 + i] + ml1) * inv1)), 0, 15);
                    qs[c * 32 + i] = static_cast<uint8_t>((q0 & 15) | ((q1 & 15) << 4));
                }
            }
        }
    }

    void ensure_output_loaded() {
        if (!output_dirty) return;
        const auto t0 = std::chrono::steady_clock::now();
        const size_t restore_bytes = (output_dirty_bytes > 0 && output_dirty_bytes < d_output_bytes)
                                     ? output_dirty_bytes : d_output_bytes;
        uint8_t * dst = const_cast<uint8_t *>(d_output);
        const size_t half_stage = (h_io_bytes >= (2 << 20)) ? ((h_io_bytes / 2) & ~size_t(4095)) : h_io_bytes;
        if (half_stage < h_io_bytes && restore_bytes > half_stage) {
            uint8_t * bufs[2] = { h_io_stage, h_io_stage + half_stage };
            sycl::event ev[2];
            bool busy[2] = { false, false };
            int cur = 0;
            size_t done = 0;
            while (done < restore_bytes) {
                if (busy[cur]) { ev[cur].wait_and_throw(); busy[cur] = false; }
                const size_t cnt = std::min(half_stage, restore_bytes - done);
                std::memcpy(bufs[cur], h_output_packed.data() + done, cnt);
                ev[cur] = q_compute.memcpy(dst + done, bufs[cur], cnt);
                busy[cur] = true;
                done += cnt;
                cur ^= 1;
            }
            if (busy[0]) ev[0].wait_and_throw();
            if (busy[1]) ev[1].wait_and_throw();
        } else {
            size_t done = 0;
            while (done < restore_bytes) {
                const size_t cnt = std::min(h_io_bytes, restore_bytes - done);
                std::memcpy(h_io_stage, h_output_packed.data() + done, cnt);
                q_compute.memcpy(dst + done, h_io_stage, cnt).wait_and_throw();
                done += cnt;
            }
        }
        const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        st.head_alias_restore_ms += ms;
        st.h2d_bytes += restore_bytes;
        st.h2d_ms += ms;
        output_dirty = false;
        output_dirty_bytes = 0;
    }
    int32_t decode_scratch_rows = 1;
    static constexpr int32_t PLE_PF_CHUNK = 256;
    static constexpr int32_t GDN_PF_CHUNK = 512;

    // Prefill HC view (inside d_union_base; decode/verify graphs keep dedicated decode_rows d_hc_* pointers)
    float * d_pf_hc_xn        = nullptr;
    gpu::BlockQ8_1 * d_pf_hc_xn_q8 = nullptr;
    float * d_pf_hc_lo_inject = nullptr;
    float * d_pf_hc_lo_silu   = nullptr;
    gpu::BlockQ8_1 * d_pf_hc_lo_silu_q8 = nullptr;
    float * d_pf_hc_gate      = nullptr;

    // PLE view
    float * d_ple_key      = nullptr;
    float * d_ple_val      = nullptr;
    float * d_ple_gated    = nullptr;
    float * d_ple_normed   = nullptr;
    float * d_ple_conv_out = nullptr;
    float * d_pf_ple_emb   = nullptr;
    float * d_pf_ple_query = nullptr;

    // DeltaNet view
    float * d_gdn_qkvz     = nullptr;
    float * d_gdn_ba       = nullptr;
    float * d_gdn_conv_out = nullptr;
    float * d_gdn_attn_out = nullptr;
    gpu::BlockQ8_1 * d_gdn_attn_q8 = nullptr;

    // QSA view
    float *    d_qsa_q        = nullptr;
    float *    d_qsa_gate     = nullptr;
    float *    d_qsa_qkv_raw  = nullptr;
    // Device KV stage, one per sparse-attention layer: rows 0..pos of the K/V the GPU attention
    // of a decode token reads. It has to outlive the aliased union scratch of the layers in
    // between, and every layer has its own K/V history.
    std::array<uint16_t *, N_QSA_LAYERS> d_qsa_k_stage{};
    std::array<uint16_t *, N_QSA_LAYERS> d_qsa_v_stage{};
    float *    d_idx_q        = nullptr;
    float *    d_idx_k_raw    = nullptr;
    float *    d_idx_qk_raw   = nullptr;
    float *    d_idx_scores   = nullptr;
    float *    d_qsa_kqv_out  = nullptr;
    gpu::BlockQ8_1 * d_qsa_kqv_q8 = nullptr;
    uint8_t *  d_qsa_d2h_pkg  = nullptr;
    uint16_t * d_qsa_kv_step  = nullptr;
    // Scratch of the split decode attention: per-split partial accumulators and (max, sum).
    float *    d_qsa_part_o   = nullptr;
    float *    d_qsa_part_ml  = nullptr;
    // Long-context (nv > IDX_TOP_BLOCKS) GPU selection: per-layer block scores, the selected
    // block ids, the position list and n_sel, all read by the attention kernel of the decode
    // graph. qsa_sel_max_nv is the grid bound of the score kernel (a build-time constant of the
    // recorded graph); the real nv comes from d_g_pos.
    float *   d_qsa_sel_scores = nullptr;
    int32_t * d_qsa_sel_blocks = nullptr;
    int32_t * d_qsa_sel_pos = nullptr;
    int32_t * d_qsa_sel_n = nullptr;
    // QWEN4_QSA_SELFCHECK=1 ring buffers of the decode graph (see record_decode_graph).
    std::array<uint8_t *, N_QSA_LAYERS> h_sc_pkg{};
    std::array<float *,   N_QSA_LAYERS> h_sc_idxq{};
    std::array<float *,   N_QSA_LAYERS> h_sc_out{};
    std::array<float *,   N_QSA_LAYERS> h_sc_scores{};
    std::array<uint16_t *, N_QSA_LAYERS> h_sc_pooled{};
    // The device stage matches the host KV cache through stage_valid[qi]. Launch-by-launch
    // verification only advances the host cache, so qsa_stage_sync fills any gap before graph
    // replay. The source pages are contiguous within each 4K-token page.
    std::array<int32_t, N_QSA_LAYERS> stage_valid{};
    int32_t qsa_stage_rows = 0;
    // Lazy pinned USM-host KV pages for positions >= qsa_stage_rows (scales to 256K with 0 extra VRAM).
    int32_t qsa_max_pages = 0;
    std::array<std::vector<uint16_t *>, N_QSA_LAYERS> h_qsa_k_pages{};
    std::array<std::vector<uint16_t *>, N_QSA_LAYERS> h_qsa_v_pages{};
    std::array<const uint16_t **, N_QSA_LAYERS> d_qsa_k_pages{};
    std::array<const uint16_t **, N_QSA_LAYERS> d_qsa_v_pages{};
    std::array<int32_t, N_QSA_LAYERS> kv_host_valid{};
    std::vector<uint8_t> qsa_page_in_vram;
    bool kv_i8_on = false;
    bool kv_v4_on = false;
    bool kv_grow_on = false;
    int32_t kv_grow_max_pages = 10;
    int32_t qsa_vram_slabs_used = 0;
    int32_t qsa_vram_rows = 0;
    int32_t * d_qsa_vram_rows = nullptr;
    std::vector<uint8_t> h_kv_i8_stage;
    uint8_t * h_kv_i8_row_buf = nullptr; // N_QSA_LAYERS * 2 (tok) * 2 (K+V) * QSA_I8_ROW_BYTES pinned
    double pf_cpu_cost_scale = 1.0;
    std::string expert_profile_path;
    uint64_t profile_counts[N_LAYERS][N_EXPERTS]{};
    uint64_t profile_last_save_fwd = 0;
    // VRAM block cache of host-page KV rows (launch_qsa_host_cache_fill); 0 blocks = off.
    int32_t qsa_hc_blocks = 0;
    std::array<uint16_t *, N_QSA_LAYERS> d_qsa_hc_k{};
    std::array<uint16_t *, N_QSA_LAYERS> d_qsa_hc_v{};
    std::array<int32_t *, N_QSA_LAYERS> d_qsa_hc_tags{};
    void qsa_hc_invalidate() {
        for (int32_t qi = 0; qi < N_QSA_LAYERS; ++qi) {
            if (d_qsa_hc_tags[qi]) q_compute.memset(d_qsa_hc_tags[qi], 0xFF, 2 * static_cast<size_t>(qsa_hc_blocks) * sizeof(int32_t));
        }
    }
    void mtp_hc_invalidate() {
        if (d_mtp_hc_tags) q_compute.memset(d_mtp_hc_tags, 0xFF, 2 * static_cast<size_t>(mtp_hc_blocks) * sizeof(int32_t));
    }
    // QWEN4_QSA_HCACHE_OFF=1 (A/B timing): keep the allocation, read the host pages.
    static bool hcache_off() {
        static const bool off = std::getenv("QWEN4_QSA_HCACHE_OFF") != nullptr;
        return off;
    }
    // Cache size in blocks for a context of C rows (QWEN4_QSA_HCACHE_BLOCKS, power of two >= 16).
    static int32_t qsa_hc_blocks_for(int32_t) {
        const int32_t n = env_int("QWEN4_QSA_HCACHE_BLOCKS", 1024);
        return (n < 4 * gpu::QSA_HCACHE_WAYS || (n & (n - 1))) ? 0 : n;
    }
    // Adds the block cache of layer qi to a KV source and returns it.
    gpu::QsaKvSource with_hcache(gpu::QsaKvSource kv, int32_t qi) const {
        kv.i8_pages = kv_i8_on;
        kv.v4_pages = kv_v4_on;
        kv.vram_rows_dev = d_qsa_vram_rows;
        if (qsa_hc_blocks > 0 && !hcache_off()) {
            kv.cache_k = d_qsa_hc_k[qi];
            kv.cache_v = d_qsa_hc_v[qi];
            kv.cache_tags = d_qsa_hc_tags[qi];
            kv.cache_blocks = qsa_hc_blocks;
        }
        return kv;
    }
    // K/V scratch of the multi-token branch whose attention runs on the host (one row per
    // token of the batch, in the aliased union; the per-layer stages are never touched there).
    uint16_t * d_qsa_k_scratch = nullptr;
    // Sparse prefill attention on the GPU (idx_score_chunk tokens per pass, union scratch).
    static constexpr int PF_ATTN_SPLITS = 8;
    int32_t * d_pf_sel_pos = nullptr;      // [chunk][QSA_SEL_MAX]
    int32_t * d_pf_sel_blocks = nullptr;   // [chunk][IDX_TOP_BLOCKS]
    int32_t * d_pf_sel_n = nullptr;        // [chunk]
    float * d_pf_part_o = nullptr;         // [chunk][N_KV_HEADS * PF_ATTN_SPLITS * GQA_GROUP][HEAD_DIM]
    float * d_pf_part_ml = nullptr;        // [chunk][N_KV_HEADS * PF_ATTN_SPLITS * GQA_GROUP][2]
    uint16_t * d_qsa_v_scratch = nullptr;
    int32_t idx_score_chunk = 32;

    // MoE view
    float *   d_moe_logits       = nullptr;
    int32_t * d_top_idx          = nullptr;
    float *   d_top_w            = nullptr;
    uint8_t * d_moe_ctrl_pkg     = nullptr;
    gpu::DeviceHitPlan * d_hit_plan = nullptr;
    float *   d_shexp_gate_logit = nullptr;
    float *   d_shexp_gate       = nullptr;
    float *   d_shexp_up         = nullptr;
    float *   d_shexp_out        = nullptr;
    float *   d_hit_hidden       = nullptr;
    gpu::BlockQ8_1 * d_shexp_hidden_q8 = nullptr;
    gpu::BlockQ8_1 * d_hit_hidden_q8   = nullptr;
    float *   d_pf_shexp_gate    = nullptr;
    float *   d_pf_shexp_up      = nullptr;
    float *   d_pf_shexp_out     = nullptr;
    gpu::BlockQ8_1 * d_pf_shexp_hidden_q8 = nullptr;
    float *   d_pf_cpu_moe_out   = nullptr;
    gpu::BlockQ8_1 * d_moe_hid_q8      = nullptr;
    gpu::PrefillBucketTile * d_bucket_tiles = nullptr;
    int32_t max_bucket_tiles     = 0;
    uint8_t * d_gpu_slot_mask    = nullptr;
    float *   d_cpu_moe_out      = nullptr;
    int32_t * d_tok_list         = nullptr;
    int32_t * d_slot_list        = nullptr;
    sycl::ext::oneapi::bfloat16 * d_tok_exp = nullptr;

    // Strata dynamic cache metadata
    std::vector<SlotMeta> slots;
    int32_t slot_of[N_LAYERS][N_EXPERTS]{};
    std::array<int32_t, N_LAYERS> layer_cached_cnt{};
    uint32_t miss_freq[N_LAYERS][N_EXPERTS]{};
    uint64_t current_fwd_id = 0;
    int32_t clock_hand = 0;
    int32_t n_free_slots = 0;
    int32_t token_evictions = 0;
    // Swap deferred to the next GPU window (highest-frequency miss of the step so far).
    int32_t pending_promo_il = -1;
    int32_t pending_promo_e = -1;
    gpu::SlotPtrUpdates decode_ptr_updates{};
    std::atomic<bool> slot_ptrs_full_sync_needed{false};

    // ---- Decode MoE host bridge (see gpu_bridge.hpp / moe_bridge.hpp) ----
    // All bookkeeping stays on the main thread: expert swaps are packed in
    // small chunks inside the doorbell wait, i.e. while the GPU runs the
    // attention of the layer, so no helper thread owns cache metadata.
    bool bridge_on = false;
    std::unique_ptr<MoeWorkerPool> pool;
    std::vector<MoeDoorbell *> h_doorbell; // pinned, one slot per layer
    std::vector<MoeCpuOut *> h_cpu_out;    // pinned, one slot per layer
    uint32_t router_seq = 0;               // doorbell sequence == router launch counter
    std::array<int32_t, N_LAYERS> last_router_launch{}; // guarded by promo_lock
    int32_t router_launched = 0;
    int32_t router_completed = 0;          // doorbell of this launch index was seen
    int32_t doorbell_layer = -1;           // layer of the most recent doorbell
    // Swap whose slot is chosen but whose bytes are still being packed.
    int32_t pack_slot = -1;
    int32_t pack_ring = -1;
    size_t pack_done = 0;
    uint32_t bridge_errors = 0;

    Impl() = default;

    ~Impl() {
        if (routing_dump) std::fclose(routing_dump);
        cleanup();
    }

    void cleanup() {
        promo_thread_stop();
        g_exec.reset();
        g_exec_alt.reset();
        g_exec_sparse.reset();
        g_exec_sparse_alt.reset();
        g_ple_main = nullptr;
        g_ple_main_sparse = nullptr;
        g_sparse_recorded = false;
        shutdown_bridge();
        try {
            if (q_compute.get_device().is_gpu()) q_compute.wait();
        } catch (...) {}
        try {
            if (q_dma.get_device().is_gpu()) q_dma.wait();
        } catch (...) {}
        try {
            if (q_mtp.get_device().is_gpu()) q_mtp.wait();
        } catch (...) {}

        auto free_dev = [&](auto *& p) {
            if (p) { sycl::free(p, ctx); p = nullptr; }
        };
        auto free_host = [&](auto *& p) {
            host_free(p); p = nullptr;
        };

        for (auto & p : d_moe_chunks) free_dev(p);
        free_dev(d_state_scratch);
        free_dev(d_dense);
        for (auto & p : h_prefill_exp) free_host(p);
        for (auto & p : h_promo_ring) free_host(p);
        free_host(h_slot_ptrs);
        free_host(h_qsa_kqv_q8);
        free_host(h_qsa_kqv);
        free_host(h_qsa_kv_step);
        for (int32_t qi = 0; qi < N_QSA_LAYERS; ++qi) {
            for (size_t pg = 0; pg < h_qsa_k_pages[qi].size(); ++pg) {
                const bool in_vram = pg < qsa_page_in_vram.size() && qsa_page_in_vram[pg];
                if (!in_vram) {
                    free_host(h_qsa_k_pages[qi][pg]);
                    free_host(h_qsa_v_pages[qi][pg]);
                } else {
                    h_qsa_k_pages[qi][pg] = nullptr;
                    h_qsa_v_pages[qi][pg] = nullptr;
                }
            }
            h_qsa_k_pages[qi].clear();
            h_qsa_v_pages[qi].clear();
        }
        qsa_page_in_vram.clear();
        kv_host_valid.fill(0);
        for (auto & p : h_sc_pkg) free_host(p);
        for (auto & p : h_sc_idxq) free_host(p);
        for (auto & p : h_sc_out) free_host(p);
        for (auto & p : h_sc_scores) free_host(p);
        for (auto & p : h_sc_pooled) free_host(p);
        stage_valid.fill(0);
        qsa_stage_rows = 0;
        free_host(h_ple_pin);
        free_host(h_emb_pin);
        free_host(h_ctrl_pkg);
        free_host(h_decode_cout);
        for (uint32_t * p : h_g_flag) free_host(p);
        for (float * p : h_g_rows) free_host(p);
        for (uint8_t * p : h_g_pkg) free_host(p);
        free_graph_buffers();
        free_verify_buffers();
        h_g_flag.clear();
        h_g_rows.clear();
        h_g_pkg.clear();
        free_host(h_moe_meta);
        save_expert_profile();
        free_host(h_kv_i8_row_buf);
        if (d_mrope_tab) { sycl::free(d_mrope_tab, q_compute); d_mrope_tab = nullptr; mrope_tab_cap = 0; }
        if (d_mrope_delta) { sycl::free(d_mrope_delta, q_compute); d_mrope_delta = nullptr; }
        mrope_cells = 0; mrope_delta = 0; h_mrope_tab.clear();
        free_host(h_io_stage);
        free_mtp_buffers();
        // The arena chunks go last: every host pointer above was carved out of them.
        host_arena.clear(ctx);
    }

    void save_expert_profile() {
        if (expert_profile_path.empty()) return;
        uint64_t total = 0;
        for (int il = 0; il < N_LAYERS; ++il)
            for (int e = 0; e < N_EXPERTS; ++e) total += profile_counts[il][e];
        if (total == 0) return;
        const std::string tmp = expert_profile_path + ".tmp";
        std::FILE * f = std::fopen(tmp.c_str(), "wb");
        if (!f) return;
        const uint32_t hdr[4] = {0x51344550u, 1u, static_cast<uint32_t>(N_LAYERS), static_cast<uint32_t>(N_EXPERTS)};
        const bool ok = std::fwrite(hdr, sizeof(uint32_t), 4, f) == 4 &&
                        std::fwrite(profile_counts, sizeof(uint64_t), N_LAYERS * N_EXPERTS, f) == N_LAYERS * N_EXPERTS;
        std::fclose(f);
        if (ok) std::rename(tmp.c_str(), expert_profile_path.c_str());
    }

    void prewarm_expert_profile(const Qwen4Weights & w) {
        if (expert_profile_path.empty() || slots.size() <= 64) return;
        std::FILE * f = std::fopen(expert_profile_path.c_str(), "rb");
        if (!f) return;
        uint32_t hdr[4]{};
        bool ok = std::fread(hdr, sizeof(uint32_t), 4, f) == 4 &&
                  hdr[0] == 0x51344550u && hdr[1] == 1u &&
                  hdr[2] == static_cast<uint32_t>(N_LAYERS) && hdr[3] == static_cast<uint32_t>(N_EXPERTS) &&
                  std::fread(profile_counts, sizeof(uint64_t), N_LAYERS * N_EXPERTS, f) == N_LAYERS * N_EXPERTS;
        std::fclose(f);
        if (!ok) {
            std::memset(profile_counts, 0, sizeof(profile_counts));
            return;
        }
        struct Entry { uint64_t cnt; int16_t il; int16_t e; };
        std::vector<Entry> ranked;
        ranked.reserve(N_LAYERS * N_EXPERTS);
        for (int il = 0; il < N_LAYERS; ++il) {
            for (int e = 0; e < N_EXPERTS; ++e) {
                if (profile_counts[il][e] > 0) {
                    ranked.push_back({profile_counts[il][e], static_cast<int16_t>(il), static_cast<int16_t>(e)});
                }
            }
        }
        if (ranked.empty()) return;
        std::sort(ranked.begin(), ranked.end(), [](const Entry & a, const Entry & b) { return a.cnt > b.cnt; });
        const size_t target = std::min(ranked.size(), (slots.size() * 65) / 100);
        const auto t0 = std::chrono::steady_clock::now();
        size_t loaded = 0;
        for (size_t i = 0; i < target; i += PROMO_RING_ENTRIES) {
            const size_t batch = std::min<size_t>(PROMO_RING_ENTRIES, target - i);
            std::array<sycl::event, PROMO_RING_ENTRIES> evs;
            for (size_t j = 0; j < batch; ++j) {
                const auto & ent = ranked[i + j];
                const size_t s = loaded + j;
                pack_expert_bytes(w.layers[ent.il], ent.e, h_promo_ring[j]);
                evs[j] = q_dma.memcpy(slots[s].ptr, h_promo_ring[j], EXP_TOTAL_BYTES);
            }
            for (size_t j = 0; j < batch; ++j) evs[j].wait_and_throw();
            for (size_t j = 0; j < batch; ++j) {
                const auto & ent = ranked[i + j];
                const size_t s = loaded + j;
                slots[s].state = SlotState::READY;
                slots[s].layer = ent.il;
                slots[s].exp   = ent.e;
                slots[s].freq  = 2u;
                slots[s].last_use_fwd = 1;
                slot_of[ent.il][ent.e] = static_cast<int32_t>(s);
                ++layer_cached_cnt[ent.il];
                record_slot_ptr(ent.il, ent.e, slots[s].ptr, false);
            }
            loaded += batch;
        }
        q_compute.wait_and_throw();
        n_free_slots = static_cast<int32_t>(slots.size() - loaded);
        clock_hand = static_cast<int32_t>(loaded % slots.size());
        const double sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        std::fprintf(stderr, "EXPERT-PROFILE: prewarmed %zu/%zu slots from %s in %.3fs\n",
                     loaded, slots.size(), expert_profile_path.c_str(), sec);
    }

    void record_slot_ptr(int32_t il, int32_t e, uint8_t * ptr, bool queue_decode_upd) {
        if (il < 0 || e < 0) return;
        const int32_t flat = il * N_EXPERTS + e;
        h_slot_ptrs[flat] = ptr;
        if (!queue_decode_upd || slot_ptrs_full_sync_needed.load(std::memory_order_relaxed)) {
            slot_ptrs_full_sync_needed.store(true, std::memory_order_relaxed);
            return;
        }
        for (int i = 0; i < decode_ptr_updates.count; ++i) {
            if (decode_ptr_updates.flat_idx[i] == flat) {
                decode_ptr_updates.ptrs[i] = ptr;
                return;
            }
        }
        if (decode_ptr_updates.count < 16) {
            const int k = decode_ptr_updates.count++;
            decode_ptr_updates.flat_idx[k] = flat;
            decode_ptr_updates.ptrs[k]     = ptr;
        } else {
            slot_ptrs_full_sync_needed.store(true, std::memory_order_relaxed);
            decode_ptr_updates.count = 0;
        }
    }

    void poll_promotions() {
        for (int r = 0; r < PROMO_RING_ENTRIES; ++r) {
            if (!h_promo_busy[r]) continue;
            const int32_t s = h_promo_slot[r];
            if (s < 0) {
                // Command-graph decoding: the swap thread reports this copy.
                if (promo_th.joinable()) continue;
                h_promo_busy[r] = false;
                continue;
            }
            if (s == pack_slot) continue;   // still packing: its dma_ev belongs to an older copy
            bool complete = false, broken = false;
            try {
                complete = slots[s].dma_ev.get_info<sycl::info::event::command_execution_status>() ==
                           sycl::info::event_command_status::complete;
            } catch (...) {
                broken = true;   // the copy failed: the slot must not be marked as landed
            }
            if (complete || broken) {
                if (broken) {
                    promo_abandon_slot(s);
                } else {
                    slots[s].state = SlotState::READY;
                    slots[s].promo_buf_idx = -1;
                    record_slot_ptr(slots[s].layer, slots[s].exp, slots[s].ptr, true);
                }
                h_promo_busy[r] = false;
                h_promo_slot[r] = -1;
            }
        }
    }

    void flush_promotions() {
        for (int r = 0; r < PROMO_RING_ENTRIES; ++r) {
            if (!h_promo_busy[r]) continue;
            const int32_t s = h_promo_slot[r];
            if (s < 0 && promo_th.joinable()) continue;
            if (s == pack_slot) continue;   // still packing: not this copy's event
            if (s >= 0) {
                bool landed = true;
                try {
                    slots[s].dma_ev.wait_and_throw();
                } catch (...) {
                    landed = false;
                }
                slots[s].promo_buf_idx = -1;
                if (landed) {
                    slots[s].state = SlotState::READY;
                    record_slot_ptr(slots[s].layer, slots[s].exp, slots[s].ptr, false);
                } else {
                    promo_abandon_slot(s);
                }
            }
            h_promo_busy[r] = false;
            h_promo_slot[r] = -1;
        }
        if (promo_th.joinable()) promo_drain();
    }

    int32_t pick_cache_slot_for(
            int32_t il,
            int32_t e,
            bool allow_evict_current_minus1 = false,
            int32_t exclude_layer = -1,
            bool is_prefill = false,
            int32_t exclude_layer2 = -1) {
        if (slots.empty()) return -1;
        const int32_t total = static_cast<int32_t>(slots.size());
        if (n_free_slots > 0) {
            for (int32_t step = 0; step < total; ++step) {
                const int32_t cand = (clock_hand + step) % total;
                if (slots[cand].state == SlotState::FREE) {
                    clock_hand = (cand + 1) % total;
                    --n_free_slots;
                    slot_of[il][e] = cand;
                    ++layer_cached_cnt[il];
                    return cand;
                }
            }
        }

        const uint64_t guard_fwd = allow_evict_current_minus1 ? current_fwd_id : (current_fwd_id > 0 ? current_fwd_id - 1 : 0);
        for (int32_t pass = 0; pass < total * 3; ++pass) {
            const int32_t cand = clock_hand;
            clock_hand = (clock_hand + 1) % total;
            auto & sm = slots[cand];
            if (cand == pack_slot) continue;   // still being packed: its dma_ev is an older copy's
            if (sm.state == SlotState::PROMOTING) {
                if (promo_th.joinable()) {
                    // Its completion is reported by the swap thread; never reuse it before that.
                    continue;
                }
                bool complete = false, broken = false;
                try {
                    complete = sm.dma_ev.get_info<sycl::info::event::command_execution_status>() ==
                               sycl::info::event_command_status::complete;
                } catch (...) {
                    broken = true;   // the copy failed: the slot keeps stale weights
                }
                if (complete || broken) {
                    const int r = sm.promo_buf_idx;
                    if (r >= 0) {
                        h_promo_busy[r] = false;
                        h_promo_slot[r] = -1;
                    }
                    sm.promo_buf_idx = -1;
                    if (broken) {
                        const int32_t dead = cand;
                        --clock_hand;
                        if (clock_hand < 0) clock_hand += total;
                        promo_abandon_slot(dead);
                        continue;
                    }
                    sm.state = SlotState::READY;
                    record_slot_ptr(sm.layer, sm.exp, sm.ptr, !is_prefill);
                } else {
                    continue;
                }
            }
            if (exclude_layer >= 0 && sm.layer == exclude_layer) continue;
            if (exclude_layer2 >= 0 && sm.layer == exclude_layer2) continue;
            if (allow_evict_current_minus1) {
                if (sm.last_use_fwd >= guard_fwd) continue;
            } else {
                // An entry used this recently stays (one step launch-by-launch, eight with the graph).
                const uint64_t guard = promo_th.joinable() ? PROMO_AGE_TOKENS : 1;
                if (sm.last_use_fwd + guard >= current_fwd_id) continue;
            }
            if (sm.freq > 0) {
                --sm.freq;
                continue;
            }
            // Evict cand
            if (sm.layer >= 0 && sm.exp >= 0) {
                slot_of[sm.layer][sm.exp] = -1;
                --layer_cached_cnt[sm.layer];
                record_slot_ptr(sm.layer, sm.exp, nullptr, !is_prefill);
            }
            slot_of[il][e] = cand;
            ++layer_cached_cnt[il];
            return cand;
        }
        return -1;
    }

    uint64_t dbg_promo_calls = 0, dbg_promo_ring = 0, dbg_promo_freq = 0, dbg_promo_slot = 0, dbg_promo_done = 0;
    // Chooses a slot for a cache miss, evicts its previous expert and reserves a pack buffer
    // (`ring_idx`). Bookkeeping only: the caller packs the expert and issues the copy.
    // A routing dump line is "<forward id> <layer> <row> <8 ids> <8 weights> | h .. m ..".
    bool load_routing_replay(const std::string & path, std::string & err) {
        FILE * f = std::fopen(path.c_str(), "r");
        if (!f) { err = "cannot open the routing replay file " + path; return false; }
        char line[512];
        long n_lines = 0;
        while (std::fgets(line, sizeof(line), f)) {
            unsigned long long fid = 0;
            int32_t layer = -1, row = -1;
            const char * p = line;
            int consumed = 0;
            if (std::sscanf(p, "%llu %d %d%n", &fid, &layer, &row, &consumed) != 3) continue;
            if (row < 0 || row > 1 || layer < 0 || layer >= N_LAYERS) continue;
            p += consumed;
            auto & ids = replay_table[fid];
            // Row 0 of every layer, then row 1 (the draft) of a two-token verification step.
            ids.resize(static_cast<size_t>(row + 1) * N_LAYERS * N_EXPERTS_USED);
            const size_t base = static_cast<size_t>(row) * N_LAYERS * N_EXPERTS_USED;
            bool ok_line = true;
            for (int32_t k = 0; k < N_EXPERTS_USED; ++k) {
                int32_t e = -1;
                if (std::sscanf(p, "%d%n", &e, &consumed) != 1) { ok_line = false; break; }
                p += consumed;
                if (e < 0 || e >= N_EXPERTS) ok_line = false;
                ids[base + static_cast<size_t>(layer) * N_EXPERTS_USED + k] = e;
            }
            if (!ok_line) {
                std::snprintf(line, sizeof(line), " (bad routing line for step %llu layer %d)", fid, layer);
                err = "malformed routing replay file " + path + line;
                std::fclose(f);
                return false;
            }
            ++n_lines;
        }
        std::fclose(f);
        if (replay_table.empty()) { err = "the routing replay file " + path + " has no decode lines"; return false; }
        std::fprintf(stderr, "REPLAY: %ld routing lines, %zu decode steps from %s\n", n_lines, replay_table.size(), path.c_str());
        return true;
    }

    int32_t promotion_choose(int32_t il, int32_t e, int32_t exclude_layer, int32_t & ring_idx) {
        ring_idx = -1;
        // QWEN4_STATIC_DECODE_CACHE=1 freezes the expert cache during decode: both decode
        // paths then see the same hits and misses, so their tokens must be identical.
        static const bool frozen = std::getenv("QWEN4_STATIC_DECODE_CACHE") != nullptr;
        if (frozen) return -1;
        if (slots.empty()) return -1;
        if (slot_of[il][e] >= 0) return -1;
        ++dbg_promo_calls;

        poll_promotions();
        // Launch-by-launch decoding: when the cache still has free slots, admit eagerly; once
        // full, require freq >= 4 and cap evictions per token. Command-graph decoding: the
        // copies run in the swap thread, but a 1.625 MiB copy over PCIe still costs the kernels
        // of the next step ~120 us (measured with QWEN4_GHOST_PROMOS, whatever the engine or
        // pacing), about four CPU misses' worth: so a miss is promoted at its k-th occurrence
        // (QWEN4_PROMO_K, k=1 promotes every miss), up to the per-step quota.
        if (promo_th.joinable()) {
            if (token_promos >= PROMO_QUOTA || miss_freq[il][e] < promo_k()) { ++dbg_promo_freq; return -1; }
        } else if (n_free_slots == 0 && (miss_freq[il][e] < 4 || token_evictions >= 6)) {
            ++dbg_promo_freq;
            return -1;
        }
        int free_r = -1;
        for (int r = 0; r < PROMO_RING_ENTRIES; ++r) {
            if (!h_promo_busy[r]) {
                free_r = r;
                break;
            }
        }
        if (free_r < 0) { ++dbg_promo_ring; return -1; }
        const bool was_full = (n_free_slots == 0);

        const int32_t cand = pick_cache_slot_for(il, e, false, exclude_layer, false);
        if (cand < 0) { ++dbg_promo_slot; return -1; }
        ++dbg_promo_done;

        miss_freq[il][e] = 0;
        auto & sm = slots[cand];
        if (sm.layer >= 0 && sm.exp >= 0) {
            miss_freq[sm.layer][sm.exp] = 0;
        }
        sm.state = SlotState::PROMOTING;
        sm.layer = static_cast<int16_t>(il);
        sm.exp = static_cast<int16_t>(e);
        sm.freq = promo_th.joinable() ? 1u : (was_full ? 4u : 2u);
        if (was_full) ++token_evictions;
        sm.last_use_fwd = current_fwd_id;
        sm.promo_buf_idx = static_cast<int8_t>(free_r);
        h_promo_busy[free_r] = true;
        h_promo_slot[free_r] = cand;
        ring_idx = free_r;
        ++token_promos;
        return cand;
    }

    void trigger_decode_promotion(int32_t il, int32_t e, int32_t exclude_layer = -1) {
        int32_t r = -1;
        const int32_t cand = promotion_choose(il, e, exclude_layer, r);
        if (cand < 0) return;
        auto & sm = slots[cand];
        pack_expert_bytes(weights->layers[il], e, h_promo_ring[r]);
        sm.dma_ev = q_dma.memcpy(sm.ptr, h_promo_ring[r], EXP_TOTAL_BYTES);
        (void)sm.dma_ev.get_info<sycl::info::event::command_execution_status>();
        ++st.moe_promotions;
    }

    // ------------------------------------------------------------------
    // Decode MoE host bridge (single-threaded orchestration on the main thread)
    // ------------------------------------------------------------------

    static void pin_thread(int cpu) {
        if (cpu < 0) return;
        cpu_set_t allowed;
        CPU_ZERO(&allowed);
        if (pthread_getaffinity_np(pthread_self(), sizeof(allowed), &allowed) != 0 || !CPU_ISSET(cpu, &allowed)) {
            return;
        }
        cpu_set_t want;
        CPU_ZERO(&want);
        CPU_SET(cpu, &want);
        pthread_setaffinity_np(pthread_self(), sizeof(want), &want);
    }

    bool setup_bridge(const Qwen4Weights & w, std::string & err) {
        h_doorbell.resize(N_LAYERS);
        h_cpu_out.resize(N_LAYERS);
        for (int32_t il = 0; il < N_LAYERS; ++il) {
            h_doorbell[il] = host_new<MoeDoorbell>(1);
            h_cpu_out[il] = host_new<MoeCpuOut>(1);
            if (!h_doorbell[il] || !h_cpu_out[il]) {
                err = "sycl::malloc_host failed for the MoE bridge rings";
                return false;
            }
            std::memset(h_doorbell[il], 0, sizeof(MoeDoorbell));
            std::memset(h_cpu_out[il], 0, sizeof(MoeCpuOut));
        }

        // CPU layout: the main thread owns the first allowed core, the workers
        // get the next ones (one per physical core when the mask allows).
        std::vector<int> cpus;
        {
            cpu_set_t allowed;
            CPU_ZERO(&allowed);
            if (pthread_getaffinity_np(pthread_self(), sizeof(allowed), &allowed) == 0) {
                pf_full_mask = allowed;
                pf_have_mask = true;
                pf_n_cpus = CPU_COUNT(&allowed);
                if (opts.bridge_workers < 0) {
                    cpus = available_core_cpus(allowed);
                } else {
                    for (int c = 0; c < CPU_SETSIZE; ++c) {
                        if (CPU_ISSET(c, &allowed)) cpus.push_back(c);
                    }
                }
            }
        }
        std::vector<int> worker_cpus;
        const int n_cpus = static_cast<int>(cpus.size());
        const int want_workers = opts.bridge_workers >= 0
            ? opts.bridge_workers
            : MoeWorkerPool::max_workers();
        for (int i = 0; i < want_workers && 1 + i < n_cpus; ++i) {
            worker_cpus.push_back(cpus[1 + i]);
        }

        pool = std::make_unique<MoeWorkerPool>();
        if (!pool->start(w, worker_cpus, err)) {
            pool.reset();
            return false;
        }
        pool->set_spin_us(opts.bridge_spin_us);
        // After the workers exist: they pin themselves to the CPUs above and
        // would otherwise inherit this single-core mask.
        if (cpus.size() >= 2) pin_thread(cpus[0]);
        return true;
    }

    void shutdown_bridge() {
        if (pool) {
            pool->stop();
            pool.reset();
        }
        for (MoeDoorbell *& p : h_doorbell) {
            host_free(p); p = nullptr;
        }
        for (MoeCpuOut *& p : h_cpu_out) {
            host_free(p); p = nullptr;
        }
        h_doorbell.clear();
        h_cpu_out.clear();
    }

    // Copies bytes [off, off + len) of an expert's packed layout (gate | up | down).
    static void pack_expert_bytes_range(const Qwen4LayerWeights & lw, int32_t e, size_t off, size_t len, uint8_t * dst) {
        const uint8_t * srcs[3] = {
            lw.ffn_gate_exps.expert_ptr(e, EXP_GATE_BYTES),
            lw.ffn_up_exps.expert_ptr(e, EXP_UP_BYTES),
            lw.ffn_down_exps.expert_ptr(e, EXP_DOWN_BYTES)};
        const size_t sizes[3] = {EXP_GATE_BYTES, EXP_UP_BYTES, EXP_DOWN_BYTES};
        size_t pos = 0;
        for (int t = 0; t < 3 && len > 0; ++t) {
            if (off < pos + sizes[t]) {
                const size_t in = off - pos;
                const size_t n = std::min(len, sizes[t] - in);
                std::memcpy(dst, srcs[t] + in, n);
                dst += n;
                len -= n;
                off += n;
            }
            pos += sizes[t];
        }
    }

    // Starts an expert swap: picks the slot (never one a still-pending router or
    // hit kernel may reference), evicts, and enters the packing state.
    bool promotion_begin(int32_t il, int32_t e, int32_t exclude_a, int32_t exclude_b) {
        if (slots.empty() || pack_slot >= 0) return false;
        if (il < 0 || e < 0 || slot_of[il][e] >= 0) return false;
        poll_promotions();
        int32_t free_r = -1;
        for (int r = 0; r < PROMO_RING_ENTRIES; ++r) {
            if (!h_promo_busy[r]) {
                free_r = r;
                break;
            }
        }
        if (free_r < 0) return false;
        // Eager admission while slots are free; afterwards require repeat misses
        // and cap the evictions per token (same policy as the non-bridge path).
        if (n_free_slots == 0 && (miss_freq[il][e] < 4 || token_evictions >= 6)) return false;

        const bool was_full = (n_free_slots == 0);
        const int32_t cand = pick_cache_slot_for(il, e, false, exclude_a, false, exclude_b);
        if (cand < 0) return false;

        miss_freq[il][e] = 0;
        auto & sm = slots[cand];
        if (sm.layer >= 0 && sm.exp >= 0) {
            miss_freq[sm.layer][sm.exp] = 0;
        }
        sm.state = SlotState::PROMOTING;
        sm.layer = static_cast<int16_t>(il);
        sm.exp = static_cast<int16_t>(e);
        sm.freq = was_full ? 4 : 2;
        if (was_full) ++token_evictions;
        sm.last_use_fwd = current_fwd_id;
        sm.promo_buf_idx = static_cast<int8_t>(free_r);
        h_promo_busy[free_r] = true;
        h_promo_slot[free_r] = cand;
        pack_slot = cand;
        pack_ring = free_r;
        pack_done = 0;
        return true;
    }

    // Advances the pending pack by at most `chunk` bytes. Returns true once the
    // whole expert is staged and its DMA has been submitted.
    bool promotion_pack_step(size_t chunk) {
        if (pack_slot < 0) return false;
        auto & sm = slots[pack_slot];
        const size_t n = std::min(chunk, EXP_TOTAL_BYTES - pack_done);
        pack_expert_bytes_range(weights->layers[sm.layer], sm.exp, pack_done, n, h_promo_ring[pack_ring] + pack_done);
        pack_done += n;
        if (pack_done < EXP_TOTAL_BYTES) return false;
        sm.dma_ev = q_dma.memcpy(sm.ptr, h_promo_ring[pack_ring], EXP_TOTAL_BYTES);
        (void)sm.dma_ev.get_info<sycl::info::event::command_execution_status>();
        ++st.moe_promotions;
        pack_slot = -1;
        pack_ring = -1;
        return true;
    }

    // Work that fits into a doorbell wait: land finished swaps, start the
    // deferred one and keep packing it in small chunks.
    void bridge_idle_work(int32_t cur_layer) {
        if (pack_slot >= 0) {
            promotion_pack_step(32 << 10);
            return;
        }
        poll_promotions();
        if (pending_promo_il >= 0) {
            const int32_t il = pending_promo_il;
            const int32_t e = pending_promo_e;
            pending_promo_il = -1;
            pending_promo_e = -1;
            // Layers whose router was launched but is not yet complete, plus the
            // one whose hit kernels are queued behind it, may still read their slots.
            promotion_begin(il, e, doorbell_layer, cur_layer);
        }
    }

    // Last swap of a step, started under the lm_head instead of blocking the host.
    void bridge_start_step_end_promotion() {
        const int32_t il = pending_promo_il;
        const int32_t e = pending_promo_e;
        pending_promo_il = -1;
        pending_promo_e = -1;
        if (il < 0 || pack_slot >= 0) return;
        promotion_begin(il, e, N_LAYERS - 1, N_LAYERS - 1);
    }

    // Polls `ev` to completion while landing / packing swaps. The blocking
    // event wait of this runtime costs far more than a spin once the command is done.
    void bridge_wait_event(sycl::event ev, int32_t cur_layer) {
        uint32_t spins = 0;
        for (;;) {
            if (ev.get_info<sycl::info::event::command_execution_status>() ==
                sycl::info::event_command_status::complete) {
                return;
            }
            if ((++spins & 63u) == 0u) bridge_idle_work(cur_layer);
            if (spins > (1u << 28)) {
                ev.wait_and_throw();
                return;
            }
            _mm_pause();
        }
    }

    // Routing statistics + promotion candidate of one layer visit.
    template <int NT>
    void bridge_record_visit(int32_t il, const MoeDoorbell * db) {
        for (int32_t row = 0; row < NT; ++row) {
            st.moe_lookups += N_EXPERTS_USED;
            st.moe_hits += db->n_hit[row];
            st.moe_misses += db->n_miss[row];
            for (int32_t k = 0; k < N_EXPERTS_USED; ++k) {
                const int32_t e = db->ids[row][k];
                bool is_miss = false;
                for (int32_t m = 0; m < db->n_miss[row]; ++m) {
                    if (db->miss_ids[row][m] == e) {
                        is_miss = true;
                        break;
                    }
                }
                if (is_miss) {
                    ++miss_freq[il][e]; ++profile_counts[il][e];
                } else {
                    const int32_t s = slot_of[il][e];
                    if (s >= 0) {
                        slots[s].last_use_fwd = current_fwd_id;
                        slots[s].freq = std::min<uint32_t>(slots[s].freq + 1, 16);
                    }
                }
            }
            if (db->n_miss[row] == 0) continue;
            // Highest-frequency miss not yet in cache.
            int32_t best_e = db->miss_ids[row][0];
            uint32_t best_f = miss_freq[il][best_e];
            for (int32_t m = 1; m < db->n_miss[row]; ++m) {
                const int32_t em = db->miss_ids[row][m];
                if (slot_of[il][em] < 0 && (slot_of[il][best_e] >= 0 || miss_freq[il][em] > best_f)) {
                    best_e = em;
                    best_f = miss_freq[il][em];
                }
            }
            if (pending_promo_il < 0 || best_f > miss_freq[pending_promo_il][pending_promo_e]) {
                pending_promo_il = il;
                pending_promo_e = best_e;
            }
        }
    }

    // Decode MoE of one layer through the host bridge. Returns the pinned host
    // buffer the next layer must add (nullptr when every routed expert was a hit).
    template <int NT>
    const float * moe_decode_layer_bridge(int32_t il) {
        const auto & dl = d_layers[il];
        const auto & lw = weights->layers[il];
        MoeDoorbell * db = h_doorbell[il];
        MoeCpuOut * out = h_cpu_out[il];
        const uint32_t seq = router_seq + 1;

        gpu::launch_matmul(q_compute, GGMLType::F32, dl.ffn_gate_inp, D_MODEL, N_EXPERTS + 1,
                           d_hc_mixed, D_MODEL, d_moe_logits, N_EXPERTS + 1, NT);
        trace.mark(q_compute, "rt", il);

        // Pointer updates travel as kernel arguments; overflow uploads the whole table.
        gpu::SlotPtrUpdates upd;
        if (slot_ptrs_full_sync_needed.load(std::memory_order_relaxed)) {
            q_compute.memcpy(d_slot_ptrs, h_slot_ptrs, static_cast<size_t>(N_LAYERS) * N_EXPERTS * sizeof(uint8_t *));
            slot_ptrs_full_sync_needed.store(false, std::memory_order_relaxed);
            decode_ptr_updates.count = 0;
        } else {
            upd = decode_ptr_updates;
        }
        decode_ptr_updates.count = 0;
        sycl::event ev_router = gpu::launch_moe_router_doorbell_t1<NT>(
            q_compute, d_moe_logits, d_hc_mixed, d_slot_ptrs, il, upd, d_hit_plan, db, seq);
        router_seq = seq;

        // The GPU's share does not depend on the host: queue it right behind the
        // router so it runs under the CPU's misses.
        moe_hit_gate_up<NT>(dl.ffn_gate_shexp, dl.ffn_up_shexp, d_hit_plan, d_hc_mixed_q8, d_shexp_hidden_q8, d_hit_hidden_q8);
        moe_hit_down<NT>(dl.ffn_down_shexp, d_shexp_hidden_q8, d_moe_logits + N_EXPERTS, d_hit_plan, d_hit_hidden_q8, d_block_out);
        trace.mark(q_compute, "moe_g", il);

        {
            GpuTracer::HostTimer ht(trace, "h_dbell");
            const double t0 = host_now_us();
            uint32_t spins = 0;
            while (!moe_doorbell_ready(db, seq, NT)) {
                if ((++spins & 255u) == 0u) bridge_idle_work(il);
                if (host_now_us() - t0 > 3000.0) {
                    // Visibility at kernel end is the documented behaviour of this
                    // runtime; anything longer means the queue stalled.
                    q_compute.wait_and_throw();
                    if (!moe_doorbell_ready(db, seq, NT)) {
                        ++bridge_errors;
                        throw std::runtime_error("MoE doorbell never became visible to the host");
                    }
                    break;
                }
                _mm_pause();
            }
        }
        router_completed = seq;
        doorbell_layer = il;
        bridge_record_visit<NT>(il, db);

        if (routing_dump) {
            for (int32_t row = 0; row < NT; ++row) {
                std::fprintf(routing_dump, "%llu %d %d", static_cast<unsigned long long>(current_fwd_id), il, row);
                for (int k = 0; k < N_EXPERTS_USED; ++k) std::fprintf(routing_dump, " %d", db->ids[row][k]);
                for (int k = 0; k < N_EXPERTS_USED; ++k) std::fprintf(routing_dump, " %.6g", db->w[row][k]);
                std::fprintf(routing_dump, "\n");
            }
        }

        int32_t total_miss = 0;
        for (int32_t row = 0; row < NT; ++row) total_miss += db->n_miss[row];
        if (total_miss == 0) return nullptr;

        {
            GpuTracer::HostTimer ht(trace, "h_cpumiss");
            if (!pool->run(lw, db, out, NT)) {
                ++bridge_errors;
                const uint32_t code = pool->last_error();
                throw std::runtime_error("MoE worker pool failed (" + pool->debug_dump() + ") (code " + std::to_string(code) +
                                         ", layer " + std::to_string(il) + ", rows " + std::to_string(NT) +
                                         ", misses " + std::to_string(db->n_miss[0]) + "/" + std::to_string(db->n_miss[1]) +
                                         ", seq " + std::to_string(seq) + ")");
            }
        }
        if (trace.recording) ++trace.miss_rows;
        trace.host_us("h_nmiss", static_cast<double>(total_miss));
        return out->y[0];
    }

    bool allocate_and_upload(const Qwen4Weights & w, const GpuOptions & o, std::string & err) {
        weights = &w;
        opts = o;
        trace.on = opts.trace;
        trace.steps_left = trace.steps_wanted;
        if (!opts.routing_dump_path.empty()) {
            routing_dump = std::fopen(opts.routing_dump_path.c_str(), "w");
        }
        if (!opts.routing_replay_path.empty()) {
            std::string rerr;
            if (!load_routing_replay(opts.routing_replay_path, rerr)) {
                err = rerr;
                return false;
            }
            if (std::getenv("QWEN4_STATIC_DECODE_CACHE") == nullptr) {
                std::fprintf(stderr, "WARN: --replay-routing without QWEN4_STATIC_DECODE_CACHE=1: the cache evolves "
                                     "differently, so the CPU/GPU split of the replayed experts may differ from the reference\n");
            }
        }
        const int32_t B = std::max(1, opts.max_batch);
        const int32_t decode_rows = w.mtp ? 2 : 1;
        const int32_t C = std::max(1, opts.max_ctx);
        max_blocks = (C + IDX_KPOOL - 1) / IDX_KPOOL;
        const int32_t qsa_chunk_cfg = std::clamp(env_int("QWEN4_QSA_CHUNK", 128), 32, 256);
        idx_score_chunk = std::min(B, qsa_chunk_cfg);

        // Allocate pinned host staging buffers first (sized to cover 256K prefill indexer scores).
        const size_t min_prefill_io =
            static_cast<size_t>(B) * (3 * N_Q_HEADS * HEAD_DIM * sizeof(float) + 2 * QSA_KV_ROW * sizeof(uint16_t)) +
            static_cast<size_t>(idx_score_chunk) * max_blocks * sizeof(float) + (1 << 20);
        h_io_bytes = std::max<size_t>({size_t(32) << 20, static_cast<size_t>(B) * 64 * 1024 + (8 << 20), min_prefill_io});
        h_io_stage = host_new<uint8_t>(h_io_bytes);
        h_moe_meta_bytes = std::max<size_t>(256 << 10, static_cast<size_t>(B) * 256 + (32 << 10));
        h_moe_meta = host_new<uint8_t>(h_moe_meta_bytes);
        if (!h_io_stage || !h_moe_meta) {
            err = "sycl::malloc_host failed for h_io_stage / h_moe_meta";
            return false;
        }
        h_decode_cout = host_new<float>(decode_rows * D_MODEL);
        h_ctrl_pkg = host_new<uint8_t>(decode_rows * (gpu::CTRL_PKG_HDR_BYTES + D_MODEL * sizeof(float)));
        h_emb_pin = host_new<float>(D_MODEL);
        h_ple_pin = host_new<float>(PLE_EMB_DIM);
        h_qsa_kqv = host_new<float>(N_Q_HEADS * HEAD_DIM);
        h_qsa_kqv_q8 = host_new<gpu::BlockQ8_1>((N_Q_HEADS * HEAD_DIM) / 32);
        h_qsa_kv_step = host_new<uint16_t>(
            static_cast<size_t>(N_QSA_LAYERS) * 2 * N_KV_HEADS * HEAD_DIM);
        h_slot_ptrs = host_new<uint8_t *>(static_cast<size_t>(N_LAYERS) * N_EXPERTS);
        if (!h_decode_cout || !h_ctrl_pkg || !h_emb_pin || !h_ple_pin || !h_qsa_kqv || !h_qsa_kqv_q8 ||
            !h_qsa_kv_step || !h_slot_ptrs) {
            err = "sycl::malloc_host failed for decode control buffers";
            return false;
        }
        if (opts.graph_decode) {
            h_g_flag.resize(N_LAYERS, nullptr);
            h_g_rows.resize(N_LAYERS, nullptr);
            h_g_pkg.resize(N_LAYERS, nullptr);
            for (int32_t il = 0; il < N_LAYERS; ++il) {
                h_g_flag[il] = host_new<uint32_t>(64);
                h_g_rows[il] = host_new<float>(D_MODEL);
                h_g_pkg[il] = host_new<uint8_t>(gpu::CTRL_PKG_HDR_BYTES + D_MODEL * sizeof(float));
                if (!h_g_flag[il] || !h_g_rows[il] || !h_g_pkg[il]) {
                    err = "sycl::malloc_host failed for the command-graph handshake buffers";
                    return false;
                }
                std::memset(h_g_flag[il], 0, 64 * sizeof(uint32_t));
                std::memset(h_g_rows[il], 0, D_MODEL * sizeof(float));
            }
        }
        std::memset(h_slot_ptrs, 0, static_cast<size_t>(N_LAYERS) * N_EXPERTS * sizeof(uint8_t *));
        for (int r = 0; r < PROMO_RING_ENTRIES; ++r) {
            h_promo_ring[r] = host_new<uint8_t>(EXP_TOTAL_BYTES);
            if (!h_promo_ring[r]) {
                err = "sycl::malloc_host failed for h_promo_ring";
                return false;
            }
        }
        for (size_t b = 0; b < h_prefill_exp.size(); ++b) {
            h_prefill_exp[b] = host_new<uint8_t>(EXP_TOTAL_BYTES);
            if (!h_prefill_exp[b]) {
                err = "sycl::malloc_host failed for h_prefill_exp";
                return false;
            }
        }

        // Pool 1: Dense weights layout & batched padded upload (Q8_0 34->36 B, Q6_K 210->212 B)
        auto pack_dense = [&](bool do_upload) -> size_t {
            size_t off = 0;
            size_t batch_d_start = 0;
            size_t batch_len = 0;

            auto flush_batch = [&]() {
                if (batch_len > 0) {
                    q_compute.memcpy(d_dense + batch_d_start, h_io_stage, batch_len).wait_and_throw();
                    batch_len = 0;
                }
            };

            auto place = [&](const TensorRef & tr) -> const uint8_t * {
                off = align_up(off, 64);
                const size_t my_off = off;
                const size_t gpu_nb = gpu::gpu_dense_tensor_bytes(tr);
                off += gpu_nb;
                if (!do_upload) return nullptr;

                if (gpu_nb > h_io_bytes) {
                    flush_batch();
                    if (tr.type == GGMLType::Q6_K) {
                        const size_t n_blks = (static_cast<size_t>(tr.ne[0]) / 256) * tr.ne[1] * tr.ne[2];
                        const size_t max_blks = h_io_bytes / 212;
                        size_t done = 0;
                        while (done < n_blks) {
                            const size_t cnt = std::min(max_blks, n_blks - done);
                            gpu::pack_q6_k_padded(tr.data + done * 210, h_io_stage, cnt);
                            q_compute.memcpy(d_dense + my_off + done * 212, h_io_stage, cnt * 212).wait_and_throw();
                            done += cnt;
                        }
                    } else if (tr.type == GGMLType::Q8_0) {
                        const size_t n_blks = (static_cast<size_t>(tr.ne[0]) / 32) * tr.ne[1] * tr.ne[2];
                        const size_t max_blks = h_io_bytes / 36;
                        size_t done = 0;
                        while (done < n_blks) {
                            const size_t cnt = std::min(max_blks, n_blks - done);
                            gpu::pack_q8_0_padded(tr.data + done * 34, h_io_stage, cnt);
                            q_compute.memcpy(d_dense + my_off + done * 36, h_io_stage, cnt * 36).wait_and_throw();
                            done += cnt;
                        }
                    } else {
                        size_t done = 0;
                        while (done < gpu_nb) {
                            const size_t cnt = std::min(h_io_bytes, gpu_nb - done);
                            std::memcpy(h_io_stage, tr.data + done, cnt);
                            q_compute.memcpy(d_dense + my_off + done, h_io_stage, cnt).wait_and_throw();
                            done += cnt;
                        }
                    }
                    batch_d_start = my_off + gpu_nb;
                    return d_dense + my_off;
                }

                if (batch_len == 0) {
                    batch_d_start = my_off;
                }
                size_t pad_gap = my_off - (batch_d_start + batch_len);
                if (batch_len + pad_gap + gpu_nb > h_io_bytes) {
                    flush_batch();
                    batch_d_start = my_off;
                    pad_gap = 0;
                }
                uint8_t * dst_host = h_io_stage + batch_len + pad_gap;
                if (tr.type == GGMLType::Q8_0) {
                    const size_t n_blks = (static_cast<size_t>(tr.ne[0]) / 32) * tr.ne[1] * tr.ne[2];
                    gpu::pack_q8_0_padded(tr.data, dst_host, n_blks);
                } else if (tr.type == GGMLType::Q6_K) {
                    const size_t n_blks = (static_cast<size_t>(tr.ne[0]) / 256) * tr.ne[1] * tr.ne[2];
                    gpu::pack_q6_k_padded(tr.data, dst_host, n_blks);
                } else {
                    std::memcpy(dst_host, tr.data, gpu_nb);
                }
                batch_len += pad_gap + gpu_nb;
                return d_dense + my_off;
            };
            auto place_f = [&](const TensorRef & tr) -> const float * {
                return reinterpret_cast<const float *>(place(tr));
            };

            d_output_hc_norm = place_f(w.output_hc_norm);
            d_output_hc_down = place(w.output_hc_down);
            d_output_hc_up   = place(w.output_hc_up);
            q8_soa_on = !std::getenv("QWEN4_NO_Q8_SOA");
            auto place_q8_soa = [&](const TensorRef & t) -> const uint8_t * {
                if (!q8_soa_on || t.type != GGMLType::Q8_0) return place(t);
                const int32_t n_in  = static_cast<int32_t>(t.ne[0]);
                const int32_t n_out = static_cast<int32_t>(t.ne[1]);
                const size_t total_b = gpu::q8soa::soa_total_bytes(n_in, n_out);
                off = align_up(off, 128);
                const size_t my_off = off;
                off += total_b;
                if (do_upload) {
                    flush_batch();
                    std::vector<uint8_t> tmp(total_b, 0);
                    gpu::q8soa::repack_rows_aos_to_soa(
                        t.data, n_in, n_out,
                        tmp.data(),
                        reinterpret_cast<sycl::half *>(tmp.data() + gpu::q8soa::soa_d_offset(n_in, n_out)));
                    size_t done = 0;
                    while (done < total_b) {
                        const size_t cnt = std::min(h_io_bytes, total_b - done);
                        std::memcpy(h_io_stage, tmp.data() + done, cnt);
                        q_compute.memcpy(d_dense + my_off + done, h_io_stage, cnt).wait_and_throw();
                        done += cnt;
                    }
                    batch_d_start = my_off + total_b;
                }
                return do_upload ? (d_dense + my_off) : nullptr;
            };
            auto place_q8_soa_qkv = [&](const TensorRef & tq, const TensorRef & tk, const TensorRef & tv) -> const uint8_t * {
                if (!q8_soa_on || tq.type != GGMLType::Q8_0 || tk.type != GGMLType::Q8_0 || tv.type != GGMLType::Q8_0) {
                    return nullptr;
                }
                const int32_t n_in = static_cast<int32_t>(tq.ne[0]);
                const int32_t r_q  = static_cast<int32_t>(tq.ne[1]);
                const int32_t r_k  = static_cast<int32_t>(tk.ne[1]);
                const int32_t r_v  = static_cast<int32_t>(tv.ne[1]);
                const int32_t n_out = r_q + r_k + r_v;
                const size_t total_b = gpu::q8soa::soa_total_bytes(n_in, n_out);
                const size_t d_off   = gpu::q8soa::soa_d_offset(n_in, n_out);
                const int32_t nb     = n_in / 32;
                off = align_up(off, 128);
                const size_t my_off = off;
                off += total_b;
                if (do_upload) {
                    flush_batch();
                    std::vector<uint8_t> tmp(total_b, 0);
                    auto * d_base = reinterpret_cast<sycl::half *>(tmp.data() + d_off);
                    gpu::q8soa::repack_rows_aos_to_soa(tq.data, n_in, r_q, tmp.data(), d_base);
                    gpu::q8soa::repack_rows_aos_to_soa(tk.data, n_in, r_k,
                        tmp.data() + static_cast<size_t>(r_q) * n_in, d_base + static_cast<size_t>(r_q) * nb);
                    gpu::q8soa::repack_rows_aos_to_soa(tv.data, n_in, r_v,
                        tmp.data() + static_cast<size_t>(r_q + r_k) * n_in, d_base + static_cast<size_t>(r_q + r_k) * nb);
                    size_t done = 0;
                    while (done < total_b) {
                        const size_t cnt = std::min(h_io_bytes, total_b - done);
                        std::memcpy(h_io_stage, tmp.data() + done, cnt);
                        q_compute.memcpy(d_dense + my_off + done, h_io_stage, cnt).wait_and_throw();
                        done += cnt;
                    }
                    batch_d_start = my_off + total_b;
                }
                return do_upload ? (d_dense + my_off) : nullptr;
            };
            lm_head_q4 = (w.output.type == GGMLType::Q6_K) && env_int("QWEN4_LM_HEAD_Q4", 0) != 0;
            if (lm_head_q4) {
                off = align_up(off, 64);
                const size_t my_off = off;
                const size_t n_blks = (static_cast<size_t>(w.output.ne[0]) / 256) * w.output.ne[1] * w.output.ne[2];
                d_output_bytes = n_blks * 144;
                d_output_alloc_bytes = std::max<size_t>(d_output_bytes, size_t(316) << 20);
                off += d_output_alloc_bytes;
                if (do_upload) {
                    flush_batch();
                    h_output_packed.resize(d_output_bytes);
                    convert_q6k_to_q4k(w.output.data, h_output_packed.data(), n_blks);
                    size_t done = 0;
                    while (done < d_output_bytes) {
                        const size_t cnt = std::min(h_io_bytes, d_output_bytes - done);
                        std::memcpy(h_io_stage, h_output_packed.data() + done, cnt);
                        q_compute.memcpy(d_dense + my_off + done, h_io_stage, cnt).wait_and_throw();
                        done += cnt;
                    }
                    batch_d_start = my_off + d_output_alloc_bytes;
                    d_output = d_dense + my_off;
                }
            } else {
                d_output             = place(w.output);
                d_output_bytes       = gpu::gpu_dense_tensor_bytes(w.output);
                d_output_alloc_bytes = d_output_bytes;
            }

            for (int32_t il = 0; il < N_LAYERS; ++il) {
                const auto & lw = w.layers[il];
                auto & dl = d_layers[il];
                dl.hc_attn_norm        = place_f(lw.hc_attn_norm);
                dl.hc_attn_down_inject = place(lw.hc_attn_down_inject);
                dl.hc_attn_up          = place(lw.hc_attn_up);
                dl.hc_ffn_norm         = place_f(lw.hc_ffn_norm);
                dl.hc_ffn_down_inject  = place(lw.hc_ffn_down_inject);
                dl.hc_ffn_up           = place(lw.hc_ffn_up);

                if (is_recr_layer(il)) {
                    dl.attn_qkv_gate  = place(lw.attn_qkv_gate);
                    dl.ssm_beta_alpha = place(lw.ssm_beta_alpha);
                    dl.ssm_conv1d     = place_f(lw.ssm_conv1d);
                    dl.ssm_dt_bias    = place_f(lw.ssm_dt_bias);
                    dl.ssm_a          = place_f(lw.ssm_a);
                    dl.ssm_norm       = place_f(lw.ssm_norm);
                    dl.ssm_out        = place_q8_soa(lw.ssm_out);
                } else {
                    if (q8_soa_on) {
                        dl.attn_q      = place_q8_soa_qkv(lw.attn_q, lw.attn_k, lw.attn_v);
                        dl.attn_k      = dl.attn_q;
                        dl.attn_v      = dl.attn_q;
                    } else {
                        dl.attn_q      = place(lw.attn_q);
                        dl.attn_k      = place(lw.attn_k);
                        dl.attn_v      = place(lw.attn_v);
                    }
                    dl.attn_q_norm    = place_f(lw.attn_q_norm);
                    dl.attn_k_norm    = place_f(lw.attn_k_norm);
                    dl.attn_output    = place_q8_soa(lw.attn_output);
                    dl.indexer_q_proj = place(lw.indexer_q_proj);
                    dl.indexer_k_proj = place(lw.indexer_k_proj);
                    dl.indexer_q_norm = place_f(lw.indexer_q_norm);
                    dl.indexer_k_norm = place_f(lw.indexer_k_norm);
                }

                if (il == PLE_LAYER) {
                    dl.ple_key        = place(lw.ple_key);
                    dl.ple_value      = place(lw.ple_value);
                    dl.ple_norm_key   = place_f(lw.ple_norm_key);
                    dl.ple_norm_query = place_f(lw.ple_norm_query);
                    dl.ple_norm_conv  = place_f(lw.ple_norm_conv);
                    dl.ple_conv1d     = place(lw.ple_conv1d);
                }

                dl.ffn_gate_inp       = place(lw.ffn_gate_inp);
                dl.ffn_gate_inp_shexp = place(lw.ffn_gate_inp_shexp);
                dl.ffn_gate_shexp     = place(lw.ffn_gate_shexp);
                dl.ffn_up_shexp       = place(lw.ffn_up_shexp);
                dl.ffn_down_shexp     = place(lw.ffn_down_shexp);
            }
            if (do_upload) flush_batch();
            return align_up(off, 64);
        };

        dense_bytes = pack_dense(false);
        d_dense = sycl::malloc_device<uint8_t>(dense_bytes, q_compute);
        if (!d_dense) {
            err = "sycl::malloc_device failed for Pool 1 (d_dense, " + std::to_string(dense_bytes >> 20) + " MiB)";
            return false;
        }
        pack_dense(true);
        for (int32_t il = 0; il < N_LAYERS; ++il) {
            if (d_layers[il].ffn_gate_inp_shexp !=
                d_layers[il].ffn_gate_inp + static_cast<size_t>(N_EXPERTS) * D_MODEL * sizeof(float)) {
                err = "ffn_gate_inp_shexp not contiguous after ffn_gate_inp";
                return false;
            }
            if (!is_recr_layer(il)) {
                const auto & lw = w.layers[il];
                const auto & dl = d_layers[il];
                if (!q8_soa_on && (dl.attn_k != dl.attn_q + gpu::gpu_dense_tensor_bytes(lw.attn_q) ||
                    dl.attn_v != dl.attn_k + gpu::gpu_dense_tensor_bytes(lw.attn_k))) {
                    err = "attn_q/k/v not contiguous in Pool 1";
                    return false;
                }
                if (dl.indexer_k_proj != dl.indexer_q_proj + gpu::gpu_dense_tensor_bytes(lw.indexer_q_proj)) {
                    err = "indexer_q_proj/k_proj not contiguous in Pool 1";
                    return false;
                }
            }
        }

        // Pool 2: GPU state + activation scratch + aliased union workspace
        size_t off2 = 0;
        auto alloc2 = [&](size_t bytes) -> size_t {
            off2 = align_up(off2, 64);
            size_t r = off2;
            off2 += bytes;
            return r;
        };

        const size_t off_ple_hist = alloc2(static_cast<size_t>(PLE_CONV_HIST) * HC_DIM * sizeof(float));
        std::array<size_t, N_RECR_LAYERS> off_recr_conv{}, off_recr_ssm{};
        for (int i = 0; i < N_RECR_LAYERS; ++i) {
            off_recr_conv[i] = alloc2(static_cast<size_t>(gpu::SSM_CONV_RING) * SSM_CONV_DIM * sizeof(float));
            off_recr_ssm[i]  = alloc2(static_cast<size_t>(SSM_DT_RANK) * SSM_D_STATE * SSM_D_STATE * sizeof(float));
        }
        std::array<size_t, N_QSA_LAYERS> off_qsa_tail{}, off_qsa_pk{};
        for (int i = 0; i < N_QSA_LAYERS; ++i) {
            off_qsa_tail[i] = alloc2(static_cast<size_t>(IDX_KPOOL - 1) * IDX_DIM * sizeof(float));
            off_qsa_pk[i]   = alloc2(static_cast<size_t>(max_blocks) * IDX_DIM * sizeof(uint16_t));
        }
        // The KV stage and the per-layer step buffer must survive the MoE/GDN scratch of the
        // layers in between, so they live outside the aliased union.
        // INT8 paged KV + on-demand VRAM KV growth (--kv-grow):
        // Keep a 4K FP16 stage in Pool 2 (80 MiB instead of 480 MiB), and allocate subsequent
        // 4K INT8 pages (42.5 MiB each across 10 layers) on-demand by borrowing from Pool 3 tail.
        kv_i8_on   = std::getenv("QWEN4_NO_KV_I8") == nullptr;
        kv_v4_on   = kv_i8_on && env_int("QWEN4_KV_V4", 0) != 0;
        kv_grow_on = std::getenv("QWEN4_NO_KV_GROW") == nullptr && C > KV_PAGE_TOKENS;
        kv_grow_max_pages = env_int("QWEN4_KV_GROW_MAX_PAGES", 10);
        qsa_vram_slabs_used = 0;
        const size_t qsa_kv_slots = kv_grow_on
            ? static_cast<size_t>(std::min(C, KV_PAGE_TOKENS))
            : static_cast<size_t>(std::min(C, std::clamp(opts.qsa_ctx, 1, QSA_GPU_STAGE_MAX)));
        qsa_max_pages  = (C + KV_PAGE_TOKENS - 1) / KV_PAGE_TOKENS;
        const size_t off_qsa_kv_stage = alloc2(
            static_cast<size_t>(N_QSA_LAYERS) * 2 * qsa_kv_slots * N_KV_HEADS * HEAD_DIM * sizeof(uint16_t));
        const size_t off_qsa_kv_step = alloc2(
            static_cast<size_t>(N_QSA_LAYERS) * 2 * N_KV_HEADS * HEAD_DIM * sizeof(uint16_t));
        const size_t off_qsa_page_tbl = alloc2(
            static_cast<size_t>(N_QSA_LAYERS) * 2 * qsa_max_pages * sizeof(uint16_t *));
        const size_t off_qsa_vram_rows = alloc2(sizeof(int32_t));
        // Rows beyond VRAM pages are read over PCIe. Per-layer block cache shrinks 80->42.5 MiB with INT8.
        qsa_hc_blocks = static_cast<size_t>(C) > qsa_kv_slots ? qsa_hc_blocks_for(C) : 0;
        const size_t hc_k_row_bytes = kv_i8_on ? gpu::QSA_I8_ROW_BYTES
                                               : (static_cast<size_t>(N_KV_HEADS) * HEAD_DIM * sizeof(uint16_t));
        const size_t hc_v_row_bytes = kv_v4_on ? gpu::QSA_V4_ROW_BYTES : hc_k_row_bytes;
        const size_t hc_k_bytes = static_cast<size_t>(qsa_hc_blocks) * IDX_KPOOL * hc_k_row_bytes;
        const size_t hc_v_bytes = static_cast<size_t>(qsa_hc_blocks) * IDX_KPOOL * hc_v_row_bytes;
        const size_t off_qsa_hc = alloc2(static_cast<size_t>(N_QSA_LAYERS) * (hc_k_bytes + hc_v_bytes + 2 * qsa_hc_blocks * sizeof(int32_t)));
        // Partial buffers sized for NT=decode_rows (1 or 2) x QSA_SPLITS_MAX (64) splits.
        const size_t qsa_part_rows   = static_cast<size_t>(decode_rows) * N_KV_HEADS * gpu::QSA_SPLITS_MAX * GQA_GROUP;
        const size_t off_qsa_part_o  = alloc2(qsa_part_rows * HEAD_DIM * sizeof(float));
        const size_t off_qsa_part_ml = alloc2(qsa_part_rows * 2 * sizeof(float));
        // Long-context selection scratch (shared across the 10 QSA layers, sized for NT=decode_rows x 256K).
        const size_t off_qsa_sel_scores = alloc2(static_cast<size_t>(decode_rows) * max_blocks * sizeof(float));
        const size_t off_qsa_sel_blocks = alloc2(static_cast<size_t>(decode_rows) * IDX_TOP_BLOCKS * sizeof(int32_t));
        const size_t off_qsa_sel_pos    = alloc2(static_cast<size_t>(decode_rows) * gpu::QSA_SEL_MAX * sizeof(int32_t));
        const size_t off_qsa_sel_n      = alloc2(4 * sizeof(int32_t));

        decode_scratch_rows = decode_rows;
        const size_t off_emb          = alloc2(static_cast<size_t>(B) * D_MODEL * sizeof(float));
        // The MTP draft can consume both verifier rows directly, including when
        // an embedding caller supplies two host residuals and a batch size of one.
        const int residual_rows = w.mtp ? std::max(B, 2) : B;
        const size_t off_res_hc       = alloc2(static_cast<size_t>(residual_rows) * HC_DIM * sizeof(float));
        // Dedicated decode_rows scratch keeps decode/verify command graphs free of union aliasing;
        // batch-sized prefill HC/PLE/stage temporaries share d_union_base below.
        const size_t off_hc_xn        = alloc2(static_cast<size_t>(decode_rows) * HC_DIM * sizeof(float));
        const size_t off_hc_xn_q8     = alloc2(static_cast<size_t>(decode_rows) * (HC_DIM / 32) * sizeof(gpu::BlockQ8_1));
        const size_t off_hc_lo_inj    = alloc2(static_cast<size_t>(decode_rows) * HC_DOWN_INJ_ROWS * sizeof(float));
        const size_t off_hc_lo_silu   = alloc2(static_cast<size_t>(decode_rows) * HC_LOW_RANK * sizeof(float));
        const size_t off_hc_lo_silu_q8 = alloc2(static_cast<size_t>(decode_rows) * (HC_LOW_RANK / 32) * sizeof(gpu::BlockQ8_1));
        const size_t off_hc_gate      = alloc2(static_cast<size_t>(decode_rows) * HC_DIM * sizeof(float));
        const size_t off_hc_mixed     = alloc2(static_cast<size_t>(B) * D_MODEL * sizeof(float));
        const size_t off_hc_mixed_q8  = alloc2(static_cast<size_t>(B) * (D_MODEL / 32) * sizeof(gpu::BlockQ8_1));
        const size_t off_slot_ptrs    = alloc2(static_cast<size_t>(N_LAYERS) * N_EXPERTS * sizeof(uint8_t *));
        const size_t off_hc_inject    = alloc2(static_cast<size_t>(B) * HC_MULT * sizeof(float));
        const size_t off_block_out    = alloc2(static_cast<size_t>(B) * D_MODEL * sizeof(float));
        const size_t off_ple_emb      = alloc2(static_cast<size_t>(decode_rows) * PLE_EMB_DIM * sizeof(float));
        const size_t off_logits       = alloc2(static_cast<size_t>(decode_rows) * VOCAB_SIZE * sizeof(float));

        // Compute union workspace size across {Prefill HC, PLE, DeltaNet, QSA, MoE}.
        // When --prefill-head-alias is active (default when prefill union fits in d_output),
        // Pool 2 only allocates the tiny decode-sized union (~5 MiB) and prefill borrows
        // d_output (~401 MiB), reloading d_output once before lm_head via PCIe 4.0 (~18 ms).
        auto compute_union = [&](int32_t UB, bool for_decode) -> UnionOffsets {
            UnionOffsets o;
            auto push_u = [&](size_t & u, size_t bytes) -> size_t {
                u = align_up(u, 64);
                size_t r = u;
                u += bytes;
                return r;
            };
            const int32_t u_idx_chunk = for_decode ? decode_rows : idx_score_chunk;
            const int32_t u_max_tiles = for_decode ? 16 : std::max<int32_t>(
                1024, (UB * N_EXPERTS_USED + gpu::MOE_PREFILL_TM - 1) / gpu::MOE_PREFILL_TM + N_EXPERTS);

            size_t u_hc = 0;
            const size_t hc_elem_b = (!for_decode && !fast_disabled("pfhcf16")) ? sizeof(sycl::half) : sizeof(float);
            o.u_pf_hc_xn        = push_u(u_hc, static_cast<size_t>(UB) * HC_DIM * hc_elem_b);
            o.u_pf_hc_xn_q8     = push_u(u_hc, static_cast<size_t>(UB) * (HC_DIM / 32) * sizeof(gpu::BlockQ8_1));
            o.u_pf_hc_lo_inj    = push_u(u_hc, static_cast<size_t>(UB) * HC_DOWN_INJ_ROWS * sizeof(float));
            o.u_pf_hc_lo_silu   = push_u(u_hc, static_cast<size_t>(UB) * HC_LOW_RANK * sizeof(float));
            o.u_pf_hc_lo_silu_q8 = push_u(u_hc, static_cast<size_t>(UB) * (HC_LOW_RANK / 32) * sizeof(gpu::BlockQ8_1));
            o.u_pf_hc_gate      = push_u(u_hc, static_cast<size_t>(UB) * HC_DIM * hc_elem_b);

            size_t u_ple = 0;
            const size_t ple_rows = static_cast<size_t>(for_decode ? decode_rows : std::max<int32_t>(decode_rows, std::min<int32_t>(UB, PLE_PF_CHUNK)));
            o.u_ple_key      = push_u(u_ple, ple_rows * HC_DIM * sizeof(float));
            o.u_ple_val      = push_u(u_ple, ple_rows * D_MODEL * sizeof(float));
            o.u_ple_gated    = push_u(u_ple, ple_rows * HC_DIM * sizeof(float));
            o.u_ple_normed   = push_u(u_ple, ple_rows * HC_DIM * sizeof(float));
            o.u_ple_conv_out = push_u(u_ple, ple_rows * HC_DIM * sizeof(float));
            o.u_pf_ple_emb   = push_u(u_ple, ple_rows * PLE_EMB_DIM * sizeof(float));
            o.u_pf_ple_query = push_u(u_ple, ple_rows * HC_DIM * sizeof(float));

            size_t u_gdn = 0;
            const size_t gdn_rows = static_cast<size_t>(for_decode ? decode_rows : std::max<int32_t>(decode_rows, std::min<int32_t>(UB, GDN_PF_CHUNK)));
            o.u_gdn_qkvz     = push_u(u_gdn, static_cast<size_t>(UB) * SSM_QKV_GATE_ROWS * sizeof(float));
            o.u_gdn_ba       = push_u(u_gdn, static_cast<size_t>(UB) * 2 * SSM_DT_RANK * sizeof(float));
            o.u_gdn_attn_q8  = push_u(u_gdn, static_cast<size_t>(UB) * (SSM_VAL_DIM / 32) * sizeof(gpu::BlockQ8_1));
            o.u_gdn_attn_out = push_u(u_gdn, gdn_rows * SSM_VAL_DIM * sizeof(float));
            o.u_gdn_conv_out = push_u(u_gdn, gdn_rows * SSM_CONV_DIM * sizeof(float));

            size_t u_qsa = 0;
            constexpr int32_t QSA_QKV_TOTAL = N_Q_HEADS * HEAD_DIM * 2 + 2 * N_KV_HEADS * HEAD_DIM;
            const size_t qsa_ub = for_decode ? static_cast<size_t>(UB) : std::min<size_t>(static_cast<size_t>(UB), 4096);
            o.u_qsa_q        = push_u(u_qsa, qsa_ub * N_Q_HEADS * HEAD_DIM * sizeof(float));
            o.u_qsa_gate     = push_u(u_qsa, qsa_ub * N_Q_HEADS * HEAD_DIM * sizeof(float));
            o.u_idx_q        = push_u(u_qsa, qsa_ub * IDX_HEADS * IDX_DIM * sizeof(float));
            o.u_idx_k_raw    = push_u(u_qsa, qsa_ub * IDX_DIM * sizeof(float));
            o.u_idx_qk_raw   = push_u(u_qsa, static_cast<size_t>(IDX_HEADS + 1) * IDX_DIM * sizeof(float));
            const size_t qsa_d2h_bytes = 2 * static_cast<size_t>(N_Q_HEADS) * HEAD_DIM * sizeof(float)
                                       + 2 * static_cast<size_t>(N_KV_HEADS) * HEAD_DIM * sizeof(uint16_t);
            o.u_qsa_d2h_pkg   = push_u(u_qsa, qsa_d2h_bytes);
            o.u_qsa_k_scratch = push_u(u_qsa, qsa_ub * N_KV_HEADS * HEAD_DIM * sizeof(uint16_t));
            o.u_qsa_v_scratch = push_u(u_qsa, qsa_ub * N_KV_HEADS * HEAD_DIM * sizeof(uint16_t));
            size_t u_qsa_p1 = u_qsa, u_qsa_p2 = u_qsa;
            o.u_qsa_qkv_raw   = push_u(u_qsa_p1, qsa_ub * QSA_QKV_TOTAL * sizeof(float));
            (void)push_u(u_qsa_p2, static_cast<size_t>(decode_rows) * QSA_QKV_TOTAL * sizeof(float));
            o.u_idx_scores    = push_u(u_qsa_p2, static_cast<size_t>(u_idx_chunk) * max_blocks * sizeof(float));
            o.u_qsa_kqv_out   = push_u(u_qsa_p2, qsa_ub * N_Q_HEADS * HEAD_DIM * sizeof(float));
            o.u_qsa_kqv_q8    = push_u(u_qsa_p2, qsa_ub * (N_Q_HEADS * HEAD_DIM / 32) * sizeof(gpu::BlockQ8_1));
            constexpr size_t PF_ROWS = static_cast<size_t>(N_KV_HEADS) * PF_ATTN_SPLITS * GQA_GROUP;
            o.u_pf_sel_pos    = push_u(u_qsa_p2, static_cast<size_t>(u_idx_chunk) * gpu::QSA_SEL_MAX * sizeof(int32_t));
            o.u_pf_sel_blk    = push_u(u_qsa_p2, static_cast<size_t>(u_idx_chunk) * IDX_TOP_BLOCKS * sizeof(int32_t));
            o.u_pf_sel_n      = push_u(u_qsa_p2, static_cast<size_t>(u_idx_chunk) * sizeof(int32_t));
            o.u_pf_part_o     = push_u(u_qsa_p2, static_cast<size_t>(u_idx_chunk) * PF_ROWS * HEAD_DIM * sizeof(float));
            o.u_pf_part_ml    = push_u(u_qsa_p2, static_cast<size_t>(u_idx_chunk) * PF_ROWS * 2 * sizeof(float));
            u_qsa = std::max(u_qsa_p1, u_qsa_p2);

            size_t u_moe = 0;
            o.u_moe_logits   = push_u(u_moe, static_cast<size_t>(UB) * (N_EXPERTS + 1) * sizeof(float));
            o.u_top_idx      = push_u(u_moe, static_cast<size_t>(UB) * N_EXPERTS_USED * sizeof(int32_t));
            o.u_top_w        = push_u(u_moe, static_cast<size_t>(UB) * N_EXPERTS_USED * sizeof(float));
            o.u_ctrl_pkg     = push_u(u_moe, decode_rows * (gpu::CTRL_PKG_HDR_BYTES + D_MODEL * sizeof(float)));
            o.u_hit_plan     = push_u(u_moe, decode_rows * sizeof(gpu::DeviceHitPlan));
            o.u_sh_glogit    = push_u(u_moe, static_cast<size_t>(UB) * sizeof(float));
            o.u_sh_gate      = push_u(u_moe, static_cast<size_t>(decode_rows) * D_FF_SHEXP * sizeof(float));
            o.u_sh_up        = push_u(u_moe, static_cast<size_t>(decode_rows) * D_FF_SHEXP * sizeof(float));
            o.u_sh_out       = push_u(u_moe, static_cast<size_t>(decode_rows) * D_MODEL * sizeof(float));
            o.u_hit_hid      = push_u(u_moe, static_cast<size_t>(N_EXPERTS_USED) * D_FF_EXP * sizeof(float));
            o.u_sh_hid_q8    = push_u(u_moe, static_cast<size_t>(decode_rows) * (D_FF_SHEXP / 32) * sizeof(gpu::BlockQ8_1));
            o.u_hit_hid_q8   = push_u(u_moe, static_cast<size_t>(decode_rows) * N_EXPERTS_USED * (D_FF_EXP / 32) * sizeof(gpu::BlockQ8_1));
            o.u_cpu_out      = push_u(u_moe, static_cast<size_t>(decode_rows) * D_MODEL * sizeof(float));
            o.u_moe_hid_q8   = push_u(u_moe, static_cast<size_t>(UB) * N_EXPERTS_USED * (D_FF_EXP / 32) * sizeof(gpu::BlockQ8_1));
            o.u_bucket_tiles = push_u(u_moe, static_cast<size_t>(u_max_tiles) * sizeof(gpu::PrefillBucketTile));
            o.u_gpu_slot_msk = push_u(u_moe, static_cast<size_t>(UB) * sizeof(uint8_t));
            o.u_tok_list     = push_u(u_moe, static_cast<size_t>(UB) * N_EXPERTS_USED * sizeof(int32_t));
            o.u_slot_list    = push_u(u_moe, static_cast<size_t>(UB) * N_EXPERTS_USED * sizeof(int32_t));
            if (!for_decode) {
                for (auto & se : o.u_stage_exp) se = push_u(u_moe, EXP_TOTAL_BYTES);
            }
            size_t u_moe_p1 = u_moe, u_moe_p2 = u_moe;
            o.u_pf_sh_gate   = push_u(u_moe_p1, static_cast<size_t>(UB) * D_FF_SHEXP * sizeof(float));
            o.u_pf_sh_up     = push_u(u_moe_p1, static_cast<size_t>(UB) * D_FF_SHEXP * sizeof(float));
            o.u_pf_sh_out    = push_u(u_moe_p1, static_cast<size_t>(UB) * D_MODEL * sizeof(float));
            o.u_pf_sh_hid_q8 = push_u(u_moe_p1, static_cast<size_t>(UB) * (D_FF_SHEXP / 32) * sizeof(gpu::BlockQ8_1));
            o.u_tok_exp      = push_u(u_moe_p2, static_cast<size_t>(UB) * N_EXPERTS_USED * D_MODEL * sizeof(sycl::half));
            o.u_pf_cpu_out   = o.u_stage_exp[0];
            u_moe = std::max(u_moe_p1, u_moe_p2);

            o.total_bytes = std::max({u_hc, u_ple, u_gdn, u_qsa, u_moe});
            return o;
        };

        max_bucket_tiles = std::max<int32_t>(
            1024, (B * N_EXPERTS_USED + gpu::MOE_PREFILL_TM - 1) / gpu::MOE_PREFILL_TM + N_EXPERTS);
        prefill_uoff       = compute_union(B, false);
        prefill_uoff_med   = compute_union(std::min(B, 1024), false);
        prefill_uoff_small = compute_union(std::min(B, 256), false);
        decode_uoff        = compute_union(decode_rows, true);

        const bool no_head_alias = std::getenv("QWEN4_NO_HEAD_ALIAS") != nullptr;
        head_alias_on = !no_head_alias && B > decode_rows &&
                        d_output_alloc_bytes > 0 && prefill_uoff.total_bytes <= d_output_alloc_bytes;
        if (head_alias_on && !lm_head_q4) {
            // Keep a packed Q6_K copy of w.output in host RAM for fast ~18 ms reload after prefill.
            h_output_packed.resize(d_output_bytes);
            if (w.output.type == GGMLType::Q6_K) {
                const size_t n_blks = (static_cast<size_t>(w.output.ne[0]) / 256) * w.output.ne[1] * w.output.ne[2];
                gpu::pack_q6_k_padded(w.output.data, h_output_packed.data(), n_blks);
            } else {
                std::memcpy(h_output_packed.data(), w.output.data, d_output_bytes);
            }
        }

        const size_t union_alloc_bytes = head_alias_on ? decode_uoff.total_bytes : prefill_uoff.total_bytes;
        const size_t off_union = alloc2(union_alloc_bytes);
        size_t off_first_ple = 0;
        std::array<size_t, N_RECR_LAYERS> off_first_ssm{};
        if (w.mtp) {
            off_first_ple = alloc2(static_cast<size_t>(PLE_CONV_HIST) * HC_DIM * sizeof(float));
            for (auto & off : off_first_ssm) {
                off = alloc2(static_cast<size_t>(SSM_DT_RANK) * SSM_D_STATE * SSM_D_STATE * sizeof(float));
            }
        }
        state_scratch_bytes = align_up(off2, 64);

        d_state_scratch = sycl::malloc_device<uint8_t>(state_scratch_bytes, q_compute);
        if (!d_state_scratch) {
            err = "sycl::malloc_device failed for Pool 2 (d_state_scratch, " +
                  std::to_string(state_scratch_bytes >> 20) + " MiB)";
            return false;
        }
        q_compute.memset(d_state_scratch, 0, state_scratch_bytes).wait_and_throw();

        auto p2f = [&](size_t o2) -> float *    { return reinterpret_cast<float *>(d_state_scratch + o2); };
        auto p2u = [&](size_t o2) -> uint16_t * { return reinterpret_cast<uint16_t *>(d_state_scratch + o2); };

        d_ple_conv_hist = p2f(off_ple_hist);
        for (int i = 0; i < N_RECR_LAYERS; ++i) {
            d_recr_conv_hist[i] = p2f(off_recr_conv[i]);
            d_recr_ssm_state[i] = p2f(off_recr_ssm[i]);
        }
        recr_conv_ring_pos.fill(3);
        if (w.mtp) {
            d_first_ple_hist = p2f(off_first_ple);
            for (int i = 0; i < N_RECR_LAYERS; ++i) {
                d_first_ssm[i] = p2f(off_first_ssm[i]);
            }
        }
        for (int i = 0; i < N_QSA_LAYERS; ++i) {
            d_qsa_tail_k_raw[i] = p2f(off_qsa_tail[i]);
            d_qsa_pooled_k[i]   = p2u(off_qsa_pk[i]);
        }
        for (int i = 0; i < N_QSA_LAYERS; ++i) {
            const size_t row_bytes = qsa_kv_slots * N_KV_HEADS * HEAD_DIM * sizeof(uint16_t);
            d_qsa_k_stage[i] = p2u(off_qsa_kv_stage + static_cast<size_t>(2 * i) * row_bytes);
            d_qsa_v_stage[i] = p2u(off_qsa_kv_stage + static_cast<size_t>(2 * i + 1) * row_bytes);
        }
        qsa_stage_rows = static_cast<int32_t>(qsa_kv_slots);
        if (qsa_hc_blocks > 0) {
            for (int i = 0; i < N_QSA_LAYERS; ++i) {
                uint8_t * base = d_state_scratch + off_qsa_hc + static_cast<size_t>(i) * (hc_k_bytes + hc_v_bytes + 2 * qsa_hc_blocks * sizeof(int32_t));
                d_qsa_hc_k[i] = reinterpret_cast<uint16_t *>(base);
                d_qsa_hc_v[i] = reinterpret_cast<uint16_t *>(base + hc_k_bytes);
                d_qsa_hc_tags[i] = reinterpret_cast<int32_t *>(base + hc_k_bytes + hc_v_bytes);
            }
            qsa_hc_invalidate();
        }
        d_qsa_kv_step  = p2u(off_qsa_kv_step);
        d_qsa_part_o   = p2f(off_qsa_part_o);
        d_qsa_part_ml  = p2f(off_qsa_part_ml);
        d_qsa_sel_scores = p2f(off_qsa_sel_scores);
        d_qsa_sel_blocks = reinterpret_cast<int32_t *>(d_state_scratch + off_qsa_sel_blocks);
        d_qsa_sel_pos    = reinterpret_cast<int32_t *>(d_state_scratch + off_qsa_sel_pos);
        d_qsa_sel_n      = reinterpret_cast<int32_t *>(d_state_scratch + off_qsa_sel_n);
        auto * page_tbl_base = reinterpret_cast<const uint16_t **>(d_state_scratch + off_qsa_page_tbl);
        for (int i = 0; i < N_QSA_LAYERS; ++i) {
            d_qsa_k_pages[i] = page_tbl_base + static_cast<size_t>(2 * i) * qsa_max_pages;
            d_qsa_v_pages[i] = page_tbl_base + static_cast<size_t>(2 * i + 1) * qsa_max_pages;
            h_qsa_k_pages[i].assign(static_cast<size_t>(qsa_max_pages), nullptr);
            h_qsa_v_pages[i].assign(static_cast<size_t>(qsa_max_pages), nullptr);
        }
        kv_host_valid.fill(0);
        if (!d_mrope_delta) {
            d_mrope_delta = sycl::malloc_device<int32_t>(1, q_compute);
            int32_t zero = 0;
            q_compute.memcpy(d_mrope_delta, &zero, sizeof(int32_t)).wait_and_throw();
        }
        qsa_page_in_vram.assign(static_cast<size_t>(qsa_max_pages), 0);
        qsa_vram_rows = qsa_stage_rows;
        d_qsa_vram_rows = reinterpret_cast<int32_t *>(d_state_scratch + off_qsa_vram_rows);
        q_compute.memcpy(d_qsa_vram_rows, &qsa_vram_rows, sizeof(int32_t)).wait_and_throw();
        h_kv_i8_row_buf = host_new<uint8_t>(static_cast<size_t>(N_QSA_LAYERS) * 4 * gpu::QSA_I8_ROW_BYTES);

        d_emb            = p2f(off_emb);
        d_res_hc         = p2f(off_res_hc);
        d_hc_xn          = p2f(off_hc_xn);
        d_hc_xn_q8       = reinterpret_cast<gpu::BlockQ8_1 *>(d_state_scratch + off_hc_xn_q8);
        d_hc_lo_inject   = p2f(off_hc_lo_inj);
        d_hc_lo_silu     = p2f(off_hc_lo_silu);
        d_hc_lo_silu_q8  = reinterpret_cast<gpu::BlockQ8_1 *>(d_state_scratch + off_hc_lo_silu_q8);
        d_hc_gate        = p2f(off_hc_gate);
        d_hc_mixed       = p2f(off_hc_mixed);
        d_hc_mixed_q8    = reinterpret_cast<gpu::BlockQ8_1 *>(d_state_scratch + off_hc_mixed_q8);
        d_slot_ptrs      = reinterpret_cast<uint8_t **>(d_state_scratch + off_slot_ptrs);
        d_hc_inject      = p2f(off_hc_inject);
        d_block_out      = p2f(off_block_out);
        d_ple_emb        = p2f(off_ple_emb);
        d_logits         = p2f(off_logits);
        d_decode_union_base = d_state_scratch + off_union;
        bind_union(d_decode_union_base, head_alias_on ? decode_uoff : prefill_uoff);

        // Pool 3: Strata MoE expert cache (split across up to 3 chunks <= 4 GiB each)
        std::memset(slot_of, -1, sizeof(slot_of));
        layer_cached_cnt.fill(0);
        std::memset(miss_freq, 0, sizeof(miss_freq));
        size_t cache_total_bytes = 0;
        mtp_preload = w.mtp && env_int("QWEN4_MTP_PRELOAD", 0) != 0 &&
                      std::getenv("QWEN4_NO_MTP_GPU") == nullptr;
        mtp_q4 = w.mtp && std::getenv("QWEN4_NO_MTP_Q4") == nullptr &&
                 std::getenv("QWEN4_NO_MTP_GPU") == nullptr;
        if (opts.vram_cache_mb > 0 || mtp_preload) {
            const size_t global_mem = dev.get_info<sycl::info::device::global_mem_size>();
            // The reserve covers the driver, the framebuffers and the swap traffic. The QSA
            // K/V window of this build is part of the state and is already counted in
            // used_so_far; reserving 650 MB on top of it took 3 expert slots away from the
            // cache (2754 -> 2751 at --qsa-ctx 8192), so the reserve is reduced by the window
            // beyond the 42 MB the dense stage always needed.
            const size_t eff_stage_rows = kv_grow_on
                ? static_cast<size_t>(std::min(C, std::clamp(opts.qsa_ctx, 1, QSA_GPU_STAGE_MAX)))
                : static_cast<size_t>(qsa_stage_rows);
            const size_t extra_rows = eff_stage_rows > static_cast<size_t>(QSA_GPU_DENSE_MAX)
                ? (eff_stage_rows - static_cast<size_t>(QSA_GPU_DENSE_MAX)) : 0;
            const size_t extra_mib = extra_rows * QSA_KV_ROW * 2 * N_QSA_LAYERS * sizeof(uint16_t) >> 20;
            // Leave room for the draft, command graphs and the display at larger windows.
            const size_t reserve = (650 - std::min<size_t>(extra_mib, 440)) << 20;
            const size_t max_safe = global_mem - std::min(reserve, global_mem);
            const size_t used_so_far = dense_bytes + state_scratch_bytes;
            const size_t avail_for_cache = (max_safe > used_so_far) ? (max_safe - used_so_far) : 0;
            size_t req_cache = std::min(opts.vram_cache_mb << 20, avail_for_cache);
            if (mtp_preload) {
                const size_t draft_bytes = N_EXPERTS * mtp_expert_bytes();
                if (req_cache < draft_bytes) {
                    err = "QWEN4_MTP_PRELOAD needs " + std::to_string(draft_bytes >> 20) + " MiB within the GPU expert cache budget";
                    return false;
                }
                req_cache -= draft_bytes;
            }
            const size_t chunk_target = req_cache / 3;
            for (int c = 0; c < 3; ++c) {
                const size_t slots_in_chunk = chunk_target / EXP_TOTAL_BYTES;
                if (slots_in_chunk == 0) continue;
                const size_t cbytes = slots_in_chunk * EXP_TOTAL_BYTES;
                d_moe_chunks[c] = sycl::malloc_device<uint8_t>(cbytes, q_compute);
                if (!d_moe_chunks[c]) {
                    // Try 85% if desktop/framebuffer tightened free VRAM slightly
                    const size_t fallback_slots = (slots_in_chunk * 85) / 100;
                    if (fallback_slots > 0) {
                        const size_t fbytes = fallback_slots * EXP_TOTAL_BYTES;
                        d_moe_chunks[c] = sycl::malloc_device<uint8_t>(fbytes, q_compute);
                        if (d_moe_chunks[c]) {
                            moe_chunk_bytes[c] = fbytes;
                            cache_total_bytes += fbytes;
                            for (size_t s = 0; s < fallback_slots; ++s) {
                                SlotMeta sm;
                                sm.ptr = d_moe_chunks[c] + s * EXP_TOTAL_BYTES;
                                slots.push_back(sm);
                            }
                        }
                    }
                    continue;
                }
                moe_chunk_bytes[c] = cbytes;
                cache_total_bytes += cbytes;
                for (size_t s = 0; s < slots_in_chunk; ++s) {
                    SlotMeta sm;
                    sm.ptr = d_moe_chunks[c] + s * EXP_TOTAL_BYTES;
                    slots.push_back(sm);
                }
            }
        }
        n_free_slots = static_cast<int32_t>(slots.size());

        st.vram_dense_mb = dense_bytes >> 20;
        st.vram_state_mb = state_scratch_bytes >> 20;
        st.vram_cache_mb = cache_total_bytes >> 20;
        st.vram_total_mb = (dense_bytes + state_scratch_bytes + cache_total_bytes) >> 20;
        st.cache_slots   = static_cast<int32_t>(slots.size());

        if (const char * ep = std::getenv("QWEN4_EXPERT_PROFILE"); ep && ep[0] != '\0') {
            expert_profile_path = ep;
            prewarm_expert_profile(w);
        }

        if (o.bridge && !o.profile) {
            std::string bridge_err;
            bridge_on = setup_bridge(w, bridge_err);
            if (!bridge_on) {
                std::fprintf(stderr, "WARN: decode MoE host bridge disabled (%s)\n", bridge_err.c_str());
            }
        }
        return true;
    }

    void reset_device_state() {
        flush_promotions();
        q_compute.wait_and_throw();

        // CPU and GPU experts quantize activations differently. A fresh prefill must
        // start from an empty residency table, independent of earlier conversations.
        for (auto & slot : slots) {
            auto * ptr = slot.ptr;
            slot = SlotMeta{};
            slot.ptr = ptr;
        }
        std::fill_n(h_slot_ptrs, static_cast<size_t>(N_LAYERS) * N_EXPERTS, nullptr);
        for (auto & layer : slot_of) std::fill(std::begin(layer), std::end(layer), -1);
        layer_cached_cnt.fill(0);
        std::memset(miss_freq, 0, sizeof(miss_freq));
        n_free_slots = static_cast<int32_t>(slots.size());
        clock_hand = 0;
        reset_promo_k();
        current_fwd_id = 0;
        token_promos = 0;
        token_evictions = 0;
        slot_ptrs_full_sync_needed = true;

        q_compute.memset(d_ple_conv_hist, 0, static_cast<size_t>(PLE_CONV_HIST) * HC_DIM * sizeof(float));
        for (int i = 0; i < N_RECR_LAYERS; ++i) {
            q_compute.memset(d_recr_conv_hist[i], 0, static_cast<size_t>(gpu::SSM_CONV_RING) * SSM_CONV_DIM * sizeof(float));
            q_compute.memset(d_recr_ssm_state[i], 0, static_cast<size_t>(SSM_DT_RANK) * SSM_D_STATE * SSM_D_STATE * sizeof(float));
        }
        recr_conv_ring_pos.fill(3);
        for (int i = 0; i < N_QSA_LAYERS; ++i) {
            q_compute.memset(d_qsa_tail_k_raw[i], 0, static_cast<size_t>(IDX_KPOOL - 1) * IDX_DIM * sizeof(float));
            q_compute.memset(d_qsa_pooled_k[i], 0, static_cast<size_t>(max_blocks) * IDX_DIM * sizeof(uint16_t));
        }
        stage_valid.fill(0);
        kv_host_valid.fill(0);
        qsa_hc_invalidate();
        q_compute.wait_and_throw();
    }

    template <typename Prefix, typename Copy>
    void visit_prefix_buffers(Prefix & prefix, Copy copy) {
        copy(prefix.recurrent.ple.conv_hist, d_ple_conv_hist,
             static_cast<size_t>(PLE_CONV_HIST) * HC_DIM);
        for (int32_t ri = 0; ri < N_RECR_LAYERS; ++ri) {
            copy(prefix.recurrent.recr[ri].conv_hist, d_recr_conv_hist[ri],
                 static_cast<size_t>(gpu::SSM_CONV_RING) * SSM_CONV_DIM);
            copy(prefix.recurrent.recr[ri].ssm_state, d_recr_ssm_state[ri],
                 static_cast<size_t>(SSM_DT_RANK) * SSM_D_STATE * SSM_D_STATE);
        }
    }

    Qwen4PrefixState save_prefix(const Qwen4State & host_state) {
        Qwen4PrefixState prefix;
        prefix.n_pos = host_state.n_pos;
        prefix.recurrent.ple.prev_tokens = host_state.ple.prev_tokens;
        prefix.gpu_ring_pos = recr_conv_ring_pos;
        visit_prefix_buffers(prefix, [](std::vector<float> & host, const float *, size_t count) {
            host.resize(count);
        });
        try {
            visit_prefix_buffers(prefix, [&](std::vector<float> & host, const float * device, size_t count) {
                q_compute.memcpy(host.data(), device, count * sizeof(float));
            });
            for (int32_t qi = 0; qi < N_QSA_LAYERS; ++qi) {
                q_compute.memcpy(prefix.qsa_tail[qi].data(), d_qsa_tail_k_raw[qi],
                                 prefix.qsa_tail[qi].size() * sizeof(float));
            }
            q_compute.wait_and_throw();
        } catch (...) {
            q_compute.wait();
            throw;
        }
        return prefix;
    }

    void restore_prefix(Qwen4State & host_state, const Qwen4PrefixState & prefix) {
        if (prefix.n_pos < 0 || prefix.n_pos > host_state.n_pos) {
            throw std::out_of_range("the retained KV does not cover the prefix checkpoint");
        }
        try {
            visit_prefix_buffers(prefix, [&](const std::vector<float> & host, float * device, size_t count) {
                q_compute.memcpy(device, host.data(), count * sizeof(float));
            });
            for (int32_t qi = 0; qi < N_QSA_LAYERS; ++qi) {
                q_compute.memcpy(d_qsa_tail_k_raw[qi], prefix.qsa_tail[qi].data(),
                                 prefix.qsa_tail[qi].size() * sizeof(float));
            }
            // Rows after the checkpoint will be rewritten: drop every cached host block.
            qsa_hc_invalidate();
            q_compute.wait_and_throw();
        } catch (...) {
            q_compute.wait();
            throw;
        }
        host_state.n_pos = prefix.n_pos;
        host_state.ple.prev_tokens = prefix.recurrent.ple.prev_tokens;
        recr_conv_ring_pos = prefix.gpu_ring_pos;
        for (int32_t qi = 0; qi < N_QSA_LAYERS; ++qi) {
            stage_valid[qi] = std::min(stage_valid[qi], prefix.n_pos);
            kv_host_valid[qi] = std::min(kv_host_valid[qi], prefix.n_pos);
        }
    }

    void save_pooled_k(const Qwen4State & host_state,
                       std::array<std::vector<uint16_t>, N_QSA_LAYERS> & out) {
        flush_promotions();
        const size_t pooled_elems = static_cast<size_t>(host_state.n_pos / IDX_KPOOL) * IDX_DIM;
        for (int32_t qi = 0; qi < N_QSA_LAYERS; ++qi) {
            out[qi].resize(pooled_elems);
            if (pooled_elems) {
                q_compute.memcpy(out[qi].data(), d_qsa_pooled_k[qi], pooled_elems * sizeof(uint16_t));
            }
        }
        q_compute.wait_and_throw();
    }

    void restore_pooled_k(const Qwen4State & host_state,
                          const std::array<std::vector<uint16_t>, N_QSA_LAYERS> & in) {
        flush_promotions();
        const size_t pooled_elems = static_cast<size_t>(host_state.n_pos / IDX_KPOOL) * IDX_DIM;
        for (int32_t qi = 0; qi < N_QSA_LAYERS; ++qi) {
            if (pooled_elems && in[qi].size() >= pooled_elems) {
                q_compute.memcpy(d_qsa_pooled_k[qi], in[qi].data(), pooled_elems * sizeof(uint16_t));
            }
            stage_valid[qi] = 0;
            kv_host_valid[qi] = 0;
        }
        qsa_hc_invalidate();
        q_compute.wait_and_throw();
    }

    bool save_snapshot(std::FILE * f, const Qwen4State & host_state) {
        flush_promotions();
        q_compute.wait_and_throw();
        Qwen4PrefixState prefix = save_prefix(host_state);
        bool ok = true;
        auto put = [&](const void * data, size_t bytes) {
            ok = ok && std::fwrite(data, 1, bytes, f) == bytes;
        };
        const int32_t n_pos = host_state.n_pos;
        put(&n_pos, sizeof(n_pos));
        put(prefix.recurrent.ple.prev_tokens.data(), sizeof(prefix.recurrent.ple.prev_tokens));
        put(prefix.gpu_ring_pos.data(), sizeof(prefix.gpu_ring_pos));
        visit_prefix_buffers(prefix, [&](std::vector<float> & host, const float *, size_t count) {
            put(host.data(), count * sizeof(float));
        });
        put(prefix.qsa_tail.data(), sizeof(prefix.qsa_tail));
        const size_t pooled_elems = static_cast<size_t>(n_pos / IDX_KPOOL) * IDX_DIM;
        std::vector<uint16_t> pooled(pooled_elems);
        for (int32_t qi = 0; qi < N_QSA_LAYERS; ++qi) {
            if (pooled_elems) {
                q_compute.memcpy(pooled.data(), d_qsa_pooled_k[qi], pooled_elems * sizeof(uint16_t)).wait_and_throw();
            }
            put(pooled.data(), pooled_elems * sizeof(uint16_t));
            ok = ok && host_state.qsa[qi].write_kv(f, n_pos);
        }
        const int32_t n_slots = static_cast<int32_t>(slots.size());
        put(&n_slots, sizeof(n_slots));
        put(&current_fwd_id, sizeof(current_fwd_id));
        for (const auto & sm : slots) {
            const int16_t rec[2] = {sm.state == SlotState::READY ? sm.layer : int16_t(-1), sm.exp};
            put(rec, sizeof(rec));
            put(&sm.freq, sizeof(sm.freq));
        }
        return ok;
    }

    bool load_snapshot(std::FILE * f, Qwen4State & host_state) {
        reset_device_state();
        host_state.reset();
        bool ok = true;
        auto get = [&](void * data, size_t bytes) {
            ok = ok && std::fread(data, 1, bytes, f) == bytes;
        };
        Qwen4PrefixState prefix;
        int32_t n_pos = 0;
        get(&n_pos, sizeof(n_pos));
        if (!ok || n_pos < 0 || n_pos > host_state.max_ctx) return false;
        prefix.n_pos = n_pos;
        get(prefix.recurrent.ple.prev_tokens.data(), sizeof(prefix.recurrent.ple.prev_tokens));
        get(prefix.gpu_ring_pos.data(), sizeof(prefix.gpu_ring_pos));
        visit_prefix_buffers(prefix, [&](std::vector<float> & host, const float *, size_t count) {
            host.resize(count);
            get(host.data(), count * sizeof(float));
        });
        get(prefix.qsa_tail.data(), sizeof(prefix.qsa_tail));
        if (!ok) return false;
        const size_t pooled_elems = static_cast<size_t>(n_pos / IDX_KPOOL) * IDX_DIM;
        std::vector<uint16_t> pooled(pooled_elems);
        for (int32_t qi = 0; qi < N_QSA_LAYERS; ++qi) {
            get(pooled.data(), pooled_elems * sizeof(uint16_t));
            if (!ok) return false;
            if (pooled_elems) {
                q_compute.memcpy(d_qsa_pooled_k[qi], pooled.data(), pooled_elems * sizeof(uint16_t)).wait_and_throw();
            }
            if (!host_state.qsa[qi].read_kv(f, n_pos)) return false;
        }
        host_state.n_pos = n_pos;
        restore_prefix(host_state, prefix);

        int32_t n_slots = 0;
        get(&n_slots, sizeof(n_slots));
        uint64_t fwd_id = 0;
        get(&fwd_id, sizeof(fwd_id));
        if (!ok) return false;
        if (std::getenv("QWEN4_SNAPSHOT_NO_EXPERTS")) {
            std::fprintf(stderr, "SNAPSHOT: restored %d tokens with an empty expert cache\n", n_pos);
            return true;
        }
        if (n_slots != static_cast<int32_t>(slots.size())) {
            std::fprintf(stderr, "SNAPSHOT: %d expert slots saved, %zu available; restoring up to %zu\n",
                         n_slots, slots.size(), std::min<size_t>(static_cast<size_t>(std::max(0, n_slots)), slots.size()));
        }
        std::vector<uint8_t> packed(EXP_TOTAL_BYTES);
        int32_t resident = 0;
        for (int32_t s = 0; s < n_slots; ++s) {
            int16_t rec[2];
            uint32_t freq = 0;
            get(rec, sizeof(rec));
            get(&freq, sizeof(freq));
            if (!ok) return false;
            if (s >= static_cast<int32_t>(slots.size())) continue;
            const int32_t il = rec[0], e = rec[1];
            if (il < 0 || il >= N_LAYERS || e < 0 || e >= N_EXPERTS || slot_of[il][e] >= 0) continue;
            auto & sm = slots[s];
            pack_expert_bytes(weights->layers[il], e, packed.data());
            q_compute.memcpy(sm.ptr, packed.data(), EXP_TOTAL_BYTES).wait_and_throw();
            sm.state = SlotState::READY;
            sm.layer = static_cast<int16_t>(il);
            sm.exp = static_cast<int16_t>(e);
            sm.freq = freq;
            sm.last_use_fwd = 0;
            slot_of[il][e] = s;
            ++layer_cached_cnt[il];
            --n_free_slots;
            record_slot_ptr(il, e, sm.ptr, false);
            ++resident;
        }
        current_fwd_id = fwd_id;
        std::fprintf(stderr, "SNAPSHOT: restored %d tokens and %d resident experts\n", n_pos, resident);
        return true;
    }

    void hc_mix_gpu(
            float * d_res_in,
            const float * w_norm,
            const uint8_t * w_down_inject,
            const uint8_t * w_up,
            bool has_inject,
            float * d_mixed_out,
            float * d_inject_out,
            int32_t n_tokens,
            bool verify_pair = false,
            const float * pending_block_out = nullptr,
            const float * pending_inject = nullptr) {
        const bool use_pf = n_tokens > decode_scratch_rows;
        float * xn = use_pf ? d_pf_hc_xn : d_hc_xn;
        auto * xn_q8 = use_pf ? d_pf_hc_xn_q8 : d_hc_xn_q8;
        float * lo_inj = use_pf ? d_pf_hc_lo_inject : d_hc_lo_inject;
        float * lo_silu = use_pf ? d_pf_hc_lo_silu : d_hc_lo_silu;
        auto * lo_silu_q8 = use_pf ? d_pf_hc_lo_silu_q8 : d_hc_lo_silu_q8;
        float * gate = use_pf ? d_pf_hc_gate : d_hc_gate;
        const bool use_f16 = use_pf && has_inject && !verify_pair && !fast_disabled("pfhcf16") &&
                             gpu::xmx_matmul_wanted<GGMLType::Q6_K>(HC_DIM, n_tokens);
        if (use_f16) {
            auto * xn_f16   = reinterpret_cast<sycl::half *>(xn);
            auto * gate_f16 = reinterpret_cast<sycl::half *>(gate);
            gpu::launch_hc_combine_rmsnorm_f16(
                q_compute, d_res_in, pending_block_out, pending_inject, w_norm, xn_f16, xn_q8, n_tokens);
            const int32_t down_rows = HC_DOWN_INJ_ROWS;
            gpu::launch_matmul_q8_1_batch<GGMLType::Q8_0>(
                q_compute, w_down_inject, HC_DIM, down_rows, xn_q8, lo_inj, down_rows, n_tokens, false);
            gpu::launch_hc_scale_silu_inject(
                q_compute, lo_inj, down_rows, true, lo_silu, d_inject_out, n_tokens, lo_silu_q8);
            const size_t up_rb = gpu::gpu_dense_row_bytes(GGMLType::Q6_K, HC_LOW_RANK);
            gpu::launch_matmul_q8_1_xmx_f16<GGMLType::Q6_K>(
                q_compute, w_up, up_rb, HC_LOW_RANK, HC_DIM, lo_silu_q8, gate_f16, HC_DIM, n_tokens);
            gpu::launch_hc_stream_mix_f16(q_compute, xn_f16, gate_f16, d_mixed_out, n_tokens, d_hc_mixed_q8);
            return;
        }
        if (pending_block_out) {
            gpu::launch_hc_combine_add(q_compute, d_res_in, pending_block_out, pending_inject, n_tokens);
        }
        gpu::launch_grouped_rmsnorm(
            q_compute, d_res_in, w_norm, xn, n_tokens * HC_MULT, HC_MULT, D_MODEL, xn_q8);
        const int32_t down_rows = has_inject ? HC_DOWN_INJ_ROWS : HC_LOW_RANK;
        gpu::launch_matmul_q8_1_batch<GGMLType::Q8_0>(
            q_compute, w_down_inject, HC_DIM, down_rows, xn_q8, lo_inj, down_rows, n_tokens, verify_pair);
        gpu::launch_hc_scale_silu_inject(
            q_compute, lo_inj, down_rows, has_inject, lo_silu, d_inject_out, n_tokens, lo_silu_q8);
        if (has_inject) {
            gpu::launch_matmul_q8_1_batch<GGMLType::Q6_K>(
                q_compute, w_up, HC_LOW_RANK, HC_DIM, lo_silu_q8, gate, HC_DIM, n_tokens, verify_pair);
        } else {
            gpu::launch_matmul_q8_1_batch<GGMLType::Q8_0>(
                q_compute, w_up, HC_LOW_RANK, HC_DIM, lo_silu_q8, gate, HC_DIM, n_tokens, verify_pair);
        }
        gpu::launch_hc_stream_mix(q_compute, xn, gate, d_mixed_out, n_tokens, d_hc_mixed_q8);
    }

    // QWEN4_NO_FAST=1 keeps the original single-token kernels (A/B switch for validation); a comma
    // list of q8, q6, q5, ple, or q8:<n_in>x<n_out> disables only those fast kernels.
    // QWEN4_NO_QSA_GPU=1 keeps the single-token decode QSA layer on the host round trip
    // (package to the host, qsa_sparse_gqa_cpu, q8 result back). Default: the attention runs
    // on the GPU over the per-layer d_qsa_k_stage / d_qsa_v_stage.
    static bool qsa_gpu_off() {
        static const bool off = std::getenv("QWEN4_NO_QSA_GPU") != nullptr;
        return off;
    }

    // QWEN4_NO_QSA_SELECT=1 keeps the dense kernels only (the decode graph then stays on the
    // launch-by-launch path beyond the dense range of the selector, as before).
    static bool qsa_sel_gpu() {
        static const bool on = std::getenv("QWEN4_NO_QSA_SELECT") == nullptr;
        return on;
    }

    // QWEN4_QSA_SELFCHECK=1: the decode graph copies the package, the indexer query and the
    // attention output of every QSA layer to host ring buffers and run_graph_step recomputes
    // qsa_sparse_gqa_cpu over the (current) host KV cache.
    static bool qsa_selfcheck() {
        static const bool on = std::getenv("QWEN4_QSA_SELFCHECK") != nullptr;
        return on;
    }

    void selfcheck_alloc() {
        constexpr size_t Q1_BYTES  = static_cast<size_t>(N_Q_HEADS) * HEAD_DIM * sizeof(float);
        constexpr size_t KV1_BYTES = static_cast<size_t>(N_KV_HEADS) * HEAD_DIM * sizeof(uint16_t);
        for (int32_t qi = 0; qi < N_QSA_LAYERS; ++qi) {
            if (!h_sc_pkg[qi])  h_sc_pkg[qi]  = host_new<uint8_t>(2 * Q1_BYTES + 2 * KV1_BYTES);
            if (!h_sc_idxq[qi]) h_sc_idxq[qi] = host_new<float>(IDX_HEADS * IDX_DIM);
            if (!h_sc_out[qi])  h_sc_out[qi]  = host_new<float>(N_Q_HEADS * HEAD_DIM);
            if (!h_sc_scores[qi]) h_sc_scores[qi] = host_new<float>(max_blocks);
            if (!h_sc_pooled[qi]) h_sc_pooled[qi] = host_new<uint16_t>(
                static_cast<size_t>(max_blocks) * IDX_DIM);
        }
    }

    // The host half of the numeric gate: the GPU selected the blocks and attended over them,
    // the reference does the same over the host KV cache (which run_graph_step keeps current).
    void selfcheck_compare(Qwen4State & host_state, int32_t start_pos) {
        constexpr size_t Q1_BYTES  = static_cast<size_t>(N_Q_HEADS) * HEAD_DIM * sizeof(float);
        std::vector<float> ref(N_Q_HEADS * HEAD_DIM);
        const int32_t nv = (start_pos + 1) / IDX_KPOOL;
        for (int32_t qi = 0; qi < N_QSA_LAYERS; ++qi) {
            const uint8_t * pkg = h_sc_pkg[qi];
            if (!pkg || !h_sc_scores[qi] || !h_sc_pooled[qi]) continue;
            const float * h_q = reinterpret_cast<const float *>(pkg);
            const float * h_g = reinterpret_cast<const float *>(pkg + Q1_BYTES);
            // The GPU's block scores come from its own fp16 pooled keys; feeding them to the
            // reference makes the comparison a test of the selection rule and the attention
            // arithmetic, not of the two pooled-key copies.
            const float * ext = nullptr;
            if (nv > IDX_TOP_BLOCKS) {
                q_compute.memcpy(h_sc_pooled[qi], d_qsa_pooled_k[qi],
                                 static_cast<size_t>(nv) * IDX_DIM * sizeof(uint16_t)).wait_and_throw();
                // Recompute the reference scores on the host from the same pooled keys, so a
                // difference can only come from the selection or the attention.
                const float idx_scale = 1.0f / std::sqrt(static_cast<float>(IDX_DIM));
                for (int32_t b = 0; b < nv; ++b) {
                    const uint16_t * pk = h_sc_pooled[qi] + static_cast<size_t>(b) * IDX_DIM;
                    float sc = 0.0f;
                    for (int32_t ih = 0; ih < IDX_HEADS; ++ih) {
                        float qk = 0.0f;
                        for (int32_t d = 0; d < IDX_DIM; ++d) {
                            qk += h_sc_idxq[qi][ih * IDX_DIM + d] * fp16_to_fp32(pk[d]);
                        }
                        if (qk > 0.0f) sc += qk;
                    }
                    h_sc_scores[qi][b] = sc * idx_scale;
                }
                ext = h_sc_scores[qi];
            }
            qsa_sparse_gqa_cpu(host_state.qsa[qi], start_pos, h_q, h_g, h_sc_idxq[qi], ext,
                               ref.data(), host_state.scratch.idx_scores, host_state.scratch.idx_sel_pos);
            double md = 0.0, scale = 0.0;
            for (size_t i = 0; i < ref.size(); ++i) {
                md    = std::max(md, (double)std::fabs(ref[i] - h_sc_out[qi][i]));
                scale = std::max(scale, (double)std::fabs(ref[i]));
            }
            std::fprintf(stderr, "QSA_SELFCHECK il=%d pos=%d maxdiff=%.3e scale=%.3e rel=%.3e\n",
                         qi * 4 + 3, start_pos, md, scale, scale > 0.0 ? md / scale : 0.0);
        }
    }

    static constexpr int32_t QSA_KV_ROW = N_KV_HEADS * HEAD_DIM; // one K or V row, in halves
    // QWEN4_QSA_POISON_STAGE=1 turns the KV-stage top-up into a hard numeric gate (see run_verify_step).
    static bool qsa_poison_stage() {
        static const bool on = std::getenv("QWEN4_QSA_POISON_STAGE") != nullptr;
        return on;
    }

    // Rows [from, to) of the device KV stage of layer qi now hold the K/V that the step also put
    // into the host cache. `from == 0` means the rows before were uploaded from the host cache
    // as well (dense prefill); otherwise the rows below `from` are only known when they already
    // were (a verification that ran launch by launch writes its two rows over a lagging stage).
    void qsa_stage_written(int32_t qi, int32_t from, int32_t to) {
        const int32_t capped = std::min(to, qsa_stage_rows);
        if (from >= qsa_stage_rows) return;
        int32_t & valid = stage_valid[qi];
        if (from == 0) valid = capped;
        else if (valid >= from) valid = std::max(valid, capped);
    }

    static void quantize_kv_row_i8(const uint16_t * src, uint8_t * dst) {
        for (int h = 0; h < N_KV_HEADS; ++h) {
            const uint16_t * sh = src + h * HEAD_DIM;
            uint8_t * dh = dst + h * gpu::QSA_I8_HEAD_BYTES;
            int8_t * dq = reinterpret_cast<int8_t *>(dh);
            uint16_t * dsc = reinterpret_cast<uint16_t *>(dh + HEAD_DIM);
            for (int g = 0; g < HEAD_DIM / 32; ++g) {
                float vals[32];
                float amax = 0.0f;
                for (int i = 0; i < 32; ++i) {
                    const float v = fp16_to_fp32(sh[g * 32 + i]);
                    vals[i] = v;
                    const float av = std::fabs(v);
                    if (av > amax) amax = av;
                }
                const float sc = amax > 0.0f ? (amax / 127.0f) : 0.0f;
                const float inv = sc > 0.0f ? (127.0f / amax) : 0.0f;
                dsc[g] = fp32_to_fp16(sc);
                for (int i = 0; i < 32; ++i) {
                    int qv = static_cast<int>(std::lrintf(vals[i] * inv));
                    if (qv > 127) qv = 127;
                    else if (qv < -127) qv = -127;
                    dq[g * 32 + i] = static_cast<int8_t>(qv);
                }
            }
        }
    }

    static void quantize_kv_row_v4(const uint16_t * src, uint8_t * dst) {
        for (int h = 0; h < N_KV_HEADS; ++h) {
            const uint16_t * sh = src + h * HEAD_DIM;
            uint8_t * dh = dst + h * gpu::QSA_V4_HEAD_BYTES;
            uint16_t * dsc = reinterpret_cast<uint16_t *>(dh + (HEAD_DIM / 2));
            for (int g = 0; g < HEAD_DIM / 32; ++g) {
                float vals[32];
                float amax = 0.0f;
                for (int i = 0; i < 32; ++i) {
                    const float v = fp16_to_fp32(sh[g * 32 + i]);
                    vals[i] = v;
                    const float av = std::fabs(v);
                    if (av > amax) amax = av;
                }
                const float sc = amax > 0.0f ? (amax / 7.0f) : 0.0f;
                const float inv = sc > 0.0f ? (7.0f / amax) : 0.0f;
                dsc[g] = fp32_to_fp16(sc);
                for (int i = 0; i < 16; ++i) {
                    int q0 = std::clamp<int>(static_cast<int>(std::lrintf(vals[i * 2 + 0] * inv)), -7, 7) + 8;
                    int q1 = std::clamp<int>(static_cast<int>(std::lrintf(vals[i * 2 + 1] * inv)), -7, 7) + 8;
                    dh[g * 16 + i] = static_cast<uint8_t>((q0 & 0x0Fu) | ((q1 & 0x0Fu) << 4));
                }
            }
        }
    }

    size_t qsa_page_row_bytes() const {
        return kv_i8_on ? gpu::QSA_I8_ROW_BYTES : (static_cast<size_t>(QSA_KV_ROW) * sizeof(uint16_t));
    }
    size_t qsa_page_v_row_bytes() const {
        return kv_v4_on ? gpu::QSA_V4_ROW_BYTES : qsa_page_row_bytes();
    }

    bool qsa_borrow_vram_page(int32_t pg) {
        if (!kv_grow_on || pg < 1 || qsa_vram_slabs_used >= kv_grow_max_pages) return false;
        const size_t k_page_bytes = static_cast<size_t>(KV_PAGE_TOKENS) * qsa_page_row_bytes();
        const size_t v_page_bytes = static_cast<size_t>(KV_PAGE_TOKENS) * qsa_page_v_row_bytes();
        const size_t slab_bytes = static_cast<size_t>(N_QSA_LAYERS) * (k_page_bytes + v_page_bytes);
        const size_t need_slots = (slab_bytes + EXP_TOTAL_BYTES - 1) / EXP_TOTAL_BYTES;
        if (slots.size() < need_slots + 512) return false;
        const size_t new_n = slots.size() - need_slots;
        uint8_t * base = slots[new_n].ptr;
        if (slots.back().ptr != base + (need_slots - 1) * EXP_TOTAL_BYTES) return false;

        q_compute.wait_and_throw();
        q_dma.wait_and_throw();
        for (size_t s = new_n; s < slots.size(); ++s) {
            const int32_t il = slots[s].layer;
            const int32_t e  = slots[s].exp;
            if (slots[s].state != SlotState::FREE && il >= 0 && e >= 0) {
                if (slot_of[il][e] == static_cast<int32_t>(s)) {
                    slot_of[il][e] = -1;
                    if (layer_cached_cnt[il] > 0) --layer_cached_cnt[il];
                    record_slot_ptr(il, e, nullptr, false);
                }
            } else {
                if (n_free_slots > 0) --n_free_slots;
            }
        }
        slots.resize(new_n);
        if (clock_hand >= static_cast<int32_t>(new_n)) clock_hand = 0;

        for (int32_t q = 0; q < N_QSA_LAYERS; ++q) {
            auto * kp = reinterpret_cast<uint16_t *>(base + static_cast<size_t>(q) * (k_page_bytes + v_page_bytes));
            auto * vp = reinterpret_cast<uint16_t *>(base + static_cast<size_t>(q) * (k_page_bytes + v_page_bytes) + k_page_bytes);
            h_qsa_k_pages[q][pg] = kp;
            h_qsa_v_pages[q][pg] = vp;
            q_compute.memcpy(d_qsa_k_pages[q] + pg, h_qsa_k_pages[q].data() + pg, sizeof(kp));
            q_compute.memcpy(d_qsa_v_pages[q] + pg, h_qsa_v_pages[q].data() + pg, sizeof(vp));
        }
        qsa_page_in_vram[pg] = 1;
        ++qsa_vram_slabs_used;
        int32_t vr = qsa_stage_rows;
        for (int32_t p = 1; p < qsa_max_pages; ++p) {
            if (qsa_page_in_vram[p]) vr = std::max(vr, (p + 1) * KV_PAGE_TOKENS);
            else break;
        }
        if (vr != qsa_vram_rows) {
            qsa_vram_rows = vr;
            q_compute.memcpy(d_qsa_vram_rows, &qsa_vram_rows, sizeof(int32_t));
        }
        q_compute.wait_and_throw();
        return true;
    }

    bool qsa_ensure_host_page(int32_t qi, int32_t pg) {
        if (pg < 0 || pg >= qsa_max_pages) return false;
        if (h_qsa_k_pages[qi][pg]) return true;
        if (qsa_borrow_vram_page(pg)) return true;
        const size_t k_page_bytes = static_cast<size_t>(KV_PAGE_TOKENS) * qsa_page_row_bytes();
        const size_t v_page_bytes = static_cast<size_t>(KV_PAGE_TOKENS) * qsa_page_v_row_bytes();
        uint16_t * kp = reinterpret_cast<uint16_t *>(host_new<uint8_t>(k_page_bytes));
        uint16_t * vp = reinterpret_cast<uint16_t *>(host_new<uint8_t>(v_page_bytes));
        if (!kp || !vp) {
            host_free(kp);
            host_free(vp);
            return false;
        }
        h_qsa_k_pages[qi][pg] = kp;
        h_qsa_v_pages[qi][pg] = vp;
        q_compute.memcpy(d_qsa_k_pages[qi] + pg, h_qsa_k_pages[qi].data() + pg, sizeof(kp));
        q_compute.memcpy(d_qsa_v_pages[qi] + pg, h_qsa_v_pages[qi].data() + pg, sizeof(vp));
        return true;
    }

    bool qsa_kv_write_host_row(int32_t qi, int32_t pos, const uint16_t * k_src, const uint16_t * v_src) {
        if (pos < qsa_stage_rows) return true;
        const int32_t pg  = pos / KV_PAGE_TOKENS;
        const int32_t off = pos % KV_PAGE_TOKENS;
        if (!qsa_ensure_host_page(qi, pg)) return false;
        const size_t k_rb = qsa_page_row_bytes();
        const size_t v_rb = qsa_page_v_row_bytes();
        uint8_t * k_dst = reinterpret_cast<uint8_t *>(h_qsa_k_pages[qi][pg]) + static_cast<size_t>(off) * k_rb;
        uint8_t * v_dst = reinterpret_cast<uint8_t *>(h_qsa_v_pages[qi][pg]) + static_cast<size_t>(off) * v_rb;
        if (qsa_page_in_vram[pg]) {
            if (kv_i8_on && h_kv_i8_row_buf) {
                const size_t slot_idx = static_cast<size_t>(qi) * 4 + static_cast<size_t>(pos & 1) * 2;
                uint8_t * kbuf = h_kv_i8_row_buf + (slot_idx + 0) * gpu::QSA_I8_ROW_BYTES;
                uint8_t * vbuf = h_kv_i8_row_buf + (slot_idx + 1) * gpu::QSA_I8_ROW_BYTES;
                quantize_kv_row_i8(k_src, kbuf);
                if (kv_v4_on) quantize_kv_row_v4(v_src, vbuf);
                else quantize_kv_row_i8(v_src, vbuf);
                q_compute.memcpy(k_dst, kbuf, k_rb);
                q_compute.memcpy(v_dst, vbuf, v_rb);
            } else {
                q_compute.memcpy(k_dst, k_src, k_rb);
                q_compute.memcpy(v_dst, v_src, v_rb);
            }
        } else if (kv_i8_on) {
            quantize_kv_row_i8(k_src, k_dst);
            if (kv_v4_on) quantize_kv_row_v4(v_src, v_dst);
            else quantize_kv_row_i8(v_src, v_dst);
        } else {
            std::memcpy(k_dst, k_src, k_rb);
            std::memcpy(v_dst, v_src, v_rb);
        }
        if (kv_host_valid[qi] < pos + 1) kv_host_valid[qi] = pos + 1;
        return true;
    }

    template<class EnsurePage>
    bool copy_kv_to_host_pages(const QsaLayerState & source, int32_t from, int32_t end,
                               const std::vector<uint16_t *> & k_pages, const std::vector<uint16_t *> & v_pages,
                               EnsurePage ensure_page) {
        if (from >= end) return true;
        while (from < end) {
            const int32_t pg = from / KV_PAGE_TOKENS;
            const int32_t within = from % KV_PAGE_TOKENS;
            const int32_t count = std::min(end - from, KV_PAGE_TOKENS - within);
            if (!ensure_page(pg)) return false;
            const size_t offset = static_cast<size_t>(within) * QSA_KV_ROW;
            const size_t bytes = static_cast<size_t>(count) * QSA_KV_ROW * sizeof(uint16_t);
            std::memcpy(k_pages[pg] + offset, source.k_slot(from), bytes);
            std::memcpy(v_pages[pg] + offset, source.v_slot(from), bytes);
            from += count;
        }
        host_publish();
        return true;
    }

    bool qsa_kv_sync(Qwen4State & host_state, int32_t qi, int32_t need) {
        const int32_t stage_need = std::min(need, qsa_stage_rows);
        if (!qsa_stage_sync(host_state, qi, stage_need)) return false;
        int32_t from = std::max(qsa_stage_rows, kv_host_valid[qi]);
        if (from >= need) return true;
        const size_t k_rb = qsa_page_row_bytes();
        const size_t v_rb = qsa_page_v_row_bytes();
        bool wrote_host = false;
        while (from < need) {
            const int32_t pg = from / KV_PAGE_TOKENS;
            const int32_t within = from % KV_PAGE_TOKENS;
            const int32_t count = std::min(need - from, KV_PAGE_TOKENS - within);
            if (!qsa_ensure_host_page(qi, pg)) return false;
            uint8_t * k_dst = reinterpret_cast<uint8_t *>(h_qsa_k_pages[qi][pg]) + static_cast<size_t>(within) * k_rb;
            uint8_t * v_dst = reinterpret_cast<uint8_t *>(h_qsa_v_pages[qi][pg]) + static_cast<size_t>(within) * v_rb;
            const size_t k_chunk = static_cast<size_t>(count) * k_rb;
            const size_t v_chunk = static_cast<size_t>(count) * v_rb;
            if (qsa_page_in_vram[pg]) {
                if (kv_i8_on) {
                    h_kv_i8_stage.resize(k_chunk + v_chunk);
                    uint8_t * ks = h_kv_i8_stage.data();
                    uint8_t * vs = ks + k_chunk;
                    #pragma omp parallel for schedule(static) if(count >= 64)
                    for (int32_t i = 0; i < count; ++i) {
                        quantize_kv_row_i8(host_state.qsa[qi].k_slot(from + i), ks + static_cast<size_t>(i) * k_rb);
                        if (kv_v4_on) quantize_kv_row_v4(host_state.qsa[qi].v_slot(from + i), vs + static_cast<size_t>(i) * v_rb);
                        else quantize_kv_row_i8(host_state.qsa[qi].v_slot(from + i), vs + static_cast<size_t>(i) * v_rb);
                    }
                    q_compute.memcpy(k_dst, ks, k_chunk);
                    q_compute.memcpy(v_dst, vs, v_chunk).wait_and_throw();
                } else {
                    q_compute.memcpy(k_dst, host_state.qsa[qi].k_slot(from), k_chunk);
                    q_compute.memcpy(v_dst, host_state.qsa[qi].v_slot(from), v_chunk).wait_and_throw();
                }
            } else {
                wrote_host = true;
                if (kv_i8_on) {
                    #pragma omp parallel for schedule(static) if(count >= 64)
                    for (int32_t i = 0; i < count; ++i) {
                        quantize_kv_row_i8(host_state.qsa[qi].k_slot(from + i), k_dst + static_cast<size_t>(i) * k_rb);
                        if (kv_v4_on) quantize_kv_row_v4(host_state.qsa[qi].v_slot(from + i), v_dst + static_cast<size_t>(i) * v_rb);
                        else quantize_kv_row_i8(host_state.qsa[qi].v_slot(from + i), v_dst + static_cast<size_t>(i) * v_rb);
                    }
                } else {
                    std::memcpy(k_dst, host_state.qsa[qi].k_slot(from), k_chunk);
                    std::memcpy(v_dst, host_state.qsa[qi].v_slot(from), v_chunk);
                }
            }
            from += count;
        }
        if (wrote_host) host_publish();
        kv_host_valid[qi] = need;
        return true;
    }

    void upload_kv_stage(const QsaLayerState & source, int32_t from, int32_t end,
                         uint16_t * k_stage, uint16_t * v_stage) {
        while (from < end) {
            const int32_t count = std::min(end - from, KV_PAGE_TOKENS - from % KV_PAGE_TOKENS);
            const size_t offset = static_cast<size_t>(from) * QSA_KV_ROW;
            const size_t bytes = static_cast<size_t>(count) * QSA_KV_ROW * sizeof(uint16_t);
            q_compute.memcpy(k_stage + offset, source.k_slot(from), bytes);
            q_compute.memcpy(v_stage + offset, source.v_slot(from), bytes);
            from += count;
        }
    }

    bool qsa_stage_sync(Qwen4State & host_state, int32_t qi, int32_t need) {
        int32_t & valid = stage_valid[qi];
        if (valid >= need) return true;
        if (need > qsa_stage_rows) return false;
        // The host state owns these pages. Complete their reads before returning to a
        // caller which can rewind or release them, including after a submission failure.
        try {
            upload_kv_stage(host_state.qsa[qi], valid, need, d_qsa_k_stage[qi], d_qsa_v_stage[qi]);
            q_compute.wait_and_throw();
        } catch (...) {
            q_compute.wait();
            throw;
        }
        valid = need;
        return true;
    }

    static bool fast_disabled(const char * what) {
        static const std::string v = []() {
            const char * e = std::getenv("QWEN4_NO_FAST");
            return e ? std::string(e) : std::string();
        }();
        if (v.empty()) return false;
        if (v == "1" || v == "all") return true;
        size_t pos = 0;
        while (pos <= v.size()) {
            const size_t comma = v.find(',', pos);
            const std::string item = v.substr(pos, (comma == std::string::npos ? v.size() : comma) - pos);
            if (item == what) return true;
            if (comma == std::string::npos) break;
            pos = comma + 1;
        }
        return false;
    }
    template <GGMLType W>
    void mm_t1(const uint8_t * w, int32_t n_in, int32_t n_out, const gpu::BlockQ8_1 * x_q8, float * y) {
        const char * what = (W == GGMLType::Q8_0) ? "q8" : ((W == GGMLType::Q6_K) ? "q6" : "q5");
        bool off = fast_disabled(what);
        if constexpr (W == GGMLType::Q8_0) {
            char shape[32];
            std::snprintf(shape, sizeof(shape), "q8:%dx%d", n_in, n_out);
            off = off || fast_disabled(shape);
        }
        if (off) gpu::launch_matmul_q8_1_t1<W>(q_compute, w, n_in, n_out, x_q8, y);
        else if constexpr (W == GGMLType::Q8_0) {
            if (!fast_disabled("q8w16") && (n_in == 2048 || n_in == 4096) && n_out >= D_MODEL) {
                gpu::fastnext::launch_matmul_q8_1_t1_w16<W>(q_compute, w, n_in, n_out, x_q8, y);
            } else {
                gpu::fast::launch_matmul_q8_1_t1_fast<W>(q_compute, w, n_in, n_out, x_q8, y);
            }
        } else {
            gpu::fast::launch_matmul_q8_1_t1_fast<W>(q_compute, w, n_in, n_out, x_q8, y);
        }
    }
    // Single-token BF16 GEMV (PLE key/value, indexer): the streaming kernel for one row.
    void bf16_t1(const uint8_t * w, int32_t n_in, int32_t n_out, const float * x, int32_t x_stride,
                 float * y, int32_t y_stride, int32_t n_tokens) {
        if (n_tokens == 1 && x_stride == n_in && y_stride == n_out && !fast_disabled("bf16")) {
            gpu::fastnext::launch_matmul_bf16_t1_fast(
                q_compute, reinterpret_cast<const uint16_t *>(w), n_in, n_out, x, y);
            return;
        }
        if (n_tokens >= 64 && x_stride == n_in && (n_in & 63) == 0 && !gpu::xmx_disabled()) {
            gpu::launch_matmul_f32_xmx<GGMLType::BF16>(q_compute, w, n_in, n_out, x, y, y_stride, n_tokens);
            return;
        }
        gpu::launch_matmul(q_compute, GGMLType::BF16, w, n_in, n_out, x, x_stride, y, y_stride, n_tokens);
    }
    // Single-token MoE hit kernels: the tuned pair is bit-exact with the engine kernels
    // (QWEN4_NO_FAST=moehit keeps the engine kernels).
    template <int NT = 1>
    void moe_hit_gate_up(const uint8_t * gate_shexp, const uint8_t * up_shexp, const gpu::DeviceHitPlan * plan,
                         const gpu::BlockQ8_1 * x_q8, gpu::BlockQ8_1 * shexp_hidden_q8, gpu::BlockQ8_1 * hit_hidden_q8) {
        if (!fast_disabled("moehit")) {
            if constexpr (NT == 2) {
                static const bool no_t2_reuse = std::getenv("QWEN4_NO_MOE_T2_REUSE") != nullptr;
                if (!no_t2_reuse) {
                    gpu::moehit::launch_shexp_and_moe_hit_gate_up_q8_t2_reuse(
                        q_compute, gate_shexp, up_shexp, plan, x_q8, shexp_hidden_q8, hit_hidden_q8);
                    return;
                }
            }
            gpu::moehit::launch_shexp_and_moe_hit_gate_up_q8_t1_fast<NT>(
                q_compute, gate_shexp, up_shexp, plan, x_q8, shexp_hidden_q8, hit_hidden_q8);
            return;
        }
        gpu::launch_shexp_and_moe_hit_gate_up_q8_t1<NT>(
            q_compute, gate_shexp, up_shexp, plan, x_q8, shexp_hidden_q8, hit_hidden_q8);
    }
    template <int NT = 1>
    void moe_hit_down(const uint8_t * down_shexp, const gpu::BlockQ8_1 * shexp_hidden_q8, const float * shexp_scale,
                      const gpu::DeviceHitPlan * plan, const gpu::BlockQ8_1 * hit_hidden_q8, float * block_out) {
        if (!fast_disabled("moehit")) {
            if constexpr (NT == 2) {
                static const bool no_t2_reuse = std::getenv("QWEN4_NO_MOE_T2_REUSE") != nullptr;
                if (!no_t2_reuse) {
                    gpu::moehit::launch_shexp_and_moe_hit_down_q8_t2_reuse(
                        q_compute, down_shexp, shexp_hidden_q8, shexp_scale, plan, hit_hidden_q8, block_out);
                    return;
                }
            }
            gpu::moehit::launch_shexp_and_moe_hit_down_q8_t1_fast<NT>(
                q_compute, down_shexp, shexp_hidden_q8, shexp_scale, plan, hit_hidden_q8, block_out);
            return;
        }
        gpu::launch_shexp_and_moe_hit_down_q8_t1<NT>(
            q_compute, down_shexp, shexp_hidden_q8, shexp_scale, plan, hit_hidden_q8, block_out);
    }
    // Two-token dense projection of the verification step: both rows in one launch, the weights
    // are read once (QWEN4_NO_FAST=t2 keeps the generic batch kernels).
    template <GGMLType W>
    void mm_t2(const uint8_t * w, int32_t n_in, int32_t n_out, const gpu::BlockQ8_1 * x_q8, float * y) {
        if (fast_disabled("t2")) gpu::launch_matmul_q8_1_batch<W>(q_compute, w, n_in, n_out, x_q8, y, n_out, 2, true);
        else                     gpu::fast::launch_matmul_q8_1_t2_fast<W>(q_compute, w, n_in, n_out, x_q8, y);
    }
    void mm_q8_soa_t1(const uint8_t * w, int32_t n_in, int32_t n_out, const gpu::BlockQ8_1 * x_q8, float * y) {
        if (q8_soa_on) gpu::q8soa::launch_q8_soa_t1(q_compute, w, n_in, n_out, x_q8, y);
        else           mm_t1<GGMLType::Q8_0>(w, n_in, n_out, x_q8, y);
    }
    void mm_q8_soa_t2(const uint8_t * w, int32_t n_in, int32_t n_out, const gpu::BlockQ8_1 * x_q8, float * y) {
        if (q8_soa_on) gpu::q8soa::launch_q8_soa_t2(q_compute, w, n_in, n_out, x_q8, y);
        else           mm_t2<GGMLType::Q8_0>(w, n_in, n_out, x_q8, y);
    }
    void mm_q8_soa_batch(const uint8_t * w, int32_t n_in, int32_t n_out,
                         const gpu::BlockQ8_1 * x_q8, float * y, int32_t y_stride,
                         int32_t n_tokens, bool verify_pair = false) {
        if (!q8_soa_on) {
            gpu::launch_matmul_q8_1_batch<GGMLType::Q8_0>(q_compute, w, n_in, n_out, x_q8, y, y_stride, n_tokens, verify_pair);
            return;
        }
        if (n_tokens >= 64 && !gpu::xmx_disabled()) {
            gpu::launch_matmul_q8_soa_xmx(q_compute, w, n_in, n_out, x_q8, y, y_stride, n_tokens);
            return;
        }
        const int32_t nb = n_in / 32;
        int32_t t = 0;
        while (t + 2 <= n_tokens && y_stride == n_out) {
            gpu::q8soa::launch_q8_soa_t2(q_compute, w, n_in, n_out, x_q8 + static_cast<size_t>(t) * nb, y + static_cast<size_t>(t) * y_stride);
            t += 2;
        }
        while (t < n_tokens) {
            gpu::q8soa::launch_q8_soa_t1(q_compute, w, n_in, n_out, x_q8 + static_cast<size_t>(t) * nb, y + static_cast<size_t>(t) * y_stride);
            ++t;
        }
    }
    void bf16_t2(const uint8_t * w, int32_t n_in, int32_t n_out, const float * x, float * y) {
        if (fast_disabled("t2")) gpu::launch_matmul(q_compute, GGMLType::BF16, w, n_in, n_out, x, n_in, y, n_out, 2);
        else                     gpu::fast::launch_matmul_bf16_t2_fast(q_compute, w, n_in, n_out, x, y);
    }
    void ple_rmsnorm(const float * x, const float * w, float * dst, int32_t n_groups_total, int32_t n_streams_mod,
                     int32_t group_dim) {
        if (fast_disabled("ple") || n_groups_total > 2 * HC_MULT)
            gpu::launch_grouped_rmsnorm(q_compute, x, w, dst, n_groups_total, n_streams_mod, group_dim);
        else           plefast::launch_grouped_rmsnorm_fast(q_compute, x, w, dst, n_groups_total, n_streams_mod, group_dim);
    }
    void ple_gate(const float * key, const float * query, const float * val, float * gated, int32_t n_tokens) {
        // QWEN4_PLE_DOUBLE=1: the gate sum in double precision, for tensor comparisons between
        // kernel variants (see launch_ple_gate). Off by default: it changes the tokens slightly.
        static const bool dbl = std::getenv("QWEN4_PLE_DOUBLE") != nullptr;
        const bool fast = !fast_disabled("ple") && n_tokens <= 2;
        if (fast) { if (dbl) plefast::launch_ple_gate_fast<true>(q_compute, key, query, val, gated, n_tokens);
                    else      plefast::launch_ple_gate_fast<false>(q_compute, key, query, val, gated, n_tokens); }
        else      { if (dbl) gpu::launch_ple_gate<true>(q_compute, key, query, val, gated, n_tokens);
                    else      gpu::launch_ple_gate<false>(q_compute, key, query, val, gated, n_tokens); }
    }

    // gdn projections: qkvz (Q5_K, 17.3 MB) and beta/alpha (Q8_0) as two bandwidth-bound GEMVs.
    void gdn_qkvz_ba(
            const uint8_t * attn_qkv_gate_w,
            const uint8_t * ssm_beta_alpha_w,
            const gpu::BlockQ8_1 * hc_mixed_q8,
            float * qkvz_out,
            float * ba_out) {
        if (fast_disabled("q5") && fast_disabled("q8:2048x64")) {
            gpu::launch_gdn_qkvz_ba_q8_t1(q_compute, attn_qkv_gate_w, ssm_beta_alpha_w, hc_mixed_q8, qkvz_out, ba_out);
            return;
        }
        // Both projections in one launch (QWEN4_NO_FAST=gdnfuse keeps them apart).
        if (!fast_disabled("gdnfuse") && !fast_disabled("q5") && !fast_disabled("q8")) {
            gpu::fastnext::launch_gdn_qkvz_ba_fused_fast(
                q_compute, attn_qkv_gate_w, ssm_beta_alpha_w, hc_mixed_q8, qkvz_out, ba_out);
            return;
        }
        mm_t1<GGMLType::Q5_K>(
            attn_qkv_gate_w, D_MODEL, SSM_QKV_GATE_ROWS, hc_mixed_q8, qkvz_out);
        mm_t1<GGMLType::Q8_0>(
            ssm_beta_alpha_w, D_MODEL, 2 * SSM_DT_RANK, hc_mixed_q8, ba_out);
    }

    void hc_mix_fused_t1(
            float * d_res_in,
            const float * pending_block_out,
            const float * pending_extra_add,
            const float * d_inject_in,
            const float * w_norm,
            const uint8_t * w_down_inject,
            const uint8_t * w_up,
            bool has_inject,
            float * d_mixed_out,
            gpu::BlockQ8_1 * d_mixed_q8_out,
            float * d_inject_out,
            int32_t n_tokens = 1,
            const uint32_t * wait_flag = nullptr,
            uint32_t wait_bound = 0,
            uint32_t * spins_out = nullptr,
            uint32_t * tmo_out = nullptr) {
        const int32_t down_rows = has_inject ? HC_DOWN_INJ_ROWS : HC_LOW_RANK;
        if (!fast_disabled("hc")) {
            if (n_tokens == 2 && !fast_disabled("hccomb2")) {
                gpu::hcfast::launch_hc_combine_rmsnorm_f32_batch<2>(
                    q_compute, d_res_in, pending_block_out, pending_extra_add,
                    d_inject_in, w_norm, d_hc_xn, wait_flag, wait_bound, spins_out, tmo_out,
                    wait_flag ? d_hit_plan : nullptr);
            } else if (n_tokens == 1 && wait_flag) {
                gpu::hcfast::launch_hc_combine_rmsnorm_f32_batch<1>(
                    q_compute, d_res_in, pending_block_out, pending_extra_add,
                    d_inject_in, w_norm, d_hc_xn, wait_flag, wait_bound, spins_out, tmo_out,
                    wait_flag ? d_hit_plan : nullptr);
            } else {
                for (int32_t t = 0; t < n_tokens; ++t) {
                    const size_t h_off = static_cast<size_t>(t) * HC_DIM;
                    const size_t model_off = static_cast<size_t>(t) * D_MODEL;
                    const size_t inj_off = static_cast<size_t>(t) * HC_MULT;
                    gpu::hcfast::launch_hc_combine_rmsnorm_f32(
                        q_compute, d_res_in + h_off,
                        pending_block_out ? pending_block_out + model_off : nullptr,
                        pending_extra_add ? pending_extra_add + model_off : nullptr,
                        d_inject_in ? d_inject_in + inj_off : nullptr, w_norm, d_hc_xn + h_off);
                }
            }
            if (n_tokens == 2 && !fast_disabled("hcdown2")) {
                gpu::hcfast::launch_hc_down_f32_t2(
                    q_compute, w_down_inject, down_rows, has_inject,
                    d_hc_xn, d_hc_xn + HC_DIM,
                    d_hc_lo_silu, d_hc_lo_silu + HC_LOW_RANK,
                    d_inject_out, d_inject_out ? d_inject_out + HC_MULT : nullptr);
            } else {
                for (int32_t t = 0; t < n_tokens; ++t) {
                    gpu::hcfast::launch_hc_down_f32(
                        q_compute, w_down_inject, down_rows, has_inject,
                        d_hc_xn + static_cast<size_t>(t) * HC_DIM,
                        d_hc_lo_silu + static_cast<size_t>(t) * HC_LOW_RANK,
                        d_inject_out ? d_inject_out + static_cast<size_t>(t) * HC_MULT : nullptr);
                }
            }
            if (n_tokens == 2 && !fast_disabled("hcup2")) {
                if (has_inject && !fast_disabled("hcup")) {
                    gpu::hcnext::launch_hc_up_stream_mix_f32<GGMLType::Q6_K, 2>(
                        q_compute, w_up, d_hc_lo_silu, d_hc_xn, d_mixed_out, d_mixed_q8_out);
                } else if (has_inject) {
                    gpu::hcfast::launch_hc_up_stream_mix_f32<GGMLType::Q6_K, 2>(
                        q_compute, w_up, d_hc_lo_silu, d_hc_xn, d_mixed_out, d_mixed_q8_out);
                } else {
                    gpu::hcfast::launch_hc_up_stream_mix_f32<GGMLType::Q8_0, 2>(
                        q_compute, w_up, d_hc_lo_silu, d_hc_xn, d_mixed_out, d_mixed_q8_out);
                }
            } else {
                for (int32_t t = 0; t < n_tokens; ++t) {
                    const size_t h_off = static_cast<size_t>(t) * HC_DIM;
                    const size_t model_off = static_cast<size_t>(t) * D_MODEL;
                    float * mix = d_mixed_out + model_off;
                    auto * mix_q8 = d_mixed_q8_out + model_off / 32;
                    if (has_inject && !fast_disabled("hcup")) {
                        gpu::hcnext::launch_hc_up_stream_mix_f32<GGMLType::Q6_K>(
                            q_compute, w_up, d_hc_lo_silu + static_cast<size_t>(t) * HC_LOW_RANK,
                            d_hc_xn + h_off, mix, mix_q8);
                    } else if (has_inject) {
                        gpu::hcfast::launch_hc_up_stream_mix_f32<GGMLType::Q6_K>(
                            q_compute, w_up, d_hc_lo_silu + static_cast<size_t>(t) * HC_LOW_RANK,
                            d_hc_xn + h_off, mix, mix_q8);
                    } else {
                        gpu::hcfast::launch_hc_up_stream_mix_f32<GGMLType::Q8_0>(
                            q_compute, w_up, d_hc_lo_silu + static_cast<size_t>(t) * HC_LOW_RANK,
                            d_hc_xn + h_off, mix, mix_q8);
                    }
                }
            }
            return;
        }
        for (int32_t t = 0; t < n_tokens; ++t) {
            const size_t h_off = static_cast<size_t>(t) * HC_DIM;
            const size_t model_off = static_cast<size_t>(t) * D_MODEL;
            const size_t inj_off = static_cast<size_t>(t) * HC_MULT;
            float * mix = d_mixed_out + model_off;
            auto * mix_q8 = d_mixed_q8_out + model_off / 32;
            gpu::launch_hc_combine_rmsnorm_t1(
                q_compute, d_res_in + h_off,
                pending_block_out ? pending_block_out + model_off : nullptr,
                pending_extra_add ? pending_extra_add + model_off : nullptr,
                d_inject_in ? d_inject_in + inj_off : nullptr, w_norm, d_hc_xn, d_hc_xn_q8);
            gpu::launch_hc_down_silu_inject_q8_t1(
                q_compute, w_down_inject, down_rows, has_inject, d_hc_xn_q8, d_hc_lo_silu,
                d_inject_out ? d_inject_out + inj_off : nullptr);
            if (has_inject) {
                gpu::launch_hc_up_stream_mix_q8_t1<GGMLType::Q6_K>(
                    q_compute, w_up, d_hc_lo_silu, d_hc_xn, mix, mix_q8);
            } else {
                gpu::launch_hc_up_stream_mix_q8_t1<GGMLType::Q8_0>(
                    q_compute, w_up, d_hc_lo_silu, d_hc_xn, mix, mix_q8);
            }
        }
    }

    void qsa_layer_gpu(
            int32_t il,
            Qwen4State & host_state,
            int32_t start_pos,
            int32_t n_tokens,
            bool verify_pair,
            const DebugDumpOpts * dbg = nullptr,
            int32_t tok_off = 0) {
        static constexpr int32_t QSA_PF_CHUNK = 4096;
        if (!verify_pair && tok_off == 0 && n_tokens > QSA_PF_CHUNK) {
            for (int32_t t0 = 0; t0 < n_tokens; t0 += QSA_PF_CHUNK) {
                const int32_t chunk = std::min<int32_t>(QSA_PF_CHUNK, n_tokens - t0);
                qsa_layer_gpu(il, host_state, start_pos + t0, chunk, false, dbg, t0);
            }
            return;
        }
        const auto & dl = d_layers[il];
        const int32_t qi = qsa_layer_index(il);
        const bool prof_dec = opts.profile && (n_tokens == 1);
        const bool prof_pf  = opts.profile && (n_tokens > 1) && !verify_pair;
        const auto t_p0 = std::chrono::steady_clock::now();
        if (n_tokens == 1) {
            constexpr int32_t Q_RAW_ROWS    = N_Q_HEADS * HEAD_DIM * 2;
            constexpr int32_t KV_RAW_ROWS   = N_KV_HEADS * HEAD_DIM;
            constexpr int32_t TOTAL_QKV_ROW = Q_RAW_ROWS + 2 * KV_RAW_ROWS;
            constexpr int32_t TOTAL_IDX_ROW = (IDX_HEADS + 1) * IDX_DIM;

            mm_q8_soa_t1(
                dl.attn_q, D_MODEL, TOTAL_QKV_ROW, d_hc_mixed_q8, d_qsa_qkv_raw);
            bf16_t1(dl.indexer_q_proj, D_MODEL, TOTAL_IDX_ROW, d_hc_mixed, D_MODEL, d_idx_qk_raw, TOTAL_IDX_ROW, 1);

            constexpr size_t Q1_BYTES  = static_cast<size_t>(N_Q_HEADS) * HEAD_DIM * sizeof(float);
            constexpr size_t KV1_BYTES = static_cast<size_t>(N_KV_HEADS) * HEAD_DIM * sizeof(uint16_t);
            constexpr size_t PKG_BYTES = 2 * Q1_BYTES + 2 * KV1_BYTES; // 34816 B

            float *    d_pq = reinterpret_cast<float *>(d_qsa_d2h_pkg);
            float *    d_pg = reinterpret_cast<float *>(d_qsa_d2h_pkg + Q1_BYTES);
            uint16_t * d_pk = reinterpret_cast<uint16_t *>(d_qsa_d2h_pkg + 2 * Q1_BYTES);
            uint16_t * d_pv = reinterpret_cast<uint16_t *>(d_qsa_d2h_pkg + 2 * Q1_BYTES + KV1_BYTES);

            const float * q_full_ptr = d_qsa_qkv_raw;
            const float * k_raw_ptr  = d_qsa_qkv_raw + Q_RAW_ROWS;
            const float * v_raw_ptr  = d_qsa_qkv_raw + Q_RAW_ROWS + KV_RAW_ROWS;
            float *       idx_q_ptr  = d_idx_qk_raw;
            const float * idx_k_ptr  = d_idx_qk_raw + IDX_HEADS * IDX_DIM;

            // QWEN4_NO_QSA_GPU=1 keeps the host round trip. Otherwise a single decode token whose
            // position is still inside the dense range of the selector attends on the GPU over
            // the device KV stage, which this step also writes the new K/V into.
            const bool gpu_qsa = !qsa_gpu_off() && start_pos < std::min(IDX_TOP_K, qsa_stage_rows);

            gpu::launch_qsa_prep_pack_t1(
                q_compute, q_full_ptr, k_raw_ptr, v_raw_ptr,
                dl.attn_q_norm, dl.attn_k_norm,
                d_pq, d_pg, d_pk, d_pv,
                idx_q_ptr, idx_k_ptr,
                dl.indexer_q_norm, dl.indexer_k_norm,
                d_qsa_tail_k_raw[qi], d_qsa_pooled_k[qi],
                start_pos);

            if (gpu_qsa) {
                if (!qsa_stage_sync(host_state, qi, start_pos)) {
                    throw std::runtime_error("the KV stage of the sparse attention could not be prepared "
                                             "(no pinned staging area, or a position beyond the stage)");
                }
                gpu::launch_qsa_kv_fanout_t1(
                    q_compute, d_pk, d_pv, d_qsa_k_stage[qi], d_qsa_v_stage[qi],
                    nullptr, nullptr, start_pos);
                // Only the K/V of the token goes back: the attention itself stays on the GPU.
                q_compute.memcpy(h_io_stage, d_qsa_d2h_pkg + 2 * Q1_BYTES, 2 * KV1_BYTES);
                gpu::launch_qsa_decode_attn_split_t1<>(
                    q_compute, d_pq, d_qsa_k_stage[qi], d_qsa_v_stage[qi],
                    d_qsa_part_o, d_qsa_part_ml, start_pos);
                gpu::launch_qsa_decode_attn_merge_t1<>(
                    q_compute, d_qsa_part_o, d_qsa_part_ml, d_pg, d_qsa_kqv_out, d_qsa_kqv_q8);
                trace.mark(q_compute, "qsa_p", il);
                q_compute.wait_and_throw();
                const auto t_p1 = std::chrono::steady_clock::now();
                qsa_stage_written(qi, start_pos, start_pos + 1);
                if (prof_dec) {
                    st.prof_qsa_proj_ms += std::chrono::duration<double, std::milli>(t_p1 - t_p0).count();
                }

                auto & qsa_st = host_state.qsa[qi];
                std::memcpy(qsa_st.ensure_k_slot(start_pos), h_io_stage, KV1_BYTES);
                std::memcpy(qsa_st.ensure_v_slot(start_pos), h_io_stage + KV1_BYTES, KV1_BYTES);
                if (dbg) {
                    char name[32];
                    std::snprintf(name, sizeof(name), "qsa_kqv-%d", il);
                    dump_gpu_f32_tensor(q_compute, h_io_stage, h_io_bytes, dbg, name,
                                        d_qsa_kqv_out, N_Q_HEADS * HEAD_DIM, 1, 1);
                }
                if (std::getenv("QWEN4_QSA_SELFCHECK")) {
                    // Reference: the host attention over the same host KV cache.
                    std::vector<float> hq(N_Q_HEADS * HEAD_DIM), hg(N_Q_HEADS * HEAD_DIM), ref(N_Q_HEADS * HEAD_DIM);
                    q_compute.memcpy(hq.data(), d_pq, hq.size() * sizeof(float));
                    q_compute.memcpy(hg.data(), d_pg, hg.size() * sizeof(float)).wait_and_throw();
                    std::vector<float> sc_s, sel_s;
                    qsa_sparse_gqa_cpu(qsa_st, start_pos, hq.data(), hg.data(), nullptr, nullptr, ref.data(),
                                       host_state.scratch.idx_scores, host_state.scratch.idx_sel_pos);
                    std::vector<float> got(N_Q_HEADS * HEAD_DIM);
                    q_compute.memcpy(got.data(), d_qsa_kqv_out, got.size() * sizeof(float)).wait_and_throw();
                    double md = 0.0, scale = 0.0;
                    for (size_t i = 0; i < ref.size(); ++i) {
                        md = std::max(md, (double)std::fabs(ref[i] - got[i]));
                        scale = std::max(scale, (double)std::fabs(ref[i]));
                    }
                    std::fprintf(stderr, "QSA_SELFCHECK il=%d pos=%d maxdiff=%.3e scale=%.3e rel=%.3e\n",
                                 il, start_pos, md, scale, md / scale);
                }

                const auto t_p2 = std::chrono::steady_clock::now();
                mm_q8_soa_t1(
                    dl.attn_output, N_Q_HEADS * HEAD_DIM, D_MODEL, d_qsa_kqv_q8, d_block_out);
                trace.mark(q_compute, "qsa_o", il);
                if (prof_dec) {
                    st.prof_qsa_cpu_ms += std::chrono::duration<double, std::milli>(t_p2 - t_p1).count();
                    const auto t_p30 = std::chrono::steady_clock::now();
                    q_compute.wait_and_throw();
                    st.prof_qsa_proj_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_p30).count();
                }
                return;
            }

            q_compute.memcpy(h_io_stage, d_qsa_d2h_pkg, PKG_BYTES);

            const int32_t max_nv = (start_pos + 1) / IDX_KPOOL;
            float * h_sc = reinterpret_cast<float *>(h_io_stage + PKG_BYTES);
            if (max_nv > IDX_TOP_BLOCKS) {
                gpu::launch_qsa_indexer_score(
                    q_compute, idx_q_ptr, d_qsa_pooled_k[qi], d_idx_scores, 1, max_nv);
                q_compute.memcpy(h_sc, d_idx_scores, static_cast<size_t>(max_nv) * sizeof(float));
            }
            trace.mark(q_compute, "qsa_p", il);
            q_compute.wait_and_throw();
            const auto t_p1 = std::chrono::steady_clock::now();
            if (prof_dec) {
                st.prof_qsa_proj_ms += std::chrono::duration<double, std::milli>(t_p1 - t_p0).count();
            }

            const float *    h_q  = reinterpret_cast<const float *>(h_io_stage);
            const float *    h_g  = reinterpret_cast<const float *>(h_io_stage + Q1_BYTES);
            const uint16_t * h_kf = reinterpret_cast<const uint16_t *>(h_io_stage + 2 * Q1_BYTES);
            const uint16_t * h_vf = reinterpret_cast<const uint16_t *>(h_io_stage + 2 * Q1_BYTES + KV1_BYTES);

            auto & qsa_st = host_state.qsa[qi];
            std::memcpy(qsa_st.ensure_k_slot(start_pos), h_kf, KV1_BYTES);
            std::memcpy(qsa_st.ensure_v_slot(start_pos), h_vf, KV1_BYTES);

            const float * sc_ptr = (max_nv > IDX_TOP_BLOCKS) ? h_sc : nullptr;
            const bool park_pool = bridge_on && pool && !pool->suspended();
            if (park_pool) pool->suspend();
            qsa_sparse_gqa_cpu(
                qsa_st, start_pos, h_q, h_g, nullptr, sc_ptr, h_qsa_kqv,
                host_state.scratch.idx_scores, host_state.scratch.idx_sel_pos);
            if (park_pool) pool->resume();
            gpu::quantize_row_q8_1_host(h_qsa_kqv, h_qsa_kqv_q8, N_Q_HEADS * HEAD_DIM);
            if (dbg) {
                char name[32];
                std::snprintf(name, sizeof(name), "qsa_kqv-%d", il);
                dump_host_f32_tensor(dbg, name, h_qsa_kqv, N_Q_HEADS * HEAD_DIM, 1, 1);
            }

            const auto t_p2 = std::chrono::steady_clock::now();
            constexpr size_t Q8_KQV_BYTES = (static_cast<size_t>(N_Q_HEADS) * HEAD_DIM / 32) * sizeof(gpu::BlockQ8_1);
            q_compute.memcpy(d_qsa_kqv_q8, h_qsa_kqv_q8, Q8_KQV_BYTES);
            mm_q8_soa_t1(
                dl.attn_output, N_Q_HEADS * HEAD_DIM, D_MODEL, d_qsa_kqv_q8, d_block_out);
            trace.mark(q_compute, "qsa_o", il);
            if (prof_dec) {
                st.prof_qsa_cpu_ms += std::chrono::duration<double, std::milli>(t_p2 - t_p1).count();
                const auto t_p30 = std::chrono::steady_clock::now();
                q_compute.wait_and_throw();
                st.prof_qsa_proj_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_p30).count();
            }
            return;
        }

        constexpr int32_t Q_RAW_ROWS    = N_Q_HEADS * HEAD_DIM * 2;
        constexpr int32_t KV_RAW_ROWS   = N_KV_HEADS * HEAD_DIM;
        constexpr int32_t TOTAL_QKV_ROW = Q_RAW_ROWS + 2 * KV_RAW_ROWS;

        const float * hc_in = d_hc_mixed + static_cast<size_t>(tok_off) * D_MODEL;
        const gpu::BlockQ8_1 * hc_q8_in = d_hc_mixed_q8 + static_cast<size_t>(tok_off) * (D_MODEL / 32);
        float * blk_out_dst = d_block_out + static_cast<size_t>(tok_off) * D_MODEL;
        mm_q8_soa_batch(
            dl.attn_q, D_MODEL, TOTAL_QKV_ROW, hc_q8_in, d_qsa_qkv_raw, TOTAL_QKV_ROW, n_tokens, verify_pair);
        if (n_tokens >= 64 && !gpu::xmx_disabled()) {
            gpu::launch_matmul_f32_xmx<GGMLType::BF16>(
                q_compute, dl.indexer_q_proj, D_MODEL, IDX_HEADS * IDX_DIM,
                hc_in, d_idx_q, IDX_HEADS * IDX_DIM, n_tokens);
            gpu::launch_matmul_f32_xmx<GGMLType::BF16>(
                q_compute, dl.indexer_k_proj, D_MODEL, IDX_DIM,
                hc_in, d_idx_k_raw, IDX_DIM, n_tokens);
        } else {
            gpu::launch_matmul(q_compute, GGMLType::BF16, dl.indexer_q_proj, D_MODEL, IDX_HEADS * IDX_DIM,
                               hc_in, D_MODEL, d_idx_q, IDX_HEADS * IDX_DIM, n_tokens);
            gpu::launch_matmul(q_compute, GGMLType::BF16, dl.indexer_k_proj, D_MODEL, IDX_DIM,
                               hc_in, D_MODEL, d_idx_k_raw, IDX_DIM, n_tokens);
        }

        const size_t q_bytes  = static_cast<size_t>(n_tokens) * N_Q_HEADS * HEAD_DIM * sizeof(float);
        const size_t kv_bytes = static_cast<size_t>(n_tokens) * KV_RAW_ROWS * sizeof(uint16_t);
        auto & qsa_st         = host_state.qsa[qi];
        auto keep_first_tail = [&] {
            if (verify_pair && start_pos % IDX_KPOOL == IDX_KPOOL - 2) {
                q_compute.memcpy(d_qsa_tail_k_raw[qi] + (IDX_KPOOL - 2) * IDX_DIM,
                                 d_idx_k_raw, IDX_DIM * sizeof(float));
            }
        };

        if (!verify_pair && qsa_dense_fits(start_pos + n_tokens, qsa_stage_rows)) {
            uint16_t * k_cur_dst = d_qsa_k_stage[qi] + static_cast<size_t>(start_pos) * KV_RAW_ROWS;
            uint16_t * v_cur_dst = d_qsa_v_stage[qi] + static_cast<size_t>(start_pos) * KV_RAW_ROWS;

            gpu::launch_qsa_qkv_rope_pack(
                q_compute, d_qsa_qkv_raw, nullptr, nullptr,
                dl.attn_q_norm, dl.attn_k_norm,
                d_qsa_q, d_qsa_gate, k_cur_dst, v_cur_dst,
                start_pos, n_tokens, TOTAL_QKV_ROW,
                d_mrope_tab, mrope_cells, mrope_delta);
            gpu::launch_qsa_indexer_prep(
                q_compute, d_idx_q, d_idx_k_raw,
                dl.indexer_q_norm, dl.indexer_k_norm,
                d_qsa_tail_k_raw[qi], d_qsa_pooled_k[qi],
                start_pos, n_tokens,
                d_mrope_tab, mrope_cells, mrope_delta);
            keep_first_tail();
            sycl::event ev_rope = q_compute.ext_oneapi_submit_barrier();
            (void)ev_rope.get_info<sycl::info::event::command_execution_status>();
            // The history copies below go out on q_dma into the same union as the scratch the
            // previous layer's MoE prefill used: they must not overlap that compute.
            q_compute.wait_and_throw();

            if (start_pos > 0) {
                uint16_t * h_k_past = reinterpret_cast<uint16_t *>(h_io_stage);
                uint16_t * h_v_past = reinterpret_cast<uint16_t *>(h_io_stage + (3 << 20));
                for (int32_t p = 0; p < start_pos; ++p) {
                    std::memcpy(h_k_past + static_cast<size_t>(p) * KV_RAW_ROWS, qsa_st.k_slot(p), KV_RAW_ROWS * sizeof(uint16_t));
                    std::memcpy(h_v_past + static_cast<size_t>(p) * KV_RAW_ROWS, qsa_st.v_slot(p), KV_RAW_ROWS * sizeof(uint16_t));
                }
                const size_t past_bytes = static_cast<size_t>(start_pos) * KV_RAW_ROWS * sizeof(uint16_t);
                q_dma.memcpy(d_qsa_k_stage[qi], h_k_past, past_bytes);
                sycl::event ev_past = q_dma.memcpy(d_qsa_v_stage[qi], h_v_past, past_bytes);
                (void)ev_past.get_info<sycl::info::event::command_execution_status>();
                q_compute.ext_oneapi_submit_barrier({ev_past});
            }

            gpu::launch_qsa_dense_gqa_prefill(
                q_compute, d_qsa_q, d_qsa_gate, d_qsa_k_stage[qi], d_qsa_v_stage[qi],
                d_qsa_kqv_out, d_qsa_kqv_q8, start_pos, n_tokens);
            mm_q8_soa_batch(
                dl.attn_output, N_Q_HEADS * HEAD_DIM, D_MODEL,
                d_qsa_kqv_q8, blk_out_dst, D_MODEL, n_tokens, verify_pair);
            sycl::event ev_out = q_compute.ext_oneapi_submit_barrier();
            (void)ev_out.get_info<sycl::info::event::command_execution_status>();

            uint16_t * h_k_cur = reinterpret_cast<uint16_t *>(h_io_stage + (8 << 20));
            uint16_t * h_v_cur = reinterpret_cast<uint16_t *>(h_io_stage + (8 << 20) + kv_bytes);
            q_dma.ext_oneapi_submit_barrier({ev_rope});
            q_dma.memcpy(h_k_cur, k_cur_dst, kv_bytes);
            q_dma.memcpy(h_v_cur, v_cur_dst, kv_bytes).wait_and_throw();

            const auto tc0 = std::chrono::steady_clock::now();
            for (int32_t t = 0; t < n_tokens; ++t) {
                const int32_t p = start_pos + t;
                std::memcpy(qsa_st.ensure_k_slot(p), h_k_cur + static_cast<size_t>(t) * KV_RAW_ROWS, KV_RAW_ROWS * sizeof(uint16_t));
                std::memcpy(qsa_st.ensure_v_slot(p), h_v_cur + static_cast<size_t>(t) * KV_RAW_ROWS, KV_RAW_ROWS * sizeof(uint16_t));
            }
            if (prof_pf) {
                const auto tc1 = std::chrono::steady_clock::now();
                st.prof_pf_qsa_cpu_ms += std::chrono::duration<double, std::milli>(tc1 - tc0).count();
                q_compute.wait_and_throw();
                st.prof_pf_qsa_proj_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_p0).count()
                                        - std::chrono::duration<double, std::milli>(tc1 - tc0).count();
            }
            // The history came from the host KV cache and the new rows went to both.
            qsa_stage_written(qi, 0, start_pos + n_tokens);
            return;
        }

        // The new K/V rows go to a batch-sized scratch (one row per token, read back below):
        // the per-layer device stage keeps holding the history a decode token attends over.
        gpu::launch_qsa_qkv_rope_pack(
            q_compute, d_qsa_qkv_raw, nullptr, nullptr,
            dl.attn_q_norm, dl.attn_k_norm,
            d_qsa_q, d_qsa_gate, d_qsa_k_scratch, d_qsa_v_scratch,
            start_pos, n_tokens, TOTAL_QKV_ROW);

        gpu::launch_qsa_indexer_prep(
            q_compute, d_idx_q, d_idx_k_raw,
            dl.indexer_q_norm, dl.indexer_k_norm,
            d_qsa_tail_k_raw[qi], d_qsa_pooled_k[qi],
            start_pos, n_tokens);
        keep_first_tail();

        // Sparse prefill on the GPU (QWEN4_PF_CPU_ATTN=1: on the host). The chunk's rows go to
        // the host cache, which stays the source of truth, and to the device KV: the VRAM stage
        // below qsa_stage_rows, the pinned host pages above. Then, idx_score_chunk tokens at a
        // time: indexer scores, per-token block selection, split attention and gated merge.
        static const bool pf_cpu_attn = std::getenv("QWEN4_PF_CPU_ATTN") != nullptr;
        if (!verify_pair && !pf_cpu_attn) {
            uint16_t * h_kf = reinterpret_cast<uint16_t *>(h_io_stage);
            uint16_t * h_vf = reinterpret_cast<uint16_t *>(h_io_stage + kv_bytes);
            q_compute.memcpy(h_kf, d_qsa_k_scratch, kv_bytes);
            q_compute.memcpy(h_vf, d_qsa_v_scratch, kv_bytes);
            q_compute.wait_and_throw();
            const auto t_a0 = std::chrono::steady_clock::now();
            if (prof_pf) st.prof_pf_qsa_proj_ms += std::chrono::duration<double, std::milli>(t_a0 - t_p0).count();
            for (int32_t t = 0; t < n_tokens; ++t) {
                const int32_t p = start_pos + t;
                std::memcpy(qsa_st.ensure_k_slot(p), h_kf + static_cast<size_t>(t) * KV_RAW_ROWS, KV_RAW_ROWS * sizeof(uint16_t));
                std::memcpy(qsa_st.ensure_v_slot(p), h_vf + static_cast<size_t>(t) * KV_RAW_ROWS, KV_RAW_ROWS * sizeof(uint16_t));
            }
            if (!qsa_kv_sync(host_state, qi, start_pos)) throw std::runtime_error("QSA prefill: KV history sync failed");
            const int32_t stage_end = std::min(start_pos + n_tokens, qsa_stage_rows);
            if (stage_end > start_pos) {
                const size_t rows_bytes = static_cast<size_t>(stage_end - start_pos) * KV_RAW_ROWS * sizeof(uint16_t);
                q_compute.memcpy(d_qsa_k_stage[qi] + static_cast<size_t>(start_pos) * KV_RAW_ROWS, d_qsa_k_scratch, rows_bytes);
                q_compute.memcpy(d_qsa_v_stage[qi] + static_cast<size_t>(start_pos) * KV_RAW_ROWS, d_qsa_v_scratch, rows_bytes);
                qsa_stage_written(qi, start_pos, stage_end);
            }
            if (!qsa_kv_sync(host_state, qi, start_pos + n_tokens)) throw std::runtime_error("QSA prefill: KV page sync failed");

            gpu::QsaKvSource kv{};
            kv.k_stage = d_qsa_k_stage[qi]; kv.v_stage = d_qsa_v_stage[qi];
            kv.stage_rows = qsa_stage_rows;
            kv.k_pages = d_qsa_k_pages[qi]; kv.v_pages = d_qsa_v_pages[qi];
            kv.i8_pages = kv_i8_on;
            kv.v4_pages = kv_v4_on;
            kv.vram_rows_dev = d_qsa_vram_rows;
            static const bool pf_hcache_on = std::getenv("QWEN4_NO_PF_HCACHE") == nullptr;
            if (pf_hcache_on && qsa_hc_blocks > 0 && !hcache_off()) {
                kv = with_hcache(kv, qi);
            }
            constexpr size_t QROW = static_cast<size_t>(N_Q_HEADS) * HEAD_DIM;
            for (int32_t c0 = 0; c0 < n_tokens; c0 += idx_score_chunk) {
                const int32_t cnt = std::min(idx_score_chunk, n_tokens - c0);
                const int32_t max_nv = (start_pos + c0 + cnt) / IDX_KPOOL;
                if (max_nv > IDX_TOP_BLOCKS) {
                    static const bool no_idx_xmx = std::getenv("QWEN4_NO_IDX_XMX") != nullptr;
                    if (!no_idx_xmx && cnt >= 16 && max_nv >= 2048 && !gpu::xmx_disabled()) {
                        gpu::launch_qsa_indexer_score_xmx(
                            q_compute, d_idx_q + static_cast<size_t>(c0) * IDX_HEADS * IDX_DIM,
                            d_qsa_pooled_k[qi], d_idx_scores, cnt, max_nv);
                    } else {
                        gpu::launch_qsa_indexer_score(
                            q_compute, d_idx_q + static_cast<size_t>(c0) * IDX_HEADS * IDX_DIM,
                            d_qsa_pooled_k[qi], d_idx_scores, cnt, max_nv);
                    }
                }
                gpu::launch_qsa_select_blocks_radix<1>(
                    q_compute, d_idx_scores, max_nv, d_pf_sel_blocks, d_pf_sel_pos, d_pf_sel_n,
                    start_pos + c0, nullptr, cnt);
                if (kv.cache_blocks > 0) {
                    gpu::launch_qsa_host_cache_fill_pf(
                        q_compute, d_pf_sel_blocks, cnt, start_pos + c0, kv,
                        d_qsa_hc_k[qi], d_qsa_hc_v[qi], d_qsa_hc_tags[qi]);
                }
                gpu::launch_qsa_attn_sel_v3<0, PF_ATTN_SPLITS, gpu::QSA_SPARSE_TILE>(
                    q_compute, d_qsa_q + static_cast<size_t>(c0) * QROW, nullptr, kv,
                    d_pf_sel_pos, d_pf_sel_n, d_pf_part_o, d_pf_part_ml, cnt);
                gpu::launch_qsa_attn_merge_v2<0, PF_ATTN_SPLITS>(
                    q_compute, d_pf_part_o, d_pf_part_ml, d_qsa_gate + static_cast<size_t>(c0) * QROW, nullptr,
                    d_qsa_kqv_out + static_cast<size_t>(c0) * QROW,
                    d_qsa_kqv_q8 + static_cast<size_t>(c0) * (QROW / 32), cnt);
            }
            if (prof_pf) {
                q_compute.wait_and_throw();
                st.prof_pf_qsa_cpu_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_a0).count();
            }
            const auto t_a1 = std::chrono::steady_clock::now();
            // QWEN4_PF_ATTN_CHECK=1: compare the chunk's gated attention with the host path.
            static const bool pf_attn_check = std::getenv("QWEN4_PF_ATTN_CHECK") != nullptr;
            if (pf_attn_check) {
                std::vector<float> hq(static_cast<size_t>(n_tokens) * QROW), hg(hq.size()), got(hq.size()), ref(hq.size());
                q_compute.memcpy(hq.data(), d_qsa_q, hq.size() * sizeof(float));
                q_compute.memcpy(hg.data(), d_qsa_gate, hg.size() * sizeof(float));
                q_compute.memcpy(got.data(), d_qsa_kqv_out, got.size() * sizeof(float));
                q_compute.wait_and_throw();
                std::vector<float> sc;
                for (int32_t c0 = 0; c0 < n_tokens; c0 += idx_score_chunk) {
                    const int32_t cnt = std::min(idx_score_chunk, n_tokens - c0);
                    const int32_t max_nv = (start_pos + c0 + cnt) / IDX_KPOOL;
                    if (max_nv > IDX_TOP_BLOCKS) {
                        gpu::launch_qsa_indexer_score(
                            q_compute, d_idx_q + static_cast<size_t>(c0) * IDX_HEADS * IDX_DIM,
                            d_qsa_pooled_k[qi], d_idx_scores, cnt, max_nv);
                        sc.resize(static_cast<size_t>(cnt) * max_nv);
                        q_compute.memcpy(sc.data(), d_idx_scores, sc.size() * sizeof(float)).wait_and_throw();
                    }
                    qsa_sparse_gqa_prefill_cpu(
                        qsa_st, start_pos + c0, cnt, hq.data() + static_cast<size_t>(c0) * QROW,
                        hg.data() + static_cast<size_t>(c0) * QROW, max_nv > IDX_TOP_BLOCKS ? sc.data() : nullptr,
                        max_nv, ref.data() + static_cast<size_t>(c0) * QROW);
                }
                double dot = 0, na = 0, nb = 0, md = 0, mr = 0;
                for (size_t i = 0; i < got.size(); ++i) {
                    dot += double(got[i]) * ref[i]; na += double(got[i]) * got[i]; nb += double(ref[i]) * ref[i];
                    md = std::max(md, std::fabs(double(got[i]) - ref[i])); mr = std::max(mr, std::fabs(double(ref[i])));
                }
                std::fprintf(stderr, "PFATTNCHECK qi=%d pos=%d n=%d cos=%.9f maxdiff=%.3g maxref=%.3g\n",
                             qi, start_pos, n_tokens, dot / std::sqrt(std::max(na * nb, 1e-300)), md, mr);
            }
            mm_q8_soa_batch(
                dl.attn_output, N_Q_HEADS * HEAD_DIM, D_MODEL, d_qsa_kqv_q8, blk_out_dst, D_MODEL, n_tokens, false);
            if (prof_pf) {
                q_compute.wait_and_throw();
                st.prof_pf_qsa_proj_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_a1).count();
            }
            return;
        }

        float *    h_q   = reinterpret_cast<float *>(h_io_stage);
        float *    h_g   = reinterpret_cast<float *>(h_io_stage + q_bytes);
        uint16_t * h_kf  = reinterpret_cast<uint16_t *>(h_io_stage + 2 * q_bytes);
        uint16_t * h_vf  = reinterpret_cast<uint16_t *>(h_io_stage + 2 * q_bytes + kv_bytes);
        float *    h_kqv = reinterpret_cast<float *>(h_io_stage + 2 * q_bytes + 2 * kv_bytes);
        float *    h_sc  = reinterpret_cast<float *>(h_io_stage + 3 * q_bytes + 2 * kv_bytes);

        q_compute.memcpy(h_q,  d_qsa_q,       q_bytes);
        q_compute.memcpy(h_g,  d_qsa_gate,    q_bytes);
        q_compute.memcpy(h_kf, d_qsa_k_scratch, kv_bytes);
        q_compute.memcpy(h_vf, d_qsa_v_scratch, kv_bytes);
        q_compute.wait_and_throw();
        const auto t_p1 = std::chrono::steady_clock::now();
        if (prof_pf) {
            st.prof_pf_qsa_proj_ms += std::chrono::duration<double, std::milli>(t_p1 - t_p0).count();
        }

        for (int32_t t = 0; t < n_tokens; ++t) {
            const int32_t p = start_pos + t;
            std::memcpy(qsa_st.ensure_k_slot(p), h_kf + static_cast<size_t>(t) * KV_RAW_ROWS, KV_RAW_ROWS * sizeof(uint16_t));
            std::memcpy(qsa_st.ensure_v_slot(p), h_vf + static_cast<size_t>(t) * KV_RAW_ROWS, KV_RAW_ROWS * sizeof(uint16_t));
        }

        for (int32_t c0 = 0; c0 < n_tokens; c0 += idx_score_chunk) {
            const int32_t cnt = std::min(idx_score_chunk, n_tokens - c0);
            const int32_t max_nv = (start_pos + c0 + cnt) / IDX_KPOOL;
            if (max_nv > IDX_TOP_BLOCKS) {
                gpu::launch_qsa_indexer_score(
                    q_compute,
                    d_idx_q + static_cast<size_t>(c0) * IDX_HEADS * IDX_DIM,
                    d_qsa_pooled_k[qi], d_idx_scores, cnt, max_nv);
                q_compute.memcpy(h_sc, d_idx_scores,
                                 static_cast<size_t>(cnt) * max_nv * sizeof(float)).wait_and_throw();
            }
            if (verify_pair) {
                const bool park_pool = bridge_on && pool && !pool->suspended();
                if (park_pool) pool->suspend();
                for (int32_t t = 0; t < cnt; ++t) {
                    const size_t off = static_cast<size_t>(c0 + t) * (N_Q_HEADS * HEAD_DIM);
                    qsa_sparse_gqa_cpu(
                        qsa_st, start_pos + c0 + t, h_q + off, h_g + off, nullptr,
                        max_nv > IDX_TOP_BLOCKS ? h_sc + static_cast<size_t>(t) * max_nv : nullptr,
                        h_kqv + off, host_state.scratch.idx_scores, host_state.scratch.idx_sel_pos);
                }
                if (park_pool) pool->resume();
            } else {
                qsa_sparse_gqa_prefill_cpu(
                    qsa_st, start_pos + c0, cnt,
                    h_q + static_cast<size_t>(c0) * (N_Q_HEADS * HEAD_DIM),
                    h_g + static_cast<size_t>(c0) * (N_Q_HEADS * HEAD_DIM),
                    (max_nv > IDX_TOP_BLOCKS) ? h_sc : nullptr, max_nv,
                    h_kqv + static_cast<size_t>(c0) * (N_Q_HEADS * HEAD_DIM));
            }
        }

        auto * h_kqv_q8_ptr = reinterpret_cast<gpu::BlockQ8_1 *>(h_io_stage);
        constexpr int32_t KQV_BLKS = (N_Q_HEADS * HEAD_DIM) / 32;
        #pragma omp parallel for schedule(static) if(n_tokens >= 4)
        for (int32_t t = 0; t < n_tokens; ++t) {
            gpu::quantize_row_q8_1_host(
                h_kqv + static_cast<size_t>(t) * (N_Q_HEADS * HEAD_DIM),
                h_kqv_q8_ptr + static_cast<size_t>(t) * KQV_BLKS,
                N_Q_HEADS * HEAD_DIM);
        }
        const auto t_p2 = std::chrono::steady_clock::now();
        if (prof_pf) {
            st.prof_pf_qsa_cpu_ms += std::chrono::duration<double, std::milli>(t_p2 - t_p1).count();
        }
        const size_t kqv_q8_bytes = static_cast<size_t>(n_tokens) * KQV_BLKS * sizeof(gpu::BlockQ8_1);
        q_compute.memcpy(d_qsa_kqv_q8, h_kqv_q8_ptr, kqv_q8_bytes).wait_and_throw();
        mm_q8_soa_batch(
            dl.attn_output, N_Q_HEADS * HEAD_DIM, D_MODEL, d_qsa_kqv_q8, blk_out_dst, D_MODEL, n_tokens, verify_pair);
        if (prof_pf) {
            q_compute.wait_and_throw();
            st.prof_pf_qsa_proj_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_p2).count();
        }
    }

    template <int NT = 1>
    bool moe_decode_layer(
            int32_t il,
            int32_t & pending_promo_il,
            int32_t & pending_promo_e,
            bool fuse_cpu_add) {
        const auto & dl = d_layers[il];
        const auto & lw = weights->layers[il];
        const bool prof = opts.profile && NT == 1;

        // 0. Sync any completed Strata promotions into host/device routing table inside router kernel
        poll_promotions();
        if (slot_ptrs_full_sync_needed) {
            q_compute.memcpy(d_slot_ptrs, h_slot_ptrs, static_cast<size_t>(N_LAYERS) * N_EXPERTS * sizeof(uint8_t *));
            slot_ptrs_full_sync_needed = false;
            decode_ptr_updates.count = 0;
        }

        // 1. Router -> GPU Strata lookup -> D2H ctrl_pkg -> Fused Shared Expert + Indirect GPU Hits!
        const auto tm0 = std::chrono::steady_clock::now();
        gpu::launch_matmul(q_compute, GGMLType::F32, dl.ffn_gate_inp, D_MODEL, N_EXPERTS + 1,
                           d_hc_mixed, D_MODEL, d_moe_logits, N_EXPERTS + 1, NT);
        trace.mark(q_compute, "rt", il);
        gpu::launch_moe_router_top8_strata_t1<NT>(
            q_compute, d_moe_logits, d_hc_mixed,
            d_slot_ptrs, il, decode_ptr_updates,
            d_hit_plan, d_moe_ctrl_pkg);
        decode_ptr_updates.count = 0;
        constexpr size_t CTRL_BYTES = gpu::CTRL_PKG_HDR_BYTES + D_MODEL * sizeof(float);
        sycl::event ev_d2h = q_compute.memcpy(h_ctrl_pkg, d_moe_ctrl_pkg, NT * CTRL_BYTES);
        trace.mark(q_compute, "rt2", il);

        moe_hit_gate_up<NT>(dl.ffn_gate_shexp, dl.ffn_up_shexp, d_hit_plan, d_hc_mixed_q8, d_shexp_hidden_q8, d_hit_hidden_q8);
        moe_hit_down<NT>(dl.ffn_down_shexp, d_shexp_hidden_q8, d_moe_logits + N_EXPERTS, d_hit_plan, d_hit_hidden_q8, d_block_out);
        trace.mark(q_compute, "moe_g", il);

        double promo_ms = 0.0;
        if (pending_promo_il >= 0) {
            const auto tp0 = std::chrono::steady_clock::now();
            GpuTracer::HostTimer ht(trace, "h_promo");
            trigger_decode_promotion(pending_promo_il, pending_promo_e, il);
            pending_promo_il = -1;
            pending_promo_e  = -1;
            promo_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tp0).count();
            if (prof) st.prof_moe_promo_ms += promo_ms;
        }

        // Single flush on q_compute: GPU executes router + D2H + shexp + all indirect hits while CPU promotes
        sycl::event ev_flush = q_compute.ext_oneapi_submit_barrier();
        (void)ev_flush.get_info<sycl::info::event::command_execution_status>();
        const auto td0 = std::chrono::steady_clock::now();
        {
            GpuTracer::HostTimer ht(trace, "h_d2hwt");
            ev_d2h.wait_and_throw();
        }
        const auto td1 = std::chrono::steady_clock::now();
        if (prof) {
            const double d2h_ms = std::chrono::duration<double, std::milli>(td1 - td0).count();
            st.prof_moe_d2h_sync_ms += d2h_ms;
            st.prof_moe_router_shexp_ms += std::max(0.0, std::chrono::duration<double, std::milli>(td1 - tm0).count() - d2h_ms - promo_ms);
            const auto tg0 = std::chrono::steady_clock::now();
            q_compute.wait_and_throw();
            st.prof_moe_gpu_hits_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tg0).count();
        }
        const auto tc0 = std::chrono::steady_clock::now();

        bool had_cpu = false;
        for (int32_t row = 0; row < NT; ++row) {
            const uint8_t * pkg = h_ctrl_pkg + row * CTRL_BYTES;
            const int32_t * h_idx    = reinterpret_cast<const int32_t *>(pkg);
            const int32_t   n_hits   = reinterpret_cast<const int32_t *>(pkg + 64)[0];
            const int32_t   n_misses = reinterpret_cast<const int32_t *>(pkg + 68)[0];
            const int32_t * miss_ids = reinterpret_cast<const int32_t *>(pkg + 72);
            const float *   miss_w   = reinterpret_cast<const float *>(pkg + 104);
            const float *   all_w_row = reinterpret_cast<const float *>(pkg + 32);
            const float *   h_xin    = reinterpret_cast<const float *>(pkg + gpu::CTRL_PKG_HDR_BYTES);
            float *         h_cout   = h_decode_cout + row * D_MODEL;

            if (routing_dump) {
                std::fprintf(routing_dump, "%llu %d %d", static_cast<unsigned long long>(current_fwd_id), il, row);
                for (int k = 0; k < N_EXPERTS_USED; ++k) std::fprintf(routing_dump, " %d", h_idx[k]);
                for (int k = 0; k < N_EXPERTS_USED; ++k) std::fprintf(routing_dump, " %.6g", all_w_row[k]);
                std::fprintf(routing_dump, " | h %d m %d", n_hits, n_misses);
                for (int m = 0; m < n_misses; ++m) std::fprintf(routing_dump, " %d", miss_ids[m]);
                std::fprintf(routing_dump, "\n");
            }

            // 2. Record LRU/LFU stats for GPU hits + miss frequencies
            st.moe_lookups += N_EXPERTS_USED;
            st.moe_hits    += n_hits;
            st.moe_misses  += n_misses;

            for (int k = 0; k < N_EXPERTS_USED; ++k) {
                const int32_t e = h_idx[k];
                bool is_miss = false;
                for (int m = 0; m < n_misses; ++m) {
                    if (miss_ids[m] == e) {
                        is_miss = true;
                        break;
                    }
                }
                if (is_miss) {
                    ++miss_freq[il][e]; ++profile_counts[il][e];
                } else {
                    const int32_t s = slot_of[il][e];
                    if (s >= 0) {
                        slots[s].last_use_fwd = current_fwd_id;
                        slots[s].freq = std::min<uint32_t>(slots[s].freq + 1, 16);
                    }
                }
            }

            // 3. Execute CPU misses concurrently with GPU shexp+hits & defer Strata promotion
            if (n_misses > 0) {
                std::memset(h_cout, 0, D_MODEL * sizeof(float));
                {
                    GpuTracer::HostTimer ht(trace, "h_cpumiss");
                    moe_cpu_subset_f32(lw, h_xin, miss_ids, miss_w, n_misses, h_cout);
                }
                const auto tc1 = std::chrono::steady_clock::now();
                trace.host_us("h_nmiss", static_cast<double>(n_misses));
                if (trace.recording) ++trace.miss_rows;
                if (prof) {
                    st.prof_moe_cpu_misses_ms += std::chrono::duration<double, std::milli>(tc1 - tc0).count();
                }

                // Pick highest-frequency miss not yet in cache; defer pack+DMA to next GPU router window
                int32_t best_e = miss_ids[0];
                uint32_t best_f = miss_freq[il][best_e];
                for (int m = 1; m < n_misses; ++m) {
                    const int32_t em = miss_ids[m];
                    if (slot_of[il][em] < 0 && (slot_of[il][best_e] >= 0 || miss_freq[il][em] > best_f)) {
                        best_e = em;
                        best_f = miss_freq[il][em];
                    }
                }
                if (pending_promo_il < 0 || best_f > miss_freq[pending_promo_il][pending_promo_e]) {
                    pending_promo_il = il;
                    pending_promo_e  = best_e;
                }

                float * cpu_out = d_cpu_moe_out + row * D_MODEL;
                q_compute.memcpy(cpu_out, h_cout, D_MODEL * sizeof(float));
                if (!fuse_cpu_add) {
                    gpu::launch_vec_add_f32(q_compute, d_block_out + row * D_MODEL, cpu_out, D_MODEL);
                }
                if (prof) {
                    const auto ta0 = std::chrono::steady_clock::now();
                    q_compute.wait_and_throw();
                    st.prof_moe_cpu_misses_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - ta0).count();
                }
                had_cpu = true;
            }
        }
        trace.mark(q_compute, "moe_c", il);
        trace.host_us("h_moe_rest", std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - tc0).count());
        return had_cpu;
    }

    // Host half of a decode MoE layer whose routing package has landed in h_g_pkg[il]:
    // bookkeeping, the CPU experts into the pinned rows, and the best promotion candidate.
    void moe_host_service(int32_t il, int32_t & pending_promo_il, int32_t & pending_promo_e) {
        moe_host_service_pkg(il, 0, h_g_pkg[il], h_g_rows[il], pending_promo_il, pending_promo_e);
    }

    // The same for one routing package of one token row (`rows` receives that row's CPU experts).
    void moe_host_service_pkg(int32_t il, int32_t row, const uint8_t * pkg, float * rows,
                              int32_t & pending_promo_il, int32_t & pending_promo_e, bool compute = true) {
        const auto & lw = weights->layers[il];
        const auto tc0 = std::chrono::steady_clock::now();
        const int32_t * h_idx    = reinterpret_cast<const int32_t *>(pkg);
        const int32_t   n_hits   = reinterpret_cast<const int32_t *>(pkg + 64)[0];
        const int32_t   n_misses = reinterpret_cast<const int32_t *>(pkg + 68)[0];
        const int32_t * miss_ids = reinterpret_cast<const int32_t *>(pkg + 72);
        const float *   miss_w   = reinterpret_cast<const float *>(pkg + 104);
        const float *   all_w_row = reinterpret_cast<const float *>(pkg + 32);
        const float *   h_xin    = reinterpret_cast<const float *>(pkg + gpu::CTRL_PKG_HDR_BYTES);

        if (routing_dump) {
            std::fprintf(routing_dump, "%llu %d %d", static_cast<unsigned long long>(current_fwd_id), il, row);
            for (int32_t k = 0; k < N_EXPERTS_USED; ++k) std::fprintf(routing_dump, " %d", h_idx[k]);
            for (int32_t k = 0; k < N_EXPERTS_USED; ++k) std::fprintf(routing_dump, " %.6g", all_w_row[k]);
            std::fprintf(routing_dump, " | h %d m %d", n_hits, n_misses);
            for (int32_t m = 0; m < n_misses; ++m) std::fprintf(routing_dump, " %d", miss_ids[m]);
            std::fprintf(routing_dump, "\n");
        }

        st.moe_lookups += N_EXPERTS_USED;
        st.moe_hits    += n_hits;
        st.moe_misses  += n_misses;

        for (int32_t k = 0; k < N_EXPERTS_USED; ++k) {
            const int32_t e = h_idx[k];
            bool is_miss = false;
            for (int32_t m = 0; m < n_misses; ++m) {
                if (miss_ids[m] == e) {
                    is_miss = true;
                    break;
                }
            }
            if (is_miss) {
                ++miss_freq[il][e]; ++profile_counts[il][e];
            } else {
                const int32_t s = slot_of[il][e];
                if (s >= 0) {
                    slots[s].last_use_fwd = current_fwd_id;
                    slots[s].freq = std::min<uint32_t>(slots[s].freq + 1, 16);
                }
            }
        }

        if (compute) {
            if (n_misses > 0) {
                std::memset(rows, 0, D_MODEL * sizeof(float));
                GpuTracer::HostTimer ht(trace, "h_cpumiss");
                const auto tc1 = std::chrono::steady_clock::now();
                moe_cpu_subset_f32(lw, h_xin, miss_ids, miss_w, n_misses, rows);
                const int32_t bin = n_misses >= 3 ? 2 : n_misses - 1;
                st.moe_cpu_us[bin] += std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - tc1).count();
                ++st.moe_cpu_n[bin];
            }
        }
        if (n_misses > 0) {
            trace.host_us("h_nmiss", static_cast<double>(n_misses));
            if (trace.recording) ++trace.miss_rows;

            // Highest-frequency miss not yet in cache; the swap is packed at the next launch.
            int32_t best_e = miss_ids[0];
            uint32_t best_f = miss_freq[il][best_e];
            for (int32_t m = 1; m < n_misses; ++m) {
                const int32_t em = miss_ids[m];
                if (slot_of[il][em] < 0 && (slot_of[il][best_e] >= 0 || miss_freq[il][em] > best_f)) {
                    best_e = em;
                    best_f = miss_freq[il][em];
                }
            }
            if (pending_promo_il < 0 || best_f > miss_freq[pending_promo_il][pending_promo_e]) {
                pending_promo_il = il;
                pending_promo_e  = best_e;
            }
        }
        trace.host_us("h_moe", static_cast<double>(std::chrono::duration<double, std::micro>(
                                     std::chrono::steady_clock::now() - tc0).count()));
    }

    void moe_prefill_layer(int32_t il, int32_t n_tokens) {
        flush_promotions();
        const auto & dl = d_layers[il];
        const auto & lw = weights->layers[il];
        const bool prof = opts.profile;
        const auto tr0 = std::chrono::steady_clock::now();

        // 1. Fused router (256 experts + 1 shared gate) -> top8 -> DP4A Shared Expert
        if (n_tokens >= 64 && !gpu::xmx_disabled()) {
            gpu::launch_matmul_f32_xmx<GGMLType::F32>(
                q_compute, dl.ffn_gate_inp, D_MODEL, N_EXPERTS + 1,
                d_hc_mixed, d_moe_logits, N_EXPERTS + 1, n_tokens);
        } else {
            gpu::launch_matmul(q_compute, GGMLType::F32, dl.ffn_gate_inp, D_MODEL, N_EXPERTS + 1,
                               d_hc_mixed, D_MODEL, d_moe_logits, N_EXPERTS + 1, n_tokens);
        }
        gpu::launch_moe_router_top8_pack_ctrl(
            q_compute, d_moe_logits, nullptr, d_top_idx, d_top_w, nullptr,
            n_tokens, N_EXPERTS + 1, d_shexp_gate_logit);
        sycl::event ev_router = q_compute.ext_oneapi_submit_barrier();

        gpu::launch_matmul_q8_1_batch<GGMLType::Q8_0>(
            q_compute, dl.ffn_gate_shexp, D_MODEL, D_FF_SHEXP, d_hc_mixed_q8, d_pf_shexp_gate, D_FF_SHEXP, n_tokens);
        gpu::launch_matmul_q8_1_batch<GGMLType::Q8_0>(
            q_compute, dl.ffn_up_shexp,   D_MODEL, D_FF_SHEXP, d_hc_mixed_q8, d_pf_shexp_up,   D_FF_SHEXP, n_tokens);
        gpu::launch_swiglu_quantize_q8_1_batch(q_compute, d_pf_shexp_gate, d_pf_shexp_up, d_pf_shexp_hidden_q8, D_FF_SHEXP, n_tokens);
        gpu::launch_matmul_q8_1_batch<GGMLType::Q8_0>(
            q_compute, dl.ffn_down_shexp, D_FF_SHEXP, D_MODEL, d_pf_shexp_hidden_q8, d_pf_shexp_out, D_MODEL, n_tokens);
        gpu::launch_shexp_gate_scale(q_compute, d_shexp_gate_logit, d_pf_shexp_out, d_block_out, n_tokens);
        sycl::event ev_shexp_flush = q_compute.ext_oneapi_submit_barrier();
        (void)ev_shexp_flush.get_info<sycl::info::event::command_execution_status>();

        const size_t off_w       = align_up(static_cast<size_t>(n_tokens) * N_EXPERTS_USED * sizeof(int32_t), 64);
        const size_t off_x       = align_up(off_w + static_cast<size_t>(n_tokens) * N_EXPERTS_USED * sizeof(float), 64);
        const size_t x_bytes     = static_cast<size_t>(n_tokens) * D_MODEL * sizeof(float);
        const size_t off_cpu_acc = align_up(off_x + x_bytes, 64);

        int32_t * h_top_idx  = reinterpret_cast<int32_t *>(h_io_stage);
        float *   h_top_w    = reinterpret_cast<float *>(h_io_stage + off_w);
        float *   h_x_cpu    = reinterpret_cast<float *>(h_io_stage + off_x);
        float *   h_cpu_acc  = reinterpret_cast<float *>(h_io_stage + off_cpu_acc);

        q_dma.ext_oneapi_submit_barrier({ev_router});
        q_dma.memcpy(h_top_idx, d_top_idx, static_cast<size_t>(n_tokens) * N_EXPERTS_USED * sizeof(int32_t));
        q_dma.memcpy(h_top_w,   d_top_w,   static_cast<size_t>(n_tokens) * N_EXPERTS_USED * sizeof(float));
        sycl::event ev_top = q_dma.ext_oneapi_submit_barrier();
        sycl::event ev_x   = q_dma.memcpy(h_x_cpu, d_hc_mixed, x_bytes);
        (void)ev_x.get_info<sycl::info::event::command_execution_status>();

        if (prof) {
            ev_shexp_flush.wait_and_throw();
            st.prof_pf_moe_r_sh_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tr0).count();
        }
        ev_top.wait_and_throw();

        // 2. Bucket tokens by routed expert
        struct BucketEntry { int32_t tok; int32_t slot; };
        std::array<std::vector<BucketEntry>, N_EXPERTS> buckets;
        for (int32_t t = 0; t < n_tokens; ++t) {
            for (int32_t k = 0; k < N_EXPERTS_USED; ++k) {
                const int32_t e = h_top_idx[t * N_EXPERTS_USED + k];
                if (e >= 0 && e < N_EXPERTS) {
                    buckets[e].push_back({t, k});
                }
            }
        }

        const int32_t total_slots = static_cast<int32_t>(slots.size());
        const int32_t layer_quota = (total_slots / N_LAYERS) + (il < (total_slots % N_LAYERS) ? 1 : 0);
        const int32_t free_quota  = (n_free_slots > 0 && layer_cached_cnt[il] < layer_quota)
                                    ? std::min(n_free_slots, layer_quota - layer_cached_cnt[il]) : 0;
        static const int32_t thresh_env = [] {
            const char * v = std::getenv("QWEN4_PF_STREAM_THRESH");
            return v ? std::atoi(v) : 0;
        }();
        int32_t stream_thresh = (thresh_env > 0) ? thresh_env : 24;
        // Dynamic per-layer GPU/CPU split when no fixed positive QWEN4_PF_STREAM_THRESH is set:
        // balance GPU streaming (PCIe + INT8 XMX) against 6C AVX-512 CPU MoE so neither waits.
        if (thresh_env <= 0 && opts.vram_cache_mb > 0 && n_tokens >= 256) {
            std::vector<int32_t> uncached_m;
            uncached_m.reserve(N_EXPERTS);
            for (int32_t e = 0; e < N_EXPERTS; ++e) {
                const int32_t m = static_cast<int32_t>(buckets[e].size());
                if (m > 0 && slot_of[il][e] < 0) uncached_m.push_back(m);
            }
            if (!uncached_m.empty()) {
                std::sort(uncached_m.begin(), uncached_m.end(), std::greater<int32_t>());
                // Empirical cost model (ms) calibrated with PFDBG on Arc A750 + Ryzen 5 7500F AVX-512:
                // previous 0.025+0.0042*m underestimated CPU cost by ~2.5x, leaving 3.0s cpu_tail on 15K prefill.
                const double c_scale = pf_cpu_cost_scale;
                double t_cpu = 0.0;
                for (int32_t m : uncached_m) t_cpu += (0.060 + 0.0105 * static_cast<double>(m)) * c_scale;
                double t_gpu = 0.0;
                size_t split = 0;
                while (split < uncached_m.size() && uncached_m[split] >= 16) {
                    const double m = static_cast<double>(uncached_m[split]);
                    const double g_cost = 0.080 + 0.0006 * m;
                    const double c_cost = (0.060 + 0.0105 * m) * c_scale;
                    if (t_gpu + g_cost > t_cpu - c_cost && split > 0) break;
                    t_gpu += g_cost;
                    t_cpu -= c_cost;
                    ++split;
                }
                stream_thresh = (split < uncached_m.size()) ? (uncached_m[split] + 1) : 16;
                if (stream_thresh < 16) stream_thresh = 16;
            }
        }

        struct BucketPlan { int32_t exp; int32_t offset; int32_t count; uint8_t * gpu_ptr; };
        struct StreamCand { int32_t exp; int32_t count; };
        std::vector<BucketPlan> cached_plans, stream_plans;
        std::vector<StreamCand> stream_cands;
        std::vector<CpuMoEBucket> cpu_buckets;
        std::vector<int32_t> all_toks, all_slots, cpu_toks, cpu_slots;
        std::vector<uint8_t> gpu_slot_mask(static_cast<size_t>(n_tokens), 0);
        all_toks.reserve(static_cast<size_t>(n_tokens) * N_EXPERTS_USED);
        all_slots.reserve(static_cast<size_t>(n_tokens) * N_EXPERTS_USED);

        auto append_gpu_bucket = [&](int32_t e, std::vector<BucketPlan> & vec, uint8_t * gptr) {
            const int32_t off = static_cast<int32_t>(all_toks.size());
            const int32_t cnt = static_cast<int32_t>(buckets[e].size());
            for (const auto & be : buckets[e]) {
                all_toks.push_back(be.tok);
                all_slots.push_back(be.slot);
                gpu_slot_mask[be.tok] |= static_cast<uint8_t>(1u << be.slot);
            }
            vec.push_back({e, off, cnt, gptr});
        };

        std::vector<StreamCand> uncached_cands;
        uncached_cands.reserve(N_EXPERTS);
        for (int32_t e = 0; e < N_EXPERTS; ++e) {
            if (buckets[e].empty()) continue;
            const int32_t m = static_cast<int32_t>(buckets[e].size());
            const int32_t s = slot_of[il][e];
            if (s >= 0 && slots[s].state == SlotState::READY) {
                slots[s].last_use_fwd = current_fwd_id;
                slots[s].freq = std::min<uint32_t>(slots[s].freq + 1, 16);
                append_gpu_bucket(e, cached_plans, slots[s].ptr);
                ++st.prefill_gpu_experts;
            } else {
                uncached_cands.push_back({e, m});
            }
        }
        if (free_quota > 0 && uncached_cands.size() > 1) {
            std::sort(uncached_cands.begin(), uncached_cands.end(),
                      [](const StreamCand & a, const StreamCand & b) {
                          if (a.count != b.count) return a.count > b.count;
                          return a.exp < b.exp;
                      });
        }
        const int32_t promo_min = (n_tokens >= 1024) ? 5 : ((n_tokens >= 256) ? 10 : 16);
        int32_t free_used = 0;
        for (const auto & uc : uncached_cands) {
            const bool for_free = (free_used < free_quota && uc.count >= promo_min);
            if (opts.vram_cache_mb > 0 && (uc.count >= stream_thresh || for_free)) {
                stream_cands.push_back(uc);
                if (for_free) ++free_used;
                ++st.prefill_gpu_experts;
            } else {
                const int32_t off = static_cast<int32_t>(cpu_toks.size());
                for (const auto & be : buckets[uc.exp]) {
                    cpu_toks.push_back(be.tok);
                    cpu_slots.push_back(be.slot);
                }
                cpu_buckets.push_back({uc.exp, off, uc.count});
                ++st.prefill_cpu_experts;
            }
        }

        if (!stream_cands.empty()) {
            std::sort(stream_cands.begin(), stream_cands.end(),
                      [](const StreamCand & a, const StreamCand & b) {
                          if (a.count != b.count) return a.count > b.count;
                          return a.exp < b.exp;
                      });
            for (const auto & sc : stream_cands) {
                append_gpu_bucket(sc.exp, stream_plans, nullptr);
            }
        }

        // Streamed experts go to a cache slot when promoted, else to device stage
        // (group parity) * PF_STREAM_GROUP + (index in group). Destinations are fixed up front
        // so that all tiles go to the device with the routing lists in one copy.
        const int32_t n_stream = static_cast<int32_t>(stream_plans.size());
        std::vector<uint8_t *> stream_dst(static_cast<size_t>(n_stream));
        std::vector<int8_t> stream_staged(static_cast<size_t>(n_stream), 0);
        for (int32_t i = 0; i < n_stream; ++i) {
            const auto & bp = stream_plans[i];
            const bool want_promote =
                (n_free_slots > 0 && layer_cached_cnt[il] < layer_quota) ||
                (n_free_slots == 0 && bp.count >= 24);
            const int32_t cand = want_promote ? pick_cache_slot_for(il, bp.exp, false, il, true) : -1;
            if (cand >= 0) {
                const bool was_full = (n_free_slots == 0);
                auto & sm = slots[cand];
                sm.state = SlotState::READY;
                sm.layer = static_cast<int16_t>(il);
                sm.exp = static_cast<int16_t>(bp.exp);
                sm.freq = was_full ? 4 : 2;
                sm.last_use_fwd = current_fwd_id;
                sm.promo_buf_idx = -1;
                record_slot_ptr(il, bp.exp, sm.ptr, false);
                ++st.moe_promotions;
                stream_dst[i] = sm.ptr;
            } else {
                stream_dst[i] = d_stage_exp[((i / PF_STREAM_GROUP) & 1) * PF_STREAM_GROUP + i % PF_STREAM_GROUP];
                stream_staged[i] = 1;
            }
        }
        // Tiles: INT8 XMX T=64 (>=40), T=32 (16..39), dp4a T=8 (<16).
        constexpr int PF_TILE = 8;
        static const bool moe_xmx_off = gpu::xmx_disabled() || std::getenv("QWEN4_NO_MOE_XMX") != nullptr;
        struct TileSpan { int32_t x64_0 = 0, x64_n = 0, x32_0 = 0, x32_n = 0, dp4a0 = 0, dp4a_n = 0; };
        std::vector<gpu::PrefillBucketTile> cached_tiles;
        cached_tiles.reserve(static_cast<size_t>(n_tokens) + N_EXPERTS);
        auto emit_span = [&](auto && emit_buckets) -> TileSpan {
            TileSpan sp;
            sp.x64_0 = static_cast<int32_t>(cached_tiles.size());
            if (!moe_xmx_off) {
                emit_buckets([&](uint8_t * ptr, int32_t offset, int32_t count) {
                    int32_t c0 = 0;
                    while (count - c0 >= gpu::MOE_PF_XMX_MIN64) {
                        const int32_t take = std::min<int32_t>(gpu::MOE_PF_XMX_TILE64, count - c0);
                        cached_tiles.push_back({ptr, offset + c0, take});
                        c0 += take;
                    }
                });
            }
            sp.x64_n = static_cast<int32_t>(cached_tiles.size()) - sp.x64_0;
            sp.x32_0 = static_cast<int32_t>(cached_tiles.size());
            if (!moe_xmx_off) {
                emit_buckets([&](uint8_t * ptr, int32_t offset, int32_t count) {
                    int32_t c0 = 0;
                    while (count - c0 >= gpu::MOE_PF_XMX_MIN64) c0 += std::min<int32_t>(gpu::MOE_PF_XMX_TILE64, count - c0);
                    while (count - c0 >= gpu::MOE_PF_XMX_MIN32) {
                        const int32_t take = std::min<int32_t>(gpu::MOE_PF_XMX_TILE32, count - c0);
                        cached_tiles.push_back({ptr, offset + c0, take});
                        c0 += take;
                    }
                });
            }
            sp.x32_n = static_cast<int32_t>(cached_tiles.size()) - sp.x32_0;
            sp.dp4a0 = static_cast<int32_t>(cached_tiles.size());
            emit_buckets([&](uint8_t * ptr, int32_t offset, int32_t count) {
                int32_t c0 = 0;
                if (!moe_xmx_off) {
                    while (count - c0 >= gpu::MOE_PF_XMX_MIN64) c0 += std::min<int32_t>(gpu::MOE_PF_XMX_TILE64, count - c0);
                    while (count - c0 >= gpu::MOE_PF_XMX_MIN32) c0 += std::min<int32_t>(gpu::MOE_PF_XMX_TILE32, count - c0);
                }
                for (; c0 < count; c0 += PF_TILE) {
                    cached_tiles.push_back({ptr, offset + c0, std::min<int32_t>(PF_TILE, count - c0)});
                }
            });
            sp.dp4a_n = static_cast<int32_t>(cached_tiles.size()) - sp.dp4a0;
            return sp;
        };
        const TileSpan cached_span = emit_span([&](auto && fn) {
            for (const auto & bp : cached_plans) fn(bp.gpu_ptr, bp.offset, bp.count);
        });
        const int32_t n_cached_tiles = cached_span.x64_n + cached_span.x32_n + cached_span.dp4a_n;
        std::vector<TileSpan> group_spans;
        for (int32_t g0 = 0; g0 < n_stream; g0 += PF_STREAM_GROUP) {
            const int32_t gn = std::min<int32_t>(PF_STREAM_GROUP, n_stream - g0);
            group_spans.push_back(emit_span([&](auto && fn) {
                for (int32_t j = 0; j < gn; ++j) {
                    const int32_t i = g0 + j;
                    fn(stream_dst[i], stream_plans[i].offset, stream_plans[i].count);
                }
            }));
        }

        // 3. Upload metadata + launch the cached GPU experts, then flush immediately
        const size_t list_bytes = all_toks.size() * sizeof(int32_t);
        const size_t tile_bytes = cached_tiles.size() * sizeof(gpu::PrefillBucketTile);
        const size_t mask_bytes = static_cast<size_t>(n_tokens) * sizeof(uint8_t);
        const size_t m_off_s    = align_up(list_bytes, 64);
        const size_t m_off_t    = align_up(m_off_s + list_bytes, 64);
        const size_t m_off_m    = align_up(m_off_t + tile_bytes, 64);

        std::memcpy(h_moe_meta + m_off_m, gpu_slot_mask.data(), mask_bytes);
        q_compute.memcpy(d_gpu_slot_mask, h_moe_meta + m_off_m, mask_bytes);
        if (list_bytes > 0) {
            std::memcpy(h_moe_meta,           all_toks.data(),  list_bytes);
            std::memcpy(h_moe_meta + m_off_s, all_slots.data(), list_bytes);
            q_compute.memcpy(d_tok_list,  h_moe_meta,           list_bytes);
            q_compute.memcpy(d_slot_list, h_moe_meta + m_off_s, list_bytes);
        }
        if (tile_bytes > 0) {
            std::memcpy(h_moe_meta + m_off_t, cached_tiles.data(), tile_bytes);
            q_compute.memcpy(d_bucket_tiles, h_moe_meta + m_off_t, tile_bytes);
        }
        const auto tcached0 = std::chrono::steady_clock::now();
        auto launch_moe_span = [&](const TileSpan & sp) {
            if (sp.x64_n > 0) {
                gpu::launch_moe_pf_gate_up_xmx_i8<2>(
                    q_compute, d_bucket_tiles + sp.x64_0, sp.x64_n, d_tok_list, d_hc_mixed_q8, d_moe_hid_q8);
                gpu::launch_moe_pf_down_xmx_i8<2>(
                    q_compute, d_bucket_tiles + sp.x64_0, sp.x64_n, d_tok_list, d_slot_list, d_moe_hid_q8, d_tok_exp);
            }
            if (sp.x32_n > 0) {
                gpu::launch_moe_pf_gate_up_xmx_i8<1>(
                    q_compute, d_bucket_tiles + sp.x32_0, sp.x32_n, d_tok_list, d_hc_mixed_q8, d_moe_hid_q8);
                gpu::launch_moe_pf_down_xmx_i8<1>(
                    q_compute, d_bucket_tiles + sp.x32_0, sp.x32_n, d_tok_list, d_slot_list, d_moe_hid_q8, d_tok_exp);
            }
            if (sp.dp4a_n > 0) {
                gpu::launch_moe_pf_gate_up<PF_TILE>(
                    q_compute, d_bucket_tiles + sp.dp4a0, sp.dp4a_n, d_tok_list, d_hc_mixed_q8, d_moe_hid_q8);
                gpu::launch_moe_pf_down<PF_TILE>(
                    q_compute, d_bucket_tiles + sp.dp4a0, sp.dp4a_n, d_tok_list, d_slot_list, d_moe_hid_q8, d_tok_exp);
            }
        };
        launch_moe_span(cached_span);
        sycl::event ev_cached = q_compute.ext_oneapi_submit_barrier();
        (void)ev_cached.get_info<sycl::info::event::command_execution_status>();
        if (prof && n_cached_tiles > 0) {
            ev_cached.wait_and_throw();
            st.prof_pf_moe_gpu_cached_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tcached0).count();
        }

        // 4+5. Streamed experts and CPU buckets in one parallel region. Threads [0, n_pack) pack
        // groups of PF_STREAM_GROUP streamed experts into one of two pinned buffer sets while the
        // other set's copies and kernels run (thread 0 waits for the buffers and submits; a
        // group's device stages are rewritten only after the kernels of the group two before
        // it). The other threads compute the CPU buckets meanwhile, and the pack threads join
        // them after the last group, so PCIe and the CPU experts overlap.
        const auto tstr0 = std::chrono::steady_clock::now();
        static const bool pf_dbg = std::getenv("QWEN4_PF_DEBUG") != nullptr;
        const bool has_cpu = !cpu_buckets.empty();
        if (has_cpu) {
            ev_x.wait_and_throw();
            cpu_job.setup(lw, h_x_cpu, h_top_w, cpu_buckets.data(), static_cast<int32_t>(cpu_buckets.size()),
                          cpu_toks.data(), cpu_slots.data(), n_tokens, h_cpu_acc);
        }
        const int n_team = pf_n_cpus > 0 ? pf_n_cpus : std::max(1, omp_get_num_procs());
        static const int pack_env = [] {
            const char * v = std::getenv("QWEN4_PF_PACK_THREADS");
            return v ? std::atoi(v) : 0;
        }();
        const int n_pack_req = n_stream == 0 ? 0
            : std::clamp(pack_env > 0 ? pack_env : (has_cpu ? n_team / 2 : n_team), 1, PF_STREAM_GROUP);
        const int32_t n_cpu_tok   = has_cpu ? n_tokens : 0;
        const int32_t n_cpu_tiles = has_cpu ? cpu_job.n_tiles() : 0;
        double pf_pack_ms = 0.0, pf_wait_ms = 0.0;
        std::chrono::steady_clock::time_point tsub1 = tstr0;
        std::array<sycl::event, 2 * PF_STREAM_GROUP> host_ev{};
        std::array<bool, 2 * PF_STREAM_GROUP> host_busy{};
        std::array<sycl::event, 2> group_ev{};
        std::array<bool, 2> group_busy{};
        std::atomic<int32_t> next_q{0}, done_q{0}, next_tile{0};
        std::atomic<bool> stream_abort{false};
        std::exception_ptr stream_err;
        PfSpinBarrier pack_bar;

        // Thread 0: wait until the host buffers of group g are free again.
        auto wait_group_buffers = [&](int32_t g, int32_t gn) {
            const int set = (g & 1) * PF_STREAM_GROUP;
            const auto tw0 = std::chrono::steady_clock::now();
            for (int32_t j = 0; j < gn; ++j) {
                if (host_busy[set + j]) {
                    host_ev[set + j].wait_and_throw();
                    host_busy[set + j] = false;
                }
            }
            pf_wait_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tw0).count();
        };
        // Thread 0: copy group g to the device and compute it.
        auto submit_group = [&](int32_t g, int32_t g0, int32_t gn) {
            const int parity = g & 1;
            const int set = parity * PF_STREAM_GROUP;
            std::vector<sycl::event> stage_deps;
            if (group_busy[parity]) stage_deps.push_back(group_ev[parity]);
            std::vector<sycl::event> dmas;
            dmas.reserve(static_cast<size_t>(gn));
            for (int32_t j = 0; j < gn; ++j) {
                const int32_t i = g0 + j;
                sycl::event dma = q_dma.memcpy(stream_dst[i], h_prefill_exp[set + j], EXP_TOTAL_BYTES,
                                               stream_staged[i] ? stage_deps : std::vector<sycl::event>{});
                host_ev[set + j] = dma;
                host_busy[set + j] = true;
                dmas.push_back(dma);
            }
            q_compute.ext_oneapi_submit_barrier(dmas);
            launch_moe_span(group_spans[g]);
            group_ev[parity] = q_compute.ext_oneapi_submit_barrier();
            group_busy[parity] = true;
            (void)group_ev[parity].get_info<sycl::info::event::command_execution_status>();
        };
        auto cpu_work = [&] {
            constexpr int32_t QCHUNK = 16;
            for (;;) {
                const int32_t t0 = next_q.fetch_add(QCHUNK, std::memory_order_relaxed);
                if (t0 >= n_cpu_tok) break;
                const int32_t t1 = std::min(n_cpu_tok, t0 + QCHUNK);
                for (int32_t t = t0; t < t1; ++t) cpu_job.quantize(t);
                done_q.fetch_add(t1 - t0, std::memory_order_release);
            }
            while (done_q.load(std::memory_order_acquire) < n_cpu_tok) cpu_relax();
            for (;;) {
                const int32_t ti = next_tile.fetch_add(1, std::memory_order_relaxed);
                if (ti >= n_cpu_tiles) break;
                cpu_job.run_tile(ti);
            }
        };

        if (n_stream > 0 || has_cpu) {
            #pragma omp parallel num_threads(n_team)
            {
                const int tid = omp_get_thread_num();
                if (tid != 0) pf_widen_affinity();
                const int np = std::min(n_pack_req, omp_get_num_threads());
                #pragma omp single
                pack_bar.reset(np);
                if (tid < np) {
                    for (int32_t g = 0, g0 = 0; g0 < n_stream; ++g, g0 += PF_STREAM_GROUP) {
                        const int32_t gn = std::min<int32_t>(PF_STREAM_GROUP, n_stream - g0);
                        if (tid == 0 && !stream_abort.load(std::memory_order_relaxed)) {
                            try {
                                wait_group_buffers(g, gn);
                            } catch (...) {
                                stream_err = std::current_exception();
                                stream_abort.store(true, std::memory_order_relaxed);
                            }
                        }
                        pack_bar.wait();
                        if (stream_abort.load(std::memory_order_relaxed)) break;
                        const auto tpk0 = std::chrono::steady_clock::now();
                        const int set = (g & 1) * PF_STREAM_GROUP;
                        for (int32_t j = tid; j < gn; j += np) {
                            pack_expert_bytes(lw, stream_plans[g0 + j].exp, h_prefill_exp[set + j]);
                        }
                        pack_bar.wait();
                        if (tid == 0) {
                            pf_pack_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tpk0).count();
                            try {
                                submit_group(g, g0, gn);
                            } catch (...) {
                                stream_err = std::current_exception();
                                stream_abort.store(true, std::memory_order_relaxed);
                            }
                        }
                    }
                    if (tid == 0) tsub1 = std::chrono::steady_clock::now();
                }
                cpu_work();
                if (has_cpu) {
                    #pragma omp barrier
                    #pragma omp for schedule(static)
                    for (int32_t t = 0; t < n_tokens; ++t) cpu_job.accumulate(t);
                }
            }
            if (stream_err) std::rethrow_exception(stream_err);
        }
        const auto tcpu1 = std::chrono::steady_clock::now();
        if (has_cpu) {
            const double cpu_tail_ms = std::chrono::duration<double, std::milli>(tcpu1 - tsub1).count();
            st.pf_cpu_moe_ms += cpu_tail_ms;
            if (prof) st.prof_pf_moe_cpu_ms += cpu_tail_ms;
        }
        if (!stream_plans.empty()) {
            const uint64_t sb = static_cast<uint64_t>(stream_plans.size()) * static_cast<uint64_t>(EXP_TOTAL_BYTES);
            st.pf_stream_experts += static_cast<uint64_t>(stream_plans.size());
            st.pf_stream_bytes += sb;
            st.h2d_bytes += sb;
            const double sub_ms = std::chrono::duration<double, std::milli>(tsub1 - tstr0).count();
            st.pf_stream_ms += sub_ms;
            if (thresh_env <= 0 && n_tokens >= 256 && n_stream > 0 && has_cpu) {
                static const bool no_auto_split = std::getenv("QWEN4_NO_AUTO_SPLIT") != nullptr;
                if (!no_auto_split) {
                    const double cpu_tail_ms = std::chrono::duration<double, std::milli>(tcpu1 - tsub1).count();
                    if (cpu_tail_ms > 2.0) {
                        pf_cpu_cost_scale = std::min(2.5, pf_cpu_cost_scale * 1.05);
                    } else if (cpu_tail_ms < 0.25) {
                        pf_cpu_cost_scale = std::max(0.4, pf_cpu_cost_scale * 0.97);
                    }
                }
            }
        }

        for (size_t b = 0; b < host_busy.size(); ++b) {
            if (host_busy[b]) host_ev[b].wait_and_throw();
        }
        if (pf_dbg) {
            q_compute.wait_and_throw();
            auto ms = [](auto a, auto b) { return std::chrono::duration<double, std::milli>(b - a).count(); };
            const auto tend = std::chrono::steady_clock::now();
            std::fprintf(stderr, "PFDBG il=%d n=%d cached=%zu stream=%zu cpu=%zu pack=%.2f wait=%.2f submit=%.2f cpu_tail=%.2f drain=%.2f\n",
                         il, n_tokens, cached_plans.size(), stream_plans.size(), cpu_buckets.size(),
                         pf_pack_ms, pf_wait_ms, ms(tstr0, tsub1), ms(tsub1, tcpu1), ms(tcpu1, tend));
        }

        // 6. Upload CPU prefill accum (if any) & reduce GPU+CPU+Shexp cleanly in slot order
        sycl::event ev_cpu_h2d;
        if (has_cpu) {
            ev_cpu_h2d = q_compute.memcpy(d_pf_cpu_moe_out, h_cpu_acc, x_bytes);
        }
        gpu::launch_moe_reduce_slots(
            q_compute, d_tok_exp, d_top_w, d_block_out, n_tokens,
            d_gpu_slot_mask, has_cpu ? d_pf_cpu_moe_out : nullptr);
        if (prof && !stream_plans.empty()) {
            q_compute.wait_and_throw();
            st.prof_pf_moe_gpu_stream_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tstr0).count();
        } else if (has_cpu) {
            ev_cpu_h2d.wait_and_throw();
        }
    }

    void forward(
            Qwen4State & host_state,
            const int32_t * tokens,
            int32_t n_tokens,
            float * out_logits,
            const DebugDumpOpts * dbg,
            ForwardCapture & capture) {
        if (n_tokens <= 0) return;
        const int32_t max_ctx = std::min(opts.max_ctx, host_state.max_ctx);
        if (host_state.n_pos < 0 || host_state.n_pos > max_ctx || n_tokens > max_ctx - host_state.n_pos) {
            throw std::out_of_range("the requested tokens exceed the GPU context capacity");
        }
        const bool verify_pair = capture.first_logits != nullptr;
        if (n_tokens > 1 && !verify_pair) {
            st.last_ubatch = std::max(st.last_ubatch, n_tokens);
        }
        const bool using_head_alias = head_alias_on && (n_tokens > decode_scratch_rows) && !verify_pair;
        if (using_head_alias) {
            const UnionOffsets & cur_uoff = (n_tokens <= 256) ? prefill_uoff_small
                                          : (n_tokens <= 1024 ? prefill_uoff_med : prefill_uoff);
            bind_union(const_cast<uint8_t *>(d_output), cur_uoff);
            const size_t need_bytes = cur_uoff.total_bytes;
            output_dirty = true;
            if (need_bytes > output_dirty_bytes) output_dirty_bytes = std::min(need_bytes, d_output_bytes);
        } else if (head_alias_on) {
            ensure_output_loaded();
        }
        struct UnionGuard {
            Impl & self;
            bool active;
            ~UnionGuard() {
                if (active) self.bind_union(self.d_decode_union_base, self.decode_uoff);
            }
        } union_guard{*this, using_head_alias};
        if (verify_pair) {
            assert(n_tokens == 2 && out_logits && d_first_ple_hist);
            first_ple_tokens = {host_state.ple.prev_tokens.back(), tokens[0]};
        }
        ++current_fwd_id;
        token_evictions = 0;
        host_state.scratch.ensure(n_tokens, host_state.max_ctx);
        const int32_t trace_tok = n_tokens;
        trace.begin_step();

        if (n_tokens == 1 && slot_ptrs_full_sync_needed) {
            q_compute.memcpy(d_slot_ptrs, h_slot_ptrs, static_cast<size_t>(N_LAYERS) * N_EXPERTS * sizeof(uint8_t *));
            slot_ptrs_full_sync_needed = false;
            decode_ptr_updates.count = 0;
        }

        const bool has_dbg = (dbg && !dbg->dir.empty());
        const bool fast_t1 = (n_tokens == 1) && !has_dbg;
        const bool fused_hc = fast_t1 || (verify_pair && !has_dbg);
        const bool prof_dec = opts.profile && (n_tokens == 1);
        const bool prof_pf  = opts.profile && (n_tokens > 1) && !verify_pair;
        if (prof_dec) ++st.decode_profile_tokens;
        if (prof_pf)  st.prefill_profile_tokens += n_tokens;
        // The bridge handles plain decode and MTP verification; profiling and
        // debug dumps keep the explicit-copy path.
        const bool bridge_step = bridge_on && !has_dbg && !opts.profile && (n_tokens == 1 || verify_pair);
        if (bridge_on) {
            if (bridge_step) pool->resume();
            else pool->suspend();
        }
        auto prof_sync = [&](double & acc_ms, auto fn) {
            if (!prof_dec && !prof_pf) { fn(); return; }
            const auto t0 = std::chrono::steady_clock::now();
            fn();
            q_compute.wait_and_throw();
            acc_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        };

        // The last row determines whether the graph needs sparse selection or host KV pages.
        const bool dense_qsa = qsa_dense_fits(host_state.n_pos + n_tokens, qsa_stage_rows);
        const bool graph_qsa = dense_qsa || (!qsa_gpu_off() && qsa_sel_gpu());
        if (g_exec && graph_qsa && n_tokens == 1 && !has_dbg && !opts.profile && !bridge_step &&
            !capture.first_logits && !capture.residuals) {
            run_graph_step(host_state, tokens[0], out_logits, capture);
            if (trace_tok == 1) trace.end_step();
            host_state.n_pos += n_tokens;
            return;
        }
        // MTP verification of a token pair: dense graph (<= 2K) or sparse graph (2K..256K).
        if (g2_exec && graph_qsa && verify_pair && !has_dbg && !opts.profile && !bridge_step) {
            run_verify_step(host_state, tokens, out_logits, capture);
            host_state.n_pos += n_tokens;
            return;
        }
        if (g_exec) {
            // A step outside the graph must not race a swap copy issued for the graph.
            promo_drain();
            promo_apply_upto(UINT64_MAX);
        }
        // Launch-by-launch path: the ghost traffic of a step starts right before the step's
        // first kernel, i.e. where the swap thread issues real copies after a graph step.
        if (n_tokens == 1 && ghost_promos() > 0 && promo_th.joinable()) ghost_submit();

        // 1. Dequantize token_embd on CPU and copy [T, D_MODEL] H2D -> expand to d_res_hc [T, 8192]
        const auto te0 = std::chrono::steady_clock::now();
        const size_t emb_row_bytes = (static_cast<size_t>(D_MODEL) / 256) * sizeof(BlockQ5_K);
        float * h_emb = fast_t1 ? h_emb_pin : reinterpret_cast<float *>(h_io_stage);
        for (int32_t t = 0; t < n_tokens; ++t) {
            if (capture.emb_overrides && capture.emb_overrides[t]) {
                std::memcpy(h_emb + static_cast<size_t>(t) * D_MODEL,
                            capture.emb_overrides[t],
                            static_cast<size_t>(D_MODEL) * sizeof(float));
            } else {
                const int32_t tid = tokens[t];
                dequantize_row(GGMLType::Q5_K,
                               weights->token_embd.data + static_cast<size_t>(tid) * emb_row_bytes,
                               h_emb + static_cast<size_t>(t) * D_MODEL, D_MODEL);
            }
        }
        if (has_dbg) {
            dump_host_f32_tensor(dbg, "model.input_embed", h_emb, D_MODEL, n_tokens, 1);
        }
        const size_t emb_bytes = static_cast<size_t>(n_tokens) * D_MODEL * sizeof(float);
        if (fast_t1) {
            q_compute.memcpy(d_emb, h_emb, emb_bytes);
        } else {
            q_compute.memcpy(d_emb, h_emb, emb_bytes).wait_and_throw();
        }
        gpu::launch_expand_emb_to_hc(q_compute, d_emb, d_res_hc, n_tokens);
        if (has_dbg) {
            dump_gpu_f32_tensor(q_compute, h_io_stage, h_io_bytes, dbg, "hc_init", d_res_hc, D_MODEL, HC_MULT, n_tokens);
        }

        // 2. Gather PLE table rows on CPU from Shard 2 mmap & copy H2D
        float * h_ple = host_state.scratch.ple_emb.data();
        ple_hash_and_gather(*weights, host_state.ple, tokens, n_tokens, h_ple);
        if (has_dbg) {
            dump_host_f32_tensor(dbg, "ple_embd", h_ple, PLE_EMB_DIM, n_tokens, 1);
        }
        const size_t ple_bytes = static_cast<size_t>(n_tokens) * PLE_EMB_DIM * sizeof(float);
        if (n_tokens <= decode_scratch_rows) {
            if (fast_t1) {
                std::memcpy(h_ple_pin, h_ple, ple_bytes);
                q_compute.memcpy(d_ple_emb, h_ple_pin, ple_bytes);
                if (dbg_t && current_fwd_id == 2) dbg_copy("ple_emb", d_ple_emb);
            } else {
                float * h_ple_s = reinterpret_cast<float *>(h_io_stage);
                std::memcpy(h_ple_s, h_ple, ple_bytes);
                q_compute.memcpy(d_ple_emb, h_ple_s, ple_bytes).wait_and_throw();
            }
        }
        if (prof_dec || prof_pf) {
            q_compute.wait_and_throw();
            const double em = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - te0).count();
            if (prof_dec) st.prof_emb_ple_ms += em;
            else st.prof_pf_emb_ple_ms += em;
        }
        trace.mark(q_compute, "emb", -1);

        // 3. 40 trunk layers
        bool has_pending_combine = false;
        const float * pending_extra_add = nullptr;

        for (int32_t il = 0; il < N_LAYERS; ++il) {
            const auto & dl = d_layers[il];

            if (il == PLE_LAYER) {
                prof_sync(prof_dec ? st.prof_emb_ple_ms : st.prof_pf_emb_ple_ms, [&]() {
                    if (n_tokens <= decode_scratch_rows) {
                        bf16_t1(dl.ple_key,   PLE_EMB_DIM, HC_DIM,  d_ple_emb, PLE_EMB_DIM, d_ple_key, HC_DIM,  n_tokens);
                        bf16_t1(dl.ple_value, PLE_EMB_DIM, D_MODEL, d_ple_emb, PLE_EMB_DIM, d_ple_val, D_MODEL, n_tokens);
                        if (dbg_t && current_fwd_id == 2 && n_tokens == 1) dbg_copy("ple_val", d_ple_val);
                        ple_rmsnorm(d_ple_key, dl.ple_norm_key,   d_ple_key, n_tokens * HC_MULT, HC_MULT, D_MODEL);
                        ple_rmsnorm(d_res_hc,  dl.ple_norm_query, d_hc_xn,   n_tokens * HC_MULT, HC_MULT, D_MODEL);
                        ple_gate(d_ple_key, d_hc_xn, d_ple_val, d_ple_gated, n_tokens);
                        if (dbg_t && current_fwd_id == 2 && n_tokens == 1) dbg_copy("ple_gated", d_ple_gated);
                        ple_rmsnorm(d_ple_gated, dl.ple_norm_conv, d_ple_normed, n_tokens * HC_MULT, HC_MULT, D_MODEL);
                        if (dbg_t && current_fwd_id == 2 && n_tokens == 1) dbg_copy("ple_normed", d_ple_normed);
                        gpu::launch_ple_conv1d_silu_update_add(q_compute, d_ple_normed, dl.ple_conv1d, d_ple_conv_hist,
                                                               d_ple_gated, d_ple_conv_out, d_res_hc, n_tokens,
                                                               verify_pair ? d_first_ple_hist : nullptr);
                        if (dbg_t && current_fwd_id == 2 && n_tokens == 1) dbg_copy("ple_conv", d_ple_conv_out);
                    } else {
                        for (int32_t c0 = 0; c0 < n_tokens; c0 += PLE_PF_CHUNK) {
                            const int32_t cnt = std::min<int32_t>(PLE_PF_CHUNK, n_tokens - c0);
                            const size_t cbytes = static_cast<size_t>(cnt) * PLE_EMB_DIM * sizeof(float);
                            float * h_ple_s = reinterpret_cast<float *>(h_io_stage);
                            std::memcpy(h_ple_s, h_ple + static_cast<size_t>(c0) * PLE_EMB_DIM, cbytes);
                            q_compute.memcpy(d_pf_ple_emb, h_ple_s, cbytes).wait_and_throw();
                            float * res_slice = d_res_hc + static_cast<size_t>(c0) * HC_DIM;
                            bf16_t1(dl.ple_key,   PLE_EMB_DIM, HC_DIM,  d_pf_ple_emb, PLE_EMB_DIM, d_ple_key, HC_DIM,  cnt);
                            bf16_t1(dl.ple_value, PLE_EMB_DIM, D_MODEL, d_pf_ple_emb, PLE_EMB_DIM, d_ple_val, D_MODEL, cnt);
                            ple_rmsnorm(d_ple_key, dl.ple_norm_key,   d_ple_key,      cnt * HC_MULT, HC_MULT, D_MODEL);
                            ple_rmsnorm(res_slice, dl.ple_norm_query, d_pf_ple_query, cnt * HC_MULT, HC_MULT, D_MODEL);
                            ple_gate(d_ple_key, d_pf_ple_query, d_ple_val, d_ple_gated, cnt);
                            ple_rmsnorm(d_ple_gated, dl.ple_norm_conv, d_ple_normed, cnt * HC_MULT, HC_MULT, D_MODEL);
                            gpu::launch_ple_conv1d_silu_update_add(q_compute, d_ple_normed, dl.ple_conv1d, d_ple_conv_hist,
                                                                   d_ple_gated, d_ple_conv_out, res_slice, cnt, nullptr);
                        }
                    }
                });
                if (has_dbg && n_tokens <= PLE_PF_CHUNK) {
                    dump_gpu_f32_tensor(q_compute, h_io_stage, h_io_bytes, dbg, "ple_conv_out-1", d_ple_conv_out, D_MODEL, HC_MULT, n_tokens);
                }
                trace.mark(q_compute, "ple", il);
                if (dbg_t && current_fwd_id == 2 && n_tokens == 1) dbg_copy("ple_res", d_res_hc);
            }

            prof_sync(prof_dec ? st.prof_hc_ms : st.prof_pf_hc_ms, [&]() {
                if (fused_hc) {
                    hc_mix_fused_t1(d_res_hc,
                                    has_pending_combine ? d_block_out : nullptr,
                                    pending_extra_add,
                                    d_hc_inject,
                                    dl.hc_attn_norm, dl.hc_attn_down_inject, dl.hc_attn_up,
                                    true, d_hc_mixed, d_hc_mixed_q8, d_hc_inject, n_tokens);
                    has_pending_combine = false;
                    pending_extra_add = nullptr;
                } else {
                    hc_mix_gpu(d_res_hc, dl.hc_attn_norm, dl.hc_attn_down_inject, dl.hc_attn_up,
                               true, d_hc_mixed, d_hc_inject, n_tokens, verify_pair,
                               has_pending_combine ? d_block_out : nullptr,
                               has_pending_combine ? d_hc_inject : nullptr);
                    has_pending_combine = false;
                }
            });
            trace.mark(q_compute, "hc_a", il);
            if (dbg_t && current_fwd_id == 2 && n_tokens == 1 && il == 1) dbg_copy("l1_hcamix", d_hc_mixed);
            if (has_dbg && il == 0) {
                const bool use_pf_hc = !fused_hc && n_tokens > decode_scratch_rows;
                dump_gpu_f32_tensor(q_compute, h_io_stage, h_io_bytes, dbg, "hc_norm-0",
                                    use_pf_hc ? d_pf_hc_xn : d_hc_xn, D_MODEL, HC_MULT, n_tokens);
                dump_gpu_f32_tensor(q_compute, h_io_stage, h_io_bytes, dbg, "hc_gate-0",
                                    use_pf_hc ? d_pf_hc_gate : d_hc_gate, D_MODEL, HC_MULT, n_tokens);
                dump_gpu_f32_tensor(q_compute, h_io_stage, h_io_bytes, dbg, "hc_mixed-0", d_hc_mixed, D_MODEL, n_tokens, 1);
            }

            if (is_recr_layer(il)) {
                const int32_t ri = recr_layer_index(il);
                if (n_tokens == 1) {
                    prof_sync(st.prof_deltanet_proj_ms, [&]() {
                        gdn_qkvz_ba(dl.attn_qkv_gate, dl.ssm_beta_alpha, d_hc_mixed_q8, d_gdn_qkvz, d_gdn_ba);
                    });
                    prof_sync(st.prof_deltanet_core_ms, [&]() {
                        gpu::launch_deltanet_conv_recurrent_t1(
                            q_compute, d_gdn_qkvz, d_gdn_ba, dl.ssm_conv1d, dl.ssm_dt_bias, dl.ssm_a, dl.ssm_norm,
                            d_recr_conv_hist[ri], recr_conv_ring_pos[ri], d_recr_ssm_state[ri],
                            d_gdn_attn_out, d_gdn_attn_q8);
                        recr_conv_ring_pos[ri] = (recr_conv_ring_pos[ri] + 1) & gpu::SSM_CONV_RING_MASK;
                    });
                    prof_sync(st.prof_deltanet_proj_ms, [&]() {
                        mm_q8_soa_t1(dl.ssm_out, SSM_VAL_DIM, D_MODEL, d_gdn_attn_q8, d_block_out);
                    });
                } else {
                    prof_sync(st.prof_pf_gdn_proj_ms, [&]() {
                        gpu::launch_matmul_q8_1_batch<GGMLType::Q5_K>(
                            q_compute, dl.attn_qkv_gate, D_MODEL, SSM_QKV_GATE_ROWS, d_hc_mixed_q8, d_gdn_qkvz, SSM_QKV_GATE_ROWS, n_tokens, verify_pair);
                        gpu::launch_matmul_q8_1_batch<GGMLType::Q8_0>(
                            q_compute, dl.ssm_beta_alpha, D_MODEL, 2 * SSM_DT_RANK, d_hc_mixed_q8, d_gdn_ba, 2 * SSM_DT_RANK, n_tokens, verify_pair);
                    });
                    prof_sync(st.prof_pf_gdn_core_ms, [&]() {
                        const int32_t gdn_step = verify_pair ? n_tokens : GDN_PF_CHUNK;
                        for (int32_t t0 = 0; t0 < n_tokens; t0 += gdn_step) {
                            const int32_t chunk = std::min<int32_t>(gdn_step, n_tokens - t0);
                            const float * qkvz_c = d_gdn_qkvz + static_cast<size_t>(t0) * SSM_QKV_GATE_ROWS;
                            const float * ba_c   = d_gdn_ba   + static_cast<size_t>(t0) * 2 * SSM_DT_RANK;
                            auto * attn_q8_c     = d_gdn_attn_q8 + static_cast<size_t>(t0) * (SSM_VAL_DIM / 32);
                            gpu::launch_deltanet_conv_silu_update(
                                q_compute, qkvz_c, dl.ssm_conv1d, d_recr_conv_hist[ri], d_gdn_conv_out,
                                chunk, recr_conv_ring_pos[ri], verify_pair);
                            recr_conv_ring_pos[ri] = verify_pair ? (recr_conv_ring_pos[ri] + 2) & gpu::SSM_CONV_RING_MASK : 3;
                            gpu::launch_deltanet_l2_norm_qk(q_compute, d_gdn_conv_out, chunk);
                            gpu::launch_deltanet_recurrent_fused(
                                q_compute, d_gdn_conv_out, qkvz_c, ba_c,
                                dl.ssm_dt_bias, dl.ssm_a, dl.ssm_norm,
                                d_recr_ssm_state[ri], d_gdn_attn_out, chunk, attn_q8_c,
                                verify_pair ? d_first_ssm[ri] : nullptr);
                        }
                    });
                    prof_sync(st.prof_pf_gdn_proj_ms, [&]() {
                        mm_q8_soa_batch(
                            dl.ssm_out, SSM_VAL_DIM, D_MODEL, d_gdn_attn_q8, d_block_out, D_MODEL, n_tokens, verify_pair);
                    });
                }
                if (has_dbg && il == 0) {
                    dump_gpu_f32_tensor(q_compute, h_io_stage, h_io_bytes, dbg, "linear_attn_out-0", d_block_out, D_MODEL, n_tokens, 1);
                }
                trace.mark(q_compute, "gdn", il);
            } else {
                qsa_layer_gpu(il, host_state, host_state.n_pos, n_tokens, verify_pair, dbg);
                if (has_dbg && il == 3) {
                    dump_gpu_f32_tensor(q_compute, h_io_stage, h_io_bytes, dbg, "attn_output-3", d_block_out, D_MODEL, n_tokens, 1);
                }
            }
            if (dbg_t && current_fwd_id == 2 && n_tokens == 1) {
                if (il == 0) dbg_copy("l0_attn", d_block_out);
                if (il == 1) dbg_copy("l1_attn", d_block_out);
            }

            prof_sync(prof_dec ? st.prof_hc_ms : st.prof_pf_hc_ms, [&]() {
                if (fused_hc) {
                    hc_mix_fused_t1(d_res_hc, d_block_out, nullptr, d_hc_inject,
                                    dl.hc_ffn_norm, dl.hc_ffn_down_inject, dl.hc_ffn_up,
                                    true, d_hc_mixed, d_hc_mixed_q8, d_hc_inject, n_tokens);
                } else {
                    hc_mix_gpu(d_res_hc, dl.hc_ffn_norm, dl.hc_ffn_down_inject, dl.hc_ffn_up,
                               true, d_hc_mixed, d_hc_inject, n_tokens, verify_pair,
                               d_block_out, d_hc_inject);
                }
            });
            trace.mark(q_compute, "hc_f", il);
            if (dbg_t && current_fwd_id == 2 && n_tokens == 1) {
                if (il == 0) dbg_copy("l0_mixed", d_hc_mixed);
                if (il == 1) dbg_copy("l1_mixed", d_hc_mixed);
            }

            if (n_tokens == 1) {
                const float * host_y = bridge_step ? moe_decode_layer_bridge<1>(il) : nullptr;
                const bool had_cpu_moe = bridge_step ? (host_y != nullptr)
                                                      : moe_decode_layer(il, pending_promo_il, pending_promo_e, fast_t1);
                if (bridge_step) {
                    if (il == 0) {
                        gpu::launch_hc_combine_add_t1(q_compute, d_res_hc, d_block_out, host_y, d_hc_inject);
                        has_pending_combine = false;
                        pending_extra_add = nullptr;
                    } else {
                        has_pending_combine = true;
                        pending_extra_add = host_y;
                    }
                } else if (fast_t1) {
                    if (il == 0) {
                        // Layer 1 (PLE) reads updated d_res_hc before next hc_mix
                        if (dbg_t && current_fwd_id == 2) {
                            dbg_copy("l0_moe", d_block_out);
                            if (had_cpu_moe) dbg_copy("l0_cpu", d_cpu_moe_out);
                        }
                        prof_sync(st.prof_hc_ms, [&]() {
                            gpu::launch_hc_combine_add_t1(
                                q_compute, d_res_hc, d_block_out,
                                had_cpu_moe ? d_cpu_moe_out : nullptr, d_hc_inject);
                        });
                        if (dbg_t && current_fwd_id == 2) dbg_copy("l0_res", d_res_hc);
                        has_pending_combine = false;
                        pending_extra_add = nullptr;
                    } else {
                        has_pending_combine = true;
                        pending_extra_add = had_cpu_moe ? d_cpu_moe_out : nullptr;
                    }
                } else {
                    prof_sync(st.prof_hc_ms, [&]() {
                        gpu::launch_hc_combine_add(q_compute, d_res_hc, d_block_out, d_hc_inject, n_tokens);
                    });
                }
            } else if (verify_pair) {
                const float * host_y = bridge_step ? moe_decode_layer_bridge<2>(il) : nullptr;
                if (!bridge_step) moe_decode_layer<2>(il, pending_promo_il, pending_promo_e, false);
                if (bridge_step && il + 1 == PLE_LAYER) {
                    // Layer 1 (PLE) reads the updated residual stream right away.
                    for (int32_t t = 0; t < n_tokens; ++t) {
                        gpu::launch_hc_combine_add_t1(
                            q_compute, d_res_hc + static_cast<size_t>(t) * HC_DIM,
                            d_block_out + static_cast<size_t>(t) * D_MODEL,
                            host_y ? host_y + static_cast<size_t>(t) * D_MODEL : nullptr,
                            d_hc_inject + static_cast<size_t>(t) * HC_MULT);
                    }
                    has_pending_combine = false;
                    pending_extra_add = nullptr;
                } else if (fused_hc && il + 1 != PLE_LAYER) {
                    has_pending_combine = true;
                    pending_extra_add = host_y;
                } else {
                    gpu::launch_hc_combine_add(q_compute, d_res_hc, d_block_out, d_hc_inject, n_tokens);
                }
            } else {
                moe_prefill_layer(il, n_tokens);
                if (has_dbg && il == 0) {
                    dump_gpu_f32_tensor(q_compute, h_io_stage, h_io_bytes, dbg, "ffn_out-0", d_block_out, D_MODEL, n_tokens, 1);
                }
                if (!has_dbg && il + 1 < N_LAYERS && il + 1 != PLE_LAYER && !fast_disabled("pfhcf16")) {
                    has_pending_combine = true;
                } else {
                    prof_sync(st.prof_pf_hc_ms, [&]() {
                        gpu::launch_hc_combine_add(q_compute, d_res_hc, d_block_out, d_hc_inject, n_tokens);
                    });
                }
            }

            if (has_dbg && (il == 0 || il == 1 || il == 2 || il == 3 || il == 39)) {
                const std::string lname = "l_last-" + std::to_string(il);
                dump_gpu_f32_tensor(q_compute, h_io_stage, h_io_bytes, dbg, lname.c_str(), d_res_hc, D_MODEL, HC_MULT, n_tokens);
            }
        }

        // 4. Final output_hc + lm_head
        if (verify_pair) {
            if (fused_hc) {
                hc_mix_fused_t1(d_res_hc, has_pending_combine ? d_block_out : nullptr, pending_extra_add, d_hc_inject,
                                d_output_hc_norm, d_output_hc_down, d_output_hc_up,
                                false, d_hc_mixed, d_hc_mixed_q8, nullptr, n_tokens);
            } else {
                hc_mix_gpu(d_res_hc, d_output_hc_norm, d_output_hc_down, d_output_hc_up,
                           false, d_hc_mixed, nullptr, n_tokens, true);
            }
            if (has_dbg) {
                dump_gpu_f32_tensor(q_compute, h_io_stage, h_io_bytes, dbg, "result_norm",
                                    d_hc_mixed, D_MODEL, n_tokens, 1);
            }
            if (lm_head_q4) gpu::launch_matmul_q8_1_batch<GGMLType::Q4_K>(q_compute, d_output, D_MODEL, VOCAB_SIZE, d_hc_mixed_q8, d_logits, VOCAB_SIZE, n_tokens, true);
            else gpu::launch_matmul_q8_1_batch<GGMLType::Q6_K>(q_compute, d_output, D_MODEL, VOCAB_SIZE, d_hc_mixed_q8, d_logits, VOCAB_SIZE, n_tokens, true);
            if (has_dbg) {
                dump_gpu_f32_tensor(q_compute, h_io_stage, h_io_bytes, dbg, "result_output",
                                    d_logits, VOCAB_SIZE, n_tokens, 1);
            }
            constexpr size_t row_bytes = static_cast<size_t>(VOCAB_SIZE) * sizeof(float);
            sycl::event ev_lm = q_compute.memcpy(h_io_stage, d_logits, 2 * row_bytes);
            if (pending_promo_il >= 0) {
                (void)ev_lm.get_info<sycl::info::event::command_execution_status>();
                if (bridge_step) bridge_start_step_end_promotion();
                else {
                    trigger_decode_promotion(pending_promo_il, pending_promo_e);
                    pending_promo_il = -1;
                    pending_promo_e = -1;
                }
            }
            if (bridge_step) {
                bridge_wait_event(ev_lm, N_LAYERS - 1);
            } else {
                ev_lm.wait_and_throw();
            }
            std::memcpy(capture.first_logits, h_io_stage, row_bytes);
            std::memcpy(out_logits, h_io_stage + row_bytes, row_bytes);
        } else if (out_logits) {
            float * last_res_hc = d_res_hc + static_cast<size_t>(n_tokens - 1) * HC_DIM;
            prof_sync(prof_dec ? st.prof_hc_ms : st.prof_pf_hc_ms, [&]() {
                if (fast_t1) {
                    hc_mix_fused_t1(last_res_hc,
                                    has_pending_combine ? d_block_out : nullptr,
                                    pending_extra_add,
                                    d_hc_inject,
                                    d_output_hc_norm, d_output_hc_down, d_output_hc_up,
                                    false, d_hc_mixed, d_hc_mixed_q8, nullptr);
                    has_pending_combine = false;
                    pending_extra_add = nullptr;
                } else {
                    hc_mix_gpu(last_res_hc, d_output_hc_norm, d_output_hc_down, d_output_hc_up,
                               false, d_hc_mixed, nullptr, 1);
                }
            });
            if (has_dbg) {
                dump_gpu_f32_tensor(q_compute, h_io_stage, h_io_bytes, dbg, "result_norm", d_hc_mixed, D_MODEL, 1, 1);
            }
            if (using_head_alias && capture.mtp_prev &&
                !std::getenv("QWEN4_NO_MTP_GPU_PREFILL") && weights->mtp) {
                std::string err;
                if (!mtp_dense_base && !setup_mtp_dense(*weights, err)) {
                    std::fprintf(stderr, "MTP: draft prefill stays on the host: %s\n", err.c_str());
                }
                if (d_mtp.eh_proj) {
                    if (capture.mtp_qsa && !std::getenv("QWEN4_NO_MTP_QSA_GPU_PREFILL")) {
                        mtp_prefill_qsa_gpu(n_tokens, capture.mtp_prev, *capture.mtp_qsa, capture.mtp_pos);
                        capture.mtp_qsa_filled = true;
                    } else if (capture.mtp_res) {
                        mtp_prefill_eh(n_tokens, capture.mtp_prev, capture.mtp_res);
                        capture.mtp_res_filled = true;
                    }
                }
            }
            if (using_head_alias) {
                bind_union(d_decode_union_base, decode_uoff);
                ensure_output_loaded();
            }
            const auto tl0 = std::chrono::steady_clock::now();
            if (lm_head_q4) mm_t1<GGMLType::Q4_K>(d_output, D_MODEL, VOCAB_SIZE, d_hc_mixed_q8, d_logits);
            else mm_t1<GGMLType::Q6_K>(d_output, D_MODEL, VOCAB_SIZE, d_hc_mixed_q8, d_logits);
            if (has_dbg) {
                dump_gpu_f32_tensor(q_compute, h_io_stage, h_io_bytes, dbg, "result_output", d_logits, VOCAB_SIZE, 1, 1);
            }
            const size_t lbytes = static_cast<size_t>(VOCAB_SIZE) * sizeof(float);
            sycl::event ev_lm = q_compute.memcpy(h_io_stage, d_logits, lbytes);
            trace.mark(q_compute, "lm", -1);
            (void)ev_lm.get_info<sycl::info::event::command_execution_status>();
            if (pending_promo_il >= 0) {
                const auto tp0 = std::chrono::steady_clock::now();
                if (bridge_step) bridge_start_step_end_promotion();
                else trigger_decode_promotion(pending_promo_il, pending_promo_e);
                pending_promo_il = -1;
                pending_promo_e  = -1;
                if (prof_dec) {
                    st.prof_moe_promo_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tp0).count();
                }
            }
            if (bridge_step) bridge_wait_event(ev_lm, N_LAYERS - 1);
            else ev_lm.wait_and_throw();
            std::memcpy(out_logits, h_io_stage, lbytes);
            trace.end_step();
            if (prof_dec || prof_pf) {
                const double lm_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tl0).count();
                if (prof_dec) st.prof_lm_head_ms += lm_ms;
                else st.prof_pf_lm_head_ms += lm_ms;
            }
        } else {
            if (fast_t1 && has_pending_combine) {
                gpu::launch_hc_combine_add_t1(q_compute, d_res_hc, d_block_out, pending_extra_add, d_hc_inject);
            }
            if (pending_promo_il >= 0) {
                trigger_decode_promotion(pending_promo_il, pending_promo_e);
                pending_promo_il = -1;
                pending_promo_e  = -1;
            }
            q_compute.wait_and_throw();
        }

        static const bool mtp_pf_off = std::getenv("QWEN4_NO_MTP_GPU_PREFILL") != nullptr;
        static const bool mtp_qsa_gpu_off = std::getenv("QWEN4_NO_MTP_QSA_GPU_PREFILL") != nullptr;
        if (!capture.mtp_qsa_filled && !capture.mtp_res_filled && capture.mtp_prev && n_tokens > 1 && !verify_pair && !mtp_pf_off && weights->mtp) {
            std::string err;
            if (!mtp_dense_base && !setup_mtp_dense(*weights, err)) {
                std::fprintf(stderr, "MTP: draft prefill stays on the host: %s\n", err.c_str());
            }
            if (d_mtp.eh_proj) {
                if (capture.mtp_qsa && !mtp_qsa_gpu_off) {
                    mtp_prefill_qsa_gpu(n_tokens, capture.mtp_prev, *capture.mtp_qsa, capture.mtp_pos);
                    capture.mtp_qsa_filled = true;
                } else if (capture.mtp_res) {
                    mtp_prefill_eh(n_tokens, capture.mtp_prev, capture.mtp_res);
                    capture.mtp_res_filled = true;
                }
            }
        }
        if (capture.residuals) {
            if (capture.mtp_qsa_filled || capture.mtp_res_filled) {
                // Host only needs the last row to carry forward as mtp_prev for the next chunk.
                const size_t row_bytes = static_cast<size_t>(HC_DIM) * sizeof(float);
                q_compute.memcpy(h_io_stage, d_res_hc + static_cast<size_t>(n_tokens - 1) * HC_DIM, row_bytes).wait_and_throw();
                std::memcpy(capture.residuals + static_cast<size_t>(n_tokens - 1) * HC_DIM, h_io_stage, row_bytes);
            } else {
                const size_t bytes = static_cast<size_t>(n_tokens) * HC_DIM * sizeof(float);
                q_compute.memcpy(h_io_stage, d_res_hc, bytes).wait_and_throw();
                std::memcpy(capture.residuals, h_io_stage, bytes);
            }
        }
        if (n_tokens > 1 && !verify_pair) {
            flush_promotions();
        }
        if (trace_tok == 1) trace.end_step();
        if (bridge_on) pool->suspend();

        if (dbg_t && current_fwd_id == 2 && n_tokens == 1) {
            q_compute.wait_and_throw();
            dbg_flush("base");
        }
        host_state.n_pos += n_tokens;
    }

    // The MTP draft's input rows of a prefill chunk, on the GPU: for token t, the normalized
    // embedding next to the normalized trunk residual of position t - 1 (prev0 for t = 0, else
    // d_res_hc row t - 1, which the forward just wrote), times eh_proj (Q5_K 4096 -> 2048 per
    // stream row; float activations in fp16 on the XMX engines, close to the host's f32 matmul). The host draft then only runs hc_mix and its attention history on the
    // result (Qwen4MtpDraft::forward_prefill) instead of the eh_proj matmul on the CPU. Runs
    // after the forward, in the union scratch, in pieces that fit it. QWEN4_NO_MTP_GPU_PREFILL=1
    // leaves the whole draft prefill on the host.
    void mtp_prefill_eh(int32_t n_tokens, const float * h_prev0, float * h_out) {
        constexpr size_t EH = 2 * D_MODEL;
        constexpr size_t per_tok = D_MODEL * sizeof(float)                               // emb
                                 + HC_MULT * EH * sizeof(float)                          // eh rows
                                 + static_cast<size_t>(HC_DIM) * sizeof(float) + 3 * 64; // res + align
        const size_t head = align_up(static_cast<size_t>(HC_DIM) * sizeof(float), 64);
        const int32_t piece = static_cast<int32_t>(std::clamp<size_t>((d_union_bytes - head) / per_tok, 1, n_tokens));
        float * d_prev0 = reinterpret_cast<float *>(d_union_base);
        uint8_t * base = d_union_base + head;
        float * d_e  = reinterpret_cast<float *>(base);
        float * d_eh = reinterpret_cast<float *>(base + align_up(static_cast<size_t>(piece) * D_MODEL * sizeof(float), 64));
        float * d_r = reinterpret_cast<float *>(
            reinterpret_cast<uint8_t *>(d_eh) + align_up(static_cast<size_t>(piece) * HC_MULT * EH * sizeof(float), 64));
        std::memcpy(h_io_stage, h_prev0, static_cast<size_t>(HC_DIM) * sizeof(float));
        q_compute.memcpy(d_prev0, h_io_stage, static_cast<size_t>(HC_DIM) * sizeof(float)).wait_and_throw();
        for (int32_t c0 = 0; c0 < n_tokens; c0 += piece) {
            const int32_t cnt = std::min(piece, n_tokens - c0);
            q_compute.memcpy(d_e, d_emb + static_cast<size_t>(c0) * D_MODEL, static_cast<size_t>(cnt) * D_MODEL * sizeof(float));
            gpu::mtp::launch_mtp_rmsnorm_row(q_compute, d_e, d_mtp.enorm, cnt);
            if (c0 == 0) {
                gpu::mtp::launch_mtp_eh_input(q_compute, d_e, d_prev0, d_mtp.hnorm, d_eh, 1);
                if (cnt > 1) {
                    gpu::mtp::launch_mtp_eh_input(q_compute, d_e + D_MODEL, d_res_hc, d_mtp.hnorm,
                                                  d_eh + HC_MULT * EH, cnt - 1);
                }
            } else {
                gpu::mtp::launch_mtp_eh_input(q_compute, d_e, d_res_hc + static_cast<size_t>(c0 - 1) * HC_DIM,
                                              d_mtp.hnorm, d_eh, cnt);
            }
            gpu::launch_matmul_f32_xmx<GGMLType::Q5_K>(
                q_compute, d_mtp.eh_proj, static_cast<int32_t>(EH), D_MODEL, d_eh, d_r, D_MODEL, cnt * HC_MULT);
            const size_t bytes = static_cast<size_t>(cnt) * HC_DIM * sizeof(float);
            q_compute.memcpy(h_io_stage, d_r, bytes).wait_and_throw();
            std::memcpy(h_out + static_cast<size_t>(c0) * HC_DIM, h_io_stage, bytes);
        }
    }

    // Full GPU prefill of the MTP draft layer's QSA KV & indexer_k history.
    // Runs eh_proj -> hc_mix -> attn_k/attn_v/indexer_k -> k_norm+RoPE+FP16 on GPU,
    // downloading only the compact FP16 K/V (2 KB/tok) and idx_k (512 B/tok) to host mtp_qsa.
    void mtp_prefill_qsa_gpu(int32_t n_tokens, const float * h_prev0, QsaLayerState & mtp_qsa, int32_t mtp_start_pos) {
        constexpr size_t EH = 2 * D_MODEL;
        constexpr int32_t KV_ROWS = N_KV_HEADS * HEAD_DIM;
        constexpr size_t stage1_per_tok = D_MODEL * sizeof(float) + HC_MULT * EH * sizeof(float) + 256;
        constexpr size_t stage2_per_tok = static_cast<size_t>(HC_DIM) * sizeof(float)              // xn
                                        + static_cast<size_t>(HC_DIM / 32) * sizeof(gpu::BlockQ8_1) // xn_q8
                                        + static_cast<size_t>(HC_DOWN_INJ_ROWS) * sizeof(float)    // lo_inj
                                        + static_cast<size_t>(HC_LOW_RANK) * sizeof(float)         // lo_silu
                                        + static_cast<size_t>(HC_LOW_RANK / 32) * sizeof(gpu::BlockQ8_1) // lo_silu_q8
                                        + static_cast<size_t>(HC_DIM) * sizeof(float)              // gate
                                        + static_cast<size_t>(D_MODEL) * sizeof(float)             // mixed
                                        + static_cast<size_t>(D_MODEL / 32) * sizeof(gpu::BlockQ8_1) // mixed_q8
                                        + static_cast<size_t>(HC_MULT) * sizeof(float)             // inject
                                        + static_cast<size_t>(KV_ROWS) * 2 * sizeof(float)         // k_f32, v_f32
                                        + static_cast<size_t>(IDX_DIM) * sizeof(float)             // ik_f32
                                        + static_cast<size_t>(KV_ROWS) * 2 * sizeof(uint16_t)      // k16, v16
                                        + 16 * 64;
        constexpr size_t per_tok = static_cast<size_t>(HC_DIM) * sizeof(float)                     // d_r
                                 + (stage1_per_tok > stage2_per_tok ? stage1_per_tok : stage2_per_tok) + 1024;
        const size_t head = align_up(static_cast<size_t>(HC_DIM) * sizeof(float), 64);
        const size_t io_per_tok = static_cast<size_t>(KV_ROWS) * 2 * sizeof(uint16_t)
                                + static_cast<size_t>(IDX_DIM) * sizeof(float) + 256;
        const size_t max_u_piece  = (d_union_bytes > head + 4096) ? ((d_union_bytes - head - 4096) / per_tok) : 1;
        const size_t max_io_piece = (h_io_bytes > 4096) ? ((h_io_bytes - 4096) / io_per_tok) : 1;
        const int32_t piece = static_cast<int32_t>(std::clamp<size_t>(std::min(max_u_piece, max_io_piece), 1, n_tokens));

        float * d_prev0 = reinterpret_cast<float *>(d_union_base);
        size_t off_r = align_up(head, 64);
        float * d_r = reinterpret_cast<float *>(d_union_base + off_r);
        const size_t work_base = align_up(off_r + static_cast<size_t>(piece) * HC_DIM * sizeof(float), 64);

        // Stage 1 buffers (live during eh_proj)
        size_t o1 = work_base;
        auto alloc1 = [&](size_t bytes) -> uint8_t * {
            o1 = align_up(o1, 64); uint8_t * p = d_union_base + o1; o1 += bytes; return p;
        };
        float * d_e  = reinterpret_cast<float *>(alloc1(static_cast<size_t>(piece) * D_MODEL * sizeof(float)));
        float * d_eh = reinterpret_cast<float *>(alloc1(static_cast<size_t>(piece) * HC_MULT * EH * sizeof(float)));

        // Stage 2 buffers (live after eh_proj, aliasing Stage 1)
        size_t o2 = work_base;
        auto alloc2 = [&](size_t bytes) -> uint8_t * {
            o2 = align_up(o2, 64); uint8_t * p = d_union_base + o2; o2 += bytes; return p;
        };
        float * xn             = reinterpret_cast<float *>(alloc2(static_cast<size_t>(piece) * HC_DIM * sizeof(float)));
        auto *  xn_q8          = reinterpret_cast<gpu::BlockQ8_1 *>(alloc2(static_cast<size_t>(piece) * (HC_DIM / 32) * sizeof(gpu::BlockQ8_1)));
        float * lo_inj         = reinterpret_cast<float *>(alloc2(static_cast<size_t>(piece) * HC_DOWN_INJ_ROWS * sizeof(float)));
        float * lo_silu        = reinterpret_cast<float *>(alloc2(static_cast<size_t>(piece) * HC_LOW_RANK * sizeof(float)));
        auto *  lo_silu_q8     = reinterpret_cast<gpu::BlockQ8_1 *>(alloc2(static_cast<size_t>(piece) * (HC_LOW_RANK / 32) * sizeof(gpu::BlockQ8_1)));
        float * gate           = reinterpret_cast<float *>(alloc2(static_cast<size_t>(piece) * HC_DIM * sizeof(float)));
        float * mixed          = reinterpret_cast<float *>(alloc2(static_cast<size_t>(piece) * D_MODEL * sizeof(float)));
        auto *  mixed_q8       = reinterpret_cast<gpu::BlockQ8_1 *>(alloc2(static_cast<size_t>(piece) * (D_MODEL / 32) * sizeof(gpu::BlockQ8_1)));
        float * inject_tmp     = reinterpret_cast<float *>(alloc2(static_cast<size_t>(piece) * HC_MULT * sizeof(float)));
        float * d_k_f32        = reinterpret_cast<float *>(alloc2(static_cast<size_t>(piece) * KV_ROWS * sizeof(float)));
        float * d_v_f32        = reinterpret_cast<float *>(alloc2(static_cast<size_t>(piece) * KV_ROWS * sizeof(float)));
        float * d_ik_f32       = reinterpret_cast<float *>(alloc2(static_cast<size_t>(piece) * IDX_DIM * sizeof(float)));
        uint16_t * d_k16       = reinterpret_cast<uint16_t *>(alloc2(static_cast<size_t>(piece) * KV_ROWS * sizeof(uint16_t)));
        uint16_t * d_v16       = reinterpret_cast<uint16_t *>(alloc2(static_cast<size_t>(piece) * KV_ROWS * sizeof(uint16_t)));

        std::memcpy(h_io_stage, h_prev0, static_cast<size_t>(HC_DIM) * sizeof(float));
        q_compute.memcpy(d_prev0, h_io_stage, static_cast<size_t>(HC_DIM) * sizeof(float)).wait_and_throw();

        const float * idx_k_norm_w = weights->mtp->layer.indexer_k_norm.as<float>();

        for (int32_t c0 = 0; c0 < n_tokens; c0 += piece) {
            const int32_t cnt = std::min(piece, n_tokens - c0);
            q_compute.memcpy(d_e, d_emb + static_cast<size_t>(c0) * D_MODEL, static_cast<size_t>(cnt) * D_MODEL * sizeof(float));
            gpu::mtp::launch_mtp_rmsnorm_row(q_compute, d_e, d_mtp.enorm, cnt);
            if (c0 == 0) {
                gpu::mtp::launch_mtp_eh_input(q_compute, d_e, d_prev0, d_mtp.hnorm, d_eh, 1);
                if (cnt > 1) {
                    gpu::mtp::launch_mtp_eh_input(q_compute, d_e + D_MODEL, d_res_hc, d_mtp.hnorm,
                                                  d_eh + HC_MULT * EH, cnt - 1);
                }
            } else {
                gpu::mtp::launch_mtp_eh_input(q_compute, d_e, d_res_hc + static_cast<size_t>(c0 - 1) * HC_DIM,
                                              d_mtp.hnorm, d_eh, cnt);
            }
            gpu::launch_matmul_f32_xmx<GGMLType::Q5_K>(
                q_compute, d_mtp.eh_proj, static_cast<int32_t>(EH), D_MODEL, d_eh, d_r, D_MODEL, cnt * HC_MULT);

            // hc_mix(attn) on GPU using d_mtp.hc_attn_* (all Q5_K), self-contained in d_union_base
            gpu::launch_grouped_rmsnorm(q_compute, d_r, d_mtp.hc_attn_norm, xn, cnt * HC_MULT, HC_MULT, D_MODEL, xn_q8);
            gpu::launch_matmul_q8_1_batch<GGMLType::Q5_K>(
                q_compute, d_mtp.hc_attn_down_inject, HC_DIM, HC_DOWN_INJ_ROWS, xn_q8, lo_inj, HC_DOWN_INJ_ROWS, cnt, false);
            gpu::launch_hc_scale_silu_inject(
                q_compute, lo_inj, HC_DOWN_INJ_ROWS, true, lo_silu, inject_tmp, cnt, lo_silu_q8);
            gpu::launch_matmul_q8_1_batch<GGMLType::Q5_K>(
                q_compute, d_mtp.hc_attn_up, HC_LOW_RANK, HC_DIM, lo_silu_q8, gate, HC_DIM, cnt, false);
            gpu::launch_hc_stream_mix(q_compute, xn, gate, mixed, cnt, mixed_q8);

            // K, V (Q5_K) and indexer_k (BF16) projections
            gpu::launch_matmul_q8_1_batch<GGMLType::Q5_K>(
                q_compute, d_mtp.attn_k, D_MODEL, KV_ROWS, mixed_q8, d_k_f32, KV_ROWS, cnt, false);
            gpu::launch_matmul_q8_1_batch<GGMLType::Q5_K>(
                q_compute, d_mtp.attn_v, D_MODEL, KV_ROWS, mixed_q8, d_v_f32, KV_ROWS, cnt, false);
            if (cnt >= 64 && !gpu::xmx_disabled()) {
                gpu::launch_matmul_f32_xmx<GGMLType::BF16>(
                    q_compute, d_mtp.indexer_k_proj, D_MODEL, IDX_DIM, mixed, d_ik_f32, IDX_DIM, cnt);
            } else {
                gpu::launch_matmul(q_compute, GGMLType::BF16, d_mtp.indexer_k_proj, D_MODEL, IDX_DIM,
                                   mixed, D_MODEL, d_ik_f32, IDX_DIM, cnt);
            }
            gpu::launch_mtp_kv_rope_fp16(
                q_compute, d_k_f32, d_v_f32, d_mtp.attn_k_norm, d_k16, d_v16, mtp_start_pos + c0, cnt,
                d_mrope_tab, mrope_cells, mrope_delta);

            const size_t kv_bytes = static_cast<size_t>(cnt) * KV_ROWS * sizeof(uint16_t);
            const size_t ik_bytes = static_cast<size_t>(cnt) * IDX_DIM * sizeof(float);
            uint16_t * hk = reinterpret_cast<uint16_t *>(h_io_stage);
            uint16_t * hv = reinterpret_cast<uint16_t *>(h_io_stage + align_up(kv_bytes, 64));
            float * hik   = reinterpret_cast<float *>(h_io_stage + align_up(kv_bytes, 64) * 2);
            q_compute.memcpy(hk, d_k16, kv_bytes);
            q_compute.memcpy(hv, d_v16, kv_bytes);
            q_compute.memcpy(hik, d_ik_f32, ik_bytes).wait_and_throw();

            for (int32_t t = 0; t < cnt; ++t) {
                const int32_t p = mtp_start_pos + c0 + t;
                std::memcpy(mtp_qsa.ensure_k_slot(p), hk + static_cast<size_t>(t) * KV_ROWS, KV_ROWS * sizeof(uint16_t));
                std::memcpy(mtp_qsa.ensure_v_slot(p), hv + static_cast<size_t>(t) * KV_ROWS, KV_ROWS * sizeof(uint16_t));
                const float * ik_raw = hik + static_cast<size_t>(t) * IDX_DIM;
                const int32_t rem = p % IDX_KPOOL;
                if (rem < IDX_KPOOL - 1) {
                    std::memcpy(mtp_qsa.tail_k_raw.data() + rem * IDX_DIM, ik_raw, IDX_DIM * sizeof(float));
                } else {
                    const int32_t b = p / IDX_KPOOL;
                    float pooled[IDX_DIM];
                    const float inv_k = 1.0f / static_cast<float>(IDX_KPOOL);
                    for (int64_t d = 0; d < IDX_DIM; ++d) {
                        pooled[d] = (mtp_qsa.tail_k_raw[0 * IDX_DIM + d] +
                                     mtp_qsa.tail_k_raw[1 * IDX_DIM + d] +
                                     mtp_qsa.tail_k_raw[2 * IDX_DIM + d] +
                                     ik_raw[d]) * inv_k;
                    }
                    rmsnorm_f32(pooled, idx_k_norm_w, pooled, IDX_DIM, RMS_EPS);
                    apply_imrope_1d_inplace(pooled, IDX_DIM, b * IDX_KPOOL);
                    uint16_t * dst_pool = mtp_qsa.pooled_k.data() + static_cast<size_t>(b) * IDX_DIM;
                    for (int64_t d = 0; d < IDX_DIM; ++d) {
                        dst_pool[d] = fp32_to_fp16(pooled[d]);
                    }
                }
            }
        }
    }

    void reject_second_token(Qwen4State & host_state) {
        assert(d_first_ple_hist && host_state.n_pos >= 2);
        std::swap(d_ple_conv_hist, d_first_ple_hist);
        d_recr_ssm_state.swap(d_first_ssm);
        // QSA writes each raw key at pos % IDX_KPOOL. The replacement token
        // overwrites a rejected tail entry before pooling can read it. If the
        // rejected token finished a block, n_pos hides that pooled key until
        // the replacement recomputes it from the three committed tail rows.
        for (int32_t & pos : recr_conv_ring_pos) pos = (pos + gpu::SSM_CONV_RING - 1) & gpu::SSM_CONV_RING_MASK;
        host_state.ple.prev_tokens = first_ple_tokens;
        --host_state.n_pos;
        for (int32_t qi = 0; qi < N_QSA_LAYERS; ++qi) {
            if (stage_valid[qi] > host_state.n_pos) stage_valid[qi] = host_state.n_pos;
            if (kv_host_valid[qi] > host_state.n_pos) kv_host_valid[qi] = host_state.n_pos;
        }
    }

    // ======================= GPU MTP DRAFT (blk.40) =======================
    // Everything of the draft except the routed experts runs on the GPU from one recorded
    // command graph per variant (n_tokens = 1 and 2).  The routed experts come from a small
    // dedicated VRAM cache of MTP slots; a miss is computed on the CPU by the existing CPU
    // expert code while the GPU waits, exactly like the decode graph's MoE bridge.
    struct MtpDensePtrs {
        const uint8_t * eh_proj   = nullptr;
        const float *   enorm     = nullptr;
        const float *   hnorm     = nullptr;
        const float *   head_norm = nullptr;
        const uint8_t * head_down = nullptr;
        const uint8_t * head_up   = nullptr;
        // The draft's QSA layer (all Q5_K except the F32 norms and the BF16 indexer)
        const float *   hc_attn_norm        = nullptr;
        const uint8_t * hc_attn_down_inject = nullptr;
        const uint8_t * hc_attn_up          = nullptr;
        const float *   hc_ffn_norm         = nullptr;
        const uint8_t * hc_ffn_down_inject  = nullptr;
        const uint8_t * hc_ffn_up           = nullptr;
        const uint8_t * attn_q       = nullptr;
        const uint8_t * attn_k       = nullptr;
        const uint8_t * attn_v       = nullptr;
        const float *   attn_q_norm  = nullptr;
        const float *   attn_k_norm  = nullptr;
        const uint8_t * attn_output  = nullptr;
        const uint8_t * indexer_q_proj = nullptr;
        const uint8_t * indexer_k_proj = nullptr;
        const float *   indexer_q_norm  = nullptr;
        const float *   indexer_k_norm  = nullptr;
        const float *   ffn_gate_inp       = nullptr;
        const float *   ffn_gate_inp_shexp = nullptr;
        const uint8_t * ffn_gate_shexp     = nullptr;
        const uint8_t * ffn_up_shexp       = nullptr;
        const uint8_t * ffn_down_shexp     = nullptr;
    };
    MtpDensePtrs d_mtp{};
    // Device scratch of the draft (its own, so the decode / verify buffers are untouched)
    float *   d_mtp_emb     = nullptr;   // 2 x D_MODEL
    float *   d_mtp_eh      = nullptr;   // 2 x HC_MULT x 2*D_MODEL
    gpu::BlockQ8_1 * d_mtp_eh_q8 = nullptr; // 2 x HC_MULT x (2*D_MODEL/32)
    float *   d_mtp_res     = nullptr;   // 2 x HC_DIM
    float *   d_mtp_xn      = nullptr;   // HC_DIM
    float *   d_mtp_lo      = nullptr;   // HC_LOW_RANK
    float *   d_mtp_mixed   = nullptr;   // 2 x D_MODEL
    gpu::BlockQ8_1 * d_mtp_mixed_q8 = nullptr;   // 2 x D_MODEL/32
    float *   d_mtp_inject  = nullptr;   // 2 x HC_MULT
    float *   d_mtp_block   = nullptr;   // 2 x D_MODEL
    float *   d_mtp_qkv_raw = nullptr;   // QSA projections of one row
    float *   d_mtp_idx_qk  = nullptr;   // indexer q/k of one row
    float *   d_mtp_pq      = nullptr;   // N_Q_HEADS x HEAD_DIM
    float *   d_mtp_pg      = nullptr;
    uint16_t * d_mtp_pk     = nullptr;   // N_KV_HEADS x HEAD_DIM
    uint16_t * d_mtp_pv     = nullptr;
    uint16_t * d_mtp_k_stage = nullptr;  // rows 0..max_mtp_pos of the draft's own KV history
    uint16_t * d_mtp_v_stage = nullptr;
    float *   d_mtp_tail_k  = nullptr;   // IDX_KPOOL-1 x IDX_DIM
    uint16_t * d_mtp_pooled = nullptr;   // max_blocks x IDX_DIM
    float *   d_mtp_part_o  = nullptr;
    float *   d_mtp_part_ml = nullptr;
    float *   d_mtp_sel_scores = nullptr;       // max_blocks
    int32_t * d_mtp_sel_blocks = nullptr;       // IDX_TOP_BLOCKS
    // Host-page block cache of the draft layer (same layout as d_qsa_hc_*); 0 blocks = off.
    int32_t mtp_hc_blocks = 0;
    uint16_t * d_mtp_hc_k = nullptr;
    uint16_t * d_mtp_hc_v = nullptr;
    int32_t * d_mtp_hc_tags = nullptr;
    int32_t * d_mtp_sel_pos    = nullptr;       // QSA_SEL_MAX
    int32_t * d_mtp_sel_n      = nullptr;       // 4
    uint16_t * d_mtp_kv_step   = nullptr;       // 2 * 2 * QSA_KV_ROW ([k0,v0,k1,v1])
    const uint16_t ** d_mtp_k_pages = nullptr;  // qsa_max_pages
    const uint16_t ** d_mtp_v_pages = nullptr;  // qsa_max_pages
    float *   d_mtp_kqv     = nullptr;   // N_Q_HEADS x HEAD_DIM
    gpu::BlockQ8_1 * d_mtp_kqv_q8 = nullptr;
    float *   d_mtp_moe_logits = nullptr;   // 2 x (N_EXPERTS+1)
    gpu::DeviceHitPlan * d_mtp_hit_plan = nullptr;
    gpu::BlockQ8_1 * d_mtp_sh_hid_q8 = nullptr;
    gpu::BlockQ8_1 * d_mtp_hit_hid_q8 = nullptr;
    int32_t * d_mtp_pos      = nullptr;  // 2: position of row 0 and of row 1
    gpu::TopKEntry * d_mtp_argmax = nullptr;
    uint8_t * d_mtp_cache    = nullptr;  // the MTP expert slots
    uint8_t ** d_mtp_slot_ptrs = nullptr;
    // Host side
    float *   h_mtp_prev_res = nullptr;
    float *   h_mtp_emb      = nullptr;   // 2 x D_MODEL, the dequantized embedding rows
    int32_t * h_mtp_pos      = nullptr;
    gpu::TopKEntry * h_mtp_argmax = nullptr;
    float *   h_mtp_cpu_rows  = nullptr;  // [D_MODEL], the CPU experts of the draft
    uint32_t * h_mtp_ready    = nullptr;
    uint32_t * h_mtp_flag     = nullptr;
    uint32_t * h_mtp_spins    = nullptr;
    uint32_t * h_mtp_tmo      = nullptr;
    uint8_t * d_mtp_pkg       = nullptr;
    uint8_t * h_mtp_pkg       = nullptr;
    uint16_t * h_mtp_kv_step  = nullptr; // 2 * 2 * QSA_KV_ROW pinned copyback for sparse pages
    std::vector<uint16_t *> h_mtp_k_pages;
    std::vector<uint16_t *> h_mtp_v_pages;
    uint8_t * h_mtp_promo     = nullptr;
    uint8_t **h_mtp_promo_ptrs = nullptr;
    size_t mtp_promo_ring = 0;
    std::vector<sycl::event> mtp_promo_events;
    int32_t mtp_slot_count = 0;
    bool mtp_preload = false;  // All draft experts share the configured cache budget with the trunk.
    bool mtp_q4 = false;       // Compress GPU MTP draft experts Q5_K -> Q4_K (saves 96 MiB VRAM).
    size_t mtp_expert_bytes() const {
        return mtp_q4 ? gpu::mtp::MTP_Q4_EXPERT_BYTES : gpu::mtp::MTP_EXPERT_BYTES;
    }
    bool mtp_moe_device_only = false;
    int32_t mtp_slot_of[N_EXPERTS]{};
    std::vector<uint32_t> mtp_freq;
    std::vector<uint64_t> mtp_last_use;
    uint64_t mtp_fwd = 0;
    uint64_t mtp_hit_count = 0;
    uint64_t mtp_lookup_count = 0;
    uint64_t mtp_promotion_count = 0;
    int32_t mtp_pos_host = 0;            // next draft position
    int32_t mtp_stage_valid = 0;         // valid draft KV prefix across VRAM and host pages
    int32_t mtp_stage_rows = 0;
    std::unique_ptr<ExecGraph> g_mtp1, g_mtp2;
    std::unique_ptr<ExecGraph> g_mtp1_sparse, g_mtp2_sparse;
    bool mtp_sparse_recorded = false;
    uint64_t mtp_steps = 0;
    static constexpr uint32_t MTP_SPIN_BOUND = 200000;   // ~0.3 s
    static constexpr size_t MTP_PROMO_RING = 8;
    static constexpr size_t MTP_PKG_BYTES =
        static_cast<size_t>(gpu::CTRL_PKG_HDR_BYTES) + D_MODEL * sizeof(float);

    static int32_t mtp_cache_slots() {
        const char * e = std::getenv("QWEN4_MTP_CACHE_SLOTS");
        return e ? std::atoi(e) : 0;
    }

    // Uploads the draft's dense weights into their own device allocation (all Q5_K / F32 /
    // BF16 in GGUF layout: the Q5_K block is 176 B in both layouts, so nothing is repacked).
    bool setup_mtp_dense(const Qwen4Weights & w, std::string & err) {
        if (!w.mtp || mtp_dense_base) return true; // the prompt prefill may have placed them

        const auto & m = w.mtp.value();
        const auto & lw = m.layer;
        size_t off = 0;
        // Pass 1: offsets.  (The first tensor sits at offset 0: an offset must never be
        // carried in a pointer here, or "offset 0" reads as "not placed".)
        std::vector<std::pair<size_t, const TensorRef *>> todo;
        auto add = [&](const TensorRef & t) {
            if (!t.valid()) return;
            off = align_up(off, 64);
            todo.emplace_back(off, &t);
            off += t.nbytes;
        };
        add(m.eh_proj); add(m.enorm); add(m.hnorm);
        add(m.head_norm); add(m.head_down); add(m.head_up);
        add(lw.hc_attn_norm); add(lw.hc_attn_down_inject); add(lw.hc_attn_up);
        add(lw.hc_ffn_norm); add(lw.hc_ffn_down_inject); add(lw.hc_ffn_up);
        add(lw.attn_q); add(lw.attn_k); add(lw.attn_v);
        add(lw.attn_q_norm); add(lw.attn_k_norm); add(lw.attn_output);
        add(lw.indexer_q_proj); add(lw.indexer_k_proj);
        add(lw.indexer_q_norm); add(lw.indexer_k_norm);
        add(lw.ffn_gate_inp); add(lw.ffn_gate_inp_shexp);
        add(lw.ffn_gate_shexp); add(lw.ffn_up_shexp); add(lw.ffn_down_shexp);
        const size_t total = align_up(off, 64);
        uint8_t * base = sycl::malloc_device<uint8_t>(total, q_compute);
        if (!base) {
            err = "sycl::malloc_device failed for the MTP dense weights (" + std::to_string(total >> 20) + " MiB)";
            return false;
        }
        for (const auto & [o, t] : todo) {
            const uint8_t * dst = base + o;
            const uint8_t * src = t->data;
            size_t done = 0;
            while (done < t->nbytes) {
                const size_t len = std::min(h_io_bytes, t->nbytes - done);
                std::memcpy(h_io_stage, src + done, len);
                q_compute.memcpy(const_cast<uint8_t *>(dst) + done, h_io_stage, len).wait_and_throw();
                done += len;
            }
        }
        auto at = [&](const TensorRef & t) -> const uint8_t * {
            for (const auto & [o, tp] : todo) if (tp == &t) return base + o;
            return nullptr;
        };
        auto atf = [&](const TensorRef & t) -> const float * {
            return reinterpret_cast<const float *>(at(t));
        };
        d_mtp.eh_proj = at(m.eh_proj);
        d_mtp.enorm = atf(m.enorm);
        d_mtp.hnorm = atf(m.hnorm);
        d_mtp.head_norm = atf(m.head_norm);
        d_mtp.head_down = at(m.head_down);
        d_mtp.head_up = at(m.head_up);
        d_mtp.hc_attn_norm = atf(lw.hc_attn_norm);
        d_mtp.hc_attn_down_inject = at(lw.hc_attn_down_inject);
        d_mtp.hc_attn_up = at(lw.hc_attn_up);
        d_mtp.hc_ffn_norm = atf(lw.hc_ffn_norm);
        d_mtp.hc_ffn_down_inject = at(lw.hc_ffn_down_inject);
        d_mtp.hc_ffn_up = at(lw.hc_ffn_up);
        d_mtp.attn_q = at(lw.attn_q);
        d_mtp.attn_k = at(lw.attn_k);
        d_mtp.attn_v = at(lw.attn_v);
        d_mtp.attn_q_norm = atf(lw.attn_q_norm);
        d_mtp.attn_k_norm = atf(lw.attn_k_norm);
        d_mtp.attn_output = at(lw.attn_output);
        d_mtp.indexer_q_proj = at(lw.indexer_q_proj);
        d_mtp.indexer_k_proj = at(lw.indexer_k_proj);
        d_mtp.indexer_q_norm = atf(lw.indexer_q_norm);
        d_mtp.indexer_k_norm = atf(lw.indexer_k_norm);
        d_mtp.ffn_gate_inp = atf(lw.ffn_gate_inp);
        d_mtp.ffn_gate_inp_shexp = atf(lw.ffn_gate_inp_shexp);
        d_mtp.ffn_gate_shexp = at(lw.ffn_gate_shexp);
        d_mtp.ffn_up_shexp = at(lw.ffn_up_shexp);
        d_mtp.ffn_down_shexp = at(lw.ffn_down_shexp);
        mtp_dense_base = base;
        mtp_device_bytes += total;
        return true;
    }
    uint8_t * mtp_dense_base = nullptr;
    size_t mtp_device_bytes = 0;

    // ---- MTP draft: buffers, expert cache, graph, step ----
    bool setup_mtp_buffers(const Qwen4Weights & w, std::string & err) {
        if (!w.mtp) return true;
        const auto & lw = w.mtp->layer;
        if (lw.ffn_gate_exps.type != GGMLType::Q5_K || lw.ffn_up_exps.type != GGMLType::Q5_K ||
            lw.ffn_down_exps.type != GGMLType::Q5_K ||
            lw.ffn_gate_exps.nbytes / N_EXPERTS != gpu::mtp::MTP_GATE_BYTES ||
            lw.ffn_up_exps.nbytes / N_EXPERTS != gpu::mtp::MTP_UP_BYTES ||
            lw.ffn_down_exps.nbytes / N_EXPERTS != gpu::mtp::MTP_DOWN_BYTES) {
            err = "the MTP expert layout does not match the Q5_K draft kernels";
            return false;
        }
        const int32_t C = std::max(1, opts.max_ctx);
        mtp_stage_rows = std::min(C, std::min(qsa_stage_rows, KV_PAGE_TOKENS));
        size_t off = 0;
        auto a = [&](size_t bytes) -> size_t { off = align_up(off, 64); const size_t r = off; off += bytes; return r; };
        const size_t o_emb     = a(2 * static_cast<size_t>(D_MODEL) * sizeof(float));
        const size_t o_eh      = a(2 * static_cast<size_t>(HC_MULT) * 2 * D_MODEL * sizeof(float));
        const size_t o_ehq8    = a(2 * static_cast<size_t>(HC_MULT) * (2 * D_MODEL / 32) * sizeof(gpu::BlockQ8_1));
        const size_t o_res     = a(2 * static_cast<size_t>(HC_DIM) * sizeof(float));
        const size_t o_xn      = a(static_cast<size_t>(HC_DIM) * sizeof(float));
        const size_t o_lo      = a(static_cast<size_t>(HC_LOW_RANK) * sizeof(float));
        const size_t o_mixed   = a(2 * static_cast<size_t>(D_MODEL) * sizeof(float));
        const size_t o_mixedq8 = a(2 * static_cast<size_t>(D_MODEL / 32) * sizeof(gpu::BlockQ8_1));
        const size_t o_inject  = a(2 * static_cast<size_t>(HC_MULT) * sizeof(float));
        const size_t o_block   = a(2 * static_cast<size_t>(D_MODEL) * sizeof(float));
        constexpr int32_t QKV_ROWS = N_Q_HEADS * HEAD_DIM * 2 + 2 * N_KV_HEADS * HEAD_DIM;
        constexpr int32_t IDX_ROWS = (IDX_HEADS + 1) * IDX_DIM;
        const size_t o_qkv     = a(static_cast<size_t>(QKV_ROWS) * sizeof(float));
        const size_t o_idx     = a(static_cast<size_t>(IDX_ROWS) * sizeof(float));
        const size_t o_pq      = a(static_cast<size_t>(N_Q_HEADS) * HEAD_DIM * sizeof(float));
        const size_t o_pg      = a(static_cast<size_t>(N_Q_HEADS) * HEAD_DIM * sizeof(float));
        const size_t o_pk      = a(static_cast<size_t>(N_KV_HEADS) * HEAD_DIM * sizeof(uint16_t));
        const size_t o_pv      = a(static_cast<size_t>(N_KV_HEADS) * HEAD_DIM * sizeof(uint16_t));
        const size_t o_kstage  = a(static_cast<size_t>(mtp_stage_rows) * N_KV_HEADS * HEAD_DIM * sizeof(uint16_t));
        const size_t o_vstage  = a(static_cast<size_t>(mtp_stage_rows) * N_KV_HEADS * HEAD_DIM * sizeof(uint16_t));
        const size_t o_tail    = a(static_cast<size_t>(IDX_KPOOL - 1) * IDX_DIM * sizeof(float));
        const size_t o_pooled  = a(static_cast<size_t>(max_blocks) * IDX_DIM * sizeof(uint16_t));
        const size_t part_rows = static_cast<size_t>(N_KV_HEADS) * gpu::QSA_SPLITS_MAX * GQA_GROUP;
        const size_t o_parto   = a(part_rows * HEAD_DIM * sizeof(float));
        const size_t o_partml  = a(part_rows * 2 * sizeof(float));
        const size_t o_selsc   = a(static_cast<size_t>(max_blocks) * sizeof(float));
        const size_t o_selblk  = a(static_cast<size_t>(IDX_TOP_BLOCKS) * sizeof(int32_t));
        const size_t o_selpos  = a(static_cast<size_t>(gpu::QSA_SEL_MAX) * sizeof(int32_t));
        const size_t o_seln    = a(4 * sizeof(int32_t));
        const size_t o_kvstep  = a(4 * static_cast<size_t>(QSA_KV_ROW) * sizeof(uint16_t));
        const size_t o_kpages  = a(static_cast<size_t>(qsa_max_pages) * sizeof(const uint16_t *));
        const size_t o_vpages  = a(static_cast<size_t>(qsa_max_pages) * sizeof(const uint16_t *));
        const size_t o_kqv     = a(static_cast<size_t>(N_Q_HEADS) * HEAD_DIM * sizeof(float));
        const size_t o_kqvq8   = a(static_cast<size_t>(N_Q_HEADS * HEAD_DIM / 32) * sizeof(gpu::BlockQ8_1));
        const size_t o_moelog  = a(2 * static_cast<size_t>(N_EXPERTS + 1) * sizeof(float));
        const size_t o_plan    = a(2 * sizeof(gpu::DeviceHitPlan));
        const size_t o_shhid   = a(2 * static_cast<size_t>(D_FF_SHEXP / 32) * sizeof(gpu::BlockQ8_1));
        const size_t o_hithid  = a(2 * static_cast<size_t>(N_EXPERTS_USED) * (D_FF_EXP / 32) * sizeof(gpu::BlockQ8_1));
        const size_t o_pos     = a(2 * sizeof(int32_t));
        const size_t o_argmax    = a(gpu::mtp::ARGMAX_CHUNKS * sizeof(gpu::TopKEntry));
        const size_t o_slotp   = a(static_cast<size_t>(N_EXPERTS) * sizeof(uint8_t *));
        const size_t o_pkg     = a(2 * MTP_PKG_BYTES);
        mtp_hc_blocks = C > mtp_stage_rows ? qsa_hc_blocks_for(C) : 0;
        const size_t mtp_hc_bytes = static_cast<size_t>(mtp_hc_blocks) * IDX_KPOOL * N_KV_HEADS * HEAD_DIM * sizeof(uint16_t);
        const size_t o_hck     = a(mtp_hc_bytes);
        const size_t o_hcv     = a(mtp_hc_bytes);
        const size_t o_hctags  = a(2 * static_cast<size_t>(mtp_hc_blocks) * sizeof(int32_t));
        const size_t total = align_up(off, 64);
        uint8_t * base = sycl::malloc_device<uint8_t>(total, q_compute);
        if (!base) {
            err = "sycl::malloc_device failed for the MTP draft scratch (" + std::to_string(total >> 20) + " MiB)";
            return false;
        }
        q_compute.memset(base, 0, total).wait_and_throw();
        mtp_scratch_base = base;
        mtp_device_bytes += total;
        auto f = [&](size_t o) -> float * { return reinterpret_cast<float *>(base + o); };
        auto u = [&](size_t o) -> uint16_t * { return reinterpret_cast<uint16_t *>(base + o); };
        auto q8 = [&](size_t o) -> gpu::BlockQ8_1 * { return reinterpret_cast<gpu::BlockQ8_1 *>(base + o); };
        d_mtp_emb = f(o_emb); d_mtp_eh = f(o_eh); d_mtp_eh_q8 = q8(o_ehq8); d_mtp_res = f(o_res);
        d_mtp_xn = f(o_xn); d_mtp_lo = f(o_lo);
        d_mtp_mixed = f(o_mixed); d_mtp_mixed_q8 = q8(o_mixedq8);
        d_mtp_inject = f(o_inject); d_mtp_block = f(o_block);
        d_mtp_qkv_raw = f(o_qkv); d_mtp_idx_qk = f(o_idx);
        d_mtp_pq = f(o_pq); d_mtp_pg = f(o_pg); d_mtp_pk = u(o_pk); d_mtp_pv = u(o_pv);
        d_mtp_k_stage = u(o_kstage); d_mtp_v_stage = u(o_vstage);
        d_mtp_tail_k = f(o_tail); d_mtp_pooled = u(o_pooled);
        d_mtp_part_o = f(o_parto); d_mtp_part_ml = f(o_partml);
        d_mtp_sel_scores = f(o_selsc);
        d_mtp_sel_blocks = reinterpret_cast<int32_t *>(base + o_selblk);
        d_mtp_sel_pos    = reinterpret_cast<int32_t *>(base + o_selpos);
        d_mtp_sel_n      = reinterpret_cast<int32_t *>(base + o_seln);
        d_mtp_kv_step    = u(o_kvstep);
        d_mtp_k_pages    = reinterpret_cast<const uint16_t **>(base + o_kpages);
        d_mtp_v_pages    = reinterpret_cast<const uint16_t **>(base + o_vpages);
        d_mtp_kqv = f(o_kqv); d_mtp_kqv_q8 = q8(o_kqvq8);
        d_mtp_moe_logits = f(o_moelog);
        d_mtp_hit_plan = reinterpret_cast<gpu::DeviceHitPlan *>(base + o_plan);
        d_mtp_sh_hid_q8 = q8(o_shhid); d_mtp_hit_hid_q8 = q8(o_hithid);
        d_mtp_pos = reinterpret_cast<int32_t *>(base + o_pos);
        d_mtp_argmax = reinterpret_cast<gpu::TopKEntry *>(base + o_argmax);
        d_mtp_slot_ptrs = reinterpret_cast<uint8_t **>(base + o_slotp);
        d_mtp_pkg = base + o_pkg;
        if (mtp_hc_blocks > 0) {
            d_mtp_hc_k = u(o_hck); d_mtp_hc_v = u(o_hcv);
            d_mtp_hc_tags = reinterpret_cast<int32_t *>(base + o_hctags);
            mtp_hc_invalidate();
            q_compute.wait_and_throw();
        }

        h_mtp_prev_res = host_new<float>(2 * HC_DIM);
        h_mtp_emb      = host_new<float>(2 * D_MODEL);
        h_mtp_pos      = host_new<int32_t>(2);
        h_mtp_argmax     = host_new<gpu::TopKEntry>(gpu::mtp::ARGMAX_CHUNKS);
        h_mtp_cpu_rows = host_new<float>(D_MODEL);
        h_mtp_ready    = host_new<uint32_t>(64);
        h_mtp_flag     = host_new<uint32_t>(64);
        h_mtp_spins    = host_new<uint32_t>(64);
        h_mtp_tmo      = host_new<uint32_t>(64);
        h_mtp_pkg      = host_new<uint8_t>(2 * MTP_PKG_BYTES);
        h_mtp_kv_step  = host_new<uint16_t>(4 * QSA_KV_ROW);
        h_mtp_promo     = host_new<uint8_t>(MTP_PROMO_RING * mtp_expert_bytes());
        h_mtp_promo_ptrs = host_new<uint8_t *>(MTP_PROMO_RING);
        if (!h_mtp_prev_res || !h_mtp_emb || !h_mtp_pos || !h_mtp_argmax || !h_mtp_cpu_rows ||
            !h_mtp_ready || !h_mtp_flag || !h_mtp_spins || !h_mtp_tmo || !h_mtp_pkg || !h_mtp_kv_step ||
            !h_mtp_promo || !h_mtp_promo_ptrs) {
            err = "sycl::malloc_host failed for the MTP draft handshake buffers";
            return false;
        }
        h_mtp_k_pages.assign(static_cast<size_t>(qsa_max_pages), nullptr);
        h_mtp_v_pages.assign(static_cast<size_t>(qsa_max_pages), nullptr);
        std::memset(h_mtp_ready, 0, 64 * sizeof(uint32_t));
        std::memset(h_mtp_flag, 0, 64 * sizeof(uint32_t));
        std::memset(h_mtp_spins, 0, 64 * sizeof(uint32_t));
        std::memset(h_mtp_tmo, 0, 64 * sizeof(uint32_t));
        std::memset(h_mtp_cpu_rows, 0, D_MODEL * sizeof(float));

        // The MTP expert cache: slots of the same layout as the trunk's experts.
        mtp_slot_count = mtp_preload ? N_EXPERTS : std::clamp(mtp_cache_slots(), 0, N_EXPERTS);
        if (mtp_slot_count > 0) {
            const size_t bytes = static_cast<size_t>(mtp_slot_count) * mtp_expert_bytes();
            d_mtp_cache = sycl::malloc_device<uint8_t>(bytes, q_compute);
            if (!d_mtp_cache) {
                // Give the memory back rather than fail: the draft then runs its MoE on the CPU.
                mtp_slot_count = 0;
            } else {
                mtp_device_bytes += bytes;
            }
        }
        std::memset(mtp_slot_of, -1, sizeof(mtp_slot_of));
        if (mtp_preload && mtp_slot_count == N_EXPERTS) {
            try {
                mtp_preload_experts();
            } catch (const sycl::exception & e) {
                err = std::string("uploading the resident MTP experts failed: ") + e.what();
                return false;
            }
            mtp_moe_device_only = std::getenv("QWEN4_MTP_SELFCHECK") == nullptr;
        }
        mtp_freq.assign(N_EXPERTS, 0);
        mtp_last_use.assign(N_EXPERTS, 0);
        st.vram_state_mb = (state_scratch_bytes + mtp_device_bytes) >> 20;
        st.vram_total_mb = ((dense_bytes + state_scratch_bytes + mtp_device_bytes) >> 20) + st.vram_cache_mb;
        return true;
    }
    uint8_t * mtp_scratch_base = nullptr;

    void free_mtp_buffers() {
        auto free_dev = [&](auto *& p) { if (p) { sycl::free(p, ctx); p = nullptr; } };
        auto free_host = [&](auto *& p) { host_free(p); p = nullptr; };
        g_mtp1.reset();
        g_mtp2.reset();
        g_mtp1_sparse.reset();
        g_mtp2_sparse.reset();
        mtp_sparse_recorded = false;
        mtp_moe_device_only = false;
        free_dev(mtp_scratch_base);
        free_dev(mtp_dense_base);
        d_mtp = {};
        d_mtp_hc_k = d_mtp_hc_v = nullptr;
        d_mtp_hc_tags = nullptr;
        mtp_hc_blocks = 0;
        free_dev(d_mtp_cache);
        free_host(h_mtp_prev_res); free_host(h_mtp_emb); free_host(h_mtp_pos);
        free_host(h_mtp_argmax); free_host(h_mtp_cpu_rows); free_host(h_mtp_ready);
        free_host(h_mtp_flag); free_host(h_mtp_spins); free_host(h_mtp_tmo);
        free_host(h_mtp_pkg); free_host(h_mtp_kv_step); free_host(h_mtp_promo);
        free_host(h_mtp_promo_ptrs);
        for (uint16_t *& p : h_mtp_k_pages) free_host(p);
        for (uint16_t *& p : h_mtp_v_pages) free_host(p);
        h_mtp_k_pages.clear();
        h_mtp_v_pages.clear();
        mtp_promo_ring = 0;
        mtp_promo_events.clear();
        mtp_device_bytes = 0;
        st.vram_state_mb = state_scratch_bytes >> 20;
        st.vram_total_mb = ((dense_bytes + state_scratch_bytes) >> 20) + st.vram_cache_mb;
    }

    bool mtp_ensure_host_page(int32_t pg) {
        if (pg < 0 || pg >= qsa_max_pages) return false;
        if (h_mtp_k_pages[pg] && h_mtp_v_pages[pg]) return true;
        constexpr size_t PAGE_ELEMS = static_cast<size_t>(KV_PAGE_TOKENS) * QSA_KV_ROW;
        uint16_t * kp = host_new<uint16_t>(PAGE_ELEMS);
        uint16_t * vp = host_new<uint16_t>(PAGE_ELEMS);
        if (!kp || !vp) {
            host_free(kp);
            host_free(vp);
            return false;
        }
        std::memset(kp, 0, PAGE_ELEMS * sizeof(uint16_t));
        std::memset(vp, 0, PAGE_ELEMS * sizeof(uint16_t));
        h_mtp_k_pages[pg] = kp;
        h_mtp_v_pages[pg] = vp;
        const uint16_t * kptr = kp;
        const uint16_t * vptr = vp;
        q_compute.memcpy(d_mtp_k_pages + pg, &kptr, sizeof(const uint16_t *));
        q_compute.memcpy(d_mtp_v_pages + pg, &vptr, sizeof(const uint16_t *));
        q_compute.wait_and_throw();
        return true;
    }

    bool mtp_kv_write_host_row(int32_t pos, const uint16_t * k_src, const uint16_t * v_src) {
        const int32_t pg = pos / KV_PAGE_TOKENS;
        const int32_t ri = pos % KV_PAGE_TOKENS;
        if (!mtp_ensure_host_page(pg)) return false;
        std::memcpy(h_mtp_k_pages[pg] + static_cast<size_t>(ri) * QSA_KV_ROW, k_src, QSA_KV_ROW * sizeof(uint16_t));
        std::memcpy(h_mtp_v_pages[pg] + static_cast<size_t>(ri) * QSA_KV_ROW, v_src, QSA_KV_ROW * sizeof(uint16_t));
        return true;
    }

    static void convert_q5k_to_q4k(const uint8_t * src, uint8_t * dst, size_t n_blocks) {
        static constexpr uint8_t Q5_TO_Q4[32] = {
            0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6, 6, 7, 7,
            8, 8, 9, 9, 10, 10, 11, 11, 12, 12, 13, 13, 14, 14, 15, 15
        };
        for (size_t b = 0; b < n_blocks; ++b) {
            const uint8_t * sb = src + b * gpu::mtp::Q5K_ROW_BYTES;
            uint8_t * db = dst + b * gpu::mtp::Q4K_ROW_BYTES;
            uint16_t d_raw = 0;
            std::memcpy(&d_raw, sb, 2);
            const uint16_t d_new = fp32_to_fp16(fp16_to_fp32(d_raw) * (31.0f / 15.0f));
            std::memcpy(db, &d_new, 2);
            std::memcpy(db + 2, sb + 2, 14); // dmin + scales[12]
            const uint8_t * qh = sb + 16;
            const uint8_t * qs = sb + 48;
            uint8_t * dq = db + 16;
            for (int p = 0; p < 4; ++p) {
                const int j0 = 2 * p;
                const int j1 = 2 * p + 1;
                const uint8_t * qp = qs + p * 32;
                uint8_t * dp = dq + p * 32;
                for (int i = 0; i < 32; ++i) {
                    const uint8_t q = qp[i];
                    const uint8_t h = qh[i];
                    const uint8_t q5_lo = static_cast<uint8_t>((q & 0xFu) | (((h >> j0) & 1u) << 4));
                    const uint8_t q5_hi = static_cast<uint8_t>((q >> 4)   | (((h >> j1) & 1u) << 4));
                    dp[i] = static_cast<uint8_t>(Q5_TO_Q4[q5_lo] | (Q5_TO_Q4[q5_hi] << 4));
                }
            }
        }
    }

    void pack_mtp_expert(uint8_t * h, int32_t e) const {
        const auto & lw = weights->mtp->layer;
        if (mtp_q4) {
            constexpr size_t n_gate_blk = gpu::mtp::MTP_GATE_BYTES / gpu::mtp::Q5K_ROW_BYTES;
            constexpr size_t n_up_blk   = gpu::mtp::MTP_UP_BYTES   / gpu::mtp::Q5K_ROW_BYTES;
            constexpr size_t n_down_blk = gpu::mtp::MTP_DOWN_BYTES / gpu::mtp::Q5K_ROW_BYTES;
            convert_q5k_to_q4k(lw.ffn_gate_exps.expert_ptr(e, gpu::mtp::MTP_GATE_BYTES), h, n_gate_blk);
            convert_q5k_to_q4k(lw.ffn_up_exps.expert_ptr(e, gpu::mtp::MTP_UP_BYTES),
                               h + gpu::mtp::MTP_Q4_GATE_BYTES, n_up_blk);
            convert_q5k_to_q4k(lw.ffn_down_exps.expert_ptr(e, gpu::mtp::MTP_DOWN_BYTES),
                               h + gpu::mtp::MTP_Q4_GATE_BYTES + gpu::mtp::MTP_Q4_UP_BYTES, n_down_blk);
        } else {
            std::memcpy(h, lw.ffn_gate_exps.expert_ptr(e, gpu::mtp::MTP_GATE_BYTES), gpu::mtp::MTP_GATE_BYTES);
            std::memcpy(h + gpu::mtp::MTP_GATE_BYTES, lw.ffn_up_exps.expert_ptr(e, gpu::mtp::MTP_UP_BYTES), gpu::mtp::MTP_UP_BYTES);
            std::memcpy(h + gpu::mtp::MTP_GATE_BYTES + gpu::mtp::MTP_UP_BYTES,
                        lw.ffn_down_exps.expert_ptr(e, gpu::mtp::MTP_DOWN_BYTES), gpu::mtp::MTP_DOWN_BYTES);
        }
    }

    void mtp_preload_experts() {
        const size_t bytes = mtp_expert_bytes();
        std::array<uint8_t *, N_EXPERTS> slots;
        for (size_t first = 0; first < slots.size(); first += MTP_PROMO_RING) {
            const size_t count = std::min(MTP_PROMO_RING, slots.size() - first);
            for (size_t i = 0; i < count; ++i) {
                const int32_t e = static_cast<int32_t>(first + i);
                pack_mtp_expert(h_mtp_promo + i * bytes, e);
                slots[e] = d_mtp_cache + (first + i) * bytes;
                mtp_slot_of[e] = e;
            }
            q_compute.memcpy(slots[first], h_mtp_promo, count * bytes).wait_and_throw();
        }
        q_compute.memcpy(d_mtp_slot_ptrs, slots.data(), sizeof(slots)).wait_and_throw();
    }

    void mtp_promote(int32_t slot, int32_t e) {
        const size_t exp_bytes = mtp_expert_bytes();
        uint8_t * dst = d_mtp_cache + static_cast<size_t>(slot) * exp_bytes;
        const size_t ring = mtp_promo_ring++ % MTP_PROMO_RING;
        uint8_t * h = h_mtp_promo + ring * exp_bytes;
        pack_mtp_expert(h, e);
        const size_t piece = promo_piece_kb() > 0 ? static_cast<size_t>(promo_piece_kb()) * 1024 : exp_bytes;
        for (size_t off = 0; off < exp_bytes; off += piece) {
            const size_t len = std::min(piece, exp_bytes - off);
            q_mtp.memcpy(dst + off, h + off, len);
        }
        uint8_t * ptr = dst;
        h_mtp_promo_ptrs[ring] = ptr;
        mtp_promo_events.push_back(q_mtp.memcpy(d_mtp_slot_ptrs + e, h_mtp_promo_ptrs + ring, sizeof(uint8_t *)));
        mtp_slot_of[e] = slot;
        ++mtp_promotion_count;
    }

    void mtp_promotions_wait() {
        for (sycl::event & ev : mtp_promo_events) ev.wait_and_throw();
        mtp_promo_events.clear();
    }

    // Chooses the victim of a promotion: the cached expert with the lowest use count, ties to
    // the least recently used.  An expert used in the last few steps is never evicted.
    int32_t mtp_pick_victim(int32_t keep_a, int32_t keep_b) {
        int32_t best = -1;
        for (int32_t e = 0; e < N_EXPERTS; ++e) {
            if (mtp_slot_of[e] < 0 || e == keep_a || e == keep_b) continue;
            if (mtp_fwd - mtp_last_use[e] < 4) continue;
            if (best < 0 || mtp_freq[e] < mtp_freq[best] ||
                (mtp_freq[e] == mtp_freq[best] && mtp_last_use[e] < mtp_last_use[best])) best = e;
        }
        return best;
    }

    // Submits the whole draft for n_tokens rows to the current queue.  The recorded command
    // graphs call this while recording; QWEN4_MTP_NO_GRAPH=1 calls it directly.
    void submit_mtp_launches(int32_t n_tokens, bool sparse = false) {
        q_compute.memcpy(d_mtp_pos, h_mtp_pos, n_tokens * sizeof(int32_t));
        q_compute.memcpy(d_mtp_emb, h_mtp_emb, static_cast<size_t>(n_tokens) * D_MODEL * sizeof(float));
        const auto & md = d_mtp;
        constexpr int32_t Q_RAW_ROWS  = N_Q_HEADS * HEAD_DIM * 2;
        constexpr int32_t KV_RAW_ROWS = N_KV_HEADS * HEAD_DIM;
        constexpr int32_t TOTAL_QKV_ROW = Q_RAW_ROWS + 2 * KV_RAW_ROWS;
        constexpr int32_t TOTAL_IDX_ROW = (IDX_HEADS + 1) * IDX_DIM;

        // ---- embedding rows (uploaded by the step) + enorm -> eh rows -> eh_proj -> res_hc ----
        gpu::mtp::launch_mtp_rmsnorm_row(q_compute, d_mtp_emb, md.enorm, n_tokens);
        gpu::mtp::launch_mtp_eh_input(
            q_compute, d_mtp_emb, d_res_hc, md.hnorm, d_mtp_eh, n_tokens);
        // eh_proj is one 4096 -> 2048 matrix applied to every stream row of every token
        // (matmul_f32(eh_proj, eh_input, res_hc, n_tokens * HC_MULT) on the host).
        const bool mtp_q8 = !fast_disabled("mtpq8");
        if (mtp_q8 && (n_tokens == 1 || n_tokens == 2)) {
            gpu::mtp::launch_mtp_quantize_rows_q8_1(
                q_compute, d_mtp_eh, d_mtp_eh_q8, 2 * D_MODEL, n_tokens * HC_MULT);
            if (n_tokens == 1) {
                gpu::mtp::launch_mtp_eh_proj_q5_k_q8_batch<HC_MULT>(
                    q_compute, md.eh_proj, d_mtp_eh_q8, d_mtp_res);
            } else {
                gpu::mtp::launch_mtp_eh_proj_q5_k_q8_batch<2 * HC_MULT>(
                    q_compute, md.eh_proj, d_mtp_eh_q8, d_mtp_res);
            }
        } else {
            for (int32_t t = 0; t < n_tokens; ++t) {
                for (int32_t s = 0; s < HC_MULT; ++s) {
                    const size_t group = static_cast<size_t>(t) * HC_MULT + s;
                    gpu::mtp::launch_mtp_eh_proj_q5_k(
                        q_compute, md.eh_proj, 2 * D_MODEL,
                        d_mtp_eh + group * 2 * D_MODEL,
                        d_mtp_res + group * D_MODEL, D_MODEL);
                }
            }
        }
        // ---- per row: hc_mix(attn) -> QSA -> hc_mix(ffn) -> MoE -> hc_mix(head) ----
        for (int32_t t = 0; t < n_tokens; ++t) {
            const size_t res_off = static_cast<size_t>(t) * HC_DIM;
            const size_t mix_off = static_cast<size_t>(t) * D_MODEL;
            const size_t inj_off = static_cast<size_t>(t) * HC_MULT;
            float * res = d_mtp_res + res_off;
            float * mixed = d_mtp_mixed + mix_off;
            auto * mixed_q8 = d_mtp_mixed_q8 + static_cast<size_t>(t) * (D_MODEL / 32);
            const bool last = (t == n_tokens - 1);
            gpu::mtp::launch_mtp_hc_combine_rmsnorm(
                q_compute, res, nullptr, nullptr, md.hc_attn_norm, d_mtp_xn);
            gpu::mtp::launch_mtp_hc_down_q5_k(
                q_compute, md.hc_attn_down_inject, HC_DOWN_INJ_ROWS, d_mtp_xn, d_mtp_lo, d_mtp_inject + inj_off, true);
            gpu::mtp::launch_mtp_hc_up_mix_q5_k(
                q_compute, md.hc_attn_up, d_mtp_lo, d_mtp_xn, mixed, mtp_q8 ? mixed_q8 : nullptr);
            // QSA projections (Q5_K) + BF16 indexer.  For !last (t == 0 of n_tokens == 2) only K/V
            // and indexer_k are needed to advance the KV/indexer state; Q and indexer_q are unused.
            constexpr size_t Q5K_2048_ROW = (D_MODEL / 256) * gpu::mtp::Q5K_ROW_BYTES;
            const bool qkv_contig = (md.attn_k == md.attn_q + static_cast<size_t>(Q_RAW_ROWS) * Q5K_2048_ROW) &&
                                    (md.attn_v == md.attn_k + static_cast<size_t>(KV_RAW_ROWS) * Q5K_2048_ROW);
            const bool kv_contig  = (md.attn_v == md.attn_k + static_cast<size_t>(KV_RAW_ROWS) * Q5K_2048_ROW);
            auto mtp_q5_proj = [&](const uint8_t * w, int32_t n_in, const float * xf,
                                   const gpu::BlockQ8_1 * xq, float * y, int32_t n_out) {
                if (mtp_q8) mm_t1<GGMLType::Q5_K>(w, n_in, n_out, xq, y);
                else        gpu::mtp::launch_mtp_eh_proj_q5_k(q_compute, w, n_in, xf, y, n_out);
            };
            if (!last) {
                if (kv_contig) {
                    mtp_q5_proj(md.attn_k, D_MODEL, mixed, mixed_q8, d_mtp_qkv_raw + Q_RAW_ROWS, 2 * KV_RAW_ROWS);
                } else {
                    mtp_q5_proj(md.attn_k, D_MODEL, mixed, mixed_q8, d_mtp_qkv_raw + Q_RAW_ROWS, KV_RAW_ROWS);
                    mtp_q5_proj(md.attn_v, D_MODEL, mixed, mixed_q8, d_mtp_qkv_raw + Q_RAW_ROWS + KV_RAW_ROWS, KV_RAW_ROWS);
                }
                bf16_t1(md.indexer_k_proj, D_MODEL, IDX_DIM, mixed, D_MODEL,
                        d_mtp_idx_qk + IDX_HEADS * IDX_DIM, IDX_DIM, 1);
            } else {
                if (qkv_contig) {
                    mtp_q5_proj(md.attn_q, D_MODEL, mixed, mixed_q8, d_mtp_qkv_raw, TOTAL_QKV_ROW);
                } else {
                    mtp_q5_proj(md.attn_q, D_MODEL, mixed, mixed_q8, d_mtp_qkv_raw, Q_RAW_ROWS);
                    mtp_q5_proj(md.attn_k, D_MODEL, mixed, mixed_q8, d_mtp_qkv_raw + Q_RAW_ROWS, KV_RAW_ROWS);
                    mtp_q5_proj(md.attn_v, D_MODEL, mixed, mixed_q8, d_mtp_qkv_raw + Q_RAW_ROWS + KV_RAW_ROWS, KV_RAW_ROWS);
                }
                const bool need_idx_q = sparse || fast_disabled("skipidxq");
                if (need_idx_q) {
                    const bool idx_contig = (md.indexer_k_proj == md.indexer_q_proj +
                                             static_cast<size_t>(IDX_HEADS) * IDX_DIM * D_MODEL * sizeof(uint16_t));
                    if (idx_contig) {
                        bf16_t1(md.indexer_q_proj, D_MODEL, TOTAL_IDX_ROW, mixed, D_MODEL, d_mtp_idx_qk, TOTAL_IDX_ROW, 1);
                    } else {
                        bf16_t1(md.indexer_q_proj, D_MODEL, IDX_HEADS * IDX_DIM, mixed, D_MODEL, d_mtp_idx_qk, IDX_HEADS * IDX_DIM, 1);
                        bf16_t1(md.indexer_k_proj, D_MODEL, IDX_DIM, mixed, D_MODEL,
                                d_mtp_idx_qk + IDX_HEADS * IDX_DIM, IDX_DIM, 1);
                    }
                } else {
                    bf16_t1(md.indexer_k_proj, D_MODEL, IDX_DIM, mixed, D_MODEL,
                            d_mtp_idx_qk + IDX_HEADS * IDX_DIM, IDX_DIM, 1);
                }
            }
            const bool prep_idx_q = last && (sparse || fast_disabled("skipidxq"));
            gpu::launch_qsa_prep_pack_t1(
                q_compute, d_mtp_qkv_raw, d_mtp_qkv_raw + Q_RAW_ROWS, d_mtp_qkv_raw + Q_RAW_ROWS + KV_RAW_ROWS,
                md.attn_q_norm, md.attn_k_norm, last ? d_mtp_pq : nullptr, d_mtp_pg, d_mtp_pk, d_mtp_pv,
                prep_idx_q ? d_mtp_idx_qk : nullptr, d_mtp_idx_qk + IDX_HEADS * IDX_DIM,
                md.indexer_q_norm, md.indexer_k_norm,
                d_mtp_tail_k, d_mtp_pooled, 0, d_mtp_pos + t);
            uint16_t * kv_step_k = sparse ? (d_mtp_kv_step + static_cast<size_t>(t) * 2 * QSA_KV_ROW) : nullptr;
            uint16_t * kv_step_v = sparse ? (kv_step_k + QSA_KV_ROW) : nullptr;
            gpu::launch_qsa_kv_fanout_t1(
                q_compute, d_mtp_pk, d_mtp_pv, d_mtp_k_stage, d_mtp_v_stage,
                kv_step_k, kv_step_v, 0, d_mtp_pos + t, mtp_stage_rows);
            if (!last) continue;   // only the last row produces the proposal
            if (sparse) {
                gpu::launch_qsa_indexer_score_t1(
                    q_compute, d_mtp_idx_qk, d_mtp_pooled, d_mtp_sel_scores, max_blocks, 0, d_mtp_pos + t);
                gpu::launch_qsa_select_blocks_t1(
                    q_compute, d_mtp_sel_scores, d_mtp_sel_blocks, d_mtp_sel_pos, d_mtp_sel_n,
                    0, d_mtp_pos + t);
                gpu::QsaKvSource kv_src{};
                kv_src.k_stage     = d_mtp_k_stage;
                kv_src.v_stage     = d_mtp_v_stage;
                kv_src.stage_rows  = mtp_stage_rows;
                kv_src.k_pages     = d_mtp_k_pages;
                kv_src.v_pages     = d_mtp_v_pages;
                kv_src.cur_n       = n_tokens;
                kv_src.cur_pos_dev = d_mtp_pos;
                kv_src.cur_k0      = d_mtp_kv_step;
                kv_src.cur_v0      = d_mtp_kv_step + QSA_KV_ROW;
                kv_src.cur_k1      = d_mtp_kv_step + 2 * QSA_KV_ROW;
                kv_src.cur_v1      = d_mtp_kv_step + 3 * QSA_KV_ROW;
                if (mtp_hc_blocks > 0 && !hcache_off()) {
                    kv_src.cache_k = d_mtp_hc_k; kv_src.cache_v = d_mtp_hc_v;
                    kv_src.cache_tags = d_mtp_hc_tags; kv_src.cache_blocks = mtp_hc_blocks;
                    // pos0 = the first draft row: only blocks wholly below it are on the host.
                    gpu::launch_qsa_host_cache_fill<1>(q_compute, d_mtp_sel_blocks, d_mtp_pos, kv_src,
                                                       d_mtp_hc_k, d_mtp_hc_v, d_mtp_hc_tags);
                }
                gpu::launch_qsa_sparse_attn<1>(
                    q_compute, d_mtp_pq, nullptr, kv_src, d_mtp_sel_pos, d_mtp_sel_n, d_mtp_part_o, d_mtp_part_ml);
                gpu::launch_qsa_sparse_merge<1>(
                    q_compute, d_mtp_part_o, d_mtp_part_ml, d_mtp_pg, nullptr, d_mtp_kqv, mtp_q8 ? d_mtp_kqv_q8 : nullptr);
            } else {
                gpu::launch_qsa_decode_attn_split_t1(
                    q_compute, d_mtp_pq, d_mtp_k_stage, d_mtp_v_stage,
                    d_mtp_part_o, d_mtp_part_ml, 0, d_mtp_pos + t);
                gpu::launch_qsa_decode_attn_merge_t1(
                    q_compute, d_mtp_part_o, d_mtp_part_ml, d_mtp_pg, d_mtp_kqv, mtp_q8 ? d_mtp_kqv_q8 : nullptr);
            }
            mtp_q5_proj(md.attn_output, N_Q_HEADS * HEAD_DIM, d_mtp_kqv, d_mtp_kqv_q8, d_mtp_block, D_MODEL);
            gpu::mtp::launch_mtp_hc_combine_rmsnorm(
                q_compute, res, d_mtp_block, d_mtp_inject + inj_off, md.hc_ffn_norm, d_mtp_xn);
            gpu::mtp::launch_mtp_hc_down_q5_k(
                q_compute, md.hc_ffn_down_inject, HC_DOWN_INJ_ROWS, d_mtp_xn, d_mtp_lo, d_mtp_inject + inj_off, true);
            gpu::mtp::launch_mtp_hc_up_mix_q5_k(q_compute, md.hc_ffn_up, d_mtp_lo, d_mtp_xn, mixed, mixed_q8);
            // MoE: F32 router -> top-8 against the MTP slot table -> shexp + hits -> CPU misses
            if (!fast_disabled("routerf32")) {
                gpu::launch_matmul_f32_fast<1>(q_compute, reinterpret_cast<const uint8_t *>(md.ffn_gate_inp),
                                               D_MODEL, N_EXPERTS + 1, mixed, d_mtp_moe_logits);
            } else {
                gpu::launch_matmul(q_compute, GGMLType::F32, reinterpret_cast<const uint8_t *>(md.ffn_gate_inp),
                                   D_MODEL, N_EXPERTS + 1, mixed, D_MODEL, d_mtp_moe_logits, N_EXPERTS + 1, 1);
            }
            if (mtp_q4) {
                gpu::launch_moe_router_top8_strata_t1<1, gpu::mtp::MTP_Q4_GATE_BYTES, gpu::mtp::MTP_Q4_UP_BYTES>(
                    q_compute, d_mtp_moe_logits, mixed, d_mtp_slot_ptrs, 0, gpu::SlotPtrUpdates{},
                    d_mtp_hit_plan, mtp_moe_device_only ? nullptr : d_mtp_pkg, nullptr);
            } else {
                gpu::launch_moe_router_top8_strata_t1<1, gpu::mtp::MTP_GATE_BYTES, gpu::mtp::MTP_UP_BYTES>(
                    q_compute, d_mtp_moe_logits, mixed, d_mtp_slot_ptrs, 0, gpu::SlotPtrUpdates{},
                    d_mtp_hit_plan, mtp_moe_device_only ? nullptr : d_mtp_pkg, nullptr);
            }
            if (!mtp_moe_device_only) {
                q_compute.memcpy(h_mtp_pkg, d_mtp_pkg, MTP_PKG_BYTES);
                gpu::launch_host_flag_set(q_compute, h_mtp_ready);
            }
            if (mtp_q4) {
                gpu::mtp::launch_mtp_shexp_hit_gate_up_q4_k(
                    q_compute, md.ffn_gate_shexp, md.ffn_up_shexp, d_mtp_hit_plan, mixed_q8,
                    d_mtp_sh_hid_q8, d_mtp_hit_hid_q8);
                gpu::mtp::launch_mtp_shexp_hit_down_q4_k(
                    q_compute, md.ffn_down_shexp, d_mtp_sh_hid_q8, d_mtp_moe_logits + N_EXPERTS,
                    d_mtp_hit_plan, d_mtp_hit_hid_q8, d_mtp_block);
            } else {
                gpu::mtp::launch_mtp_shexp_hit_gate_up_q5_k(
                    q_compute, md.ffn_gate_shexp, md.ffn_up_shexp, d_mtp_hit_plan, mixed_q8,
                    d_mtp_sh_hid_q8, d_mtp_hit_hid_q8);
                gpu::mtp::launch_mtp_shexp_hit_down_q5_k(
                    q_compute, md.ffn_down_shexp, d_mtp_sh_hid_q8, d_mtp_moe_logits + N_EXPERTS,
                    d_mtp_hit_plan, d_mtp_hit_hid_q8, d_mtp_block);
            }
            if (mtp_moe_device_only) {
                gpu::mtp::launch_mtp_hc_combine_rmsnorm(
                    q_compute, res, d_mtp_block, d_mtp_inject + inj_off, md.head_norm, d_mtp_xn);
            } else if (!fast_disabled("hcwait") && !std::getenv("QWEN4_MTP_SELFCHECK")) {
                gpu::hcfast::launch_hc_combine_rmsnorm_f32_batch<1>(
                    q_compute, res, d_mtp_block, h_mtp_cpu_rows, d_mtp_inject + inj_off,
                    md.head_norm, d_mtp_xn, h_mtp_flag, MTP_SPIN_BOUND, h_mtp_spins, h_mtp_tmo);
            } else {
                gpu::launch_host_wait_add_f32(q_compute, d_mtp_block, h_mtp_cpu_rows, h_mtp_flag,
                                              MTP_SPIN_BOUND, h_mtp_spins, h_mtp_tmo, D_MODEL);
                gpu::mtp::launch_mtp_hc_combine_rmsnorm(
                    q_compute, res, d_mtp_block, d_mtp_inject + inj_off, md.head_norm, d_mtp_xn);
            }
            gpu::mtp::launch_mtp_hc_down_q5_k(
                q_compute, md.head_down, HC_LOW_RANK, d_mtp_xn, d_mtp_lo, nullptr, false);
            gpu::mtp::launch_mtp_hc_up_mix_q5_k(q_compute, md.head_up, d_mtp_lo, d_mtp_xn, mixed, mixed_q8);
            if (lm_head_q4) mm_t1<GGMLType::Q4_K>(d_output, D_MODEL, VOCAB_SIZE, mixed_q8, d_logits);
            else mm_t1<GGMLType::Q6_K>(d_output, D_MODEL, VOCAB_SIZE, mixed_q8, d_logits);
            gpu::mtp::launch_mtp_argmax(q_compute, d_logits, d_mtp_argmax);
            q_compute.memcpy(h_mtp_argmax, d_mtp_argmax, gpu::mtp::ARGMAX_CHUNKS * sizeof(gpu::TopKEntry));
            if (sparse) {
                q_compute.memcpy(h_mtp_kv_step, d_mtp_kv_step,
                                 static_cast<size_t>(n_tokens) * 2 * QSA_KV_ROW * sizeof(uint16_t));
            }
        }
    }

    // Records the draft for n_tokens rows (1 or 2) as one command graph.  Every per-step input
    // travels through memory: the token rows, the positions and the trunk residual rows.
    bool record_mtp_graph(std::string & err, int32_t n_tokens, std::unique_ptr<ExecGraph> & out, bool sparse = false) {
        namespace syclx = sycl::ext::oneapi::experimental;
        try {
            syclx::command_graph<syclx::graph_state::modifiable> g(q_compute.get_context(), q_compute.get_device());
            g.begin_recording(q_compute);
            submit_mtp_launches(n_tokens, sparse);
            g.end_recording();
            out.reset(new ExecGraph(g.finalize()));
            return true;
        } catch (const std::exception & e) {
            err = std::string("recording the MTP draft command graph failed: ") + e.what();
            return false;
        }
    }

    // QWEN4_MTP_SELFTEST=1: runs the embedding kernel once launch by launch and reports the
    // norm of its output, to tell a kernel bug from a graph-recording problem.
    void mtp_selftest() {
        if (!std::getenv("QWEN4_MTP_SELFTEST")) return;
        {
            // The embedding row is dequantized on the host and uploaded as floats: the 333 MiB
            // table is far more than the VRAM budget and a device pointer into the host mmap
            // is not addressable from a kernel.
            std::vector<float> row(D_MODEL);
            dequantize_row(GGMLType::Q5_K, weights->token_embd.data + (size_t)12162 * (D_MODEL / 256) * 176,
                           row.data(), D_MODEL);
            q_compute.memcpy(d_mtp_emb, row.data(), D_MODEL * sizeof(float)).wait_and_throw();
        }
        gpu::mtp::launch_mtp_rmsnorm_row(q_compute, d_mtp_emb, d_mtp.enorm, 1);
        q_compute.wait_and_throw();
        std::vector<float> h(D_MODEL);
        q_compute.memcpy(h.data(), d_mtp_emb, D_MODEL * sizeof(float)).wait_and_throw();
        double sum = 0.0, mx = 0.0;
        for (float v : h) { sum += v; mx = std::fmax(mx, std::fabs(v)); }
        std::fprintf(stderr, "MTPSELFTEST emb sum=%.4f max=%.4f first=[%.5f %.5f %.5f]\n", sum, mx, h[0], h[1], h[2]);
        // CPU reference of the same row
        std::vector<float> ref(D_MODEL);
        dequantize_row(GGMLType::Q5_K, weights->token_embd.data + 12162 * (D_MODEL / 256) * 176, ref.data(), D_MODEL);
        double rsum = 0.0; for (float v : ref) rsum += v;
        std::fprintf(stderr, "MTPSELFTEST cpu  raw row sum=%.4f first=[%.5f %.5f %.5f]\n", rsum, ref[0], ref[1], ref[2]);
        std::vector<float> rn(D_MODEL);
        rmsnorm_f32(ref.data(), weights->mtp->enorm.as<float>(), rn.data(), D_MODEL);
        std::fprintf(stderr, "MTPSELFTEST cpu  normed sum=%.4f first=[%.5f %.5f %.5f]\n",
                     [&] { double s = 0; for (float v : rn) s += v; return s; }(), rn[0], rn[1], rn[2]);
    }

    std::vector<float> h_mtp_ref;
    bool mtp_check_pending = false;
    int32_t mtp_check_hits = 0;

    // The host half of the draft's MoE: the routing package has landed, the misses are computed
    // by the CPU expert code and published through h_mtp_flag.
    bool mtp_moe_host(int32_t n_tokens) {
        mtp_check_pending = false;
        if (!host_wait_flag(h_mtp_ready, h_mtp_tmo)) return false;
        const uint8_t * pkg = h_mtp_pkg;
        const int32_t * all_idx = reinterpret_cast<const int32_t *>(pkg);
        const float *   all_w   = reinterpret_cast<const float *>(pkg + 32);
        const int32_t   n_hit   = *reinterpret_cast<const int32_t *>(pkg + 64);
        const int32_t   n_miss  = *reinterpret_cast<const int32_t *>(pkg + 68);
        const int32_t * miss_ids = reinterpret_cast<const int32_t *>(pkg + 72);
        const float *   miss_w   = reinterpret_cast<const float *>(pkg + 104);
        const float *   hx       = reinterpret_cast<const float *>(pkg + gpu::CTRL_PKG_HDR_BYTES);
        static const bool selfcheck = std::getenv("QWEN4_MTP_SELFCHECK") != nullptr;
        mtp_lookup_count += N_EXPERTS_USED;
        mtp_hit_count += static_cast<uint64_t>(std::max(0, n_hit));
        for (int32_t k = 0; k < N_EXPERTS_USED; ++k) {
            const int32_t e = all_idx[k];
            if (e >= 0 && e < N_EXPERTS) {
                ++mtp_freq[e];
                mtp_last_use[e] = mtp_fwd;
            }
        }
        if (selfcheck) {
            const auto & lw = weights->mtp->layer;
            std::vector<float> gate(D_FF_SHEXP), up(D_FF_SHEXP), shared(D_MODEL);
            matmul_f32(lw.ffn_gate_shexp.data, lw.ffn_gate_shexp.type, D_MODEL, D_FF_SHEXP,
                       hx, D_MODEL, gate.data(), D_FF_SHEXP, 1);
            matmul_f32(lw.ffn_up_shexp.data, lw.ffn_up_shexp.type, D_MODEL, D_FF_SHEXP,
                       hx, D_MODEL, up.data(), D_FF_SHEXP, 1);
            swiglu_vec_f32(gate.data(), gate.data(), up.data(), D_FF_SHEXP);
            matmul_f32(lw.ffn_down_shexp.data, lw.ffn_down_shexp.type, D_FF_SHEXP, D_MODEL,
                       gate.data(), D_FF_SHEXP, shared.data(), D_MODEL, 1);
            float shared_logit = 0.0f;
            const float * shared_gate_w = lw.ffn_gate_inp_shexp.as<float>();
            for (int32_t d = 0; d < D_MODEL; ++d) shared_logit += shared_gate_w[d] * hx[d];
            const float sg = 1.0f / (1.0f + std::exp(-shared_logit));
            h_mtp_ref.resize(D_MODEL);
            for (int32_t d = 0; d < D_MODEL; ++d) h_mtp_ref[d] = sg * shared[d];
            moe_cpu_subset_f32(lw, hx, all_idx, all_w, N_EXPERTS_USED, h_mtp_ref.data());
            mtp_check_pending = true;
            mtp_check_hits = n_hit;
        }
        (void)n_hit;
        if (n_miss > 0) {
            std::memset(h_mtp_cpu_rows, 0, static_cast<size_t>(D_MODEL) * sizeof(float));
            moe_cpu_subset_f32(weights->mtp->layer, hx, miss_ids, miss_w, n_miss, h_mtp_cpu_rows);
            host_publish();
        }
        host_flag_raise_val(h_mtp_flag, 0x80u | (n_miss > 0 ? 2u : 0u));
        // Promote frequent misses in 32 KB pieces (capped per step so host submit stays hidden
        // behind the draft's lm_head tail and never stalls the verify graph's PCIe bandwidth).
        static const uint32_t mtp_pk = static_cast<uint32_t>(std::max(1, env_int("QWEN4_MTP_PROMO_K", 2)));
        static const int32_t mtp_pmax = std::max(1, env_int("QWEN4_MTP_PROMO_MAX", 2));
        int32_t promoted_now = 0;
        for (int32_t k = 0; k < n_miss && promoted_now < mtp_pmax; ++k) {
            const int32_t e = miss_ids[k];
            if (mtp_slot_count <= 0) break;
            if (e < 0 || e >= N_EXPERTS || mtp_slot_of[e] >= 0) continue;
            if (mtp_freq[e] < mtp_pk) continue;
            int32_t slot = -1;
            for (int32_t i = 0; i < mtp_slot_count; ++i) {
                bool used = false;
                for (int32_t j = 0; j < N_EXPERTS; ++j) if (mtp_slot_of[j] == i) { used = true; break; }
                if (!used) { slot = i; break; }
            }
            if (slot < 0) {
                const int32_t victim = mtp_pick_victim(-1, -1);
                if (victim < 0) break;
                slot = mtp_slot_of[victim];
                mtp_slot_of[victim] = -1;
                // Clear the evicted expert's device pointer before overwriting its slot.
                mtp_promo_events.push_back(q_mtp.memset(d_mtp_slot_ptrs + victim, 0, sizeof(uint8_t *)));
            }
            mtp_promote(slot, e);
            ++promoted_now;
        }
        (void)n_tokens;
        return true;
    }

    // The draft layer's history as the host draft built it over the prompt (it runs the MTP
    // layer over every prompt chunk, so its attention knows the whole context): K/V rows
    // 0..min(pos, mtp_stage_rows)-1 go to the VRAM stage, rows >= mtp_stage_rows go to lazy
    // pinned host pages (up to max_ctx / 256K), and the pooled indexer keys + incomplete tail
    // go to the device.
    bool mtp_draft_sync(const QsaLayerState & st, int32_t pos, int32_t shared_prefix) {
        if (!weights || !weights->mtp || pos < 0 || pos > opts.max_ctx || pos > st.max_ctx ||
            shared_prefix < 0 || shared_prefix > pos || shared_prefix > mtp_stage_valid) return false;
        if (!mtp_scratch_base) {
            std::string setup_err;
            if (!setup_mtp_dense(*weights, setup_err) || !setup_mtp_buffers(*weights, setup_err) ||
                (mtp_use_graph() && (!record_mtp_graph(setup_err, 1, g_mtp1) ||
                                     !record_mtp_graph(setup_err, 2, g_mtp2)))) {
                std::fprintf(stderr, "MTP: the GPU draft could not be initialized: %s\n", setup_err.c_str());
                free_mtp_buffers();
                return false;
            }
            mtp_selftest();
        }
        const int32_t stage_end = std::min(pos, mtp_stage_rows);
        if (!copy_kv_to_host_pages(st, std::max(shared_prefix, stage_end), pos, h_mtp_k_pages, h_mtp_v_pages,
                                   [&](int32_t pg) { return mtp_ensure_host_page(pg); })) return false;
        // A branch inside a pool of four shares only the preceding complete blocks.
        const size_t first_key = static_cast<size_t>(shared_prefix / IDX_KPOOL) * IDX_DIM;
        const size_t end_key = static_cast<size_t>(pos / IDX_KPOOL) * IDX_DIM;
        try {
            upload_kv_stage(st, shared_prefix, stage_end, d_mtp_k_stage, d_mtp_v_stage);
            if (end_key > first_key) {
                q_compute.memcpy(d_mtp_pooled + first_key, st.pooled_k.data() + first_key,
                                 (end_key - first_key) * sizeof(uint16_t));
            }
            q_compute.memcpy(d_mtp_tail_k, st.tail_k_raw.data(), st.tail_k_raw.size() * sizeof(float));
            q_compute.wait_and_throw();
        } catch (...) {
            q_compute.wait();
            throw;
        }
        mtp_hc_invalidate();
        mtp_pos_host = pos;
        mtp_stage_valid = pos;
        return true;
    }

    bool mtp_use_graph() const {
        static const bool off = std::getenv("QWEN4_MTP_NO_GRAPH") != nullptr;
        return opts.graph_decode && !off;
    }

    // One MTP draft step on the GPU: `tokens` / `n_tokens` are the draft input, `residuals` the
    // trunk residual rows (HC_DIM each, one per token row).  Returns the proposal token id, -1
    // when the step failed and -2 when the GPU draft cannot serve these positions.
    int32_t mtp_draft_step(const int32_t * tokens, const float * residuals, int32_t n_tokens,
                           float * draft_logits_out = nullptr) {
        if (!mtp_scratch_base || (n_tokens != 1 && n_tokens != 2)) return -1;
        if (mtp_pos_host + n_tokens > opts.max_ctx) return -2;
        mtp_promotions_wait();
        for (int32_t t = 0; t < n_tokens; ++t) h_mtp_pos[t] = mtp_pos_host + t;
        if (mtp_pos_host != mtp_stage_valid) {
            std::fprintf(stderr, "MTP: KV stage out of sync (valid=%d pos=%d)\n", mtp_stage_valid, mtp_pos_host);
            return -1;
        }
        const bool want_sparse = !qsa_dense_fits(mtp_pos_host + n_tokens, mtp_stage_rows);
        const bool use_graph = mtp_use_graph();
        if (want_sparse && use_graph && !mtp_sparse_recorded) {
            q_compute.wait_and_throw();
            std::string rerr;
            if (!record_mtp_graph(rerr, 1, g_mtp1_sparse, true) ||
                !record_mtp_graph(rerr, 2, g_mtp2_sparse, true)) {
                std::fprintf(stderr, "MTP: recording sparse draft command graphs failed: %s\n", rerr.c_str());
                return -1;
            }
            mtp_sparse_recorded = true;
        }
        // Accepted verifier rows and the first row kept after a rejection are
        // already in d_res_hc. The next trunk forward overwrites this scratch.
        if (residuals) {
            const size_t residual_bytes = static_cast<size_t>(n_tokens) * HC_DIM * sizeof(float);
            std::memcpy(h_mtp_prev_res, residuals, residual_bytes);
            q_compute.memcpy(d_res_hc, h_mtp_prev_res, residual_bytes);
        }
        for (int32_t t = 0; t < n_tokens; ++t) {
            dequantize_row(GGMLType::Q5_K,
                           weights->token_embd.data + static_cast<size_t>(tokens[t]) * (D_MODEL / 256) * 176,
                           h_mtp_emb + static_cast<size_t>(t) * D_MODEL, D_MODEL);
        }
        std::atomic_ref<uint32_t>(*h_mtp_ready).store(0u, std::memory_order_relaxed);
        std::atomic_ref<uint32_t>(*h_mtp_flag).store(0u, std::memory_order_relaxed);
        std::atomic_ref<uint32_t>(*h_mtp_tmo).store(0u, std::memory_order_relaxed);
        ++mtp_fwd;
        bool ok = true;
        if (!use_graph) {
            submit_mtp_launches(n_tokens, want_sparse);
            ok = mtp_moe_device_only || mtp_moe_host(n_tokens);
            q_compute.wait_and_throw();
        } else {
            ExecGraph & graph = n_tokens == 2
                ? *(want_sparse ? g_mtp2_sparse : g_mtp2)
                : *(want_sparse ? g_mtp1_sparse : g_mtp1);
            if (mtp_moe_device_only) {
                q_compute.ext_oneapi_graph(graph).wait_and_throw();
            } else {
                auto replay = host_graphs.submit(graph);
                ok = mtp_moe_host(n_tokens);
                replay.wait_and_throw();
            }
        }
        if (mtp_moe_device_only) {
            mtp_hit_count += N_EXPERTS_USED;
            mtp_lookup_count += N_EXPERTS_USED;
        }
        ++mtp_steps;
        if (!ok) {
            std::fprintf(stderr, "MTP: the draft's MoE wait kernel timed out (tmo=%u spins=%u)\n",
                         *h_mtp_tmo, *h_mtp_spins);
            return -1;
        }
        if (want_sparse) {
            bool wrote_host = false;
            for (int32_t t = 0; t < n_tokens; ++t) {
                const int32_t p = mtp_pos_host + t;
                if (p >= mtp_stage_rows) {
                    const uint16_t * src = h_mtp_kv_step + static_cast<size_t>(t) * 2 * QSA_KV_ROW;
                    if (!mtp_kv_write_host_row(p, src, src + QSA_KV_ROW)) return -1;
                    wrote_host = true;
                }
            }
            if (wrote_host) host_publish();
        }
        if (mtp_check_pending) {
            std::vector<float> actual(D_MODEL);
            q_compute.memcpy(actual.data(), d_mtp_block, D_MODEL * sizeof(float)).wait_and_throw();
            double dot = 0.0, na = 0.0, nb = 0.0, max_diff = 0.0, max_ref = 0.0;
            bool finite = true;
            for (int32_t d = 0; d < D_MODEL; ++d) {
                const double a = actual[d], b = h_mtp_ref[d];
                finite = finite && std::isfinite(a) && std::isfinite(b);
                dot += a * b; na += a * a; nb += b * b;
                max_diff = std::max(max_diff, std::fabs(a - b));
                max_ref = std::max(max_ref, std::fabs(b));
            }
            const double rel = max_diff / std::max(max_ref, 1e-30);
            const double cos = dot / std::sqrt(std::max(na * nb, 1e-60));
            std::fprintf(stderr, "MTPSELFCHECK step=%llu n=%d hit=%d rel=%.3g cos=%.9f\n",
                         static_cast<unsigned long long>(mtp_steps), n_tokens, mtp_check_hits, rel, cos);
            if (!finite || rel > 0.05 || cos < 0.999) return -1;
        }
        gpu::TopKEntry b0 = h_mtp_argmax[0];
        for (int i = 1; i < gpu::mtp::ARGMAX_CHUNKS; ++i) {
            const gpu::TopKEntry candidate = h_mtp_argmax[i];
            if (gpu::topk_better(candidate, b0)) b0 = candidate;
        }
        if (b0.id < 0 || b0.id >= VOCAB_SIZE || !std::isfinite(b0.val)) {
            std::fprintf(stderr, "MTP: invalid proposal id=%d value=%g\n", b0.id, b0.val);
            return -1;
        }
        if (draft_logits_out) {
            q_compute.memcpy(draft_logits_out, d_logits,
                             static_cast<size_t>(VOCAB_SIZE) * sizeof(float)).wait_and_throw();
        }
        mtp_pos_host += n_tokens;
        mtp_stage_valid = mtp_pos_host;
        return b0.id;
    }

    void mtp_logits(const float * mixed, float * out_logits) {
        if (head_alias_on) ensure_output_loaded();
        static const bool prof = std::getenv("QWEN4_MTP_CPU_PROF") != nullptr;
        static double acc[3] = {0,0,0}; static int32_t calls = 0;
        auto now = [] { return std::chrono::duration<double, std::micro>(
            std::chrono::steady_clock::now().time_since_epoch()).count(); };
        double t0 = prof ? now() : 0.0;
        auto * h_q8 = reinterpret_cast<gpu::BlockQ8_1 *>(h_io_stage);
        gpu::quantize_row_q8_1_host(mixed, h_q8, D_MODEL);
        q_compute.memcpy(d_hc_mixed_q8, h_q8, (D_MODEL / 32) * sizeof(gpu::BlockQ8_1));
        if (prof && std::getenv("QWEN4_LAUNCH_BENCH")) {
            float * d_scratch = sycl::malloc_device<float>(4096, q_compute);
            auto bench = [&](const char * nm, int n, auto && f) {
                for (int i = 0; i < 20; ++i) f();
                q_compute.wait_and_throw();
                const double ta = now();
                for (int i = 0; i < n; ++i) f();
                q_compute.wait_and_throw();
                const double tb = now();
                std::fprintf(stderr, "LAUNCHBENCH %-28s %.2f us/launch\n", nm, (tb - ta) / n);
            };
            bench("trivial parallel_for", 200, [&] {
                q_compute.parallel_for(sycl::nd_range<1>(128, 128), [=](sycl::nd_item<1> it) { d_scratch[it.get_local_id(0)] = 1.0f; });
            });
            bench("trivial 40 launches pipelined", 20, [&] {
                for (int i = 0; i < 40; ++i) q_compute.parallel_for(sycl::nd_range<1>(128, 128), [=](sycl::nd_item<1> it) { d_scratch[it.get_local_id(0)] = 1.0f; });
            });
            bench("memcpy 256B H2D", 200, [&] { q_compute.memcpy(d_scratch, h_io_stage, 256); });
            bench("memcpy 8KB H2D", 200, [&] { q_compute.memcpy(d_scratch, h_io_stage, 8192); });
            bench("memcpy 256KB H2D", 200, [&] { q_compute.memcpy(d_scratch, h_io_stage, 262144); });
            bench("memcpy 1MB H2D", 100, [&] { q_compute.memcpy(d_scratch, h_io_stage, 1 << 20); });
            {
                namespace syclx = sycl::ext::oneapi::experimental;
                syclx::command_graph<syclx::graph_state::modifiable> g1(q_compute.get_context(), q_compute.get_device());
                g1.begin_recording(q_compute);
                for (int i = 0; i < 8; ++i) q_compute.parallel_for(sycl::nd_range<1>(128, 128), [=](sycl::nd_item<1> it) { d_scratch[it.get_local_id(0)] = 1.0f; });
                g1.end_recording();
                auto e1 = g1.finalize();
                for (int i = 0; i < 20; ++i) q_compute.ext_oneapi_graph(e1);
                q_compute.wait_and_throw();
                const double ta = now();
                for (int i = 0; i < 100; ++i) q_compute.ext_oneapi_graph(e1);
                q_compute.wait_and_throw();
                std::fprintf(stderr, "LAUNCHBENCH %-28s %.2f us/replay\n", "graph of 8 trivial", (now() - ta) / 100);
                syclx::command_graph<syclx::graph_state::modifiable> g2(q_compute.get_context(), q_compute.get_device());
                g2.begin_recording(q_compute);
                for (int i = 0; i < 20; ++i) q_compute.parallel_for(sycl::nd_range<1>(128, 128), [=](sycl::nd_item<1> it) { d_scratch[it.get_local_id(0)] = 1.0f; });
                g2.end_recording();
                auto e2 = g2.finalize();
                for (int i = 0; i < 20; ++i) q_compute.ext_oneapi_graph(e2);
                q_compute.wait_and_throw();
                const double tb2 = now();
                for (int i = 0; i < 100; ++i) q_compute.ext_oneapi_graph(e2);
                q_compute.wait_and_throw();
                std::fprintf(stderr, "LAUNCHBENCH %-28s %.2f us/replay\n", "graph of 20 trivial", (now() - tb2) / 100);
            }
            bench("memcpy 16KB H2D", 200, [&] {
                q_compute.memcpy(d_scratch, h_io_stage, 16384);
            });
            bench("memcpy 64KB H2D", 200, [&] {
                q_compute.memcpy(d_scratch, h_io_stage, 65536);
            });
            // graph of 40 trivial kernels
            {
                namespace syclx = sycl::ext::oneapi::experimental;
                syclx::command_graph<syclx::graph_state::modifiable> g(q_compute.get_context(), q_compute.get_device());
                g.begin_recording(q_compute);
                for (int i = 0; i < 40; ++i) {
                    q_compute.parallel_for(sycl::nd_range<1>(128, 128), [=](sycl::nd_item<1> it) { d_scratch[it.get_local_id(0)] = 1.0f; });
                }
                g.end_recording();
                auto exec = g.finalize();
                for (int i = 0; i < 20; ++i) q_compute.ext_oneapi_graph(exec);
                q_compute.wait_and_throw();
                const double ta = now();
                for (int i = 0; i < 50; ++i) q_compute.ext_oneapi_graph(exec);
                q_compute.wait_and_throw();
                const double tb = now();
                std::fprintf(stderr, "LAUNCHBENCH %-28s %.2f us/replay\n", "graph of 40 trivial", (tb - ta) / 50);
            }
            sycl::free(d_scratch, ctx);
        }
        if (prof && std::getenv("QWEN4_LMHEAD_BENCH")) {
            for (int i = 0; i < 4; ++i) mm_t1<GGMLType::Q6_K>(d_output, D_MODEL, VOCAB_SIZE, d_hc_mixed_q8, d_logits);
            q_compute.wait_and_throw();
            const double ta = now();
            for (int i = 0; i < 16; ++i) mm_t1<GGMLType::Q6_K>(d_output, D_MODEL, VOCAB_SIZE, d_hc_mixed_q8, d_logits);
            q_compute.wait_and_throw();
            const double tb = now();
            std::fprintf(stderr, "LMHEADBENCH q6k t1 gemv = %.1f us\n", (tb - ta) / 16.0);
            for (int i = 0; i < 4; ++i) gpu::launch_matmul_q8_1_t1<GGMLType::Q6_K>(q_compute, d_output, D_MODEL, VOCAB_SIZE, d_hc_mixed_q8, d_logits);
            q_compute.wait_and_throw();
            const double tc = now();
            for (int i = 0; i < 16; ++i) gpu::launch_matmul_q8_1_t1<GGMLType::Q6_K>(q_compute, d_output, D_MODEL, VOCAB_SIZE, d_hc_mixed_q8, d_logits);
            q_compute.wait_and_throw();
            const double td = now();
            std::fprintf(stderr, "LMHEADBENCH q6k engine t1 gemv = %.1f us\n", (td - tc) / 16.0);
            for (int i = 0; i < 4; ++i) gpu::launch_gemv_q8_1_splitk<GGMLType::Q6_K, 4>(q_compute, d_output, gpu::gpu_dense_row_bytes(GGMLType::Q6_K, D_MODEL), D_MODEL, VOCAB_SIZE, d_hc_mixed_q8, d_logits);
            q_compute.wait_and_throw();
            const double te = now();
            for (int i = 0; i < 16; ++i) gpu::launch_gemv_q8_1_splitk<GGMLType::Q6_K, 4>(q_compute, d_output, gpu::gpu_dense_row_bytes(GGMLType::Q6_K, D_MODEL), D_MODEL, VOCAB_SIZE, d_hc_mixed_q8, d_logits);
            q_compute.wait_and_throw();
            const double tf = now();
            std::fprintf(stderr, "LMHEADBENCH q6k splitk4 gemv = %.1f us\n", (tf - te) / 16.0);
            for (int i = 0; i < 4; ++i) gpu::launch_matmul_q8_1_batch<GGMLType::Q6_K>(q_compute, d_output, D_MODEL, VOCAB_SIZE, d_hc_mixed_q8, d_logits, VOCAB_SIZE, 1);
            q_compute.wait_and_throw();
            const double tg = now();
            for (int i = 0; i < 16; ++i) gpu::launch_matmul_q8_1_batch<GGMLType::Q6_K>(q_compute, d_output, D_MODEL, VOCAB_SIZE, d_hc_mixed_q8, d_logits, VOCAB_SIZE, 1);
            q_compute.wait_and_throw();
            const double th = now();
            std::fprintf(stderr, "LMHEADBENCH q6k batch1 gemv = %.1f us\n", (th - tg) / 16.0);
            for (int i = 0; i < 4; ++i) mm_t2<GGMLType::Q6_K>(d_output, D_MODEL, VOCAB_SIZE, d_hc_mixed_q8, d_logits);
            q_compute.wait_and_throw();
            const double ti = now();
            for (int i = 0; i < 8; ++i) mm_t2<GGMLType::Q6_K>(d_output, D_MODEL, VOCAB_SIZE, d_hc_mixed_q8, d_logits);
            q_compute.wait_and_throw();
            const double tj = now();
            std::fprintf(stderr, "LMHEADBENCH q6k t2 gemv (2 rows) = %.1f us\n", (tj - ti) / 8.0);
            // chunked: VOCAB split in 4 pieces, each a separate launch (prefetch effect)
            for (int c = 0; c < 4; ++c) {
                gpu::fast::launch_matmul_q8_1_t1_fast<GGMLType::Q6_K>(
                    q_compute, d_output + static_cast<size_t>(c) * (VOCAB_SIZE / 4) * 2048 / 256 * 212,
                    D_MODEL, VOCAB_SIZE / 4, d_hc_mixed_q8, d_logits + c * (VOCAB_SIZE / 4));
            }
            q_compute.wait_and_throw();
            const double tk = now();
            for (int it = 0; it < 8; ++it) {
                for (int c = 0; c < 4; ++c) {
                    gpu::fast::launch_matmul_q8_1_t1_fast<GGMLType::Q6_K>(
                        q_compute, d_output + static_cast<size_t>(c) * (VOCAB_SIZE / 4) * 2048 / 256 * 212,
                        D_MODEL, VOCAB_SIZE / 4, d_hc_mixed_q8, d_logits + c * (VOCAB_SIZE / 4));
                }
            }
            q_compute.wait_and_throw();
            const double tl = now();
            std::fprintf(stderr, "LMHEADBENCH q6k t1 gemv x4 chunks = %.1f us\n", (tl - tk) / 8.0);
        }
        mm_t1<GGMLType::Q6_K>(
            d_output, D_MODEL, VOCAB_SIZE, d_hc_mixed_q8, d_logits);
        q_compute.wait_and_throw();
        double t0b = prof ? now() : 0.0;
        constexpr size_t bytes = static_cast<size_t>(VOCAB_SIZE) * sizeof(float);
        q_compute.memcpy(h_io_stage, d_logits, bytes).wait_and_throw();
        double t1 = prof ? now() : 0.0;
        if (prof) acc[2] += t0b - t0;
        std::memcpy(out_logits, h_io_stage, bytes);
        double t2 = prof ? now() : 0.0;
        if (prof) {
            acc[0] += t1 - t0; acc[1] += t2 - t1;
            if (++calls % 64 == 0) std::fprintf(stderr, "LMHEAD n=%d h2d+gemv+d2h=%.1f us (gemv=%.1f) memcpy=%.1f us\n",
                                               calls, acc[0]/calls, acc[2]/calls, acc[1]/calls);
        }
    }
};

Qwen4GpuEngine::Qwen4GpuEngine() = default;
Qwen4GpuEngine::~Qwen4GpuEngine() = default;

bool Qwen4GpuEngine::is_available() {
    try {
        sycl::device d(sycl::gpu_selector_v);
        return d.is_gpu();
    } catch (...) {
        return false;
    }
}

bool Qwen4GpuEngine::init(const Qwen4Weights & weights, const GpuOptions & opts, std::string & err) {
    if (opts.max_ctx < 1 || opts.max_ctx > DEFAULT_MAX_CTX) {
        err = "GPU context length must be between 1 and " + std::to_string(DEFAULT_MAX_CTX) + " tokens";
        return false;
    }
    try {
        impl_ = std::make_unique<Impl>();
        impl_->dev = sycl::device(sycl::gpu_selector_v);
        impl_->ctx = sycl::context(impl_->dev);
        if (opts.trace) {
            impl_->q_compute = sycl::queue(
                impl_->ctx, impl_->dev,
                sycl::property_list{sycl::property::queue::in_order{},
                                    sycl::property::queue::enable_profiling{}});
        } else {
            impl_->q_compute = sycl::queue(impl_->ctx, impl_->dev, sycl::property::queue::in_order{});
        }
        impl_->q_dma     = sycl::queue(impl_->ctx, impl_->dev, sycl::property::queue::in_order{});
        impl_->q_mtp     = sycl::queue(impl_->ctx, impl_->dev, sycl::property::queue::in_order{});
        if (!impl_->allocate_and_upload(weights, opts, err)) {
            impl_.reset();
            return false;
        }
        impl_->dbg_setup();
        if (opts.graph_decode) {
            if (!impl_->setup_graph_buffers(err) || !impl_->record_decode_graph_pair(err)) {
                impl_.reset();
                return false;
            }
            // The MTP verification graph (QWEN4_NO_VERIFY_GRAPH=1 keeps the launch-by-launch path).
            if (weights.mtp && !std::getenv("QWEN4_NO_VERIFY_GRAPH")) {
                if (!impl_->setup_verify_buffers(err) || !impl_->record_verify_graph_pair(err)) {
                    impl_.reset();
                    return false;
                }
            }
            impl_->promo_thread_start();
        }
        return true;
    } catch (const std::exception & e) {
        err = std::string("SYCL initialization exception: ") + e.what();
        impl_.reset();
        return false;
    }
}

void Qwen4GpuEngine::reset_state(Qwen4State & host_state) {
    host_state.reset();
    if (impl_) {
        impl_->reset_device_state();
    }
}

Qwen4PrefixState Qwen4GpuEngine::save_prefix(const Qwen4State & host_state) {
    return impl_->save_prefix(host_state);
}

void Qwen4GpuEngine::restore_prefix(Qwen4State & host_state, const Qwen4PrefixState & prefix) {
    impl_->restore_prefix(host_state, prefix);
}
void Qwen4GpuEngine::save_pooled_k(const Qwen4State & host_state,
                                   std::array<std::vector<uint16_t>, N_QSA_LAYERS> & out) {
    impl_->save_pooled_k(host_state, out);
}
void Qwen4GpuEngine::restore_pooled_k(const Qwen4State & host_state,
                                      const std::array<std::vector<uint16_t>, N_QSA_LAYERS> & in) {
    impl_->restore_pooled_k(host_state, in);
}

bool Qwen4GpuEngine::save_snapshot(std::FILE * f, const Qwen4State & host_state) {
    return impl_ && impl_->save_snapshot(f, host_state);
}

bool Qwen4GpuEngine::load_snapshot(std::FILE * f, Qwen4State & host_state) {
    return impl_ && impl_->load_snapshot(f, host_state);
}

ForwardCapture Qwen4GpuEngine::no_capture;

void Qwen4GpuEngine::forward(
        Qwen4State & host_state,
        const int32_t * tokens,
        int32_t n_tokens,
        float * out_logits,
        const DebugDumpOpts * dbg,
        ForwardCapture & capture) {
    impl_->forward(host_state, tokens, n_tokens, out_logits, dbg, capture);
}

void Qwen4GpuEngine::reject_second_token(Qwen4State & host_state) {
    impl_->reject_second_token(host_state);
}

void Qwen4GpuEngine::mtp_logits(const float * mixed, float * out_logits) {
    impl_->mtp_logits(mixed, out_logits);
}

int32_t Qwen4GpuEngine::mtp_draft_step(const int32_t * tokens, const float * residuals,
                                       int32_t n_tokens, float * draft_logits_out) {
    return impl_ ? impl_->mtp_draft_step(tokens, residuals, n_tokens, draft_logits_out) : -1;
}

bool Qwen4GpuEngine::mtp_draft_sync(const QsaLayerState & st, int32_t pos, int32_t shared_prefix) {
    return impl_ && impl_->mtp_draft_sync(st, pos, shared_prefix);
}

GpuStats Qwen4GpuEngine::stats() const {
    if (!impl_) return GpuStats{};
    GpuStats s = impl_->st;
    s.mtp_lookups = impl_->mtp_lookup_count;
    s.mtp_hits = impl_->mtp_hit_count;
    s.mtp_promotions = impl_->mtp_promotion_count;
    s.promo_calls = impl_->dbg_promo_calls;
    s.promo_ring = impl_->dbg_promo_ring;
    s.promo_freq = impl_->dbg_promo_freq;
    s.promo_slot = impl_->dbg_promo_slot;
    s.promo_done = impl_->dbg_promo_done;
    s.promo_k = impl_->promo_k();
    {
        std::lock_guard<std::mutex> lk(impl_->promo_mu);
        s.promo_pack_ms = impl_->promo_pack_us * 1e-3;
        s.promo_dma_ms = impl_->promo_dma_us * 1e-3;
        s.promo_queue_ms = impl_->promo_queue_us * 1e-3;
    }
    if (impl_->pool) {
        s.bridge_threads = impl_->pool->n_threads_total();
        s.bridge_jobs = impl_->pool->jobs_done();
        s.bridge_experts = impl_->pool->experts_done();
        s.bridge_busy_ms = static_cast<double>(impl_->pool->busy_ns()) / 1e6;
    }
    s.bridge_errors = impl_->bridge_errors;
    s.kv_grow_pages = impl_->qsa_vram_slabs_used;
    s.kv_grow_max_pages = impl_->kv_grow_on ? impl_->kv_grow_max_pages : 0;
    const int32_t vram_kv_rows = impl_->qsa_stage_rows + impl_->qsa_vram_slabs_used * KV_PAGE_TOKENS;
    int32_t max_valid = 0;
    for (int32_t qi = 0; qi < N_QSA_LAYERS; ++qi) {
        if (impl_->kv_host_valid[qi] > max_valid) max_valid = impl_->kv_host_valid[qi];
    }
    const int32_t host_rows = std::max(0, max_valid - vram_kv_rows);
    s.kv_host_pages = (host_rows + KV_PAGE_TOKENS - 1) / KV_PAGE_TOKENS;
    s.pinned_host_bytes = impl_->host_arena.used_bytes();
    return s;
}

std::string Qwen4GpuEngine::device_name() const {
    return impl_ ? impl_->dev.get_info<sycl::info::device::name>() : std::string{};
}

std::string Qwen4GpuEngine::pci_address() const {
    try {
        return impl_ ? impl_->dev.get_info<sycl::ext::intel::info::device::pci_address>() : std::string{};
    } catch (const sycl::exception &) {
        return {};
    }
}

uint64_t Qwen4GpuEngine::device_memory_bytes() const {
    return impl_ ? impl_->dev.get_info<sycl::info::device::global_mem_size>() : 0;
}

void Qwen4GpuEngine::reset_stats() {
    if (!impl_) return;
    impl_->st.moe_lookups = 0;
    impl_->st.moe_hits = 0;
    impl_->st.moe_misses = 0;
    impl_->mtp_lookup_count = 0;
    impl_->mtp_hit_count = 0;
    impl_->mtp_promotion_count = 0;
    impl_->st.moe_promotions = 0;
    impl_->st.prefill_gpu_experts = 0;
    impl_->st.prefill_cpu_experts = 0;
}

void Qwen4GpuEngine::set_mrope(const int32_t * host_pos_thw, int32_t n_cells, int32_t delta) {
    if (!impl_) return;
    if (!host_pos_thw || n_cells <= 0) {
        clear_mrope();
        return;
    }
    if (n_cells > impl_->mrope_tab_cap) {
        if (impl_->d_mrope_tab) sycl::free(impl_->d_mrope_tab, impl_->q_compute);
        impl_->mrope_tab_cap = std::max(n_cells, 4096);
        impl_->d_mrope_tab = sycl::malloc_device<int32_t>(static_cast<size_t>(impl_->mrope_tab_cap) * 3, impl_->q_compute);
    }
    const size_t bytes = static_cast<size_t>(n_cells) * 3 * sizeof(int32_t);
    impl_->h_mrope_tab.assign(host_pos_thw, host_pos_thw + static_cast<size_t>(n_cells) * 3);
    impl_->mrope_cells = n_cells;
    impl_->mrope_delta = delta;
    impl_->q_compute.memcpy(impl_->d_mrope_tab, host_pos_thw, bytes);
    if (impl_->d_mrope_delta) {
        impl_->q_compute.memcpy(impl_->d_mrope_delta, &delta, sizeof(int32_t));
    }
    impl_->q_compute.wait_and_throw();
    impl_->st.h2d_bytes += bytes + sizeof(int32_t);
}

void Qwen4GpuEngine::clear_mrope() {
    if (!impl_) return;
    impl_->mrope_cells = 0;
    impl_->mrope_delta = 0;
    impl_->h_mrope_tab.clear();
    if (impl_->d_mrope_delta) {
        int32_t zero = 0;
        impl_->q_compute.memcpy(impl_->d_mrope_delta, &zero, sizeof(int32_t)).wait_and_throw();
    }
}

bool Qwen4GpuEngine::encode_vision(const VisionEncoder & enc,
                                   const ProcessedMedia & media,
                                   std::vector<float> & out_embeds,
                                   VisionEncodeStats & vstats,
                                   std::string & err) {
    if (!impl_) {
        err = "GPU engine not initialized";
        return false;
    }
    impl_->q_compute.wait_and_throw();
    if (impl_->head_alias_on && impl_->d_output && impl_->d_output_bytes >= 256ull * 1024 * 1024) {
        impl_->output_dirty = true;
        impl_->output_dirty_bytes = impl_->d_output_bytes;
        bool ok = enc.encode(media, &impl_->q_compute,
                             const_cast<uint8_t *>(impl_->d_output), impl_->d_output_bytes,
                             out_embeds, vstats, err);
        impl_->st.h2d_bytes += vstats.h2d_bytes;
        impl_->st.h2d_ms += vstats.h2d_ms;
        impl_->st.d2h_bytes += vstats.d2h_bytes;
        impl_->st.d2h_ms += vstats.d2h_ms;
        return ok;
    }
    const size_t tmp_bytes = 280ull * 1024 * 1024;
    uint8_t * tmp = sycl::malloc_device<uint8_t>(tmp_bytes, impl_->q_compute);
    if (!tmp) {
        err = "failed to allocate temporary GPU scratch for vision encoder";
        return false;
    }
    bool ok = enc.encode(media, &impl_->q_compute, tmp, tmp_bytes, out_embeds, vstats, err);
    sycl::free(tmp, impl_->q_compute);
    impl_->st.h2d_bytes += vstats.h2d_bytes;
    impl_->st.h2d_ms += vstats.h2d_ms;
    impl_->st.d2h_bytes += vstats.d2h_bytes;
    impl_->st.d2h_ms += vstats.d2h_ms;
    return ok;
}

} // namespace qwen4
