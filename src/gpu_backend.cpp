#include "gpu_backend.hpp"
#include "cpu_ops.hpp"
#include "moe_bridge.hpp"
#include "gpu_kernels.hpp"
#include "qsa_sparse_gpu.hpp"
#include "moe_prefill_gpu.hpp"
#include "moe_prefill_i8.hpp"
#include "gemv_fast2.hpp"
#include "gemv_next.hpp"
#include "gemv_t2.hpp"
#include "output_t2_xmx.hpp"
#include "moe_hit_fast.hpp"
#include "hcnext.hpp"
#include "plefast.hpp"
#include "hcfast.hpp"
#include "qsa_verify_t2.hpp"
#include "quant.hpp"
#include "gpu_mtp_draft.hpp"
#include "runtime_env.hpp"
#ifdef QWEN4_ZE_COPY
#include "expert_copy.hpp"
#endif

#include <sycl/sycl.hpp>
#include <sycl/ext/oneapi/experimental/graph.hpp>

#include <algorithm>
#include <array>
#include <atomic>
#include <cassert>
#include <charconv>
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
    uint8_t * attn_qkv_gate = nullptr;
    bool qkv_gate_packed = false;
    const uint8_t * ssm_beta_alpha = nullptr;
    const float *   ssm_conv1d = nullptr;
    const float *   ssm_dt_bias = nullptr;
    const float *   ssm_a = nullptr;
    const float *   ssm_norm = nullptr;
    uint8_t * ssm_out = nullptr;
    bool output_packed = false;

    // QSA
    uint8_t *       attn_q = nullptr;
    const uint8_t * attn_k = nullptr;
    const uint8_t * attn_v = nullptr;
    const float *   attn_q_norm = nullptr;
    const float *   attn_k_norm = nullptr;
    uint8_t * attn_output = nullptr;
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
    std::array<std::unique_ptr<ExecGraph>, 2> g4_sparse;
    int32_t draft_margin = -1;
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
    struct PromoJob {
        int32_t slot;
        int32_t buf;
        int32_t layer;
        int32_t exp;
        uint8_t * dst;
        uint64_t batch;
        int32_t previous_layer;
    };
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
        std::vector<std::pair<uint8_t *, size_t>> chunks;   // base, bytes
        size_t off = 0;
        void * get(size_t bytes, size_t align, sycl::queue & q) {
            for (;;) {
                if (!chunks.empty()) {
                    uint8_t * base = chunks.back().first;
                    const size_t cap = chunks.back().second;
                    const size_t a = (off + align - 1) & ~(align - 1);
                    if (a + bytes <= cap) {
                        void * p = base + a;
                        off = a + bytes;
                        return p;
                    }
                }
                const size_t need = std::max<size_t>(bytes + align, size_t(32) << 20);
                uint8_t * b = static_cast<uint8_t *>(sycl::malloc_host(need, q));
                if (!b) return nullptr;
                chunks.emplace_back(b, need);
                off = 0;
            }
        }
        bool owns(const void * p) const {
            for (const auto & c : chunks) {
                if (p >= c.first && p < c.first + c.second) return true;
            }
            return false;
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
                    mm_t1<GGMLType::Q8_0>(dl.ssm_out, SSM_VAL_DIM, D_MODEL, d_gdn_attn_q8, d_block_out);
                    dbg_copy(il == 0 ? "l0_attn" : (il == 1 ? "l1_attn" : "none"), d_block_out);
                    dbg_layer_copy(il, "_attn", d_block_out);
                } else {
                    const int32_t qi = qsa_layer_index(il);
                    float *    d_pq = reinterpret_cast<float *>(d_qsa_d2h_pkg);
                    float *    d_pg = reinterpret_cast<float *>(d_qsa_d2h_pkg + Q1_BYTES);
                    uint16_t * d_pk = reinterpret_cast<uint16_t *>(d_qsa_d2h_pkg + 2 * Q1_BYTES);
                    uint16_t * d_pv = reinterpret_cast<uint16_t *>(d_qsa_d2h_pkg + 2 * Q1_BYTES + KV1_BYTES);
                    mm_t1<GGMLType::Q8_0>(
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
                            d_qsa_tail_k_raw[qi], d_qsa_pooled_k[qi], 0, d_g_pos);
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
                            d_qsa_tail_k_raw[qi], d_qsa_pooled_k[qi], 0, d_g_pos);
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
                    mm_t1<GGMLType::Q8_0>(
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
            mm_t1<GGMLType::Q6_K>(
                d_output, D_MODEL, VOCAB_SIZE, d_hc_mixed_q8, d_logits);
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
            for (auto & sm : slots) sm.freq >>= 1;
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
            promo_submit(il);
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
        promo_submit();
        ghost_submit();
        st.graph_post_ms += us(t3, clk::now()) * 1e-3;
    }

    // ---------------- two-token verification step (MTP) as one command graph ----------------

    bool setup_verify_buffers(std::string & err) {
        const int rows = decode_scratch_rows;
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
            h_v_pkg[il]  = host_new<uint8_t>(rows * (gpu::CTRL_PKG_HDR_BYTES + D_MODEL * sizeof(float)));
            h_v_rows[il] = host_new<float>(rows * D_MODEL);
        }
        h_v_qpkg.assign(N_QSA_LAYERS, nullptr);
        for (int32_t qi = 0; qi < N_QSA_LAYERS; ++qi) {
            h_v_qpkg[qi] = host_new<uint8_t>(2 * QSA_PKG_BYTES);
        }
        d_v_qsa_pkg  = sycl::malloc_device<uint8_t>(2 * QSA_PKG_BYTES, q_compute);
        d_v_qsa_kv_step = sycl::malloc_device<uint16_t>(
            static_cast<size_t>(N_QSA_LAYERS) * rows * 2 * N_KV_HEADS * HEAD_DIM, q_compute);
        h_v_qsa_kv_step = host_new<uint16_t>(
            static_cast<size_t>(N_QSA_LAYERS) * rows * 2 * N_KV_HEADS * HEAD_DIM);
        h_v_kqv_gpu  = host_new<float>(2 * N_Q_HEADS * HEAD_DIM);
        h_v_pos_dbg  = host_new<int32_t>(2);
        d_v_pos      = sycl::malloc_device<int32_t>(rows, q_compute);
        h_v_pos_p    = host_new<int32_t>(rows);
        d_v_ring     = sycl::malloc_device<int32_t>(rows, q_compute);
        h_v_ring_p   = host_new<int32_t>(rows);
        d_v_replay   = sycl::malloc_device<int32_t>(G_REPLAY_WORDS, q_compute);
        h_v_replay_p = host_new<int32_t>(G_REPLAY_WORDS);
        q_compute.memset(d_v_replay, 0, static_cast<size_t>(G_REPLAY_WORDS) * sizeof(int32_t));
        h_v_emb_pin  = host_new<float>(rows * D_MODEL);
        h_v_ple_pin  = host_new<float>(rows * PLE_EMB_DIM);
        h_v_qkqv     = host_new<float>(2 * N_Q_HEADS * HEAD_DIM);
        h_v_qkqv_q8  = host_new<gpu::BlockQ8_1>(2 * (N_Q_HEADS * HEAD_DIM / 32));
        d_v_topk     = sycl::malloc_device<gpu::TopKEntry>(rows * G_TOPK_CHUNKS * 5, q_compute);
        h_v_topk     = host_new<gpu::TopKEntry>(rows * G_TOPK_CHUNKS * 5);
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
        for (auto & graph : g4_sparse) graph.reset();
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

    void verify_sparse_attention(int32_t layer, int32_t offset) {
        constexpr size_t query_bytes = static_cast<size_t>(N_Q_HEADS) * HEAD_DIM * sizeof(float);
        auto * positions = d_v_pos + offset;
        gpu::launch_qsa_indexer_score_t2(q_compute, d_idx_q, d_qsa_pooled_k[layer], d_qsa_sel_scores,
                                         max_blocks, max_blocks, positions);
        gpu::launch_qsa_select_blocks_radix<2>(q_compute, d_qsa_sel_scores, max_blocks,
                                              d_qsa_sel_blocks, d_qsa_sel_pos, d_qsa_sel_n, 0, positions);
        gpu::QsaKvSource source{};
        source.k_stage = d_qsa_k_stage[layer];
        source.v_stage = d_qsa_v_stage[layer];
        source.stage_rows = qsa_stage_rows;
        source.k_pages = d_qsa_k_pages[layer];
        source.v_pages = d_qsa_v_pages[layer];
        source.cur_n = 2;
        source.cur_pos_dev = positions;
        source.cur_k0 = reinterpret_cast<const uint16_t *>(d_v_qsa_pkg + 2 * query_bytes);
        source.cur_v0 = source.cur_k0 + QSA_KV_ROW;
        source.cur_k1 = reinterpret_cast<const uint16_t *>(d_v_qsa_pkg + QSA_PKG_BYTES + 2 * query_bytes);
        source.cur_v1 = source.cur_k1 + QSA_KV_ROW;
        source = with_hcache(source, layer);
        gpu::launch_qsa_host_cache_fill<2>(q_compute, d_qsa_sel_blocks, positions, source,
                                           d_qsa_hc_k[layer], d_qsa_hc_v[layer], d_qsa_hc_tags[layer]);
        gpu::launch_qsa_sparse_attn<2>(
            q_compute, reinterpret_cast<const float *>(d_v_qsa_pkg),
            reinterpret_cast<const float *>(d_v_qsa_pkg + QSA_PKG_BYTES),
            source, d_qsa_sel_pos, d_qsa_sel_n, d_qsa_part_o, d_qsa_part_ml);
        gpu::launch_qsa_sparse_merge<2>(
            q_compute, d_qsa_part_o, d_qsa_part_ml,
            reinterpret_cast<const float *>(d_v_qsa_pkg + query_bytes),
            reinterpret_cast<const float *>(d_v_qsa_pkg + QSA_PKG_BYTES + query_bytes),
            d_qsa_kqv_out + offset * SSM_VAL_DIM, d_qsa_kqv_q8 + offset * (SSM_VAL_DIM / 32));
    }

    void verify_four_attention(const DenseLayerPtrs & layer, int32_t index) {
        if (is_recr_layer(index)) {
            const int32_t recurrent = recr_layer_index(index);
            gpu::fast::launch_gdn_qkvz_ba_q8_t2_fast<true, 4>(
                q_compute, layer.attn_qkv_gate, layer.ssm_beta_alpha, d_hc_mixed_q8, d_gdn_qkvz, d_gdn_ba);
            float * middle = d_later_ssm + recurrent * recurrent_size;
            float * last = d_recr_ssm_state[recurrent];
            for (int32_t offset : {0, 2}) {
                gpu::launch_deltanet_conv_recurrent_t2(
                    q_compute, d_gdn_qkvz + offset * SSM_QKV_GATE_ROWS, d_gdn_ba + offset * 2 * SSM_DT_RANK,
                    layer.ssm_conv1d, layer.ssm_dt_bias, layer.ssm_a, layer.ssm_norm, d_recr_conv_hist[recurrent], 0,
                    offset ? middle : last, offset ? middle + recurrent_total : d_first_ssm[recurrent],
                    d_gdn_attn_out + offset * SSM_VAL_DIM, d_gdn_attn_q8 + offset * (SSM_VAL_DIM / 32),
                    d_v_ring + offset, offset ? last : middle);
            }
            gpu::fast::PackedOutputQ8::project<4>(q_compute, layer.ssm_out, d_gdn_attn_q8, d_block_out);
        } else {
            const int32_t attention = qsa_layer_index(index);
            constexpr int32_t rows = 2 * (N_Q_HEADS + N_KV_HEADS) * HEAD_DIM;
            gpu::fast::PackedQkvQ8::project<4>(q_compute, layer.attn_q, d_hc_mixed_q8, d_qsa_qkv_raw);
            for (int32_t offset : {0, 2}) {
                bf16_t2(layer.indexer_k_proj, D_MODEL, IDX_DIM, d_hc_mixed + offset * D_MODEL, d_idx_k_raw,
                        layer.indexer_q_proj, IDX_HEADS * IDX_DIM, d_idx_q);
                gpu::launch_qsa_prep_pack_t2(
                    q_compute, d_qsa_qkv_raw + offset * rows, layer.attn_q_norm, layer.attn_k_norm,
                    d_v_qsa_pkg, d_idx_q, d_idx_k_raw, layer.indexer_q_norm, layer.indexer_k_norm,
                    d_qsa_tail_k_raw[attention], d_qsa_pooled_k[attention], d_v_pos + offset,
                    d_v_qsa_kv_step + (attention * 4 + offset) * 2 * QSA_KV_ROW,
                    d_qsa_k_stage[attention], d_qsa_v_stage[attention], qsa_stage_rows);
                if (!offset) {
                    q_compute.memcpy(d_middle_tail + attention * index_tail_size, d_qsa_tail_k_raw[attention],
                                     index_tail_size * sizeof(float));
                }
                verify_sparse_attention(attention, offset);
            }
            gpu::fast::PackedOutputQ8::project<4>(q_compute, layer.attn_output, d_qsa_kqv_q8, d_block_out);
        }
    }

    template<int NT = 2>
    bool record_verify_graph(std::string & err, std::unique_ptr<ExecGraph> & out, bool sparse = false) {
        static_assert(NT == 2 || NT == 4);
        namespace syclx = sycl::ext::oneapi::experimental;
        try {
            syclx::command_graph<syclx::graph_state::modifiable> g(q_compute.get_context(), q_compute.get_device());
            g.begin_recording(q_compute);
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

            q_compute.memcpy(d_emb, h_v_emb_pin, NT * D_MODEL * sizeof(float));
            q_compute.memcpy(d_ple_emb, h_v_ple_pin, NT * PLE_EMB_DIM * sizeof(float));
            q_compute.memcpy(d_v_pos, h_v_pos_p, NT * sizeof(int32_t));
            q_compute.memcpy(d_v_ring, h_v_ring_p, NT * sizeof(int32_t));
            gpu::launch_expand_emb_to_hc(q_compute, d_emb, d_res_hc, NT);
            for (int32_t il = 0; il < N_LAYERS; ++il) {
                const auto & dl = d_layers[il];
                if (il == PLE_LAYER) {
                    for (int32_t offset = 0; offset < NT; offset += 2) {
                        bf16_t2(dl.ple_key, PLE_EMB_DIM, HC_DIM, d_ple_emb + offset * PLE_EMB_DIM,
                                d_ple_key + offset * HC_DIM, dl.ple_value, D_MODEL, d_ple_val + offset * D_MODEL);
                    }
                    for (int32_t t = 0; t < NT; ++t) {
                        const size_t h_off = static_cast<size_t>(t) * HC_DIM;
                        ple_rmsnorm(d_ple_key + h_off, dl.ple_norm_key,   d_ple_key + h_off, HC_MULT, HC_MULT, D_MODEL);
                        ple_rmsnorm(d_res_hc + h_off,  dl.ple_norm_query, d_hc_xn + h_off,   HC_MULT, HC_MULT, D_MODEL);
                        ple_gate(d_ple_key + h_off, d_hc_xn + h_off,
                                 d_ple_val + static_cast<size_t>(t) * D_MODEL, d_ple_gated + h_off, 1);
                        ple_rmsnorm(d_ple_gated + h_off, dl.ple_norm_conv, d_ple_normed + h_off, HC_MULT, HC_MULT, D_MODEL);
                    }
                    gpu::launch_ple_conv1d_silu_update_add(q_compute, d_ple_normed, dl.ple_conv1d, d_ple_conv_hist,
                                                           d_ple_gated, d_ple_conv_out, d_res_hc, NT, d_first_ple_hist,
                                                           NT == 4 ? d_later_ple_hist : nullptr);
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
                if constexpr (NT == 4) {
                    verify_four_attention(dl, il);
                } else if (is_recr_layer(il)) {
                    const int32_t ri = recr_layer_index(il);
                    if (fast_disabled("t2")) {
                        gpu::launch_matmul_q8_1_batch<GGMLType::Q5_K>(
                            q_compute, dl.attn_qkv_gate, D_MODEL, SSM_QKV_GATE_ROWS, d_hc_mixed_q8, d_gdn_qkvz, SSM_QKV_GATE_ROWS, NT, true);
                        gpu::launch_matmul_q8_1_batch<GGMLType::Q8_0>(
                            q_compute, dl.ssm_beta_alpha, D_MODEL, 2 * SSM_DT_RANK, d_hc_mixed_q8, d_gdn_ba, 2 * SSM_DT_RANK, NT, true);
                    } else if (use_packed_gdn(sparse)) {
                        gpu::fast::launch_gdn_qkvz_ba_q8_t2_fast<true>(
                            q_compute, dl.attn_qkv_gate, dl.ssm_beta_alpha, d_hc_mixed_q8, d_gdn_qkvz, d_gdn_ba);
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
                    project_output_t2(dl.ssm_out, d_gdn_attn_q8, sparse);
                } else {
                    const int32_t qi = qsa_layer_index(il);
                    if (use_packed_output(sparse)) {
                        gpu::fast::PackedQkvQ8::project(q_compute, dl.attn_q, d_hc_mixed_q8, d_qsa_qkv_raw);
                    } else {
                        mm_t2<GGMLType::Q8_0>(dl.attn_q, D_MODEL, TOTAL_QKV_ROW, d_hc_mixed_q8, d_qsa_qkv_raw);
                    }
                    const bool need_idx_q = sparse || fast_disabled("skipidxq");
                    bf16_t2(dl.indexer_k_proj, D_MODEL, IDX_DIM, d_hc_mixed, d_idx_k_raw,
                            dl.indexer_q_proj, need_idx_q ? IDX_HEADS * IDX_DIM : 0, d_idx_q);
                    uint16_t * d_k_step = qsa_gpu_off() ? nullptr :
                        d_v_qsa_kv_step + static_cast<size_t>(qi) * 2 * 2 * N_KV_HEADS * HEAD_DIM;
                    const bool paired_prep = !fast_disabled("qsaprep2");
                    if (paired_prep) {
                        gpu::launch_qsa_prep_pack_t2(
                            q_compute, d_qsa_qkv_raw, dl.attn_q_norm, dl.attn_k_norm,
                            d_v_qsa_pkg, need_idx_q ? d_idx_q : nullptr, d_idx_k_raw,
                            dl.indexer_q_norm, dl.indexer_k_norm,
                            d_qsa_tail_k_raw[qi], d_qsa_pooled_k[qi], d_v_pos,
                            d_k_step, d_qsa_k_stage[qi], d_qsa_v_stage[qi], qsa_stage_rows);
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
                        const uint16_t * cur_k0 = reinterpret_cast<const uint16_t *>(d_v_qsa_pkg + 2 * Q1_BYTES);
                        const uint16_t * cur_v0 = reinterpret_cast<const uint16_t *>(d_v_qsa_pkg + 2 * Q1_BYTES + KV1_BYTES);
                        const uint16_t * cur_k1 = reinterpret_cast<const uint16_t *>(d_v_qsa_pkg + PKG_BYTES + 2 * Q1_BYTES);
                        const uint16_t * cur_v1 = reinterpret_cast<const uint16_t *>(d_v_qsa_pkg + PKG_BYTES + 2 * Q1_BYTES + KV1_BYTES);
                        if (!paired_prep) {
                            gpu::launch_qsa_kv_fanout_t2(
                                q_compute, cur_k0, cur_v0, cur_k1, cur_v1,
                                d_qsa_k_stage[qi], d_qsa_v_stage[qi],
                                d_k_step, d_k_step + N_KV_HEADS * HEAD_DIM, d_v_pos, qsa_stage_rows);
                        }
                        if (sparse) {
                            verify_sparse_attention(qi, 0);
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
                    project_output_t2(dl.attn_output, d_qsa_kqv_q8, sparse);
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
                    if constexpr (NT == 4) {
                        gpu::launch_host_wait_add_f32(q_compute, d_block_out, h_v_rows[il], h_v_flag[il],
                                                      G_SPIN_BOUND, h_v_spins[2 * il], h_v_tmo[2 * il], NT * D_MODEL);
                    } else {
                        gpu::launch_host_wait_add2_f32(q_compute, d_block_out, d_block_out + D_MODEL,
                                                       h_v_rows[il], h_v_rows[il] + D_MODEL, h_v_flag[il],
                                                       G_SPIN_BOUND, h_v_spins[2 * il], h_v_spins[2 * il + 1],
                                                       h_v_tmo[2 * il], h_v_tmo[2 * il + 1], D_MODEL);
                    }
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
            if constexpr (NT == 4) {
                gpu::fast::launch_matmul_q8_1_t4_fast<GGMLType::Q6_K>(
                    q_compute, d_output, D_MODEL, VOCAB_SIZE, d_hc_mixed_q8, d_logits);
            } else {
                mm_t2<GGMLType::Q6_K>(d_output, D_MODEL, VOCAB_SIZE, d_hc_mixed_q8, d_logits);
            }
            for (int32_t offset = 0; offset < NT; offset += 2) {
                gpu::launch_topk5_f32_t2(q_compute, d_logits + offset * VOCAB_SIZE, VOCAB_SIZE,
                                         d_v_topk + offset * G_TOPK_CHUNKS * 5, G_TOPK_CHUNKS);
            }
            q_compute.memcpy(h_v_topk, d_v_topk, static_cast<size_t>(NT) * G_TOPK_CHUNKS * 5 * sizeof(gpu::TopKEntry));
            if (!qsa_gpu_off()) {
                // One D2H for the K/V of both tokens of every sparse-attention layer: the host
                // KV cache (used by the launch-by-launch paths and by a later stage top-up) is
                // refreshed from it after the graph has run.
                q_compute.memcpy(h_v_qsa_kv_step, d_v_qsa_kv_step,
                                 static_cast<size_t>(N_QSA_LAYERS) * NT * 2 * N_KV_HEADS * HEAD_DIM * sizeof(uint16_t));
                if (NT == 2 && std::getenv("QWEN4_QSA_SELFCHECK")) {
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

    template<int NT = 2>
    void run_verify_step(Qwen4State & host_state, const int32_t * tokens, float * out_logits,
                         ForwardCapture & capture, TopK5 * extra = nullptr) {
        using clk = std::chrono::steady_clock;
        const auto us = [](clk::time_point a, clk::time_point b) {
            return std::chrono::duration<double, std::micro>(b - a).count();
        };
        constexpr size_t CTRL_BYTES = gpu::CTRL_PKG_HDR_BYTES + D_MODEL * sizeof(float);
        const int32_t start_pos = host_state.n_pos;
        const auto t_pre = clk::now();

        const size_t emb_row_bytes = (static_cast<size_t>(D_MODEL) / 256) * sizeof(BlockQ5_K);
        for (int32_t t = 0; t < NT; ++t) {
            dequantize_row(GGMLType::Q5_K,
                           weights->token_embd.data + static_cast<size_t>(tokens[t]) * emb_row_bytes,
                           h_v_emb_pin + static_cast<size_t>(t) * D_MODEL, D_MODEL);
        }
        float * h_ple = host_state.scratch.ple_emb.data();
        ple_hash_and_gather(*weights, host_state.ple, tokens, NT, h_ple);
        std::memcpy(h_v_ple_pin, h_ple, NT * PLE_EMB_DIM * sizeof(float));
        for (int32_t row = 0; row < NT; ++row) {
            h_v_pos_p[row] = start_pos + row;
            h_v_ring_p[row] = (recr_conv_ring_pos[0] + row) & gpu::SSM_CONV_RING_MASK;
        }
        // Every swap decided up to two steps ago is in the table from now on, and nothing younger.
        if (promo_batch >= 2) {
            const uint64_t visible = promo_batch - 2;
            promo_wait_batch(visible);
            promo_apply_upto(visible);
        }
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
        adapt_promo_k(NT);
        token_promos = 0;
        if (current_fwd_id % PROMO_AGING_TOKENS == 0) {
            for (auto & sm : slots) sm.freq >>= 1;
        }
        if (promo_window() > 0 && current_fwd_id % promo_window() == 0) {
            std::memset(miss_freq, 0, sizeof(miss_freq));
        }

        if (!qsa_gpu_off()) {
            // Sync VRAM stage [0, min(start_pos, qsa_stage_rows)) and pinned host pages
            // [qsa_stage_rows, start_pos) so verification works seamlessly up to 256K.
            for (int32_t qi = 0; qi < N_QSA_LAYERS; ++qi) {
                if (!qsa_kv_sync(host_state, qi, start_pos)) {
                    throw std::runtime_error("the KV cache of the verification sparse attention could not be synced");
                }
            }
        }

        const auto t0 = clk::now();
        const bool want_sparse = !qsa_gpu_off() && qsa_sel_gpu() &&
                                 !qsa_dense_fits(start_pos + NT, qsa_stage_rows);
        if (NT == 2 && want_sparse && !g2_sparse_recorded) {
            q_compute.wait_and_throw();
            std::string rerr;
            if (!record_verify_graph_pair(rerr, true)) {
                throw std::runtime_error("recording the sparse verification command graph failed: " + rerr);
            }
            g2_sparse_recorded = true;
        }
        const bool use_sparse = want_sparse && g2_sparse_recorded;
        ExecGraph * graph;
        if constexpr (NT == 4) {
            auto & selected = g4_sparse[d_ple_conv_hist != g2_ple_main];
            if (!selected) {
                q_compute.wait_and_throw();
                std::string error;
                if (!record_verify_graph<4>(error, selected, true)) throw std::runtime_error(error);
            }
            graph = selected.get();
        } else {
            graph = use_sparse
                ? (d_ple_conv_hist != g2_ple_main_sparse ? g2_exec_sparse_alt : g2_exec_sparse).get()
                : (d_ple_conv_hist != g2_ple_main ? g2_exec_alt : g2_exec).get();
        }
        auto ev = host_graphs.submit(*graph);
        st.verify_pre_ms += us(t_pre, t0) * 1e-3;
        const auto t1 = clk::now();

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
            int32_t ids[NT * N_EXPERTS_USED], row_ids[NT * N_EXPERTS_USED];
            float coefficients[NT * N_EXPERTS_USED];
            const float * inputs[NT];
            float * outputs[NT];
            int32_t tasks = 0;
            uint32_t mask = 0x80u;
            const bool add_all = NT == 4 && il < PLE_LAYER;
            for (int32_t row = 0; row < NT; ++row) {
                const auto * package = h_v_pkg[il] + row * CTRL_BYTES;
                outputs[row] = h_v_rows[il] + row * D_MODEL;
                inputs[row] = reinterpret_cast<const float *>(package + gpu::CTRL_PKG_HDR_BYTES);
                moe_host_service_pkg(il, row, package, outputs[row], pending_promo_il, pending_promo_e, false);
                const int32_t misses = *reinterpret_cast<const int32_t *>(package + 68);
                if (misses || add_all) std::fill_n(outputs[row], D_MODEL, 0.0f);
                if (misses) mask |= 2u << row;
                for (int32_t index = 0; index < misses; ++index) {
                    ids[tasks] = reinterpret_cast<const int32_t *>(package + 72)[index];
                    coefficients[tasks] = reinterpret_cast<const float *>(package + 104)[index];
                    row_ids[tasks++] = row;
                }
            }
            if (tasks) {
                const auto started = clk::now();
                moe_cpu_subset_rows_f32(weights->layers[il], inputs, NT, ids, row_ids, coefficients, tasks, outputs);
                const int32_t bin = std::min(tasks, 3) - 1;
                st.moe_cpu_us[bin] += us(started, clk::now());
                ++st.moe_cpu_n[bin];
            }
            if (tasks || add_all) host_publish();
            host_flag_raise_val(h_v_flag[il], add_all ? 1u : mask);
            moe_us += us(tb, clk::now());
            for (int32_t t = 0; t < NT; ++t) {
                const uint8_t * pkg = h_v_pkg[il] + static_cast<size_t>(t) * CTRL_BYTES;
                const int32_t   n_misses = reinterpret_cast<const int32_t *>(pkg + 68)[0];
                const int32_t * miss_ids = reinterpret_cast<const int32_t *>(pkg + 72);
                for (int32_t m = 0; m < n_misses; ++m) graph_promotion(il, miss_ids[m]);
            }
            promo_submit(il);
            pending_promo_il = -1;
            pending_promo_e  = -1;
        }
        const auto t2 = clk::now();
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
                qsa_stage_written(k, start_pos, start_pos + NT);
                const uint16_t * src = h_v_qsa_kv_step
                    + static_cast<size_t>(k) * NT * 2 * N_KV_HEADS * HEAD_DIM;
                auto & qsa_st = host_state.qsa[k];
                for (int32_t t = 0; t < NT; ++t) {
                    const uint16_t * row = src + static_cast<size_t>(t) * 2 * N_KV_HEADS * HEAD_DIM;
                    std::memcpy(qsa_st.ensure_k_slot(start_pos + t), row, KV1_BYTES);
                    std::memcpy(qsa_st.ensure_v_slot(start_pos + t), row + N_KV_HEADS * HEAD_DIM, KV1_BYTES);
                    if (!qsa_kv_write_host_row(k, start_pos + t, row, row + QSA_KV_ROW)) {
                        throw std::runtime_error("allocating a verification KV page failed");
                    }
                }
            }
            if (start_pos + NT > qsa_stage_rows) host_publish();
        }
        if (NT == 2 && !qsa_gpu_off() && qsa_selfcheck()) {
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
            if constexpr (NT == 4) {
                const auto * spins = h_v_spins[2 * il];
                wait_moe += *std::max_element(spins, spins + NT);
                for (int32_t row = 1; row < NT; ++row) timed_out |= h_v_tmo[2 * il][row] != 0;
            } else {
                wait_moe += h_v_spins[2 * il][0];
            }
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
            if constexpr (NT == 4) {
                merge_topk(h_v_topk + 2 * G_TOPK_CHUNKS * 5, extra[0]);
                merge_topk(h_v_topk + 3 * G_TOPK_CHUNKS * 5, extra[1]);
            }
            capture.topk_filled = true;
        } else {
            // A caller that wants the whole distributions pays one more copy.
            q_compute.memcpy(h_io_stage, d_logits, 2 * static_cast<size_t>(VOCAB_SIZE) * sizeof(float)).wait_and_throw();
            if (capture.first_logits) std::memcpy(capture.first_logits, h_io_stage, static_cast<size_t>(VOCAB_SIZE) * sizeof(float));
            if (out_logits) std::memcpy(out_logits, h_io_stage + static_cast<size_t>(VOCAB_SIZE) * sizeof(float),
                                       static_cast<size_t>(VOCAB_SIZE) * sizeof(float));
        }
        if (capture.residuals) {
            constexpr size_t bytes = NT * static_cast<size_t>(HC_DIM) * sizeof(float);
            q_compute.memcpy(h_io_stage, d_res_hc, bytes).wait_and_throw();
            std::memcpy(capture.residuals, h_io_stage, bytes);
        }
        for (int32_t & pos : recr_conv_ring_pos) pos = (pos + NT) & gpu::SSM_CONV_RING_MASK;
        ++st.verify_steps;
        st.verify_host_ms += us(t1, t2) * 1e-3;
        st.verify_tail_ms += us(t2, t3) * 1e-3;
        st.verify_moe_host_ms += moe_us * 1e-3;
        st.verify_qsa_host_ms += qsa_us * 1e-3;
        st.verify_wait_moe_ms += wait_moe * 1.43e-3;
        st.verify_wait_qsa_ms += wait_qsa * 1.43e-3;

        // The graph is done, so no router can still reference the slot being rewritten.
        promo_submit();
        ghost_submit();
        st.verify_post_ms += us(t3, clk::now()) * 1e-3;
    }

    // ---------------- background submitter for expert swaps ----------------

    void promo_thread_loop() {
        std::vector<PromoJob> jobs;
        std::vector<PromoFlight> flying;
        const int32_t piece_kb = promo_piece_kb();
        const size_t promo_piece = piece_kb > 0 ? static_cast<size_t>(piece_kb) * 1024 : EXP_TOTAL_BYTES;
        const double promo_pause = piece_kb > 0 && promo_rate() > 0
            ? static_cast<double>(promo_piece) / promo_rate() : 0.0;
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
            for (size_t i = 0; i < flying.size();) {
                bool done = false, failed = false;
                try {
#ifdef QWEN4_ZE_COPY
                    if (expert_copies) done = expert_copies->complete(flying[i].buf);
                    else
#endif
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
                    if (failed) promo_broken.store(true, std::memory_order_relaxed);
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
            // A swap is copied in pieces of QWEN4_PROMO_PIECE_KB (0 = whole). Copied whole, a
            // 1.625 MiB transfer costs the kernels of the next step ~120 us whatever the engine,
            // the pacing or its timing. In pieces of at
            // most 32 KB the same bytes cost a few times less. QWEN4_PROMO_RATE_MBPS=<MB/s> adds a
            // pause after every piece while the queue is not behind.
            const size_t n_jobs = jobs.size();
            for (size_t ji = 0; ji < n_jobs; ++ji) {
                const PromoJob & j = jobs[ji];
                if (promo_broken.load(std::memory_order_relaxed)) {
                    report({j.slot, j.buf, j.batch, now_us(), {}}, true);
                    continue;
                }
                const double t0 = now_us();
                pack_expert_bytes(weights->layers[j.layer], j.exp, h_promo_ring[j.buf]);
                const double t1 = now_us();
                PromoFlight f{j.slot, j.buf, j.batch, t1, sycl::event()};
                bool failed = fault_inject() == Fault::CopyFail;   // QWEN4_FAULT_INJECT=copy_fail
                if (!failed) {
                    try {
#ifdef QWEN4_ZE_COPY
                        if (expert_copies) {
                            expert_copies->submit(j.buf, j.dst, h_promo_ring[j.buf], EXP_TOTAL_BYTES, promo_piece);
                        } else
#endif
                        for (size_t off = 0; off < EXP_TOTAL_BYTES; off += promo_piece) {
                            const size_t len = std::min(promo_piece, EXP_TOTAL_BYTES - off);
                            if (promo_pause <= 0.0) {
                                f.ev = q_promo->memcpy(j.dst + off, h_promo_ring[j.buf] + off, len);
                            } else {
                                const auto tp = std::chrono::steady_clock::now();
                                f.ev = q_promo->memcpy(j.dst + off, h_promo_ring[j.buf] + off, len);
                                // Not behind: leave the piece its share of time. Behind: catch up.
                                const bool behind = (n_jobs - ji) + promo_jobs_size() > 6;
                                const double left = promo_pause - std::chrono::duration<double, std::micro>(
                                    std::chrono::steady_clock::now() - tp).count();
                                if (!behind && left > 0.0) {
                                    std::this_thread::sleep_for(std::chrono::microseconds(static_cast<int64_t>(left)));
                                }
                            }
                        }
                    } catch (...) {
                        failed = true;
                        promo_broken.store(true, std::memory_order_relaxed);
                    }
                }
                failed_this_round = failed_this_round || failed;
                if (failed) report(f, true);
                else       flying.push_back(f);
                std::lock_guard<std::mutex> lk(promo_mu);
                promo_pack_us += t1 - t0;
                promo_queue_us += now_us() - t1;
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
#ifdef QWEN4_ZE_COPY
        if (!fast_disabled("ze_copy") && !std::getenv("QWEN4_PROMO_RATE_MBPS")) {
            try {
                auto copies = std::make_unique<gpu::ExpertCopyQueue>();
                if (copies->init(ctx, dev, PROMO_RING_ENTRIES)) expert_copies = std::move(copies);
            } catch (const std::exception & error) {
                std::fprintf(stderr, "Using SYCL for expert transfers (%s)\n", error.what());
            }
        }
#endif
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
#ifdef QWEN4_ZE_COPY
        expert_copies.reset();
#endif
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
    int32_t promo_piece_kb() const {
#ifdef QWEN4_ZE_COPY
        if (expert_copies) return env_int("QWEN4_PROMO_PIECE_KB", 16);
#endif
        return env_int("QWEN4_PROMO_PIECE_KB", 32);
    }
    static int32_t promo_rate() { return env_int("QWEN4_PROMO_RATE_MBPS", 0); }
    // A miss is promoted at its k-th occurrence (see promotion_choose).
    // With QWEN4_PROMO_K=0, k adapts to the swap traffic. A text whose experts do not fit the cache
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
        static const int32_t k = env_int("QWEN4_PROMO_K", 3);
        return k;
    }
    uint32_t promo_k() const {
        return promo_k_fixed() > 0 ? static_cast<uint32_t>(promo_k_fixed()) : promo_k_dyn;
    }
    // Called at the start of a graph step with its token rows; token_promos still counts the
    // swaps decided during the previous step.
    void adapt_promo_k(int32_t rows) {
        if (promo_k_fixed() > 0) return;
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

    void promo_submit(int32_t current_layer = N_LAYERS) {
        const bool finished = current_layer == N_LAYERS;
        auto ready = g_promo_jobs.begin();
        if (!finished) {
            ready = std::partition(ready, g_promo_jobs.end(), [current_layer](const PromoJob & job) {
                return job.previous_layer >= current_layer;
            });
            if (ready == g_promo_jobs.end()) return;
        }
        {
            std::lock_guard<std::mutex> lk(promo_mu);
            promo_total[promo_batch & 3] += g_promo_jobs.end() - ready;
            promo_jobs.insert(promo_jobs.end(), ready, g_promo_jobs.end());
            if (finished) {
                ++promo_batch;
                promo_total[promo_batch & 3] = 0;
                promo_donec[promo_batch & 3] = 0;
            }
        }
        if (ready == g_promo_jobs.end()) return;
        g_promo_jobs.erase(ready, g_promo_jobs.end());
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

    void graph_promotion(int32_t il, int32_t e) {
        int32_t r = -1;
        int32_t previous_layer = -1;
        const int32_t cand = promotion_choose(il, e, -1, r, &previous_layer);
        if (cand < 0) return;
        // No sync-path event owns this copy: the swap thread reports its completion.
        h_promo_slot[r] = -1;
        g_promo_jobs.push_back(PromoJob{cand, r, il, e, slots[cand].ptr, promo_batch, previous_layer});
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
#ifdef QWEN4_ZE_COPY
    std::unique_ptr<gpu::ExpertCopyQueue> expert_copies;
#endif
    bool promo_stop = false;
    std::vector<PromoJob> g_promo_jobs;
    uint64_t promo_batch = 0;
    int32_t token_promos = 0;
    static constexpr int32_t PROMO_QUOTA = PROMO_RING_ENTRIES / 2;
    static constexpr int32_t PROMO_AGE_TOKENS = 8;    // never evict an entry used this recently
    static constexpr int32_t PROMO_AGING_TOKENS = 96; // halve the hit counters this often

    // Prefill expert streaming: two alternating sets of PF_STREAM_GROUP pinned buffers packed
    // in parallel, and PF_DEV_STAGES device buffers for experts that are not promoted.
    static constexpr int PF_STREAM_GROUP = 8;
    static constexpr int PF_DEV_STAGES = 2 * PF_STREAM_GROUP;
    static_assert(PF_STREAM_GROUP <= gpu::MOE_XMX_PREP_EXPERTS);
    std::array<uint8_t *, 2 * PF_STREAM_GROUP> h_prefill_exp{};
    std::array<uint8_t *, PF_DEV_STAGES> d_stage_exp{};
    sycl::half * d_moe_xmx_a = nullptr;
    sycl::half * d_moe_xmx_b = nullptr;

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
    static constexpr size_t recurrent_size = static_cast<size_t>(SSM_DT_RANK) * SSM_D_STATE * SSM_D_STATE;
    static constexpr size_t recurrent_total = recurrent_size * N_RECR_LAYERS;
    static constexpr size_t ple_history_size = PLE_CONV_HIST * HC_DIM;
    static constexpr size_t index_tail_size = (IDX_KPOOL - 1) * IDX_DIM;
    float * d_later_ssm = nullptr;
    float * d_later_ple_hist = nullptr;
    float * d_middle_tail = nullptr;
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

    // Long batches can borrow the Q6 output head up to the final projection.
    // The permanent workspace handles short prompts and every captured graph.
    static constexpr int32_t SHORT_BATCH = 512;
    uint8_t * short_workspace = nullptr;
    uint8_t * bulk_workspace = nullptr;
    int32_t bulk_score_chunk = 0;
    size_t dirty_head_bytes = 0;
    bool report_split = false;

    // Union scratch views inside Pool 2 or the temporarily idle output tensor.
    uint8_t * d_union_base = nullptr;
    size_t d_union_bytes = 0;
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
    // Keep the full expert budget on shorter inputs unless a block cache is requested.
    static int32_t qsa_hc_blocks_for(int32_t context) {
        const int32_t n = env_int("QWEN4_QSA_HCACHE_BLOCKS", 0);
        return (n < 4 * gpu::QSA_HCACHE_WAYS || n > context / IDX_KPOOL || (n & (n - 1))) ? 0 : n;
    }
    // Adds the block cache of layer qi to a KV source and returns it.
    gpu::QsaKvSource with_hcache(gpu::QsaKvSource kv, int32_t qi) const {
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
    static constexpr int PF_ATTN_SPLITS = 16;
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
    uint8_t * d_gpu_slot_mask    = nullptr;
    float *   d_cpu_moe_out      = nullptr;
    int32_t * d_tok_list         = nullptr;
    int32_t * d_slot_list        = nullptr;
    float *   d_tok_exp          = nullptr;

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
            for (auto *& p : h_qsa_k_pages[qi]) free_host(p);
            for (auto *& p : h_qsa_v_pages[qi]) free_host(p);
            h_qsa_k_pages[qi].clear();
            h_qsa_v_pages[qi].clear();
        }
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
        free_host(h_io_stage);
        free_mtp_buffers();
        // The arena chunks go last: every host pointer above was carved out of them.
        for (auto & c : host_arena.chunks) sycl::free(c.first, ctx);
        host_arena.chunks.clear();
        host_arena.off = 0;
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

    int32_t promotion_choose(int32_t il, int32_t e, int32_t exclude_layer, int32_t & ring_idx,
                             int32_t * previous_layer = nullptr) {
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
        if (previous_layer) *previous_layer = sm.layer;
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
                    ++miss_freq[il][e];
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

    // Measure with base == nullptr. Use the same layout for sizing and binding:
    // HC, PLE, GDN, QSA and MoE run sequentially, but embeddings and mixed
    // activations remain live across those stages, including draft prefill.
    size_t batch_workspace(uint8_t * base, int32_t B, int32_t score_chunk, int32_t decode_rows) {
        // Compute union workspace size across {Prefill HC, PLE, DeltaNet, QSA, MoE}
        auto push_u = [&](size_t & u, size_t bytes) -> size_t {
            u = align_up(u, 64);
            size_t r = u;
            u += bytes;
            return r;
        };

        size_t u_hc = 0;
        const size_t u_pf_hc_xn        = push_u(u_hc, static_cast<size_t>(B) * HC_DIM * sizeof(float));
        const size_t u_pf_hc_xn_q8     = push_u(u_hc, static_cast<size_t>(B) * (HC_DIM / 32) * sizeof(gpu::BlockQ8_1));
        const size_t u_pf_hc_lo_inj    = push_u(u_hc, static_cast<size_t>(B) * HC_DOWN_INJ_ROWS * sizeof(float));
        const size_t u_pf_hc_lo_silu   = push_u(u_hc, static_cast<size_t>(B) * HC_LOW_RANK * sizeof(float));
        const size_t u_pf_hc_lo_silu_q8 = push_u(u_hc, static_cast<size_t>(B) * (HC_LOW_RANK / 32) * sizeof(gpu::BlockQ8_1));
        const size_t u_pf_hc_gate      = push_u(u_hc, static_cast<size_t>(B) * HC_DIM * sizeof(float));

        size_t u_ple = 0;
        const size_t ple_rows       = static_cast<size_t>(std::max<int32_t>(decode_rows, std::min<int32_t>(B, PLE_PF_CHUNK)));
        const size_t u_ple_key      = push_u(u_ple, ple_rows * HC_DIM * sizeof(float));
        const size_t u_ple_val      = push_u(u_ple, ple_rows * D_MODEL * sizeof(float));
        const size_t u_ple_gated    = push_u(u_ple, ple_rows * HC_DIM * sizeof(float));
        const size_t u_ple_normed   = push_u(u_ple, ple_rows * HC_DIM * sizeof(float));
        const size_t u_ple_conv_out = push_u(u_ple, ple_rows * HC_DIM * sizeof(float));
        const size_t u_pf_ple_emb   = push_u(u_ple, ple_rows * PLE_EMB_DIM * sizeof(float));
        const size_t u_pf_ple_query = push_u(u_ple, ple_rows * HC_DIM * sizeof(float));

        size_t u_gdn = 0;
        const size_t gdn_rows       = static_cast<size_t>(std::max<int32_t>(decode_rows, std::min<int32_t>(B, GDN_PF_CHUNK)));
        const size_t u_gdn_qkvz     = push_u(u_gdn, static_cast<size_t>(B) * SSM_QKV_GATE_ROWS * sizeof(float));
        const size_t u_gdn_ba       = push_u(u_gdn, static_cast<size_t>(B) * 2 * SSM_DT_RANK * sizeof(float));
        const size_t u_gdn_attn_q8  = push_u(u_gdn, static_cast<size_t>(B) * (SSM_VAL_DIM / 32) * sizeof(gpu::BlockQ8_1));
        const size_t u_gdn_attn_out = push_u(u_gdn, gdn_rows * SSM_VAL_DIM * sizeof(float));
        const size_t u_gdn_conv_out = push_u(u_gdn, gdn_rows * SSM_CONV_DIM * sizeof(float));

        size_t u_qsa = 0;
        constexpr int32_t QSA_QKV_TOTAL = N_Q_HEADS * HEAD_DIM * 2 + 2 * N_KV_HEADS * HEAD_DIM;
        const size_t u_qsa_q        = push_u(u_qsa, static_cast<size_t>(B) * N_Q_HEADS * HEAD_DIM * sizeof(float));
        const size_t u_qsa_gate     = push_u(u_qsa, static_cast<size_t>(B) * N_Q_HEADS * HEAD_DIM * sizeof(float));
        const size_t u_idx_q        = push_u(u_qsa, static_cast<size_t>(B) * IDX_HEADS * IDX_DIM * sizeof(float));
        const size_t u_idx_k_raw    = push_u(u_qsa, static_cast<size_t>(B) * IDX_DIM * sizeof(float));
        const size_t u_idx_qk_raw   = push_u(u_qsa, static_cast<size_t>(IDX_HEADS + 1) * IDX_DIM * sizeof(float));
        const size_t qsa_d2h_bytes  = 2 * static_cast<size_t>(N_Q_HEADS) * HEAD_DIM * sizeof(float)
                                    + 2 * static_cast<size_t>(N_KV_HEADS) * HEAD_DIM * sizeof(uint16_t);
        const size_t u_qsa_d2h_pkg  = push_u(u_qsa, qsa_d2h_bytes);
        const size_t u_qsa_k_scratch = push_u(u_qsa, static_cast<size_t>(B) * N_KV_HEADS * HEAD_DIM * sizeof(uint16_t));
        const size_t u_qsa_v_scratch = push_u(u_qsa, static_cast<size_t>(B) * N_KV_HEADS * HEAD_DIM * sizeof(uint16_t));
        // qsa_qkv_raw is unpacked into q/gate/k_scratch/v_scratch before scoring, attention, or merge begin;
        // reserve decode_rows non-overlapping at the front so decode/verify graphs never share bytes with it.
        size_t u_qsa_p1 = u_qsa, u_qsa_p2 = u_qsa;
        const size_t u_qsa_qkv_raw  = push_u(u_qsa_p1, static_cast<size_t>(B) * QSA_QKV_TOTAL * sizeof(float));
        (void)push_u(u_qsa_p2, static_cast<size_t>(decode_rows) * QSA_QKV_TOTAL * sizeof(float));
        const size_t u_idx_scores   = push_u(u_qsa_p2, static_cast<size_t>(score_chunk) * max_blocks * sizeof(float));
        const size_t u_qsa_kqv_out  = push_u(u_qsa_p2, static_cast<size_t>(B) * N_Q_HEADS * HEAD_DIM * sizeof(float));
        const size_t u_qsa_kqv_q8   = push_u(u_qsa_p2, static_cast<size_t>(B) * (N_Q_HEADS * HEAD_DIM / 32) * sizeof(gpu::BlockQ8_1));
        const size_t verify_qsa_bytes = u_qsa_p2;
        constexpr size_t PF_ROWS = static_cast<size_t>(N_KV_HEADS) * PF_ATTN_SPLITS * GQA_GROUP;
        const size_t u_pf_sel_pos   = push_u(u_qsa_p2, static_cast<size_t>(score_chunk) * gpu::QSA_SEL_MAX * sizeof(int32_t));
        const size_t u_pf_sel_blk   = push_u(u_qsa_p2, static_cast<size_t>(score_chunk) * IDX_TOP_BLOCKS * sizeof(int32_t));
        const size_t u_pf_sel_n     = push_u(u_qsa_p2, static_cast<size_t>(score_chunk) * sizeof(int32_t));
        const size_t u_pf_part_o    = push_u(u_qsa_p2, static_cast<size_t>(score_chunk) * PF_ROWS * HEAD_DIM * sizeof(float));
        const size_t u_pf_part_ml   = push_u(u_qsa_p2, static_cast<size_t>(score_chunk) * PF_ROWS * 2 * sizeof(float));
        u_qsa = std::max(u_qsa_p1, u_qsa_p2);

        size_t u_moe = 0;
        const int32_t max_bucket_tiles = std::max<int32_t>(
            1024, (B * N_EXPERTS_USED + gpu::MOE_PREFILL_TM - 1) / gpu::MOE_PREFILL_TM + N_EXPERTS);
        const size_t u_moe_logits   = push_u(u_moe, static_cast<size_t>(B) * (N_EXPERTS + 1) * sizeof(float));
        const size_t u_top_idx      = push_u(u_moe, static_cast<size_t>(B) * N_EXPERTS_USED * sizeof(int32_t));
        const size_t u_top_w        = push_u(u_moe, static_cast<size_t>(B) * N_EXPERTS_USED * sizeof(float));
        const size_t u_ctrl_pkg     = push_u(u_moe, decode_rows * (gpu::CTRL_PKG_HDR_BYTES + D_MODEL * sizeof(float)));
        const size_t u_hit_plan     = push_u(u_moe, decode_rows * sizeof(gpu::DeviceHitPlan));
        const size_t u_sh_glogit    = push_u(u_moe, static_cast<size_t>(B) * sizeof(float));
        const size_t u_sh_gate      = push_u(u_moe, static_cast<size_t>(decode_rows) * D_FF_SHEXP * sizeof(float));
        const size_t u_sh_up        = push_u(u_moe, static_cast<size_t>(decode_rows) * D_FF_SHEXP * sizeof(float));
        const size_t u_sh_out       = push_u(u_moe, static_cast<size_t>(decode_rows) * D_MODEL * sizeof(float));
        const size_t u_hit_hid      = push_u(u_moe, static_cast<size_t>(N_EXPERTS_USED) * D_FF_EXP * sizeof(float));
        const size_t u_sh_hid_q8    = push_u(u_moe, static_cast<size_t>(decode_rows) * (D_FF_SHEXP / 32) * sizeof(gpu::BlockQ8_1));
        const size_t u_hit_hid_q8   = push_u(u_moe, static_cast<size_t>(decode_rows) * N_EXPERTS_USED * (D_FF_EXP / 32) * sizeof(gpu::BlockQ8_1));
        const size_t u_cpu_out      = push_u(u_moe, static_cast<size_t>(decode_rows) * D_MODEL * sizeof(float));
        const size_t verify_moe_bytes = u_moe;
        const size_t u_moe_hid_q8   = push_u(u_moe, static_cast<size_t>(B) * N_EXPERTS_USED * (D_FF_EXP / 32) * sizeof(gpu::BlockQ8_1));
        const size_t u_bucket_tiles = push_u(u_moe, static_cast<size_t>(max_bucket_tiles) * sizeof(gpu::PrefillBucketTile));
        const size_t u_gpu_slot_msk = push_u(u_moe, static_cast<size_t>(B) * sizeof(uint8_t));
        const size_t u_tok_list     = push_u(u_moe, static_cast<size_t>(B) * N_EXPERTS_USED * sizeof(int32_t));
        const size_t u_slot_list    = push_u(u_moe, static_cast<size_t>(B) * N_EXPERTS_USED * sizeof(int32_t));
        std::array<size_t, PF_DEV_STAGES> u_stage_exp{};
        for (auto & o : u_stage_exp) o = push_u(u_moe, EXP_TOTAL_BYTES);
        const size_t u_pf_cpu_out = u_stage_exp[0];
        u_moe = std::max(u_moe, u_pf_cpu_out + static_cast<size_t>(B) * D_MODEL * sizeof(float));
        const bool pack_moe_xmx = moe_xmx_prepare_enabled() && opts.vram_cache_mb > 0 && B >= gpu::XMX_PREFILL_MIN_ROWS;
        size_t u_moe_xmx_a = 0, u_moe_xmx_b = 0;
        if (pack_moe_xmx) {
            u_moe_xmx_a = push_u(u_moe, gpu::MOE_XMX_PREP_TILES * gpu::MOE_XMX_A_HALVES * sizeof(sycl::half));
            u_moe_xmx_b = push_u(u_moe, PF_STREAM_GROUP * gpu::MOE_XMX_B_HALVES * sizeof(sycl::half));
        }
        // Prefill shared-expert temporaries complete on q_compute into d_block_out before d_tok_exp is written;
        // d_pf_cpu_moe_out (16 MiB at B=2048) is uploaded on in-order q_compute after all d_stage_exp (26 MiB) kernels finish.
        size_t u_moe_p1 = u_moe, u_moe_p2 = u_moe;
        const size_t u_pf_sh_gate   = push_u(u_moe_p1, static_cast<size_t>(B) * D_FF_SHEXP * sizeof(float));
        const size_t u_pf_sh_up     = push_u(u_moe_p1, static_cast<size_t>(B) * D_FF_SHEXP * sizeof(float));
        const size_t u_pf_sh_out    = push_u(u_moe_p1, static_cast<size_t>(B) * D_MODEL * sizeof(float));
        const size_t u_pf_sh_hid_q8 = push_u(u_moe_p1, static_cast<size_t>(B) * (D_FF_SHEXP / 32) * sizeof(gpu::BlockQ8_1));
        const size_t u_tok_exp      = push_u(u_moe_p2, static_cast<size_t>(B) * N_EXPERTS_USED * D_MODEL * sizeof(float));
        u_moe = std::max(u_moe_p1, u_moe_p2);

        size_t verify_bytes = std::max({u_ple, u_gdn, verify_qsa_bytes, verify_moe_bytes});
        const size_t later_ssm = decode_rows == 4 ? push_u(verify_bytes, 2 * recurrent_total * sizeof(float)) : 0;
        const size_t later_ple = decode_rows == 4 ? push_u(verify_bytes, 2 * ple_history_size * sizeof(float)) : 0;
        const size_t middle_tail = decode_rows == 4 ? push_u(verify_bytes, N_QSA_LAYERS * index_tail_size * sizeof(float)) : 0;
        const size_t union_bytes = std::max({u_hc, u_ple, u_gdn, u_qsa, u_moe, verify_bytes});
        size_t bytes = union_bytes;
        const size_t one_matrix = static_cast<size_t>(B) * D_MODEL * sizeof(float);
        const size_t emb = push_u(bytes, one_matrix);
        const size_t mixed = push_u(bytes, one_matrix);
        if (!base) return bytes;
        idx_score_chunk = score_chunk;
        d_emb = reinterpret_cast<float *>(base + emb);
        d_hc_mixed = reinterpret_cast<float *>(base + mixed);
        d_union_base     = base;
        d_union_bytes    = union_bytes;

        auto uf = [&](size_t uo) -> float *    { return reinterpret_cast<float *>(d_union_base + uo); };
        if (decode_rows == 4) {
            d_later_ssm = uf(later_ssm);
            d_later_ple_hist = uf(later_ple);
            d_middle_tail = uf(middle_tail);
        }
        auto ui = [&](size_t uo) -> int32_t *  { return reinterpret_cast<int32_t *>(d_union_base + uo); };
        auto uu = [&](size_t uo) -> uint16_t * { return reinterpret_cast<uint16_t *>(d_union_base + uo); };

        for (int b = 0; b < PF_DEV_STAGES; ++b) d_stage_exp[b] = d_union_base + u_stage_exp[b];

        d_pf_hc_xn         = uf(u_pf_hc_xn);
        d_pf_hc_xn_q8      = reinterpret_cast<gpu::BlockQ8_1 *>(d_union_base + u_pf_hc_xn_q8);
        d_pf_hc_lo_inject  = uf(u_pf_hc_lo_inj);
        d_pf_hc_lo_silu    = uf(u_pf_hc_lo_silu);
        d_pf_hc_lo_silu_q8 = reinterpret_cast<gpu::BlockQ8_1 *>(d_union_base + u_pf_hc_lo_silu_q8);
        d_pf_hc_gate       = uf(u_pf_hc_gate);

        d_ple_key      = uf(u_ple_key);
        d_ple_val      = uf(u_ple_val);
        d_ple_gated    = uf(u_ple_gated);
        d_ple_normed   = uf(u_ple_normed);
        d_ple_conv_out = uf(u_ple_conv_out);
        d_pf_ple_emb   = uf(u_pf_ple_emb);
        d_pf_ple_query = uf(u_pf_ple_query);

        d_gdn_qkvz     = uf(u_gdn_qkvz);
        d_gdn_ba       = uf(u_gdn_ba);
        d_gdn_conv_out = uf(u_gdn_conv_out);
        d_gdn_attn_out = uf(u_gdn_attn_out);
        d_gdn_attn_q8  = reinterpret_cast<gpu::BlockQ8_1 *>(d_union_base + u_gdn_attn_q8);

        d_qsa_q        = uf(u_qsa_q);
        d_qsa_gate     = uf(u_qsa_gate);
        d_qsa_qkv_raw  = uf(u_qsa_qkv_raw);
        d_idx_q        = uf(u_idx_q);
        d_idx_k_raw    = uf(u_idx_k_raw);
        d_idx_qk_raw   = uf(u_idx_qk_raw);
        d_idx_scores   = uf(u_idx_scores);
        d_qsa_kqv_out  = uf(u_qsa_kqv_out);
        d_qsa_kqv_q8   = reinterpret_cast<gpu::BlockQ8_1 *>(d_union_base + u_qsa_kqv_q8);
        d_qsa_d2h_pkg  = d_union_base + u_qsa_d2h_pkg;
        d_qsa_k_scratch = uu(u_qsa_k_scratch);
        d_qsa_v_scratch = uu(u_qsa_v_scratch);
        d_pf_sel_pos    = ui(u_pf_sel_pos);
        d_pf_sel_blocks = ui(u_pf_sel_blk);
        d_pf_sel_n      = ui(u_pf_sel_n);
        d_pf_part_o     = uf(u_pf_part_o);
        d_pf_part_ml    = uf(u_pf_part_ml);

        d_moe_logits       = uf(u_moe_logits);
        d_top_idx          = ui(u_top_idx);
        d_top_w            = uf(u_top_w);
        d_moe_ctrl_pkg     = d_union_base + u_ctrl_pkg;
        d_hit_plan         = reinterpret_cast<gpu::DeviceHitPlan *>(d_union_base + u_hit_plan);
        d_shexp_gate_logit = uf(u_sh_glogit);
        d_shexp_gate       = uf(u_sh_gate);
        d_shexp_up         = uf(u_sh_up);
        d_shexp_out        = uf(u_sh_out);
        d_hit_hidden       = uf(u_hit_hid);
        d_shexp_hidden_q8  = reinterpret_cast<gpu::BlockQ8_1 *>(d_union_base + u_sh_hid_q8);
        d_hit_hidden_q8    = reinterpret_cast<gpu::BlockQ8_1 *>(d_union_base + u_hit_hid_q8);
        d_moe_hid_q8       = reinterpret_cast<gpu::BlockQ8_1 *>(d_union_base + u_moe_hid_q8);
        d_bucket_tiles     = reinterpret_cast<gpu::PrefillBucketTile *>(d_union_base + u_bucket_tiles);
        d_gpu_slot_mask    = d_union_base + u_gpu_slot_msk;
        d_cpu_moe_out      = uf(u_cpu_out);
        d_tok_list         = ui(u_tok_list);
        d_slot_list        = ui(u_slot_list);
        d_tok_exp          = uf(u_tok_exp);
        d_pf_shexp_gate    = uf(u_pf_sh_gate);
        d_pf_shexp_up      = uf(u_pf_sh_up);
        d_pf_shexp_out     = uf(u_pf_sh_out);
        d_pf_shexp_hidden_q8 = reinterpret_cast<gpu::BlockQ8_1 *>(d_union_base + u_pf_sh_hid_q8);
        d_pf_cpu_moe_out   = uf(u_pf_cpu_out);
        d_moe_xmx_a = pack_moe_xmx ? reinterpret_cast<sycl::half *>(d_union_base + u_moe_xmx_a) : nullptr;
        d_moe_xmx_b = pack_moe_xmx ? reinterpret_cast<sycl::half *>(d_union_base + u_moe_xmx_b) : nullptr;
        return bytes;
    }

    void bind_short_workspace() {
        batch_workspace(short_workspace, SHORT_BATCH, 32, decode_scratch_rows);
    }

    void restore_output_head() {
        if (!dirty_head_bytes) return;
        // The entire output matrix is Q6_K. Recreate just the overwritten
        // padded blocks from the mapped model with the loader's packer.
        const auto start = std::chrono::steady_clock::now();
        q_compute.wait_and_throw();
        constexpr size_t stride = 212;
        const size_t blocks = (dirty_head_bytes + stride - 1) / stride;
        const size_t capacity = h_io_bytes / stride;
        for (size_t first = 0; first < blocks; first += capacity) {
            const size_t count = std::min(capacity, blocks - first);
            gpu::pack_q6_k_padded(weights->output.data + first * sizeof(BlockQ6_K), h_io_stage, count);
            q_compute.memcpy(bulk_workspace + first * stride, h_io_stage, count * stride).wait_and_throw();
        }
        dirty_head_bytes = 0;
        const double ms = std::chrono::duration<double, std::milli>(
            std::chrono::steady_clock::now() - start).count();
        if (report_split) std::fprintf(stderr, "PREFILL: restored %zu output bytes in %.2f ms\n", blocks * stride, ms);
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
        if (w.mtp && B >= 4 && !opts.bridge && !opts.profile && !opts.trace && opts.routing_replay_path.empty() &&
            opts.routing_dump_path.empty() && mtp_use_graph() && !std::getenv("QWEN4_NO_VERIFY_GRAPH") &&
            !std::getenv("QWEN4_NO_MTP_GPU") && !std::getenv("QWEN4_MTP_SELFCHECK") && !qsa_selfcheck() &&
            qsa_sel_gpu() && !qsa_gpu_off() && use_packed_gdn(true) && use_packed_output(true) &&
            !xmx_output_enabled() && !fast_disabled("hc") && !fast_disabled("hcwait") &&
            !fast_disabled("hccomb2") && !fast_disabled("gdn2") && !fast_disabled("qsaprep2")) {
            // A zero threshold forces wide verification. Only enable it for an
            // explicit integer so an empty or malformed setting stays opt-in.
            if (const char * value = std::getenv("QWEN4_MTP_ADAPT_MARGIN")) {
                const char * end = value + std::strlen(value);
                int32_t margin = -1;
                const auto parsed = std::from_chars(value, end, margin);
                if (parsed.ec == std::errc{} && parsed.ptr == end && margin >= 0) draft_margin = margin;
            }
        }
        const int32_t decode_rows = draft_margin >= 0 ? 4 : (w.mtp ? 2 : 1);
        const int32_t C = std::max(1, opts.max_ctx);
        max_blocks = (C + IDX_KPOOL - 1) / IDX_KPOOL;
        idx_score_chunk = std::min(B, std::clamp(env_int("QWEN4_QSA_CHUNK", 32), 32, 256));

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

            auto place = [&](const TensorRef & tr) -> uint8_t * {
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
            d_output         = place(w.output);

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
                    dl.ssm_out        = place(lw.ssm_out);
                } else {
                    dl.attn_q         = place(lw.attn_q);
                    dl.attn_k         = place(lw.attn_k);
                    dl.attn_v         = place(lw.attn_v);
                    dl.attn_q_norm    = place_f(lw.attn_q_norm);
                    dl.attn_k_norm    = place_f(lw.attn_k_norm);
                    dl.attn_output    = place(lw.attn_output);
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
                if (dl.attn_k != dl.attn_q + gpu::gpu_dense_tensor_bytes(lw.attn_q) ||
                    dl.attn_v != dl.attn_k + gpu::gpu_dense_tensor_bytes(lw.attn_k)) {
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
        }
        for (auto & offset : off_recr_ssm) offset = alloc2(recurrent_size * sizeof(float));
        std::array<size_t, N_QSA_LAYERS> off_qsa_tail{}, off_qsa_pk{};
        for (int i = 0; i < N_QSA_LAYERS; ++i) {
            off_qsa_tail[i] = alloc2(static_cast<size_t>(IDX_KPOOL - 1) * IDX_DIM * sizeof(float));
            off_qsa_pk[i]   = alloc2(static_cast<size_t>(max_blocks) * IDX_DIM * sizeof(uint16_t));
        }
        // The KV stage and the per-layer step buffer must survive the MoE/GDN scratch of the
        // layers in between, so they live outside the aliased union.
        // The VRAM K/V window of the GPU attention: min(max_ctx, --qsa-ctx). Rows beyond
        // qsa_kv_slots live in lazy 4 MiB pinned host pages so sparse decode/verify scales to 256K.
        const size_t qsa_kv_slots   = static_cast<size_t>(
            std::min(C, std::clamp(opts.qsa_ctx, 1, QSA_GPU_STAGE_MAX)));
        qsa_max_pages  = (C + KV_PAGE_TOKENS - 1) / KV_PAGE_TOKENS;
        const size_t off_qsa_kv_stage = alloc2(
            static_cast<size_t>(N_QSA_LAYERS) * 2 * qsa_kv_slots * N_KV_HEADS * HEAD_DIM * sizeof(uint16_t));
        const size_t off_qsa_kv_step = alloc2(
            static_cast<size_t>(N_QSA_LAYERS) * 2 * N_KV_HEADS * HEAD_DIM * sizeof(uint16_t));
        const size_t off_qsa_page_tbl = alloc2(
            static_cast<size_t>(N_QSA_LAYERS) * 2 * qsa_max_pages * sizeof(uint16_t *));
        // Rows beyond the stage are read over PCIe. A per-layer cache of 1024 selected blocks
        // (8 MiB) keeps the blocks that consecutive steps select again in VRAM.
        qsa_hc_blocks = static_cast<size_t>(C) > qsa_kv_slots ? qsa_hc_blocks_for(C) : 0;
        const size_t hc_bytes = static_cast<size_t>(qsa_hc_blocks) * IDX_KPOOL * N_KV_HEADS * HEAD_DIM * sizeof(uint16_t);
        const size_t off_qsa_hc = alloc2(static_cast<size_t>(N_QSA_LAYERS) * (2 * hc_bytes + 2 * qsa_hc_blocks * sizeof(int32_t)));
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
        // The MTP draft can consume both verifier rows directly, including when
        // an embedding caller supplies two host residuals and a batch size of one.
        const int residual_rows = w.mtp ? std::max(B, 2) : B;
        // Dedicated decode_rows scratch keeps decode/verify command graphs free of union aliasing;
        // batch-sized prefill HC/PLE/stage temporaries share d_union_base below.
        const size_t off_hc_xn        = alloc2(static_cast<size_t>(decode_rows) * HC_DIM * sizeof(float));
        const size_t off_hc_xn_q8     = alloc2(static_cast<size_t>(decode_rows) * (HC_DIM / 32) * sizeof(gpu::BlockQ8_1));
        const size_t off_hc_lo_inj    = alloc2(static_cast<size_t>(decode_rows) * HC_DOWN_INJ_ROWS * sizeof(float));
        const size_t off_hc_lo_silu   = alloc2(static_cast<size_t>(decode_rows) * HC_LOW_RANK * sizeof(float));
        const size_t off_hc_lo_silu_q8 = alloc2(static_cast<size_t>(decode_rows) * (HC_LOW_RANK / 32) * sizeof(gpu::BlockQ8_1));
        const size_t off_hc_gate      = alloc2(static_cast<size_t>(decode_rows) * HC_DIM * sizeof(float));
        const size_t off_hc_mixed_q8  = alloc2(static_cast<size_t>(B) * (D_MODEL / 32) * sizeof(gpu::BlockQ8_1));
        const size_t off_slot_ptrs    = alloc2(static_cast<size_t>(N_LAYERS) * N_EXPERTS * sizeof(uint8_t *));
        const size_t off_hc_inject    = alloc2(static_cast<size_t>(B) * HC_MULT * sizeof(float));
        const size_t off_block_out    = alloc2(static_cast<size_t>(B) * D_MODEL * sizeof(float));
        const size_t off_ple_emb      = alloc2(static_cast<size_t>(decode_rows) * PLE_EMB_DIM * sizeof(float));
        const size_t off_logits       = alloc2(static_cast<size_t>(decode_rows) * VOCAB_SIZE * sizeof(float));

        // Adapt B-22's PR #1 output-head reuse to large batches only. Keep
        // the decode graph addresses stable, including across short follow-ups.
        // T=4 rollback scratch is irrelevant during the non-verifying bulk pass.
        bulk_score_chunk = idx_score_chunk;
        report_split = env_int("QWEN4_SPLIT_REPORT", 0) != 0;
        if (B > SHORT_BATCH && w.output.type == GGMLType::Q6_K && env_int("QWEN4_SPLIT_PREFILL", 0)) {
            const size_t need = batch_workspace(nullptr, B, bulk_score_chunk, 1);
            const size_t head = gpu::gpu_dense_tensor_bytes(w.output);
            if (need <= head) bulk_workspace = d_dense + (d_output - d_dense);
            else std::fprintf(stderr, "PREFILL: batch workspace exceeds the output head, using dedicated storage\n");
            if (report_split) std::fprintf(stderr, "PREFILL: batch=%d scratch=%zu head=%zu split=%d\n",
                                           B, need, head, int(bulk_workspace != nullptr));
        }
        const int32_t small = bulk_workspace ? SHORT_BATCH : B;
        const size_t regular = batch_workspace(nullptr, small, bulk_workspace ? 32 : idx_score_chunk, decode_rows);
        // Wide residuals use the space occupied by the short workspace.
        // In the other direction the first 512 residuals never alias it.
        const size_t row_bytes = static_cast<size_t>(HC_DIM) * sizeof(float);
        const size_t short_rows = bulk_workspace ? SHORT_BATCH : residual_rows;
        const size_t off_res_hc = alloc2(std::max(residual_rows * row_bytes, short_rows * row_bytes + regular));
        const size_t off_union = off_res_hc + short_rows * row_bytes;
        size_t off_first_ple = 0;
        std::array<size_t, N_RECR_LAYERS> off_first_ssm{};
        if (w.mtp) {
            off_first_ple = alloc2(static_cast<size_t>(PLE_CONV_HIST) * HC_DIM * sizeof(float));
            for (auto & off : off_first_ssm) {
                off = alloc2(static_cast<size_t>(SSM_DT_RANK) * SSM_D_STATE * SSM_D_STATE * sizeof(float));
            }
        }
        state_scratch_bytes      = align_up(off2, 64);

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
                uint8_t * base = d_state_scratch + off_qsa_hc + static_cast<size_t>(i) * (2 * hc_bytes + 2 * qsa_hc_blocks * sizeof(int32_t));
                d_qsa_hc_k[i] = reinterpret_cast<uint16_t *>(base);
                d_qsa_hc_v[i] = reinterpret_cast<uint16_t *>(base + hc_bytes);
                d_qsa_hc_tags[i] = reinterpret_cast<int32_t *>(base + 2 * hc_bytes);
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

        d_res_hc         = p2f(off_res_hc);
        d_hc_xn          = p2f(off_hc_xn);
        d_hc_xn_q8       = reinterpret_cast<gpu::BlockQ8_1 *>(d_state_scratch + off_hc_xn_q8);
        d_hc_lo_inject   = p2f(off_hc_lo_inj);
        d_hc_lo_silu     = p2f(off_hc_lo_silu);
        d_hc_lo_silu_q8  = reinterpret_cast<gpu::BlockQ8_1 *>(d_state_scratch + off_hc_lo_silu_q8);
        d_hc_gate        = p2f(off_hc_gate);
        d_hc_mixed_q8    = reinterpret_cast<gpu::BlockQ8_1 *>(d_state_scratch + off_hc_mixed_q8);
        d_slot_ptrs      = reinterpret_cast<uint8_t **>(d_state_scratch + off_slot_ptrs);
        d_hc_inject      = p2f(off_hc_inject);
        d_block_out      = p2f(off_block_out);
        d_ple_emb        = p2f(off_ple_emb);
        d_logits         = p2f(off_logits);
        short_workspace = d_state_scratch + off_union;
        batch_workspace(short_workspace, small, bulk_workspace ? 32 : idx_score_chunk, decode_rows);

        // Pool 3: Strata MoE expert cache (split across up to 3 chunks <= 4 GiB each)
        std::memset(slot_of, -1, sizeof(slot_of));
        layer_cached_cnt.fill(0);
        std::memset(miss_freq, 0, sizeof(miss_freq));
        size_t cache_total_bytes = 0;
        mtp_preload = w.mtp && env_int("QWEN4_MTP_PRELOAD", 0) != 0 &&
                      std::getenv("QWEN4_NO_MTP_GPU") == nullptr;
        if (opts.vram_cache_mb > 0 || mtp_preload) {
            const size_t global_mem = dev.get_info<sycl::info::device::global_mem_size>();
            // The reserve covers the driver, the framebuffers and the swap traffic. The QSA
            // K/V window of this build is part of the state and is already counted in
            // used_so_far; reserving 650 MB on top of it took 3 expert slots away from the
            // cache (2754 -> 2751 at --qsa-ctx 8192), so the reserve is reduced by the window
            // beyond the 42 MB the dense stage always needed.
            const size_t extra_rows = std::max(0, qsa_stage_rows - QSA_GPU_DENSE_MAX);
            const size_t extra_mib = extra_rows * QSA_KV_ROW * 2 * N_QSA_LAYERS * sizeof(uint16_t) >> 20;
            // Leave room for the draft, command graphs and the display at larger windows.
            const size_t reserve = (650 - std::min<size_t>(extra_mib, 440)) << 20;
            const size_t max_safe = global_mem - std::min(reserve, global_mem);
            const size_t used_so_far = dense_bytes + state_scratch_bytes;
            const size_t avail_for_cache = (max_safe > used_so_far) ? (max_safe - used_so_far) : 0;
            size_t req_cache = std::min(opts.vram_cache_mb << 20, avail_for_cache);
            if (mtp_preload) {
                constexpr size_t draft_bytes = N_EXPERTS * gpu::mtp::MTP_EXPERT_BYTES;
                if (req_cache < draft_bytes) {
                    err = "QWEN4_MTP_PRELOAD needs 528 MiB within the GPU expert cache budget";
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
            // Rows after the checkpoint will be rewritten. Drop every cached host block.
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

    template <GGMLType Down = GGMLType::Q8_0, GGMLType Up = GGMLType::Q6_K>
    void hc_mix_gpu(
            const float * d_res_in,
            const float * w_norm,
            const uint8_t * w_down_inject,
            const uint8_t * w_up,
            bool has_inject,
            float * d_mixed_out,
            float * d_inject_out,
            int32_t n_tokens,
            bool verify_pair = false) {
        const bool use_pf = n_tokens > decode_scratch_rows;
        float * xn = use_pf ? d_pf_hc_xn : d_hc_xn;
        auto * xn_q8 = use_pf ? d_pf_hc_xn_q8 : d_hc_xn_q8;
        float * lo_inj = use_pf ? d_pf_hc_lo_inject : d_hc_lo_inject;
        float * lo_silu = use_pf ? d_pf_hc_lo_silu : d_hc_lo_silu;
        auto * lo_silu_q8 = use_pf ? d_pf_hc_lo_silu_q8 : d_hc_lo_silu_q8;
        float * gate = use_pf ? d_pf_hc_gate : d_hc_gate;
        gpu::launch_grouped_rmsnorm(
            q_compute, d_res_in, w_norm, xn, n_tokens * HC_MULT, HC_MULT, D_MODEL, xn_q8);
        const int32_t down_rows = has_inject ? HC_DOWN_INJ_ROWS : HC_LOW_RANK;
        gpu::launch_matmul_q8_1_batch<Down>(
            q_compute, w_down_inject, HC_DIM, down_rows, xn_q8, lo_inj, down_rows, n_tokens, verify_pair);
        gpu::launch_hc_scale_silu_inject(
            q_compute, lo_inj, down_rows, has_inject, lo_silu, d_inject_out, n_tokens, lo_silu_q8);
        if (has_inject) {
            gpu::launch_matmul_q8_1_batch<Up>(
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

    bool qsa_ensure_host_page(int32_t qi, int32_t pg) {
        if (pg < 0 || pg >= qsa_max_pages) return false;
        if (h_qsa_k_pages[qi][pg]) return true;
        constexpr size_t PAGE_ELEMS = static_cast<size_t>(KV_PAGE_TOKENS) * QSA_KV_ROW;
        uint16_t * kp = host_new<uint16_t>(PAGE_ELEMS);
        uint16_t * vp = host_new<uint16_t>(PAGE_ELEMS);
        if (!kp || !vp) {
            host_free(kp);
            host_free(vp);
            return false;
        }
        h_qsa_k_pages[qi][pg] = kp;
        h_qsa_v_pages[qi][pg] = vp;
        // The vectors retain their storage until the queue is drained in cleanup.
        q_compute.memcpy(d_qsa_k_pages[qi] + pg, h_qsa_k_pages[qi].data() + pg, sizeof(kp));
        q_compute.memcpy(d_qsa_v_pages[qi] + pg, h_qsa_v_pages[qi].data() + pg, sizeof(vp));
        return true;
    }

    bool qsa_kv_write_host_row(int32_t qi, int32_t pos, const uint16_t * k_src, const uint16_t * v_src) {
        if (pos < qsa_stage_rows) return true;
        const int32_t pg  = pos / KV_PAGE_TOKENS;
        const int32_t off = pos % KV_PAGE_TOKENS;
        if (!qsa_ensure_host_page(qi, pg)) return false;
        constexpr size_t ROW_BYTES = static_cast<size_t>(QSA_KV_ROW) * sizeof(uint16_t);
        std::memcpy(h_qsa_k_pages[qi][pg] + static_cast<size_t>(off) * QSA_KV_ROW, k_src, ROW_BYTES);
        std::memcpy(h_qsa_v_pages[qi][pg] + static_cast<size_t>(off) * QSA_KV_ROW, v_src, ROW_BYTES);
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
        const int32_t from = std::max(qsa_stage_rows, kv_host_valid[qi]);
        if (from >= need) return true;
        if (!copy_kv_to_host_pages(host_state.qsa[qi], from, need, h_qsa_k_pages[qi], h_qsa_v_pages[qi],
                                   [&](int32_t pg) { return qsa_ensure_host_page(qi, pg); })) return false;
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
    static bool use_packed_gdn(bool sparse) {
        return sparse && !fast_disabled("t2") && !fast_disabled("gdnpack");
    }

    static bool use_packed_output(bool sparse) {
        return sparse && !fast_disabled("t2") && !fast_disabled("outpack");
    }

    static bool xmx_output_enabled() {
        static const bool enabled = [] {
            const char * value = std::getenv("QWEN4_XMX_OUT_T2");
            return value && std::strcmp(value, "1") == 0 && !gpu::xmx_disabled();
        }();
        return enabled;
    }

    void project_output_t2(const uint8_t * weights, const gpu::BlockQ8_1 * input, bool sparse) {
        if (use_packed_output(sparse) && xmx_output_enabled()) gpu::XmxOutputQ8::project(q_compute, weights, input, d_block_out);
        else if (use_packed_output(sparse)) gpu::fast::PackedOutputQ8::project(q_compute, weights, input, d_block_out);
        else mm_t2<GGMLType::Q8_0>(weights, SSM_VAL_DIM, D_MODEL, input, d_block_out);
    }

    void set_verify_layout(bool sparse) {
        const bool packed = use_packed_gdn(sparse);
        const bool output_packed = use_packed_output(sparse);
        for (auto & layer : d_layers) {
            if (layer.output_packed != output_packed) {
                auto * weights = layer.ssm_out ? layer.ssm_out : layer.attn_output;
                if (xmx_output_enabled()) gpu::XmxOutputQ8::layout(q_compute, weights, output_packed);
                else gpu::fast::PackedOutputQ8::layout(q_compute, weights, output_packed);
                if (layer.attn_q) gpu::fast::PackedQkvQ8::layout(q_compute, layer.attn_q, output_packed);
                layer.output_packed = output_packed;
            }
            if (!layer.attn_qkv_gate || layer.qkv_gate_packed == packed) continue;
            gpu::fast::launch_gdn_q5_layout(q_compute, layer.attn_qkv_gate, packed);
            layer.qkv_gate_packed = packed;
        }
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
    // PLE key/value and indexer projections. Only bulk prefill uses the matrix path.
    void bf16_t1(const uint8_t * w, int32_t n_in, int32_t n_out, const float * x, int32_t x_stride,
                 float * y, int32_t y_stride, int32_t n_tokens) {
        if (n_tokens == 1 && x_stride == n_in && y_stride == n_out && !fast_disabled("bf16")) {
            gpu::fastnext::launch_matmul_bf16_t1_fast(
                q_compute, reinterpret_cast<const uint16_t *>(w), n_in, n_out, x, y);
            return;
        }
        static const bool no_xmx = std::getenv("QWEN4_NO_BF16_XMX") != nullptr;
        if (n_tokens >= 64 && x_stride == n_in && n_in % gpu::XMX_KS == 0 && !no_xmx && !gpu::xmx_disabled()) {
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
    void bf16_t2(const uint8_t * w, int32_t n_in, int32_t n_out, const float * x, float * y,
                 const uint8_t * extra_w, int32_t extra_rows, float * extra_y) {
        if (fast_disabled("t2")) {
            gpu::launch_matmul(q_compute, GGMLType::BF16, w, n_in, n_out, x, n_in, y, n_out, 2);
            if (extra_rows) gpu::launch_matmul(q_compute, GGMLType::BF16, extra_w, n_in, extra_rows, x, n_in, extra_y, extra_rows, 2);
        } else {
            gpu::fast::launch_matmul_bf16_t2_fast(q_compute, w, n_in, n_out, x, y, extra_w, extra_rows, extra_y);
        }
    }
    void ple_rmsnorm(const float * x, const float * w, float * dst, int32_t n_groups_total, int32_t n_streams_mod,
                     int32_t group_dim) {
        // The fast PLE kernels are validated for the single-token graph only.
        if (fast_disabled("ple") || n_groups_total > HC_MULT)
            gpu::launch_grouped_rmsnorm(q_compute, x, w, dst, n_groups_total, n_streams_mod, group_dim);
        else           plefast::launch_grouped_rmsnorm_fast(q_compute, x, w, dst, n_groups_total, n_streams_mod, group_dim);
    }
    void ple_gate(const float * key, const float * query, const float * val, float * gated, int32_t n_tokens) {
        // QWEN4_PLE_DOUBLE=1: the gate sum in double precision, for tensor comparisons between
        // kernel variants (see launch_ple_gate). Off by default: it changes the tokens slightly.
        static const bool dbl = std::getenv("QWEN4_PLE_DOUBLE") != nullptr;
        const bool fast = !fast_disabled("ple") && n_tokens == 1;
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
        if (n_tokens == 4) {
            gpu::hcfast::launch_hc_combine_rmsnorm_f32_batch<4>(
                q_compute, d_res_in, pending_block_out, pending_extra_add, d_inject_in, w_norm, d_hc_xn,
                wait_flag, wait_bound, spins_out, tmo_out, wait_flag ? d_hit_plan : nullptr);
            gpu::hcfast::launch_hc_down_f32_t2<2>(
                q_compute, w_down_inject, down_rows, has_inject, d_hc_xn, d_hc_xn + HC_DIM,
                d_hc_lo_silu, d_hc_lo_silu + HC_LOW_RANK, d_inject_out, d_inject_out ? d_inject_out + HC_MULT : nullptr);
            if (has_inject) {
                gpu::hcnext::launch_hc_up_stream_mix_f32<GGMLType::Q6_K, 4>(
                    q_compute, w_up, d_hc_lo_silu, d_hc_xn, d_mixed_out, d_mixed_q8_out);
            } else {
                gpu::hcfast::launch_hc_up_stream_mix_f32<GGMLType::Q8_0, 4>(
                    q_compute, w_up, d_hc_lo_silu, d_hc_xn, d_mixed_out, d_mixed_q8_out);
            }
            return;
        }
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
            const DebugDumpOpts * dbg = nullptr) {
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

            mm_t1<GGMLType::Q8_0>(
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
                mm_t1<GGMLType::Q8_0>(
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
            mm_t1<GGMLType::Q8_0>(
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

        gpu::launch_matmul_q8_1_batch<GGMLType::Q8_0>(
            q_compute, dl.attn_q, D_MODEL, TOTAL_QKV_ROW, d_hc_mixed_q8, d_qsa_qkv_raw, TOTAL_QKV_ROW, n_tokens, verify_pair);
        bf16_t1(dl.indexer_q_proj, D_MODEL, IDX_HEADS * IDX_DIM, d_hc_mixed, D_MODEL,
                d_idx_q, IDX_HEADS * IDX_DIM, n_tokens);
        bf16_t1(dl.indexer_k_proj, D_MODEL, IDX_DIM, d_hc_mixed, D_MODEL, d_idx_k_raw, IDX_DIM, n_tokens);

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
                start_pos, n_tokens, TOTAL_QKV_ROW);
            gpu::launch_qsa_indexer_prep(
                q_compute, d_idx_q, d_idx_k_raw,
                dl.indexer_q_norm, dl.indexer_k_norm,
                d_qsa_tail_k_raw[qi], d_qsa_pooled_k[qi],
                start_pos, n_tokens);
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
            gpu::launch_matmul_q8_1_batch<GGMLType::Q8_0>(
                q_compute, dl.attn_output, N_Q_HEADS * HEAD_DIM, D_MODEL,
                d_qsa_kqv_q8, d_block_out, D_MODEL, n_tokens, verify_pair);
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
            constexpr size_t QROW = static_cast<size_t>(N_Q_HEADS) * HEAD_DIM;
            for (int32_t c0 = 0; c0 < n_tokens; c0 += idx_score_chunk) {
                const int32_t cnt = std::min(idx_score_chunk, n_tokens - c0);
                const int32_t max_nv = (start_pos + c0 + cnt) / IDX_KPOOL;
                if (max_nv > IDX_TOP_BLOCKS) {
                    static const bool no_idx_xmx = std::getenv("QWEN4_NO_IDX_XMX") != nullptr;
                    const auto * queries = d_idx_q + static_cast<size_t>(c0) * IDX_HEADS * IDX_DIM;
                    if (!no_idx_xmx && cnt >= 16 && max_nv >= 2048 && !gpu::xmx_disabled()) {
                        gpu::launch_qsa_indexer_score_xmx(q_compute, queries, d_qsa_pooled_k[qi],
                                                           d_idx_scores, cnt, max_nv);
                    } else {
                        gpu::launch_qsa_indexer_score(q_compute, queries, d_qsa_pooled_k[qi],
                                                       d_idx_scores, cnt, max_nv);
                    }
                }
                gpu::launch_qsa_select_blocks_radix<0>(
                    q_compute, d_idx_scores, max_nv, d_pf_sel_blocks, d_pf_sel_pos, d_pf_sel_n,
                    start_pos + c0, nullptr, cnt);
                gpu::launch_qsa_sparse_attn<0, PF_ATTN_SPLITS>(
                    q_compute, d_qsa_q + static_cast<size_t>(c0) * QROW, nullptr, kv,
                    d_pf_sel_pos, d_pf_sel_n, d_pf_part_o, d_pf_part_ml, cnt);
                gpu::launch_qsa_sparse_merge<0, PF_ATTN_SPLITS>(
                    q_compute, d_pf_part_o, d_pf_part_ml, d_qsa_gate + static_cast<size_t>(c0) * QROW, nullptr,
                    d_qsa_kqv_out + static_cast<size_t>(c0) * QROW,
                    d_qsa_kqv_q8 + static_cast<size_t>(c0) * (QROW / 32), cnt);
            }
            const auto t_a1 = std::chrono::steady_clock::now();
            if (prof_pf) {
                q_compute.wait_and_throw();
                st.prof_pf_qsa_cpu_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_a0).count();
            }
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
            gpu::launch_matmul_q8_1_batch<GGMLType::Q8_0>(
                q_compute, dl.attn_output, N_Q_HEADS * HEAD_DIM, D_MODEL, d_qsa_kqv_q8, d_block_out, D_MODEL, n_tokens, false);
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
        gpu::launch_matmul_q8_1_batch<GGMLType::Q8_0>(
            q_compute, dl.attn_output, N_Q_HEADS * HEAD_DIM, D_MODEL, d_qsa_kqv_q8, d_block_out, D_MODEL, n_tokens, verify_pair);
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
                    ++miss_freq[il][e];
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
                ++miss_freq[il][e];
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

    static bool moe_xmx_enabled() {
        static const bool enabled = [] {
            const char * value = std::getenv("QWEN4_MOE_XMX");
            return (!value || std::strcmp(value, "1") == 0) && !gpu::xmx_disabled();
        }();
        return enabled;
    }

    static bool moe_i8_enabled() {
        static const bool enabled = std::getenv("QWEN4_NO_MOE_I8_XMX") == nullptr;
        return enabled && moe_xmx_enabled();
    }

    static bool moe_xmx_prepare_enabled() {
        const char * value = std::getenv("QWEN4_MOE_XMX_PREP");
        return moe_xmx_enabled() && !moe_i8_enabled() && (!value || std::strcmp(value, "0") != 0);
    }

    void moe_prefill_layer(int32_t il, int32_t n_tokens) {
        flush_promotions();
        const auto & dl = d_layers[il];
        const auto & lw = weights->layers[il];
        const bool expert_xmx = n_tokens >= gpu::XMX_PREFILL_MIN_ROWS && moe_xmx_enabled();
        const bool expert_i8 = expert_xmx && moe_i8_enabled();
        const bool prof = opts.profile;
        const auto tr0 = std::chrono::steady_clock::now();

        // The router has 257 rows. Rounding FP32 inputs to half can change a top-8 tie.
        static const bool router_xmx = env_int("QWEN4_PF_XMX_ROUTER", 0) != 0;
        if (router_xmx && n_tokens >= 64 && !gpu::xmx_disabled()) {
            gpu::launch_matmul_f32_xmx<GGMLType::F32>(q_compute, dl.ffn_gate_inp, D_MODEL, N_EXPERTS + 1,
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
        q_dma.memcpy(h_top_w, d_top_w, static_cast<size_t>(n_tokens) * N_EXPERTS_USED * sizeof(float));
        sycl::event ev_top = q_dma.ext_oneapi_submit_barrier();
        sycl::event ev_x = q_dma.memcpy(h_x_cpu, d_hc_mixed, x_bytes);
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
        const bool can_fill_free  = (n_free_slots > 0 && layer_cached_cnt[il] < layer_quota);
        static const int32_t thresh_env = [] {
            const char * v = std::getenv("QWEN4_PF_STREAM_THRESH");
            return v ? std::atoi(v) : 0;
        }();
        const int32_t stream_thresh = can_fill_free ? ((n_tokens >= 64) ? 5 : 4) : (thresh_env > 0 ? thresh_env : 24);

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

        for (int32_t e = 0; e < N_EXPERTS; ++e) {
            if (buckets[e].empty()) continue;
            const int32_t m = static_cast<int32_t>(buckets[e].size());
            const int32_t s = slot_of[il][e];
            if (s >= 0 && slots[s].state == SlotState::READY) {
                slots[s].last_use_fwd = current_fwd_id;
                slots[s].freq = std::min<uint32_t>(slots[s].freq + 1, 16);
                append_gpu_bucket(e, cached_plans, slots[s].ptr);
                ++st.prefill_gpu_experts;
            } else if (opts.vram_cache_mb > 0 && m >= stream_thresh) {
                stream_cands.push_back({e, m});
                ++st.prefill_gpu_experts;
            } else {
                const int32_t off = static_cast<int32_t>(cpu_toks.size());
                for (const auto & be : buckets[e]) {
                    cpu_toks.push_back(be.tok);
                    cpu_slots.push_back(be.slot);
                }
                cpu_buckets.push_back({e, off, m});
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
        std::vector<int8_t> stream_staged(static_cast<size_t>(n_stream), 0);
        for (int32_t i = 0; i < n_stream; ++i) {
            auto & bp = stream_plans[i];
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
                bp.gpu_ptr = sm.ptr;
            } else {
                bp.gpu_ptr = d_stage_exp[((i / PF_STREAM_GROUP) & 1) * PF_STREAM_GROUP + i % PF_STREAM_GROUP];
                stream_staged[i] = 1;
            }
        }
        // Keep XMX and DP4A tiles contiguous within each DMA group so both kernels can
        // read the same routing lists and write to the original expert slots.
        constexpr int PF_TILE = 8;
        struct TileRange {
            int32_t begin, wide_end, xmx_end, end;
            gpu::MoeXmxPrepGroup prep;
        };
        std::vector<gpu::PrefillBucketTile> expert_tiles;
        expert_tiles.reserve(static_cast<size_t>(n_tokens) + N_EXPERTS);
        auto append_tile_range = [&](const std::vector<BucketPlan> & plans, int32_t first, int32_t last, bool prepare) {
            const int32_t begin = static_cast<int32_t>(expert_tiles.size());
            gpu::MoeXmxPrepGroup prep;
            if (expert_i8) {
                // Group tiles by width without changing their token or expert offsets.
                auto emit = [&](int width) {
                    for (int32_t i = first; i < last; ++i) {
                        const auto & plan = plans[i];
                        for (int t = 0; t < plan.count;) {
                            const int remaining = plan.count - t;
                            const int tile = gpu::moe_prefill_tile_width(remaining);
                            const int take = std::min(tile, remaining);
                            if (tile == width) expert_tiles.push_back({plan.gpu_ptr, plan.offset + t, take});
                            t += take;
                        }
                    }
                    return static_cast<int32_t>(expert_tiles.size());
                };
                const int32_t wide_end = emit(gpu::MOE_PF_XMX_TILE64);
                const int32_t xmx_end = emit(gpu::MOE_PF_XMX_TILE32);
                return TileRange{begin, wide_end, xmx_end, emit(PF_TILE), prep};
            }
            auto append_tiles = [&](bool use_xmx, int tile_tokens) {
                for (int32_t i = first; i < last; ++i) {
                    const auto & plan = plans[i];
                    const bool large = expert_xmx && plan.count >= gpu::MOE_XMX_MIN_TOKENS;
                    if (large != use_xmx) continue;
                    for (int32_t t = 0; t < plan.count; t += tile_tokens) {
                        expert_tiles.push_back({plan.gpu_ptr, plan.offset + t,
                                                std::min(tile_tokens, plan.count - t)});
                    }
                    if (use_xmx && prepare) {
                        const int idx = prep.count++;
                        prep.weights[idx] = plan.gpu_ptr;
                        prep.tile_ends[idx] = static_cast<int32_t>(expert_tiles.size()) - begin;
                    }
                }
            };
            if (expert_xmx) append_tiles(true, gpu::MOE_XMX_TOKENS);
            const int32_t xmx_end = static_cast<int32_t>(expert_tiles.size());
            append_tiles(false, PF_TILE);
            if (xmx_end - begin > gpu::MOE_XMX_PREP_TILES) prep.count = 0;
            return TileRange{begin, begin, xmx_end, static_cast<int32_t>(expert_tiles.size()), prep};
        };
        const auto cached_range = append_tile_range(cached_plans, 0, static_cast<int32_t>(cached_plans.size()), false);
        std::vector<TileRange> stream_ranges;
        int32_t n_xmx_tiles = cached_range.xmx_end - cached_range.begin;
        int32_t n_prepared_tiles = 0;
        for (int32_t i = 0; i < n_stream; i += PF_STREAM_GROUP) {
            const auto range = append_tile_range(stream_plans, i, std::min(i + PF_STREAM_GROUP, n_stream),
                                                 d_moe_xmx_a != nullptr);
            n_xmx_tiles += range.xmx_end - range.begin;
            if (range.prep.count) n_prepared_tiles += range.xmx_end - range.begin;
            stream_ranges.push_back(range);
        }

        // 3. Upload metadata + launch the cached GPU experts, then flush immediately
        const size_t list_bytes = all_toks.size() * sizeof(int32_t);
        const size_t tile_bytes = expert_tiles.size() * sizeof(gpu::PrefillBucketTile);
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
            std::memcpy(h_moe_meta + m_off_t, expert_tiles.data(), tile_bytes);
            q_compute.memcpy(d_bucket_tiles, h_moe_meta + m_off_t, tile_bytes);
        }
        auto launch_expert_tiles = [&](const TileRange & range) {
            const int32_t xmx_count = range.xmx_end - range.begin;
            const auto * xmx_tiles = d_bucket_tiles + range.begin;
            if (expert_i8) {
                auto launch = [&]<int TM>(int32_t first, int32_t last) {
                    if (first == last) return;
                    auto * tiles = d_bucket_tiles + first;
                    gpu::launch_moe_pf_gate_up_xmx_i8<TM>(q_compute, tiles, last - first,
                        d_tok_list, d_hc_mixed_q8, d_moe_hid_q8);
                    gpu::launch_moe_pf_down_xmx_i8<TM>(q_compute, tiles, last - first,
                        d_tok_list, d_slot_list, d_moe_hid_q8, d_tok_exp);
                };
                launch.template operator()<2>(range.begin, range.wide_end);
                launch.template operator()<1>(range.wide_end, range.xmx_end);
            } else if (range.prep.count) {
                gpu::launch_moe_xmx_pack_b(q_compute, range.prep, d_moe_xmx_b);
                gpu::launch_moe_gate_up_xmx<true>(q_compute, xmx_tiles, xmx_count, d_tok_list, d_hc_mixed_q8,
                                                 d_moe_hid_q8, d_moe_xmx_a, d_moe_xmx_b, range.prep);
            } else {
                gpu::launch_moe_gate_up_xmx(q_compute, xmx_tiles, xmx_count, d_tok_list, d_hc_mixed_q8, d_moe_hid_q8);
            }
            if (!expert_i8) {
                gpu::launch_moe_pf_down<16, gpu::MOE_XMX_TOKENS>(
                    q_compute, xmx_tiles, xmx_count, d_tok_list, d_slot_list, d_moe_hid_q8, d_tok_exp);
            }

            const int32_t dp4a_count = range.end - range.xmx_end;
            const auto * dp4a_tiles = d_bucket_tiles + range.xmx_end;
            gpu::launch_moe_pf_gate_up<PF_TILE>(
                q_compute, dp4a_tiles, dp4a_count, d_tok_list, d_hc_mixed_q8, d_moe_hid_q8);
            gpu::launch_moe_pf_down<PF_TILE>(
                q_compute, dp4a_tiles, dp4a_count, d_tok_list, d_slot_list, d_moe_hid_q8, d_tok_exp);
        };
        const auto tcached0 = std::chrono::steady_clock::now();
        launch_expert_tiles(cached_range);
        sycl::event ev_cached = q_compute.ext_oneapi_submit_barrier();
        (void)ev_cached.get_info<sycl::info::event::command_execution_status>();
        if (prof && cached_range.end > cached_range.begin) {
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
        const int available = pf_n_cpus > 0 ? pf_n_cpus : std::max(1, omp_get_num_procs());
        const int n_team = opts.threads > 0 ? std::min(opts.threads, available) : available;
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
                sycl::event dma = q_dma.memcpy(stream_plans[i].gpu_ptr, h_prefill_exp[set + j], EXP_TOTAL_BYTES,
                                               stream_staged[i] ? stage_deps : std::vector<sycl::event>{});
                host_ev[set + j] = dma;
                host_busy[set + j] = true;
                dmas.push_back(dma);
            }
            const auto & range = stream_ranges[g];
            // A gathers resident activations while the DMA queue transfers the IQ4 weights.
            if (range.prep.count) {
                gpu::launch_moe_xmx_pack_a(q_compute, d_bucket_tiles + range.begin, range.xmx_end - range.begin,
                                           d_tok_list, d_hc_mixed_q8, d_moe_xmx_a);
            }
            q_compute.ext_oneapi_submit_barrier(dmas);
            launch_expert_tiles(range);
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
        if (has_cpu && prof) {
            // The part of the CPU experts that the streamed experts did not hide.
            st.prof_pf_moe_cpu_ms += std::chrono::duration<double, std::milli>(tcpu1 - tsub1).count();
        }

        for (size_t b = 0; b < host_busy.size(); ++b) {
            if (host_busy[b]) host_ev[b].wait_and_throw();
        }
        if (pf_dbg) {
            q_compute.wait_and_throw();
            auto ms = [](auto a, auto b) { return std::chrono::duration<double, std::milli>(b - a).count(); };
            const auto tend = std::chrono::steady_clock::now();
            std::fprintf(stderr, "PFDBG il=%d n=%d cached=%zu stream=%zu cpu=%zu xmx_tiles=%d dp4a_tiles=%zu prepared_tiles=%d pack=%.2f wait=%.2f submit=%.2f cpu_tail=%.2f drain=%.2f\n",
                         il, n_tokens, cached_plans.size(), stream_plans.size(), cpu_buckets.size(), n_xmx_tiles,
                         expert_tiles.size() - n_xmx_tiles, n_prepared_tiles,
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
            ForwardCapture & capture,
            TopK5 * extra = nullptr) {
        if (capture.mtp_res) capture.mtp_res_filled = false;
        if (n_tokens <= 0) return;
        const int32_t max_ctx = std::min(opts.max_ctx, host_state.max_ctx);
        if (host_state.n_pos < 0 || host_state.n_pos > max_ctx || n_tokens > max_ctx - host_state.n_pos) {
            throw std::out_of_range("the requested tokens exceed the GPU context capacity");
        }
        const bool verify_pair = capture.first_logits != nullptr || extra;
        if (!verify_pair && n_tokens > opts.max_batch) throw std::out_of_range("GPU batch size exceeded");
        const bool bulk = bulk_workspace && !verify_pair && n_tokens > SHORT_BATCH;
        if (bulk) {
            const size_t bytes = batch_workspace(bulk_workspace, n_tokens, bulk_score_chunk, 1);
            dirty_head_bytes = std::max(dirty_head_bytes, bytes);
        } else if (dirty_head_bytes && (out_logits || verify_pair || n_tokens == 1)) {
            restore_output_head();
        }
        // Keep host views valid even if prefill or a caller aborts the request.
        struct RestoreWorkspace {
            Impl * engine;
            ~RestoreWorkspace() { if (engine) engine->bind_short_workspace(); }
        } restore_workspace{bulk ? this : nullptr};
        if (verify_pair) {
            assert((n_tokens == 2 || (extra && n_tokens == 4)) && d_first_ple_hist);
            first_ple_tokens = {host_state.ple.prev_tokens.back(), tokens[0]};
        }
        ++current_fwd_id;
        token_evictions = 0;
        // Qwen4State::init already sizes the two CPU index-selection arrays
        // for max_ctx. Only the gathered PLE rows grow with a GPU batch.
        // Allocating the CPU forward buffers here costs another 1.77 GiB at
        // 4096 rows and keeps them alive through every decode step.
        auto & ple_rows = host_state.scratch.ple_emb;
        const size_t ple_elements = static_cast<size_t>(n_tokens) * PLE_EMB_DIM;
        if (ple_rows.size() < ple_elements) ple_rows.resize(ple_elements);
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
        const bool verify_graph = g2_exec && graph_qsa && verify_pair && !has_dbg && !opts.profile && !bridge_step;
        if (extra && !verify_graph) throw std::runtime_error("adaptive MTP requires a verification graph");
        set_verify_layout(verify_graph && !dense_qsa);
        if (g_exec && graph_qsa && n_tokens == 1 && !has_dbg && !opts.profile && !bridge_step &&
            !capture.first_logits && !capture.residuals) {
            run_graph_step(host_state, tokens[0], out_logits, capture);
            if (trace_tok == 1) trace.end_step();
            host_state.n_pos += n_tokens;
            return;
        }
        // MTP verification of a token pair: dense graph (<= 2K) or sparse graph (2K..256K).
        if (verify_graph) {
            if (n_tokens == 4) {
                run_verify_step<4>(host_state, tokens, out_logits, capture, extra);
            } else {
                run_verify_step<2>(host_state, tokens, out_logits, capture);
            }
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
            const int32_t tid = tokens[t];
            dequantize_row(GGMLType::Q5_K,
                           weights->token_embd.data + static_cast<size_t>(tid) * emb_row_bytes,
                           h_emb + static_cast<size_t>(t) * D_MODEL, D_MODEL);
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
                               true, d_hc_mixed, d_hc_inject, n_tokens, verify_pair);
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
                        mm_t1<GGMLType::Q8_0>(dl.ssm_out, SSM_VAL_DIM, D_MODEL, d_gdn_attn_q8, d_block_out);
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
                        gpu::launch_matmul_q8_1_batch<GGMLType::Q8_0>(
                            q_compute, dl.ssm_out, SSM_VAL_DIM, D_MODEL, d_gdn_attn_q8, d_block_out, D_MODEL, n_tokens, verify_pair);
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
                    gpu::launch_hc_combine_add(q_compute, d_res_hc, d_block_out, d_hc_inject, n_tokens);
                    hc_mix_gpu(d_res_hc, dl.hc_ffn_norm, dl.hc_ffn_down_inject, dl.hc_ffn_up,
                               true, d_hc_mixed, d_hc_inject, n_tokens, verify_pair);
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
                prof_sync(st.prof_pf_hc_ms, [&]() {
                    gpu::launch_hc_combine_add(q_compute, d_res_hc, d_block_out, d_hc_inject, n_tokens);
                });
            }

            if (has_dbg && (il == 0 || il == 1 || il == 2 || il == 3 || il == 39)) {
                const std::string lname = "l_last-" + std::to_string(il);
                dump_gpu_f32_tensor(q_compute, h_io_stage, h_io_bytes, dbg, lname.c_str(), d_res_hc, D_MODEL, HC_MULT, n_tokens);
            }
        }

        // The draft consumes the embedding and union workspace too. Finish
        // it before the output head is restored and the last row is projected.
        static const bool mtp_pf_off = gpu::xmx_disabled() || std::getenv("QWEN4_NO_MTP_GPU_PREFILL") ||
                                       std::getenv("QWEN4_NO_MTP_GPU");
        static const bool qsa_pf_off = std::getenv("QWEN4_NO_MTP_QSA_GPU_PREFILL") != nullptr;
        const bool append_draft = capture.mtp_qsa && !qsa_pf_off && n_tokens > 1;
        if (capture.mtp_res && capture.mtp_prev && (append_draft || n_tokens >= gpu::XMX_PREFILL_MIN_ROWS) &&
            !verify_pair && !mtp_pf_off && weights->mtp) {
            std::string err;
            if (!mtp_dense_base && !setup_mtp_dense(*weights, err)) {
                std::fprintf(stderr, "MTP: draft prefill stays on the host: %s\n", err.c_str());
            } else if (d_mtp.eh_proj) {
                mtp_prefill_eh(n_tokens, capture.mtp_prev, capture.mtp_res,
                               append_draft ? capture.mtp_qsa : nullptr, capture.mtp_pos);
                capture.mtp_qsa_filled = append_draft;
                capture.mtp_res_filled = !append_draft;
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
            gpu::launch_matmul_q8_1_batch<GGMLType::Q6_K>(
                q_compute, d_output, D_MODEL, VOCAB_SIZE, d_hc_mixed_q8, d_logits, VOCAB_SIZE, n_tokens, true);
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
            // d_hc_mixed_q8 lives outside the borrowed workspace.
            if (bulk) restore_output_head();
            const auto tl0 = std::chrono::steady_clock::now();
            mm_t1<GGMLType::Q6_K>(
                d_output, D_MODEL, VOCAB_SIZE, d_hc_mixed_q8, d_logits);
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

        if (capture.residuals) {
            const size_t bytes = static_cast<size_t>(n_tokens) * HC_DIM * sizeof(float);
            q_compute.memcpy(h_io_stage, d_res_hc, bytes).wait_and_throw();
            std::memcpy(capture.residuals, h_io_stage, bytes);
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
    // stream row). With a draft history, also project its K/V and index keys on the GPU
    // as in B-22's PR #1. The host still owns checkpoints and partial index groups.
    void mtp_prefill_eh(int32_t n_tokens, const float * h_prev0, float * h_out,
                        QsaLayerState * history, int32_t start_pos) {
        constexpr size_t EH = 2 * D_MODEL;
        constexpr size_t per_tok = D_MODEL * sizeof(float)                               // emb
                                 + HC_MULT * EH * sizeof(float)                          // eh rows
                                 + static_cast<size_t>(HC_DIM) * sizeof(float) + 3 * 64; // res + align
        const size_t head = align_up(static_cast<size_t>(HC_DIM) * sizeof(float), 64);
        size_t rows = std::min<size_t>((d_union_bytes - head) / per_tok, n_tokens);
        if (history) {
            if (start_pos < 0 || start_pos > history->max_ctx - n_tokens)
                throw std::runtime_error("MTP prefill exceeds draft context");
            // The input projection and HC scratch share the front of the union.
            // Its last two live regions are the HC gate and the projection result.
            const size_t gate_offset = reinterpret_cast<uint8_t *>(d_pf_hc_gate) - d_union_base;
            rows = std::min(rows, (d_union_bytes - gate_offset) / (2 * HC_DIM * sizeof(float)));
        }
        if (!rows) throw std::runtime_error("MTP prefill scratch too small");
        const int32_t piece = static_cast<int32_t>(rows);
        float * d_prev0 = reinterpret_cast<float *>(d_union_base);
        uint8_t * base = d_union_base + head;
        float * d_e  = reinterpret_cast<float *>(base);
        float * d_eh = reinterpret_cast<float *>(base + align_up(static_cast<size_t>(piece) * D_MODEL * sizeof(float), 64));
        float * d_r = reinterpret_cast<float *>(d_union_base + (d_union_bytes & ~size_t(63))) - rows * HC_DIM;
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
            if (history) {
                append_draft_history(*history, start_pos + c0, d_r, cnt);
                continue;
            }
            const size_t bytes = static_cast<size_t>(cnt) * HC_DIM * sizeof(float);
            q_compute.memcpy(h_io_stage, d_r, bytes).wait_and_throw();
            std::memcpy(h_out + static_cast<size_t>(c0) * HC_DIM, h_io_stage, bytes);
        }
    }

    void append_draft_history(QsaLayerState & history, int32_t start, const float * residual, int32_t n) {
        hc_mix_gpu<GGMLType::Q5_K, GGMLType::Q5_K>(residual, d_mtp.hc_attn_norm,
            d_mtp.hc_attn_down_inject, d_mtp.hc_attn_up, true, d_hc_mixed, d_hc_inject, n);

        // The in-order queue has consumed HC scratch. Reuse the trunk QSA workspace.
        constexpr int32_t width = N_KV_HEADS * HEAD_DIM;
        float * k = d_qsa_qkv_raw;
        float * v = k + static_cast<size_t>(n) * width;
        gpu::launch_matmul_q8_1_batch<GGMLType::Q5_K>(
            q_compute, d_mtp.attn_k, D_MODEL, width, d_hc_mixed_q8, k, width, n);
        gpu::launch_matmul_q8_1_batch<GGMLType::Q5_K>(
            q_compute, d_mtp.attn_v, D_MODEL, width, d_hc_mixed_q8, v, width, n);
        bf16_t1(d_mtp.indexer_k_proj, D_MODEL, IDX_DIM, d_hc_mixed, D_MODEL, d_idx_k_raw, IDX_DIM, n);
        gpu::launch_qsa_qkv_rope_pack<true>(q_compute, nullptr, k, v, nullptr, d_mtp.attn_k_norm,
            nullptr, nullptr, d_qsa_k_scratch, d_qsa_v_scratch, start, n);

        constexpr size_t row_bytes = width * sizeof(uint16_t);
        const size_t kv_bytes = static_cast<size_t>(n) * row_bytes;
        const size_t idx_bytes = static_cast<size_t>(n) * IDX_DIM * sizeof(float);
        if (2 * kv_bytes + idx_bytes > h_io_bytes) throw std::runtime_error("MTP staging buffer too small");
        auto * index = reinterpret_cast<float *>(h_io_stage + 2 * kv_bytes);
        q_compute.memcpy(h_io_stage, d_qsa_k_scratch, kv_bytes);
        q_compute.memcpy(h_io_stage + kv_bytes, d_qsa_v_scratch, kv_bytes);
        q_compute.memcpy(index, d_idx_k_raw, idx_bytes).wait_and_throw();
        const auto * norm = weights->mtp->layer.indexer_k_norm.as<float>();
        for (int32_t t = 0; t < n; ++t) {
            const int32_t pos = start + t;
            std::memcpy(history.ensure_k_slot(pos), h_io_stage + t * row_bytes, row_bytes);
            std::memcpy(history.ensure_v_slot(pos), h_io_stage + kv_bytes + t * row_bytes, row_bytes);
            qsa_append_index_key(history, pos, index + static_cast<size_t>(t) * IDX_DIM, norm);
        }
    }

    void commit_prefix(Qwen4State & host_state, int32_t width, int32_t kept, const int32_t * tokens) {
        assert(d_first_ple_hist && host_state.n_pos >= width && kept >= 1 && kept <= width);
        if (kept == width) return;
        if (kept == 1) {
            std::swap(d_ple_conv_hist, d_first_ple_hist);
            d_recr_ssm_state.swap(d_first_ssm);
            host_state.ple.prev_tokens = first_ple_tokens;
        } else {
            q_compute.memcpy(d_recr_ssm_state[0], d_later_ssm + (kept - 2) * recurrent_total,
                             recurrent_total * sizeof(float));
            q_compute.memcpy(d_ple_conv_hist, d_later_ple_hist + (kept - 2) * ple_history_size,
                             ple_history_size * sizeof(float));
            host_state.ple.prev_tokens = {tokens[kept - 2], tokens[kept - 1]};
        }
        const int32_t rejected = width - kept;
        for (int32_t & pos : recr_conv_ring_pos) {
            pos = (pos + gpu::SSM_CONV_RING - rejected) & gpu::SSM_CONV_RING_MASK;
        }
        host_state.n_pos -= rejected;
        for (int32_t qi = 0; qi < N_QSA_LAYERS; ++qi) {
            if (width == 4 && kept <= 2) {
                q_compute.memcpy(d_qsa_tail_k_raw[qi], d_middle_tail + qi * index_tail_size,
                                 index_tail_size * sizeof(float));
            }
            if (stage_valid[qi] > host_state.n_pos) stage_valid[qi] = host_state.n_pos;
            if (kv_host_valid[qi] > host_state.n_pos) kv_host_valid[qi] = host_state.n_pos;
        }
    }

    void reject_second_token(Qwen4State & host_state) {
        commit_prefix(host_state, 2, 1, nullptr);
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
    float *   h_mtp_emb      = nullptr;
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
    float * d_mtp_head_partials = nullptr;
    uint32_t * d_mtp_signs = nullptr;
    float * d_mtp_sign_scales = nullptr;
    int32_t * d_mtp_candidates = nullptr;
    std::unique_ptr<ExecGraph> g_mtp1, g_mtp2;
    std::unique_ptr<ExecGraph> g_mtp1_sparse, g_mtp2_sparse;
    std::array<std::unique_ptr<ExecGraph>, 2> g_mtp_prefix;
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
        mtp_stage_rows = std::min(C, qsa_stage_rows);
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
        const int shortlist = env_int("QWEN4_MTP_SHORTLIST", 0);
        const bool signs = shortlist == 2;
        const size_t o_partials = shortlist && !signs ? a(VOCAB_SIZE * 4 * sizeof(float)) : 0;
        const size_t o_signs = signs ? a(VOCAB_SIZE * gpu::mtp::SIGN_WORDS * sizeof(uint32_t)) : 0;
        const size_t o_sign_scales = signs ? a(VOCAB_SIZE * sizeof(float)) : 0;
        const int candidate_count = signs ? gpu::mtp::SIGN_CANDIDATES : gpu::mtp::MTP_BUCKETS * gpu::mtp::MTP_KEEP;
        const size_t o_candidates = shortlist ? a(candidate_count * sizeof(int32_t)) : 0;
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
        d_mtp_head_partials = shortlist && !signs ? f(o_partials) : nullptr;
        d_mtp_signs = signs ? reinterpret_cast<uint32_t *>(base + o_signs) : nullptr;
        d_mtp_sign_scales = signs ? f(o_sign_scales) : nullptr;
        if (signs) {
            gpu::mtp::launch_mtp_pack_signs(q_compute, d_output, d_mtp_signs, d_mtp_sign_scales);
            q_compute.wait_and_throw();
        }
        d_mtp_candidates = shortlist ? reinterpret_cast<int32_t *>(base + o_candidates) : nullptr;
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
            d_mtp_hc_k = u(o_hck);
            d_mtp_hc_v = u(o_hcv);
            d_mtp_hc_tags = reinterpret_cast<int32_t *>(base + o_hctags);
            mtp_hc_invalidate();
            q_compute.wait_and_throw();
        }

        h_mtp_prev_res = host_new<float>(2 * HC_DIM);
        h_mtp_emb      = host_new<float>(decode_scratch_rows * D_MODEL);
        h_mtp_pos      = host_new<int32_t>(decode_scratch_rows);
        h_mtp_argmax     = host_new<gpu::TopKEntry>(gpu::mtp::ARGMAX_CHUNKS);
        h_mtp_cpu_rows = host_new<float>(D_MODEL);
        h_mtp_ready    = host_new<uint32_t>(64);
        h_mtp_flag     = host_new<uint32_t>(64);
        h_mtp_spins    = host_new<uint32_t>(64);
        h_mtp_tmo      = host_new<uint32_t>(64);
        h_mtp_pkg      = host_new<uint8_t>(2 * MTP_PKG_BYTES);
        h_mtp_kv_step  = host_new<uint16_t>(4 * QSA_KV_ROW);
        h_mtp_promo     = host_new<uint8_t>(MTP_PROMO_RING * gpu::mtp::MTP_EXPERT_BYTES);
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
            const size_t bytes = static_cast<size_t>(mtp_slot_count) * gpu::mtp::MTP_EXPERT_BYTES;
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
        for (auto & graph : g_mtp_prefix) graph.reset();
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

    void pack_mtp_expert(uint8_t * h, int32_t e) const {
        const auto & lw = weights->mtp->layer;
        std::memcpy(h, lw.ffn_gate_exps.expert_ptr(e, gpu::mtp::MTP_GATE_BYTES), gpu::mtp::MTP_GATE_BYTES);
        std::memcpy(h + gpu::mtp::MTP_GATE_BYTES, lw.ffn_up_exps.expert_ptr(e, gpu::mtp::MTP_UP_BYTES), gpu::mtp::MTP_UP_BYTES);
        std::memcpy(h + gpu::mtp::MTP_GATE_BYTES + gpu::mtp::MTP_UP_BYTES,
                    lw.ffn_down_exps.expert_ptr(e, gpu::mtp::MTP_DOWN_BYTES), gpu::mtp::MTP_DOWN_BYTES);
    }

    void mtp_preload_experts() {
        constexpr size_t bytes = gpu::mtp::MTP_EXPERT_BYTES;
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
        uint8_t * dst = d_mtp_cache + static_cast<size_t>(slot) * gpu::mtp::MTP_EXPERT_BYTES;
        const size_t ring = mtp_promo_ring++ % MTP_PROMO_RING;
        uint8_t * h = h_mtp_promo + ring * gpu::mtp::MTP_EXPERT_BYTES;
        pack_mtp_expert(h, e);
        const size_t piece = promo_piece_kb() > 0 ? static_cast<size_t>(promo_piece_kb()) * 1024 : gpu::mtp::MTP_EXPERT_BYTES;
        for (size_t off = 0; off < gpu::mtp::MTP_EXPERT_BYTES; off += piece) {
            const size_t len = std::min(piece, gpu::mtp::MTP_EXPERT_BYTES - off);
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
    void submit_mtp_launches(int32_t n_tokens, bool sparse = false, bool kv_only = false) {
        const int offset = kv_only ? 2 : 0;
        q_compute.memcpy(d_mtp_pos, h_mtp_pos + offset, n_tokens * sizeof(int32_t));
        q_compute.memcpy(d_mtp_emb, h_mtp_emb + offset * D_MODEL, static_cast<size_t>(n_tokens) * D_MODEL * sizeof(float));
        const auto & md = d_mtp;
        constexpr int32_t Q_RAW_ROWS  = N_Q_HEADS * HEAD_DIM * 2;
        constexpr int32_t KV_RAW_ROWS = N_KV_HEADS * HEAD_DIM;
        constexpr int32_t TOTAL_QKV_ROW = Q_RAW_ROWS + 2 * KV_RAW_ROWS;
        constexpr int32_t TOTAL_IDX_ROW = (IDX_HEADS + 1) * IDX_DIM;

        // ---- embedding rows (uploaded by the step) + enorm -> eh rows -> eh_proj -> res_hc ----
        // eh_proj is one 4096 -> 2048 matrix applied to every stream row of every token
        // (matmul_f32(eh_proj, eh_input, res_hc, n_tokens * HC_MULT) on the host).
        const bool mtp_q8 = !fast_disabled("mtpq8");
        if (mtp_q8 && (n_tokens == 1 || n_tokens == 2)) {
            gpu::mtp::launch_mtp_prepare_eh_q8(
                q_compute, d_mtp_emb, d_res_hc, md.enorm, md.hnorm, d_mtp_eh_q8, n_tokens);
            if (n_tokens == 1) {
                gpu::mtp::launch_mtp_eh_proj_q5_k_q8_batch<HC_MULT>(
                    q_compute, md.eh_proj, d_mtp_eh_q8, d_mtp_res);
            } else {
                gpu::mtp::launch_mtp_eh_proj_q5_k_q8_batch<2 * HC_MULT>(
                    q_compute, md.eh_proj, d_mtp_eh_q8, d_mtp_res);
            }
        } else {
            gpu::mtp::launch_mtp_rmsnorm_row(q_compute, d_mtp_emb, md.enorm, n_tokens);
            gpu::mtp::launch_mtp_eh_input(
                q_compute, d_mtp_emb, d_res_hc, md.hnorm, d_mtp_eh, n_tokens);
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
            const bool last = !kv_only && (t == n_tokens - 1);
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
            gpu::launch_moe_router_top8_strata_t1<1, gpu::mtp::MTP_GATE_BYTES, gpu::mtp::MTP_UP_BYTES>(
                q_compute, d_mtp_moe_logits, mixed, d_mtp_slot_ptrs, 0, gpu::SlotPtrUpdates{},
                d_mtp_hit_plan, mtp_moe_device_only ? nullptr : d_mtp_pkg, nullptr);
            if (!mtp_moe_device_only) {
                q_compute.memcpy(h_mtp_pkg, d_mtp_pkg, MTP_PKG_BYTES);
                gpu::launch_host_flag_set(q_compute, h_mtp_ready);
            }
            gpu::mtp::launch_mtp_shexp_hit_gate_up_q5_k(
                q_compute, md.ffn_gate_shexp, md.ffn_up_shexp, d_mtp_hit_plan, mixed_q8,
                d_mtp_sh_hid_q8, d_mtp_hit_hid_q8);
            gpu::mtp::launch_mtp_shexp_hit_down_q5_k(
                q_compute, md.ffn_down_shexp, d_mtp_sh_hid_q8, d_mtp_moe_logits + N_EXPERTS,
                d_mtp_hit_plan, d_mtp_hit_hid_q8, d_mtp_block);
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
            if (d_mtp_signs) {
                gpu::mtp::launch_mtp_sign_scores(q_compute, d_mtp_signs, d_mtp_sign_scales, mixed_q8, d_logits);
                gpu::mtp::launch_mtp_select_candidates<gpu::mtp::SIGN_GROUP>(q_compute, d_logits, d_mtp_candidates);
                gpu::mtp::launch_mtp_rescore(q_compute, d_output, mixed_q8, d_logits, d_mtp_candidates);
            } else if (d_mtp_candidates) {
                gpu::mtp::launch_mtp_head_half<false>(q_compute, d_output, mixed_q8, d_logits, d_mtp_head_partials, nullptr);
                gpu::mtp::launch_mtp_select_candidates(q_compute, d_logits, d_mtp_candidates);
                gpu::mtp::launch_mtp_head_half<true>(q_compute, d_output, mixed_q8, d_logits, d_mtp_head_partials, d_mtp_candidates);
            } else {
                mm_t1<GGMLType::Q6_K>(d_output, D_MODEL, VOCAB_SIZE, mixed_q8, d_logits);
            }
            gpu::mtp::launch_mtp_argmax(q_compute, d_logits, d_mtp_argmax);
            q_compute.memcpy(h_mtp_argmax, d_mtp_argmax, gpu::mtp::ARGMAX_CHUNKS * sizeof(gpu::TopKEntry));
            if (sparse) {
                q_compute.memcpy(h_mtp_kv_step, d_mtp_kv_step,
                                 static_cast<size_t>(n_tokens) * 2 * QSA_KV_ROW * sizeof(uint16_t));
            }
        }
    }

    bool record_mtp_graph(std::string & err, int32_t n_tokens, std::unique_ptr<ExecGraph> & out, bool sparse = false) {
        namespace syclx = sycl::ext::oneapi::experimental;
        try {
            syclx::command_graph<syclx::graph_state::modifiable> g(q_compute.get_context(), q_compute.get_device());
            g.begin_recording(q_compute);
            if (n_tokens > 2) {
                submit_mtp_launches(2, true, true);
                n_tokens -= 2;
                q_compute.memcpy(d_res_hc, d_res_hc + 2 * HC_DIM, n_tokens * HC_DIM * sizeof(float));
            }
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
        if (dirty_head_bytes) restore_output_head();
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

    void mtp_draft_download(QsaLayerState & target, int32_t from, int32_t pos, float * last_residual) {
        if (from < 0 || from >= pos || pos > target.max_ctx || pos != mtp_pos_host || pos != mtp_stage_valid) {
            throw std::logic_error("MTP draft does not cover the generated prefix");
        }
        const size_t first_key = static_cast<size_t>(from / IDX_KPOOL) * IDX_DIM;
        const size_t end_key = static_cast<size_t>(pos / IDX_KPOOL) * IDX_DIM;
        try {
            while (from < pos) {
                const int32_t within = from % KV_PAGE_TOKENS;
                const int32_t end = from < mtp_stage_rows ? std::min(pos, mtp_stage_rows) : pos;
                const int32_t count = std::min(end - from, KV_PAGE_TOKENS - within);
                const size_t bytes = static_cast<size_t>(count) * QSA_KV_ROW * sizeof(uint16_t);
                if (from < mtp_stage_rows) {
                    const size_t offset = static_cast<size_t>(from) * QSA_KV_ROW;
                    q_compute.memcpy(target.ensure_k_slot(from), d_mtp_k_stage + offset, bytes);
                    q_compute.memcpy(target.ensure_v_slot(from), d_mtp_v_stage + offset, bytes);
                } else {
                    const int32_t page = from / KV_PAGE_TOKENS;
                    const size_t offset = static_cast<size_t>(within) * QSA_KV_ROW;
                    std::memcpy(target.ensure_k_slot(from), h_mtp_k_pages[page] + offset, bytes);
                    std::memcpy(target.ensure_v_slot(from), h_mtp_v_pages[page] + offset, bytes);
                }
                from += count;
            }
            if (end_key > first_key) {
                q_compute.memcpy(target.pooled_k.data() + first_key, d_mtp_pooled + first_key,
                                 (end_key - first_key) * sizeof(uint16_t));
            }
            q_compute.memcpy(target.tail_k_raw.data(), d_mtp_tail_k, target.tail_k_raw.size() * sizeof(float));
            q_compute.memcpy(last_residual, d_res_hc, HC_DIM * sizeof(float));
            q_compute.wait_and_throw();
        } catch (...) {
            q_compute.wait();
            throw;
        }
    }

    bool mtp_use_graph() const {
        static const bool off = std::getenv("QWEN4_MTP_NO_GRAPH") != nullptr;
        return opts.graph_decode && !off;
    }

    // One MTP draft step on the GPU: `tokens` / `n_tokens` are the draft input, `residuals` the
    // trunk residual rows (HC_DIM each, one per token row).  Returns the proposal token id, -1
    // when the step failed and -2 when the GPU draft cannot serve these positions.
    int32_t mtp_draft_step(const int32_t * tokens, const float * residuals, int32_t n_tokens, bool prefix = false) {
        if (!mtp_scratch_base || (n_tokens != 1 && n_tokens != 2)) return -1;
        if (mtp_pos_host + n_tokens > opts.max_ctx) return -2;
        if (dirty_head_bytes) restore_output_head();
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
            ExecGraph & graph = prefix ? *g_mtp_prefix[n_tokens - 1] : n_tokens == 2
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
        mtp_pos_host += n_tokens;
        mtp_stage_valid = mtp_pos_host;
        return b0.id;
    }

    int32_t draft_pending(const int32_t * pending, int32_t count, const float * residuals) {
        if (count <= 2) return mtp_draft_step(pending, residuals, count);
        if (residuals || mtp_pos_host != mtp_stage_valid || mtp_pos_host + 2 > mtp_stage_rows) {
            throw std::runtime_error("invalid prefix for adaptive MTP");
        }
        auto & graph = g_mtp_prefix[count - 3];
        if (!graph) {
            std::string error;
            q_compute.wait_and_throw();
            if (!record_mtp_graph(error, count, graph, true)) throw std::runtime_error(error);
        }
        for (int32_t row = 0; row < 2; ++row) {
            h_mtp_pos[row + 2] = mtp_pos_host + row;
            dequantize_row(GGMLType::Q5_K, weights->token_embd.data + static_cast<size_t>(pending[row]) *
                           (D_MODEL / 256) * sizeof(BlockQ5_K), h_mtp_emb + (row + 2) * D_MODEL, D_MODEL);
        }
        mtp_pos_host += 2;
        mtp_stage_valid = mtp_pos_host;
        return mtp_draft_step(pending + 2, nullptr, count - 2, true);
    }

    bool extend_draft(int32_t winner) const {
        float best = -INFINITY, other = -INFINITY;
        for (int32_t chunk = 0; chunk < gpu::mtp::ARGMAX_CHUNKS; ++chunk) {
            const auto candidate = h_mtp_argmax[chunk];
            if (candidate.id == winner) best = candidate.val;
            else other = std::max(other, candidate.val);
        }
        return best - other >= draft_margin;
    }

    MtpWindow mtp_verify_window(Qwen4State & state, const int32_t * pending, int32_t count,
                                const float * residuals, int32_t remaining) {
        if (draft_margin < 0 || count < 1 || count > 4 || mtp_pos_host + count != state.n_pos + 1) {
            throw std::runtime_error("adaptive MTP position mismatch");
        }
        MtpWindow window;
        window.tokens[0] = pending[count - 1];
        window.tokens[1] = draft_pending(pending, count, residuals);
        if (window.tokens[1] < 0) throw std::runtime_error("the GPU MTP draft failed");
        const int32_t position = mtp_pos_host;
        if (remaining >= 3 && !qsa_dense_fits(position, mtp_stage_rows) &&
            position + 3 <= mtp_stage_rows && extend_draft(window.tokens[1])) {
            window.width = 4;
            float * saved_tail = d_res_hc + HC_DIM;
            static_assert(index_tail_size <= HC_DIM);
            q_compute.memcpy(saved_tail, d_mtp_tail_k, index_tail_size * sizeof(float));
            for (int32_t step = 2; step < 4; ++step) {
                const int32_t row = step == 2 ? (count - 1) % 2 : 0;
                q_compute.memcpy(d_res_hc, d_mtp_res + row * HC_DIM, HC_DIM * sizeof(float));
                window.tokens[step] = mtp_draft_step(&window.tokens[step - 1], nullptr, 1);
                if (window.tokens[step] < 0) throw std::runtime_error("the chained GPU MTP draft failed");
            }
            q_compute.memcpy(d_mtp_tail_k, saved_tail, index_tail_size * sizeof(float));
            mtp_pos_host = mtp_stage_valid = position;
        }
        std::array<TopK5, 4> top{};
        ForwardCapture capture;
        capture.topk = &top[0];
        capture.topk2 = &top[1];
        forward(state, window.tokens.data(), window.width, nullptr, nullptr, capture, &top[2]);
        if (!capture.topk_filled) throw std::runtime_error("adaptive MTP missing verification results");
        if (!std::getenv("QWEN4_MTP_FORCE_REJECT")) {
            while (window.kept < window.width && window.tokens[window.kept] == top[window.kept - 1].id[0]) {
                ++window.kept;
            }
        }
        window.next = top[window.kept - 1].id[0];
        return window;
    }

    void mtp_logits(const float * mixed, float * out_logits) {
        if (dirty_head_bytes) restore_output_head();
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
                                       int32_t n_tokens) {
    return impl_ ? impl_->mtp_draft_step(tokens, residuals, n_tokens) : -1;
}

bool Qwen4GpuEngine::adaptive_mtp() const {
    return impl_ && impl_->draft_margin >= 0;
}

MtpWindow Qwen4GpuEngine::mtp_verify_window(Qwen4State & state, const int32_t * pending, int32_t count,
                                           const float * residuals, int32_t remaining) {
    return impl_->mtp_verify_window(state, pending, count, residuals, remaining);
}

void Qwen4GpuEngine::mtp_commit_window(Qwen4State & state, const MtpWindow & window, bool finished) {
    impl_->commit_prefix(state, window.width, finished ? 1 : window.kept, window.tokens.data());
}

bool Qwen4GpuEngine::mtp_draft_sync(const QsaLayerState & st, int32_t pos, int32_t shared_prefix) {
    return impl_ && impl_->mtp_draft_sync(st, pos, shared_prefix);
}

void Qwen4GpuEngine::mtp_draft_download(QsaLayerState & target, int32_t from, int32_t pos, float * last_residual) {
    impl_->mtp_draft_download(target, from, pos, last_residual);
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

} // namespace qwen4
