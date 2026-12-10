#pragma once

#include "gguf_loader.hpp"
#include "model.hpp"
#include "state.hpp"
#include "vision_encoder.hpp"

#include <cstdint>
#include <cstdio>
#include <memory>
#include <string>

namespace qwen4 {

struct GpuOptions {
    int32_t max_ctx = DEFAULT_MAX_CTX;
    int32_t max_batch = 512;
    // QSA K/V rows per trunk layer in VRAM, limited by max_ctx and the 32K stage cap.
    // Sparse GPU decode reads the remaining rows from pinned host pages.
    int32_t qsa_ctx = DEFAULT_QSA_CTX;
    size_t vram_cache_mb = 6144;
    bool profile = false;
    // Device-timestamp timeline (event profiling on barrier markers, no extra syncs).
    bool trace = false;
    // Text file receiving every decode-step routing decision (expert-cache policy studies).
    std::string routing_dump_path;
    // Routing replay (numeric gate): decode steps take their expert ids from a routing dump of
    // a reference run instead of their own top-8, so two kernel variants see the same
    // CPU/GPU expert split and their outputs can be compared step by step.
    std::string routing_replay_path;
    // Decode MoE host bridge: pinned per-layer doorbells + a persistent worker
    // pool for cache misses, expert swaps packed inside the GPU wait.
    int32_t bridge = 1;
    int32_t bridge_workers = -1;      // -1 = use available physical cores, up to pool capacity
    uint32_t bridge_spin_us = 20000;  // idle spin of the workers before they sleep
    // Decode step as one command graph: fixed arguments, in-graph copies to pinned host
    // memory and bounded wait kernels for the CPU experts and the sparse attention.
    bool graph_decode = true;
};

struct GpuStats {
    size_t vram_dense_mb = 0;
    size_t vram_state_mb = 0;
    size_t vram_cache_mb = 0;
    size_t vram_total_mb = 0;
    int32_t cache_slots = 0;
    uint64_t moe_lookups = 0;
    uint64_t moe_hits = 0;
    uint64_t moe_misses = 0;
    uint64_t moe_promotions = 0;
    uint64_t mtp_lookups = 0;
    uint64_t mtp_hits = 0;
    uint64_t mtp_promotions = 0;
    uint64_t prefill_gpu_experts = 0;
    uint64_t prefill_cpu_experts = 0;
    int32_t decode_profile_tokens = 0;
    double prof_emb_ple_ms = 0.0;
    double prof_hc_ms = 0.0;
    double prof_deltanet_proj_ms = 0.0;
    double prof_deltanet_core_ms = 0.0;
    double prof_qsa_proj_ms = 0.0;
    double prof_qsa_cpu_ms = 0.0;
    double prof_moe_router_shexp_ms = 0.0;
    double prof_moe_d2h_sync_ms = 0.0;
    double prof_moe_gpu_hits_ms = 0.0;
    double prof_moe_cpu_misses_ms = 0.0;
    double prof_moe_promo_ms = 0.0;
    double prof_lm_head_ms = 0.0;
    int32_t prefill_profile_tokens = 0;
    double prof_pf_emb_ple_ms = 0.0;
    double prof_pf_hc_ms = 0.0;
    double prof_pf_gdn_proj_ms = 0.0;
    double prof_pf_gdn_core_ms = 0.0;
    double prof_pf_qsa_proj_ms = 0.0;
    double prof_pf_qsa_cpu_ms = 0.0;
    double prof_pf_moe_r_sh_ms = 0.0;
    double prof_pf_moe_gpu_cached_ms = 0.0;
    double prof_pf_moe_gpu_stream_ms = 0.0;
    double prof_pf_moe_cpu_ms = 0.0;
    double prof_pf_lm_head_ms = 0.0;
    // Decode MoE host bridge
    int32_t bridge_threads = 0;
    uint64_t bridge_jobs = 0;
    uint64_t bridge_experts = 0;
    // Decode step as one command graph
    uint64_t graph_steps = 0;
    uint64_t graph_timeouts = 0;
    double graph_submit_ms = 0.0;   // inference thread scheduling the replay, including lazy graph recording
    double graph_host_ms = 0.0;     // host loop while the graph runs
    double graph_tail_ms = 0.0;     // waiting for the graph after the host loop
    double graph_pre_ms = 0.0;      // host work before the replay (GPU idle)
    double graph_post_ms = 0.0;     // host work after the logits are in (GPU idle)
    double graph_moe_host_ms = 0.0; // CPU experts inside the host loop
    double graph_qsa_host_ms = 0.0; // sparse attention inside the host loop
    double graph_wait_moe_ms = 0.0; // GPU time the MoE wait kernels spent polling
    double graph_wait_qsa_ms = 0.0; // ... and the sparse-attention wait kernels
    // Critical path of the graph step, per layer, in microseconds (QWEN4_LAYER_TIMES=1):
    // [0] = replay -> router of layer 0 ready, [i+1] = rows of layer i raised -> router of
    // layer i+1 ready, [N_LAYERS] = rows of the last layer raised -> host loop done.
    double graph_layer_us[64] = {};
    uint64_t graph_promos = 0;
    double graph_promo_wait_ms = 0.0; // waiting for two-step-old swaps at step start
    double promo_pack_ms = 0.0;       // swap thread: packing experts
    double promo_dma_ms = 0.0;        // swap thread: submit -> copy landed, summed
    double promo_queue_ms = 0.0;      // swap thread: memcpy submits
    uint64_t promo_calls = 0, promo_ring = 0, promo_freq = 0, promo_slot = 0, promo_done = 0;
    uint32_t promo_k = 0;             // current promotion threshold (adaptive unless QWEN4_PROMO_K)
    // CPU experts in the decode host loop (graph path), by number of misses in the layer:
    // microseconds of moe_cpu_subset_f32 and how many layers.
    double moe_cpu_us[3] = {0.0, 0.0, 0.0};   // 1 miss, 2 misses, 3 or more
    uint64_t moe_cpu_n[3] = {0, 0, 0};
    // Two-token verification step (MTP) as one command graph, same accounting as the decode graph
    uint64_t verify_steps = 0;
    uint64_t verify_timeouts = 0;
    double verify_pre_ms = 0.0;
    double verify_host_ms = 0.0;
    double verify_tail_ms = 0.0;
    double verify_post_ms = 0.0;
    double verify_moe_host_ms = 0.0;
    double verify_qsa_host_ms = 0.0;
    double verify_wait_moe_ms = 0.0;
    double verify_wait_qsa_ms = 0.0;
    double verify_layer_us[64] = {};
    double verify_pre_ple_ms = 0.0;
    double verify_pre_promo_ms = 0.0;
    double verify_pre_kv_ms = 0.0;
    // QWEN4_QSA_SELFCHECK=1: GPU sparse attention of the verification step against the CPU.
    uint64_t verify_qsa_selfcheck_n = 0;
    double verify_qsa_selfcheck_maxdiff = 0.0;
    double verify_qsa_selfcheck_scale = 0.0;
    uint32_t bridge_errors = 0;
    double bridge_busy_ms = 0.0;
    // Full-pipeline transfer & memory telemetry (always-on, zero-sync scalar counters)
    uint64_t h2d_bytes = 0;
    uint64_t d2h_bytes = 0;
    double h2d_ms = 0.0;
    double d2h_ms = 0.0;
    uint64_t pf_stream_experts = 0;
    uint64_t pf_stream_bytes = 0;
    double pf_stream_ms = 0.0;
    double pf_cpu_moe_ms = 0.0;
    double head_alias_restore_ms = 0.0;
    size_t pinned_host_bytes = 0;
    int32_t kv_grow_pages = 0;
    int32_t kv_grow_max_pages = 0;
    int32_t kv_host_pages = 0;
    int32_t last_ubatch = 0;
};

class Qwen4GpuEngine {
public:
    Qwen4GpuEngine();
    ~Qwen4GpuEngine();
    Qwen4GpuEngine(const Qwen4GpuEngine &) = delete;
    Qwen4GpuEngine & operator=(const Qwen4GpuEngine &) = delete;

    static bool is_available();
    // Default target for callers that do not ask for residuals or a device-side top-5.
    static ForwardCapture no_capture;

    bool init(const Qwen4Weights & weights, const GpuOptions & opts, std::string & err);
    void reset_state(Qwen4State & host_state);
    Qwen4PrefixState save_prefix(const Qwen4State & host_state);
    void restore_prefix(Qwen4State & host_state, const Qwen4PrefixState & prefix);
    void save_pooled_k(const Qwen4State & host_state,
                       std::array<std::vector<uint16_t>, N_QSA_LAYERS> & out);
    void restore_pooled_k(const Qwen4State & host_state,
                          const std::array<std::vector<uint16_t>, N_QSA_LAYERS> & in);
    // Debug snapshots of the trunk after a prompt: device recurrent state, pooled indexer keys,
    // raw tail keys, the host KV cache and the expert-cache residency. Loading one replaces
    // the prompt prefill when iterating on decode.
    bool save_snapshot(std::FILE * f, const Qwen4State & host_state);
    bool load_snapshot(std::FILE * f, Qwen4State & host_state);

    void forward(
        Qwen4State & host_state,
        const int32_t * tokens,
        int32_t n_tokens,
        float * out_logits,
        const DebugDumpOpts * dbg = nullptr,
        ForwardCapture & capture = no_capture);
    void reject_second_token(Qwen4State & host_state);
    void mtp_logits(const float * mixed, float * out_logits);
    // Hands the draft layer's attention history built by the host draft over the prompt to the
    // GPU draft. K/V rows live in VRAM or pinned host pages. The pooled indexer keys and raw
    // keys of the incomplete block live on the device. Call after prefill, before drafting.
    // shared_prefix counts rows from the last successful sync that still belong to this
    // prompt. With the default of zero the caller can supply an unrelated draft state.
    bool mtp_draft_sync(const QsaLayerState & st, int32_t pos, int32_t shared_prefix = 0);
    // Draft from one or two tokens and their trunk residual rows (HC_DIM floats per row).
    // Pass nullptr immediately after verification to reuse its residuals on the device.
    // Returns a proposal id, -1 on failure, or -2 if the step would exceed max_ctx.
    int32_t mtp_draft_step(const int32_t * tokens, const float * residuals,
                           int32_t n_tokens, float * draft_logits_out = nullptr);

    GpuStats stats() const;
    std::string device_name() const;
    std::string pci_address() const;
    uint64_t device_memory_bytes() const;
    void reset_stats();

    // Multimodal 3D interleaved M-RoPE table ([n_cells][3] = {t, h, w}) & decode delta.
    // nullptr / 0 restores exact 1D text-only fast path with zero overhead.
    void set_mrope(const int32_t * host_pos_thw, int32_t n_cells, int32_t delta);
    void clear_mrope();

    // Run VisionEncoder on GPU borrowing d_output alias VRAM (0 persistent VRAM, 0 MoE cache eviction).
    bool encode_vision(const VisionEncoder & enc,
                       const ProcessedMedia & media,
                       std::vector<float> & out_embeds,
                       VisionEncodeStats & vstats,
                       std::string & err);

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

} // namespace qwen4
