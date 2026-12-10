#pragma once

#include "media_processor.hpp"

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace qwen4 {

struct VisionConfig {
    int32_t patch_size = 16;
    int32_t temporal_patch_size = 2;
    int32_t spatial_merge_size = 2;
    int32_t embed_dim = 1152;
    int32_t ffn_dim = 4304;
    int32_t depth = 27;
    int32_t num_heads = 16;
    int32_t out_dim = 2048;
    int32_t pos_embed_count = 2304; // 48 * 48
    int32_t pos_grid_side = 48;
    float ln_eps = 1e-6f;
    float rope_theta = 10000.0f;
};

struct VisionEncodeStats {
    double encode_ms = 0.0;
    double h2d_ms = 0.0;
    double d2h_ms = 0.0;
    uint64_t h2d_bytes = 0;
    uint64_t d2h_bytes = 0;
    int32_t total_patches = 0;
    int32_t vision_tokens = 0;
    bool used_gpu = false;
};

class VisionEncoder {
public:
    VisionEncoder();
    ~VisionEncoder();
    VisionEncoder(const VisionEncoder &) = delete;
    VisionEncoder & operator=(const VisionEncoder &) = delete;

    // Memory-map mmproj GGUF header and tensor index only (0 VRAM, ~0 RSS).
    bool load(const std::string & mmproj_path, std::string & err);
    void unload();

    bool is_loaded() const;
    std::string path() const;
    const VisionConfig & config() const;

    // Encode a ProcessedMedia (image or paired video) into [vision_tokens, 2048] float32 embeddings.
    // When sycl_queue_ptr != nullptr and scratch_vram != nullptr (>= 280 MiB), runs on Arc GPU
    // using layer-streaming double-buffered BF16 oneMKL XMX GEMM with zero persistent VRAM.
    // Otherwise falls back to OpenMP CPU execution.
    bool encode(const ProcessedMedia & media,
                void * sycl_queue_ptr,
                void * scratch_vram,
                size_t scratch_bytes,
                std::vector<float> & out_embeds,
                VisionEncodeStats & stats,
                std::string & err) const;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

// Auto-discover mmproj*.gguf near model_path or inside models_dir.
std::string discover_mmproj_path(const std::string & model_path, const std::string & models_dir);

} // namespace qwen4
