#pragma once

#include <cstdint>
#include <string>
#include <vector>

namespace qwen4 {

struct MediaConfig {
    int32_t patch_size = 16;
    int32_t temporal_patch_size = 2;
    int32_t spatial_merge_size = 2;

    // Image pixel budget (Qwen2VLImageProcessorFast)
    int64_t image_min_pixels = 65536;     // 64 vision tokens
    int64_t image_max_pixels = 1048576;   // 1024 vision tokens default (configurable up to 16M)

    // Video sampling & pixel budget (Qwen3VLVideoProcessor)
    double video_fps = 2.0;               // default 2 fps
    int32_t video_min_frames = 4;
    int32_t video_max_frames = 32;        // configurable up to 128+
    int64_t video_min_pixels = 16384;     // per frame min
    int64_t video_max_pixels = 262144;    // per frame max (256 vis tokens / frame pair)
    int64_t video_total_pixels = 2097152; // total video pixel budget (~2048 vis tokens)
};

struct ProcessedMedia {
    bool is_video = false;
    int32_t grid_t = 1;                   // number of temporal pairs (1 for image, T for video)
    int32_t grid_h = 0;                   // height in patches (multiple of spatial_merge_size)
    int32_t grid_w = 0;                   // width in patches (multiple of spatial_merge_size)
    int32_t orig_w = 0;
    int32_t orig_h = 0;
    int32_t resized_w = 0;
    int32_t resized_h = 0;
    int32_t sampled_frames = 1;           // raw sampled frame count before pair-padding
    double source_fps = 0.0;

    // Per temporal pair midpoint timestamps in seconds (size == grid_t, only used for video)
    std::vector<double> timestamps_s;

    // Packed patches for Conv3d(3, 1152, kernel=(2, 16, 16)):
    // Total patches = grid_t * grid_h * grid_w, laid out in spatial-merge-block order per temporal pair.
    // Each patch has 2 * 3 * 16 * 16 = 1536 floats:
    //   [0..767]   = temporal frame 0, planar [C=3][16][16], normalized (rgb/255 - 0.5)/0.5
    //   [768..1535]= temporal frame 1, planar [C=3][16][16], normalized (rgb/255 - 0.5)/0.5
    std::vector<float> patches;

    // Timing breakdown (ms)
    double decode_ms = 0.0;
    double sample_ms = 0.0;
    double preprocess_ms = 0.0;

    int32_t vision_tokens_per_pair() const {
        return (grid_h / 2) * (grid_w / 2);
    }
    int32_t total_vision_tokens() const {
        return grid_t * vision_tokens_per_pair();
    }
};

// Official Qwen2VL/Qwen3VL smart_resize: keeps aspect ratio, aligns to factor (patch*merge=32),
// clamps total pixels to [min_pixels, max_pixels].
void qwen4_smart_resize(int32_t orig_h, int32_t orig_w,
                        int32_t factor, int64_t min_pixels, int64_t max_pixels,
                        int32_t & out_h, int32_t & out_w);

// Process a single image from data URI (base64), local file path, or http(s) URL.
bool process_image_input(const std::string & uri, const MediaConfig & cfg,
                         ProcessedMedia & out, std::string & err);

// Process a video from data URI (base64), local file path, or http(s) URL via ffmpeg/ffprobe.
bool process_video_input(const std::string & uri, const MediaConfig & cfg,
                         ProcessedMedia & out, std::string & err);

// Process an ordered list of video frame URIs (pre-sampled frames) as native paired video.
bool process_video_frames_input(const std::vector<std::string> & frame_uris,
                                double fps_hint,
                                const MediaConfig & cfg,
                                ProcessedMedia & out, std::string & err);

} // namespace qwen4
