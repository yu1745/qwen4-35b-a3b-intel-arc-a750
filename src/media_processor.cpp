#include "media_processor.hpp"

#define STB_IMAGE_IMPLEMENTATION
#define STBI_NO_SIMD
#include "stb/stb_image.h"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <sstream>
#include <unistd.h>

namespace qwen4 {

namespace {

using Clock = std::chrono::steady_clock;

double elapsed_ms(Clock::time_point t0) {
    return std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
}

std::string shell_escape_single(const std::string & s) {
    std::string out = "'";
    for (char c : s) {
        if (c == '\'') out += "'\\''";
        else out.push_back(c);
    }
    out.push_back('\'');
    return out;
}

bool base64_decode(const std::string & in, std::vector<uint8_t> & out) {
    static const std::array<int8_t, 256> kDec = []() {
        std::array<int8_t, 256> t{};
        t.fill(-1);
        for (int i = 0; i < 26; ++i) t['A' + i] = static_cast<int8_t>(i);
        for (int i = 0; i < 26; ++i) t['a' + i] = static_cast<int8_t>(26 + i);
        for (int i = 0; i < 10; ++i) t['0' + i] = static_cast<int8_t>(52 + i);
        t['+'] = 62; t['-'] = 62;
        t['/'] = 63; t['_'] = 63;
        return t;
    }();
    out.clear();
    out.reserve((in.size() * 3) / 4);
    uint32_t val = 0;
    int valb = -8;
    for (unsigned char c : in) {
        if (c == '=' || c == '\n' || c == '\r' || c == ' ' || c == '\t') continue;
        int8_t d = kDec[c];
        if (d < 0) return false;
        val = (val << 6) | static_cast<uint32_t>(d);
        valb += 6;
        if (valb >= 0) {
            out.push_back(static_cast<uint8_t>((val >> valb) & 0xFF));
            valb -= 8;
        }
    }
    return true;
}

bool read_uri_bytes(const std::string & uri, std::vector<uint8_t> & bytes,
                    std::string & ext_hint, std::string & err) {
    if (uri.rfind("data:", 0) == 0) {
        const auto comma = uri.find(',');
        if (comma == std::string::npos) {
            err = "invalid data URI (missing comma)";
            return false;
        }
        const std::string header = uri.substr(5, comma - 5);
        if (header.find("video/mp4") != std::string::npos) ext_hint = ".mp4";
        else if (header.find("video/webm") != std::string::npos) ext_hint = ".webm";
        else if (header.find("video/quicktime") != std::string::npos) ext_hint = ".mov";
        else if (header.find("image/webp") != std::string::npos) ext_hint = ".webp";
        else if (header.find("image/png") != std::string::npos) ext_hint = ".png";
        else if (header.find("image/jpeg") != std::string::npos) ext_hint = ".jpg";
        if (header.find(";base64") != std::string::npos) {
            if (!base64_decode(uri.substr(comma + 1), bytes)) {
                err = "base64 decode failed";
                return false;
            }
            return true;
        }
        const std::string raw = uri.substr(comma + 1);
        bytes.assign(raw.begin(), raw.end());
        return true;
    }
    if (uri.rfind("http://", 0) == 0 || uri.rfind("https://", 0) == 0) {
        const std::string cmd = "curl -fsSL --max-time 30 --max-filesize 268435456 " + shell_escape_single(uri);
        FILE * pipe = popen(cmd.c_str(), "r");
        if (!pipe) {
            err = "failed to spawn curl for URL download";
            return false;
        }
        bytes.clear();
        uint8_t buf[65536];
        size_t n = 0;
        while ((n = std::fread(buf, 1, sizeof(buf), pipe)) > 0) {
            bytes.insert(bytes.end(), buf, buf + n);
            if (bytes.size() > 256ull * 1024 * 1024) {
                pclose(pipe);
                err = "remote media exceeds 256 MiB limit";
                return false;
            }
        }
        int rc = pclose(pipe);
        if (rc != 0 || bytes.empty()) {
            err = "failed to fetch URL: " + uri;
            return false;
        }
        return true;
    }
    std::string path = uri;
    if (path.rfind("file://", 0) == 0) path = path.substr(7);
    std::ifstream in(path, std::ios::binary | std::ios::ate);
    if (!in) {
        err = "cannot open local media file: " + path;
        return false;
    }
    const auto sz = in.tellg();
    if (sz <= 0 || sz > static_cast<std::streampos>(512ll * 1024 * 1024)) {
        err = "local media file empty or too large: " + path;
        return false;
    }
    in.seekg(0);
    bytes.resize(static_cast<size_t>(sz));
    if (!in.read(reinterpret_cast<char *>(bytes.data()), sz)) {
        err = "failed reading local media file: " + path;
        return false;
    }
    ext_hint = std::filesystem::path(path).extension().string();
    return true;
}

// Keys cubic kernel (a = -0.5, matches PIL/PyTorch bicubic)
inline float cubic_weight(float x) {
    x = std::fabs(x);
    if (x < 1.0f) return (1.5f * x - 2.5f) * x * x + 1.0f;
    if (x < 2.0f) return ((-0.5f * x + 2.5f) * x - 4.0f) * x + 2.0f;
    return 0.0f;
}

// Separable bicubic resize RGB24 [src_h, src_w, 3] -> [dst_h, dst_w, 3] float in [0, 255]
void resize_bicubic_rgb(const uint8_t * src, int32_t src_h, int32_t src_w,
                        float * dst, int32_t dst_h, int32_t dst_w) {
    if (src_h == dst_h && src_w == dst_w) {
        const size_t n = static_cast<size_t>(dst_h) * dst_w * 3;
        for (size_t i = 0; i < n; ++i) dst[i] = static_cast<float>(src[i]);
        return;
    }
    std::vector<float> tmp(static_cast<size_t>(src_h) * dst_w * 3);
    const float scale_x = static_cast<float>(src_w) / static_cast<float>(dst_w);
    const float scale_y = static_cast<float>(src_h) / static_cast<float>(dst_h);

    // Precompute X taps
    struct Tap4 { int32_t idx[4]; float w[4]; };
    std::vector<Tap4> tx(dst_w);
    for (int32_t x = 0; x < dst_w; ++x) {
        const float cx = (static_cast<float>(x) + 0.5f) * scale_x - 0.5f;
        const int32_t ix = static_cast<int32_t>(std::floor(cx));
        float sum = 0.0f;
        for (int k = 0; k < 4; ++k) {
            int32_t p = std::clamp(ix - 1 + k, 0, src_w - 1);
            float w = cubic_weight(cx - static_cast<float>(ix - 1 + k));
            tx[x].idx[k] = p;
            tx[x].w[k] = w;
            sum += w;
        }
        const float inv = (sum != 0.0f) ? (1.0f / sum) : 1.0f;
        for (int k = 0; k < 4; ++k) tx[x].w[k] *= inv;
    }

    // Horizontal pass
    for (int32_t y = 0; y < src_h; ++y) {
        const uint8_t * row = src + static_cast<size_t>(y) * src_w * 3;
        float * out_row = tmp.data() + static_cast<size_t>(y) * dst_w * 3;
        for (int32_t x = 0; x < dst_w; ++x) {
            float r = 0.0f, g = 0.0f, b = 0.0f;
            for (int k = 0; k < 4; ++k) {
                const uint8_t * p = row + static_cast<size_t>(tx[x].idx[k]) * 3;
                const float w = tx[x].w[k];
                r += w * p[0];
                g += w * p[1];
                b += w * p[2];
            }
            out_row[x * 3 + 0] = r;
            out_row[x * 3 + 1] = g;
            out_row[x * 3 + 2] = b;
        }
    }

    // Vertical pass
    for (int32_t y = 0; y < dst_h; ++y) {
        const float cy = (static_cast<float>(y) + 0.5f) * scale_y - 0.5f;
        const int32_t iy = static_cast<int32_t>(std::floor(cy));
        int32_t idx[4];
        float w[4];
        float sum = 0.0f;
        for (int k = 0; k < 4; ++k) {
            idx[k] = std::clamp(iy - 1 + k, 0, src_h - 1);
            w[k] = cubic_weight(cy - static_cast<float>(iy - 1 + k));
            sum += w[k];
        }
        const float inv = (sum != 0.0f) ? (1.0f / sum) : 1.0f;
        for (int k = 0; k < 4; ++k) w[k] *= inv;

        float * out_row = dst + static_cast<size_t>(y) * dst_w * 3;
        const float * r0 = tmp.data() + static_cast<size_t>(idx[0]) * dst_w * 3;
        const float * r1 = tmp.data() + static_cast<size_t>(idx[1]) * dst_w * 3;
        const float * r2 = tmp.data() + static_cast<size_t>(idx[2]) * dst_w * 3;
        const float * r3 = tmp.data() + static_cast<size_t>(idx[3]) * dst_w * 3;
        const int32_t n3 = dst_w * 3;
        for (int32_t i = 0; i < n3; ++i) {
            float v = w[0] * r0[i] + w[1] * r1[i] + w[2] * r2[i] + w[3] * r3[i];
            out_row[i] = std::clamp(v, 0.0f, 255.0f);
        }
    }
}

// Pack a temporal pair of resized RGB float frames (f0, f1) into Qwen4 spatial-merge-block patch order.
// Output slice has grid_h * grid_w * (2 * 3 * P * P) floats:
// For each patch: [t0: C0(P*P), C1(P*P), C2(P*P), t1: C0(P*P), C1(P*P), C2(P*P)]
void pack_frame_pair_patches(const float * f0_rgb, const float * f1_rgb,
                             int32_t H, int32_t W,
                             int32_t P, int32_t M,
                             float * dst) {
    const int32_t grid_h = H / P;
    const int32_t grid_w = W / P;
    const int32_t bh = grid_h / M;
    const int32_t bw = grid_w / M;
    const int32_t patch_plane = P * P;
    const int32_t frame_vals = 3 * patch_plane;
    const int32_t patch_vals = 2 * frame_vals;

    size_t patch_idx = 0;
    for (int32_t br = 0; br < bh; ++br) {
        for (int32_t bc = 0; bc < bw; ++bc) {
            for (int32_t ir = 0; ir < M; ++ir) {
                for (int32_t ic = 0; ic < M; ++ic) {
                    const int32_t pr = br * M + ir;
                    const int32_t pc = bc * M + ic;
                    float * out = dst + patch_idx * patch_vals;
                    for (int32_t py = 0; py < P; ++py) {
                        const int32_t y = pr * P + py;
                        const float * row0 = f0_rgb + (static_cast<size_t>(y) * W + pc * P) * 3;
                        const float * row1 = f1_rgb + (static_cast<size_t>(y) * W + pc * P) * 3;
                        for (int32_t px = 0; px < P; ++px) {
                            const int32_t off = py * P + px;
                            // Normalize: (rgb / 255.0 - 0.5) / 0.5 = rgb / 127.5 - 1.0
                            out[0 * patch_plane + off] = row0[px * 3 + 0] * (1.0f / 127.5f) - 1.0f;
                            out[1 * patch_plane + off] = row0[px * 3 + 1] * (1.0f / 127.5f) - 1.0f;
                            out[2 * patch_plane + off] = row0[px * 3 + 2] * (1.0f / 127.5f) - 1.0f;
                            out[frame_vals + 0 * patch_plane + off] = row1[px * 3 + 0] * (1.0f / 127.5f) - 1.0f;
                            out[frame_vals + 1 * patch_plane + off] = row1[px * 3 + 1] * (1.0f / 127.5f) - 1.0f;
                            out[frame_vals + 2 * patch_plane + off] = row1[px * 3 + 2] * (1.0f / 127.5f) - 1.0f;
                        }
                    }
                    ++patch_idx;
                }
            }
        }
    }
}

bool decode_image_bytes_rgb(const std::vector<uint8_t> & bytes,
                            std::vector<uint8_t> & rgb,
                            int32_t & w, int32_t & h,
                            std::string & err) {
    int iw = 0, ih = 0, comp = 0;
    unsigned char * img = stbi_load_from_memory(bytes.data(), static_cast<int>(bytes.size()), &iw, &ih, &comp, 3);
    if (img && iw > 0 && ih > 0) {
        w = iw;
        h = ih;
        rgb.assign(img, img + static_cast<size_t>(iw) * ih * 3);
        stbi_image_free(img);
        return true;
    }
    // Fallback to ffmpeg for WebP / AVIF / HEIC
    std::string tmp = "/tmp/qwen4_img_" + std::to_string(getpid()) + "_" +
                      std::to_string(Clock::now().time_since_epoch().count()) + ".bin";
    {
        std::ofstream out(tmp, std::ios::binary);
        out.write(reinterpret_cast<const char *>(bytes.data()), static_cast<std::streamsize>(bytes.size()));
    }
    struct TmpCleanup { std::string p; ~TmpCleanup() { std::remove(p.c_str()); } } cleaner{tmp};

    // Probe dimensions
    std::string probe_cmd = "ffprobe -v error -select_streams v:0 -show_entries stream=width,height -of csv=p=0:s=x " +
                            shell_escape_single(tmp);
    FILE * pp = popen(probe_cmd.c_str(), "r");
    if (!pp) { err = "image decode failed (stb_image + ffprobe)"; return false; }
    char line[128] = {};
    if (!std::fgets(line, sizeof(line), pp)) { pclose(pp); err = "ffprobe failed on image"; return false; }
    pclose(pp);
    if (std::sscanf(line, "%dx%d", &w, &h) != 2 || w <= 0 || h <= 0) {
        err = "cannot parse image dimensions";
        return false;
    }
    std::string dec_cmd = "ffmpeg -v error -i " + shell_escape_single(tmp) + " -f rawvideo -pix_fmt rgb24 -vframes 1 -";
    FILE * dp = popen(dec_cmd.c_str(), "r");
    if (!dp) { err = "ffmpeg image decode failed"; return false; }
    const size_t need = static_cast<size_t>(w) * h * 3;
    rgb.resize(need);
    size_t got = std::fread(rgb.data(), 1, need, dp);
    pclose(dp);
    if (got != need) {
        err = "ffmpeg short read decoding image";
        return false;
    }
    return true;
}

} // namespace

void qwen4_smart_resize(int32_t orig_h, int32_t orig_w,
                        int32_t factor, int64_t min_pixels, int64_t max_pixels,
                        int32_t & out_h, int32_t & out_w) {
    int32_t h_bar = std::max(factor, static_cast<int32_t>(std::llround(static_cast<double>(orig_h) / factor)) * factor);
    int32_t w_bar = std::max(factor, static_cast<int32_t>(std::llround(static_cast<double>(orig_w) / factor)) * factor);
    const int64_t area = static_cast<int64_t>(h_bar) * w_bar;
    if (area > max_pixels) {
        const double beta = std::sqrt(static_cast<double>(orig_h) * orig_w / static_cast<double>(max_pixels));
        h_bar = std::max(factor, static_cast<int32_t>(std::floor(orig_h / beta / factor)) * factor);
        w_bar = std::max(factor, static_cast<int32_t>(std::floor(orig_w / beta / factor)) * factor);
    } else if (area < min_pixels) {
        const double beta = std::sqrt(static_cast<double>(min_pixels) / (static_cast<double>(orig_h) * orig_w));
        h_bar = std::max(factor, static_cast<int32_t>(std::ceil(orig_h * beta / factor)) * factor);
        w_bar = std::max(factor, static_cast<int32_t>(std::ceil(orig_w * beta / factor)) * factor);
    }
    out_h = h_bar;
    out_w = w_bar;
}

bool process_image_input(const std::string & uri, const MediaConfig & cfg,
                         ProcessedMedia & out, std::string & err) {
    out = ProcessedMedia{};
    out.is_video = false;

    const auto t_dec0 = Clock::now();
    std::vector<uint8_t> raw_bytes;
    std::string ext;
    if (!read_uri_bytes(uri, raw_bytes, ext, err)) return false;

    std::vector<uint8_t> rgb;
    int32_t w = 0, h = 0;
    if (!decode_image_bytes_rgb(raw_bytes, rgb, w, h, err)) return false;
    out.decode_ms = elapsed_ms(t_dec0);

    const auto t_pre0 = Clock::now();
    const int32_t factor = cfg.patch_size * cfg.spatial_merge_size;
    int32_t rh = 0, rw = 0;
    qwen4_smart_resize(h, w, factor, cfg.image_min_pixels, cfg.image_max_pixels, rh, rw);

    std::vector<float> resized(static_cast<size_t>(rh) * rw * 3);
    resize_bicubic_rgb(rgb.data(), h, w, resized.data(), rh, rw);

    out.orig_w = w;
    out.orig_h = h;
    out.resized_w = rw;
    out.resized_h = rh;
    out.grid_t = 1;
    out.grid_h = rh / cfg.patch_size;
    out.grid_w = rw / cfg.patch_size;
    out.sampled_frames = 1;

    const size_t patch_vals = static_cast<size_t>(2) * 3 * cfg.patch_size * cfg.patch_size;
    out.patches.resize(static_cast<size_t>(out.grid_h) * out.grid_w * patch_vals);
    // Image duplicates single frame across temporal_patch_size = 2
    pack_frame_pair_patches(resized.data(), resized.data(), rh, rw,
                            cfg.patch_size, cfg.spatial_merge_size, out.patches.data());
    out.preprocess_ms = elapsed_ms(t_pre0);
    return true;
}

bool process_video_input(const std::string & uri, const MediaConfig & cfg,
                         ProcessedMedia & out, std::string & err) {
    out = ProcessedMedia{};
    out.is_video = true;

    const auto t_dec0 = Clock::now();
    std::string input_path;
    std::string tmp_file;
    struct TmpCleanup { std::string p; ~TmpCleanup() { if (!p.empty()) std::remove(p.c_str()); } } cleaner;

    if (uri.rfind("data:", 0) == 0 || uri.rfind("http://", 0) == 0 || uri.rfind("https://", 0) == 0) {
        std::vector<uint8_t> bytes;
        std::string ext = ".mp4";
        if (!read_uri_bytes(uri, bytes, ext, err)) return false;
        if (ext.empty()) ext = ".mp4";
        tmp_file = "/tmp/qwen4_vid_" + std::to_string(getpid()) + "_" +
                   std::to_string(Clock::now().time_since_epoch().count()) + ext;
        cleaner.p = tmp_file;
        std::ofstream f(tmp_file, std::ios::binary);
        f.write(reinterpret_cast<const char *>(bytes.data()), static_cast<std::streamsize>(bytes.size()));
        if (!f) { err = "failed writing temporary video file"; return false; }
        input_path = tmp_file;
    } else {
        input_path = uri;
        if (input_path.rfind("file://", 0) == 0) input_path = input_path.substr(7);
        if (!std::filesystem::exists(input_path)) {
            err = "video file not found: " + input_path;
            return false;
        }
    }

    // Probe video metadata: width, height, r_frame_rate, duration, nb_frames
    const std::string probe_cmd =
        "ffprobe -v error -select_streams v:0 "
        "-show_entries stream=width,height,r_frame_rate,avg_frame_rate,nb_frames,duration "
        "-show_entries format=duration -of default=noprint_wrappers=1 " +
        shell_escape_single(input_path);
    FILE * pp = popen(probe_cmd.c_str(), "r");
    if (!pp) { err = "failed to run ffprobe on video"; return false; }
    int32_t orig_w = 0, orig_h = 0;
    double src_fps = 0.0, duration = 0.0;
    int64_t nb_frames = 0;
    char buf[256];
    while (std::fgets(buf, sizeof(buf), pp)) {
        std::string line(buf);
        while (!line.empty() && (line.back() == '\n' || line.back() == '\r')) line.pop_back();
        auto eq = line.find('=');
        if (eq == std::string::npos) continue;
        std::string k = line.substr(0, eq), v = line.substr(eq + 1);
        if (v == "N/A" || v.empty()) continue;
        if (k == "width") orig_w = std::atoi(v.c_str());
        else if (k == "height") orig_h = std::atoi(v.c_str());
        else if (k == "nb_frames") nb_frames = std::atoll(v.c_str());
        else if (k == "duration") {
            double d = std::atof(v.c_str());
            if (d > 0.0 && duration <= 0.0) duration = d;
        } else if ((k == "avg_frame_rate" || k == "r_frame_rate") && src_fps <= 0.0) {
            auto sl = v.find('/');
            if (sl != std::string::npos) {
                double num = std::atof(v.substr(0, sl).c_str());
                double den = std::atof(v.substr(sl + 1).c_str());
                if (den > 0.0 && num > 0.0) src_fps = num / den;
            } else {
                src_fps = std::atof(v.c_str());
            }
        }
    }
    pclose(pp);
    if (orig_w <= 0 || orig_h <= 0) {
        err = "ffprobe could not determine video dimensions";
        return false;
    }
    if (src_fps <= 0.0 || src_fps > 240.0) src_fps = 24.0;
    if (duration <= 0.0 && nb_frames > 0) duration = static_cast<double>(nb_frames) / src_fps;
    if (duration <= 0.0) duration = 1.0;

    // Determine target frame count (matching Qwen3VLVideoProcessor sampling)
    const auto t_samp0 = Clock::now();
    const double req_fps = std::max(0.1, cfg.video_fps);
    int32_t target_frames = static_cast<int32_t>(std::round(duration * req_fps));
    target_frames = std::clamp(target_frames, std::max(2, cfg.video_min_frames), std::max(2, cfg.video_max_frames));
    // Ensure even count for temporal_patch_size = 2 (or pad last frame later)
    const double eff_fps = (duration > 0.0) ? (static_cast<double>(target_frames) / duration) : req_fps;

    // Compute per-frame resized dimensions under total_pixels budget
    const int32_t factor = cfg.patch_size * cfg.spatial_merge_size;
    const int32_t est_pairs = (target_frames + 1) / 2;
    const int64_t per_frame_budget = std::min(
        cfg.video_max_pixels,
        std::max(cfg.video_min_pixels, cfg.video_total_pixels / std::max(1, est_pairs)));
    int32_t rh = 0, rw = 0;
    qwen4_smart_resize(orig_h, orig_w, factor, cfg.video_min_pixels, per_frame_budget, rh, rw);
    out.sample_ms = elapsed_ms(t_samp0);

    // Decode & bicubic-resize directly via ffmpeg pipe into raw RGB24 frames (zero disk temp frames)
    std::ostringstream cmd;
    cmd << "ffmpeg -v error -i " << shell_escape_single(input_path)
        << " -vf " << shell_escape_single("fps=" + std::to_string(eff_fps) + ",scale=" +
                                          std::to_string(rw) + ":" + std::to_string(rh) + ":flags=bicubic")
        << " -frames:v " << cfg.video_max_frames
        << " -f rawvideo -pix_fmt rgb24 -";

    FILE * dp = popen(cmd.str().c_str(), "r");
    if (!dp) { err = "failed to spawn ffmpeg video decoder"; return false; }

    const size_t frame_bytes = static_cast<size_t>(rw) * rh * 3;
    std::vector<std::vector<uint8_t>> frames;
    while (static_cast<int32_t>(frames.size()) < cfg.video_max_frames) {
        std::vector<uint8_t> f(frame_bytes);
        size_t got = 0;
        while (got < frame_bytes) {
            size_t n = std::fread(f.data() + got, 1, frame_bytes - got, dp);
            if (n == 0) break;
            got += n;
        }
        if (got < frame_bytes) break;
        frames.push_back(std::move(f));
    }
    pclose(dp);
    out.decode_ms = elapsed_ms(t_dec0) - out.sample_ms;

    if (frames.empty()) {
        err = "ffmpeg decoded 0 video frames";
        return false;
    }

    const auto t_pre0 = Clock::now();
    out.orig_w = orig_w;
    out.orig_h = orig_h;
    out.resized_w = rw;
    out.resized_h = rh;
    out.source_fps = src_fps;
    out.sampled_frames = static_cast<int32_t>(frames.size());

    // Exact per-frame timestamps before pair-padding
    std::vector<double> raw_ts(frames.size());
    for (size_t i = 0; i < frames.size(); ++i) {
        raw_ts[i] = (frames.size() == 1) ? 0.0
                  : (static_cast<double>(i) + 0.5) / eff_fps;
        if (raw_ts[i] > duration) raw_ts[i] = duration;
    }

    // Official rule: if frame count is odd, repeat last frame so len % temporal_patch_size == 0
    if (frames.size() % 2 != 0) {
        frames.push_back(frames.back());
        raw_ts.push_back(raw_ts.back());
    }

    const int32_t grid_t = static_cast<int32_t>(frames.size() / 2);
    out.grid_t = grid_t;
    out.grid_h = rh / cfg.patch_size;
    out.grid_w = rw / cfg.patch_size;
    out.timestamps_s.resize(grid_t);

    const size_t patches_per_pair = static_cast<size_t>(out.grid_h) * out.grid_w;
    const size_t patch_vals = static_cast<size_t>(2) * 3 * cfg.patch_size * cfg.patch_size;
    out.patches.resize(static_cast<size_t>(grid_t) * patches_per_pair * patch_vals);

    std::vector<float> f0(frame_bytes), f1(frame_bytes);
    for (int32_t t = 0; t < grid_t; ++t) {
        // Midpoint timestamp matching processing_qwen4.py _calculate_timestamps
        out.timestamps_s[t] = 0.5 * (raw_ts[2 * t] + raw_ts[2 * t + 1]);
        const uint8_t * p0 = frames[2 * t].data();
        const uint8_t * p1 = frames[2 * t + 1].data();
        for (size_t i = 0; i < frame_bytes; ++i) {
            f0[i] = static_cast<float>(p0[i]);
            f1[i] = static_cast<float>(p1[i]);
        }
        pack_frame_pair_patches(f0.data(), f1.data(), rh, rw,
                                cfg.patch_size, cfg.spatial_merge_size,
                                out.patches.data() + static_cast<size_t>(t) * patches_per_pair * patch_vals);
    }
    out.preprocess_ms = elapsed_ms(t_pre0);
    return true;
}

bool process_video_frames_input(const std::vector<std::string> & frame_uris,
                                double fps_hint,
                                const MediaConfig & cfg,
                                ProcessedMedia & out, std::string & err) {
    out = ProcessedMedia{};
    out.is_video = true;
    if (frame_uris.empty()) {
        err = "empty video frames list";
        return false;
    }

    const auto t_dec0 = Clock::now();
    std::vector<std::vector<uint8_t>> raw_frames;
    std::vector<std::pair<int32_t, int32_t>> dims;
    const size_t max_take = std::min<size_t>(frame_uris.size(), static_cast<size_t>(std::max(2, cfg.video_max_frames)));
    // Uniformly subsample if caller gave more frames than video_max_frames
    std::vector<size_t> pick;
    pick.reserve(max_take);
    if (frame_uris.size() <= max_take) {
        for (size_t i = 0; i < frame_uris.size(); ++i) pick.push_back(i);
    } else {
        for (size_t i = 0; i < max_take; ++i) {
            pick.push_back(static_cast<size_t>(std::llround(
                static_cast<double>(i) * (frame_uris.size() - 1) / (max_take - 1))));
        }
    }

    for (size_t idx : pick) {
        std::vector<uint8_t> bytes, rgb;
        std::string ext;
        int32_t w = 0, h = 0;
        if (!read_uri_bytes(frame_uris[idx], bytes, ext, err)) return false;
        if (!decode_image_bytes_rgb(bytes, rgb, w, h, err)) return false;
        raw_frames.push_back(std::move(rgb));
        dims.push_back({w, h});
    }
    out.decode_ms = elapsed_ms(t_dec0);

    const auto t_pre0 = Clock::now();
    const int32_t orig_w = dims[0].first;
    const int32_t orig_h = dims[0].second;
    const double fps = (fps_hint > 0.0) ? fps_hint : std::max(0.1, cfg.video_fps);
    const int32_t factor = cfg.patch_size * cfg.spatial_merge_size;
    const int32_t est_pairs = static_cast<int32_t>((raw_frames.size() + 1) / 2);
    const int64_t per_frame_budget = std::min(
        cfg.video_max_pixels,
        std::max(cfg.video_min_pixels, cfg.video_total_pixels / std::max(1, est_pairs)));
    int32_t rh = 0, rw = 0;
    qwen4_smart_resize(orig_h, orig_w, factor, cfg.video_min_pixels, per_frame_budget, rh, rw);

    std::vector<std::vector<float>> resized(raw_frames.size());
    std::vector<double> raw_ts(raw_frames.size());
    for (size_t i = 0; i < raw_frames.size(); ++i) {
        resized[i].resize(static_cast<size_t>(rh) * rw * 3);
        resize_bicubic_rgb(raw_frames[i].data(), dims[i].second, dims[i].first, resized[i].data(), rh, rw);
        raw_ts[i] = static_cast<double>(pick[i]) / fps;
    }
    out.orig_w = orig_w;
    out.orig_h = orig_h;
    out.resized_w = rw;
    out.resized_h = rh;
    out.source_fps = fps;
    out.sampled_frames = static_cast<int32_t>(raw_frames.size());

    if (resized.size() % 2 != 0) {
        resized.push_back(resized.back());
        raw_ts.push_back(raw_ts.back());
    }

    const int32_t grid_t = static_cast<int32_t>(resized.size() / 2);
    out.grid_t = grid_t;
    out.grid_h = rh / cfg.patch_size;
    out.grid_w = rw / cfg.patch_size;
    out.timestamps_s.resize(grid_t);

    const size_t patches_per_pair = static_cast<size_t>(out.grid_h) * out.grid_w;
    const size_t patch_vals = static_cast<size_t>(2) * 3 * cfg.patch_size * cfg.patch_size;
    out.patches.resize(static_cast<size_t>(grid_t) * patches_per_pair * patch_vals);

    for (int32_t t = 0; t < grid_t; ++t) {
        out.timestamps_s[t] = 0.5 * (raw_ts[2 * t] + raw_ts[2 * t + 1]);
        pack_frame_pair_patches(resized[2 * t].data(), resized[2 * t + 1].data(), rh, rw,
                                cfg.patch_size, cfg.spatial_merge_size,
                                out.patches.data() + static_cast<size_t>(t) * patches_per_pair * patch_vals);
    }
    out.preprocess_ms = elapsed_ms(t_pre0);
    return true;
}

} // namespace qwen4
