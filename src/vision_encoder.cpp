#include "vision_encoder.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <fcntl.h>
#include <filesystem>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#include <unordered_map>

#ifdef QWEN4_ENABLE_SYCL
#include <sycl/sycl.hpp>
#include <oneapi/mkl.hpp>
#endif

namespace qwen4 {

namespace {

using Clock = std::chrono::steady_clock;

double elapsed_ms(Clock::time_point t0) {
    return std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
}

inline uint16_t f32_to_bf16(float f) {
    uint32_t u;
    std::memcpy(&u, &f, 4);
    if ((u & 0x7fffffffu) > 0x7f800000u) return static_cast<uint16_t>((u >> 16) | 0x40u);
    u += 0x7fffu + ((u >> 16) & 1u);
    return static_cast<uint16_t>(u >> 16);
}

inline float bf16_to_f32(uint16_t b) {
    uint32_t u = static_cast<uint32_t>(b) << 16;
    float f;
    std::memcpy(&f, &u, 4);
    return f;
}

inline float f16_to_f32(uint16_t h) {
    uint32_t sign = (static_cast<uint32_t>(h) & 0x8000u) << 16;
    uint32_t exp = (h >> 10) & 0x1fu;
    uint32_t mant = h & 0x3ffu;
    uint32_t u = 0;
    if (exp == 0) {
        if (mant == 0) u = sign;
        else {
            exp = 1;
            while ((mant & 0x400u) == 0) { mant <<= 1; --exp; }
            mant &= 0x3ffu;
            u = sign | ((exp + 112) << 23) | (mant << 13);
        }
    } else if (exp == 31) {
        u = sign | 0x7f800000u | (mant << 13);
    } else {
        u = sign | ((exp + 112) << 23) | (mant << 13);
    }
    float f;
    std::memcpy(&f, &u, 4);
    return f;
}

struct TensorRef {
    const uint8_t * data = nullptr;
    uint32_t type = 0; // 0=F32, 1=F16, 30=BF16
    uint64_t dims[4] = {1, 1, 1, 1};
    uint32_t ndims = 0;
    size_t nbytes = 0;
};

// Convert any F32/F16/BF16 tensor to BF16 vector on host
void convert_to_bf16(const TensorRef & t, std::vector<uint16_t> & dst) {
    const size_t n = static_cast<size_t>(t.dims[0]) * t.dims[1] * t.dims[2] * t.dims[3];
    dst.resize(n);
    if (t.type == 30) {
        std::memcpy(dst.data(), t.data, n * sizeof(uint16_t));
    } else if (t.type == 0) {
        const float * src = reinterpret_cast<const float *>(t.data);
        for (size_t i = 0; i < n; ++i) dst[i] = f32_to_bf16(src[i]);
    } else if (t.type == 1) {
        const uint16_t * src = reinterpret_cast<const uint16_t *>(t.data);
        for (size_t i = 0; i < n; ++i) dst[i] = f32_to_bf16(f16_to_f32(src[i]));
    }
}

void convert_to_f32(const TensorRef & t, std::vector<float> & dst) {
    const size_t n = static_cast<size_t>(t.dims[0]) * t.dims[1] * t.dims[2] * t.dims[3];
    dst.resize(n);
    if (t.type == 0) {
        std::memcpy(dst.data(), t.data, n * sizeof(float));
    } else if (t.type == 30) {
        const uint16_t * src = reinterpret_cast<const uint16_t *>(t.data);
        for (size_t i = 0; i < n; ++i) dst[i] = bf16_to_f32(src[i]);
    } else if (t.type == 1) {
        const uint16_t * src = reinterpret_cast<const uint16_t *>(t.data);
        for (size_t i = 0; i < n; ++i) dst[i] = f16_to_f32(src[i]);
    }
}

// Precompute 2D bilinear interpolation taps & weights (align_corners=True, spatial-merge-block order)
// Matches transformers vision_utils.get_vision_interpolation_indices_and_weights exactly.
void build_pos_interp(int32_t grid_h, int32_t grid_w, int32_t merge, int32_t side,
                      std::vector<int32_t> & indices4, std::vector<float> & weights4) {
    const int32_t n = grid_h * grid_w;
    indices4.resize(static_cast<size_t>(n) * 4);
    weights4.resize(static_cast<size_t>(n) * 4);
    const int32_t bh = grid_h / merge;
    const int32_t bw = grid_w / merge;

    int32_t idx = 0;
    for (int32_t br = 0; br < bh; ++br) {
        for (int32_t bc = 0; bc < bw; ++bc) {
            for (int32_t ir = 0; ir < merge; ++ir) {
                for (int32_t ic = 0; ic < merge; ++ic) {
                    const int32_t r = br * merge + ir;
                    const int32_t c = bc * merge + ic;
                    const float fy = (grid_h > 1) ? (static_cast<float>(r) * (side - 1) / (grid_h - 1)) : 0.0f;
                    const float fx = (grid_w > 1) ? (static_cast<float>(c) * (side - 1) / (grid_w - 1)) : 0.0f;
                    const int32_t y0 = static_cast<int32_t>(std::floor(fy));
                    const int32_t x0 = static_cast<int32_t>(std::floor(fx));
                    const int32_t y1 = std::min(y0 + 1, side - 1);
                    const int32_t x1 = std::min(x0 + 1, side - 1);
                    const float wy = fy - y0;
                    const float wx = fx - x0;

                    indices4[idx * 4 + 0] = y0 * side + x0;
                    indices4[idx * 4 + 1] = y0 * side + x1;
                    indices4[idx * 4 + 2] = y1 * side + x0;
                    indices4[idx * 4 + 3] = y1 * side + x1;

                    weights4[idx * 4 + 0] = (1.0f - wy) * (1.0f - wx);
                    weights4[idx * 4 + 1] = (1.0f - wy) * wx;
                    weights4[idx * 4 + 2] = wy * (1.0f - wx);
                    weights4[idx * 4 + 3] = wy * wx;
                    ++idx;
                }
            }
        }
    }
}

// Precompute 2D axial vision RoPE cos/sin for one frame (grid_h * grid_w patches, spatial-merge-block order).
// For head_dim=72, spatial_dim=36: cos/sin have 36 floats per patch: [0..17]=h_angles, [18..35]=w_angles.
void build_vision_rope_cos_sin(int32_t grid_h, int32_t grid_w, int32_t merge,
                               int32_t head_dim, float theta,
                               std::vector<float> & cos_tab, std::vector<float> & sin_tab) {
    const int32_t spatial_dim = head_dim / 2; // 36
    const int32_t half_sp = spatial_dim / 2;  // 18
    std::vector<float> inv_freq(half_sp);
    for (int32_t k = 0; k < half_sp; ++k) {
        inv_freq[k] = 1.0f / std::pow(theta, static_cast<float>(2 * k) / static_cast<float>(spatial_dim));
    }

    const int32_t n = grid_h * grid_w;
    cos_tab.resize(static_cast<size_t>(n) * spatial_dim);
    sin_tab.resize(static_cast<size_t>(n) * spatial_dim);

    const int32_t bh = grid_h / merge;
    const int32_t bw = grid_w / merge;
    int32_t idx = 0;
    for (int32_t br = 0; br < bh; ++br) {
        for (int32_t bc = 0; bc < bw; ++bc) {
            for (int32_t ir = 0; ir < merge; ++ir) {
                for (int32_t ic = 0; ic < merge; ++ic) {
                    const float r = static_cast<float>(br * merge + ir);
                    const float c = static_cast<float>(bc * merge + ic);
                    float * cp = cos_tab.data() + static_cast<size_t>(idx) * spatial_dim;
                    float * sp = sin_tab.data() + static_cast<size_t>(idx) * spatial_dim;
                    for (int32_t k = 0; k < half_sp; ++k) {
                        const float ah = r * inv_freq[k];
                        const float aw = c * inv_freq[k];
                        cp[k] = std::cos(ah);
                        sp[k] = std::sin(ah);
                        cp[half_sp + k] = std::cos(aw);
                        sp[half_sp + k] = std::sin(aw);
                    }
                    ++idx;
                }
            }
        }
    }
}

size_t align_up(size_t v, size_t a) {
    return (v + a - 1) & ~(a - 1);
}

} // namespace

struct VisionEncoder::Impl {
    std::string path;
    int fd = -1;
    uint8_t * mmap_base = nullptr;
    size_t mmap_size = 0;
    VisionConfig cfg;
    std::unordered_map<std::string, TensorRef> tensors;

    // Pre-packed small host tensors (loaded on load() - ~15 MB total, 0 VRAM)
    std::vector<uint16_t> patch_w_bf16; // [1152, 1536] combined t0 + t1
    std::vector<float> patch_b_f32;     // [1152]
    std::vector<float> pos_embd_f32;    // [2304, 1152]
    std::vector<float> post_ln_w, post_ln_b;
    std::vector<uint16_t> mm0_w_bf16, mm2_w_bf16;
    std::vector<float> mm0_b_f32, mm2_b_f32;

    struct LayerHost {
        const TensorRef * qkv_w = nullptr;
        const TensorRef * o_w = nullptr;
        const TensorRef * up_w = nullptr;
        const TensorRef * down_w = nullptr;
        std::vector<float> ln1_w, ln1_b, ln2_w, ln2_b;
        std::vector<float> qkv_b, o_b, up_b, down_b;
    };
    std::vector<LayerHost> layers;

    ~Impl() { close(); }

    void close() {
        if (mmap_base && mmap_base != MAP_FAILED) {
            munmap(mmap_base, mmap_size);
        }
        mmap_base = nullptr;
        mmap_size = 0;
        if (fd >= 0) ::close(fd);
        fd = -1;
        tensors.clear();
        layers.clear();
        patch_w_bf16.clear();
        pos_embd_f32.clear();
        mm0_w_bf16.clear();
        mm2_w_bf16.clear();
        path.clear();
    }

    const TensorRef * find(const std::string & name) const {
        auto it = tensors.find(name);
        return (it != tensors.end()) ? &it->second : nullptr;
    }

    bool parse_gguf(const std::string & file_path, std::string & err) {
        close();
        fd = ::open(file_path.c_str(), O_RDONLY);
        if (fd < 0) {
            err = "cannot open mmproj file: " + file_path;
            return false;
        }
        struct stat st{};
        if (fstat(fd, &st) != 0 || st.st_size < 64) {
            err = "invalid mmproj file size: " + file_path;
            close();
            return false;
        }
        mmap_size = static_cast<size_t>(st.st_size);
        void * p = mmap(nullptr, mmap_size, PROT_READ, MAP_PRIVATE, fd, 0);
        if (p == MAP_FAILED) {
            err = "mmap failed for mmproj: " + file_path;
            close();
            return false;
        }
        mmap_base = static_cast<uint8_t *>(p);
        ::madvise(mmap_base, mmap_size, MADV_RANDOM);
        path = file_path;

        size_t pos = 0;
        auto need = [&](size_t n) -> bool { return pos + n <= mmap_size; };
        auto read_u32 = [&]() -> uint32_t {
            uint32_t v = 0;
            if (need(4)) { std::memcpy(&v, mmap_base + pos, 4); pos += 4; }
            return v;
        };
        auto read_u64 = [&]() -> uint64_t {
            uint64_t v = 0;
            if (need(8)) { std::memcpy(&v, mmap_base + pos, 8); pos += 8; }
            return v;
        };
        auto read_f32 = [&]() -> float {
            float v = 0.0f;
            if (need(4)) { std::memcpy(&v, mmap_base + pos, 4); pos += 4; }
            return v;
        };
        auto read_str = [&]() -> std::string {
            uint64_t len = read_u64();
            if (!need(len)) { pos = mmap_size; return {}; }
            std::string s(reinterpret_cast<const char *>(mmap_base + pos), static_cast<size_t>(len));
            pos += static_cast<size_t>(len);
            return s;
        };

        if (!need(24) || std::memcmp(mmap_base, "GGUF", 4) != 0) {
            err = "not a GGUF file: " + file_path;
            close();
            return false;
        }
        pos = 4;
        const uint32_t ver = read_u32();
        const uint64_t n_tensors = read_u64();
        const uint64_t n_kv = read_u64();
        (void)ver;

        uint64_t alignment = 32;
        std::function<void(uint32_t, const std::string &)> skip_or_read_kv =
            [&](uint32_t vt, const std::string & key) {
                switch (vt) {
                    case 0: case 1: case 7: if (need(1)) pos += 1; break;
                    case 2: case 3: if (need(2)) pos += 2; break;
                    case 4: {
                        uint32_t v = read_u32();
                        if (key == "general.alignment") alignment = v;
                        else if (key == "clip.vision.patch_size") cfg.patch_size = static_cast<int32_t>(v);
                        else if (key == "clip.vision.spatial_merge_size") cfg.spatial_merge_size = static_cast<int32_t>(v);
                        else if (key == "clip.vision.embedding_length") cfg.embed_dim = static_cast<int32_t>(v);
                        else if (key == "clip.vision.feed_forward_length") cfg.ffn_dim = static_cast<int32_t>(v);
                        else if (key == "clip.vision.block_count") cfg.depth = static_cast<int32_t>(v);
                        else if (key == "clip.vision.attention.head_count") cfg.num_heads = static_cast<int32_t>(v);
                        else if (key == "clip.vision.projection_dim") cfg.out_dim = static_cast<int32_t>(v);
                        break;
                    }
                    case 5: {
                        int32_t v = static_cast<int32_t>(read_u32());
                        if (key == "clip.vision.patch_size") cfg.patch_size = v;
                        else if (key == "clip.vision.spatial_merge_size") cfg.spatial_merge_size = v;
                        else if (key == "clip.vision.embedding_length") cfg.embed_dim = v;
                        else if (key == "clip.vision.feed_forward_length") cfg.ffn_dim = v;
                        else if (key == "clip.vision.block_count") cfg.depth = v;
                        else if (key == "clip.vision.attention.head_count") cfg.num_heads = v;
                        else if (key == "clip.vision.projection_dim") cfg.out_dim = v;
                        break;
                    }
                    case 6: {
                        float v = read_f32();
                        if (key == "clip.vision.attention.layer_norm_epsilon") cfg.ln_eps = v;
                        break;
                    }
                    case 8: (void)read_str(); break;
                    case 9: {
                        uint32_t et = read_u32();
                        uint64_t cnt = read_u64();
                        for (uint64_t j = 0; j < cnt; ++j) skip_or_read_kv(et, "");
                        break;
                    }
                    case 10: case 11: case 12: if (need(8)) pos += 8; break;
                    default: pos = mmap_size; break;
                }
            };

        for (uint64_t i = 0; i < n_kv; ++i) {
            std::string k = read_str();
            uint32_t vt = read_u32();
            skip_or_read_kv(vt, k);
        }

        struct RawT { std::string name; TensorRef ref; uint64_t off; };
        std::vector<RawT> raw_list;
        raw_list.reserve(n_tensors);
        for (uint64_t i = 0; i < n_tensors; ++i) {
            RawT rt;
            rt.name = read_str();
            rt.ref.ndims = read_u32();
            size_t elems = 1;
            for (uint32_t d = 0; d < rt.ref.ndims && d < 4; ++d) {
                rt.ref.dims[d] = read_u64();
                elems *= static_cast<size_t>(rt.ref.dims[d]);
            }
            for (uint32_t d = 4; d < rt.ref.ndims; ++d) (void)read_u64();
            rt.ref.type = read_u32();
            rt.off = read_u64();
            const size_t elem_sz = (rt.ref.type == 0) ? 4 : ((rt.ref.type == 1 || rt.ref.type == 30) ? 2 : 0);
            rt.ref.nbytes = elems * elem_sz;
            raw_list.push_back(std::move(rt));
        }

        const size_t data_base = align_up(pos, static_cast<size_t>(alignment));
        for (auto & rt : raw_list) {
            if (data_base + rt.off + rt.ref.nbytes > mmap_size) {
                err = "tensor out of bounds in mmproj: " + rt.name;
                close();
                return false;
            }
            rt.ref.data = mmap_base + data_base + rt.off;
            tensors[rt.name] = rt.ref;
        }

        // Validate essential tensors & pack patch_embd [1152, 1536] BF16
        const TensorRef * pw0 = find("v.patch_embd.weight");
        const TensorRef * pw1 = find("v.patch_embd.weight.1");
        const TensorRef * pb  = find("v.patch_embd.bias");
        const TensorRef * pe  = find("v.position_embd.weight");
        const TensorRef * plw = find("v.post_ln.weight");
        const TensorRef * plb = find("v.post_ln.bias");
        const TensorRef * m0w = find("mm.0.weight");
        const TensorRef * m0b = find("mm.0.bias");
        const TensorRef * m2w = find("mm.2.weight");
        const TensorRef * m2b = find("mm.2.bias");
        if (!pw0 || !pw1 || !pb || !pe || !plw || !plb || !m0w || !m0b || !m2w || !m2b) {
            err = "mmproj missing required Qwen4 vision tensors";
            close();
            return false;
        }

        cfg.pos_embed_count = static_cast<int32_t>(pe->dims[1]);
        cfg.pos_grid_side = static_cast<int32_t>(std::llround(std::sqrt(static_cast<double>(cfg.pos_embed_count))));

        std::vector<float> w0_f, w1_f;
        convert_to_f32(*pw0, w0_f);
        convert_to_f32(*pw1, w1_f);
        const int32_t frame_vals = 3 * cfg.patch_size * cfg.patch_size; // 768
        patch_w_bf16.resize(static_cast<size_t>(cfg.embed_dim) * 2 * frame_vals);
        for (int32_t o = 0; o < cfg.embed_dim; ++o) {
            uint16_t * dst = patch_w_bf16.data() + static_cast<size_t>(o) * 2 * frame_vals;
            const float * s0 = w0_f.data() + static_cast<size_t>(o) * frame_vals;
            const float * s1 = w1_f.data() + static_cast<size_t>(o) * frame_vals;
            for (int32_t i = 0; i < frame_vals; ++i) {
                dst[i] = f32_to_bf16(s0[i]);
                dst[frame_vals + i] = f32_to_bf16(s1[i]);
            }
        }
        convert_to_f32(*pb, patch_b_f32);
        convert_to_f32(*pe, pos_embd_f32);
        convert_to_f32(*plw, post_ln_w);
        convert_to_f32(*plb, post_ln_b);
        convert_to_bf16(*m0w, mm0_w_bf16);
        convert_to_f32(*m0b, mm0_b_f32);
        convert_to_bf16(*m2w, mm2_w_bf16);
        convert_to_f32(*m2b, mm2_b_f32);

        layers.resize(cfg.depth);
        for (int32_t l = 0; l < cfg.depth; ++l) {
            const std::string pfx = "v.blk." + std::to_string(l) + ".";
            auto & lh = layers[l];
            lh.qkv_w  = find(pfx + "attn_qkv.weight");
            lh.o_w    = find(pfx + "attn_out.weight");
            lh.up_w   = find(pfx + "ffn_up.weight");
            lh.down_w = find(pfx + "ffn_down.weight");
            const TensorRef * ln1w = find(pfx + "ln1.weight");
            const TensorRef * ln1b = find(pfx + "ln1.bias");
            const TensorRef * ln2w = find(pfx + "ln2.weight");
            const TensorRef * ln2b = find(pfx + "ln2.bias");
            const TensorRef * qkvb = find(pfx + "attn_qkv.bias");
            const TensorRef * ob   = find(pfx + "attn_out.bias");
            const TensorRef * upb  = find(pfx + "ffn_up.bias");
            const TensorRef * dnb  = find(pfx + "ffn_down.bias");
            if (!lh.qkv_w || !lh.o_w || !lh.up_w || !lh.down_w ||
                !ln1w || !ln1b || !ln2w || !ln2b || !qkvb || !ob || !upb || !dnb) {
                err = "mmproj missing tensors for vision block " + std::to_string(l);
                close();
                return false;
            }
            convert_to_f32(*ln1w, lh.ln1_w);
            convert_to_f32(*ln1b, lh.ln1_b);
            convert_to_f32(*ln2w, lh.ln2_w);
            convert_to_f32(*ln2b, lh.ln2_b);
            convert_to_f32(*qkvb, lh.qkv_b);
            convert_to_f32(*ob,   lh.o_b);
            convert_to_f32(*upb,  lh.up_b);
            convert_to_f32(*dnb,  lh.down_b);
        }

        // Release mmproj file pages from host page cache (biases already copied to RAM) so text workloads keep Shard 1 resident.
        ::madvise(mmap_base, mmap_size, MADV_DONTNEED);
        std::fprintf(stderr, "[vision] loaded mmproj header: %s (depth=%d dim=%d ffn=%d heads=%d out=%d pos=%dx%d, 0 MB VRAM resident)\n",
                     file_path.c_str(), cfg.depth, cfg.embed_dim, cfg.ffn_dim, cfg.num_heads, cfg.out_dim,
                     cfg.pos_grid_side, cfg.pos_grid_side);
        return true;
    }

#ifdef QWEN4_ENABLE_SYCL
    bool encode_sycl(const ProcessedMedia & media,
                     sycl::queue & q,
                     uint8_t * scratch_vram,
                     size_t scratch_bytes,
                     std::vector<float> & out_embeds,
                     VisionEncodeStats & stats,
                     std::string & err) const {
        using bf16 = sycl::ext::oneapi::bfloat16;
        namespace blas = oneapi::mkl::blas::column_major;
        using oneapi::mkl::transpose;

        const auto t_start = Clock::now();
        const int32_t D = cfg.embed_dim;       // 1152
        const int32_t F = cfg.ffn_dim;         // 4304
        const int32_t H = cfg.num_heads;       // 16
        const int32_t HD = D / H;              // 72
        const int32_t SP = HD / 2;             // 36
        const int32_t M = cfg.spatial_merge_size; // 2
        const int32_t M2 = M * M;              // 4
        const int32_t MD = D * M2;             // 4608
        const int32_t OD = cfg.out_dim;        // 2048
        const int32_t PVALS = 2 * 3 * cfg.patch_size * cfg.patch_size; // 1536

        const int32_t S_frame = media.grid_h * media.grid_w;
        const int32_t T_pairs = media.grid_t;
        const int32_t total_patches = T_pairs * S_frame;
        const int32_t total_vis_tokens = total_patches / M2;

        // Precompute spatial pos_interp and 2D RoPE cos/sin for one frame
        std::vector<int32_t> pos_idx4;
        std::vector<float> pos_w4, rope_cos, rope_sin;
        build_pos_interp(media.grid_h, media.grid_w, M, cfg.pos_grid_side, pos_idx4, pos_w4);
        build_vision_rope_cos_sin(media.grid_h, media.grid_w, M, HD, cfg.rope_theta, rope_cos, rope_sin);

        // Compute per-frame pos_embed [S_frame, D] on CPU (fast: ~2ms for 4096 patches)
        std::vector<float> frame_pos_emb(static_cast<size_t>(S_frame) * D, 0.0f);
        for (int32_t p = 0; p < S_frame; ++p) {
            float * dst = frame_pos_emb.data() + static_cast<size_t>(p) * D;
            for (int k = 0; k < 4; ++k) {
                const float w = pos_w4[p * 4 + k];
                const float * src = pos_embd_f32.data() + static_cast<size_t>(pos_idx4[p * 4 + k]) * D;
                for (int32_t d = 0; d < D; ++d) dst[d] += w * src[d];
            }
        }

        // Layer weights size (packed contiguous per slot for single H2D transfer)
        const size_t sz_qkv = static_cast<size_t>(3 * D) * D * 2;
        const size_t sz_o   = static_cast<size_t>(D) * D * 2;
        const size_t sz_up  = static_cast<size_t>(F) * D * 2;
        const size_t sz_dn  = static_cast<size_t>(D) * F * 2;
        const size_t sz_vecs = (static_cast<size_t>(D) * 6 + static_cast<size_t>(3 * D) + F) * 4;
        const size_t layer_slot_bytes = align_up(sz_qkv + sz_o + sz_up + sz_dn + sz_vecs, 4096); // ~31.0 MB

        // Determine max frame pairs per batch to stay comfortably inside scratch_bytes
        // Reserve 2 layer slots (62 MB) + 12 MB static (patch_w, pos, rope, biases)
        const size_t static_reserve = 2 * layer_slot_bytes + 16ull * 1024 * 1024;
        if (scratch_bytes < static_reserve + 64ull * 1024 * 1024) {
            err = "insufficient scratch VRAM for GPU vision encoder";
            return false;
        }
        const size_t act_budget = scratch_bytes - static_reserve;
        // Activation per patch:
        // x(D*4) + x_bf16(D*2) + qkv(3D*4) + attn_out(D*4) + mlp(F*4) + mlp_bf16(F*2) + patch_in_bf16(PVALS*2)
        const size_t bytes_per_patch = static_cast<size_t>(D) * (4 + 2 + 12 + 4) +
                                       static_cast<size_t>(F) * (4 + 2) +
                                       static_cast<size_t>(PVALS) * 2 + 256;
        int32_t max_patches_batch = static_cast<int32_t>(act_budget / bytes_per_patch);
        int32_t max_pairs_batch = std::max(1, max_patches_batch / S_frame);
        max_pairs_batch = std::min(max_pairs_batch, T_pairs);
        if (max_patches_batch < S_frame) {
            err = "single vision frame exceeds scratch VRAM budget";
            return false;
        }

        // Partition scratch_vram cleanly
        size_t off = 0;
        auto alloc = [&](size_t bytes) -> uint8_t * {
            off = align_up(off, 256);
            uint8_t * ptr = scratch_vram + off;
            off += bytes;
            return ptr;
        };

        uint8_t * d_layer_slot[2] = { alloc(layer_slot_bytes), alloc(layer_slot_bytes) };
        const int32_t max_S = max_pairs_batch * S_frame;

        float * d_x         = reinterpret_cast<float *>(alloc(static_cast<size_t>(max_S) * D * 4));
        bf16  * d_x_bf16    = reinterpret_cast<bf16  *>(alloc(static_cast<size_t>(max_S) * D * 2));
        float * d_qkv       = reinterpret_cast<float *>(alloc(static_cast<size_t>(max_S) * 3 * D * 4));
        float * d_attn_out  = reinterpret_cast<float *>(alloc(static_cast<size_t>(max_S) * D * 4));
        float * d_mlp       = reinterpret_cast<float *>(alloc(static_cast<size_t>(max_S) * F * 4));
        bf16  * d_mlp_bf16  = reinterpret_cast<bf16  *>(alloc(static_cast<size_t>(max_S) * F * 2));
        bf16  * d_patch_in  = reinterpret_cast<bf16  *>(alloc(static_cast<size_t>(max_S) * PVALS * 2));
        bf16  * d_patch_w   = reinterpret_cast<bf16  *>(alloc(static_cast<size_t>(D) * PVALS * 2));
        float * d_patch_b   = reinterpret_cast<float *>(alloc(static_cast<size_t>(D) * 4));
        float * d_frame_pos = reinterpret_cast<float *>(alloc(static_cast<size_t>(S_frame) * D * 4));
        float * d_rope_cos  = reinterpret_cast<float *>(alloc(static_cast<size_t>(S_frame) * SP * 4));
        float * d_rope_sin  = reinterpret_cast<float *>(alloc(static_cast<size_t>(S_frame) * SP * 4));

        // Secondary queue on same device for H2D layer weight prefetch overlapping with compute!
        sycl::queue q_copy(q.get_context(), q.get_device(), sycl::property::queue::in_order{});

        // Host staging buffer for layer packing (2 slots)
        std::vector<uint8_t> h_layer_stage[2];
        h_layer_stage[0].resize(layer_slot_bytes);
        h_layer_stage[1].resize(layer_slot_bytes);

        auto pack_layer_host = [&](int32_t l, uint8_t * dst) {
            const auto & lh = layers[l];
            size_t p = 0;
            auto put_bf16 = [&](const TensorRef * tr) {
                if (tr->type == 30) {
                    std::memcpy(dst + p, tr->data, tr->nbytes);
                    p += tr->nbytes;
                } else {
                    std::vector<uint16_t> tmp;
                    convert_to_bf16(*tr, tmp);
                    std::memcpy(dst + p, tmp.data(), tmp.size() * 2);
                    p += tmp.size() * 2;
                }
            };
            auto put_f32 = [&](const std::vector<float> & v) {
                std::memcpy(dst + p, v.data(), v.size() * 4);
                p += v.size() * 4;
            };
            put_bf16(lh.qkv_w);
            put_bf16(lh.o_w);
            put_bf16(lh.up_w);
            put_bf16(lh.down_w);
            put_f32(lh.ln1_w);
            put_f32(lh.ln1_b);
            put_f32(lh.ln2_w);
            put_f32(lh.ln2_b);
            put_f32(lh.qkv_b);
            put_f32(lh.o_b);
            put_f32(lh.up_b);
            put_f32(lh.down_b);
        };

        // Upload static small tensors once
        {
            const auto th0 = Clock::now();
            q.memcpy(d_patch_w, patch_w_bf16.data(), patch_w_bf16.size() * 2);
            q.memcpy(d_patch_b, patch_b_f32.data(), patch_b_f32.size() * 4);
            q.memcpy(d_frame_pos, frame_pos_emb.data(), frame_pos_emb.size() * 4);
            q.memcpy(d_rope_cos, rope_cos.data(), rope_cos.size() * 4);
            q.memcpy(d_rope_sin, rope_sin.data(), rope_sin.size() * 4);
            q.wait_and_throw();
            stats.h2d_ms += elapsed_ms(th0);
            stats.h2d_bytes += patch_w_bf16.size() * 2 + patch_b_f32.size() * 4 +
                               frame_pos_emb.size() * 4 + rope_cos.size() * 4 + rope_sin.size() * 4;
        }

        out_embeds.resize(static_cast<size_t>(total_vis_tokens) * OD);
        std::vector<uint16_t> h_patch_bf16(static_cast<size_t>(max_S) * PVALS);

        // Process temporal pairs in batches of max_pairs_batch
        for (int32_t pair_start = 0; pair_start < T_pairs; pair_start += max_pairs_batch) {
            const int32_t n_pairs = std::min(max_pairs_batch, T_pairs - pair_start);
            const int32_t S = n_pairs * S_frame;
            const int32_t N_tok = S / M2;

            // Convert input patches to BF16 and upload
            const float * src_patches = media.patches.data() +
                                        static_cast<size_t>(pair_start) * S_frame * PVALS;
            const size_t n_pvals = static_cast<size_t>(S) * PVALS;
            for (size_t i = 0; i < n_pvals; ++i) h_patch_bf16[i] = f32_to_bf16(src_patches[i]);

            {
                const auto th0 = Clock::now();
                q.memcpy(d_patch_in, h_patch_bf16.data(), n_pvals * 2).wait_and_throw();
                stats.h2d_ms += elapsed_ms(th0);
                stats.h2d_bytes += n_pvals * 2;
            }

            // 1. PatchEmbed GEMM: d_x[S, D] = d_patch_in[S, PVALS] * d_patch_w[D, PVALS]^T
            blas::gemm(q, transpose::T, transpose::N,
                       D, S, PVALS, 1.0f,
                       d_patch_w, PVALS,
                       d_patch_in, PVALS,
                       0.0f, d_x, D);

            // Add patch_bias + interpolated 2D pos_embed (repeated per frame pair)
            q.parallel_for(sycl::range<1>(static_cast<size_t>(S) * D), [=](sycl::id<1> idx) {
                const size_t i = idx[0];
                const int32_t p = static_cast<int32_t>(i / D);
                const int32_t d = static_cast<int32_t>(i % D);
                const int32_t fp = p % S_frame;
                d_x[i] += d_patch_b[d] + d_frame_pos[static_cast<size_t>(fp) * D + d];
            });

            // 2. 27 ViT layers with double-buffered H2D prefetch overlapping compute
            pack_layer_host(0, h_layer_stage[0].data());
            sycl::event ev_copy = q_copy.memcpy(d_layer_slot[0], h_layer_stage[0].data(), layer_slot_bytes);
            stats.h2d_bytes += layer_slot_bytes;
            sycl::event ev_compute[2];
            bool slot_in_use[2] = { false, false };

            const float eps = cfg.ln_eps;
            const float attn_scale = 1.0f / std::sqrt(static_cast<float>(HD));

            for (int32_t l = 0; l < cfg.depth; ++l) {
                const int slot = l & 1;
                const int next_slot = (l + 1) & 1;

                // Wait for layer l weights to finish H2D
                const auto tw0 = Clock::now();
                ev_copy.wait();
                stats.h2d_ms += elapsed_ms(tw0);

                // Wait until previous compute using next_slot has finished before overwriting next_slot!
                if (l + 1 < cfg.depth) {
                    if (slot_in_use[next_slot]) {
                        ev_compute[next_slot].wait();
                        slot_in_use[next_slot] = false;
                    }
                    pack_layer_host(l + 1, h_layer_stage[next_slot].data());
                    ev_copy = q_copy.memcpy(d_layer_slot[next_slot], h_layer_stage[next_slot].data(), layer_slot_bytes);
                    stats.h2d_bytes += layer_slot_bytes;
                }

                // Unpack pointers inside d_layer_slot[slot]
                uint8_t * base = d_layer_slot[slot];
                size_t lp = 0;
                bf16 * w_qkv  = reinterpret_cast<bf16 *>(base + lp); lp += sz_qkv;
                bf16 * w_o    = reinterpret_cast<bf16 *>(base + lp); lp += sz_o;
                bf16 * w_up   = reinterpret_cast<bf16 *>(base + lp); lp += sz_up;
                bf16 * w_down = reinterpret_cast<bf16 *>(base + lp); lp += sz_dn;
                float * ln1_w = reinterpret_cast<float *>(base + lp); lp += D * 4;
                float * ln1_b = reinterpret_cast<float *>(base + lp); lp += D * 4;
                float * ln2_w = reinterpret_cast<float *>(base + lp); lp += D * 4;
                float * ln2_b = reinterpret_cast<float *>(base + lp); lp += D * 4;
                float * qkv_b = reinterpret_cast<float *>(base + lp); lp += 3 * D * 4;
                float * o_b   = reinterpret_cast<float *>(base + lp); lp += D * 4;
                float * up_b  = reinterpret_cast<float *>(base + lp); lp += F * 4;
                float * dn_b  = reinterpret_cast<float *>(base + lp);

                // 2a. LayerNorm1 -> d_x_bf16[S, D]
                q.submit([&](sycl::handler & cgh) {
                    constexpr int WG = 256;
                    cgh.parallel_for(sycl::nd_range<1>(static_cast<size_t>(S) * WG, WG),
                                     [=](sycl::nd_item<1> it) {
                        const int32_t row = static_cast<int32_t>(it.get_group(0));
                        const int32_t lid = static_cast<int32_t>(it.get_local_id(0));
                        const float * xr = d_x + static_cast<size_t>(row) * D;
                        bf16 * yr = d_x_bf16 + static_cast<size_t>(row) * D;
                        float s = 0.0f;
                        for (int32_t i = lid; i < D; i += WG) s += xr[i];
                        float mean = sycl::reduce_over_group(it.get_group(), s, sycl::plus<float>()) / D;
                        float v = 0.0f;
                        for (int32_t i = lid; i < D; i += WG) {
                            float diff = xr[i] - mean;
                            v += diff * diff;
                        }
                        float inv_std = sycl::rsqrt(sycl::reduce_over_group(it.get_group(), v, sycl::plus<float>()) / D + eps);
                        for (int32_t i = lid; i < D; i += WG) {
                            yr[i] = bf16((xr[i] - mean) * inv_std * ln1_w[i] + ln1_b[i]);
                        }
                    });
                });

                // 2b. QKV GEMM: d_qkv[S, 3D] = d_x_bf16[S, D] * w_qkv[3D, D]^T
                blas::gemm(q, transpose::T, transpose::N,
                           3 * D, S, D, 1.0f,
                           w_qkv, D,
                           d_x_bf16, D,
                           0.0f, d_qkv, 3 * D);

                // 2c. Add QKV bias + apply 2D axial Vision RoPE on Q and K (in-place)
                // Layout of d_qkv row p: [Q(16x72), K(16x72), V(16x72)]
                q.parallel_for(sycl::range<2>(static_cast<size_t>(S), static_cast<size_t>(H)),
                               [=](sycl::id<2> idx) {
                    const int32_t p = static_cast<int32_t>(idx[0]);
                    const int32_t h = static_cast<int32_t>(idx[1]);
                    const int32_t fp = p % S_frame;
                    const float * cp = d_rope_cos + static_cast<size_t>(fp) * SP;
                    const float * sp = d_rope_sin + static_cast<size_t>(fp) * SP;
                    float * row = d_qkv + static_cast<size_t>(p) * 3 * D;
                    float * qh = row + h * HD;
                    float * kh = row + D + h * HD;
                    float * vh = row + 2 * D + h * HD;
                    const float * qb = qkv_b + h * HD;
                    const float * kb = qkv_b + D + h * HD;
                    const float * vb = qkv_b + 2 * D + h * HD;
                    for (int32_t j = 0; j < SP; ++j) {
                        const float c = cp[j], s = sp[j];
                        const float q0 = qh[j] + qb[j];
                        const float q1 = qh[j + SP] + qb[j + SP];
                        qh[j]      = q0 * c - q1 * s;
                        qh[j + SP] = q1 * c + q0 * s;

                        const float k0 = kh[j] + kb[j];
                        const float k1 = kh[j + SP] + kb[j + SP];
                        kh[j]      = k0 * c - k1 * s;
                        kh[j + SP] = k1 * c + k0 * s;

                        vh[j]      += vb[j];
                        vh[j + SP] += vb[j + SP];
                    }
                });

                // 2d. Bidirectional Multi-Head Attention per temporal segment (online softmax, 0 O(S^2) VRAM)
                // One work-item per (token p, head h) -> parallel across S * H (e.g. 4096 * 16 = 65536 work-items!)
                q.parallel_for(sycl::range<2>(static_cast<size_t>(S), static_cast<size_t>(H)),
                               [=](sycl::id<2> idx) {
                    const int32_t p = static_cast<int32_t>(idx[0]);
                    const int32_t h = static_cast<int32_t>(idx[1]);
                    const int32_t seg_start = (p / S_frame) * S_frame;
                    const int32_t seg_end = seg_start + S_frame;

                    const float * qv = d_qkv + static_cast<size_t>(p) * 3 * D + h * HD;
                    float q_reg[72];
                    float acc[72];
                    for (int32_t j = 0; j < 72; ++j) {
                        q_reg[j] = qv[j] * attn_scale;
                        acc[j] = 0.0f;
                    }

                    float m_max = -1e30f;
                    float l_sum = 0.0f;
                    for (int32_t kp = seg_start; kp < seg_end; ++kp) {
                        const float * kv = d_qkv + static_cast<size_t>(kp) * 3 * D + D + h * HD;
                        float dot = 0.0f;
                        for (int32_t j = 0; j < 72; ++j) dot += q_reg[j] * kv[j];

                        float new_max = (dot > m_max) ? dot : m_max;
                        float exp_old = sycl::exp(m_max - new_max);
                        float exp_cur = sycl::exp(dot - new_max);
                        const float * vv = d_qkv + static_cast<size_t>(kp) * 3 * D + 2 * D + h * HD;
                        for (int32_t j = 0; j < 72; ++j) {
                            acc[j] = acc[j] * exp_old + exp_cur * vv[j];
                        }
                        l_sum = l_sum * exp_old + exp_cur;
                        m_max = new_max;
                    }
                    const float inv_l = 1.0f / l_sum;
                    bf16 * out_row = d_x_bf16 + static_cast<size_t>(p) * D + h * HD;
                    for (int32_t j = 0; j < 72; ++j) {
                        out_row[j] = bf16(acc[j] * inv_l);
                    }
                });

                // 2e. O Proj GEMM: d_attn_out[S, D] = d_x_bf16[S, D] * w_o[D, D]^T
                blas::gemm(q, transpose::T, transpose::N,
                           D, S, D, 1.0f,
                           w_o, D,
                           d_x_bf16, D,
                           0.0f, d_attn_out, D);

                // Residual add + LayerNorm2 -> d_x_bf16[S, D]
                q.submit([&](sycl::handler & cgh) {
                    constexpr int WG = 256;
                    cgh.parallel_for(sycl::nd_range<1>(static_cast<size_t>(S) * WG, WG),
                                     [=](sycl::nd_item<1> it) {
                        const int32_t row = static_cast<int32_t>(it.get_group(0));
                        const int32_t lid = static_cast<int32_t>(it.get_local_id(0));
                        float * xr = d_x + static_cast<size_t>(row) * D;
                        const float * ar = d_attn_out + static_cast<size_t>(row) * D;
                        bf16 * yr = d_x_bf16 + static_cast<size_t>(row) * D;
                        float s = 0.0f;
                        for (int32_t i = lid; i < D; i += WG) {
                            float val = xr[i] + ar[i] + o_b[i];
                            xr[i] = val;
                            s += val;
                        }
                        float mean = sycl::reduce_over_group(it.get_group(), s, sycl::plus<float>()) / D;
                        float v = 0.0f;
                        for (int32_t i = lid; i < D; i += WG) {
                            float diff = xr[i] - mean;
                            v += diff * diff;
                        }
                        float inv_std = sycl::rsqrt(sycl::reduce_over_group(it.get_group(), v, sycl::plus<float>()) / D + eps);
                        for (int32_t i = lid; i < D; i += WG) {
                            yr[i] = bf16((xr[i] - mean) * inv_std * ln2_w[i] + ln2_b[i]);
                        }
                    });
                });

                // 2f. MLP Up GEMM: d_mlp[S, F] = d_x_bf16[S, D] * w_up[F, D]^T
                blas::gemm(q, transpose::T, transpose::N,
                           F, S, D, 1.0f,
                           w_up, D,
                           d_x_bf16, D,
                           0.0f, d_mlp, F);

                // Add up_b + gelu_pytorch_tanh -> d_mlp_bf16[S, F]
                q.parallel_for(sycl::range<1>(static_cast<size_t>(S) * F), [=](sycl::id<1> idx) {
                    const size_t i = idx[0];
                    const int32_t f = static_cast<int32_t>(i % F);
                    const float x = d_mlp[i] + up_b[f];
                    // gelu_pytorch_tanh
                    const float c = 0.7978845608028654f * (x + 0.044715f * x * x * x);
                    const float y = 0.5f * x * (1.0f + sycl::tanh(c));
                    d_mlp_bf16[i] = bf16(y);
                });

                // 2g. MLP Down GEMM: d_attn_out[S, D] = d_mlp_bf16[S, F] * w_down[D, F]^T
                blas::gemm(q, transpose::T, transpose::N,
                           D, S, F, 1.0f,
                           w_down, F,
                           d_mlp_bf16, F,
                           0.0f, d_attn_out, D);

                // Residual add
                q.parallel_for(sycl::range<1>(static_cast<size_t>(S) * D), [=](sycl::id<1> idx) {
                    const size_t i = idx[0];
                    const int32_t d = static_cast<int32_t>(i % D);
                    d_x[i] += d_attn_out[i] + dn_b[d];
                });
                ev_compute[slot] = q.ext_oneapi_submit_barrier();
                slot_in_use[slot] = true;
            }
            // Ensure all 27 layers have finished reading d_layer_slot before reusing for merger
            q.wait_and_throw();

            // 3. PatchMerger (use_postshuffle_norm=False):
            //    post_ln(1152) on each patch -> reshape [N_tok, 4608] -> mm.0 (4608->4608) -> GELU -> mm.2 (4608->2048)
            // Reuse d_layer_slot[0..1] (62 MB) for mm0_w (42.5 MB) + mm2_w (18.9 MB) + biases!
            uint8_t * m_base = d_layer_slot[0];
            bf16  * d_mm0_w = reinterpret_cast<bf16 *>(m_base);
            bf16  * d_mm2_w = reinterpret_cast<bf16 *>(m_base + mm0_w_bf16.size() * 2);
            float * d_pl_w  = d_patch_b; // reuse 1152-float buffer? Need 2*D + MD + OD floats; put in d_qkv!
            // Put small merger biases in d_qkv (no longer needed!)
            float * d_m_plw = d_qkv;
            float * d_m_plb = d_m_plw + D;
            float * d_m_b0  = d_m_plb + D;
            float * d_m_b2  = d_m_b0 + MD;
            (void)d_pl_w;
            {
                const auto th0 = Clock::now();
                q.memcpy(d_mm0_w, mm0_w_bf16.data(), mm0_w_bf16.size() * 2);
                q.memcpy(d_mm2_w, mm2_w_bf16.data(), mm2_w_bf16.size() * 2);
                q.memcpy(d_m_plw, post_ln_w.data(), post_ln_w.size() * 4);
                q.memcpy(d_m_plb, post_ln_b.data(), post_ln_b.size() * 4);
                q.memcpy(d_m_b0, mm0_b_f32.data(), mm0_b_f32.size() * 4);
                q.memcpy(d_m_b2, mm2_b_f32.data(), mm2_b_f32.size() * 4);
                q.wait_and_throw();
                stats.h2d_ms += elapsed_ms(th0);
                stats.h2d_bytes += mm0_w_bf16.size() * 2 + mm2_w_bf16.size() * 2 +
                                   (post_ln_w.size() + post_ln_b.size() + mm0_b_f32.size() + mm2_b_f32.size()) * 4;
            }

            // post_ln on d_x[S, D] -> d_x_bf16[S, D] (contiguous in memory == [N_tok, 4608]!)
            q.submit([&](sycl::handler & cgh) {
                constexpr int WG = 256;
                cgh.parallel_for(sycl::nd_range<1>(static_cast<size_t>(S) * WG, WG),
                                 [=](sycl::nd_item<1> it) {
                    const int32_t row = static_cast<int32_t>(it.get_group(0));
                    const int32_t lid = static_cast<int32_t>(it.get_local_id(0));
                    const float * xr = d_x + static_cast<size_t>(row) * D;
                    bf16 * yr = d_x_bf16 + static_cast<size_t>(row) * D;
                    float s = 0.0f;
                    for (int32_t i = lid; i < D; i += WG) s += xr[i];
                    float mean = sycl::reduce_over_group(it.get_group(), s, sycl::plus<float>()) / D;
                    float v = 0.0f;
                    for (int32_t i = lid; i < D; i += WG) {
                        float diff = xr[i] - mean;
                        v += diff * diff;
                    }
                    float inv_std = sycl::rsqrt(sycl::reduce_over_group(it.get_group(), v, sycl::plus<float>()) / D + eps);
                    for (int32_t i = lid; i < D; i += WG) {
                        yr[i] = bf16((xr[i] - mean) * inv_std * d_m_plw[i] + d_m_plb[i]);
                    }
                });
            });

            // mm.0 GEMM: d_mlp[N_tok, MD] = d_x_bf16[N_tok, MD] * d_mm0_w[MD, MD]^T
            // Note: d_mlp has max_S * 4304 floats = 4*N_tok * 4304 >> N_tok * 4608!
            blas::gemm(q, transpose::T, transpose::N,
                       MD, N_tok, MD, 1.0f,
                       d_mm0_w, MD,
                       d_x_bf16, MD,
                       0.0f, d_mlp, MD);

            // Add mm.0 bias + exact GELU (nn.GELU) -> d_mlp_bf16[N_tok, MD]
            q.parallel_for(sycl::range<1>(static_cast<size_t>(N_tok) * MD), [=](sycl::id<1> idx) {
                const size_t i = idx[0];
                const int32_t c = static_cast<int32_t>(i % MD);
                const float x = d_mlp[i] + d_m_b0[c];
                const float y = 0.5f * x * (1.0f + sycl::erf(x * 0.7071067811865475f));
                d_mlp_bf16[i] = bf16(y);
            });

            // mm.2 GEMM: d_mlp[N_tok, OD] = d_mlp_bf16[N_tok, MD] * d_mm2_w[OD, MD]^T
            blas::gemm(q, transpose::T, transpose::N,
                       OD, N_tok, MD, 1.0f,
                       d_mm2_w, MD,
                       d_mlp_bf16, MD,
                       0.0f, d_mlp, OD);

            // Add mm.2 bias
            q.parallel_for(sycl::range<1>(static_cast<size_t>(N_tok) * OD), [=](sycl::id<1> idx) {
                const size_t i = idx[0];
                const int32_t c = static_cast<int32_t>(i % OD);
                d_mlp[i] += d_m_b2[c];
            });

            // Copy final vision embeddings [N_tok, OD] D2H
            const size_t out_off = static_cast<size_t>(pair_start) * (S_frame / M2) * OD;
            const size_t out_bytes = static_cast<size_t>(N_tok) * OD * sizeof(float);
            {
                const auto td0 = Clock::now();
                q.memcpy(out_embeds.data() + out_off, d_mlp, out_bytes).wait_and_throw();
                stats.d2h_ms += elapsed_ms(td0);
                stats.d2h_bytes += out_bytes;
            }
        }

        stats.encode_ms = elapsed_ms(t_start);
        stats.total_patches = total_patches;
        stats.vision_tokens = total_vis_tokens;
        stats.used_gpu = true;
        ::madvise(mmap_base, mmap_size, MADV_DONTNEED);
        return true;
    }
#endif
};

VisionEncoder::VisionEncoder() : impl_(std::make_unique<Impl>()) {}
VisionEncoder::~VisionEncoder() = default;

bool VisionEncoder::load(const std::string & mmproj_path, std::string & err) {
    return impl_->parse_gguf(mmproj_path, err);
}

void VisionEncoder::unload() {
    impl_->close();
}

bool VisionEncoder::is_loaded() const {
    return impl_ && impl_->mmap_base != nullptr;
}

std::string VisionEncoder::path() const {
    return impl_ ? impl_->path : std::string{};
}

const VisionConfig & VisionEncoder::config() const {
    return impl_->cfg;
}

bool VisionEncoder::encode(const ProcessedMedia & media,
                           void * sycl_queue_ptr,
                           void * scratch_vram,
                           size_t scratch_bytes,
                           std::vector<float> & out_embeds,
                           VisionEncodeStats & stats,
                           std::string & err) const {
    stats = VisionEncodeStats{};
    if (!is_loaded()) {
        err = "vision encoder not loaded (missing mmproj GGUF)";
        return false;
    }
#ifdef QWEN4_ENABLE_SYCL
    if (sycl_queue_ptr && scratch_vram && scratch_bytes >= 128ull * 1024 * 1024) {
        return impl_->encode_sycl(media,
                                  *static_cast<sycl::queue *>(sycl_queue_ptr),
                                  static_cast<uint8_t *>(scratch_vram),
                                  scratch_bytes,
                                  out_embeds, stats, err);
    }
#else
    (void)sycl_queue_ptr; (void)scratch_vram; (void)scratch_bytes; (void)out_embeds;
#endif
    err = "GPU SYCL queue or scratch VRAM unavailable for vision encoder";
    return false;
}

std::string discover_mmproj_path(const std::string & model_path, const std::string & models_dir) {
    namespace fs = std::filesystem;
    std::error_code ec;
    auto scan_dir = [&](const fs::path & dir) -> std::string {
        if (dir.empty() || !fs::is_directory(dir, ec)) return {};
        for (fs::directory_iterator it(dir, ec), end; !ec && it != end; it.increment(ec)) {
            if (!it->is_regular_file(ec)) continue;
            const auto fn = it->path().filename().string();
            if (fn.find("mmproj") != std::string::npos && fn.size() > 5 &&
                fn.compare(fn.size() - 5, 5, ".gguf") == 0) {
                return it->path().string();
            }
        }
        return {};
    };
    // 1. Explicit env var
    if (const char * env = std::getenv("QWEN4_MMPROJ")) {
        if (*env && fs::is_regular_file(env, ec)) return std::string(env);
    }
    // 2. Same directory as active model
    if (!model_path.empty()) {
        if (auto p = scan_dir(fs::path(model_path).parent_path()); !p.empty()) return p;
    }
    // 3. Sibling Qwen4 directories under models_dir
    if (!models_dir.empty() && fs::is_directory(models_dir, ec)) {
        for (fs::directory_iterator it(models_dir, ec), end; !ec && it != end; it.increment(ec)) {
            if (!it->is_directory(ec)) continue;
            const auto name = it->path().filename().string();
            if (name.find("Qwen4") == std::string::npos && name.find("qwen4") == std::string::npos) continue;
            if (auto p = scan_dir(it->path()); !p.empty()) return p;
        }
    }
    return {};
}

} // namespace qwen4
