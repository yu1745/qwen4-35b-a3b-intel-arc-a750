#include "gguf_loader.hpp"

#include <cerrno>
#include <cstdio>
#include <cstring>
#include <fcntl.h>
#include <sstream>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

namespace qwen4 {

const char * ggml_type_name(GGMLType t) {
    switch (t) {
        case GGMLType::F32:     return "F32";
        case GGMLType::F16:     return "F16";
        case GGMLType::Q4_0:    return "Q4_0";
        case GGMLType::Q4_1:    return "Q4_1";
        case GGMLType::Q5_0:    return "Q5_0";
        case GGMLType::Q5_1:    return "Q5_1";
        case GGMLType::Q8_0:    return "Q8_0";
        case GGMLType::Q8_1:    return "Q8_1";
        case GGMLType::Q2_K:    return "Q2_K";
        case GGMLType::Q3_K:    return "Q3_K";
        case GGMLType::Q4_K:    return "Q4_K";
        case GGMLType::Q5_K:    return "Q5_K";
        case GGMLType::Q6_K:    return "Q6_K";
        case GGMLType::Q8_K:    return "Q8_K";
        case GGMLType::IQ4_NL:  return "IQ4_NL";
        case GGMLType::IQ4_XS:  return "IQ4_XS";
        case GGMLType::I32:     return "I32";
        case GGMLType::BF16:    return "BF16";
        default:                return "UNKNOWN";
    }
}

size_t ggml_type_block_size(GGMLType t) {
    switch (t) {
        case GGMLType::F32:
        case GGMLType::F16:
        case GGMLType::BF16:
        case GGMLType::I8:
        case GGMLType::I16:
        case GGMLType::I32:
        case GGMLType::I64:
        case GGMLType::F64:
            return 1;
        case GGMLType::Q4_0:
        case GGMLType::Q4_1:
        case GGMLType::Q5_0:
        case GGMLType::Q5_1:
        case GGMLType::Q8_0:
        case GGMLType::Q8_1:
        case GGMLType::IQ4_NL:
            return 32;
        case GGMLType::Q2_K:
        case GGMLType::Q3_K:
        case GGMLType::Q4_K:
        case GGMLType::Q5_K:
        case GGMLType::Q6_K:
        case GGMLType::Q8_K:
        case GGMLType::IQ2_XXS:
        case GGMLType::IQ2_XS:
        case GGMLType::IQ3_XXS:
        case GGMLType::IQ1_S:
        case GGMLType::IQ3_S:
        case GGMLType::IQ2_S:
        case GGMLType::IQ4_XS:
        case GGMLType::IQ1_M:
            return 256;
    }
    return 1;
}

size_t ggml_type_byte_size(GGMLType t) {
    switch (t) {
        case GGMLType::F32:     return 4;
        case GGMLType::F16:     return 2;
        case GGMLType::BF16:    return 2;
        case GGMLType::I8:      return 1;
        case GGMLType::I16:     return 2;
        case GGMLType::I32:     return 4;
        case GGMLType::I64:     return 8;
        case GGMLType::F64:     return 8;
        case GGMLType::Q4_0:    return 18;
        case GGMLType::Q4_1:    return 20;
        case GGMLType::Q5_0:    return 22;
        case GGMLType::Q5_1:    return 24;
        case GGMLType::Q8_0:    return 34;
        case GGMLType::Q8_1:    return 36;
        case GGMLType::Q2_K:    return 84;
        case GGMLType::Q3_K:    return 110;
        case GGMLType::Q4_K:    return 144;
        case GGMLType::Q5_K:    return 176;
        case GGMLType::Q6_K:    return 210;
        case GGMLType::Q8_K:    return 292;
        case GGMLType::IQ4_NL:  return 18;
        case GGMLType::IQ4_XS:  return 136;
        default:                return 0;
    }
}

size_t tensor_nbytes(GGMLType t, const uint64_t ne[4]) {
    size_t bs = ggml_type_block_size(t);
    size_t bsz = ggml_type_byte_size(t);
    uint64_t nelem = ne[0] * ne[1] * ne[2] * ne[3];
    return static_cast<size_t>((nelem / bs) * bsz);
}

Qwen4Weights::~Qwen4Weights() {
    for (auto & s : shards) {
        if (s.addr && s.addr != MAP_FAILED) {
            munmap(s.addr, s.size);
        }
        if (s.fd >= 0) {
            close(s.fd);
        }
    }
}

namespace {

enum class GGUFValType : uint32_t {
    UINT8   = 0,
    INT8    = 1,
    UINT16  = 2,
    INT16   = 3,
    UINT32  = 4,
    INT32   = 5,
    FLOAT32 = 6,
    BOOL    = 7,
    STRING  = 8,
    ARRAY   = 9,
    UINT64  = 10,
    INT64   = 11,
    FLOAT64 = 12,
};

struct BufReader {
    const uint8_t * base;
    size_t size;
    size_t pos = 0;

    bool check(size_t n) const { return pos <= size && n <= size - pos; }

    template <typename T>
    bool read(T & v) {
        if (!check(sizeof(T))) return false;
        std::memcpy(&v, base + pos, sizeof(T));
        pos += sizeof(T);
        return true;
    }

    bool read_string(std::string & s) {
        uint64_t len = 0;
        if (!read(len)) return false;
        if (!check(static_cast<size_t>(len))) return false;
        s.assign(reinterpret_cast<const char *>(base + pos), static_cast<size_t>(len));
        pos += static_cast<size_t>(len);
        return true;
    }

    bool skip_bytes(size_t n) {
        if (!check(n)) return false;
        pos += n;
        return true;
    }

    bool read_u64_any(GGUFValType vt, uint64_t & out) {
        switch (vt) {
            case GGUFValType::UINT8:  { uint8_t  v; if (!read(v)) return false; out = v; return true; }
            case GGUFValType::INT8:   { int8_t   v; if (!read(v)) return false; out = static_cast<uint64_t>(v); return true; }
            case GGUFValType::UINT16: { uint16_t v; if (!read(v)) return false; out = v; return true; }
            case GGUFValType::INT16:  { int16_t  v; if (!read(v)) return false; out = static_cast<uint64_t>(v); return true; }
            case GGUFValType::UINT32: { uint32_t v; if (!read(v)) return false; out = v; return true; }
            case GGUFValType::INT32:  { int32_t  v; if (!read(v)) return false; out = static_cast<uint64_t>(v); return true; }
            case GGUFValType::UINT64: { uint64_t v; if (!read(v)) return false; out = v; return true; }
            case GGUFValType::INT64:  { int64_t  v; if (!read(v)) return false; out = static_cast<uint64_t>(v); return true; }
            default: return false;
        }
    }

    static size_t scalar_size(GGUFValType vt) {
        switch (vt) {
            case GGUFValType::UINT8:
            case GGUFValType::INT8:
            case GGUFValType::BOOL:    return 1;
            case GGUFValType::UINT16:
            case GGUFValType::INT16:   return 2;
            case GGUFValType::UINT32:
            case GGUFValType::INT32:
            case GGUFValType::FLOAT32: return 4;
            case GGUFValType::UINT64:
            case GGUFValType::INT64:
            case GGUFValType::FLOAT64: return 8;
            default:                   return 0;
        }
    }

    bool skip_value(GGUFValType vt) {
        if (vt == GGUFValType::STRING) {
            uint64_t len = 0;
            if (!read(len)) return false;
            return skip_bytes(static_cast<size_t>(len));
        }
        if (vt == GGUFValType::ARRAY) {
            uint32_t elem_t_raw = 0;
            uint64_t n = 0;
            if (!read(elem_t_raw) || !read(n)) return false;
            GGUFValType elem_t = static_cast<GGUFValType>(elem_t_raw);
            size_t ssz = scalar_size(elem_t);
            if (ssz > 0) {
                return skip_bytes(static_cast<size_t>(n) * ssz);
            }
            for (uint64_t i = 0; i < n; ++i) {
                if (!skip_value(elem_t)) return false;
            }
            return true;
        }
        size_t ssz = scalar_size(vt);
        if (ssz == 0) return false;
        return skip_bytes(ssz);
    }
};

struct RawTensorMeta {
    std::string name;
    uint32_t n_dims = 0;
    uint64_t ne[4] = {1, 1, 1, 1};
    GGMLType type = GGMLType::F32;
    uint64_t offset = 0;
};

static bool mmap_file(const std::string & path, MmapShard & shard, std::string & err) {
    int fd = open(path.c_str(), O_RDONLY);
    if (fd < 0) {
        err = "Failed to open '" + path + "': " + std::strerror(errno);
        return false;
    }
    struct stat st{};
    if (fstat(fd, &st) != 0) {
        err = "Failed to fstat '" + path + "': " + std::strerror(errno);
        close(fd);
        return false;
    }
    size_t sz = static_cast<size_t>(st.st_size);
    void * addr = mmap(nullptr, sz, PROT_READ, MAP_PRIVATE, fd, 0);
    if (addr == MAP_FAILED) {
        err = "Failed to mmap '" + path + "': " + std::strerror(errno);
        close(fd);
        return false;
    }
    shard.fd = fd;
    shard.addr = static_cast<uint8_t *>(addr);
    shard.size = sz;
    return true;
}

static bool parse_shard(
        const MmapShard & shard,
        bool read_metadata,
        Qwen4Weights & out,
        uint32_t & split_no,
        uint32_t & split_count,
        std::string & err) {
    BufReader r{shard.addr, shard.size, 0};

    char magic[4]{};
    if (!r.read(magic) || std::memcmp(magic, "GGUF", 4) != 0) {
        err = "Invalid GGUF magic";
        return false;
    }
    uint32_t version = 0;
    uint64_t n_tensors = 0;
    uint64_t n_kv = 0;
    if (!r.read(version) || !r.read(n_tensors) || !r.read(n_kv)) {
        err = "Truncated GGUF header";
        return false;
    }
    if (version != 3) {
        err = "Unsupported GGUF version: " + std::to_string(version);
        return false;
    }

    uint64_t alignment = 32;
    std::string arch;
    uint32_t block_count = 0;
    uint32_t embd_len = 0;
    uint32_t expert_count = 0;
    uint32_t expert_used = 0;

    for (uint64_t i = 0; i < n_kv; ++i) {
        std::string key;
        uint32_t vt_raw = 0;
        if (!r.read_string(key) || !r.read(vt_raw)) {
            err = "Truncated GGUF KV";
            return false;
        }
        GGUFValType vt = static_cast<GGUFValType>(vt_raw);

        if (key == "general.alignment") {
            uint64_t a = 32;
            if (!r.read_u64_any(vt, a)) return false;
            alignment = a;
            continue;
        }
        if (key == "split.no") {
            uint64_t v = 0;
            if (!r.read_u64_any(vt, v)) return false;
            split_no = static_cast<uint32_t>(v);
            continue;
        }
        if (key == "split.count") {
            uint64_t v = 1;
            if (!r.read_u64_any(vt, v)) return false;
            split_count = static_cast<uint32_t>(v);
            continue;
        }

        if (!read_metadata) {
            if (!r.skip_value(vt)) { err = "Failed skipping KV " + key; return false; }
            continue;
        }

        if (key == "general.architecture" && vt == GGUFValType::STRING) {
            if (!r.read_string(arch)) return false;
        } else if (key == "qwen4exp.block_count") {
            uint64_t v = 0; if (!r.read_u64_any(vt, v)) return false;
            block_count = static_cast<uint32_t>(v);
        } else if (key == "qwen4exp.embedding_length") {
            uint64_t v = 0; if (!r.read_u64_any(vt, v)) return false;
            embd_len = static_cast<uint32_t>(v);
        } else if (key == "qwen4exp.expert_count") {
            uint64_t v = 0; if (!r.read_u64_any(vt, v)) return false;
            expert_count = static_cast<uint32_t>(v);
        } else if (key == "qwen4exp.expert_used_count") {
            uint64_t v = 0; if (!r.read_u64_any(vt, v)) return false;
            expert_used = static_cast<uint32_t>(v);
        } else if (key == "qwen4exp.ple.eos_token_id") {
            uint64_t v = 0; if (!r.read_u64_any(vt, v)) return false;
            out.ple_meta.eos_token_id = static_cast<int32_t>(v);
        } else if (key == "qwen4exp.ple.image_token_id") {
            uint64_t v = 0; if (!r.read_u64_any(vt, v)) return false;
            out.ple_meta.image_token_id = static_cast<int32_t>(v);
        } else if (key == "qwen4exp.ple.layer_multipliers" && vt == GGUFValType::ARRAY) {
            uint32_t et = 0; uint64_t n = 0;
            if (!r.read(et) || !r.read(n) || n != PLE_NGRAM) { err = "Invalid ple.layer_multipliers"; return false; }
            for (uint64_t j = 0; j < n; ++j) {
                if (!r.read_u64_any(static_cast<GGUFValType>(et), out.ple_meta.multipliers[j])) {
                    err = "Unexpected ple.layer_multipliers elem type";
                    return false;
                }
            }
        } else if (key == "qwen4exp.ple.head_offsets" && vt == GGUFValType::ARRAY) {
            uint32_t et = 0; uint64_t n = 0;
            if (!r.read(et) || !r.read(n) || n != PLE_N_HEADS) { err = "Invalid ple.head_offsets"; return false; }
            for (uint64_t j = 0; j < n; ++j) {
                uint64_t v = 0;
                if (!r.read_u64_any(static_cast<GGUFValType>(et), v)) return false;
                out.ple_meta.head_offsets[j] = static_cast<uint32_t>(v);
            }
        } else if (key == "qwen4exp.ple.head_vocab_sizes" && vt == GGUFValType::ARRAY) {
            uint32_t et = 0; uint64_t n = 0;
            if (!r.read(et) || !r.read(n) || n != PLE_N_HEADS) { err = "Invalid ple.head_vocab_sizes"; return false; }
            for (uint64_t j = 0; j < n; ++j) {
                uint64_t v = 0;
                if (!r.read_u64_any(static_cast<GGUFValType>(et), v)) return false;
                out.ple_meta.head_vocab_sizes[j] = static_cast<uint32_t>(v);
            }
        } else if (key == "tokenizer.ggml.tokens" && vt == GGUFValType::ARRAY) {
            uint32_t et = 0; uint64_t n = 0;
            if (!r.read(et) || !r.read(n) || et != static_cast<uint32_t>(GGUFValType::STRING)) {
                err = "Invalid tokenizer.ggml.tokens";
                return false;
            }
            out.tokenizer.tokens.resize(static_cast<size_t>(n));
            for (uint64_t j = 0; j < n; ++j) {
                if (!r.read_string(out.tokenizer.tokens[j])) return false;
            }
        } else if (key == "tokenizer.ggml.token_type" && vt == GGUFValType::ARRAY) {
            uint32_t et = 0; uint64_t n = 0;
            if (!r.read(et) || !r.read(n) || et != static_cast<uint32_t>(GGUFValType::INT32)) {
                err = "Invalid tokenizer.ggml.token_type";
                return false;
            }
            out.tokenizer.token_types.resize(static_cast<size_t>(n));
            for (uint64_t j = 0; j < n; ++j) {
                if (!r.read(out.tokenizer.token_types[j])) return false;
            }
        } else if (key == "tokenizer.ggml.merges" && vt == GGUFValType::ARRAY) {
            uint32_t et = 0; uint64_t n = 0;
            if (!r.read(et) || !r.read(n) || et != static_cast<uint32_t>(GGUFValType::STRING)) {
                err = "Invalid tokenizer.ggml.merges";
                return false;
            }
            out.tokenizer.merges.resize(static_cast<size_t>(n));
            for (uint64_t j = 0; j < n; ++j) {
                if (!r.read_string(out.tokenizer.merges[j])) return false;
            }
        } else if (key == "tokenizer.ggml.eos_token_id") {
            uint64_t v = 0; if (!r.read_u64_any(vt, v)) return false;
            out.tokenizer.eos_token_id = static_cast<int32_t>(v);
        } else if (key == "tokenizer.ggml.padding_token_id") {
            uint64_t v = 0; if (!r.read_u64_any(vt, v)) return false;
            out.tokenizer.padding_token_id = static_cast<int32_t>(v);
        } else if (key == "tokenizer.ggml.add_bos_token" && vt == GGUFValType::BOOL) {
            uint8_t v = 0;
            if (!r.read(v)) return false;
            out.tokenizer.add_bos = (v != 0);
        } else if (key == "tokenizer.ggml.add_eos_token" && vt == GGUFValType::BOOL) {
            uint8_t v = 0;
            if (!r.read(v)) return false;
            out.tokenizer.add_eos = (v != 0);
        } else {
            if (!r.skip_value(vt)) {
                err = "Failed skipping KV " + key;
                return false;
            }
        }
    }

    if (read_metadata) {
        if (arch != "qwen4exp") {
            err = "Expected architecture 'qwen4exp', got '" + arch + "'";
            return false;
        }
        if (block_count != N_LAYER_ALL || embd_len != D_MODEL || expert_count != N_EXPERTS || expert_used != N_EXPERTS_USED) {
            err = "Model hyperparameters do not match Qwen4-35B-A3B";
            return false;
        }
    }

    std::vector<RawTensorMeta> metas;
    metas.reserve(static_cast<size_t>(n_tensors));
    for (uint64_t i = 0; i < n_tensors; ++i) {
        RawTensorMeta m;
        if (!r.read_string(m.name) || !r.read(m.n_dims)) {
            err = "Truncated tensor info";
            return false;
        }
        if (m.n_dims == 0 || m.n_dims > 4) {
            err = "Invalid tensor n_dims for " + m.name;
            return false;
        }
        for (uint32_t d = 0; d < m.n_dims; ++d) {
            if (!r.read(m.ne[d])) return false;
        }
        uint32_t tt_raw = 0;
        if (!r.read(tt_raw) || !r.read(m.offset)) return false;
        m.type = static_cast<GGMLType>(tt_raw);
        metas.push_back(std::move(m));
    }

    uint64_t data_base = ((r.pos + alignment - 1) / alignment) * alignment;
    if (data_base > shard.size) {
        err = "GGUF data_base exceeds file size";
        return false;
    }

    for (const auto & m : metas) {
        uint64_t nb = tensor_nbytes(m.type, m.ne);
        if (nb == 0 || data_base + m.offset + nb > shard.size) {
            err = "Tensor out of shard bounds: " + m.name;
            return false;
        }
        TensorRef tref;
        tref.data = shard.addr + data_base + m.offset;
        tref.type = m.type;
        tref.n_dims = m.n_dims;
        for (int d = 0; d < 4; ++d) tref.ne[d] = m.ne[d];
        tref.nbytes = nb;
        tref.name = m.name;
        out.by_name.emplace(m.name, std::move(tref));
    }
    return true;
}

static bool bind_tensor(
        const Qwen4Weights & w,
        const std::string & name,
        TensorRef & dst,
        uint64_t ne0,
        uint64_t ne1,
        uint64_t ne2,
        GGMLType expected_type,
        std::string & err) {
    auto it = w.by_name.find(name);
    if (it == w.by_name.end()) {
        err = "Missing required tensor: " + name;
        return false;
    }
    const TensorRef & t = it->second;
    if (t.ne[0] != ne0 || t.ne[1] != ne1 || t.ne[2] != ne2 || t.type != expected_type) {
        std::ostringstream oss;
        oss << "Tensor mismatch for " << name
            << ": got (" << t.ne[0] << "," << t.ne[1] << "," << t.ne[2] << ") " << ggml_type_name(t.type)
            << ", expected (" << ne0 << "," << ne1 << "," << ne2 << ") " << ggml_type_name(expected_type);
        err = oss.str();
        return false;
    }
    dst = t;
    return true;
}

static std::string derive_shard_path(const std::string & shard1_path, uint32_t split_no, uint32_t split_count) {
    char pat1[32], patk[32];
    std::snprintf(pat1, sizeof(pat1), "-%05u-of-%05u.gguf", 1u, split_count);
    std::snprintf(patk, sizeof(patk), "-%05u-of-%05u.gguf", split_no + 1u, split_count);
    auto pos = shard1_path.rfind(pat1);
    if (pos != std::string::npos) {
        std::string res = shard1_path;
        res.replace(pos, std::strlen(pat1), patk);
        return res;
    }
    return "";
}

} // namespace

bool load_qwen4_gguf(const std::string & shard1_path, Qwen4Weights & out, std::string & err, bool load_mtp) {
    MmapShard s1;
    if (!mmap_file(shard1_path, s1, err)) return false;
    out.shards.push_back(s1);

    uint32_t split_no = 0;
    uint32_t split_count = 1;
    if (!parse_shard(out.shards[0], true, out, split_no, split_count, err)) return false;

    if (split_count > 1) {
        for (uint32_t s = 1; s < split_count; ++s) {
            std::string sp = derive_shard_path(shard1_path, s, split_count);
            if (sp.empty()) {
                err = "Cannot derive shard path for split " + std::to_string(s + 1);
                return false;
            }
            MmapShard sk;
            if (!mmap_file(sp, sk, err)) return false;
            // Shard >= 1 holds PLE per_layer_token_embd (random 10KB row reads per token).
            // Disable kernel sequential readahead so PLE doesn't bloat to >2.5GB and evict Shard 1 MoE weights.
            ::madvise(sk.addr, sk.size, MADV_RANDOM);
            out.shards.push_back(sk);
            uint32_t sno = 0, scnt = 0;
            if (!parse_shard(out.shards.back(), false, out, sno, scnt, err)) return false;
        }
    }

    // Bind global tensors
    if (!bind_tensor(out, "token_embd.weight",     out.token_embd,     D_MODEL, VOCAB_SIZE, 1, GGMLType::Q5_K, err)) return false;
    if (!bind_tensor(out, "output_hc_norm.weight", out.output_hc_norm, HC_DIM,  1,          1, GGMLType::F32,  err)) return false;
    if (!bind_tensor(out, "output_hc_down.weight", out.output_hc_down, HC_DIM,  HC_LOW_RANK,1, GGMLType::Q8_0, err)) return false;
    if (!bind_tensor(out, "output_hc_up.weight",   out.output_hc_up,   HC_LOW_RANK, HC_DIM, 1, GGMLType::Q8_0, err)) return false;
    if (!bind_tensor(out, "output.weight",         out.output,         D_MODEL, VOCAB_SIZE, 1, GGMLType::Q6_K, err)) return false;

    // Bind PLE table (shape [128, >= max_row])
    auto ple_it = out.by_name.find("per_layer_token_embd.weight");
    if (ple_it == out.by_name.end()) {
        err = "Missing per_layer_token_embd.weight (did shard 2 load?)";
        return false;
    }
    if (ple_it->second.ne[0] != PLE_HEAD_DIM || ple_it->second.type != GGMLType::IQ4_NL) {
        err = "Unexpected per_layer_token_embd.weight layout";
        return false;
    }
    out.per_layer_token_embd = ple_it->second;

    auto bind_layer = [&](int32_t il, Qwen4LayerWeights & lw) {
        const std::string p = "blk." + std::to_string(il) + ".";
        const bool mtp = il == N_LAYERS;
        const GGMLType proj_type = mtp ? GGMLType::Q5_K : GGMLType::Q8_0;
        const GGMLType hc_up_type = mtp ? GGMLType::Q5_K : GGMLType::Q6_K;
        const GGMLType exp_gate_up_type = mtp ? GGMLType::Q5_K : GGMLType::IQ4_XS;
        const GGMLType exp_down_type = mtp ? GGMLType::Q5_K : GGMLType::Q4_K;

        if (!bind_tensor(out, p + "hc_attn_norm.weight",        lw.hc_attn_norm,        HC_DIM,      1,                1, GGMLType::F32,  err)) return false;
        if (!bind_tensor(out, p + "hc_attn_down_inject.weight", lw.hc_attn_down_inject, HC_DIM,      HC_DOWN_INJ_ROWS, 1, proj_type, err)) return false;
        if (!bind_tensor(out, p + "hc_attn_up.weight",          lw.hc_attn_up,          HC_LOW_RANK, HC_DIM,           1, hc_up_type, err)) return false;
        if (!bind_tensor(out, p + "hc_ffn_norm.weight",         lw.hc_ffn_norm,         HC_DIM,      1,                1, GGMLType::F32,  err)) return false;
        if (!bind_tensor(out, p + "hc_ffn_down_inject.weight",  lw.hc_ffn_down_inject,  HC_DIM,      HC_DOWN_INJ_ROWS, 1, proj_type, err)) return false;
        if (!bind_tensor(out, p + "hc_ffn_up.weight",           lw.hc_ffn_up,           HC_LOW_RANK, HC_DIM,           1, hc_up_type, err)) return false;

        if (is_recr_layer(il)) {
            if (!bind_tensor(out, p + "attn_qkv_gate.weight",  lw.attn_qkv_gate,  D_MODEL,          SSM_QKV_GATE_ROWS, 1, GGMLType::Q5_K, err)) return false;
            if (!bind_tensor(out, p + "ssm_beta_alpha.weight", lw.ssm_beta_alpha, D_MODEL,          2 * SSM_DT_RANK,   1, GGMLType::Q8_0, err)) return false;
            if (!bind_tensor(out, p + "ssm_conv1d.weight",     lw.ssm_conv1d,     SSM_CONV_K,       SSM_CONV_DIM,      1, GGMLType::F32,  err)) return false;
            if (!bind_tensor(out, p + "ssm_dt.bias",           lw.ssm_dt_bias,    SSM_DT_RANK,      1,                 1, GGMLType::F32,  err)) return false;
            if (!bind_tensor(out, p + "ssm_a",                 lw.ssm_a,          SSM_DT_RANK,      1,                 1, GGMLType::F32,  err)) return false;
            if (!bind_tensor(out, p + "ssm_norm.weight",       lw.ssm_norm,       SSM_D_STATE,      1,                 1, GGMLType::F32,  err)) return false;
            if (!bind_tensor(out, p + "ssm_out.weight",        lw.ssm_out,        SSM_VAL_DIM,      D_MODEL,           1, GGMLType::Q8_0, err)) return false;
        } else {
            if (!bind_tensor(out, p + "attn_q.weight",         lw.attn_q,         D_MODEL,               N_Q_HEADS * HEAD_DIM * 2, 1, proj_type, err)) return false;
            if (!bind_tensor(out, p + "attn_k.weight",         lw.attn_k,         D_MODEL,               N_KV_HEADS * HEAD_DIM,    1, proj_type, err)) return false;
            if (!bind_tensor(out, p + "attn_v.weight",         lw.attn_v,         D_MODEL,               N_KV_HEADS * HEAD_DIM,    1, proj_type, err)) return false;
            if (!bind_tensor(out, p + "attn_q_norm.weight",    lw.attn_q_norm,    HEAD_DIM,              1,                        1, GGMLType::F32,  err)) return false;
            if (!bind_tensor(out, p + "attn_k_norm.weight",    lw.attn_k_norm,    HEAD_DIM,              1,                        1, GGMLType::F32,  err)) return false;
            if (!bind_tensor(out, p + "attn_output.weight",    lw.attn_output,    N_Q_HEADS * HEAD_DIM,  D_MODEL,                  1, proj_type, err)) return false;
            if (!bind_tensor(out, p + "indexer.q_proj.weight", lw.indexer_q_proj, D_MODEL,               IDX_HEADS * IDX_DIM,      1, GGMLType::BF16, err)) return false;
            if (!bind_tensor(out, p + "indexer.k_proj.weight", lw.indexer_k_proj, D_MODEL,               IDX_DIM,                  1, GGMLType::BF16, err)) return false;
            if (!bind_tensor(out, p + "indexer.q_norm.weight", lw.indexer_q_norm, IDX_DIM,               1,                        1, GGMLType::F32,  err)) return false;
            if (!bind_tensor(out, p + "indexer.k_norm.weight", lw.indexer_k_norm, IDX_DIM,               1,                        1, GGMLType::F32,  err)) return false;
        }

        if (il == PLE_LAYER) {
            if (!bind_tensor(out, p + "ple_key.weight",        lw.ple_key,        PLE_EMB_DIM, HC_DIM,  1, GGMLType::BF16, err)) return false;
            if (!bind_tensor(out, p + "ple_value.weight",      lw.ple_value,      PLE_EMB_DIM, D_MODEL, 1, GGMLType::BF16, err)) return false;
            if (!bind_tensor(out, p + "ple_norm_key.weight",   lw.ple_norm_key,   HC_DIM,      1,       1, GGMLType::F32,  err)) return false;
            if (!bind_tensor(out, p + "ple_norm_query.weight", lw.ple_norm_query, HC_DIM,      1,       1, GGMLType::F32,  err)) return false;
            if (!bind_tensor(out, p + "ple_norm_conv.weight",  lw.ple_norm_conv,  HC_DIM,      1,       1, GGMLType::F32,  err)) return false;
            if (!bind_tensor(out, p + "ple_conv1d.weight",     lw.ple_conv1d,     PLE_CONV_K,  HC_DIM,  1, GGMLType::F16,  err)) return false;
        }

        if (!bind_tensor(out, p + "ffn_gate_inp.weight",       lw.ffn_gate_inp,       D_MODEL,     N_EXPERTS,   1,         GGMLType::F32,    err)) return false;
        if (!bind_tensor(out, p + "ffn_gate_exps.weight",      lw.ffn_gate_exps,      D_MODEL,     D_FF_EXP,    N_EXPERTS, exp_gate_up_type, err)) return false;
        if (!bind_tensor(out, p + "ffn_up_exps.weight",        lw.ffn_up_exps,        D_MODEL,     D_FF_EXP,    N_EXPERTS, exp_gate_up_type, err)) return false;
        if (!bind_tensor(out, p + "ffn_down_exps.weight",      lw.ffn_down_exps,      D_FF_EXP,    D_MODEL,     N_EXPERTS, exp_down_type,   err)) return false;
        if (!bind_tensor(out, p + "ffn_gate_inp_shexp.weight", lw.ffn_gate_inp_shexp, D_MODEL,     1,           1,         GGMLType::F32,    err)) return false;
        if (!bind_tensor(out, p + "ffn_gate_shexp.weight",     lw.ffn_gate_shexp,     D_MODEL,     D_FF_SHEXP,  1,         proj_type,   err)) return false;
        if (!bind_tensor(out, p + "ffn_up_shexp.weight",       lw.ffn_up_shexp,       D_MODEL,     D_FF_SHEXP,  1,         proj_type,   err)) return false;
        if (!bind_tensor(out, p + "ffn_down_shexp.weight",     lw.ffn_down_shexp,     D_FF_SHEXP,  D_MODEL,     1,         proj_type,   err)) return false;
        return true;
    };

    for (int32_t il = 0; il < N_LAYERS; ++il) {
        if (!bind_layer(il, out.layers[il])) return false;
    }

    if (load_mtp) {
        Qwen4MtpWeights mtp;
        if (!bind_layer(N_LAYERS, mtp.layer)) return false;
        const std::string p = "blk." + std::to_string(N_LAYERS) + ".nextn.";
        if (!bind_tensor(out, p + "eh_proj.weight",      mtp.eh_proj,   2 * D_MODEL, D_MODEL,     1, GGMLType::Q5_K, err)) return false;
        if (!bind_tensor(out, p + "enorm.weight",        mtp.enorm,     D_MODEL,     1,           1, GGMLType::F32,  err)) return false;
        if (!bind_tensor(out, p + "hnorm.weight",        mtp.hnorm,     HC_DIM,      1,           1, GGMLType::F32,  err)) return false;
        if (!bind_tensor(out, p + "hc_head_norm.weight", mtp.head_norm, HC_DIM,      1,           1, GGMLType::F32,  err)) return false;
        if (!bind_tensor(out, p + "hc_head_down.weight", mtp.head_down, HC_DIM,      HC_LOW_RANK, 1, GGMLType::Q5_K, err)) return false;
        if (!bind_tensor(out, p + "hc_head_up.weight",   mtp.head_up,   HC_LOW_RANK, HC_DIM,      1, GGMLType::Q5_K, err)) return false;
        out.mtp = std::move(mtp);
    }
    return true;
}

} // namespace qwen4
