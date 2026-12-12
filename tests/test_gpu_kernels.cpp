#include "cpu_ops.hpp"
#include "gguf_loader.hpp"
#include "gpu_kernels.hpp"
#include "gpu_mtp_draft.hpp"
#include "output_t2_xmx.hpp"
#include "moe_hit_fast.hpp"
#include "moe_prefill_gpu.hpp"
#include "moe_prefill_i8.hpp"
#include "qsa_sparse_gpu.hpp"
#include "hcfast.hpp"
#include "hcnext.hpp"
#include "qsa_verify_t2.hpp"
#include "quant.hpp"
#include "runtime_env.hpp"
#include "state.hpp"
#ifdef QWEN4_ZE_COPY
#include "expert_copy.hpp"
#endif

#include <sycl/sycl.hpp>
#include <sycl/ext/oneapi/experimental/graph.hpp>

#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <omp.h>
#include <algorithm>
#include <random>
#include <thread>
#include <vector>

using namespace qwen4;

namespace {

struct ErrMetrics {
    double cos_sim = 0.0;
    double max_abs = 0.0;
    double max_rel = 0.0;
};

ErrMetrics compare_f32(const float * ref, const float * got, size_t n) {
    double dot = 0.0, na = 0.0, nb = 0.0;
    double max_abs = 0.0, max_rel = 0.0;
    for (size_t i = 0; i < n; ++i) {
        const double a = ref[i];
        const double b = got[i];
        if (!std::isfinite(a) || !std::isfinite(b)) {
            return {0.0, INFINITY, INFINITY};
        }
        dot += a * b;
        na += a * a;
        nb += b * b;
        const double diff = std::abs(a - b);
        if (diff > max_abs) max_abs = diff;
        const double denom = std::max(std::abs(a), 1e-3);
        if (diff / denom > max_rel) max_rel = diff / denom;
    }
    const double cos_sim = (na > 0.0 && nb > 0.0) ? (dot / (std::sqrt(na) * std::sqrt(nb))) : 1.0;
    return {cos_sim, max_abs, max_rel};
}

void cpu_matmul_exact_f32(
        const void * w_data,
        GGMLType w_type,
        int32_t n_in,
        int32_t n_out,
        const float * x,
        float * y,
        int32_t n_tokens) {
    const size_t row_bytes = (static_cast<size_t>(n_in) / ggml_type_block_size(w_type)) * ggml_type_byte_size(w_type);
    const uint8_t * base = static_cast<const uint8_t *>(w_data);
    #pragma omp parallel for schedule(static)
    for (int32_t r = 0; r < n_out; ++r) {
        const uint8_t * rp = base + static_cast<size_t>(r) * row_bytes;
        for (int32_t t = 0; t < n_tokens; ++t) {
            y[t * n_out + r] = vec_dot_f32(w_type, rp, x + t * n_in, n_in);
        }
    }
}

void fill_pattern(std::vector<float> & v, uint32_t seed, float scale = 0.1f) {
    for (size_t i = 0; i < v.size(); ++i) {
        const uint32_t h = (static_cast<uint32_t>(i) * 2654435761u) ^ seed;
        const int32_t s = static_cast<int32_t>(h & 0xFFFFu) - 32768;
        v[i] = static_cast<float>(s) * (scale / 32768.0f);
    }
}

bool check_pass(const char * name, const ErrMetrics & m, double cos_min = 0.99999, double abs_max = 1e-3) {
    const bool ok = (m.cos_sim >= cos_min) && (m.max_abs <= abs_max || m.max_rel <= 1e-4);
    std::printf("  [%s] %-42s  cos=%.9f  max_abs=%.3e  max_rel=%.3e\n",
                ok ? "PASS" : "FAIL", name, m.cos_sim, m.max_abs, m.max_rel);
    return ok;
}

} // namespace

int main(int argc, char ** argv) {
    bool do_bench = false;
    std::string model_path;
    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--bench") == 0) do_bench = true;
        else if (model_path.empty()) model_path = argv[i];
        else {
            std::fprintf(stderr, "Usage: %s [--bench] [model.gguf]\n", argv[0]);
            return 1;
        }
    }
    if (model_path.empty()) model_path = model_path_from_env();
    if (model_path.empty()) {
        std::fprintf(stderr, "Specify a GGUF model path or set QWEN4_MODEL_PATH\n");
        return 1;
    }
    configure_runtime_env();
    omp_set_num_threads(omp_get_num_procs());
    Qwen4Weights weights;
    std::string err;
    if (!load_qwen4_gguf(model_path, weights, err)) {
        std::fprintf(stderr, "Failed loading weights: %s\n", err.c_str());
        return 1;
    }

    sycl::device dev(sycl::gpu_selector_v);
    sycl::queue q(dev, sycl::property::queue::in_order{});
    std::printf("Running GPU kernel tests on: %s\n\n", dev.get_info<sycl::info::device::name>().c_str());

    bool all_ok = true;
    {
        namespace graph = sycl::ext::oneapi::experimental;
        constexpr size_t bytes = 2 * (gpu::CTRL_PKG_HDR_BYTES + D_MODEL * sizeof(float));
        auto * device = sycl::malloc_device<uint8_t>(bytes, q);
        auto * package = sycl::malloc_host<uint8_t>(bytes, q);
        auto * flags = sycl::malloc_host<uint32_t>(64, q);
        std::vector<uint8_t> expected(bytes);
        bool visible = true;
        {
            graph::command_graph<graph::graph_state::modifiable> recording(q.get_context(), dev);
            recording.begin_recording(q);
            q.memcpy(package, device, bytes);
            gpu::launch_host_flag_set(q, flags);
            gpu::launch_host_flag_wait(q, flags + 16, 700000, flags + 32, flags + 48);
            recording.end_recording(q);
            auto replay = recording.finalize();
            for (int pass = 0; pass < 3; ++pass) {
                for (size_t index = 0; index < bytes; ++index) expected[index] = (index * 17 + pass * 53 + 1) % 251;
                q.memcpy(device, expected.data(), bytes).wait_and_throw();
                std::fill_n(flags, 64, 0u);
                std::memset(package, 0, bytes);
                bool matched = false;
                std::jthread consumer([&] {
                    const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(3);
                    while (!std::atomic_ref(flags[0]).load(std::memory_order_acquire)) {
                        if (std::chrono::steady_clock::now() >= deadline) return;
                        _mm_pause();
                    }
                    matched = std::memcmp(package, expected.data(), bytes) == 0;
                    std::atomic_ref(flags[16]).store(1u, std::memory_order_release);
                });
                q.ext_oneapi_graph(replay).wait_and_throw();
                consumer.join();
                visible &= matched && flags[48] == 0;
            }
        }
        std::printf("  [%s] Routing package visible to CPU before graph completion\n", visible ? "PASS" : "FAIL");
        all_ok &= visible;
        sycl::free(flags, q);
        sycl::free(package, q);
        sycl::free(device, q);
    }
#ifdef QWEN4_ZE_COPY
    {
        gpu::ExpertCopyQueue copies;
        constexpr int buffers = 4;
        constexpr size_t bytes = EXP_GATE_BYTES + EXP_UP_BYTES + EXP_DOWN_BYTES;
        if (copies.init(q.get_context(), dev, buffers)) {
            auto * source = sycl::malloc_host<uint8_t>(buffers * bytes, q);
            auto * destination = sycl::malloc_device<uint8_t>(buffers * bytes, q);
            std::vector<uint8_t> result(buffers * bytes);
            bool exact = true;
            for (size_t piece : {16384u, 12288u, 32768u}) {
                for (size_t index = 0; index < result.size(); ++index) {
                    source[index] = static_cast<uint8_t>((index * 37 + index / 4096 + piece / 1024) % 251);
                }
                for (int slot = 0; slot < buffers; ++slot) {
                    copies.submit(slot, destination + slot * bytes, source + slot * bytes, bytes, piece);
                }
                const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(5);
                for (int slot = buffers - 1; slot >= 0; --slot) {
                    while (!copies.complete(slot)) {
                        if (std::chrono::steady_clock::now() > deadline) throw std::runtime_error("expert copy timeout");
                    }
                }
                q.memcpy(result.data(), destination, result.size()).wait_and_throw();
                exact &= std::memcmp(result.data(), source, result.size()) == 0;
            }
            std::printf("  [%s] Level Zero expert copy, fence reuse and partial final pieces\n", exact ? "PASS" : "FAIL");
            all_ok &= exact;
            sycl::free(destination, q);
            sycl::free(source, q);
        }
    }
#endif
    {
        constexpr size_t cases = 1u << 16;
        auto * decoded = sycl::malloc_shared<sycl::uint2>(cases, q);
        auto packed_word = [](uint32_t i) { return i | ((i * 0x9e37u) << 16); };
        q.parallel_for(sycl::range<1>(cases), [=](sycl::id<1> id) {
            decoded[id[0]] = gpu::moehit::decode_iq4_xs_word(packed_word(id[0]));
        }).wait_and_throw();
        bool ok = true;
        for (size_t i = 0; i < cases; ++i) {
            const uint32_t indices = packed_word(i);
            for (int byte = 0; byte < 4; ++byte) {
                for (int half = 0; half < 2; ++half) {
                    const uint32_t index = (indices >> (8 * byte + 4 * half)) & 15u;
                    ok &= ((decoded[i][half] >> (8 * byte)) & 255u) == gpu::moehit::KVAL_U8_SEL[index];
                }
            }
        }
        std::printf("  [%s] IQ4_XS low/high bytes for 65536 packed words\n", ok ? "PASS" : "FAIL");
        all_ok &= ok;
        sycl::free(decoded, q);
    }
    {
        constexpr int chunks = 7, count = 28735;
        auto * logits = sycl::malloc_shared<float>(2 * count, q);
        auto * winners = sycl::malloc_shared<gpu::TopKEntry>(2 * chunks * 5, q);
        std::array<gpu::TopKEntry, 2 * chunks * 5> expected;
        expected.fill({INT32_MAX, -3.4e38f});
        for (int row = 0; row < 2; ++row) {
            for (int chunk = 0; chunk < chunks; ++chunk) {
                const int begin = chunk * count / chunks;
                auto * best = expected.data() + (row * chunks + chunk) * 5;
                for (int token = begin; token < (chunk + 1) * count / chunks; ++token) {
                    const int offset = token - begin;
                    float value = static_cast<float>((offset * 13 + row) % 17);
                    if (chunk == 0) value = NAN;
                    if (chunk == 1) value = offset % 2 ? 0.0f : -0.0f;
                    if (chunk == 2) value = offset % 256 == 0 ? INFINITY : -INFINITY;
                    if (chunk == 3 && offset >= 3) value = NAN;
                    logits[row * count + token] = value;
                    gpu::TopKEntry entry{token, value};
                    for (int rank = 0; rank < 5; ++rank) {
                        if (gpu::topk_better(entry, best[rank])) std::swap(entry, best[rank]);
                    }
                }
            }
        }
        gpu::launch_topk5_f32_t2(q, logits, count, winners, chunks);
        q.wait_and_throw();
        bool ok = std::memcmp(winners, expected.data(), sizeof(expected)) == 0;
        gpu::launch_topk5_f32(q, logits + count, count, winners, chunks);
        q.wait_and_throw();
        ok &= std::memcmp(winners, expected.data() + chunks * 5, chunks * 5 * sizeof(*winners)) == 0;
        std::printf("  [%s] Top-5 across uneven chunks, ties, signed zeros and NaNs\n", ok ? "PASS" : "FAIL");
        all_ok &= ok;
        sycl::free(winners, q);
        sycl::free(logits, q);
    }
    {
        constexpr int chunks = gpu::mtp::ARGMAX_CHUNKS;
        auto * logits = sycl::malloc_shared<float>(VOCAB_SIZE, q);
        auto * winners = sycl::malloc_shared<gpu::TopKEntry>(chunks, q);
        std::array<gpu::TopKEntry, chunks> expected;
        for (int c = 0; c < chunks; ++c) {
            expected[c] = {INT32_MAX, -3.4e38f};
            for (int i = c * VOCAB_SIZE / chunks; i < (c + 1) * VOCAB_SIZE / chunks; ++i) {
                logits[i] = c == 0 || i % 17 == 0 ? NAN : static_cast<float>(i % 19 - 9);
                const gpu::TopKEntry entry{i, logits[i]};
                if (gpu::topk_better(entry, expected[c])) expected[c] = entry;
            }
        }
        gpu::mtp::launch_mtp_argmax(q, logits, winners);
        q.wait_and_throw();
        bool ok = true;
        for (int c = 0; c < chunks; ++c) {
            ok &= winners[c].id == expected[c].id && winners[c].val == expected[c].val;
        }
        std::printf("  [%s] MTP argmax with ties and NaNs\n", ok ? "PASS" : "FAIL");
        all_ok &= ok;
        sycl::free(winners, q);
        sycl::free(logits, q);
    }

    {
        // A token with all of its experts on the GPU can finish before the host
        // publishes. If only row 1 misses, it must still report a host timeout.
        auto * plan = sycl::malloc_shared<gpu::DeviceHitPlan>(4, q);
        auto * res = sycl::malloc_shared<float>(4 * HC_DIM, q);
        auto * norm = sycl::malloc_shared<float>(HC_DIM, q);
        auto * block = sycl::malloc_shared<float>(4 * D_MODEL, q);
        auto * extra = sycl::malloc_host<float>(4 * D_MODEL, q);
        auto * inject = sycl::malloc_shared<float>(4 * HC_MULT, q);
        auto * xn = sycl::malloc_device<float>(4 * HC_DIM, q);
        auto * flags = sycl::malloc_host<uint32_t>(48, q);
        std::fill_n(norm, HC_DIM, 1.0f);
        std::fill_n(block, 4 * D_MODEL, 1.0f);
        std::fill_n(extra, 4 * D_MODEL, 4.0f);
        std::fill_n(inject, 4 * HC_MULT, 0.0f);
        const struct { int misses[2]; uint32_t flag; bool timeout; } cases[] = {
            {{0, 0}, 0, false}, {{1, 0}, 0x82, false}, {{0, 1}, 0x84, false},
            {{1, 1}, 0x86, false}, {{0, 1}, 0, true}
        };
        bool ok = true;
        for (const auto & c : cases) {
            std::fill_n(res, 2 * HC_DIM, 0.0f);
            plan[0].miss_count = c.misses[0];
            plan[1].miss_count = c.misses[1];
            flags[0] = c.flag;
            flags[16] = flags[32] = 0;
            gpu::hcfast::launch_hc_combine_rmsnorm_f32_batch<2>(
                q, res, block, extra, inject, norm, xn, flags, 8, flags + 16, flags + 32, plan);
            q.wait_and_throw();
            ok &= (flags[32] != 0) == c.timeout;
            ok &= (flags[16] != 0) == (c.misses[0] || c.misses[1]);
            for (int t = 0; t < 2; ++t) {
                const float expected = c.misses[t] && !c.timeout ? 5.0f : 1.0f;
                ok &= std::all_of(res + t * HC_DIM, res + (t + 1) * HC_DIM,
                                  [=](float v) { return v == expected; });
            }
        }
        std::printf("  [%s] HC two-token CPU expert waits and timeout reporting\n", ok ? "PASS" : "FAIL");
        all_ok &= ok;
        bool wide_ok = true;
        for (int mask = 0; mask < 16; ++mask) {
            std::fill_n(res, 4 * HC_DIM, 0.0f);
            std::fill_n(flags, 48, 0u);
            const bool timeout = mask == 8;
            if (!timeout) flags[0] = 0x80u | (mask << 1);
            for (int row = 0; row < 4; ++row) plan[row].miss_count = (mask >> row) & 1;
            gpu::hcfast::launch_hc_combine_rmsnorm_f32_batch<4>(
                q, res, block, extra, inject, norm, xn, flags, 8, flags + 16, flags + 32, plan);
            q.wait_and_throw();
            for (int row = 0; row < 4; ++row) {
                const bool missing = (mask >> row) & 1;
                wide_ok &= (flags[16 + row] != 0) == missing;
                wide_ok &= (flags[32 + row] != 0) == (timeout && missing);
                const float expected = missing && !timeout ? 5.0f : 1.0f;
                wide_ok &= std::all_of(res + row * HC_DIM, res + (row + 1) * HC_DIM,
                                       [=](float value) { return value == expected; });
            }
        }
        std::printf("  [%s] HC four-token CPU expert waits and timeout reporting\n", wide_ok ? "PASS" : "FAIL");
        all_ok &= wide_ok;
        sycl::free(plan, q); sycl::free(res, q); sycl::free(norm, q); sycl::free(block, q);
        sycl::free(extra, q); sycl::free(inject, q); sycl::free(xn, q); sycl::free(flags, q);
    }

    // 1. Test all 7 quantized matmul formats at n_tokens = 1 and n_tokens = 5
    std::printf("=== 1. Quantized GEMV/GEMM Tests (n_tokens=1 and n_tokens=5 vs vec_dot_f32) ===\n");
    struct MatTest {
        const char * label;
        const uint8_t * data;
        GGMLType type;
        int32_t n_in;
        int32_t n_out;
        size_t nbytes;
    };

    const auto & b0 = weights.layers[0];
    const auto & b3 = weights.layers[3];
    const size_t q6_row_bytes = (D_MODEL / 256) * ggml_type_byte_size(GGMLType::Q6_K);

    std::vector<MatTest> tests = {
        {"F32    blk.0.ffn_gate_inp (2048->256)",      b0.ffn_gate_inp.data,        GGMLType::F32,    D_MODEL,     N_EXPERTS,         static_cast<size_t>(b0.ffn_gate_inp.nbytes)},
        {"BF16   blk.3.indexer.q_proj (2048->512)",    b3.indexer_q_proj.data,      GGMLType::BF16,   D_MODEL,     IDX_HEADS * IDX_DIM, static_cast<size_t>(b3.indexer_q_proj.nbytes)},
        {"Q8_0   blk.3.attn_k (2048->512)",            b3.attn_k.data,              GGMLType::Q8_0,   D_MODEL,     N_KV_HEADS * HEAD_DIM, static_cast<size_t>(b3.attn_k.nbytes)},
        {"Q8_0   blk.0.hc_attn_down (8192->260)",      b0.hc_attn_down_inject.data, GGMLType::Q8_0,   HC_DIM,      HC_DOWN_INJ_ROWS,  static_cast<size_t>(b0.hc_attn_down_inject.nbytes)},
        {"Q5_K   blk.0.attn_qkv_gate (2048->12288)",   b0.attn_qkv_gate.data,       GGMLType::Q5_K,   D_MODEL,     SSM_QKV_GATE_ROWS, static_cast<size_t>(b0.attn_qkv_gate.nbytes)},
        {"Q6_K   blk.0.hc_attn_up (256->8192)",        b0.hc_attn_up.data,          GGMLType::Q6_K,   HC_LOW_RANK, HC_DIM,            static_cast<size_t>(b0.hc_attn_up.nbytes)},
        {"Q6_K   output.weight slice (2048->4096)",    weights.output.data,         GGMLType::Q6_K,   D_MODEL,     4096,              4096ULL * q6_row_bytes},
        {"IQ4_XS blk.0.gate_exps[0] (2048->512)",      b0.ffn_gate_exps.data,       GGMLType::IQ4_XS, D_MODEL,     D_FF_EXP,          EXP_GATE_BYTES},
        {"Q4_K   blk.0.down_exps[0] (512->2048)",      b0.ffn_down_exps.data,       GGMLType::Q4_K,   D_FF_EXP,    D_MODEL,           EXP_DOWN_BYTES},
    };

    for (const auto & mt : tests) {
        const size_t gpu_bytes = gpu::gpu_dense_row_bytes(mt.type, mt.n_in) * static_cast<size_t>(mt.n_out);
        std::vector<uint8_t> packed_tmp;
        const uint8_t * upload_ptr = mt.data;
        if (mt.type == GGMLType::Q8_0) {
            packed_tmp.resize(gpu_bytes);
            gpu::pack_q8_0_padded(mt.data, packed_tmp.data(), (static_cast<size_t>(mt.n_in) / 32) * mt.n_out);
            upload_ptr = packed_tmp.data();
        } else if (mt.type == GGMLType::Q6_K) {
            packed_tmp.resize(gpu_bytes);
            gpu::pack_q6_k_padded(mt.data, packed_tmp.data(), (static_cast<size_t>(mt.n_in) / 256) * mt.n_out);
            upload_ptr = packed_tmp.data();
        }
        uint8_t * d_w = sycl::malloc_device<uint8_t>(gpu_bytes, q);
        float * d_x   = sycl::malloc_device<float>(static_cast<size_t>(5) * mt.n_in, q);
        float * d_y   = sycl::malloc_device<float>(static_cast<size_t>(5) * mt.n_out, q);
        if (!d_w || !d_x || !d_y) {
            std::fprintf(stderr, "VRAM alloc failed on %s\n", mt.label);
            return 1;
        }
        q.memcpy(d_w, upload_ptr, gpu_bytes).wait_and_throw();

        if (mt.type == GGMLType::BF16 && mt.n_out == IDX_HEADS * IDX_DIM) {
            std::vector<float> input(2 * mt.n_in);
            fill_pattern(input, 0x31a7u);
            auto * keys = sycl::malloc_device<uint8_t>(b3.indexer_k_proj.nbytes, q);
            q.memcpy(keys, b3.indexer_k_proj.data, b3.indexer_k_proj.nbytes);
            q.memcpy(d_x, input.data(), input.size() * sizeof(float));
            std::vector<float> separate(2 * (mt.n_out + IDX_DIM)), combined(separate.size());
            gpu::fast::launch_matmul_bf16_t2_fast(q, d_w, mt.n_in, mt.n_out, d_x, d_y);
            gpu::fast::launch_matmul_bf16_t2_fast(q, keys, mt.n_in, IDX_DIM, d_x, d_y + 2 * mt.n_out);
            q.memcpy(separate.data(), d_y, separate.size() * sizeof(float));
            q.memset(d_y, 0, separate.size() * sizeof(float));
            gpu::fast::launch_matmul_bf16_t2_fast(q, keys, mt.n_in, IDX_DIM, d_x, d_y + 2 * mt.n_out, d_w, mt.n_out, d_y);
            q.memcpy(combined.data(), d_y, combined.size() * sizeof(float)).wait_and_throw();
            const bool exact = combined == separate;
            std::printf("  [%s] Joint BF16 indexer projections\n", exact ? "PASS" : "FAIL");
            all_ok &= exact;
            sycl::free(keys, q);
        }
        for (int32_t nt : {1, 5}) {
            std::vector<float> hx(static_cast<size_t>(nt) * mt.n_in);
            fill_pattern(hx, 0x1234u + nt, 0.25f);
            std::vector<float> href(static_cast<size_t>(nt) * mt.n_out);
            std::vector<float> hgot(static_cast<size_t>(nt) * mt.n_out);

            cpu_matmul_exact_f32(mt.data, mt.type, mt.n_in, mt.n_out, hx.data(), href.data(), nt);

            q.memcpy(d_x, hx.data(), hx.size() * sizeof(float));
            gpu::launch_matmul(q, mt.type, d_w, mt.n_in, mt.n_out, d_x, mt.n_in, d_y, mt.n_out, nt);
            q.memcpy(hgot.data(), d_y, hgot.size() * sizeof(float)).wait_and_throw();

            char title[96];
            std::snprintf(title, sizeof(title), "%s [T=%d]", mt.label, nt);
            all_ok &= check_pass(title, compare_f32(href.data(), hgot.data(), hgot.size()));
        }

        sycl::free(d_w, q);
        sycl::free(d_x, q);
        sycl::free(d_y, q);
    }

    // 2. Test DeltaNet conv1d+SiLU+L2Norm+FusedRecurrent at n_tokens=1 and n_tokens=5
    std::printf("\n=== 2. DeltaNet Conv+Recurrent Kernel Tests (n_tokens=1 and n_tokens=5) ===\n");
    {
        for (int32_t nt : {1, 5}) {
            std::vector<float> h_qkvz(static_cast<size_t>(nt) * SSM_QKV_GATE_ROWS);
            std::vector<float> h_ba(static_cast<size_t>(nt) * 2 * SSM_DT_RANK);
            std::vector<float> h_hist_init(static_cast<size_t>(SSM_CONV_HIST) * SSM_CONV_DIM);
            std::vector<float> h_ssm_init(static_cast<size_t>(SSM_DT_RANK) * SSM_D_STATE * SSM_D_STATE);
            fill_pattern(h_qkvz, 0x2200u + nt, 0.2f);
            fill_pattern(h_ba, 0x3300u + nt, 0.3f);
            fill_pattern(h_hist_init, 0x4400u + nt, 0.1f);
            fill_pattern(h_ssm_init, 0x5500u + nt, 0.05f);

            // CPU reference (exact match to conv + L2Norm + recurrent core of cpu_ops.cpp:457-557)
            std::vector<float> ref_hist = h_hist_init;
            std::vector<float> ref_ssm  = h_ssm_init;
            std::vector<float> ref_conv(static_cast<size_t>(nt) * SSM_CONV_DIM, 0.0f);
            std::vector<float> ref_out(static_cast<size_t>(nt) * SSM_VAL_DIM, 0.0f);

            const float * cw = b0.ssm_conv1d.as<float>();
            for (int32_t c = 0; c < SSM_CONV_DIM; ++c) {
                auto sample = [&](int32_t idx) -> float {
                    if (idx < 0) return ref_hist[(SSM_CONV_HIST + idx) * SSM_CONV_DIM + c];
                    return h_qkvz[idx * SSM_QKV_GATE_ROWS + c];
                };
                for (int32_t t = 0; t < nt; ++t) {
                    const float acc = cw[c*4+0]*sample(t-3) + cw[c*4+1]*sample(t-2) + cw[c*4+2]*sample(t-1) + cw[c*4+3]*sample(t);
                    ref_conv[t * SSM_CONV_DIM + c] = acc / (1.0f + std::exp(-acc));
                }
            }
            for (int32_t t = 0; t < nt; ++t) {
                for (int32_t h = 0; h < SSM_N_GROUP; ++h) {
                    l2_norm_f32(ref_conv.data() + t * SSM_CONV_DIM + h * SSM_D_STATE, SSM_D_STATE, RMS_EPS);
                    l2_norm_f32(ref_conv.data() + t * SSM_CONV_DIM + SSM_KEY_DIM + h * SSM_D_STATE, SSM_D_STATE, RMS_EPS);
                }
            }
            const float * dtb = b0.ssm_dt_bias.as<float>();
            const float * ssa = b0.ssm_a.as<float>();
            const float * ssn = b0.ssm_norm.as<float>();
            const float q_scale = 1.0f / std::sqrt(static_cast<float>(SSM_D_STATE));
            for (int32_t vh = 0; vh < SSM_DT_RANK; ++vh) {
                const int32_t qh = vh % SSM_N_GROUP, kh = vh % SSM_N_GROUP;
                float * S = ref_ssm.data() + vh * SSM_D_STATE * SSM_D_STATE;
                for (int32_t t = 0; t < nt; ++t) {
                    const float * qd = ref_conv.data() + t * SSM_CONV_DIM + qh * SSM_D_STATE;
                    const float * kd = ref_conv.data() + t * SSM_CONV_DIM + SSM_KEY_DIM + kh * SSM_D_STATE;
                    const float * vd = ref_conv.data() + t * SSM_CONV_DIM + 2 * SSM_KEY_DIM + vh * SSM_D_STATE;
                    const float beta = 1.0f / (1.0f + std::exp(-h_ba[t * 2 * SSM_DT_RANK + vh]));
                    const float a_dt = h_ba[t * 2 * SSM_DT_RANK + SSM_DT_RANK + vh] + dtb[vh];
                    const float sp = (a_dt > 20.0f) ? a_dt : std::log1p(std::exp(a_dt));
                    const float decay = std::exp(sp * ssa[vh]);
                    for (size_t i = 0; i < SSM_D_STATE * SSM_D_STATE; ++i) S[i] *= decay;
                    float nb[SSM_D_STATE]{};
                    for (int j = 0; j < SSM_D_STATE; ++j) {
                        float sum = 0.0f;
                        for (int i = 0; i < SSM_D_STATE; ++i) sum += S[j * SSM_D_STATE + i] * kd[i];
                        const float delta = (vd[j] - sum) * beta;
                        for (int i = 0; i < SSM_D_STATE; ++i) S[j * SSM_D_STATE + i] += delta * kd[i];
                        float sq = 0.0f;
                        for (int i = 0; i < SSM_D_STATE; ++i) sq += S[j * SSM_D_STATE + i] * qd[i];
                        nb[j] = sq * q_scale;
                    }
                    rmsnorm_f32(nb, ssn, nb, SSM_D_STATE, RMS_EPS);
                    const float * zd = h_qkvz.data() + t * SSM_QKV_GATE_ROWS + SSM_CONV_DIM + vh * SSM_D_STATE;
                    float * od = ref_out.data() + t * SSM_VAL_DIM + vh * SSM_D_STATE;
                    for (int j = 0; j < SSM_D_STATE; ++j) {
                        od[j] = nb[j] * (1.0f / (1.0f + std::exp(-zd[j])));
                    }
                }
            }

            float * d_qkvz   = sycl::malloc_device<float>(h_qkvz.size(), q);
            float * d_ba     = sycl::malloc_device<float>(h_ba.size(), q);
            float * d_cw     = sycl::malloc_device<float>(SSM_CONV_K * SSM_CONV_DIM, q);
            float * d_dtb    = sycl::malloc_device<float>(SSM_DT_RANK, q);
            float * d_ssa    = sycl::malloc_device<float>(SSM_DT_RANK, q);
            float * d_ssn    = sycl::malloc_device<float>(SSM_D_STATE, q);
            float * d_hist   = sycl::malloc_device<float>(h_hist_init.size(), q);
            float * d_ssm    = sycl::malloc_device<float>(h_ssm_init.size(), q);
            float * d_cout   = sycl::malloc_device<float>(ref_conv.size(), q);
            float * d_aout   = sycl::malloc_device<float>(ref_out.size(), q);

            q.memcpy(d_qkvz, h_qkvz.data(), h_qkvz.size() * sizeof(float));
            q.memcpy(d_ba,   h_ba.data(),   h_ba.size() * sizeof(float));
            q.memcpy(d_cw,   cw,            SSM_CONV_K * SSM_CONV_DIM * sizeof(float));
            q.memcpy(d_dtb,  dtb,           SSM_DT_RANK * sizeof(float));
            q.memcpy(d_ssa,  ssa,           SSM_DT_RANK * sizeof(float));
            q.memcpy(d_ssn,  ssn,           SSM_D_STATE * sizeof(float));
            q.memcpy(d_hist, h_hist_init.data(), h_hist_init.size() * sizeof(float));
            q.memcpy(d_ssm,  h_ssm_init.data(),  h_ssm_init.size() * sizeof(float));

            if (nt == 1) {
                gpu::launch_deltanet_conv_silu_l2norm_t1(q, d_qkvz, d_cw, d_hist, d_cout);
            } else {
                gpu::launch_deltanet_conv_silu_update(q, d_qkvz, d_cw, d_hist, d_cout, nt);
                gpu::launch_deltanet_l2_norm_qk(q, d_cout, nt);
            }
            gpu::launch_deltanet_recurrent_fused(q, d_cout, d_qkvz, d_ba, d_dtb, d_ssa, d_ssn, d_ssm, d_aout, nt);

            std::vector<float> got_out(ref_out.size());
            std::vector<float> got_ssm(ref_ssm.size());
            q.memcpy(got_out.data(), d_aout, got_out.size() * sizeof(float));
            q.memcpy(got_ssm.data(), d_ssm,  got_ssm.size() * sizeof(float));
            q.wait_and_throw();

            char t1[64], t2[64];
            std::snprintf(t1, sizeof(t1), "DeltaNet attn_out [T=%d]", nt);
            std::snprintf(t2, sizeof(t2), "DeltaNet ssm_state [T=%d]", nt);
            all_ok &= check_pass(t1, compare_f32(ref_out.data(), got_out.data(), got_out.size()));
            all_ok &= check_pass(t2, compare_f32(ref_ssm.data(), got_ssm.data(), got_ssm.size()));

            sycl::free(d_qkvz, q); sycl::free(d_ba, q); sycl::free(d_cw, q); sycl::free(d_dtb, q);
            sycl::free(d_ssa, q); sycl::free(d_ssn, q); sycl::free(d_hist, q); sycl::free(d_ssm, q);
            sycl::free(d_cout, q); sycl::free(d_aout, q);
        }
    }

    // 3. Test QSA Indexer Score on nv = 600 FP16 pooled keys
    std::printf("\n=== 3. QSA Indexer Score Kernel Test (nv=600) ===\n");
    {
        constexpr int32_t NV = 600;
        std::vector<float> h_iq(IDX_HEADS * IDX_DIM);
        std::vector<float> h_pk_f32(NV * IDX_DIM);
        fill_pattern(h_iq, 0x777u, 1.0f);
        fill_pattern(h_pk_f32, 0x888u, 1.0f);
        std::vector<uint16_t> h_pk_f16(NV * IDX_DIM);
        for (size_t i = 0; i < h_pk_f32.size(); ++i) {
            h_pk_f16[i] = fp32_to_fp16(h_pk_f32[i]);
        }

        const float idx_scale = 1.0f / std::sqrt(static_cast<float>(IDX_DIM));
        std::vector<float> ref_sc(NV);
        for (int32_t b = 0; b < NV; ++b) {
            float sc = 0.0f;
            for (int h = 0; h < IDX_HEADS; ++h) {
                float qk = 0.0f;
                for (int d = 0; d < IDX_DIM; ++d) {
                    qk += h_iq[h * IDX_DIM + d] * fp16_to_fp32(h_pk_f16[b * IDX_DIM + d]);
                }
                if (qk > 0.0f) sc += qk;
            }
            ref_sc[b] = sc * idx_scale;
        }

        float * d_iq = sycl::malloc_device<float>(h_iq.size(), q);
        uint16_t * d_pk = sycl::malloc_device<uint16_t>(h_pk_f16.size(), q);
        float * d_sc = sycl::malloc_device<float>(NV, q);
        q.memcpy(d_iq, h_iq.data(), h_iq.size() * sizeof(float));
        q.memcpy(d_pk, h_pk_f16.data(), h_pk_f16.size() * sizeof(uint16_t));
        gpu::launch_qsa_indexer_score(q, d_iq, d_pk, d_sc, 1, NV);
        std::vector<float> got_sc(NV);
        q.memcpy(got_sc.data(), d_sc, NV * sizeof(float)).wait_and_throw();

        all_ok &= check_pass("QSA Indexer Score (nv=600)", compare_f32(ref_sc.data(), got_sc.data(), NV));
        sycl::free(d_iq, q); sycl::free(d_pk, q); sycl::free(d_sc, q);
    }

    // Both dimensions end in partial XMX tiles. Round queries to the same
    // precision as the matrix engine before comparing the two reductions.
    {
        constexpr int NT = 37, NV = 2053;
        std::mt19937 gen(9134);
        std::normal_distribution<float> normal(0.0f, 0.3f);
        std::vector<float> iq(NT * IDX_HEADS * IDX_DIM);
        std::vector<uint16_t> pk(NV * IDX_DIM);
        for (auto &v : iq) v = fp16_to_fp32(gpu::float_to_f16_bits(normal(gen)));
        for (auto &v : pk) v = gpu::float_to_f16_bits(normal(gen));
        auto * d_iq = sycl::malloc_device<float>(iq.size(), q);
        auto * d_pk = sycl::malloc_device<uint16_t>(pk.size(), q);
        auto * d_sc = sycl::malloc_device<float>(NT * NV, q);
        q.memcpy(d_iq, iq.data(), iq.size() * sizeof(float));
        q.memcpy(d_pk, pk.data(), pk.size() * sizeof(uint16_t));
        std::vector<float> ref(NT * NV), got(NT * NV);
        gpu::launch_qsa_indexer_score(q, d_iq, d_pk, d_sc, NT, NV);
        q.memcpy(ref.data(), d_sc, ref.size() * sizeof(float));
        q.memset(d_sc, 0xff, ref.size() * sizeof(float));
        gpu::launch_qsa_indexer_score_xmx(q, d_iq, d_pk, d_sc, NT, NV);
        q.memcpy(got.data(), d_sc, got.size() * sizeof(float)).wait_and_throw();
        all_ok &= std::all_of(got.begin(), got.end(), [](float v) { return std::isfinite(v); });
        all_ok &= check_pass("XMX QSA indexer [T=37, nv=2053]", compare_f32(ref.data(), got.data(), got.size()),
                             0.999999, 1e-4);
        sycl::free(d_iq, q); sycl::free(d_pk, q); sycl::free(d_sc, q);
    }

    // 4. Test MoE Hit Gate/Up/SwiGLU + Down Accum across 4 experts against CPU vec_dot_f32
    std::printf("\n=== 4. MoE Hit Kernels (4 experts IQ4_XS + Q4_K vs vec_dot_f32) ===\n");
    {
        const int32_t ids[4] = {3, 17, 64, 199};
        const float ws[4]    = {0.42f, 0.28f, 0.19f, 0.11f};
        std::vector<float> h_x(D_MODEL);
        fill_pattern(h_x, 0x999u, 0.5f);

        std::vector<float> ref_out(D_MODEL, 0.0f);
        for (int k = 0; k < 4; ++k) {
            std::vector<float> g(D_FF_EXP), u(D_FF_EXP), hid(D_FF_EXP), d_out(D_MODEL);
            cpu_matmul_exact_f32(b0.ffn_gate_exps.expert_ptr(ids[k], EXP_GATE_BYTES), GGMLType::IQ4_XS, D_MODEL, D_FF_EXP, h_x.data(), g.data(), 1);
            cpu_matmul_exact_f32(b0.ffn_up_exps.expert_ptr(ids[k], EXP_UP_BYTES),     GGMLType::IQ4_XS, D_MODEL, D_FF_EXP, h_x.data(), u.data(), 1);
            for (int r = 0; r < D_FF_EXP; ++r) {
                hid[r] = (g[r] / (1.0f + std::exp(-g[r]))) * u[r];
            }
            cpu_matmul_exact_f32(b0.ffn_down_exps.expert_ptr(ids[k], EXP_DOWN_BYTES), GGMLType::Q4_K, D_FF_EXP, D_MODEL, hid.data(), d_out.data(), 1);
            for (int r = 0; r < D_MODEL; ++r) {
                ref_out[r] = std::fmaf(ws[k], d_out[r], ref_out[r]);
            }
        }

        uint8_t * d_exp_pool = sycl::malloc_device<uint8_t>(4 * EXP_TOTAL_BYTES, q);
        float * d_x   = sycl::malloc_device<float>(D_MODEL, q);
        float * d_hid = sycl::malloc_device<float>(4 * D_FF_EXP, q);
        float * d_out = sycl::malloc_device<float>(D_MODEL, q);

        gpu::HitExpertBatch batch{};
        batch.count = 4;
        for (int k = 0; k < 4; ++k) {
            uint8_t * slot = d_exp_pool + k * EXP_TOTAL_BYTES;
            q.memcpy(slot, b0.ffn_gate_exps.expert_ptr(ids[k], EXP_GATE_BYTES), EXP_GATE_BYTES);
            q.memcpy(slot + EXP_GATE_BYTES, b0.ffn_up_exps.expert_ptr(ids[k], EXP_UP_BYTES), EXP_UP_BYTES);
            q.memcpy(slot + EXP_GATE_BYTES + EXP_UP_BYTES, b0.ffn_down_exps.expert_ptr(ids[k], EXP_DOWN_BYTES), EXP_DOWN_BYTES);
            batch.gate_ptrs[k] = slot;
            batch.up_ptrs[k]   = slot + EXP_GATE_BYTES;
            batch.down_ptrs[k] = slot + EXP_GATE_BYTES + EXP_UP_BYTES;
            batch.weights[k]   = ws[k];
        }
        q.memcpy(d_x, h_x.data(), D_MODEL * sizeof(float));
        q.memset(d_out, 0, D_MODEL * sizeof(float)).wait_and_throw();

        gpu::launch_moe_hit_gate_up_swiglu(q, batch, d_x, d_hid);
        gpu::launch_moe_hit_down_accum(q, batch, d_hid, d_out);

        std::vector<float> got_out(D_MODEL);
        q.memcpy(got_out.data(), d_out, D_MODEL * sizeof(float)).wait_and_throw();

        all_ok &= check_pass("MoE 4-expert Hit (IQ4_XS + Q4_K)", compare_f32(ref_out.data(), got_out.data(), D_MODEL));
        sycl::free(d_exp_pool, q); sycl::free(d_x, q); sycl::free(d_hid, q); sycl::free(d_out, q);
    }

    // 4b. Test Fused HC Decode Step & Fused Shexp Down+Scale vs unfused reference
    std::printf("\n=== 4b. Fused HC & Shared Expert Decode Kernel Tests ===\n");
    {
        std::vector<float> h_res(HC_DIM), h_blk(D_MODEL), h_ext(D_MODEL), h_inj(HC_MULT);
        fill_pattern(h_res, 0x1111u, 0.4f);
        fill_pattern(h_blk, 0x2222u, 0.3f);
        fill_pattern(h_ext, 0x3333u, 0.2f);
        fill_pattern(h_inj, 0x4444u, 0.5f);

        const size_t n_norm_bytes = HC_DIM * sizeof(float);
        const size_t n_down_bytes = gpu::gpu_dense_tensor_bytes(b0.hc_ffn_down_inject);
        const size_t n_up_bytes   = gpu::gpu_dense_tensor_bytes(b0.hc_ffn_up);
        std::vector<uint8_t> h_down_pad(n_down_bytes), h_up_pad(n_up_bytes);
        gpu::pack_q8_0_padded(b0.hc_ffn_down_inject.data, h_down_pad.data(), (HC_DIM / 32) * HC_DOWN_INJ_ROWS);
        gpu::pack_q6_k_padded(b0.hc_ffn_up.data, h_up_pad.data(), (HC_LOW_RANK / 256) * HC_DIM);

        float * d_res_ref = sycl::malloc_device<float>(HC_DIM, q);
        float * d_res_fus = sycl::malloc_device<float>(HC_DIM, q);
        float * d_blk     = sycl::malloc_device<float>(D_MODEL, q);
        float * d_ext     = sycl::malloc_device<float>(D_MODEL, q);
        float * d_blk_tot = sycl::malloc_device<float>(D_MODEL, q);
        float * d_inj_ref = sycl::malloc_device<float>(HC_MULT, q);
        float * d_inj_fus = sycl::malloc_device<float>(HC_MULT, q);
        float * d_xn      = sycl::malloc_device<float>(HC_DIM, q);
        float * d_lo      = sycl::malloc_device<float>(HC_DOWN_INJ_ROWS, q);
        float * d_losilu  = sycl::malloc_device<float>(HC_LOW_RANK, q);
        float * d_gate    = sycl::malloc_device<float>(HC_DIM, q);
        float * d_mix_ref = sycl::malloc_device<float>(D_MODEL, q);
        float * d_mix_fus = sycl::malloc_device<float>(D_MODEL, q);
        float * d_nw      = sycl::malloc_device<float>(HC_DIM, q);
        uint8_t * d_down  = sycl::malloc_device<uint8_t>(n_down_bytes, q);
        uint8_t * d_up    = sycl::malloc_device<uint8_t>(n_up_bytes, q);

        q.memcpy(d_res_ref, h_res.data(), HC_DIM * sizeof(float));
        q.memcpy(d_res_fus, h_res.data(), HC_DIM * sizeof(float));
        q.memcpy(d_blk,     h_blk.data(), D_MODEL * sizeof(float));
        q.memcpy(d_ext,     h_ext.data(), D_MODEL * sizeof(float));
        q.memcpy(d_blk_tot, h_blk.data(), D_MODEL * sizeof(float));
        q.memcpy(d_inj_ref, h_inj.data(), HC_MULT * sizeof(float));
        q.memcpy(d_inj_fus, h_inj.data(), HC_MULT * sizeof(float));
        q.memcpy(d_nw,      b0.hc_ffn_norm.data, n_norm_bytes);
        q.memcpy(d_down,    h_down_pad.data(), n_down_bytes);
        q.memcpy(d_up,      h_up_pad.data(),   n_up_bytes);

        // Reference unfused sequence
        gpu::launch_vec_add_f32(q, d_blk_tot, d_ext, D_MODEL);
        gpu::launch_hc_combine_add(q, d_res_ref, d_blk_tot, d_inj_ref, 1);
        gpu::launch_grouped_rmsnorm(q, d_res_ref, d_nw, d_xn, HC_MULT, HC_MULT, D_MODEL);
        gpu::launch_matmul(q, GGMLType::Q8_0, d_down, HC_DIM, HC_DOWN_INJ_ROWS, d_xn, HC_DIM, d_lo, HC_DOWN_INJ_ROWS, 1);
        gpu::launch_hc_scale_silu_inject(q, d_lo, HC_DOWN_INJ_ROWS, true, d_losilu, d_inj_ref, 1);
        gpu::launch_matmul(q, GGMLType::Q6_K, d_up, HC_LOW_RANK, HC_DIM, d_losilu, HC_LOW_RANK, d_gate, HC_DIM, 1);
        gpu::launch_hc_stream_mix(q, d_xn, d_gate, d_mix_ref, 1);

        // Fused T=1 sequence
        gpu::launch_hc_combine_rmsnorm_t1(q, d_res_fus, d_blk, d_ext, d_inj_fus, d_nw, d_xn);
        gpu::launch_hc_down_silu_inject_t1(q, d_down, HC_DOWN_INJ_ROWS, true, d_xn, d_losilu, d_inj_fus);
        gpu::launch_hc_up_stream_mix_t1<GGMLType::Q6_K>(q, d_up, d_losilu, d_xn, d_mix_fus);

        std::vector<float> ref_res(HC_DIM), fus_res(HC_DIM), ref_mix(D_MODEL), fus_mix(D_MODEL), ref_io(HC_MULT), fus_io(HC_MULT);
        q.memcpy(ref_res.data(), d_res_ref, HC_DIM * sizeof(float));
        q.memcpy(fus_res.data(), d_res_fus, HC_DIM * sizeof(float));
        q.memcpy(ref_mix.data(), d_mix_ref, D_MODEL * sizeof(float));
        q.memcpy(fus_mix.data(), d_mix_fus, D_MODEL * sizeof(float));
        q.memcpy(ref_io.data(),  d_inj_ref, HC_MULT * sizeof(float));
        q.memcpy(fus_io.data(),  d_inj_fus, HC_MULT * sizeof(float));
        q.wait_and_throw();

        all_ok &= check_pass("Fused HC res_hc [T=1]",    compare_f32(ref_res.data(), fus_res.data(), HC_DIM), 0.999999);
        all_ok &= check_pass("Fused HC inject [T=1]",    compare_f32(ref_io.data(),  fus_io.data(),  HC_MULT), 0.999999);
        all_ok &= check_pass("Fused HC mixed_out [T=1]", compare_f32(ref_mix.data(), fus_mix.data(), D_MODEL), 0.999999);

        // Two-token HC down: one weight read for both rows, bit-identical to two T=1 calls.
        {
            std::vector<float> h_xn0(HC_DIM), h_xn1(HC_DIM);
            fill_pattern(h_xn0, 0x6611u, 0.4f);
            fill_pattern(h_xn1, 0x7722u, 0.35f);
            float * d_xn0 = sycl::malloc_device<float>(HC_DIM, q);
            float * d_xn1 = sycl::malloc_device<float>(HC_DIM, q);
            float * d_lo0r = sycl::malloc_device<float>(HC_LOW_RANK, q);
            float * d_lo1r = sycl::malloc_device<float>(HC_LOW_RANK, q);
            float * d_in0r = sycl::malloc_device<float>(HC_MULT, q);
            float * d_in1r = sycl::malloc_device<float>(HC_MULT, q);
            float * d_lo0f = sycl::malloc_device<float>(HC_LOW_RANK, q);
            float * d_lo1f = sycl::malloc_device<float>(HC_LOW_RANK, q);
            float * d_in0f = sycl::malloc_device<float>(HC_MULT, q);
            float * d_in1f = sycl::malloc_device<float>(HC_MULT, q);
            q.memcpy(d_xn0, h_xn0.data(), HC_DIM * sizeof(float));
            q.memcpy(d_xn1, h_xn1.data(), HC_DIM * sizeof(float));
            gpu::hcfast::launch_hc_down_f32(q, d_down, HC_DOWN_INJ_ROWS, true, d_xn0, d_lo0r, d_in0r);
            gpu::hcfast::launch_hc_down_f32(q, d_down, HC_DOWN_INJ_ROWS, true, d_xn1, d_lo1r, d_in1r);
            gpu::hcfast::launch_hc_down_f32_t2(q, d_down, HC_DOWN_INJ_ROWS, true,
                                                 d_xn0, d_xn1, d_lo0f, d_lo1f, d_in0f, d_in1f);
            std::vector<float> lo0r(HC_LOW_RANK), lo1r(HC_LOW_RANK), in0r(HC_MULT), in1r(HC_MULT);
            std::vector<float> lo0f(HC_LOW_RANK), lo1f(HC_LOW_RANK), in0f(HC_MULT), in1f(HC_MULT);
            q.memcpy(lo0r.data(), d_lo0r, lo0r.size() * sizeof(float));
            q.memcpy(lo1r.data(), d_lo1r, lo1r.size() * sizeof(float));
            q.memcpy(in0r.data(), d_in0r, in0r.size() * sizeof(float));
            q.memcpy(in1r.data(), d_in1r, in1r.size() * sizeof(float));
            q.memcpy(lo0f.data(), d_lo0f, lo0f.size() * sizeof(float));
            q.memcpy(lo1f.data(), d_lo1f, lo1f.size() * sizeof(float));
            q.memcpy(in0f.data(), d_in0f, in0f.size() * sizeof(float));
            q.memcpy(in1f.data(), d_in1f, in1f.size() * sizeof(float));
            q.wait_and_throw();
            all_ok &= check_pass("HC down T=2 lo0",  compare_f32(lo0r.data(), lo0f.data(), lo0r.size()), 0.999999, 0.0);
            all_ok &= check_pass("HC down T=2 lo1",  compare_f32(lo1r.data(), lo1f.data(), lo1r.size()), 0.999999, 0.0);
            all_ok &= check_pass("HC down T=2 inj0", compare_f32(in0r.data(), in0f.data(), in0r.size()), 0.999999, 0.0);
            all_ok &= check_pass("HC down T=2 inj1", compare_f32(in1r.data(), in1f.data(), in1r.size()), 0.999999, 0.0);
            sycl::free(d_xn0, q); sycl::free(d_xn1, q);
            sycl::free(d_lo0r, q); sycl::free(d_lo1r, q); sycl::free(d_in0r, q); sycl::free(d_in1r, q);
            sycl::free(d_lo0f, q); sycl::free(d_lo1f, q); sycl::free(d_in0f, q); sycl::free(d_in1f, q);
        }


        sycl::free(d_res_ref, q); sycl::free(d_res_fus, q); sycl::free(d_blk, q); sycl::free(d_ext, q);
        sycl::free(d_blk_tot, q); sycl::free(d_inj_ref, q); sycl::free(d_inj_fus, q); sycl::free(d_xn, q);
        sycl::free(d_lo, q); sycl::free(d_losilu, q); sycl::free(d_gate, q); sycl::free(d_mix_ref, q);
        sycl::free(d_mix_fus, q); sycl::free(d_nw, q); sycl::free(d_down, q); sycl::free(d_up, q);

        // Fused Shexp down + scale test
        std::vector<float> h_sh_hid(D_FF_SHEXP);
        fill_pattern(h_sh_hid, 0x5555u, 0.3f);
        const float glogit = -0.37f;
        const size_t sh_down_bytes = gpu::gpu_dense_tensor_bytes(b0.ffn_down_shexp);
        std::vector<uint8_t> h_sh_pad(sh_down_bytes);
        gpu::pack_q8_0_padded(b0.ffn_down_shexp.data, h_sh_pad.data(), (D_FF_SHEXP / 32) * D_MODEL);

        float * d_hid  = sycl::malloc_device<float>(D_FF_SHEXP, q);
        float * d_gl   = sycl::malloc_device<float>(1, q);
        float * d_tmp  = sycl::malloc_device<float>(D_MODEL, q);
        float * d_oref = sycl::malloc_device<float>(D_MODEL, q);
        float * d_ofus = sycl::malloc_device<float>(D_MODEL, q);
        uint8_t * d_sw = sycl::malloc_device<uint8_t>(sh_down_bytes, q);
        q.memcpy(d_hid, h_sh_hid.data(), D_FF_SHEXP * sizeof(float));
        q.memcpy(d_gl,  &glogit, sizeof(float));
        q.memcpy(d_sw,  h_sh_pad.data(), sh_down_bytes);
        gpu::launch_matmul(q, GGMLType::Q8_0, d_sw, D_FF_SHEXP, D_MODEL, d_hid, D_FF_SHEXP, d_tmp, D_MODEL, 1);
        gpu::launch_shexp_gate_scale(q, d_gl, d_tmp, d_oref, 1);
        gpu::launch_shexp_down_scale_t1(q, d_sw, d_hid, d_gl, d_ofus);
        std::vector<float> ref_sh(D_MODEL), fus_sh(D_MODEL);
        q.memcpy(ref_sh.data(), d_oref, D_MODEL * sizeof(float));
        q.memcpy(fus_sh.data(), d_ofus, D_MODEL * sizeof(float));
        q.wait_and_throw();
        all_ok &= check_pass("Fused Shexp Down+Scale [T=1]", compare_f32(ref_sh.data(), fus_sh.data(), D_MODEL), 0.999999);
        sycl::free(d_hid, q); sycl::free(d_gl, q); sycl::free(d_tmp, q);
        sycl::free(d_oref, q); sycl::free(d_ofus, q); sycl::free(d_sw, q);
    }

    // =========================================================================
    // 4c. Stage 2D DP4A Kernels & GPU-Side Strata Indirect MoE
    // =========================================================================
    std::printf("\n=== 4c. Stage 2D DP4A & Indirect Strata Kernels ===\n");
    {
        auto test_dp4a_gemv = [&](const char * label, const uint8_t * w_src, GGMLType wt,
                                  int32_t n_in, int32_t n_out, double cos_min) {
            const size_t gpu_bytes = gpu::gpu_dense_row_bytes(wt, n_in) * static_cast<size_t>(n_out);
            std::vector<uint8_t> packed;
            const uint8_t * up_ptr = w_src;
            if (wt == GGMLType::Q8_0) {
                packed.resize(gpu_bytes);
                gpu::pack_q8_0_padded(w_src, packed.data(), (static_cast<size_t>(n_in) / 32) * n_out);
                up_ptr = packed.data();
            } else if (wt == GGMLType::Q6_K) {
                packed.resize(gpu_bytes);
                gpu::pack_q6_k_padded(w_src, packed.data(), (static_cast<size_t>(n_in) / 256) * n_out);
                up_ptr = packed.data();
            }
            uint8_t * d_w = sycl::malloc_device<uint8_t>(gpu_bytes, q);
            size_t done = 0;
            while (done < gpu_bytes) {
                const size_t ck = std::min<size_t>(32ULL << 20, gpu_bytes - done);
                q.memcpy(d_w + done, up_ptr + done, ck).wait_and_throw();
                done += ck;
            }
            std::vector<float> hx(n_in);
            for (int32_t i = 0; i < n_in; ++i) {
                hx[i] = std::sin(i * 0.173f) + 0.35f * std::cos(i * 0.031f);
            }
            float * d_x = sycl::malloc_device<float>(n_in, q);
            gpu::BlockQ8_1 * d_xq = sycl::malloc_device<gpu::BlockQ8_1>(n_in / 32, q);
            float * d_ref = sycl::malloc_device<float>(n_out, q);
            float * d_q8  = sycl::malloc_device<float>(n_out, q);
            q.memcpy(d_x, hx.data(), hx.size() * sizeof(float));
            gpu::launch_matmul(q, wt, d_w, n_in, n_out, d_x, n_in, d_ref, n_out, 1);
            gpu::launch_quantize_q8_1_t1(q, d_x, d_xq, n_in);
            switch (wt) {
                case GGMLType::Q8_0:   gpu::launch_matmul_q8_1_t1<GGMLType::Q8_0>  (q, d_w, n_in, n_out, d_xq, d_q8); break;
                case GGMLType::Q4_K:   gpu::launch_matmul_q8_1_t1<GGMLType::Q4_K>  (q, d_w, n_in, n_out, d_xq, d_q8); break;
                case GGMLType::Q5_K:   gpu::launch_matmul_q8_1_t1<GGMLType::Q5_K>  (q, d_w, n_in, n_out, d_xq, d_q8); break;
                case GGMLType::Q6_K:   gpu::launch_matmul_q8_1_t1<GGMLType::Q6_K>  (q, d_w, n_in, n_out, d_xq, d_q8); break;
                case GGMLType::IQ4_XS: gpu::launch_matmul_q8_1_t1<GGMLType::IQ4_XS>(q, d_w, n_in, n_out, d_xq, d_q8); break;
                default: break;
            }
            std::vector<float> href(n_out), hq8(n_out);
            q.memcpy(href.data(), d_ref, href.size() * sizeof(float));
            q.memcpy(hq8.data(),  d_q8,  hq8.size() * sizeof(float));
            q.wait_and_throw();
            all_ok &= check_pass(label, compare_f32(href.data(), hq8.data(), n_out), cos_min, 0.05);
            if (wt == GGMLType::Q6_K && n_out == VOCAB_SIZE && n_in == D_MODEL) {
                constexpr int buckets = gpu::mtp::MTP_BUCKETS;
                constexpr int keep = gpu::mtp::MTP_KEEP;
                auto * partials = sycl::malloc_device<float>(4 * VOCAB_SIZE, q);
                auto * candidates = sycl::malloc_shared<int32_t>(buckets * keep, q);
                gpu::fast::launch_matmul_q8_1_t1_fast<GGMLType::Q6_K>(q, d_w, n_in, n_out, d_xq, d_ref);
                gpu::mtp::launch_mtp_head_half<false>(q, d_w, d_xq, d_q8, partials, nullptr);
                gpu::mtp::launch_mtp_select_candidates(q, d_q8, candidates);
                gpu::mtp::launch_mtp_head_half<true>(q, d_w, d_xq, d_q8, partials, candidates);
                q.memcpy(href.data(), d_ref, n_out * sizeof(float));
                q.memcpy(hq8.data(), d_q8, n_out * sizeof(float)).wait_and_throw();
                bool ok = true;
                for (int bucket = 0; bucket < buckets; ++bucket) {
                    int count = 0;
                    for (int token = bucket; token < n_out; token += buckets) {
                        if (hq8[token] == -INFINITY) continue;
                        ok &= hq8[token] == href[token];
                        ++count;
                    }
                    ok &= count == keep;
                }
                q.memset(d_q8, 0, n_out * sizeof(float));
                gpu::mtp::launch_mtp_select_candidates(q, d_q8, candidates);
                q.wait_and_throw();
                for (int bucket = 0; bucket < buckets; ++bucket) {
                    for (int rank = 0; rank < keep; ++rank) {
                        ok &= candidates[bucket * keep + rank] == bucket + rank * buckets;
                    }
                }
                std::printf("  [%s] MTP candidate logits and tie order\n", ok ? "PASS" : "FAIL");
                all_ok &= ok;
                constexpr int words = gpu::mtp::SIGN_WORDS;
                constexpr int sign_buckets = VOCAB_SIZE / gpu::mtp::SIGN_GROUP;
                auto * signs = sycl::malloc_device<uint32_t>(n_out * words, q);
                auto * scales = sycl::malloc_device<float>(n_out, q);
                gpu::mtp::launch_mtp_pack_signs(q, d_w, signs, scales);
                gpu::mtp::launch_mtp_sign_scores(q, signs, scales, d_xq, d_q8);
                std::vector<float> approximate(n_out);
                std::array<gpu::BlockQ8_1, words> input;
                q.memcpy(input.data(), d_xq, sizeof(input));
                q.memcpy(approximate.data(), d_q8, n_out * sizeof(float)).wait_and_throw();
                ok = true;
                for (int token : {0, 1, 299, 40937, VOCAB_SIZE - 1}) {
                    std::array<float, D_MODEL> row;
                    dequantize_row(wt, w_src + size_t(token) * (D_MODEL / 256) * sizeof(BlockQ6_K), row.data(), D_MODEL);
                    double magnitude = 0.0, dot = 0.0;
                    for (int col = 0; col < D_MODEL; ++col) {
                        const auto & block = input[col / 32];
                        const auto code = reinterpret_cast<const int8_t *>(block.qs)[col % 32];
                        magnitude += std::abs(row[col]);
                        dot += (row[col] >= 0 ? code : -code) * block.d;
                    }
                    const double expected = dot * magnitude / D_MODEL;
                    ok &= std::abs(approximate[token] - expected) < 1e-4 * (1.0 + std::abs(expected));
                }
                gpu::mtp::launch_mtp_select_candidates<gpu::mtp::SIGN_GROUP>(q, d_q8, candidates);
                gpu::mtp::launch_mtp_rescore(q, d_w, d_xq, d_q8, candidates);
                q.memcpy(hq8.data(), d_q8, n_out * sizeof(float)).wait_and_throw();
                for (int bucket = 0; bucket < sign_buckets; ++bucket) {
                    int count = 0;
                    for (int token = bucket; token < n_out; token += sign_buckets) {
                        if (hq8[token] == -INFINITY) continue;
                        ok &= hq8[token] == href[token];
                        ++count;
                    }
                    ok &= count == keep;
                    for (int rank = 0; rank < keep; ++rank) {
                        int best = bucket;
                        for (int token = bucket + sign_buckets; token < n_out; token += sign_buckets) {
                            if (approximate[token] > approximate[best]) best = token;
                        }
                        ok &= best == candidates[bucket * keep + rank];
                        approximate[best] = -INFINITY;
                    }
                }
                std::fill(approximate.begin(), approximate.end(), -INFINITY);
                approximate.front() = NAN;
                q.memcpy(d_q8, approximate.data(), n_out * sizeof(float));
                gpu::mtp::launch_mtp_select_candidates<gpu::mtp::SIGN_GROUP>(q, d_q8, candidates);
                q.wait_and_throw();
                for (int bucket = 0; bucket < sign_buckets; ++bucket) {
                    for (int rank = 0; rank < keep; ++rank) {
                        ok &= candidates[bucket * keep + rank] == bucket + rank * sign_buckets;
                    }
                }
                std::printf("  [%s] MTP sign scores, candidate selection, Q6 logits and ties\n", ok ? "PASS" : "FAIL");
                all_ok &= ok;
                sycl::free(signs, q);
                sycl::free(scales, q);
                sycl::free(candidates, q);
                sycl::free(partials, q);
            }
            sycl::free(d_w, q); sycl::free(d_x, q); sycl::free(d_xq, q); sycl::free(d_ref, q); sycl::free(d_q8, q);
        };

        test_dp4a_gemv("DP4A Q5_K  qkv_gate (2048->12288)", b0.attn_qkv_gate.data,                     GGMLType::Q5_K,   D_MODEL,     SSM_QKV_GATE_ROWS, 0.999);
        test_dp4a_gemv("DP4A Q8_0  ssm_out (4096->2048)",    b0.ssm_out.data,                           GGMLType::Q8_0,   SSM_VAL_DIM, D_MODEL,           0.999);
        test_dp4a_gemv("DP4A Q4_K  exp_down (512->2048)",    b0.ffn_down_exps.expert_ptr(0, EXP_DOWN_BYTES), GGMLType::Q4_K, D_FF_EXP,  D_MODEL,           0.999);
        test_dp4a_gemv("DP4A IQ4_XS exp_gate (2048->512)",   b0.ffn_gate_exps.expert_ptr(0, EXP_GATE_BYTES), GGMLType::IQ4_XS, D_MODEL, D_FF_EXP,          0.999);
        test_dp4a_gemv("DP4A Q6_K  hc_up (256->8192)",       b0.hc_attn_up.data,                        GGMLType::Q6_K,   HC_LOW_RANK, HC_DIM,            0.999);
        test_dp4a_gemv("DP4A Q6_K  lm_head (2048->248320)",  weights.output.data,                       GGMLType::Q6_K,   D_MODEL,     VOCAB_SIZE,        0.999);

        if (auto found = weights.by_name.find("blk.40.nextn.eh_proj.weight"); found != weights.by_name.end()) {
            constexpr int width = 2 * D_MODEL, rows = 2 * HC_MULT, blocks = width / 32;
            const auto & projection = found->second;
            if (projection.type != GGMLType::Q5_K || projection.ne[0] != width || projection.ne[1] != D_MODEL) return 1;
            std::vector<float> inputs(3 * (D_MODEL + HC_DIM)), paired(rows * D_MODEL), singles(paired.size()), reference(paired.size());
            fill_pattern(inputs, 0x8e11u, 0.4f);
            auto * matrix = sycl::malloc_device<uint8_t>(projection.nbytes, q);
            auto * embeddings = sycl::malloc_device<float>(inputs.size(), q);
            auto * residuals = embeddings + 2 * D_MODEL;
            auto * enorm = residuals + 2 * HC_DIM;
            auto * hnorm = enorm + D_MODEL;
            auto * normalized = sycl::malloc_device<float>(rows * width, q);
            auto * activations = sycl::malloc_device<gpu::BlockQ8_1>(rows * blocks, q);
            auto * result = sycl::malloc_device<float>(paired.size(), q);
            q.memcpy(matrix, projection.data, projection.nbytes);
            q.memcpy(embeddings, inputs.data(), inputs.size() * sizeof(float));
            gpu::mtp::launch_mtp_prepare_eh_q8(q, embeddings, residuals, enorm, hnorm, activations, 2);
            gpu::mtp::launch_mtp_eh_proj_q5_k_q8_batch<rows>(q, matrix, activations, result);
            q.memcpy(paired.data(), result, paired.size() * sizeof(float));
            gpu::mtp::launch_mtp_rmsnorm_row(q, embeddings, enorm, 2);
            gpu::mtp::launch_mtp_eh_input(q, embeddings, residuals, hnorm, normalized, 2);
            gpu::launch_quantize_q8_1_batch(q, normalized, width, activations, width, rows);
            for (int offset : {0, HC_MULT}) {
                gpu::mtp::launch_mtp_eh_proj_q5_k_q8_batch<HC_MULT>(
                    q, matrix, activations + offset * blocks, result + offset * D_MODEL);
            }
            q.memcpy(singles.data(), result, singles.size() * sizeof(float));
            for (int stream = 0; stream < rows; ++stream) {
                gpu::launch_matmul_q8_1_t1<GGMLType::Q5_K>(
                    q, matrix, width, D_MODEL, activations + stream * blocks, result + stream * D_MODEL);
            }
            q.memcpy(reference.data(), result, reference.size() * sizeof(float)).wait_and_throw();
            all_ok &= check_pass("MTP shared embedding vs independent rows",
                                 compare_f32(reference.data(), paired.data(), paired.size()));
            const bool exact = std::memcmp(singles.data(), paired.data(), paired.size() * sizeof(float)) == 0;
            std::printf("  [%s] MTP paired and single embedding projections\n", exact ? "PASS" : "FAIL");
            all_ok &= exact;
            sycl::free(result, q);
            sycl::free(activations, q);
            sycl::free(normalized, q);
            sycl::free(embeddings, q);
            sycl::free(matrix, q);
        }

        // Verify Fused DP4A HC step (combine+norm+Q8 + down_silu_inject_q8 + up_stream_mix_q8)
        {
            const size_t db = gpu::gpu_dense_tensor_bytes(b0.hc_ffn_down_inject);
            const size_t ub = gpu::gpu_dense_tensor_bytes(b0.hc_ffn_up);
            std::vector<uint8_t> hd(db), hu(ub);
            gpu::pack_q8_0_padded(b0.hc_ffn_down_inject.data, hd.data(), (HC_DIM / 32) * HC_DOWN_INJ_ROWS);
            gpu::pack_q6_k_padded(b0.hc_ffn_up.data, hu.data(), (HC_LOW_RANK / 256) * HC_DIM);
            std::vector<float> h_res(HC_DIM), h_blk(D_MODEL), h_inj(HC_MULT);
            for (int i = 0; i < HC_DIM; ++i) h_res[i] = std::sin(i * 0.07f);
            for (int i = 0; i < D_MODEL; ++i) h_blk[i] = std::cos(i * 0.13f) * 0.4f;
            for (int i = 0; i < HC_MULT; ++i) h_inj[i] = -0.2f + 0.1f * i;

            float * d_res_r = sycl::malloc_device<float>(HC_DIM, q);
            float * d_res_d = sycl::malloc_device<float>(HC_DIM, q);
            float * d_blk   = sycl::malloc_device<float>(D_MODEL, q);
            float * d_inj_r = sycl::malloc_device<float>(HC_MULT, q);
            float * d_inj_d = sycl::malloc_device<float>(HC_MULT, q);
            float * d_xn_r  = sycl::malloc_device<float>(HC_DIM, q);
            float * d_xn_d  = sycl::malloc_device<float>(HC_DIM, q);
            gpu::BlockQ8_1 * d_xn_q8  = sycl::malloc_device<gpu::BlockQ8_1>(HC_DIM / 32, q);
            float * d_ls_r  = sycl::malloc_device<float>(HC_LOW_RANK, q);
            float * d_ls_d  = sycl::malloc_device<float>(HC_LOW_RANK, q);
            float * d_mix_r = sycl::malloc_device<float>(D_MODEL, q);
            float * d_mix_d = sycl::malloc_device<float>(D_MODEL, q);
            gpu::BlockQ8_1 * d_mix_q8 = sycl::malloc_device<gpu::BlockQ8_1>(D_MODEL / 32, q);
            float * d_nw    = sycl::malloc_device<float>(HC_DIM, q);
            uint8_t * d_dw  = sycl::malloc_device<uint8_t>(db, q);
            uint8_t * d_uw  = sycl::malloc_device<uint8_t>(ub, q);

            q.memcpy(d_dw, hd.data(), db);
            q.memcpy(d_uw, hu.data(), ub);
            q.memcpy(d_nw, b0.hc_ffn_norm.data, HC_DIM * sizeof(float));
            q.memcpy(d_res_r, h_res.data(), HC_DIM * sizeof(float));
            q.memcpy(d_res_d, h_res.data(), HC_DIM * sizeof(float));
            q.memcpy(d_blk,   h_blk.data(), D_MODEL * sizeof(float));
            q.memcpy(d_inj_r, h_inj.data(), HC_MULT * sizeof(float));
            q.memcpy(d_inj_d, h_inj.data(), HC_MULT * sizeof(float));

            gpu::launch_hc_combine_rmsnorm_t1(q, d_res_r, d_blk, nullptr, d_inj_r, d_nw, d_xn_r);
            gpu::launch_hc_down_silu_inject_t1(q, d_dw, HC_DOWN_INJ_ROWS, true, d_xn_r, d_ls_r, d_inj_r);
            gpu::launch_hc_up_stream_mix_t1<GGMLType::Q6_K>(q, d_uw, d_ls_r, d_xn_r, d_mix_r);

            gpu::launch_hc_combine_rmsnorm_t1(q, d_res_d, d_blk, nullptr, d_inj_d, d_nw, d_xn_d, d_xn_q8);
            gpu::launch_hc_down_silu_inject_q8_t1(q, d_dw, HC_DOWN_INJ_ROWS, true, d_xn_q8, d_ls_d, d_inj_d);
            gpu::launch_hc_up_stream_mix_q8_t1<GGMLType::Q6_K>(q, d_uw, d_ls_d, d_xn_d, d_mix_d, d_mix_q8);

            std::vector<float> mr(D_MODEL), md(D_MODEL);
            q.memcpy(mr.data(), d_mix_r, D_MODEL * sizeof(float));
            q.memcpy(md.data(), d_mix_d, D_MODEL * sizeof(float));
            q.wait_and_throw();
            all_ok &= check_pass("Fused DP4A HC Step [T=1]", compare_f32(mr.data(), md.data(), D_MODEL), 0.999, 0.05);

            sycl::free(d_res_r, q); sycl::free(d_res_d, q); sycl::free(d_blk, q);
            sycl::free(d_inj_r, q); sycl::free(d_inj_d, q); sycl::free(d_xn_r, q); sycl::free(d_xn_d, q);
            sycl::free(d_xn_q8, q); sycl::free(d_ls_r, q); sycl::free(d_ls_d, q);
            sycl::free(d_mix_r, q); sycl::free(d_mix_d, q); sycl::free(d_mix_q8, q);
            sycl::free(d_nw, q); sycl::free(d_dw, q); sycl::free(d_uw, q);
        }

        // Verify Fused DP4A Shexp (gate+up+swiglu + down+scale)
        {
            const size_t sb = gpu::gpu_dense_tensor_bytes(b0.ffn_gate_shexp);
            const size_t db = gpu::gpu_dense_tensor_bytes(b0.ffn_down_shexp);
            std::vector<uint8_t> hg(sb), hu(sb), hd(db);
            gpu::pack_q8_0_padded(b0.ffn_gate_shexp.data, hg.data(), (D_MODEL / 32) * D_FF_SHEXP);
            gpu::pack_q8_0_padded(b0.ffn_up_shexp.data,   hu.data(), (D_MODEL / 32) * D_FF_SHEXP);
            gpu::pack_q8_0_padded(b0.ffn_down_shexp.data, hd.data(), (D_FF_SHEXP / 32) * D_MODEL);
            std::vector<float> hx(D_MODEL);
            for (int i = 0; i < D_MODEL; ++i) hx[i] = std::sin(i * 0.11f);
            const float gl = 0.27f;

            uint8_t * d_gw = sycl::malloc_device<uint8_t>(sb, q);
            uint8_t * d_uw = sycl::malloc_device<uint8_t>(sb, q);
            uint8_t * d_dw = sycl::malloc_device<uint8_t>(db, q);
            float * d_x    = sycl::malloc_device<float>(D_MODEL, q);
            gpu::BlockQ8_1 * d_xq = sycl::malloc_device<gpu::BlockQ8_1>(D_MODEL / 32, q);
            float * d_gl   = sycl::malloc_device<float>(1, q);
            float * d_hr   = sycl::malloc_device<float>(D_FF_SHEXP, q);
            float * d_hd   = sycl::malloc_device<float>(D_FF_SHEXP, q);
            float * d_or   = sycl::malloc_device<float>(D_MODEL, q);
            float * d_od   = sycl::malloc_device<float>(D_MODEL, q);

            q.memcpy(d_gw, hg.data(), sb);
            q.memcpy(d_uw, hu.data(), sb);
            q.memcpy(d_dw, hd.data(), db);
            q.memcpy(d_x,  hx.data(), D_MODEL * sizeof(float));
            q.memcpy(d_gl, &gl, sizeof(float));
            gpu::launch_quantize_q8_1_t1(q, d_x, d_xq, D_MODEL);

            gpu::launch_shexp_gate_up_swiglu_t1(q, d_gw, d_uw, d_x, d_hr);
            gpu::launch_shexp_down_scale_t1(q, d_dw, d_hr, d_gl, d_or);

            gpu::launch_shexp_gate_up_swiglu_q8_t1(q, d_gw, d_uw, d_xq, d_hd);
            gpu::launch_shexp_down_scale_q8_t1(q, d_dw, d_hd, d_gl, d_od);

            std::vector<float> sr(D_MODEL), sd(D_MODEL);
            q.memcpy(sr.data(), d_or, D_MODEL * sizeof(float));
            q.memcpy(sd.data(), d_od, D_MODEL * sizeof(float));
            q.wait_and_throw();
            all_ok &= check_pass("Fused DP4A Shexp [T=1]", compare_f32(sr.data(), sd.data(), D_MODEL), 0.999, 0.05);

            sycl::free(d_gw, q); sycl::free(d_uw, q); sycl::free(d_dw, q);
            sycl::free(d_x, q); sycl::free(d_xq, q); sycl::free(d_gl, q);
            sycl::free(d_hr, q); sycl::free(d_hd, q); sycl::free(d_or, q); sycl::free(d_od, q);
        }

        // Verify GPU-Side Strata Router & Indirect DP4A MoE (4 hits + 4 misses)
        {
            const int32_t hit_ids[4]  = {3, 17, 64, 199};
            const int32_t miss_ids[4] = {12, 88, 155, 210};
            std::vector<float> h_logits(N_EXPERTS + 1, -20.0f);
            for (int k = 0; k < 4; ++k) {
                h_logits[hit_ids[k]]  = 5.0f - 0.3f * k;
                h_logits[miss_ids[k]] = 4.5f - 0.3f * k;
            }
            std::vector<float> hx(D_MODEL);
            for (int i = 0; i < D_MODEL; ++i) hx[i] = std::cos(i * 0.09f) * 0.7f;

            uint8_t * d_exp_pool = sycl::malloc_device<uint8_t>(4 * EXP_TOTAL_BYTES, q);
            uint8_t ** d_ptrs    = sycl::malloc_device<uint8_t *>(N_EXPERTS, q);
            float * d_logits     = sycl::malloc_device<float>(N_EXPERTS + 1, q);
            float * d_x          = sycl::malloc_device<float>(D_MODEL, q);
            gpu::BlockQ8_1 * d_xq = sycl::malloc_device<gpu::BlockQ8_1>(D_MODEL / 32, q);
            gpu::DeviceHitPlan * d_plan = sycl::malloc_device<gpu::DeviceHitPlan>(1, q);
            uint8_t * d_ctrl     = sycl::malloc_device<uint8_t>(gpu::CTRL_PKG_HDR_BYTES + D_MODEL * sizeof(float), q);
            float * d_hid_ref    = sycl::malloc_device<float>(4 * D_FF_EXP, q);
            gpu::BlockQ8_1 * d_hid_q8 = sycl::malloc_device<gpu::BlockQ8_1>(N_EXPERTS_USED * (D_FF_EXP / 32), q);
            float * d_out_ref    = sycl::malloc_device<float>(D_MODEL, q);
            float * d_out_ind    = sycl::malloc_device<float>(D_MODEL, q);

            q.memset(d_ptrs, 0, N_EXPERTS * sizeof(uint8_t *));
            q.memset(d_out_ref, 0, D_MODEL * sizeof(float));
            q.memset(d_out_ind, 0, D_MODEL * sizeof(float));
            q.memcpy(d_logits, h_logits.data(), h_logits.size() * sizeof(float));
            q.memcpy(d_x, hx.data(), hx.size() * sizeof(float));

            gpu::SlotPtrUpdates upd{};
            gpu::HitExpertBatch ref_batch{};
            ref_batch.count = 4;
            for (int k = 0; k < 4; ++k) {
                uint8_t * slot = d_exp_pool + static_cast<size_t>(k) * EXP_TOTAL_BYTES;
                q.memcpy(slot, b0.ffn_gate_exps.expert_ptr(hit_ids[k], EXP_GATE_BYTES), EXP_GATE_BYTES);
                q.memcpy(slot + EXP_GATE_BYTES, b0.ffn_up_exps.expert_ptr(hit_ids[k], EXP_UP_BYTES), EXP_UP_BYTES);
                q.memcpy(slot + EXP_GATE_BYTES + EXP_UP_BYTES, b0.ffn_down_exps.expert_ptr(hit_ids[k], EXP_DOWN_BYTES), EXP_DOWN_BYTES);
                upd.flat_idx[upd.count] = hit_ids[k];
                upd.ptrs[upd.count]     = slot;
                ++upd.count;
                ref_batch.gate_ptrs[k] = slot;
                ref_batch.up_ptrs[k]   = slot + EXP_GATE_BYTES;
                ref_batch.down_ptrs[k] = slot + EXP_GATE_BYTES + EXP_UP_BYTES;
            }
            gpu::launch_moe_router_top8_strata_t1(q, d_logits, d_x, d_ptrs, 0, upd, d_plan, d_ctrl);

            std::vector<uint8_t> h_ctrl(gpu::CTRL_PKG_HDR_BYTES + D_MODEL * sizeof(float));
            q.memcpy(h_ctrl.data(), d_ctrl, h_ctrl.size()).wait_and_throw();

            const int32_t * c_idx  = reinterpret_cast<const int32_t *>(h_ctrl.data());
            const float *   c_w    = reinterpret_cast<const float *>(h_ctrl.data() + 32);
            const int32_t   nhit   = reinterpret_cast<const int32_t *>(h_ctrl.data() + 64)[0];
            const int32_t   nmiss  = reinterpret_cast<const int32_t *>(h_ctrl.data() + 68)[0];
            const int32_t * m_ids  = reinterpret_cast<const int32_t *>(h_ctrl.data() + 72);
            const float *   c_xin  = reinterpret_cast<const float *>(h_ctrl.data() + gpu::CTRL_PKG_HDR_BYTES);
            for (int k = 0, hi = 0; k < 8; ++k) {
                if (c_idx[k] == hit_ids[0] || c_idx[k] == hit_ids[1] || c_idx[k] == hit_ids[2] || c_idx[k] == hit_ids[3]) {
                    ref_batch.weights[hi++] = c_w[k];
                }
            }
            const bool strata_ok = (nhit == 4 && nmiss == 4 &&
                                    m_ids[0] == miss_ids[0] && m_ids[3] == miss_ids[3]);
            all_ok &= check_pass("GPU Strata Ctrl hc_mixed", compare_f32(hx.data(), c_xin, D_MODEL), 0.999999);
            std::printf("  %-40s : hits=%d misses=%d %s\n",
                        "GPU Strata Router [4 hits + 4 misses]", nhit, nmiss, strata_ok ? "PASS" : "FAIL");
            all_ok &= strata_ok;

            gpu::launch_quantize_q8_1_t1(q, d_x, d_xq, D_MODEL);
            gpu::launch_moe_hit_gate_up_swiglu(q, ref_batch, d_x, d_hid_ref);
            gpu::launch_moe_hit_down_accum(q, ref_batch, d_hid_ref, d_out_ref);
            gpu::launch_moe_hit_gate_up_swiglu_indirect_q8_t1(q, d_plan, d_xq, d_hid_q8);
            gpu::launch_moe_hit_down_accum_indirect_q8_t1(q, d_plan, d_hid_q8, d_out_ind);

            std::vector<float> mr(D_MODEL), mi(D_MODEL);
            q.memcpy(mr.data(), d_out_ref, D_MODEL * sizeof(float));
            q.memcpy(mi.data(), d_out_ind, D_MODEL * sizeof(float));
            q.wait_and_throw();
            all_ok &= check_pass("Indirect DP4A MoE Hit [4 experts]", compare_f32(mr.data(), mi.data(), D_MODEL), 0.999, 0.05);

            sycl::free(d_exp_pool, q); sycl::free(d_ptrs, q); sycl::free(d_logits, q);
            sycl::free(d_x, q); sycl::free(d_xq, q); sycl::free(d_plan, q); sycl::free(d_ctrl, q);
            sycl::free(d_hid_ref, q); sycl::free(d_hid_q8, q); sycl::free(d_out_ref, q); sycl::free(d_out_ind, q);
        }

        // Decode router kernel vs a host reference: random logits, exact ties, forced-id replay.
        // Expert ids, slot pointers and counts must match exactly; the softmax weights are compared
        // with a tolerance because the GPU exp / reduction order differs from the host.
        {
            std::printf("=== Decode Router Kernel (top-8, hit plan, control package) ===\n");
            float * d_logits = sycl::malloc_device<float>(N_EXPERTS + 1, q);
            float * d_x = sycl::malloc_device<float>(D_MODEL, q);
            uint8_t ** d_slots = sycl::malloc_device<uint8_t *>(N_LAYERS * N_EXPERTS, q);
            auto * d_plan = sycl::malloc_device<gpu::DeviceHitPlan>(1, q);
            uint8_t * d_pkg = sycl::malloc_device<uint8_t>(gpu::CTRL_PKG_HDR_BYTES + D_MODEL * 4, q);
            int32_t * d_forced = sycl::malloc_device<int32_t>(N_LAYERS * N_EXPERTS_USED + 1, q);

            std::mt19937 rng(12345);
            std::uniform_real_distribution<float> ud(-6.0f, 6.0f);
            std::bernoulli_distribution has_slot(0.4);
            std::vector<float> logits(N_EXPERTS + 1), x(D_MODEL);
            std::vector<uint8_t *> slots(N_LAYERS * N_EXPERTS, nullptr);
            std::vector<gpu::DeviceHitPlan> plan(1);
            std::vector<uint8_t> pkg(gpu::CTRL_PKG_HDR_BYTES + D_MODEL * 4);
            std::vector<int32_t> forced(N_LAYERS * N_EXPERTS_USED + 1, 0);
            std::vector<float> ref_hit_w(N_EXPERTS_USED), ref_miss_w(N_EXPERTS_USED), got_hit_w(N_EXPERTS_USED), got_miss_w(N_EXPERTS_USED);
            int exact_fails = 0, n_ties = 0, n_forced = 0, total_hits = 0, total_misses = 0;
            double worst_w = 0.0;

            for (int trial = 0; trial < 300; ++trial) {
                const int32_t layer = trial % N_LAYERS;
                for (auto & v : logits) v = ud(rng);
                for (auto & v : x) v = ud(rng) * 0.1f;
                std::fill(slots.begin(), slots.end(), nullptr);
                for (int e = 0; e < N_EXPERTS; ++e) {
                    slots[static_cast<size_t>(layer) * N_EXPERTS + e] =
                        has_slot(rng) ? reinterpret_cast<uint8_t *>(static_cast<uintptr_t>(0x100000ull + e)) : nullptr;
                }
                if (trial % 7 == 0) { for (int e = 0; e < N_EXPERTS; ++e) logits[e] = 1.0f; ++n_ties; }          // all 512 tie
                if (trial % 11 == 0) { for (int e = 0; e < 200; ++e) logits[e] = logits[0]; ++n_ties; }          // 200 tie
                const bool use_forced = (trial % 5 == 4);
                std::vector<int32_t> forced_ids(N_EXPERTS_USED);
                if (use_forced) {
                    std::vector<int32_t> perm(N_EXPERTS);
                    for (int e = 0; e < N_EXPERTS; ++e) perm[e] = e;
                    std::shuffle(perm.begin(), perm.end(), rng);
                    for (int k = 0; k < N_EXPERTS_USED; ++k) forced_ids[k] = perm[k];
                    std::fill(forced.begin(), forced.end(), 0);
                    for (int k = 0; k < N_EXPERTS_USED; ++k) forced[layer * N_EXPERTS_USED + k] = forced_ids[k];
                    forced[N_LAYERS * N_EXPERTS_USED] = 1;
                    ++n_forced;
                } else {
                    std::fill(forced.begin(), forced.end(), 0);
                }
                q.memcpy(d_logits, logits.data(), logits.size() * 4);
                q.memcpy(d_x, x.data(), x.size() * 4);
                q.memcpy(d_slots, slots.data(), slots.size() * sizeof(uint8_t *));
                q.memcpy(d_forced, forced.data(), forced.size() * 4);
                gpu::launch_moe_router_top8_strata_t1(q, d_logits, d_x, d_slots, layer, gpu::SlotPtrUpdates{}, d_plan, d_pkg, d_forced);
                q.memcpy(plan.data(), d_plan, sizeof(gpu::DeviceHitPlan));
                q.memcpy(pkg.data(), d_pkg, pkg.size());
                q.wait_and_throw();

                float mx = -1e30f;
                for (int e = 0; e < N_EXPERTS; ++e) mx = std::max(mx, logits[e]);
                std::vector<float> p(N_EXPERTS);
                float sum = 0.f;
                for (int e = 0; e < N_EXPERTS; ++e) { p[e] = std::exp(logits[e] - mx); sum += p[e]; }
                for (int e = 0; e < N_EXPERTS; ++e) p[e] *= 1.f / sum;
                std::vector<int32_t> order(N_EXPERTS);
                for (int e = 0; e < N_EXPERTS; ++e) order[e] = e;
                std::stable_sort(order.begin(), order.end(), [&](int a, int b) { return p[a] > p[b]; });
                std::vector<int32_t> ids(N_EXPERTS_USED), hits, misses;
                std::vector<float> ws(N_EXPERTS_USED);
                for (int k = 0; k < N_EXPERTS_USED; ++k) {
                    const int32_t e = use_forced ? forced_ids[k] : order[k];
                    ids[k] = e;
                    ws[k] = p[e];
                }
                float wsum = 0.f;
                for (float w : ws) wsum += w;
                const float inv_w = 1.f / std::max(wsum, 6.103515625e-5f);
                for (int k = 0; k < N_EXPERTS_USED; ++k) {
                    ws[k] *= inv_w;
                    (slots[static_cast<size_t>(layer) * N_EXPERTS + ids[k]] ? hits : misses).push_back(k);
                }
                const auto * pi = reinterpret_cast<const int32_t *>(pkg.data());
                const auto * pw = reinterpret_cast<const float *>(pkg.data() + 32);
                const auto * p_miss_id = reinterpret_cast<const int32_t *>(pkg.data() + 72);
                const auto * p_miss_w = reinterpret_cast<const float *>(pkg.data() + 104);
                bool exact = (plan[0].hit_count == static_cast<int32_t>(hits.size())) &&
                             (reinterpret_cast<const int32_t *>(pkg.data() + 64)[0] == plan[0].hit_count) &&
                             (reinterpret_cast<const int32_t *>(pkg.data() + 68)[0] == static_cast<int32_t>(misses.size()));
                for (int k = 0; k < N_EXPERTS_USED; ++k) { exact = exact && pi[k] == ids[k]; }
                for (size_t i = 0; i < hits.size(); ++i) {
                    const int32_t e = ids[hits[i]];
                    const uint8_t * slot = slots[static_cast<size_t>(layer) * N_EXPERTS + e];
                    exact = exact && plan[0].gate_ptrs[i] == slot && plan[0].up_ptrs[i] == slot + EXP_GATE_BYTES &&
                            plan[0].down_ptrs[i] == slot + EXP_GATE_BYTES + EXP_UP_BYTES;
                    ref_hit_w[i] = ws[hits[i]];
                    got_hit_w[i] = plan[0].weights[i];
                }
                for (size_t i = 0; i < misses.size(); ++i) {
                    exact = exact && plan[0].miss_ids[i] == ids[misses[i]] && p_miss_id[i] == ids[misses[i]];
                    ref_miss_w[i] = ws[misses[i]];
                    got_miss_w[i] = plan[0].miss_weights[i];
                    worst_w = std::max(worst_w, static_cast<double>(std::fabs(p_miss_w[i] - ws[misses[i]])));
                }
                for (int k = 0; k < N_EXPERTS_USED; ++k) worst_w = std::max(worst_w, static_cast<double>(std::fabs(pw[k] - ws[k])));
                total_hits += static_cast<int>(hits.size());
                total_misses += static_cast<int>(misses.size());
                if (!exact) {
                    if (++exact_fails <= 5) {
                        std::printf("  FAIL trial %d (%s%s) layer %d: got hit_count %d miss_count %d, expected %zu / %zu\n",
                                    trial, use_forced ? "forced" : "top8", trial % 7 == 0 ? ", all ties" : (trial % 11 == 0 ? ", 200 ties" : ""),
                                    layer, plan[0].hit_count, plan[0].miss_count, hits.size(), misses.size());
                    }
                }
            }
            {
                std::vector<uint8_t *> layout_slots(N_LAYERS * N_EXPERTS, nullptr);
                uint8_t * layout_slot = reinterpret_cast<uint8_t *>(static_cast<uintptr_t>(0x200000ull));
                layout_slots[17] = layout_slot;
                std::fill(forced.begin(), forced.end(), 0);
                for (int k = 0; k < N_EXPERTS_USED; ++k) forced[k] = 17 + k;
                forced[N_LAYERS * N_EXPERTS_USED] = 1;
                q.memcpy(d_slots, layout_slots.data(), layout_slots.size() * sizeof(uint8_t *));
                q.memcpy(d_forced, forced.data(), forced.size() * 4);
                gpu::launch_moe_router_top8_strata_t1<1, gpu::mtp::MTP_GATE_BYTES, gpu::mtp::MTP_UP_BYTES>(
                    q, d_logits, d_x, d_slots, 0, gpu::SlotPtrUpdates{}, d_plan, d_pkg, d_forced);
                std::vector<gpu::DeviceHitPlan> layout_plan(1);
                q.memcpy(layout_plan.data(), d_plan, sizeof(gpu::DeviceHitPlan));
                q.wait_and_throw();
                const bool layout_ok = layout_plan[0].hit_count == 1 && layout_plan[0].miss_count == 7 &&
                    layout_plan[0].gate_ptrs[0] == layout_slot &&
                    layout_plan[0].up_ptrs[0] == layout_slot + gpu::mtp::MTP_GATE_BYTES &&
                    layout_plan[0].down_ptrs[0] == layout_slot + gpu::mtp::MTP_GATE_BYTES + gpu::mtp::MTP_UP_BYTES &&
                    layout_plan[0].miss_ids[0] == 18 && layout_plan[0].miss_ids[6] == 24;
                std::printf("  [%s] %-42s  gate=%zu up=%zu down=%zu\n",
                            layout_ok ? "PASS" : "FAIL", "Router custom Q5_K expert strides",
                            gpu::mtp::MTP_GATE_BYTES, gpu::mtp::MTP_UP_BYTES, gpu::mtp::MTP_DOWN_BYTES);
                all_ok = all_ok && layout_ok;
            }
            const bool pkg_x_ok = std::memcmp(pkg.data() + gpu::CTRL_PKG_HDR_BYTES, x.data(), D_MODEL * 4) == 0;
            std::printf("  [%s] %-42s  trials=300 (ties=%d forced=%d)  hits=%d misses=%d  exact fails=%d\n",
                        exact_fails == 0 ? "PASS" : "FAIL", "Router ids / plan ptrs / counts", n_ties, n_forced, total_hits, total_misses, exact_fails);
            std::printf("  [%s] %-42s  last trial: hit weights %.3e, miss weights %.3e, all weights %.3e, payload %s\n",
                        (worst_w <= 2e-6 && pkg_x_ok) ? "PASS" : "FAIL", "Router weights (tol 2e-6) + payload",
                        compare_f32(ref_hit_w.data(), got_hit_w.data(), N_EXPERTS_USED).max_abs,
                        compare_f32(ref_miss_w.data(), got_miss_w.data(), N_EXPERTS_USED).max_abs, worst_w, pkg_x_ok ? "exact" : "DIFFERS");
            all_ok = all_ok && exact_fails == 0 && worst_w <= 2e-6 && pkg_x_ok;
            sycl::free(d_logits, q); sycl::free(d_x, q); sycl::free(d_slots, q); sycl::free(d_plan, q);
            sycl::free(d_pkg, q); sycl::free(d_forced, q);
        }

        // Stage 2E: Fused GDN qkvz+ba 2-row DP4A
        {
            const size_t qb = gpu::gpu_dense_tensor_bytes(b0.attn_qkv_gate);
            const size_t bb = gpu::gpu_dense_tensor_bytes(b0.ssm_beta_alpha);
            std::vector<uint8_t> hba(bb);
            gpu::pack_q8_0_padded(b0.ssm_beta_alpha.data, hba.data(), (D_MODEL / 32) * (2 * SSM_DT_RANK));
            uint8_t * d_qw = sycl::malloc_device<uint8_t>(qb, q);
            uint8_t * d_bw = sycl::malloc_device<uint8_t>(bb, q);
            q.memcpy(d_qw, b0.attn_qkv_gate.data, qb);
            q.memcpy(d_bw, hba.data(), bb);

            std::vector<float> hx(D_MODEL);
            for (int i = 0; i < D_MODEL; ++i) hx[i] = std::sin(i * 0.19f) * 0.8f;
            float * d_x = sycl::malloc_device<float>(D_MODEL, q);
            gpu::BlockQ8_1 * d_xq = sycl::malloc_device<gpu::BlockQ8_1>(4 * D_MODEL / 32, q);
            float * d_qr = sycl::malloc_device<float>(4 * SSM_QKV_GATE_ROWS, q);
            float * d_qf = sycl::malloc_device<float>(4 * SSM_QKV_GATE_ROWS, q);
            float * d_br = sycl::malloc_device<float>(8 * SSM_DT_RANK, q);
            float * d_bf = sycl::malloc_device<float>(8 * SSM_DT_RANK, q);
            q.memcpy(d_x, hx.data(), hx.size() * sizeof(float));
            gpu::launch_quantize_q8_1_t1(q, d_x, d_xq, D_MODEL);
            gpu::launch_matmul(q, GGMLType::Q5_K, d_qw, D_MODEL, SSM_QKV_GATE_ROWS, d_x, D_MODEL, d_qr, SSM_QKV_GATE_ROWS, 1);
            gpu::launch_matmul(q, GGMLType::Q8_0, d_bw, D_MODEL, 2 * SSM_DT_RANK,   d_x, D_MODEL, d_br, 2 * SSM_DT_RANK,   1);
            gpu::launch_gdn_qkvz_ba_q8_t1(q, d_qw, d_bw, d_xq, d_qf, d_bf);

            std::vector<float> qr(SSM_QKV_GATE_ROWS), qf(SSM_QKV_GATE_ROWS), br(2 * SSM_DT_RANK), bf(2 * SSM_DT_RANK);
            q.memcpy(qr.data(), d_qr, qr.size() * sizeof(float));
            q.memcpy(qf.data(), d_qf, qf.size() * sizeof(float));
            q.memcpy(br.data(), d_br, br.size() * sizeof(float));
            q.memcpy(bf.data(), d_bf, bf.size() * sizeof(float));
            q.wait_and_throw();
            all_ok &= check_pass("Stage 2E GDN qkvz (Q5_K 2-row)", compare_f32(qr.data(), qf.data(), SSM_QKV_GATE_ROWS), 0.999, 0.05);
            all_ok &= check_pass("Stage 2E GDN ba (Q8_0 fused)",    compare_f32(br.data(), bf.data(), 2 * SSM_DT_RANK),   0.999, 0.05);
            for (int col = 0; col < D_MODEL; ++col) hx[col] = std::cos(col * 0.17f);
            q.memcpy(d_x, hx.data(), hx.size() * sizeof(float));
            gpu::launch_quantize_q8_1_t1(q, d_x, d_xq + D_MODEL / 32, D_MODEL);
            gpu::fast::launch_gdn_qkvz_ba_q8_t2_fast(q, d_qw, d_bw, d_xq, d_qr, d_br);
            gpu::fast::launch_gdn_q5_layout(q, d_qw, true);
            gpu::fast::launch_gdn_qkvz_ba_q8_t2_fast<true>(q, d_qw, d_bw, d_xq, d_qf, d_bf);
            gpu::fast::launch_gdn_q5_layout(q, d_qw, false);
            std::vector<uint8_t> restored(qb);
            qr.resize(2 * SSM_QKV_GATE_ROWS);
            qf.resize(qr.size());
            br.resize(4 * SSM_DT_RANK);
            bf.resize(br.size());
            q.memcpy(restored.data(), d_qw, qb);
            q.memcpy(qr.data(), d_qr, qr.size() * sizeof(float));
            q.memcpy(qf.data(), d_qf, qf.size() * sizeof(float));
            q.memcpy(br.data(), d_br, br.size() * sizeof(float));
            q.memcpy(bf.data(), d_bf, bf.size() * sizeof(float));
            q.wait_and_throw();
            const bool exact = std::memcmp(qr.data(), qf.data(), qr.size() * sizeof(float)) == 0 &&
                               std::memcmp(br.data(), bf.data(), br.size() * sizeof(float)) == 0 &&
                               std::memcmp(restored.data(), b0.attn_qkv_gate.data, qb) == 0;
            std::printf("[%s] GDN packed T=2 projections and Q5_K round trip\n", exact ? "PASS" : "FAIL");
            all_ok &= exact;
            for (int row = 2; row < 4; ++row) {
                for (int col = 0; col < D_MODEL; ++col) hx[col] = std::sin(col * 0.13f + row);
                q.memcpy(d_x, hx.data(), hx.size() * sizeof(float)).wait_and_throw();
                gpu::launch_quantize_q8_1_t1(q, d_x, d_xq + row * (D_MODEL / 32), D_MODEL);
            }
            gpu::fast::launch_gdn_qkvz_ba_q8_t2_fast(q, d_qw, d_bw, d_xq + 2 * D_MODEL / 32,
                                                       d_qr + 2 * SSM_QKV_GATE_ROWS, d_br + 4 * SSM_DT_RANK);
            gpu::fast::launch_gdn_q5_layout(q, d_qw, true);
            gpu::fast::launch_gdn_qkvz_ba_q8_t2_fast<true, 4>(q, d_qw, d_bw, d_xq, d_qf, d_bf);
            qr.resize(4 * SSM_QKV_GATE_ROWS);
            qf.resize(qr.size());
            br.resize(8 * SSM_DT_RANK);
            bf.resize(br.size());
            q.memcpy(qr.data(), d_qr, qr.size() * sizeof(float));
            q.memcpy(qf.data(), d_qf, qf.size() * sizeof(float));
            q.memcpy(br.data(), d_br, br.size() * sizeof(float));
            q.memcpy(bf.data(), d_bf, bf.size() * sizeof(float)).wait_and_throw();
            all_ok &= check_pass("GDN Q5_K T=4 vs two pairs", compare_f32(qr.data(), qf.data(), qr.size()), 0.999999, 1e-4);
            all_ok &= check_pass("GDN beta/alpha T=4 vs two pairs", compare_f32(br.data(), bf.data(), br.size()), 0.999999, 1e-4);
            sycl::free(d_qw, q); sycl::free(d_bw, q); sycl::free(d_x, q); sycl::free(d_xq, q);
            sycl::free(d_qr, q); sycl::free(d_qf, q); sycl::free(d_br, q); sycl::free(d_bf, q);
        }

        {
            auto check_projection = [&]<int Inputs, int Rows>(gpu::fast::PackedProjectionQ8<Inputs, Rows> projection,
                                                             const auto &... tensors) {
                constexpr int blocks = Inputs / 32;
                constexpr size_t bytes = size_t(Rows) * blocks * 36;
                std::vector<uint8_t> padded(bytes), restored(bytes);
                std::vector<float> inputs(4 * Inputs), reference(4 * Rows), result(4 * Rows);
                for (size_t index = 0; index < inputs.size(); ++index) inputs[index] = std::sin(index * 0.125f);
                std::vector<gpu::BlockQ8_1> activations(4 * blocks);
                gpu::quantize_row_q8_1_host(inputs.data(), activations.data(), inputs.size());
                if ((tensors.nbytes + ...) != size_t(Rows) * blocks * 34) return false;
                size_t offset = 0;
                auto append = [&](const auto & tensor) {
                    const size_t count = tensor.nbytes / 34;
                    gpu::pack_q8_0_padded(tensor.data, padded.data() + offset, count);
                    offset += count * 36;
                };
                (append(tensors), ...);
                if (offset != bytes) return false;
                auto * matrix = sycl::malloc_device<uint8_t>(bytes, q);
                auto * input = sycl::malloc_device<gpu::BlockQ8_1>(4 * blocks, q);
                auto * output = sycl::malloc_device<float>(result.size(), q);
                q.memcpy(input, activations.data(), activations.size() * sizeof(gpu::BlockQ8_1));
                q.memcpy(matrix, padded.data(), bytes);
                gpu::fast::launch_matmul_q8_1_t2_fast<GGMLType::Q8_0>(q, matrix, Inputs, Rows, input, output);
                gpu::fast::launch_matmul_q8_1_t2_fast<GGMLType::Q8_0>(q, matrix, Inputs, Rows,
                                                                      input + 2 * blocks, output + 2 * Rows);
                q.memcpy(reference.data(), output, reference.size() * sizeof(float));
                projection.layout(q, matrix, true);
                projection.project(q, matrix, input, output);
                q.memcpy(result.data(), output, 2 * Rows * sizeof(float)).wait_and_throw();
                const bool pair_ok = std::memcmp(result.data(), reference.data(), 2 * Rows * sizeof(float)) == 0;
                projection.template project<4>(q, matrix, input, output);
                q.memcpy(result.data(), output, result.size() * sizeof(float));
                projection.layout(q, matrix, false);
                q.memcpy(restored.data(), matrix, bytes).wait_and_throw();
                if constexpr (Inputs == SSM_VAL_DIM && Rows == D_MODEL) {
                    std::vector<float> xmx(2 * Rows);
                    gpu::XmxOutputQ8::layout(q, matrix, true);
                    gpu::XmxOutputQ8::project(q, matrix, input, output);
                    q.memcpy(xmx.data(), output, xmx.size() * sizeof(float));
                    gpu::XmxOutputQ8::layout(q, matrix, false);
                    std::vector<uint8_t> roundtrip(bytes);
                    q.memcpy(roundtrip.data(), matrix, bytes).wait_and_throw();
                    const auto error = compare_f32(reference.data(), xmx.data(), xmx.size());
                    const bool ok = roundtrip == padded && error.cos_sim > 0.999999 && error.max_abs < 1e-4;
                    std::printf("[%s] XMX output T=2 and Q8_0 round trip cos=%.9f max_abs=%.3e\n",
                                ok ? "PASS" : "FAIL", error.cos_sim, error.max_abs);
                    all_ok &= ok;
                }
                sycl::free(output, q);
                sycl::free(input, q);
                sycl::free(matrix, q);
                return pair_ok && restored == padded &&
                       check_pass("Packed Q8_0 T=4 vs two pairs", compare_f32(reference.data(), result.data(), result.size()),
                                  0.999999, 1e-4);
            };
            bool exact = check_projection(gpu::fast::PackedOutputQ8{}, b0.ssm_out);
            exact &= check_projection(gpu::fast::PackedOutputQ8{}, b3.attn_output);
            exact &= check_projection(gpu::fast::PackedQkvQ8{}, b3.attn_q, b3.attn_k, b3.attn_v);
            std::printf("[%s] GDN and QSA packed T=2 projections and Q8_0 round trip\n", exact ? "PASS" : "FAIL");
            all_ok &= exact;
        }

        // Stage 2E: DeltaNet fused 4-slot ring conv+recurrent (2 consecutive steps)
        {
            std::vector<float> h_qkvz0(SSM_QKV_GATE_ROWS), h_qkvz1(SSM_QKV_GATE_ROWS);
            std::vector<float> h_ba0(2 * SSM_DT_RANK), h_ba1(2 * SSM_DT_RANK);
            std::vector<float> h_hist(SSM_CONV_HIST * SSM_CONV_DIM);
            std::vector<float> h_ssm(SSM_DT_RANK * SSM_D_STATE * SSM_D_STATE);
            for (int i = 0; i < SSM_QKV_GATE_ROWS; ++i) {
                h_qkvz0[i] = 0.25f * std::sin(i * 0.03f);
                h_qkvz1[i] = 0.25f * std::cos(i * 0.05f);
            }
            for (int i = 0; i < 2 * SSM_DT_RANK; ++i) {
                h_ba0[i] = 0.1f * std::sin(i * 0.4f);
                h_ba1[i] = -0.1f * std::cos(i * 0.3f);
            }
            for (size_t i = 0; i < h_hist.size(); ++i) h_hist[i] = 0.1f * std::cos(i * 0.07f);
            for (size_t i = 0; i < h_ssm.size(); ++i)  h_ssm[i]  = 0.02f * std::sin(i * 0.011f);

            float * d_qkvz = sycl::malloc_device<float>(SSM_QKV_GATE_ROWS, q);
            float * d_ba   = sycl::malloc_device<float>(2 * SSM_DT_RANK, q);
            float * d_cw   = sycl::malloc_device<float>(SSM_CONV_K * SSM_CONV_DIM, q);
            float * d_dtb  = sycl::malloc_device<float>(SSM_DT_RANK, q);
            float * d_ssa  = sycl::malloc_device<float>(SSM_DT_RANK, q);
            float * d_ssn  = sycl::malloc_device<float>(SSM_D_STATE, q);
            float * d_cout = sycl::malloc_device<float>(SSM_CONV_DIM, q);
            float * d_hr   = sycl::malloc_device<float>(SSM_CONV_HIST * SSM_CONV_DIM, q);
            float * d_h4   = sycl::malloc_device<float>(gpu::SSM_CONV_RING * SSM_CONV_DIM, q);
            float * d_sr   = sycl::malloc_device<float>(SSM_DT_RANK * SSM_D_STATE * SSM_D_STATE, q);
            float * d_sf   = sycl::malloc_device<float>(SSM_DT_RANK * SSM_D_STATE * SSM_D_STATE, q);
            float * d_or   = sycl::malloc_device<float>(SSM_VAL_DIM, q);
            float * d_of   = sycl::malloc_device<float>(SSM_VAL_DIM, q);
            gpu::BlockQ8_1 * d_oq8 = sycl::malloc_device<gpu::BlockQ8_1>(SSM_VAL_DIM / 32, q);

            q.memcpy(d_cw,  b0.ssm_conv1d.data, SSM_CONV_K * SSM_CONV_DIM * sizeof(float));
            q.memcpy(d_dtb, b0.ssm_dt_bias.data, SSM_DT_RANK * sizeof(float));
            q.memcpy(d_ssa, b0.ssm_a.data, SSM_DT_RANK * sizeof(float));
            q.memcpy(d_ssn, b0.ssm_norm.data, SSM_D_STATE * sizeof(float));
            q.memcpy(d_hr,  h_hist.data(), h_hist.size() * sizeof(float));
            q.memset(d_h4,  0, gpu::SSM_CONV_RING * SSM_CONV_DIM * sizeof(float));
            q.memcpy(d_h4,  h_hist.data(), h_hist.size() * sizeof(float));
            q.memcpy(d_sr,  h_ssm.data(), h_ssm.size() * sizeof(float));
            q.memcpy(d_sf,  h_ssm.data(), h_ssm.size() * sizeof(float));

            // Step 0
            q.memcpy(d_qkvz, h_qkvz0.data(), SSM_QKV_GATE_ROWS * sizeof(float));
            q.memcpy(d_ba,   h_ba0.data(),   2 * SSM_DT_RANK * sizeof(float));
            gpu::launch_deltanet_conv_silu_l2norm_t1(q, d_qkvz, d_cw, d_hr, d_cout);
            gpu::launch_deltanet_recurrent_fused(q, d_cout, d_qkvz, d_ba, d_dtb, d_ssa, d_ssn, d_sr, d_or, 1);
            gpu::launch_deltanet_conv_recurrent_t1(q, d_qkvz, d_ba, d_cw, d_dtb, d_ssa, d_ssn, d_h4, 3, d_sf, d_of, d_oq8);

            // Capture step-0 outputs/state for t2 bit-exact verification
            std::vector<float> t1_out0(SSM_VAL_DIM), t1_st0(h_ssm.size());
            q.memcpy(t1_out0.data(), d_of, t1_out0.size() * sizeof(float));
            q.memcpy(t1_st0.data(),  d_sf, t1_st0.size() * sizeof(float));

            // Step 1
            q.memcpy(d_qkvz, h_qkvz1.data(), SSM_QKV_GATE_ROWS * sizeof(float));
            q.memcpy(d_ba,   h_ba1.data(),   2 * SSM_DT_RANK * sizeof(float));
            gpu::launch_deltanet_conv_silu_l2norm_t1(q, d_qkvz, d_cw, d_hr, d_cout);
            gpu::launch_deltanet_recurrent_fused(q, d_cout, d_qkvz, d_ba, d_dtb, d_ssa, d_ssn, d_sr, d_or, 1);
            gpu::launch_deltanet_conv_recurrent_t1(q, d_qkvz, d_ba, d_cw, d_dtb, d_ssa, d_ssn, d_h4, 4, d_sf, d_of, d_oq8);

            std::vector<float> r_out(SSM_VAL_DIM), f_out(SSM_VAL_DIM), r_st(h_ssm.size()), f_st(h_ssm.size());
            std::vector<float> h4_t1(gpu::SSM_CONV_RING * SSM_CONV_DIM);
            q.memcpy(r_out.data(), d_or, r_out.size() * sizeof(float));
            q.memcpy(f_out.data(), d_of, f_out.size() * sizeof(float));
            q.memcpy(r_st.data(),  d_sr, r_st.size() * sizeof(float));
            q.memcpy(f_st.data(),  d_sf, f_st.size() * sizeof(float));
            q.memcpy(h4_t1.data(), d_h4, h4_t1.size() * sizeof(float));
            q.wait_and_throw();
            all_ok &= check_pass("Stage 2E DeltaNet Fused [2 steps] out",   compare_f32(r_out.data(), f_out.data(), SSM_VAL_DIM), 0.99999);
            all_ok &= check_pass("Stage 2E DeltaNet Fused [2 steps] state", compare_f32(r_st.data(),  f_st.data(),  h_ssm.size()), 0.99999);

            // Bit-exact check of launch_deltanet_conv_recurrent_t2 vs 2x t1
            float * d_qkvz2 = sycl::malloc_device<float>(2 * SSM_QKV_GATE_ROWS, q);
            float * d_ba2   = sycl::malloc_device<float>(4 * SSM_DT_RANK, q);
            float * d_of2   = sycl::malloc_device<float>(2 * SSM_VAL_DIM, q);
            float * d_sf0   = sycl::malloc_device<float>(SSM_DT_RANK * SSM_D_STATE * SSM_D_STATE, q);
            gpu::BlockQ8_1 * d_oq8_2 = sycl::malloc_device<gpu::BlockQ8_1>(2 * (SSM_VAL_DIM / 32), q);
            q.memcpy(d_qkvz2, h_qkvz0.data(), SSM_QKV_GATE_ROWS * sizeof(float));
            q.memcpy(d_qkvz2 + SSM_QKV_GATE_ROWS, h_qkvz1.data(), SSM_QKV_GATE_ROWS * sizeof(float));
            q.memcpy(d_ba2, h_ba0.data(), 2 * SSM_DT_RANK * sizeof(float));
            q.memcpy(d_ba2 + 2 * SSM_DT_RANK, h_ba1.data(), 2 * SSM_DT_RANK * sizeof(float));
            q.memset(d_h4, 0, gpu::SSM_CONV_RING * SSM_CONV_DIM * sizeof(float));
            q.memcpy(d_h4, h_hist.data(), h_hist.size() * sizeof(float));
            q.memcpy(d_sf, h_ssm.data(), h_ssm.size() * sizeof(float));
            gpu::launch_deltanet_conv_recurrent_t2(q, d_qkvz2, d_ba2, d_cw, d_dtb, d_ssa, d_ssn, d_h4, 3, d_sf, d_sf0, d_of2, d_oq8_2);
            std::vector<float> t2_out(2 * SSM_VAL_DIM), t2_st0(h_ssm.size()), t2_st1(h_ssm.size()), h4_t2(gpu::SSM_CONV_RING * SSM_CONV_DIM);
            q.memcpy(t2_out.data(), d_of2, t2_out.size() * sizeof(float));
            q.memcpy(t2_st0.data(), d_sf0, t2_st0.size() * sizeof(float));
            q.memcpy(t2_st1.data(), d_sf,  t2_st1.size() * sizeof(float));
            q.memcpy(h4_t2.data(),  d_h4,  h4_t2.size() * sizeof(float));
            q.wait_and_throw();
            all_ok &= check_pass("DeltaNet T2 fused vs 2xT1 out0",   compare_f32(t1_out0.data(), t2_out.data(), SSM_VAL_DIM), 0.9999999, 0.0f);
            all_ok &= check_pass("DeltaNet T2 fused vs 2xT1 out1",   compare_f32(f_out.data(),   t2_out.data() + SSM_VAL_DIM, SSM_VAL_DIM), 0.9999999, 0.0f);
            all_ok &= check_pass("DeltaNet T2 fused vs 2xT1 ckpt0",  compare_f32(t1_st0.data(),  t2_st0.data(), h_ssm.size()), 0.9999999, 0.0f);
            all_ok &= check_pass("DeltaNet T2 fused vs 2xT1 state1", compare_f32(f_st.data(),    t2_st1.data(), h_ssm.size()), 0.9999999, 0.0f);
            all_ok &= check_pass("DeltaNet T2 fused vs 2xT1 ring8",  compare_f32(h4_t1.data(),   h4_t2.data(),  h4_t1.size()), 0.9999999, 0.0f);
            sycl::free(d_qkvz2, q); sycl::free(d_ba2, q); sycl::free(d_of2, q); sycl::free(d_sf0, q); sycl::free(d_oq8_2, q);
            sycl::free(d_qkvz, q); sycl::free(d_ba, q); sycl::free(d_cw, q); sycl::free(d_dtb, q);
            sycl::free(d_ssa, q); sycl::free(d_ssn, q); sycl::free(d_cout, q);
            sycl::free(d_hr, q); sycl::free(d_h4, q); sycl::free(d_sr, q); sycl::free(d_sf, q);
            sycl::free(d_or, q); sycl::free(d_of, q); sycl::free(d_oq8, q);
        }

        // Stage 2E: Fused QSA Prep & Indexer Pack at pos=10 and pos=63 (pool boundary)
        {
            const auto & b3 = weights.layers[3];
            std::vector<float> h_qf(N_Q_HEADS * HEAD_DIM * 2), h_kr(N_KV_HEADS * HEAD_DIM), h_vr(N_KV_HEADS * HEAD_DIM);
            std::vector<float> h_iq(IDX_HEADS * IDX_DIM), h_ik(IDX_DIM), h_tail((IDX_KPOOL - 1) * IDX_DIM);
            for (size_t i = 0; i < h_qf.size(); ++i)   h_qf[i]   = std::sin(i * 0.041f);
            for (size_t i = 0; i < h_kr.size(); ++i)   h_kr[i]   = std::cos(i * 0.063f);
            for (size_t i = 0; i < h_vr.size(); ++i)   h_vr[i]   = std::sin(i * 0.087f);
            for (size_t i = 0; i < h_iq.size(); ++i)   h_iq[i]   = std::cos(i * 0.11f);
            for (size_t i = 0; i < h_ik.size(); ++i)   h_ik[i]   = std::sin(i * 0.13f);
            for (size_t i = 0; i < h_tail.size(); ++i) h_tail[i] = 0.2f * std::cos(i * 0.017f);

            float * d_qf = sycl::malloc_device<float>(h_qf.size(), q);
            float * d_kr = sycl::malloc_device<float>(h_kr.size(), q);
            float * d_vr = sycl::malloc_device<float>(h_vr.size(), q);
            float * d_qn = sycl::malloc_device<float>(HEAD_DIM, q);
            float * d_kn = sycl::malloc_device<float>(HEAD_DIM, q);
            float * d_iqn = sycl::malloc_device<float>(IDX_DIM, q);
            float * d_ikn = sycl::malloc_device<float>(IDX_DIM, q);
            q.memcpy(d_qf,  h_qf.data(), h_qf.size() * sizeof(float));
            q.memcpy(d_kr,  h_kr.data(), h_kr.size() * sizeof(float));
            q.memcpy(d_vr,  h_vr.data(), h_vr.size() * sizeof(float));
            q.memcpy(d_qn,  b3.attn_q_norm.data, HEAD_DIM * sizeof(float));
            q.memcpy(d_kn,  b3.attn_k_norm.data, HEAD_DIM * sizeof(float));
            q.memcpy(d_iqn, b3.indexer_q_norm.data, IDX_DIM * sizeof(float));
            q.memcpy(d_ikn, b3.indexer_k_norm.data, IDX_DIM * sizeof(float));

            float * d_qr   = sycl::malloc_device<float>(N_Q_HEADS * HEAD_DIM, q);
            float * d_q2   = sycl::malloc_device<float>(N_Q_HEADS * HEAD_DIM, q);
            float * d_gr   = sycl::malloc_device<float>(N_Q_HEADS * HEAD_DIM, q);
            float * d_g2   = sycl::malloc_device<float>(N_Q_HEADS * HEAD_DIM, q);
            uint16_t * d_kfr = sycl::malloc_device<uint16_t>(N_KV_HEADS * HEAD_DIM, q);
            uint16_t * d_kf2 = sycl::malloc_device<uint16_t>(N_KV_HEADS * HEAD_DIM, q);
            uint16_t * d_vfr = sycl::malloc_device<uint16_t>(N_KV_HEADS * HEAD_DIM, q);
            uint16_t * d_vf2 = sycl::malloc_device<uint16_t>(N_KV_HEADS * HEAD_DIM, q);
            float * d_iqr  = sycl::malloc_device<float>(IDX_HEADS * IDX_DIM, q);
            float * d_iq2  = sycl::malloc_device<float>(IDX_HEADS * IDX_DIM, q);
            float * d_ik   = sycl::malloc_device<float>(IDX_DIM, q);
            float * d_tr   = sycl::malloc_device<float>(h_tail.size(), q);
            float * d_t2   = sycl::malloc_device<float>(h_tail.size(), q);
            // The indexer prep writes the pooled key of block pos / IDX_KPOOL: with test_pos=63
            // that is block 15, so the pool must hold at least 16 blocks, not IDX_KPOOL.
            constexpr int32_t PK_BLOCKS = 16;
            uint16_t * d_pkr = sycl::malloc_device<uint16_t>(PK_BLOCKS * IDX_DIM, q);
            uint16_t * d_pk2 = sycl::malloc_device<uint16_t>(PK_BLOCKS * IDX_DIM, q);
            q.memcpy(d_ik, h_ik.data(), h_ik.size() * sizeof(float));

            for (int32_t test_pos : {10, 63}) {
                q.memcpy(d_iqr, h_iq.data(), h_iq.size() * sizeof(float));
                q.memcpy(d_iq2, h_iq.data(), h_iq.size() * sizeof(float));
                q.memcpy(d_tr,  h_tail.data(), h_tail.size() * sizeof(float));
                q.memcpy(d_t2,  h_tail.data(), h_tail.size() * sizeof(float));
                q.memset(d_pkr, 0, PK_BLOCKS * IDX_DIM * sizeof(uint16_t));
                q.memset(d_pk2, 0, PK_BLOCKS * IDX_DIM * sizeof(uint16_t));

                gpu::launch_qsa_qkv_rope_pack(q, d_qf, d_kr, d_vr, d_qn, d_kn, d_qr, d_gr, d_kfr, d_vfr, test_pos, 1);
                gpu::launch_qsa_indexer_prep(q, d_iqr, d_ik, d_iqn, d_ikn, d_tr, d_pkr, test_pos, 1);
                gpu::launch_qsa_prep_pack_t1(q, d_qf, d_kr, d_vr, d_qn, d_kn, d_q2, d_g2, d_kf2, d_vf2,
                                             d_iq2, d_ik, d_iqn, d_ikn, d_t2, d_pk2, test_pos);

                std::vector<float> r_q(N_Q_HEADS * HEAD_DIM), f_q(N_Q_HEADS * HEAD_DIM);
                std::vector<float> r_iq(IDX_HEADS * IDX_DIM), f_iq(IDX_HEADS * IDX_DIM);
                std::vector<uint16_t> r_k(N_KV_HEADS * HEAD_DIM), f_k(N_KV_HEADS * HEAD_DIM);
                std::vector<uint16_t> r_pk(PK_BLOCKS * IDX_DIM), f_pk(PK_BLOCKS * IDX_DIM);
                q.memcpy(r_q.data(), d_qr, r_q.size() * sizeof(float));
                q.memcpy(f_q.data(), d_q2, f_q.size() * sizeof(float));
                q.memcpy(r_iq.data(), d_iqr, r_iq.size() * sizeof(float));
                q.memcpy(f_iq.data(), d_iq2, f_iq.size() * sizeof(float));
                q.memcpy(r_k.data(), d_kfr, r_k.size() * sizeof(uint16_t));
                q.memcpy(f_k.data(), d_kf2, f_k.size() * sizeof(uint16_t));
                q.memcpy(r_pk.data(), d_pkr, r_pk.size() * sizeof(uint16_t));
                q.memcpy(f_pk.data(), d_pk2, f_pk.size() * sizeof(uint16_t));
                q.wait_and_throw();

                const bool fp16_exact = (r_k == f_k) && (r_pk == f_pk);
                all_ok &= check_pass(test_pos == 10 ? "Stage 2E QSA Prep [pos=10] Q" : "Stage 2E QSA Prep [pos=63] Q",
                                     compare_f32(r_q.data(), f_q.data(), r_q.size()), 0.99999);
                all_ok &= check_pass(test_pos == 10 ? "Stage 2E QSA Prep [pos=10] IdxQ" : "Stage 2E QSA Prep [pos=63] IdxQ",
                                     compare_f32(r_iq.data(), f_iq.data(), r_iq.size()), 0.99999);
                std::printf("  %-40s : fp16_exact=%s\n",
                            test_pos == 10 ? "Stage 2E QSA Prep [pos=10] K/Pool" : "Stage 2E QSA Prep [pos=63] K/Pool",
                            fp16_exact ? "PASS" : "FAIL");
                all_ok &= fp16_exact;
                // Draft prefill skips the Q heads. Both K and V must land in the
                // same FP16 order as the full projection, including the last head.
                gpu::launch_qsa_qkv_rope_pack<true>(q, nullptr, d_kr, d_vr, nullptr, d_kn,
                    nullptr, nullptr, d_kf2, d_vf2, test_pos, 1);
                std::vector<uint16_t> ref_v(r_k.size()), got_v(r_k.size());
                q.memcpy(f_k.data(), d_kf2, f_k.size() * sizeof(uint16_t));
                q.memcpy(ref_v.data(), d_vfr, ref_v.size() * sizeof(uint16_t));
                q.memcpy(got_v.data(), d_vf2, got_v.size() * sizeof(uint16_t)).wait_and_throw();
                const bool kv_exact = f_k == r_k && ref_v == got_v;
                std::printf("  [%s] Draft KV-only RoPE [pos=%d]\n", kv_exact ? "PASS" : "FAIL", test_pos);
                all_ok &= kv_exact;
            }

            // After rejecting token 1, overwrite its position with a different
            // key and finish that block. Exercise every offset in a pooled key.
            const size_t qkv_count = h_qf.size() + h_kr.size() + h_vr.size();
            const size_t pkg_bytes = h_qf.size() * sizeof(float) + 2 * h_kr.size() * sizeof(uint16_t);
            float * pair_qkv = sycl::malloc_device<float>(2 * qkv_count, q);
            auto * pair_pkg = sycl::malloc_shared<uint8_t>(2 * pkg_bytes, q);
            float * pair_keys = sycl::malloc_device<float>(2 * IDX_DIM, q);
            int32_t * pair_pos = sycl::malloc_device<int32_t>(2, q);
            constexpr int stage_rows = 2 * IDX_KPOOL;
            const size_t kv_size = h_kr.size();
            auto * step = sycl::malloc_shared<uint16_t>(4 * kv_size, q);
            auto * stage = sycl::malloc_shared<uint16_t>(2 * (stage_rows + 1) * kv_size, q);
            auto * values = stage + (stage_rows + 1) * kv_size;
            std::vector<float> raw(2 * qkv_count);
            fill_pattern(raw, 0x4ab1u);
            q.memcpy(pair_qkv, raw.data(), raw.size() * sizeof(float));
            q.memcpy(pair_keys, h_ik.data(), IDX_DIM * sizeof(float));
            q.memcpy(pair_keys + IDX_DIM, h_tail.data(), IDX_DIM * sizeof(float));
            auto append_key = [&](int32_t pos, float * tail, uint16_t * pool) {
                gpu::launch_qsa_prep_pack_t1(q, d_qf, d_kr, d_vr, d_qn, d_kn, d_q2, d_g2, d_kf2, d_vf2,
                                             nullptr, d_ik, d_iqn, d_ikn, tail, pool, pos);
            };
            for (int32_t offset = 0; offset < IDX_KPOOL; ++offset) {
                const int32_t pos = IDX_KPOOL + offset;
                const int32_t positions[] = {pos, pos + 1};
                q.memcpy(pair_pos, positions, sizeof(positions));
                q.memcpy(d_tr, h_tail.data(), h_tail.size() * sizeof(float));
                q.memcpy(d_t2, h_tail.data(), h_tail.size() * sizeof(float));
                q.memset(d_pkr, 0, PK_BLOCKS * IDX_DIM * sizeof(uint16_t));
                q.memset(d_pk2, 0, PK_BLOCKS * IDX_DIM * sizeof(uint16_t));
                q.memset(stage, 0xff, 2 * (stage_rows + 1) * kv_size * sizeof(uint16_t));
                append_key(pos, d_tr, d_pkr);
                gpu::launch_qsa_prep_pack_t2(q, pair_qkv, d_qn, d_kn, pair_pkg, nullptr,
                                             pair_keys, d_iqn, d_ikn, d_t2, d_pk2, pair_pos,
                                             step, stage, values, stage_rows);
                const int32_t block_end = ((pos + 1) / IDX_KPOOL + 1) * IDX_KPOOL;
                for (int32_t p = pos + 1; p < block_end; ++p) {
                    append_key(p, d_tr, d_pkr);
                    append_key(p, d_t2, d_pk2);
                }
                std::vector<uint16_t> ref_pool(PK_BLOCKS * IDX_DIM), got_pool(ref_pool.size());
                q.memcpy(ref_pool.data(), d_pkr, ref_pool.size() * sizeof(uint16_t));
                q.memcpy(got_pool.data(), d_pk2, got_pool.size() * sizeof(uint16_t)).wait_and_throw();
                bool exact = got_pool == ref_pool;
                for (int row = 0; row < 2; ++row) {
                    const auto * kv = reinterpret_cast<const uint16_t *>(pair_pkg + row * pkg_bytes + h_qf.size() * sizeof(float));
                    exact &= !std::memcmp(step + row * 2 * kv_size, kv, 2 * kv_size * sizeof(uint16_t));
                    for (size_t dim = 0; dim < kv_size; ++dim) {
                        const size_t index = positions[row] * kv_size + dim;
                        exact &= stage[index] == (positions[row] < stage_rows ? kv[dim] : 0xffffu);
                        exact &= values[index] == (positions[row] < stage_rows ? kv[kv_size + dim] : 0xffffu);
                    }
                }
                std::printf("  QSA rejected pair at offset %d: pooled keys and KV writes %s\n", offset, exact ? "PASS" : "FAIL");
                all_ok &= exact;
            }
            sycl::free(pair_qkv, q); sycl::free(pair_pkg, q); sycl::free(pair_keys, q); sycl::free(pair_pos, q);
            sycl::free(step, q); sycl::free(stage, q);
            sycl::free(d_qf, q); sycl::free(d_kr, q); sycl::free(d_vr, q); sycl::free(d_qn, q); sycl::free(d_kn, q);
            sycl::free(d_iqn, q); sycl::free(d_ikn, q); sycl::free(d_qr, q); sycl::free(d_q2, q);
            sycl::free(d_gr, q); sycl::free(d_g2, q); sycl::free(d_kfr, q); sycl::free(d_kf2, q);
            sycl::free(d_vfr, q); sycl::free(d_vf2, q); sycl::free(d_iqr, q); sycl::free(d_iq2, q);
            sycl::free(d_ik, q); sycl::free(d_tr, q); sycl::free(d_t2, q); sycl::free(d_pkr, q); sycl::free(d_pk2, q);
        }

        // Stage 2E: Joint Fused Shexp + MoE Hit (gate+up & down) at hit_count=0 and hit_count=4
        {
            const size_t sb = gpu::gpu_dense_tensor_bytes(b0.ffn_gate_shexp);
            const size_t db = gpu::gpu_dense_tensor_bytes(b0.ffn_down_shexp);
            std::vector<uint8_t> hg(sb), hu(sb), hd(db);
            gpu::pack_q8_0_padded(b0.ffn_gate_shexp.data, hg.data(), (D_MODEL / 32) * D_FF_SHEXP);
            gpu::pack_q8_0_padded(b0.ffn_up_shexp.data,   hu.data(), (D_MODEL / 32) * D_FF_SHEXP);
            gpu::pack_q8_0_padded(b0.ffn_down_shexp.data, hd.data(), (D_FF_SHEXP / 32) * D_MODEL);

            uint8_t * d_sg = sycl::malloc_device<uint8_t>(sb, q);
            uint8_t * d_su = sycl::malloc_device<uint8_t>(sb, q);
            uint8_t * d_sd = sycl::malloc_device<uint8_t>(db, q);
            q.memcpy(d_sg, hg.data(), sb);
            q.memcpy(d_su, hu.data(), sb);
            q.memcpy(d_sd, hd.data(), db);

            const int32_t hit_ids[4] = {3, 17, 64, 199};
            const float   hit_ws[4]  = {0.35f, 0.25f, 0.22f, 0.18f};
            uint8_t * d_exp_pool = sycl::malloc_device<uint8_t>(4 * EXP_TOTAL_BYTES, q);
            gpu::DeviceHitPlan h_plan{};
            gpu::HitExpertBatch ref_batch{};
            for (int k = 0; k < 4; ++k) {
                uint8_t * slot = d_exp_pool + static_cast<size_t>(k) * EXP_TOTAL_BYTES;
                q.memcpy(slot, b0.ffn_gate_exps.expert_ptr(hit_ids[k], EXP_GATE_BYTES), EXP_GATE_BYTES);
                q.memcpy(slot + EXP_GATE_BYTES, b0.ffn_up_exps.expert_ptr(hit_ids[k], EXP_UP_BYTES), EXP_UP_BYTES);
                q.memcpy(slot + EXP_GATE_BYTES + EXP_UP_BYTES, b0.ffn_down_exps.expert_ptr(hit_ids[k], EXP_DOWN_BYTES), EXP_DOWN_BYTES);
                h_plan.gate_ptrs[k] = slot;
                h_plan.up_ptrs[k]   = slot + EXP_GATE_BYTES;
                h_plan.down_ptrs[k] = slot + EXP_GATE_BYTES + EXP_UP_BYTES;
                h_plan.weights[k]   = hit_ws[k];
                ref_batch.gate_ptrs[k] = slot;
                ref_batch.up_ptrs[k]   = slot + EXP_GATE_BYTES;
                ref_batch.down_ptrs[k] = slot + EXP_GATE_BYTES + EXP_UP_BYTES;
                ref_batch.weights[k]   = hit_ws[k];
            }

            std::vector<float> hx(D_MODEL);
            for (int i = 0; i < D_MODEL; ++i) hx[i] = std::sin(i * 0.13f);
            const float gl = 0.42f;
            float * d_x = sycl::malloc_device<float>(D_MODEL, q);
            gpu::BlockQ8_1 * d_xq = sycl::malloc_device<gpu::BlockQ8_1>(D_MODEL / 32, q);
            float * d_gl = sycl::malloc_device<float>(1, q);
            float * d_sh_ref = sycl::malloc_device<float>(D_FF_SHEXP, q);
            float * d_mh_ref = sycl::malloc_device<float>(4 * D_FF_EXP, q);
            gpu::BlockQ8_1 * d_sh_q8  = sycl::malloc_device<gpu::BlockQ8_1>(D_FF_SHEXP / 32, q);
            gpu::BlockQ8_1 * d_mh_q8  = sycl::malloc_device<gpu::BlockQ8_1>(N_EXPERTS_USED * (D_FF_EXP / 32), q);
            gpu::DeviceHitPlan * d_pl = sycl::malloc_device<gpu::DeviceHitPlan>(1, q);
            float * d_oref = sycl::malloc_device<float>(D_MODEL, q);
            float * d_ofus = sycl::malloc_device<float>(D_MODEL, q);
            q.memcpy(d_x, hx.data(), D_MODEL * sizeof(float));
            q.memcpy(d_gl, &gl, sizeof(float));
            gpu::launch_quantize_q8_1_t1(q, d_x, d_xq, D_MODEL);

            for (int32_t hc : {0, 4}) {
                h_plan.hit_count = hc;
                ref_batch.count  = hc;
                q.memcpy(d_pl, &h_plan, sizeof(h_plan));
                gpu::launch_shexp_gate_up_swiglu_t1(q, d_sg, d_su, d_x, d_sh_ref);
                gpu::launch_shexp_down_scale_t1(q, d_sd, d_sh_ref, d_gl, d_oref);
                if (hc > 0) {
                    gpu::launch_moe_hit_gate_up_swiglu(q, ref_batch, d_x, d_mh_ref);
                    gpu::launch_moe_hit_down_accum(q, ref_batch, d_mh_ref, d_oref);
                }
                gpu::launch_shexp_and_moe_hit_gate_up_q8_t1(q, d_sg, d_su, d_pl, d_xq, d_sh_q8, d_mh_q8);
                gpu::launch_shexp_and_moe_hit_down_q8_t1(q, d_sd, d_sh_q8, d_gl, d_pl, d_mh_q8, d_ofus);

                std::vector<float> r_out(D_MODEL), f_out(D_MODEL);
                q.memcpy(r_out.data(), d_oref, D_MODEL * sizeof(float));
                q.memcpy(f_out.data(), d_ofus, D_MODEL * sizeof(float));
                q.wait_and_throw();
                all_ok &= check_pass(hc == 0 ? "Stage 2E Fused Shexp+0Hit" : "Stage 2E Fused Shexp+4Hit",
                                     compare_f32(r_out.data(), f_out.data(), D_MODEL), 0.999, 0.05);
            }
            sycl::free(d_sg, q); sycl::free(d_su, q); sycl::free(d_sd, q);
            sycl::free(d_exp_pool, q); sycl::free(d_x, q); sycl::free(d_xq, q); sycl::free(d_gl, q);
            sycl::free(d_sh_ref, q); sycl::free(d_mh_ref, q); sycl::free(d_sh_q8, q);
            sycl::free(d_mh_q8, q); sycl::free(d_pl, q); sycl::free(d_oref, q); sycl::free(d_ofus, q);
        }
    }

    std::printf("\n=== 4d. Stage 3 Prefill Kernel Accuracy Tests ===\n");
    {
        // 1. Tiled DP4A Batch GEMM (T=64) across Q8_0, Q4_K, Q5_K, Q6_K, IQ4_XS
        auto test_batch_gemm = [&](const char * label, const uint8_t * w_src, GGMLType wt, int32_t n_in, int32_t n_out, int32_t n_tok) {
            const size_t gpu_bytes = gpu::gpu_dense_row_bytes(wt, n_in) * static_cast<size_t>(n_out);
            std::vector<uint8_t> packed;
            const uint8_t * up_ptr = w_src;
            if (wt == GGMLType::Q8_0) {
                packed.resize(gpu_bytes);
                gpu::pack_q8_0_padded(w_src, packed.data(), (static_cast<size_t>(n_in) / 32) * n_out);
                up_ptr = packed.data();
            } else if (wt == GGMLType::Q6_K) {
                packed.resize(gpu_bytes);
                gpu::pack_q6_k_padded(w_src, packed.data(), (static_cast<size_t>(n_in) / 256) * n_out);
                up_ptr = packed.data();
            }
            std::vector<float> hx(static_cast<size_t>(n_tok) * n_in);
            fill_pattern(hx, 9001u + static_cast<uint32_t>(wt), 0.25f);
            std::vector<float> y_ref(static_cast<size_t>(n_tok) * n_out);
            cpu_matmul_exact_f32(w_src, wt, n_in, n_out, hx.data(), y_ref.data(), n_tok);

            uint8_t * d_w = sycl::malloc_device<uint8_t>(gpu_bytes, q);
            float *   d_x = sycl::malloc_device<float>(hx.size(), q);
            gpu::BlockQ8_1 * d_xq = sycl::malloc_device<gpu::BlockQ8_1>(static_cast<size_t>(n_tok) * (n_in / 32), q);
            float *   d_y = sycl::malloc_device<float>(y_ref.size(), q);
            q.memcpy(d_w, up_ptr, gpu_bytes);
            q.memcpy(d_x, hx.data(), hx.size() * sizeof(float));
            gpu::launch_quantize_q8_1_batch(q, d_x, n_in, d_xq, n_in, n_tok);
            switch (wt) {
                case GGMLType::Q8_0:   gpu::launch_matmul_q8_1_batch<GGMLType::Q8_0>  (q, d_w, n_in, n_out, d_xq, d_y, n_out, n_tok); break;
                case GGMLType::Q4_K:   gpu::launch_matmul_q8_1_batch<GGMLType::Q4_K>  (q, d_w, n_in, n_out, d_xq, d_y, n_out, n_tok); break;
                case GGMLType::Q5_K:   gpu::launch_matmul_q8_1_batch<GGMLType::Q5_K>  (q, d_w, n_in, n_out, d_xq, d_y, n_out, n_tok); break;
                case GGMLType::Q6_K:   gpu::launch_matmul_q8_1_batch<GGMLType::Q6_K>  (q, d_w, n_in, n_out, d_xq, d_y, n_out, n_tok); break;
                case GGMLType::IQ4_XS: gpu::launch_matmul_q8_1_batch<GGMLType::IQ4_XS>(q, d_w, n_in, n_out, d_xq, d_y, n_out, n_tok); break;
                default: break;
            }
            std::vector<float> y_got(y_ref.size());
            q.memcpy(y_got.data(), d_y, y_got.size() * sizeof(float)).wait_and_throw();
            all_ok &= check_pass(label, compare_f32(y_ref.data(), y_got.data(), y_got.size()), 0.999, 0.05);
            sycl::free(d_w, q); sycl::free(d_x, q); sycl::free(d_xq, q); sycl::free(d_y, q);
        };

        test_batch_gemm("Stage 3 Batch Q8_0   [T=64]",  b0.ssm_out.data,             GGMLType::Q8_0,   SSM_VAL_DIM, 256, 64);
        test_batch_gemm("Stage 3 Batch Q4_K   [T=64]",  b0.ffn_down_exps.data,       GGMLType::Q4_K,   D_FF_EXP,    256, 64);
        test_batch_gemm("Stage 3 Batch Q5_K   [T=64]",  b0.attn_qkv_gate.data,       GGMLType::Q5_K,   D_MODEL,     256, 64);
        test_batch_gemm("Stage 3 Batch Q6_K   [T=64]",  b0.hc_attn_up.data,          GGMLType::Q6_K,   HC_LOW_RANK, 256, 64);
        test_batch_gemm("Stage 3 Batch IQ4_XS [T=64]",  b0.ffn_gate_exps.data,       GGMLType::IQ4_XS, D_MODEL,     256, 64);

        // 1b. XMX prefill GEMM against the exact reference and the dp4a kernel,
        // with token and row counts that leave partial work-group tiles.
        auto test_xmx_gemm = [&](const char * label, const uint8_t * w_src, GGMLType wt, int32_t n_in, int32_t n_out, int32_t n_tok) {
            const size_t row_bytes = gpu::gpu_dense_row_bytes(wt, n_in);
            const size_t gpu_bytes = row_bytes * static_cast<size_t>(n_out);
            std::vector<uint8_t> packed;
            const uint8_t * up_ptr = w_src;
            if (wt == GGMLType::Q8_0) {
                packed.resize(gpu_bytes);
                gpu::pack_q8_0_padded(w_src, packed.data(), (static_cast<size_t>(n_in) / 32) * n_out);
                up_ptr = packed.data();
            } else if (wt == GGMLType::Q6_K) {
                packed.resize(gpu_bytes);
                gpu::pack_q6_k_padded(w_src, packed.data(), (static_cast<size_t>(n_in) / 256) * n_out);
                up_ptr = packed.data();
            }
            std::vector<float> hx(static_cast<size_t>(n_tok) * n_in);
            fill_pattern(hx, 7001u + static_cast<uint32_t>(wt), 0.25f);
            std::vector<float> y_ref(static_cast<size_t>(n_tok) * n_out);
            cpu_matmul_exact_f32(w_src, wt, n_in, n_out, hx.data(), y_ref.data(), n_tok);

            uint8_t * d_w = sycl::malloc_device<uint8_t>(gpu_bytes, q);
            float *   d_x = sycl::malloc_device<float>(hx.size(), q);
            gpu::BlockQ8_1 * d_xq = sycl::malloc_device<gpu::BlockQ8_1>(static_cast<size_t>(n_tok) * (n_in / 32), q);
            float *   d_y  = sycl::malloc_device<float>(y_ref.size(), q);
            float *   d_y4 = sycl::malloc_device<float>(y_ref.size(), q);
            q.memcpy(d_w, up_ptr, gpu_bytes);
            q.memcpy(d_x, hx.data(), hx.size() * sizeof(float));
            q.memset(d_y, 0xFF, y_ref.size() * sizeof(float));
            gpu::launch_quantize_q8_1_batch(q, d_x, n_in, d_xq, n_in, n_tok);
            switch (wt) {
#define XMX_CASE(T) case GGMLType::T: \
                    gpu::launch_matmul_q8_1_xmx<GGMLType::T>(q, d_w, row_bytes, n_in, n_out, d_xq, d_y, n_out, n_tok); \
                    gpu::launch_matmul_q8_1_tiled<GGMLType::T, 8>(q, d_w, row_bytes, n_in, n_out, d_xq, d_y4, n_out, n_tok); break;
                XMX_CASE(Q8_0) XMX_CASE(Q4_K) XMX_CASE(Q5_K) XMX_CASE(Q6_K) XMX_CASE(IQ4_XS)
#undef XMX_CASE
                default: break;
            }
            std::vector<float> y_got(y_ref.size()), y_dp4a(y_ref.size());
            q.memcpy(y_got.data(), d_y, y_got.size() * sizeof(float));
            q.memcpy(y_dp4a.data(), d_y4, y_dp4a.size() * sizeof(float)).wait_and_throw();
            char name[96];
            std::snprintf(name, sizeof(name), "%s vs exact", label);
            all_ok &= check_pass(name, compare_f32(y_ref.data(), y_got.data(), y_got.size()), 0.999, 0.05);
            std::snprintf(name, sizeof(name), "%s vs dp4a", label);
            all_ok &= check_pass(name, compare_f32(y_dp4a.data(), y_got.data(), y_got.size()), 0.99999, 0.05);
            sycl::free(d_w, q); sycl::free(d_x, q); sycl::free(d_xq, q); sycl::free(d_y, q); sycl::free(d_y4, q);
        };
        test_xmx_gemm("Stage 3 XMX Q8_0   [T=133,R=260]", b0.ssm_out.data,       GGMLType::Q8_0,   SSM_VAL_DIM, 260, 133);
        test_xmx_gemm("Stage 3 XMX Q4_K   [T=133,R=260]", b0.ffn_down_exps.data, GGMLType::Q4_K,   D_FF_EXP,    260, 133);
        test_xmx_gemm("Stage 3 XMX Q5_K   [T=133,R=260]", b0.attn_qkv_gate.data, GGMLType::Q5_K,   D_MODEL,     260, 133);
        test_xmx_gemm("Stage 3 XMX Q6_K   [T=133,R=260]", b0.hc_attn_up.data,    GGMLType::Q6_K,   HC_LOW_RANK, 260, 133);
        test_xmx_gemm("Stage 3 XMX IQ4_XS [T=133,R=260]", b0.ffn_gate_exps.data, GGMLType::IQ4_XS, D_MODEL,     260, 133);

        // Cover the short M dimension and the partially populated final router tile.
        auto test_float_xmx = [&]<GGMLType Type>(const char * name) {
            constexpr int rows = 65, k = 128, cols = N_EXPERTS + 1;
            std::vector<float> x(rows * k), w(cols * k), ref(rows * cols), got(rows * cols);
            fill_pattern(x, 201);
            fill_pattern(w, 202);
            std::vector<uint16_t> bf16(w.size());
            for (size_t i = 0; i < w.size(); ++i)
                bf16[i] = static_cast<uint16_t>(sycl::bit_cast<uint32_t>(w[i]) >> 16);
            const size_t bytes = gpu::gpu_dense_row_bytes(Type, k) * cols;
            auto * dw = sycl::malloc_device<uint8_t>(bytes, q);
            auto * dx = sycl::malloc_device<float>(x.size(), q);
            auto * dy = sycl::malloc_device<float>(ref.size(), q);
            if constexpr (Type == GGMLType::BF16) q.memcpy(dw, bf16.data(), bytes);
            else q.memcpy(dw, w.data(), bytes);
            q.memcpy(dx, x.data(), x.size() * sizeof(float));
            gpu::launch_matmul(q, Type, dw, k, cols, dx, k, dy, cols, rows);
            q.memcpy(ref.data(), dy, ref.size() * sizeof(float));
            q.memset(dy, 0xff, ref.size() * sizeof(float));
            gpu::launch_matmul_f32_xmx<Type>(q, dw, k, cols, dx, dy, cols, rows);
            q.memcpy(got.data(), dy, got.size() * sizeof(float)).wait_and_throw();
            all_ok &= check_pass(name, compare_f32(ref.data(), got.data(), got.size()), 0.99999, 1e-3);
            sycl::free(dw, q); sycl::free(dx, q); sycl::free(dy, q);
        };
        test_float_xmx.template operator()<GGMLType::BF16>("Stage 3 XMX BF16 [T=65,R=257]");
        test_float_xmx.template operator()<GGMLType::F32>("Stage 3 XMX F32 [T=65,R=257]");

        // 2. Zero-spill DeltaNet Prefill (T=64) vs sequential per-token ref
        {
            constexpr int32_t NT = 64;
            std::vector<float> h_cout(NT * SSM_CONV_DIM), h_qkvz(NT * SSM_QKV_GATE_ROWS), h_ba(NT * 2 * SSM_DT_RANK);
            std::vector<float> h_ssm(SSM_DT_RANK * SSM_D_STATE * SSM_D_STATE);
            fill_pattern(h_cout, 3001u, 0.25f);
            fill_pattern(h_qkvz, 3002u, 0.25f);
            fill_pattern(h_ba,   3003u, 0.25f);
            fill_pattern(h_ssm,  3004u, 0.05f);

            float * d_cout = sycl::malloc_device<float>(h_cout.size(), q);
            float * d_qkvz = sycl::malloc_device<float>(h_qkvz.size(), q);
            float * d_ba   = sycl::malloc_device<float>(h_ba.size(), q);
            float * d_dtb  = sycl::malloc_device<float>(SSM_DT_RANK, q);
            float * d_ssa  = sycl::malloc_device<float>(SSM_DT_RANK, q);
            float * d_ssn  = sycl::malloc_device<float>(SSM_D_STATE, q);
            float * d_sr   = sycl::malloc_device<float>(h_ssm.size(), q);
            float * d_sp   = sycl::malloc_device<float>(h_ssm.size(), q);
            float * d_or   = sycl::malloc_device<float>(NT * SSM_VAL_DIM, q);
            float * d_op   = sycl::malloc_device<float>(NT * SSM_VAL_DIM, q);
            gpu::BlockQ8_1 * d_oq8 = sycl::malloc_device<gpu::BlockQ8_1>(NT * (SSM_VAL_DIM / 32), q);

            q.memcpy(d_cout, h_cout.data(), h_cout.size() * sizeof(float));
            q.memcpy(d_qkvz, h_qkvz.data(), h_qkvz.size() * sizeof(float));
            q.memcpy(d_ba,   h_ba.data(),   h_ba.size() * sizeof(float));
            q.memcpy(d_dtb,  b0.ssm_dt_bias.data, SSM_DT_RANK * sizeof(float));
            q.memcpy(d_ssa,  b0.ssm_a.data,       SSM_DT_RANK * sizeof(float));
            q.memcpy(d_ssn,  b0.ssm_norm.data,    SSM_D_STATE * sizeof(float));
            q.memcpy(d_sr,   h_ssm.data(), h_ssm.size() * sizeof(float));
            q.memcpy(d_sp,   h_ssm.data(), h_ssm.size() * sizeof(float));

            for (int32_t t = 0; t < NT; ++t) {
                gpu::launch_deltanet_recurrent_fused(
                    q, d_cout + t * SSM_CONV_DIM, d_qkvz + t * SSM_QKV_GATE_ROWS,
                    d_ba + t * 2 * SSM_DT_RANK, d_dtb, d_ssa, d_ssn,
                    d_sr, d_or + t * SSM_VAL_DIM, 1, nullptr);
            }
            gpu::launch_deltanet_recurrent_fused(
                q, d_cout, d_qkvz, d_ba, d_dtb, d_ssa, d_ssn, d_sp, d_op, NT, d_oq8);

            std::vector<float> ref_o(NT * SSM_VAL_DIM), got_o(NT * SSM_VAL_DIM), ref_s(h_ssm.size()), got_s(h_ssm.size());
            q.memcpy(ref_o.data(), d_or, ref_o.size() * sizeof(float));
            q.memcpy(got_o.data(), d_op, got_o.size() * sizeof(float));
            q.memcpy(ref_s.data(), d_sr, ref_s.size() * sizeof(float));
            q.memcpy(got_s.data(), d_sp, got_s.size() * sizeof(float));
            q.wait_and_throw();
            all_ok &= check_pass("Stage 3 DeltaNet Prefill [T=64] out",   compare_f32(ref_o.data(), got_o.data(), ref_o.size()), 0.99999);
            all_ok &= check_pass("Stage 3 DeltaNet Prefill [T=64] state", compare_f32(ref_s.data(), got_s.data(), ref_s.size()), 0.99999);
            sycl::free(d_cout, q); sycl::free(d_qkvz, q); sycl::free(d_ba, q);
            sycl::free(d_dtb, q); sycl::free(d_ssa, q); sycl::free(d_ssn, q);
            sycl::free(d_sr, q); sycl::free(d_sp, q); sycl::free(d_or, q); sycl::free(d_op, q); sycl::free(d_oq8, q);
        }

        // 3. GPU Dense GQA Prefill (T=64, start_pos=128) vs CPU qsa_sparse_gqa_cpu
        {
            constexpr int32_t SPOS = 128;
            constexpr int32_t NT   = 64;
            constexpr int32_t TOT  = SPOS + NT;
            QsaLayerState qst;
            qst.init(TOT + 16);
            std::vector<float> h_q(NT * N_Q_HEADS * HEAD_DIM), h_g(NT * N_Q_HEADS * HEAD_DIM);
            std::vector<float> h_kf_f32(TOT * N_KV_HEADS * HEAD_DIM), h_vf_f32(TOT * N_KV_HEADS * HEAD_DIM);
            fill_pattern(h_q, 4001u, 0.5f);
            fill_pattern(h_g, 4002u, 0.5f);
            fill_pattern(h_kf_f32, 4003u, 0.5f);
            fill_pattern(h_vf_f32, 4004u, 0.5f);

            std::vector<uint16_t> h_k16(TOT * N_KV_HEADS * HEAD_DIM), h_v16(TOT * N_KV_HEADS * HEAD_DIM);
            for (size_t i = 0; i < h_k16.size(); ++i) {
                h_k16[i] = fp32_to_fp16(h_kf_f32[i]);
                h_v16[i] = fp32_to_fp16(h_vf_f32[i]);
            }
            for (int32_t p = 0; p < TOT; ++p) {
                std::memcpy(qst.ensure_k_slot(p), h_k16.data() + static_cast<size_t>(p) * N_KV_HEADS * HEAD_DIM, N_KV_HEADS * HEAD_DIM * sizeof(uint16_t));
                std::memcpy(qst.ensure_v_slot(p), h_v16.data() + static_cast<size_t>(p) * N_KV_HEADS * HEAD_DIM, N_KV_HEADS * HEAD_DIM * sizeof(uint16_t));
            }
            std::vector<float> ref_kqv(NT * N_Q_HEADS * HEAD_DIM);
            qsa_sparse_gqa_prefill_cpu(qst, SPOS, NT, h_q.data(), h_g.data(), nullptr, 0, ref_kqv.data());

            float * d_q = sycl::malloc_device<float>(h_q.size(), q);
            float * d_g = sycl::malloc_device<float>(h_g.size(), q);
            uint16_t * d_k = sycl::malloc_device<uint16_t>(h_k16.size(), q);
            uint16_t * d_v = sycl::malloc_device<uint16_t>(h_v16.size(), q);
            float * d_o    = sycl::malloc_device<float>(ref_kqv.size(), q);
            gpu::BlockQ8_1 * d_oq8 = sycl::malloc_device<gpu::BlockQ8_1>(NT * (N_Q_HEADS * HEAD_DIM / 32), q);
            q.memcpy(d_q, h_q.data(), h_q.size() * sizeof(float));
            q.memcpy(d_g, h_g.data(), h_g.size() * sizeof(float));
            q.memcpy(d_k, h_k16.data(), h_k16.size() * sizeof(uint16_t));
            q.memcpy(d_v, h_v16.data(), h_v16.size() * sizeof(uint16_t));
            gpu::launch_qsa_dense_gqa_prefill(q, d_q, d_g, d_k, d_v, d_o, d_oq8, SPOS, NT);
            std::vector<float> got_kqv(ref_kqv.size());
            q.memcpy(got_kqv.data(), d_o, got_kqv.size() * sizeof(float)).wait_and_throw();
            all_ok &= check_pass("Stage 3 QSA Dense GQA Prefill [T=64]", compare_f32(ref_kqv.data(), got_kqv.data(), ref_kqv.size()), 0.99999);
            sycl::free(d_q, q); sycl::free(d_g, q); sycl::free(d_k, q); sycl::free(d_v, q); sycl::free(d_o, q); sycl::free(d_oq8, q);
        }

        // 4. Batched MoE with partial tiles and a bucket spanning multiple XMX tiles.
        {
            constexpr int32_t NT = 128;
            constexpr int32_t MAX_BUCKET = 77;
            const int32_t exps[4] = {3, 17, 64, 199};
            const int32_t ms[4]   = {1, 8, 33, MAX_BUCKET};
            std::vector<int32_t> h_toks, h_slots;
            std::vector<gpu::PrefillBucketTile> h_tiles;
            std::vector<float> hx(NT * D_MODEL);
            fill_pattern(hx, 5001u, 0.2f);

            uint8_t * d_ep = sycl::malloc_device<uint8_t>(4 * EXP_TOTAL_BYTES, q);
            for (int e = 0; e < 4; ++e) {
                uint8_t * ep = d_ep + e * EXP_TOTAL_BYTES;
                q.memcpy(ep, b0.ffn_gate_exps.expert_ptr(exps[e], EXP_GATE_BYTES), EXP_GATE_BYTES);
                q.memcpy(ep + EXP_GATE_BYTES, b0.ffn_up_exps.expert_ptr(exps[e], EXP_UP_BYTES), EXP_UP_BYTES);
                q.memcpy(ep + EXP_GATE_BYTES + EXP_UP_BYTES, b0.ffn_down_exps.expert_ptr(exps[e], EXP_DOWN_BYTES), EXP_DOWN_BYTES);
                const int32_t base_off = static_cast<int32_t>(h_toks.size());
                for (int i = 0; i < ms[e]; ++i) {
                    h_toks.push_back((e * 7 + i * 3) % NT);
                    h_slots.push_back(i % N_EXPERTS_USED);
                }
                for (int32_t c0 = 0; c0 < ms[e]; c0 += gpu::MOE_PREFILL_TM) {
                    h_tiles.push_back({ep, base_off + c0, std::min<int32_t>(gpu::MOE_PREFILL_TM, ms[e] - c0)});
                }
            }
            const int32_t tot_rows = static_cast<int32_t>(h_toks.size());

            float * d_x = sycl::malloc_device<float>(hx.size(), q);
            gpu::BlockQ8_1 * d_xq = sycl::malloc_device<gpu::BlockQ8_1>(NT * (D_MODEL / 32), q);
            int32_t * d_tl = sycl::malloc_device<int32_t>(tot_rows, q);
            int32_t * d_sl = sycl::malloc_device<int32_t>(tot_rows, q);
            gpu::PrefillBucketTile * d_tiles = sycl::malloc_device<gpu::PrefillBucketTile>(h_tiles.size(), q);
            gpu::BlockQ8_1 * d_hidq = sycl::malloc_device<gpu::BlockQ8_1>(tot_rows * (D_FF_EXP / 32), q);
            float * d_texp_ref = sycl::malloc_device<float>(NT * N_EXPERTS_USED * D_MODEL, q);
            float * d_texp_bat = sycl::malloc_device<float>(NT * N_EXPERTS_USED * D_MODEL, q);
            float * d_xg = sycl::malloc_device<float>(MAX_BUCKET * D_MODEL, q);
            float * d_gg = sycl::malloc_device<float>(MAX_BUCKET * D_FF_EXP, q);
            float * d_ug = sycl::malloc_device<float>(MAX_BUCKET * D_FF_EXP, q);
            float * d_yg = sycl::malloc_device<float>(MAX_BUCKET * D_MODEL, q);

            q.memcpy(d_x, hx.data(), hx.size() * sizeof(float));
            q.memcpy(d_tl, h_toks.data(), tot_rows * sizeof(int32_t));
            q.memcpy(d_sl, h_slots.data(), tot_rows * sizeof(int32_t));
            q.memcpy(d_tiles, h_tiles.data(), h_tiles.size() * sizeof(gpu::PrefillBucketTile));
            q.memset(d_texp_ref, 0, NT * N_EXPERTS_USED * D_MODEL * sizeof(float));
            q.memset(d_texp_bat, 0, NT * N_EXPERTS_USED * D_MODEL * sizeof(float));
            gpu::launch_quantize_q8_1_batch(q, d_x, D_MODEL, d_xq, D_MODEL, NT);

            int32_t off = 0;
            for (int e = 0; e < 4; ++e) {
                uint8_t * ep = d_ep + e * EXP_TOTAL_BYTES;
                const int32_t m = ms[e];
                gpu::launch_gather_rows_f32(q, d_x, d_tl + off, d_xg, m);
                gpu::launch_matmul(q, GGMLType::IQ4_XS, ep, D_MODEL, D_FF_EXP, d_xg, D_MODEL, d_gg, D_FF_EXP, m);
                gpu::launch_matmul(q, GGMLType::IQ4_XS, ep + EXP_GATE_BYTES, D_MODEL, D_FF_EXP, d_xg, D_MODEL, d_ug, D_FF_EXP, m);
                gpu::launch_swiglu(q, d_gg, d_ug, m * D_FF_EXP);
                gpu::launch_matmul(q, GGMLType::Q4_K, ep + EXP_GATE_BYTES + EXP_UP_BYTES, D_FF_EXP, D_MODEL, d_gg, D_FF_EXP, d_yg, D_MODEL, m);
                gpu::launch_scatter_tok_exp_f32(q, d_yg, d_tl + off, d_sl + off, d_texp_ref, m);
                off += m;
            }
            gpu::launch_moe_batch_gate_up_swiglu_q8(q, d_tiles, static_cast<int32_t>(h_tiles.size()), d_tl, d_xq, d_hidq);
            gpu::launch_moe_batch_down_scatter_q8(q, d_tiles, static_cast<int32_t>(h_tiles.size()), d_tl, d_sl, d_hidq, d_texp_bat);

            std::vector<float> r_te(NT * N_EXPERTS_USED * D_MODEL), b_te(NT * N_EXPERTS_USED * D_MODEL);
            q.memcpy(r_te.data(), d_texp_ref, r_te.size() * sizeof(float));
            q.memcpy(b_te.data(), d_texp_bat, b_te.size() * sizeof(float));
            q.wait_and_throw();
            all_ok &= check_pass("Stage 3 MoE Batch DP4A [4 exps]", compare_f32(r_te.data(), b_te.data(), r_te.size()), 0.999, 0.05);

            // Prefill kernels with one work-item per row, tiles of up to 8 tokens (partial tiles included).
            {
                std::vector<gpu::PrefillBucketTile> t8;
                int32_t o8 = 0;
                for (int e = 0; e < 4; ++e) {
                    for (int32_t c0 = 0; c0 < ms[e]; c0 += 8)
                        t8.push_back({d_ep + e * EXP_TOTAL_BYTES, o8 + c0, std::min<int32_t>(8, ms[e] - c0)});
                    o8 += ms[e];
                }
                gpu::PrefillBucketTile * d_t8 = sycl::malloc_device<gpu::PrefillBucketTile>(t8.size(), q);
                float * d_texp_pf = sycl::malloc_device<float>(NT * N_EXPERTS_USED * D_MODEL, q);
                q.memcpy(d_t8, t8.data(), t8.size() * sizeof(gpu::PrefillBucketTile));
                q.memset(d_texp_pf, 0, NT * N_EXPERTS_USED * D_MODEL * sizeof(float));
                q.memset(d_hidq, 0, tot_rows * (D_FF_EXP / 32) * sizeof(gpu::BlockQ8_1));
                gpu::launch_moe_pf_gate_up<8>(q, d_t8, static_cast<int32_t>(t8.size()), d_tl, d_xq, d_hidq);
                gpu::launch_moe_pf_down<8>(q, d_t8, static_cast<int32_t>(t8.size()), d_tl, d_sl, d_hidq, d_texp_pf);
                std::vector<float> p_te(NT * N_EXPERTS_USED * D_MODEL);
                q.memcpy(p_te.data(), d_texp_pf, p_te.size() * sizeof(float)).wait_and_throw();
                all_ok &= check_pass("Stage 3 MoE prefill row kernels [4 exps]", compare_f32(r_te.data(), p_te.data(), r_te.size()), 0.999, 0.05);
                all_ok &= check_pass("Stage 3 MoE prefill row vs batch DP4A", compare_f32(b_te.data(), p_te.data(), b_te.size()), 0.999999, 1e-3);

                std::vector<gpu::PrefillBucketTile> xmx_tiles;
                gpu::MoeXmxPrepGroup prep;
                int32_t xmx_offset = 0;
                for (int e = 0; e < 4; ++e) {
                    const auto * ep = d_ep + e * EXP_TOTAL_BYTES;
                    for (int32_t t = 0; t < ms[e]; t += gpu::MOE_XMX_TOKENS) {
                        xmx_tiles.push_back({ep, xmx_offset + t,
                                             std::min(gpu::MOE_XMX_TOKENS, ms[e] - t)});
                    }
                    xmx_offset += ms[e];
                    prep.weights[e] = ep;
                    prep.tile_ends[e] = static_cast<int32_t>(xmx_tiles.size());
                    ++prep.count;
                }
                auto * d_xmx_tiles = sycl::malloc_device<gpu::PrefillBucketTile>(xmx_tiles.size(), q);
                q.memcpy(d_xmx_tiles, xmx_tiles.data(), xmx_tiles.size() * sizeof(gpu::PrefillBucketTile));
                q.memset(d_texp_pf, 0, p_te.size() * sizeof(float));
                q.memset(d_hidq, 0, tot_rows * (D_FF_EXP / 32) * sizeof(gpu::BlockQ8_1));
                gpu::launch_moe_gate_up_xmx(q, d_xmx_tiles, xmx_tiles.size(), d_tl, d_xq, d_hidq);
                gpu::launch_moe_pf_down<16, gpu::MOE_XMX_TOKENS>(
                    q, d_xmx_tiles, xmx_tiles.size(), d_tl, d_sl, d_hidq, d_texp_pf);
                std::vector<float> xmx_te(p_te.size());
                q.memcpy(xmx_te.data(), d_texp_pf, xmx_te.size() * sizeof(float)).wait_and_throw();
                all_ok &= check_pass("Stage 3 MoE XMX vs DP4A", compare_f32(p_te.data(), xmx_te.data(), p_te.size()),
                                     0.9999, 1e-3);

                std::vector<gpu::BlockQ8_1> reference_hidden(tot_rows * (D_FF_EXP / 32));
                std::vector<gpu::BlockQ8_1> packed_hidden(reference_hidden.size());
                const size_t hidden_bytes = reference_hidden.size() * sizeof(gpu::BlockQ8_1);
                auto * packed_a = sycl::malloc_device<sycl::half>(xmx_tiles.size() * gpu::MOE_XMX_A_HALVES, q);
                auto * packed_b = sycl::malloc_device<sycl::half>(prep.count * gpu::MOE_XMX_B_HALVES, q);
                q.memcpy(reference_hidden.data(), d_hidq, hidden_bytes);
                q.memset(d_hidq, 0, hidden_bytes);
                gpu::launch_moe_xmx_pack_a(q, d_xmx_tiles, xmx_tiles.size(), d_tl, d_xq, packed_a);
                gpu::launch_moe_xmx_pack_b(q, prep, packed_b);
                gpu::launch_moe_gate_up_xmx<true>(q, d_xmx_tiles, xmx_tiles.size(), d_tl, d_xq, d_hidq,
                                                 packed_a, packed_b, prep);
                q.memcpy(packed_hidden.data(), d_hidq, hidden_bytes).wait_and_throw();
                const bool packed_exact = std::memcmp(reference_hidden.data(), packed_hidden.data(), hidden_bytes) == 0;
                std::printf("  [%s] Stage 3 MoE packed XMX vs fused XMX (bit-exact)\n", packed_exact ? "PASS" : "FAIL");
                all_ok &= packed_exact;
                auto test_i8 = [&]<int TM>(const char * label) {
                    std::vector<gpu::PrefillBucketTile> tiles;
                    int32_t offset = 0;
                    constexpr int width = 32 * TM;
                    for (int e = 0; e < 4; ++e) {
                        for (int t = 0; t < ms[e]; t += width) {
                            tiles.push_back({d_ep + e * EXP_TOTAL_BYTES, offset + t, std::min(width, ms[e] - t)});
                        }
                        offset += ms[e];
                    }
                    auto * dt = sycl::malloc_device<gpu::PrefillBucketTile>(tiles.size(), q);
                    q.memcpy(dt, tiles.data(), tiles.size() * sizeof(gpu::PrefillBucketTile));
                    q.memset(d_hidq, 0, hidden_bytes);
                    q.memset(d_texp_pf, 0, p_te.size() * sizeof(float));
                    gpu::launch_moe_pf_gate_up_xmx_i8<TM>(q, dt, tiles.size(), d_tl, d_xq, d_hidq);
                    gpu::launch_moe_pf_down_xmx_i8<TM>(q, dt, tiles.size(), d_tl, d_sl, d_hidq, d_texp_pf);
                    q.memcpy(xmx_te.data(), d_texp_pf, p_te.size() * sizeof(float)).wait_and_throw();
                    all_ok &= check_pass(label, compare_f32(p_te.data(), xmx_te.data(), p_te.size()), 0.9999, 1e-3);
                    sycl::free(dt, q);
                };
                test_i8.template operator()<1>("Stage 3 MoE INT8 XMX 32 vs DP4A");
                test_i8.template operator()<2>("Stage 3 MoE INT8 XMX 64 vs DP4A");
                sycl::free(packed_a, q); sycl::free(packed_b, q);
                sycl::free(d_xmx_tiles, q);
                sycl::free(d_t8, q); sycl::free(d_texp_pf, q);
            }

            sycl::free(d_ep, q); sycl::free(d_x, q); sycl::free(d_xq, q); sycl::free(d_tl, q); sycl::free(d_sl, q);
            sycl::free(d_tiles, q); sycl::free(d_hidq, q); sycl::free(d_texp_ref, q); sycl::free(d_texp_bat, q);
            sycl::free(d_xg, q); sycl::free(d_gg, q); sycl::free(d_ug, q); sycl::free(d_yg, q);
        }
    }

    std::printf("\nOVERALL GPU KERNEL SUITE: %s\n", all_ok ? "ALL PASSED" : "FAILED");

    if (do_bench && all_ok) {
        using Clock = std::chrono::steady_clock;
        std::printf("\n=== 5. Kernel Bandwidth Benchmark (n_tokens=1, 50 iters) ===\n");
        auto bench_gemv = [&](const char * label, const uint8_t * w_src, GGMLType wt,
                              int32_t n_in, int32_t n_out, size_t raw_nbytes, int32_t repeat_calls) {
            const size_t gpu_bytes = gpu::gpu_dense_row_bytes(wt, n_in) * static_cast<size_t>(n_out);
            std::vector<uint8_t> packed_tmp;
            const uint8_t * up_ptr = w_src;
            if (wt == GGMLType::Q8_0) {
                packed_tmp.resize(gpu_bytes);
                gpu::pack_q8_0_padded(w_src, packed_tmp.data(), (static_cast<size_t>(n_in) / 32) * n_out);
                up_ptr = packed_tmp.data();
            } else if (wt == GGMLType::Q6_K) {
                packed_tmp.resize(gpu_bytes);
                gpu::pack_q6_k_padded(w_src, packed_tmp.data(), (static_cast<size_t>(n_in) / 256) * n_out);
                up_ptr = packed_tmp.data();
            }
            uint8_t * d_w = sycl::malloc_device<uint8_t>(gpu_bytes, q);
            float * d_x   = sycl::malloc_device<float>(n_in, q);
            float * d_y   = sycl::malloc_device<float>(n_out, q);
            size_t done = 0;
            while (done < gpu_bytes) {
                const size_t ck = std::min<size_t>(32ULL << 20, gpu_bytes - done);
                q.memcpy(d_w + done, up_ptr + done, ck).wait_and_throw();
                done += ck;
            }
            std::vector<float> hx(n_in, 0.01f);
            q.memcpy(d_x, hx.data(), hx.size() * sizeof(float)).wait_and_throw();
            for (int i = 0; i < 10; ++i) {
                for (int r = 0; r < repeat_calls; ++r) {
                    gpu::launch_matmul(q, wt, d_w, n_in, n_out, d_x, n_in, d_y, n_out, 1);
                }
            }
            q.wait_and_throw();
            constexpr int ITERS = 50;
            const auto t0 = Clock::now();
            for (int i = 0; i < ITERS; ++i) {
                for (int r = 0; r < repeat_calls; ++r) {
                    gpu::launch_matmul(q, wt, d_w, n_in, n_out, d_x, n_in, d_y, n_out, 1);
                }
            }
            q.wait_and_throw();
            const double avg_s = std::chrono::duration<double>(Clock::now() - t0).count() / ITERS;
            const double total_bytes = static_cast<double>(raw_nbytes) * repeat_calls;
            std::printf("  %-40s : %7.2f us   eff_bw=%7.2f GB/s\n",
                        label, avg_s * 1e6, (total_bytes / 1e9) / avg_s);
            sycl::free(d_w, q); sycl::free(d_x, q); sycl::free(d_y, q);
        };

        bench_gemv("Q5_K   qkv_gate (2048->12288)",       b0.attn_qkv_gate.data,       GGMLType::Q5_K,   D_MODEL,          SSM_QKV_GATE_ROWS, static_cast<size_t>(b0.attn_qkv_gate.nbytes), 1);
        bench_gemv("Q8_0   ssm_out (4096->2048)",          b0.ssm_out.data,             GGMLType::Q8_0,   SSM_VAL_DIM,      D_MODEL,           static_cast<size_t>(b0.ssm_out.nbytes), 1);
        bench_gemv("Q8_0   hc_down_inject (8192->260)",    b0.hc_attn_down_inject.data, GGMLType::Q8_0,   HC_DIM,           HC_DOWN_INJ_ROWS,  static_cast<size_t>(b0.hc_attn_down_inject.nbytes), 1);
        bench_gemv("Q6_K   hc_up (256->8192)",             b0.hc_attn_up.data,          GGMLType::Q6_K,   HC_LOW_RANK,      HC_DIM,            static_cast<size_t>(b0.hc_attn_up.nbytes), 1);
        bench_gemv("Q6_K   lm_head (2048->248320)",        weights.output.data,         GGMLType::Q6_K,   D_MODEL,          VOCAB_SIZE,        static_cast<size_t>(weights.output.nbytes), 1);
        bench_gemv("IQ4_XS exp gate+up 1x (2048->512)",    b0.ffn_gate_exps.data,       GGMLType::IQ4_XS, D_MODEL,          D_FF_EXP,          EXP_GATE_BYTES, 1);

        auto bench_gemv_dp4a = [&](const char * label, const uint8_t * w_src, GGMLType wt,
                                   int32_t n_in, int32_t n_out, size_t raw_nbytes) {
            const size_t gpu_bytes = gpu::gpu_dense_row_bytes(wt, n_in) * static_cast<size_t>(n_out);
            std::vector<uint8_t> packed_tmp;
            const uint8_t * up_ptr = w_src;
            if (wt == GGMLType::Q8_0) {
                packed_tmp.resize(gpu_bytes);
                gpu::pack_q8_0_padded(w_src, packed_tmp.data(), (static_cast<size_t>(n_in) / 32) * n_out);
                up_ptr = packed_tmp.data();
            } else if (wt == GGMLType::Q6_K) {
                packed_tmp.resize(gpu_bytes);
                gpu::pack_q6_k_padded(w_src, packed_tmp.data(), (static_cast<size_t>(n_in) / 256) * n_out);
                up_ptr = packed_tmp.data();
            }
            uint8_t * d_w = sycl::malloc_device<uint8_t>(gpu_bytes, q);
            gpu::BlockQ8_1 * d_xq = sycl::malloc_device<gpu::BlockQ8_1>(n_in / 32, q);
            float * d_y   = sycl::malloc_device<float>(n_out, q);
            size_t done = 0;
            while (done < gpu_bytes) {
                const size_t ck = std::min<size_t>(32ULL << 20, gpu_bytes - done);
                q.memcpy(d_w + done, up_ptr + done, ck).wait_and_throw();
                done += ck;
            }
            q.memset(d_xq, 0, (n_in / 32) * sizeof(gpu::BlockQ8_1)).wait_and_throw();
            auto run_one = [&]() {
                switch (wt) {
                    case GGMLType::Q8_0:   gpu::launch_matmul_q8_1_t1<GGMLType::Q8_0>  (q, d_w, n_in, n_out, d_xq, d_y); break;
                    case GGMLType::Q4_K:   gpu::launch_matmul_q8_1_t1<GGMLType::Q4_K>  (q, d_w, n_in, n_out, d_xq, d_y); break;
                    case GGMLType::Q5_K:   gpu::launch_matmul_q8_1_t1<GGMLType::Q5_K>  (q, d_w, n_in, n_out, d_xq, d_y); break;
                    case GGMLType::Q6_K:   gpu::launch_matmul_q8_1_t1<GGMLType::Q6_K>  (q, d_w, n_in, n_out, d_xq, d_y); break;
                    case GGMLType::IQ4_XS: gpu::launch_matmul_q8_1_t1<GGMLType::IQ4_XS>(q, d_w, n_in, n_out, d_xq, d_y); break;
                    default: break;
                }
            };
            for (int i = 0; i < 10; ++i) run_one();
            q.wait_and_throw();
            constexpr int ITERS = 50;
            const auto t0 = Clock::now();
            for (int i = 0; i < ITERS; ++i) run_one();
            q.wait_and_throw();
            const double avg_s = std::chrono::duration<double>(Clock::now() - t0).count() / ITERS;
            std::printf("  %-40s : %7.2f us   eff_bw=%7.2f GB/s\n",
                        label, avg_s * 1e6, (static_cast<double>(raw_nbytes) / 1e9) / avg_s);
            sycl::free(d_w, q); sycl::free(d_xq, q); sycl::free(d_y, q);
        };

        bench_gemv_dp4a("DP4A Q5_K   qkv_gate (2048->12288)",     b0.attn_qkv_gate.data,       GGMLType::Q5_K,   D_MODEL,          SSM_QKV_GATE_ROWS, static_cast<size_t>(b0.attn_qkv_gate.nbytes));
        bench_gemv_dp4a("DP4A Q8_0   ssm_out (4096->2048)",        b0.ssm_out.data,             GGMLType::Q8_0,   SSM_VAL_DIM,      D_MODEL,           static_cast<size_t>(b0.ssm_out.nbytes));
        bench_gemv_dp4a("DP4A Q8_0   hc_down_inject (8192->260)",  b0.hc_attn_down_inject.data, GGMLType::Q8_0,   HC_DIM,           HC_DOWN_INJ_ROWS,  static_cast<size_t>(b0.hc_attn_down_inject.nbytes));
        bench_gemv_dp4a("DP4A Q6_K   hc_up (256->8192)",           b0.hc_attn_up.data,          GGMLType::Q6_K,   HC_LOW_RANK,      HC_DIM,            static_cast<size_t>(b0.hc_attn_up.nbytes));
        bench_gemv_dp4a("DP4A Q6_K   lm_head (2048->248320)",      weights.output.data,         GGMLType::Q6_K,   D_MODEL,          VOCAB_SIZE,        static_cast<size_t>(weights.output.nbytes));
        bench_gemv_dp4a("DP4A IQ4_XS exp gate 1x (2048->512)",     b0.ffn_gate_exps.data,       GGMLType::IQ4_XS, D_MODEL,          D_FF_EXP,          EXP_GATE_BYTES);
        bench_gemv_dp4a("DP4A Q4_K   exp down 1x (512->2048)",     b0.ffn_down_exps.data,       GGMLType::Q4_K,   D_FF_EXP,         D_MODEL,           EXP_DOWN_BYTES);

        // 4-expert & 7-expert MoE Hit bench
        const int32_t ids7[7] = {3, 17, 64, 199, 12, 88, 155};
        const float ws7[7]    = {0.30f, 0.20f, 0.15f, 0.12f, 0.10f, 0.08f, 0.05f};
        uint8_t * d_exp_pool = sycl::malloc_device<uint8_t>(7 * EXP_TOTAL_BYTES, q);
        float * d_x   = sycl::malloc_device<float>(D_MODEL, q);
        float * d_hid = sycl::malloc_device<float>(7 * D_FF_EXP, q);
        float * d_out = sycl::malloc_device<float>(D_MODEL, q);
        gpu::HitExpertBatch batch{};
        batch.count = 4;
        for (int k = 0; k < 7; ++k) {
            uint8_t * slot = d_exp_pool + k * EXP_TOTAL_BYTES;
            q.memcpy(slot, b0.ffn_gate_exps.expert_ptr(ids7[k], EXP_GATE_BYTES), EXP_GATE_BYTES);
            q.memcpy(slot + EXP_GATE_BYTES, b0.ffn_up_exps.expert_ptr(ids7[k], EXP_UP_BYTES), EXP_UP_BYTES);
            q.memcpy(slot + EXP_GATE_BYTES + EXP_UP_BYTES, b0.ffn_down_exps.expert_ptr(ids7[k], EXP_DOWN_BYTES), EXP_DOWN_BYTES);
            batch.gate_ptrs[k] = slot;
            batch.up_ptrs[k]   = slot + EXP_GATE_BYTES;
            batch.down_ptrs[k] = slot + EXP_GATE_BYTES + EXP_UP_BYTES;
            batch.weights[k]   = ws7[k];
        }
        q.memset(d_x, 0, D_MODEL * sizeof(float)).wait_and_throw();
        for (int i = 0; i < 10; ++i) {
            gpu::launch_moe_hit_gate_up_swiglu(q, batch, d_x, d_hid);
            gpu::launch_moe_hit_down_accum(q, batch, d_hid, d_out);
        }
        q.wait_and_throw();
        const auto tm0 = Clock::now();
        for (int i = 0; i < 50; ++i) {
            gpu::launch_moe_hit_gate_up_swiglu(q, batch, d_x, d_hid);
            gpu::launch_moe_hit_down_accum(q, batch, d_hid, d_out);
        }
        q.wait_and_throw();
        const double moe_us = std::chrono::duration<double>(Clock::now() - tm0).count() * 1e6 / 50.0;
        std::printf("  %-40s : %7.2f us   eff_bw=%7.2f GB/s\n",
                    "MoE 4-exp Hit (gate+up+down)", moe_us, ((4.0 * EXP_TOTAL_BYTES) / 1e3) / moe_us);

        batch.count = 7;
        for (int i = 0; i < 10; ++i) {
            gpu::launch_moe_hit_gate_up_swiglu(q, batch, d_x, d_hid);
            gpu::launch_moe_hit_down_accum(q, batch, d_hid, d_out);
        }
        q.wait_and_throw();
        const auto tm70 = Clock::now();
        for (int i = 0; i < 50; ++i) {
            gpu::launch_moe_hit_gate_up_swiglu(q, batch, d_x, d_hid);
            gpu::launch_moe_hit_down_accum(q, batch, d_hid, d_out);
        }
        q.wait_and_throw();
        const double moe7_us = std::chrono::duration<double>(Clock::now() - tm70).count() * 1e6 / 50.0;
        std::printf("  %-40s : %7.2f us   eff_bw=%7.2f GB/s\n",
                    "MoE 7-exp Hit (gate+up+down)", moe7_us, ((7.0 * EXP_TOTAL_BYTES) / 1e3) / moe7_us);

        // Indirect DP4A MoE Hit (4-exp & 7-exp) + Fused DP4A Shexp bench
        {
            gpu::BlockQ8_1 * d_xq    = sycl::malloc_device<gpu::BlockQ8_1>(D_MODEL / 32, q);
            gpu::BlockQ8_1 * d_hidq  = sycl::malloc_device<gpu::BlockQ8_1>(N_EXPERTS_USED * (D_FF_EXP / 32), q);
            gpu::DeviceHitPlan * d_pl = sycl::malloc_device<gpu::DeviceHitPlan>(1, q);
            q.memset(d_xq, 0, (D_MODEL / 32) * sizeof(gpu::BlockQ8_1)).wait_and_throw();

            gpu::DeviceHitPlan hp{};
            for (int k = 0; k < 7; ++k) {
                hp.gate_ptrs[k] = batch.gate_ptrs[k];
                hp.up_ptrs[k]   = batch.up_ptrs[k];
                hp.down_ptrs[k] = batch.down_ptrs[k];
                hp.weights[k]   = batch.weights[k];
            }
            hp.hit_count = 4;
            q.memcpy(d_pl, &hp, sizeof(hp)).wait_and_throw();
            for (int i = 0; i < 10; ++i) {
                gpu::launch_moe_hit_gate_up_swiglu_indirect_q8_t1(q, d_pl, d_xq, d_hidq);
                gpu::launch_moe_hit_down_accum_indirect_q8_t1(q, d_pl, d_hidq, d_out);
            }
            q.wait_and_throw();
            const auto t4 = Clock::now();
            for (int i = 0; i < 50; ++i) {
                gpu::launch_moe_hit_gate_up_swiglu_indirect_q8_t1(q, d_pl, d_xq, d_hidq);
                gpu::launch_moe_hit_down_accum_indirect_q8_t1(q, d_pl, d_hidq, d_out);
            }
            q.wait_and_throw();
            const double m4_q8 = std::chrono::duration<double>(Clock::now() - t4).count() * 1e6 / 50.0;
            std::printf("  %-40s : %7.2f us   eff_bw=%7.2f GB/s\n",
                        "DP4A MoE 4-exp Hit Indirect (Q8_1)", m4_q8, ((4.0 * EXP_TOTAL_BYTES) / 1e3) / m4_q8);

            hp.hit_count = 7;
            q.memcpy(d_pl, &hp, sizeof(hp)).wait_and_throw();
            for (int i = 0; i < 10; ++i) {
                gpu::launch_moe_hit_gate_up_swiglu_indirect_q8_t1(q, d_pl, d_xq, d_hidq);
                gpu::launch_moe_hit_down_accum_indirect_q8_t1(q, d_pl, d_hidq, d_out);
            }
            q.wait_and_throw();
            const auto t7 = Clock::now();
            for (int i = 0; i < 50; ++i) {
                gpu::launch_moe_hit_gate_up_swiglu_indirect_q8_t1(q, d_pl, d_xq, d_hidq);
                gpu::launch_moe_hit_down_accum_indirect_q8_t1(q, d_pl, d_hidq, d_out);
            }
            q.wait_and_throw();
            const double m7_q8 = std::chrono::duration<double>(Clock::now() - t7).count() * 1e6 / 50.0;
            std::printf("  %-40s : %7.2f us   eff_bw=%7.2f GB/s\n",
                        "DP4A MoE 7-exp Hit Indirect (Q8_1)", m7_q8, ((7.0 * EXP_TOTAL_BYTES) / 1e3) / m7_q8);

            // Fused DP4A Shexp bench
            const size_t sb = gpu::gpu_dense_tensor_bytes(b0.ffn_gate_shexp);
            const size_t db = gpu::gpu_dense_tensor_bytes(b0.ffn_down_shexp);
            std::vector<uint8_t> hg(sb), hu(sb), hd(db);
            gpu::pack_q8_0_padded(b0.ffn_gate_shexp.data, hg.data(), (D_MODEL / 32) * D_FF_SHEXP);
            gpu::pack_q8_0_padded(b0.ffn_up_shexp.data,   hu.data(), (D_MODEL / 32) * D_FF_SHEXP);
            gpu::pack_q8_0_padded(b0.ffn_down_shexp.data, hd.data(), (D_FF_SHEXP / 32) * D_MODEL);
            uint8_t * d_sg = sycl::malloc_device<uint8_t>(sb, q);
            uint8_t * d_su = sycl::malloc_device<uint8_t>(sb, q);
            uint8_t * d_sd = sycl::malloc_device<uint8_t>(db, q);
            float * d_sh = sycl::malloc_device<float>(D_FF_SHEXP, q);
            float * d_gl = sycl::malloc_device<float>(1, q);
            q.memcpy(d_sg, hg.data(), sb);
            q.memcpy(d_su, hu.data(), sb);
            q.memcpy(d_sd, hd.data(), db);
            q.memset(d_gl, 0, sizeof(float)).wait_and_throw();
            for (int i = 0; i < 10; ++i) {
                gpu::launch_shexp_gate_up_swiglu_q8_t1(q, d_sg, d_su, d_xq, d_sh);
                gpu::launch_shexp_down_scale_q8_t1(q, d_sd, d_sh, d_gl, d_out);
            }
            q.wait_and_throw();
            const auto ts0 = Clock::now();
            for (int i = 0; i < 50; ++i) {
                gpu::launch_shexp_gate_up_swiglu_q8_t1(q, d_sg, d_su, d_xq, d_sh);
                gpu::launch_shexp_down_scale_q8_t1(q, d_sd, d_sh, d_gl, d_out);
            }
            q.wait_and_throw();
            const double sh_us = std::chrono::duration<double>(Clock::now() - ts0).count() * 1e6 / 50.0;
            const double sh_bytes = static_cast<double>(b0.ffn_gate_shexp.nbytes + b0.ffn_up_shexp.nbytes + b0.ffn_down_shexp.nbytes);
            std::printf("  %-40s : %7.2f us   eff_bw=%7.2f GB/s\n",
                        "DP4A Fused Shexp (gate_up+down+scale)", sh_us, (sh_bytes / 1e3) / sh_us);

            gpu::BlockQ8_1 * d_sh_q8 = sycl::malloc_device<gpu::BlockQ8_1>(D_FF_SHEXP / 32, q);
            for (int32_t hc : {4, 7}) {
                hp.hit_count = hc;
                q.memcpy(d_pl, &hp, sizeof(hp)).wait_and_throw();
                for (int i = 0; i < 10; ++i) {
                    gpu::launch_shexp_and_moe_hit_gate_up_q8_t1(q, d_sg, d_su, d_pl, d_xq, d_sh_q8, d_hidq);
                    gpu::launch_shexp_and_moe_hit_down_q8_t1(q, d_sd, d_sh_q8, d_gl, d_pl, d_hidq, d_out);
                }
                q.wait_and_throw();
                const auto tf0 = Clock::now();
                for (int i = 0; i < 50; ++i) {
                    gpu::launch_shexp_and_moe_hit_gate_up_q8_t1(q, d_sg, d_su, d_pl, d_xq, d_sh_q8, d_hidq);
                    gpu::launch_shexp_and_moe_hit_down_q8_t1(q, d_sd, d_sh_q8, d_gl, d_pl, d_hidq, d_out);
                }
                q.wait_and_throw();
                const double fus_us = std::chrono::duration<double>(Clock::now() - tf0).count() * 1e6 / 50.0;
                const double fus_bytes = sh_bytes + static_cast<double>(hc) * EXP_TOTAL_BYTES;
                std::printf("  %-40s : %7.2f us   eff_bw=%7.2f GB/s\n",
                            hc == 4 ? "Stage 2E Fused Shexp+4Hit (2 kernels)" : "Stage 2E Fused Shexp+7Hit (2 kernels)",
                            fus_us, (fus_bytes / 1e3) / fus_us);
            }
            sycl::free(d_sh_q8, q);

            sycl::free(d_sg, q); sycl::free(d_su, q); sycl::free(d_sd, q);
            sycl::free(d_sh, q); sycl::free(d_gl, q);
            sycl::free(d_xq, q); sycl::free(d_hidq, q); sycl::free(d_pl, q);
        }
        sycl::free(d_exp_pool, q); sycl::free(d_x, q); sycl::free(d_hid, q); sycl::free(d_out, q);

        // Fused HC step bench
        {
            const size_t db = gpu::gpu_dense_tensor_bytes(b0.hc_ffn_down_inject);
            const size_t ub = gpu::gpu_dense_tensor_bytes(b0.hc_ffn_up);
            std::vector<uint8_t> hd(db), hu(ub);
            gpu::pack_q8_0_padded(b0.hc_ffn_down_inject.data, hd.data(), (HC_DIM / 32) * HC_DOWN_INJ_ROWS);
            gpu::pack_q6_k_padded(b0.hc_ffn_up.data, hu.data(), (HC_LOW_RANK / 256) * HC_DIM);
            float * d_res = sycl::malloc_device<float>(HC_DIM, q);
            float * d_blk = sycl::malloc_device<float>(D_MODEL, q);
            float * d_inj = sycl::malloc_device<float>(HC_MULT, q);
            float * d_xn  = sycl::malloc_device<float>(HC_DIM, q);
            float * d_ls  = sycl::malloc_device<float>(HC_LOW_RANK, q);
            float * d_mix = sycl::malloc_device<float>(D_MODEL, q);
            float * d_nw  = sycl::malloc_device<float>(HC_DIM, q);
            uint8_t * d_dw = sycl::malloc_device<uint8_t>(db, q);
            uint8_t * d_uw = sycl::malloc_device<uint8_t>(ub, q);
            q.memcpy(d_dw, hd.data(), db);
            q.memcpy(d_uw, hu.data(), ub);
            q.memcpy(d_nw, b0.hc_ffn_norm.data, HC_DIM * sizeof(float));
            q.memset(d_blk, 0, D_MODEL * sizeof(float));
            q.memset(d_inj, 0, HC_MULT * sizeof(float));
            q.memset(d_res, 0, HC_DIM * sizeof(float)).wait_and_throw();
            for (int i = 0; i < 10; ++i) {
                gpu::launch_hc_combine_rmsnorm_t1(q, d_res, d_blk, nullptr, d_inj, d_nw, d_xn);
                gpu::launch_hc_down_silu_inject_t1(q, d_dw, HC_DOWN_INJ_ROWS, true, d_xn, d_ls, d_inj);
                gpu::launch_hc_up_stream_mix_t1<GGMLType::Q6_K>(q, d_uw, d_ls, d_xn, d_mix);
            }
            q.wait_and_throw();
            const auto th0 = Clock::now();
            for (int i = 0; i < 50; ++i) {
                gpu::launch_hc_combine_rmsnorm_t1(q, d_res, d_blk, nullptr, d_inj, d_nw, d_xn);
                gpu::launch_hc_down_silu_inject_t1(q, d_dw, HC_DOWN_INJ_ROWS, true, d_xn, d_ls, d_inj);
                gpu::launch_hc_up_stream_mix_t1<GGMLType::Q6_K>(q, d_uw, d_ls, d_xn, d_mix);
            }
            q.wait_and_throw();
            const double hc_us = std::chrono::duration<double>(Clock::now() - th0).count() * 1e6 / 50.0;
            const double hc_bytes = static_cast<double>(b0.hc_ffn_down_inject.nbytes + b0.hc_ffn_up.nbytes);
            std::printf("  %-40s : %7.2f us   eff_bw=%7.2f GB/s\n",
                        "Fused HC step (combine+norm+down+up+mix)", hc_us, (hc_bytes / 1e3) / hc_us);

            gpu::BlockQ8_1 * d_xn_q8  = sycl::malloc_device<gpu::BlockQ8_1>(HC_DIM / 32, q);
            gpu::BlockQ8_1 * d_mix_q8 = sycl::malloc_device<gpu::BlockQ8_1>(D_MODEL / 32, q);
            for (int i = 0; i < 10; ++i) {
                gpu::launch_hc_combine_rmsnorm_t1(q, d_res, d_blk, nullptr, d_inj, d_nw, d_xn, d_xn_q8);
                gpu::launch_hc_down_silu_inject_q8_t1(q, d_dw, HC_DOWN_INJ_ROWS, true, d_xn_q8, d_ls, d_inj);
                gpu::launch_hc_up_stream_mix_q8_t1<GGMLType::Q6_K>(q, d_uw, d_ls, d_xn, d_mix, d_mix_q8);
            }
            q.wait_and_throw();
            const auto thq0 = Clock::now();
            for (int i = 0; i < 50; ++i) {
                gpu::launch_hc_combine_rmsnorm_t1(q, d_res, d_blk, nullptr, d_inj, d_nw, d_xn, d_xn_q8);
                gpu::launch_hc_down_silu_inject_q8_t1(q, d_dw, HC_DOWN_INJ_ROWS, true, d_xn_q8, d_ls, d_inj);
                gpu::launch_hc_up_stream_mix_q8_t1<GGMLType::Q6_K>(q, d_uw, d_ls, d_xn, d_mix, d_mix_q8);
            }
            q.wait_and_throw();
            const double hcq_us = std::chrono::duration<double>(Clock::now() - thq0).count() * 1e6 / 50.0;
            std::printf("  %-40s : %7.2f us   eff_bw=%7.2f GB/s\n",
                        "DP4A Fused HC step (combine+down+up+mix)", hcq_us, (hc_bytes / 1e3) / hcq_us);

            auto bench_hc_part = [&](const char * lbl, auto fn) {
                for (int i = 0; i < 10; ++i) fn();
                q.wait_and_throw();
                const auto p0 = Clock::now();
                for (int i = 0; i < 50; ++i) fn();
                q.wait_and_throw();
                const double us = std::chrono::duration<double>(Clock::now() - p0).count() * 1e6 / 50.0;
                std::printf("  %-40s : %7.2f us\n", lbl, us);
            };
            bench_hc_part("  Stage 2E HC combine+norm_q8", [&]() {
                gpu::launch_hc_combine_rmsnorm_t1(q, d_res, d_blk, nullptr, d_inj, d_nw, d_xn, d_xn_q8);
            });
            bench_hc_part("  Stage 2E HC down_2row", [&]() {
                gpu::launch_hc_down_silu_inject_q8_t1(q, d_dw, HC_DOWN_INJ_ROWS, true, d_xn_q8, d_ls, d_inj);
            });
            bench_hc_part("  Stage 2E HC up_mix_2col", [&]() {
                gpu::launch_hc_up_stream_mix_q8_t1<GGMLType::Q6_K>(q, d_uw, d_ls, d_xn, d_mix, d_mix_q8);
            });

            sycl::free(d_xn_q8, q); sycl::free(d_mix_q8, q);
            sycl::free(d_res, q); sycl::free(d_blk, q); sycl::free(d_inj, q); sycl::free(d_xn, q);
            sycl::free(d_ls, q); sycl::free(d_mix, q); sycl::free(d_nw, q); sycl::free(d_dw, q); sycl::free(d_uw, q);
        }

        // DeltaNet fused T=1 bench
        float * d_qkvz = sycl::malloc_device<float>(SSM_QKV_GATE_ROWS, q);
        float * d_ba   = sycl::malloc_device<float>(2 * SSM_DT_RANK, q);
        float * d_cw   = sycl::malloc_device<float>(SSM_CONV_K * SSM_CONV_DIM, q);
        float * d_dtb  = sycl::malloc_device<float>(SSM_DT_RANK, q);
        float * d_ssa  = sycl::malloc_device<float>(SSM_DT_RANK, q);
        float * d_ssn  = sycl::malloc_device<float>(SSM_D_STATE, q);
        float * d_hist = sycl::malloc_device<float>(SSM_CONV_HIST * SSM_CONV_DIM, q);
        float * d_ssm  = sycl::malloc_device<float>(SSM_DT_RANK * SSM_D_STATE * SSM_D_STATE, q);
        float * d_cout = sycl::malloc_device<float>(SSM_CONV_DIM, q);
        float * d_aout = sycl::malloc_device<float>(SSM_VAL_DIM, q);
        q.memset(d_ssm, 0, SSM_DT_RANK * SSM_D_STATE * SSM_D_STATE * sizeof(float));
        q.memset(d_hist, 0, SSM_CONV_HIST * SSM_CONV_DIM * sizeof(float));
        q.memset(d_qkvz, 0, SSM_QKV_GATE_ROWS * sizeof(float)).wait_and_throw();
        for (int i = 0; i < 10; ++i) {
            gpu::launch_deltanet_conv_silu_l2norm_t1(q, d_qkvz, d_cw, d_hist, d_cout);
            gpu::launch_deltanet_recurrent_fused(q, d_cout, d_qkvz, d_ba, d_dtb, d_ssa, d_ssn, d_ssm, d_aout, 1);
        }
        q.wait_and_throw();
        const auto td0 = Clock::now();
        for (int i = 0; i < 50; ++i) {
            gpu::launch_deltanet_conv_silu_l2norm_t1(q, d_qkvz, d_cw, d_hist, d_cout);
            gpu::launch_deltanet_recurrent_fused(q, d_cout, d_qkvz, d_ba, d_dtb, d_ssa, d_ssn, d_ssm, d_aout, 1);
        }
        q.wait_and_throw();
        const double gdn_us = std::chrono::duration<double>(Clock::now() - td0).count() * 1e6 / 50.0;
        std::printf("  %-40s : %7.2f us   eff_bw=%7.2f GB/s\n",
                    "DeltaNet Core Fused (conv_l2+S_float4)", gdn_us, ((2.0 * SSM_DT_RANK * SSM_D_STATE * SSM_D_STATE * 4.0) / 1e3) / gdn_us);

        // Stage 2E DeltaNet single-kernel core & fused GDN qkvz+ba
        float * d_hist4 = sycl::malloc_device<float>(gpu::SSM_CONV_RING * SSM_CONV_DIM, q);
        gpu::BlockQ8_1 * d_aout_q8 = sycl::malloc_device<gpu::BlockQ8_1>(SSM_VAL_DIM / 32, q);
        gpu::BlockQ8_1 * d_xq_gdn  = sycl::malloc_device<gpu::BlockQ8_1>(D_MODEL / 32, q);
        const size_t qb = gpu::gpu_dense_tensor_bytes(b0.attn_qkv_gate);
        const size_t bb = gpu::gpu_dense_tensor_bytes(b0.ssm_beta_alpha);
        std::vector<uint8_t> hba(bb);
        gpu::pack_q8_0_padded(b0.ssm_beta_alpha.data, hba.data(), (D_MODEL / 32) * (2 * SSM_DT_RANK));
        uint8_t * d_qw = sycl::malloc_device<uint8_t>(qb, q);
        uint8_t * d_bw = sycl::malloc_device<uint8_t>(bb, q);
        q.memcpy(d_qw, b0.attn_qkv_gate.data, qb);
        q.memcpy(d_bw, hba.data(), bb);
        q.memset(d_hist4, 0, gpu::SSM_CONV_RING * SSM_CONV_DIM * sizeof(float));
        q.memset(d_xq_gdn, 0, (D_MODEL / 32) * sizeof(gpu::BlockQ8_1)).wait_and_throw();

        for (int i = 0; i < 10; ++i) {
            gpu::launch_gdn_qkvz_ba_q8_t1(q, d_qw, d_bw, d_xq_gdn, d_qkvz, d_ba);
        }
        q.wait_and_throw();
        const auto tgp0 = Clock::now();
        for (int i = 0; i < 50; ++i) {
            gpu::launch_gdn_qkvz_ba_q8_t1(q, d_qw, d_bw, d_xq_gdn, d_qkvz, d_ba);
        }
        q.wait_and_throw();
        const double gdn_p_us = std::chrono::duration<double>(Clock::now() - tgp0).count() * 1e6 / 50.0;
        const double gdn_p_bytes = static_cast<double>(b0.attn_qkv_gate.nbytes + b0.ssm_beta_alpha.nbytes);
        std::printf("  %-40s : %7.2f us   eff_bw=%7.2f GB/s\n",
                    "Stage 2E GDN qkvz+ba (fused 2-row)", gdn_p_us, (gdn_p_bytes / 1e3) / gdn_p_us);

        for (int i = 0; i < 10; ++i) {
            gpu::launch_deltanet_conv_recurrent_t1(q, d_qkvz, d_ba, d_cw, d_dtb, d_ssa, d_ssn, d_hist4, i & gpu::SSM_CONV_RING_MASK, d_ssm, d_aout, d_aout_q8);
        }
        q.wait_and_throw();
        const auto tgc0 = Clock::now();
        for (int i = 0; i < 50; ++i) {
            gpu::launch_deltanet_conv_recurrent_t1(q, d_qkvz, d_ba, d_cw, d_dtb, d_ssa, d_ssn, d_hist4, i & gpu::SSM_CONV_RING_MASK, d_ssm, d_aout, d_aout_q8);
        }
        q.wait_and_throw();
        const double gdn_c_us = std::chrono::duration<double>(Clock::now() - tgc0).count() * 1e6 / 50.0;
        std::printf("  %-40s : %7.2f us   eff_bw=%7.2f GB/s\n",
                    "Stage 2E DeltaNet conv+recr (1 kernel)", gdn_c_us, ((2.0 * SSM_DT_RANK * SSM_D_STATE * SSM_D_STATE * 4.0) / 1e3) / gdn_c_us);

        sycl::free(d_hist4, q); sycl::free(d_aout_q8, q); sycl::free(d_xq_gdn, q); sycl::free(d_qw, q); sycl::free(d_bw, q);
        sycl::free(d_qkvz, q); sycl::free(d_ba, q); sycl::free(d_cw, q); sycl::free(d_dtb, q);
        sycl::free(d_ssa, q); sycl::free(d_ssn, q); sycl::free(d_hist, q); sycl::free(d_ssm, q);
        sycl::free(d_cout, q); sycl::free(d_aout, q);

        std::printf("\n=== 5b. Stage 3 Prefill Kernel Benchmark (n_tokens=512, 20 iters) ===\n");
        auto bench_prefill_gemm = [&](const char * label, const uint8_t * w_src, GGMLType wt,
                                      int32_t n_in, int32_t n_out, size_t raw_nbytes) {
            constexpr int32_t NT = 512;
            const size_t gpu_bytes = gpu::gpu_dense_row_bytes(wt, n_in) * static_cast<size_t>(n_out);
            std::vector<uint8_t> packed;
            const uint8_t * up_ptr = w_src;
            if (wt == GGMLType::Q8_0) {
                packed.resize(gpu_bytes);
                gpu::pack_q8_0_padded(w_src, packed.data(), (static_cast<size_t>(n_in) / 32) * n_out);
                up_ptr = packed.data();
            } else if (wt == GGMLType::Q6_K) {
                packed.resize(gpu_bytes);
                gpu::pack_q6_k_padded(w_src, packed.data(), (static_cast<size_t>(n_in) / 256) * n_out);
                up_ptr = packed.data();
            }
            uint8_t * d_w = sycl::malloc_device<uint8_t>(gpu_bytes, q);
            float * d_x = sycl::malloc_device<float>(NT * n_in, q);
            gpu::BlockQ8_1 * d_xq = sycl::malloc_device<gpu::BlockQ8_1>(NT * (n_in / 32), q);
            float * d_y = sycl::malloc_device<float>(NT * n_out, q);
            q.memcpy(d_w, up_ptr, gpu_bytes);
            q.memset(d_x, 0, NT * n_in * sizeof(float));
            q.memset(d_xq, 0, NT * (n_in / 32) * sizeof(gpu::BlockQ8_1)).wait_and_throw();

            const double tflops_work = 2.0 * NT * static_cast<double>(n_in) * static_cast<double>(n_out) / 1e12;
            for (int i = 0; i < 4; ++i) gpu::launch_matmul(q, wt, d_w, n_in, n_out, d_x, n_in, d_y, n_out, NT);
            q.wait_and_throw();
            const auto t0 = Clock::now();
            for (int i = 0; i < 20; ++i) gpu::launch_matmul(q, wt, d_w, n_in, n_out, d_x, n_in, d_y, n_out, NT);
            q.wait_and_throw();
            const double fp32_us = std::chrono::duration<double>(Clock::now() - t0).count() * 1e6 / 20.0;

            auto run_dp4a = [&]() {
                switch (wt) {
                    case GGMLType::Q8_0:   gpu::launch_matmul_q8_1_batch<GGMLType::Q8_0>  (q, d_w, n_in, n_out, d_xq, d_y, n_out, NT); break;
                    case GGMLType::Q4_K:   gpu::launch_matmul_q8_1_batch<GGMLType::Q4_K>  (q, d_w, n_in, n_out, d_xq, d_y, n_out, NT); break;
                    case GGMLType::Q5_K:   gpu::launch_matmul_q8_1_batch<GGMLType::Q5_K>  (q, d_w, n_in, n_out, d_xq, d_y, n_out, NT); break;
                    case GGMLType::Q6_K:   gpu::launch_matmul_q8_1_batch<GGMLType::Q6_K>  (q, d_w, n_in, n_out, d_xq, d_y, n_out, NT); break;
                    case GGMLType::IQ4_XS: gpu::launch_matmul_q8_1_batch<GGMLType::IQ4_XS>(q, d_w, n_in, n_out, d_xq, d_y, n_out, NT); break;
                    default: break;
                }
            };
            for (int i = 0; i < 4; ++i) run_dp4a();
            q.wait_and_throw();
            const auto t1 = Clock::now();
            for (int i = 0; i < 20; ++i) run_dp4a();
            q.wait_and_throw();
            const double dp4a_us = std::chrono::duration<double>(Clock::now() - t1).count() * 1e6 / 20.0;
            std::printf("  %-34s : FP32=%7.1f us (%5.2f TFLOPS) -> DP4A=%7.1f us (%5.2f TFLOPS, %.2fx)\n",
                        label, fp32_us, tflops_work / (fp32_us * 1e-6),
                        dp4a_us, tflops_work / (dp4a_us * 1e-6), fp32_us / dp4a_us);
            (void)raw_nbytes;
            sycl::free(d_w, q); sycl::free(d_x, q); sycl::free(d_xq, q); sycl::free(d_y, q);
        };

        bench_prefill_gemm("Q5_K qkv_gate (512x2048->12288)", b0.attn_qkv_gate.data, GGMLType::Q5_K,   D_MODEL,     SSM_QKV_GATE_ROWS, static_cast<size_t>(b0.attn_qkv_gate.nbytes));
        bench_prefill_gemm("Q8_0 ssm_out  (512x4096->2048)",  b0.ssm_out.data,       GGMLType::Q8_0,   SSM_VAL_DIM, D_MODEL,           static_cast<size_t>(b0.ssm_out.nbytes));
        bench_prefill_gemm("Q6_K hc_up    (512x256->8192)",   b0.hc_attn_up.data,    GGMLType::Q6_K,   HC_LOW_RANK, HC_DIM,            static_cast<size_t>(b0.hc_attn_up.nbytes));
        bench_prefill_gemm("IQ4_XS exp    (512x2048->512)",   b0.ffn_gate_exps.data, GGMLType::IQ4_XS, D_MODEL,     D_FF_EXP,          EXP_GATE_BYTES);
    }

    // Hyper-connection mix with float activations, against an exact float reference built from
    // the file-layout weights (cpu_matmul_exact_f32). One attention-side mix (Q6_K up, inject)
    // and the final mix (Q8_0 up, no inject).
    {
        std::printf("\n=== Hyper-connection mix, float activations (hcfast.hpp vs exact f32) ===\n");
        struct HcCase {
            const char *    name;
            const uint8_t * norm_w;
            const uint8_t * down;
            int32_t         down_rows;
            const uint8_t * up;
            GGMLType        up_type;
            bool            has_inject;
        };
        const HcCase cases[] = {
            {"attn mix  (Q8_0 down 260 rows, Q6_K up)", b0.hc_attn_norm.data, b0.hc_attn_down_inject.data, HC_DOWN_INJ_ROWS, b0.hc_attn_up.data, GGMLType::Q6_K, true},
            {"final mix (Q8_0 down 256 rows, Q8_0 up)", weights.output_hc_norm.data, weights.output_hc_down.data, HC_LOW_RANK, weights.output_hc_up.data, GGMLType::Q8_0, false},
        };
        for (const HcCase & c : cases) {
            std::vector<float> res(HC_DIM), block_out(D_MODEL), inject(HC_MULT);
            fill_pattern(res, 0x11, 0.25f);       // activation-sized inputs: keeps the gate logits finite
            fill_pattern(block_out, 0x12, 0.1f);
            fill_pattern(inject, 0x13, 0.5f);
            const float * norm_w = reinterpret_cast<const float *>(c.norm_w);

            // ---- exact float reference ----
            std::vector<float> res_ref = res, xn(HC_DIM), lo(HC_LOW_RANK), inj_out(HC_MULT, 0.0f), mixed(D_MODEL);
            for (int32_t s = 0; s < HC_MULT; ++s) {
                const float w_inj = c.has_inject ? 2.0f / (1.0f + std::exp(-inject[s])) : 0.0f;
                float sq = 0.0f;
                for (int32_t d = 0; d < D_MODEL; ++d) {
                    float rv = res_ref[s * D_MODEL + d];
                    if (c.has_inject) rv += w_inj * block_out[d];
                    res_ref[s * D_MODEL + d] = rv;
                    sq += rv * rv;
                    xn[s * D_MODEL + d] = rv * norm_w[s * D_MODEL + d];
                }
                const float inv = 1.0f / std::sqrt(sq / static_cast<float>(D_MODEL) + RMS_EPS);
                for (int32_t d = 0; d < D_MODEL; ++d) xn[s * D_MODEL + d] *= inv;
            }
            std::vector<float> lo_inj(HC_DOWN_INJ_ROWS);
            cpu_matmul_exact_f32(c.down, GGMLType::Q8_0, HC_DIM, c.down_rows, xn.data(), lo_inj.data(), 1);
            for (int32_t r = 0; r < HC_LOW_RANK; ++r) {
                const float v = lo_inj[r] * 0.25f;
                lo[r] = v / (1.0f + std::exp(-v));
            }
            for (int32_t r = HC_LOW_RANK; r < c.down_rows; ++r) inj_out[r - HC_LOW_RANK] = lo_inj[r] * 0.25f;
            std::vector<float> gate(HC_DIM);
            cpu_matmul_exact_f32(c.up, c.up_type, HC_LOW_RANK, HC_DIM, lo.data(), gate.data(), 1);
            for (int32_t d = 0; d < D_MODEL; ++d) {
                float acc = 0.0f;
                for (int32_t s = 0; s < HC_MULT; ++s) acc += xn[s * D_MODEL + d] / (1.0f + std::exp(-gate[s * D_MODEL + d]));
                mixed[d] = acc * 0.25f;
            }

            // ---- GPU ----
            const size_t q8_row_bytes = gpu::gpu_dense_row_bytes(GGMLType::Q8_0, HC_DIM);
            const size_t up_row_bytes = (c.up_type == GGMLType::Q6_K) ? 212 : gpu::gpu_dense_row_bytes(GGMLType::Q8_0, HC_LOW_RANK);
            std::vector<uint8_t> down_dev(q8_row_bytes * c.down_rows), up_dev(up_row_bytes * HC_DIM);
            gpu::pack_q8_0_padded(c.down, down_dev.data(), static_cast<size_t>(HC_DIM / 32) * c.down_rows);
            if (c.up_type == GGMLType::Q6_K) gpu::pack_q6_k_padded(c.up, up_dev.data(), HC_DIM);   // 210 -> 212 B blocks
            else                             gpu::pack_q8_0_padded(c.up, up_dev.data(), static_cast<size_t>(HC_LOW_RANK / 32) * HC_DIM);

            float * d_res = sycl::malloc_device<float>(HC_DIM, q);
            float * d_block = sycl::malloc_device<float>(D_MODEL, q);
            float * d_inject = sycl::malloc_device<float>(HC_MULT, q);
            float * d_norm_w = sycl::malloc_device<float>(HC_DIM, q);
            float * d_xn = sycl::malloc_device<float>(HC_DIM, q);
            float * d_lo = sycl::malloc_device<float>(HC_LOW_RANK, q);
            float * d_inj_out = sycl::malloc_device<float>(HC_MULT, q);
            float * d_mixed = sycl::malloc_device<float>(D_MODEL, q);
            auto * d_q8 = sycl::malloc_device<gpu::BlockQ8_1>(D_MODEL / 32, q);
            uint8_t * d_down = sycl::malloc_device<uint8_t>(down_dev.size(), q);
            uint8_t * d_up = sycl::malloc_device<uint8_t>(up_dev.size(), q);
            q.memcpy(d_res, res.data(), res.size() * 4);
            q.memcpy(d_block, block_out.data(), block_out.size() * 4);
            q.memcpy(d_inject, inject.data(), inject.size() * 4);
            q.memcpy(d_norm_w, norm_w, HC_DIM * 4);
            q.memcpy(d_down, down_dev.data(), down_dev.size());
            q.memcpy(d_up, up_dev.data(), up_dev.size());
            gpu::hcfast::launch_hc_combine_rmsnorm_f32(q, d_res, c.has_inject ? d_block : nullptr, nullptr, d_inject, d_norm_w, d_xn);
            gpu::hcfast::launch_hc_down_f32(q, d_down, c.down_rows, c.has_inject, d_xn, d_lo, d_inj_out);
            if (c.up_type == GGMLType::Q6_K) gpu::hcfast::launch_hc_up_stream_mix_f32<GGMLType::Q6_K>(q, d_up, d_lo, d_xn, d_mixed, d_q8);
            else                             gpu::hcfast::launch_hc_up_stream_mix_f32<GGMLType::Q8_0>(q, d_up, d_lo, d_xn, d_mixed, d_q8);
            std::vector<float> g_res(HC_DIM), g_xn(HC_DIM), g_lo(HC_LOW_RANK), g_inj(HC_MULT), g_mixed(D_MODEL);
            std::vector<gpu::BlockQ8_1> g_q8(D_MODEL / 32);
            q.memcpy(g_res.data(), d_res, g_res.size() * 4);
            q.memcpy(g_xn.data(), d_xn, g_xn.size() * 4);
            q.memcpy(g_lo.data(), d_lo, g_lo.size() * 4);
            q.memcpy(g_inj.data(), d_inj_out, g_inj.size() * 4);
            q.memcpy(g_mixed.data(), d_mixed, g_mixed.size() * 4);
            q.memcpy(g_q8.data(), d_q8, g_q8.size() * sizeof(gpu::BlockQ8_1));
            q.wait_and_throw();
            // q8 of the result: one quantum of each block's scale is the quantization step
            double q8_max_err = 0.0;
            for (int32_t b = 0; b < D_MODEL / 32; ++b) {
                for (int32_t i = 0; i < 32; ++i) {
                    const int32_t w = (g_q8[b].qs[i / 4] >> (8 * (i % 4))) & 0xFF;
                    const int8_t ws = static_cast<int8_t>(w);
                    // round-to-nearest of a block with scale d: at most half a step
                    const double e = std::abs(static_cast<double>(g_q8[b].d) * ws - g_mixed[b * 32 + i]);
                    q8_max_err = std::max(q8_max_err, e / static_cast<double>(g_q8[b].d));
                }
            }
            bool ok = check_pass(c.name, compare_f32(res_ref.data(), g_res.data(), HC_DIM), 0.999999, 1e-4) &&
                      check_pass("  normalised input xn", compare_f32(xn.data(), g_xn.data(), HC_DIM), 0.999999, 1e-4) &&
                      check_pass("  low-rank silu", compare_f32(lo.data(), g_lo.data(), HC_LOW_RANK), 0.999999, 1e-4) &&
                      check_pass("  mixed output", compare_f32(mixed.data(), g_mixed.data(), D_MODEL), 0.999999, 1e-4) &&
                      q8_max_err <= 0.5 + 1e-6;
            if (c.has_inject) {
                ok = ok && check_pass("  inject", compare_f32(inj_out.data(), g_inj.data(), HC_MULT), 0.999999, 1e-4);
                gpu::hcnext::launch_hc_up_stream_mix_f32<GGMLType::Q6_K>(q, d_up, d_lo, d_xn, d_mixed, d_q8);
                std::vector<float> updated(D_MODEL);
                std::vector<gpu::BlockQ8_1> quantized(D_MODEL / 32);
                q.memcpy(updated.data(), d_mixed, D_MODEL * sizeof(float));
                q.memcpy(quantized.data(), d_q8, quantized.size() * sizeof(gpu::BlockQ8_1)).wait_and_throw();
                ok &= updated == g_mixed && !std::memcmp(quantized.data(), g_q8.data(), quantized.size() * sizeof(gpu::BlockQ8_1));
            }

            std::printf("  q8 of mixed: max error %.3f steps (round-to-nearest allows 0.5)\n", q8_max_err);
            all_ok = all_ok && ok;
            sycl::free(d_res, q); sycl::free(d_block, q); sycl::free(d_inject, q); sycl::free(d_norm_w, q);
            sycl::free(d_xn, q); sycl::free(d_lo, q); sycl::free(d_inj_out, q); sycl::free(d_mixed, q);
            sycl::free(d_q8, q); sycl::free(d_down, q); sycl::free(d_up, q);
        }
    }

    // One decode token attending on the GPU over the device KV stage: the fanout that writes
    // the token's K/V row, the split-KV attention and its merge, against a dense CPU reference.
    {
        std::printf("\n=== QSA decode GPU attention: fanout + split-KV + merge vs dense CPU attention ===\n");
        constexpr int32_t ROW        = N_KV_HEADS * HEAD_DIM;                 // fp16 values per K or V row
        // 2052 rows = the largest stage the engine allocates, so the largest position the decode
        // graph can see (2050) is covered as well.
        constexpr int32_t STAGE_ROWS = 2052;
        constexpr int32_t PART_ROWS  = N_KV_HEADS * gpu::QSA_DECODE_SPLITS * GQA_GROUP;
        constexpr int32_t KQV_BLOCKS = N_Q_HEADS * HEAD_DIM / 32;
        std::mt19937 rng(20261206);
        std::normal_distribution<float> nd(0.0f, 1.0f);
        std::vector<float> h_q(N_Q_HEADS * HEAD_DIM), h_gate(N_Q_HEADS * HEAD_DIM);
        std::vector<float> h_k(static_cast<size_t>(STAGE_ROWS) * ROW), h_v(h_k.size());
        for (auto & x : h_q) x = nd(rng);
        for (auto & x : h_gate) x = 2.0f * nd(rng);
        for (auto & x : h_k) x = nd(rng);
        for (auto & x : h_v) x = nd(rng);
        std::vector<uint16_t> h_k16(h_k.size()), h_v16(h_v.size());
        for (size_t i = 0; i < h_k.size(); ++i) {
            h_k16[i] = gpu::float_to_f16_bits(h_k[i]);
            h_v16[i] = gpu::float_to_f16_bits(h_v[i]);
        }
        auto row_f16 = [&](int32_t p, int32_t i, bool is_k) {
            const uint16_t bits = is_k ? h_k16[static_cast<size_t>(p) * ROW + i]
                                       : h_v16[static_cast<size_t>(p) * ROW + i];
            return static_cast<float>(sycl::bit_cast<sycl::half>(bits));
        };
        const float kq_scale = 1.0f / std::sqrt(static_cast<float>(HEAD_DIM));
        auto reference = [&](int32_t pos, std::vector<float> & ref) {
            ref.assign(static_cast<size_t>(N_Q_HEADS) * HEAD_DIM, 0.0f);
            std::vector<double> sc(pos + 1);
            for (int32_t h = 0; h < N_Q_HEADS; ++h) {
                const int32_t kvh = h / GQA_GROUP;
                double m = -1e300;
                for (int32_t j = 0; j <= pos; ++j) {
                    double dot = 0.0;
                    for (int32_t d = 0; d < HEAD_DIM; ++d) {
                        dot += static_cast<double>(h_q[static_cast<size_t>(h) * HEAD_DIM + d]) *
                               row_f16(j, kvh * HEAD_DIM + d, true);
                    }
                    sc[j] = dot * kq_scale;
                    m = std::max(m, sc[j]);
                }
                double l = 0.0;
                for (int32_t j = 0; j <= pos; ++j) { sc[j] = std::exp(sc[j] - m); l += sc[j]; }
                for (int32_t d = 0; d < HEAD_DIM; ++d) {
                    double o = 0.0;
                    for (int32_t j = 0; j <= pos; ++j) o += sc[j] * row_f16(j, kvh * HEAD_DIM + d, false);
                    const double g = 1.0 / (1.0 + std::exp(-static_cast<double>(h_gate[static_cast<size_t>(h) * HEAD_DIM + d])));
                    ref[static_cast<size_t>(h) * HEAD_DIM + d] = static_cast<float>(o / l * g);
                }
            }
        };

        const size_t stage_halves = h_k16.size();
        uint16_t * d_k      = sycl::malloc_device<uint16_t>(stage_halves, q);
        uint16_t * d_v      = sycl::malloc_device<uint16_t>(stage_halves, q);
        uint16_t * d_pkg_k  = sycl::malloc_device<uint16_t>(ROW, q);
        uint16_t * d_pkg_v  = sycl::malloc_device<uint16_t>(ROW, q);
        uint16_t * d_step_k = sycl::malloc_device<uint16_t>(ROW, q);
        uint16_t * d_step_v = sycl::malloc_device<uint16_t>(ROW, q);
        float * d_q         = sycl::malloc_device<float>(h_q.size(), q);
        float * d_gate      = sycl::malloc_device<float>(h_gate.size(), q);
        float * d_kqv       = sycl::malloc_device<float>(h_q.size(), q);
        float * d_part_o    = sycl::malloc_device<float>(static_cast<size_t>(PART_ROWS) * HEAD_DIM, q);
        float * d_part_ml   = sycl::malloc_device<float>(static_cast<size_t>(PART_ROWS) * 2, q);
        gpu::BlockQ8_1 * d_kqv_q8 = sycl::malloc_device<gpu::BlockQ8_1>(KQV_BLOCKS, q);
        int32_t * d_pos     = sycl::malloc_device<int32_t>(1, q);
        if (!d_k || !d_v || !d_pkg_k || !d_pkg_v || !d_step_k || !d_step_v || !d_q || !d_gate || !d_kqv ||
            !d_part_o || !d_part_ml || !d_kqv_q8 || !d_pos) {
            std::printf("  [FAIL] device allocation\n");
            all_ok = false;
        } else {
            // fp16 NaN in every stage row: a row beyond `pos` that is read shows up as NaN.
            q.memset(d_k, 0xFF, stage_halves * sizeof(uint16_t));
            q.memset(d_v, 0xFF, stage_halves * sizeof(uint16_t));
            q.memcpy(d_q, h_q.data(), h_q.size() * sizeof(float));
            q.memcpy(d_gate, h_gate.data(), h_gate.size() * sizeof(float));
            q.wait_and_throw();
            // Below 255 every split holds at most one 16-row tile; from 255 on the splits run
            // over several tiles, which is the online-softmax rescale path of the kernel.
            const int32_t positions[] = {0, 1, 15, 16, 17, 31, 63, 64, 69, 254, 255, 256, 257, 271, 272,
                                         511, 512, 1023, 1024, 1099, 2047, 2050};
            int32_t staged = 0;   // rows 0..staged-1 already hold their K/V
            std::vector<float> got(h_q.size()), ref;
            std::vector<gpu::BlockQ8_1> got_q8(KQV_BLOCKS);
            std::vector<uint16_t> step_k(ROW), step_v(ROW);
            for (int32_t pi = 0; pi < static_cast<int32_t>(sizeof(positions) / sizeof(positions[0])); ++pi) {
                const int32_t pos = positions[pi];
                while (staged <= pos) {
                    // Every row goes through the fanout kernel itself (step buffers omitted).
                    q.memcpy(d_pkg_k, h_k16.data() + static_cast<size_t>(staged) * ROW, ROW * sizeof(uint16_t));
                    q.memcpy(d_pkg_v, h_v16.data() + static_cast<size_t>(staged) * ROW, ROW * sizeof(uint16_t));
                    gpu::launch_qsa_kv_fanout_t1(q, d_pkg_k, d_pkg_v, d_k, d_v, nullptr, nullptr, staged);
                    ++staged;
                }
                // The last row is written with the step buffers filled and the position from
                // device memory, the way the decode graph does it.
                q.memcpy(d_pos, &pos, sizeof(int32_t));
                q.memcpy(d_pkg_k, h_k16.data() + static_cast<size_t>(pos) * ROW, ROW * sizeof(uint16_t));
                q.memcpy(d_pkg_v, h_v16.data() + static_cast<size_t>(pos) * ROW, ROW * sizeof(uint16_t));
                gpu::launch_qsa_kv_fanout_t1(q, d_pkg_k, d_pkg_v, d_k, d_v, d_step_k, d_step_v, 0, d_pos);
                gpu::launch_qsa_decode_attn_split_t1<>(q, d_q, d_k, d_v, d_part_o, d_part_ml,
                                                     (pi & 1) ? 0 : pos, (pi & 1) ? d_pos : nullptr);
                gpu::launch_qsa_decode_attn_merge_t1<>(q, d_part_o, d_part_ml, d_gate, d_kqv, d_kqv_q8);
                q.memcpy(got.data(), d_kqv, got.size() * sizeof(float));
                q.memcpy(got_q8.data(), d_kqv_q8, got_q8.size() * sizeof(gpu::BlockQ8_1));
                q.memcpy(step_k.data(), d_step_k, step_k.size() * sizeof(uint16_t));
                q.memcpy(step_v.data(), d_step_v, step_v.size() * sizeof(uint16_t));
                q.wait_and_throw();

                reference(pos, ref);
                char label[96];
                std::snprintf(label, sizeof(label), "QSA decode attention [pos=%d%s]", pos, (pi & 1) ? ", pos from device" : "");
                bool ok = check_pass(label, compare_f32(ref.data(), got.data(), got.size()), 0.999999, 1e-4);
                const bool step_ok = std::memcmp(step_k.data(), h_k16.data() + static_cast<size_t>(pos) * ROW, step_k.size() * sizeof(uint16_t)) == 0 &&
                                     std::memcmp(step_v.data(), h_v16.data() + static_cast<size_t>(pos) * ROW, step_v.size() * sizeof(uint16_t)) == 0;
                // q8_1 of the output: round-to-nearest allows half a step of each block's scale.
                double q8_max_err = 0.0;
                for (int32_t b = 0; b < KQV_BLOCKS; ++b) {
                    for (int32_t i = 0; i < 32; ++i) {
                        const int32_t w = (got_q8[b].qs[i / 4] >> (8 * (i % 4))) & 0xFF;
                        const double e = std::abs(static_cast<double>(got_q8[b].d) * static_cast<int8_t>(w) - got[static_cast<size_t>(b) * 32 + i]);
                        q8_max_err = std::max(q8_max_err, e / static_cast<double>(got_q8[b].d));
                    }
                }
                ok = ok && step_ok && q8_max_err <= 0.5 + 1e-4;
                if (!step_ok || q8_max_err > 0.5 + 1e-4) {
                    std::printf("  [FAIL] QSA decode attention [pos=%d]: step buffers %s, q8 of the output max error %.3f steps\n",
                                pos, step_ok ? "ok" : "WRONG", q8_max_err);
                }
                all_ok = all_ok && ok;
            }
        }
        sycl::free(d_k, q); sycl::free(d_v, q); sycl::free(d_pkg_k, q); sycl::free(d_pkg_v, q);
        sycl::free(d_step_k, q); sycl::free(d_step_v, q); sycl::free(d_q, q); sycl::free(d_gate, q);
        sycl::free(d_kqv, q); sycl::free(d_part_o, q); sycl::free(d_part_ml, q); sycl::free(d_kqv_q8, q);
        sycl::free(d_pos, q);
    }

    // 7. Two-token verification QSA attention (qsa_verify_t2.hpp) vs a plain CPU reference.
    //    Token 0 attends keys 0..p, token 1 keys 0..p+1; token 0 must not depend on row p+1.
    std::printf("=== 7. QSA verify attention NT=2 (split + merge) vs CPU reference ===\n");
    {
        constexpr int32_t ROW = N_KV_HEADS * HEAD_DIM;
        constexpr int32_t MAX_ROWS = 2052;
        constexpr int32_t QROW = N_Q_HEADS * HEAD_DIM;
        const int32_t POSES[] = {0, 1, 15, 16, 17, 255, 2049};

        float * d_q0 = sycl::malloc_device<float>(QROW, q);
        float * d_q1 = sycl::malloc_device<float>(QROW, q);
        float * d_g0 = sycl::malloc_device<float>(QROW, q);
        float * d_g1 = sycl::malloc_device<float>(QROW, q);
        uint16_t * d_k = sycl::malloc_device<uint16_t>(static_cast<size_t>(MAX_ROWS) * ROW, q);
        uint16_t * d_v = sycl::malloc_device<uint16_t>(static_cast<size_t>(MAX_ROWS) * ROW, q);
        float * d_po = sycl::malloc_device<float>(2 * gpu::QSA_VERIFY_T2_ROWS * HEAD_DIM, q);
        float * d_pml = sycl::malloc_device<float>(2 * gpu::QSA_VERIFY_T2_ROWS * 2, q);
        float * d_out = sycl::malloc_device<float>(2 * QROW, q);
        gpu::BlockQ8_1 * d_oq8 = sycl::malloc_device<gpu::BlockQ8_1>(2 * (QROW / 32), q);
        int32_t * d_pos = sycl::malloc_device<int32_t>(1, q);

        std::vector<float> h_q0(QROW), h_q1(QROW), h_g0(QROW), h_g1(QROW);
        std::vector<uint16_t> h_k(static_cast<size_t>(MAX_ROWS) * ROW), h_v(static_cast<size_t>(MAX_ROWS) * ROW);
        std::vector<float> got(2 * QROW);
        std::vector<gpu::BlockQ8_1> got_q8(2 * (QROW / 32));

        auto ref_attn = [&](int32_t pos, int32_t t, const float * hq, const float * hg, std::vector<double> & out) {
            const int32_t n_keys = pos + 1 + t;
            const double scale = 1.0 / std::sqrt(static_cast<double>(HEAD_DIM));
            out.assign(QROW, 0.0);
            std::vector<double> sc(n_keys);
            for (int32_t qh = 0; qh < N_Q_HEADS; ++qh) {
                const int32_t kvh = qh / GQA_GROUP;
                double mx = -1e300;
                for (int32_t j = 0; j < n_keys; ++j) {
                    const uint16_t * kr = h_k.data() + static_cast<size_t>(j * N_KV_HEADS + kvh) * HEAD_DIM;
                    double d = 0.0;
                    for (int32_t c = 0; c < HEAD_DIM; ++c) {
                        d += static_cast<double>(hq[qh * HEAD_DIM + c]) * static_cast<double>(fp16_to_fp32(kr[c]));
                    }
                    sc[j] = d * scale;
                    mx = std::max(mx, sc[j]);
                }
                double sum = 0.0;
                for (int32_t j = 0; j < n_keys; ++j) { sc[j] = std::exp(sc[j] - mx); sum += sc[j]; }
                for (int32_t j = 0; j < n_keys; ++j) {
                    const double p = sc[j] / sum;
                    const uint16_t * vr = h_v.data() + static_cast<size_t>(j * N_KV_HEADS + kvh) * HEAD_DIM;
                    for (int32_t c = 0; c < HEAD_DIM; ++c) {
                        out[qh * HEAD_DIM + c] += p * static_cast<double>(fp16_to_fp32(vr[c]));
                    }
                }
                for (int32_t c = 0; c < HEAD_DIM; ++c) {
                    const double g = static_cast<double>(hg[qh * HEAD_DIM + c]);
                    out[qh * HEAD_DIM + c] *= 1.0 / (1.0 + std::exp(-g));
                }
            }
        };

        auto run = [&](int32_t pos) {
            q.memcpy(d_k, h_k.data(), h_k.size() * sizeof(uint16_t));
            q.memcpy(d_v, h_v.data(), h_v.size() * sizeof(uint16_t));
            gpu::launch_qsa_verify_attn_split_t2(q, d_q0, d_q1, d_k, d_v, d_po, d_pml, 0, d_pos);
            gpu::launch_qsa_verify_attn_merge_t2(q, d_po, d_pml, d_g0, d_g1, d_out, d_oq8);
            q.memcpy(got.data(), d_out, got.size() * sizeof(float));
            q.memcpy(got_q8.data(), d_oq8, got_q8.size() * sizeof(gpu::BlockQ8_1));
            q.wait_and_throw();
        };

        double worst_rel = 0.0, worst_q8 = 0.0;
        bool indep_ok = true;
        for (const int32_t pos : POSES) {
            const int32_t n_rows = pos + 2;
            std::vector<float> kf(static_cast<size_t>(n_rows) * ROW), vf(static_cast<size_t>(n_rows) * ROW);
            fill_pattern(kf, 7001u + static_cast<uint32_t>(pos), 0.5f);
            fill_pattern(vf, 7002u + static_cast<uint32_t>(pos), 0.5f);
            for (size_t i = 0; i < kf.size(); ++i) {
                h_k[i] = fp32_to_fp16(kf[i]);
                h_v[i] = fp32_to_fp16(vf[i]);
            }
            fill_pattern(h_q0, 7003u + static_cast<uint32_t>(pos), 0.5f);
            fill_pattern(h_q1, 7004u + static_cast<uint32_t>(pos), 0.5f);
            fill_pattern(h_g0, 7005u + static_cast<uint32_t>(pos), 0.5f);
            fill_pattern(h_g1, 7006u + static_cast<uint32_t>(pos), 0.5f);
            q.memcpy(d_q0, h_q0.data(), QROW * sizeof(float));
            q.memcpy(d_q1, h_q1.data(), QROW * sizeof(float));
            q.memcpy(d_g0, h_g0.data(), QROW * sizeof(float));
            q.memcpy(d_g1, h_g1.data(), QROW * sizeof(float));
            q.memcpy(d_pos, &pos, sizeof(int32_t));
            run(pos);

            std::vector<double> r0, r1;
            ref_attn(pos, 0, h_q0.data(), h_g0.data(), r0);
            ref_attn(pos, 1, h_q1.data(), h_g1.data(), r1);
            double md0 = 0.0, md1 = 0.0, sc0 = 0.0, sc1 = 0.0;
            for (int32_t i = 0; i < QROW; ++i) {
                md0 = std::max(md0, std::fabs(r0[i] - static_cast<double>(got[i])));
                md1 = std::max(md1, std::fabs(r1[i] - static_cast<double>(got[QROW + i])));
                sc0 = std::max(sc0, std::fabs(r0[i]));
                sc1 = std::max(sc1, std::fabs(r1[i]));
            }
            const double rel0 = md0 / sc0, rel1 = md1 / sc1;
            worst_rel = std::max(worst_rel, std::max(rel0, rel1));
            std::printf("  pos=%5d  tok0 rel=%.3e (scale %.3e)  tok1 rel=%.3e (scale %.3e)\n",
                        pos, rel0, sc0, rel1, sc1);

            // q8_1 layout: block b of token t at t * (QROW/32) + b, round-to-nearest of the float row.
            for (int32_t t = 0; t < 2; ++t) {
                for (int32_t b = 0; b < QROW / 32; ++b) {
                    const gpu::BlockQ8_1 & blk = got_q8[static_cast<size_t>(t) * (QROW / 32) + b];
                    for (int32_t i = 0; i < 32; ++i) {
                        const int32_t w = (blk.qs[i / 4] >> (8 * (i % 4))) & 0xFF;
                        const double deq = static_cast<double>(blk.d) * static_cast<int8_t>(w);
                        const double ref = static_cast<double>(got[static_cast<size_t>(t) * QROW + b * 32 + i]);
                        worst_q8 = std::max(worst_q8, std::fabs(deq - ref) / std::max(static_cast<double>(blk.d), 1e-30));
                    }
                }
            }

            // Row p+1 is token 1's own key: poisoning it must not move token 0 at all.
            const std::vector<float> first_run(got.begin(), got.begin() + QROW);
            const size_t tail = static_cast<size_t>(pos + 1) * ROW;
            for (int32_t i = 0; i < ROW; ++i) {
                h_k[tail + i] = fp32_to_fp16((i & 1) ? 3.0f : -3.0f);
                h_v[tail + i] = fp32_to_fp16((i & 1) ? -2.0f : 2.0f);
            }
            run(pos);
            if (std::memcmp(first_run.data(), got.data(), QROW * sizeof(float)) != 0) indep_ok = false;
        }
        std::printf("  worst relative error %.3e (gate 1e-5), worst q8 error %.3f steps (gate 0.5), "
                    "token0 independent of row p+1: %s\n",
                    worst_rel, worst_q8, indep_ok ? "yes" : "NO");
        all_ok &= (worst_rel <= 1e-5) && (worst_q8 <= 0.5 + 1e-6) && indep_ok;
        sycl::free(d_q0, q); sycl::free(d_q1, q); sycl::free(d_g0, q); sycl::free(d_g1, q);
        sycl::free(d_k, q); sycl::free(d_v, q); sycl::free(d_po, q); sycl::free(d_pml, q);
        sycl::free(d_out, q); sycl::free(d_oq8, q); sycl::free(d_pos, q);
    }

    // ---------------------------------------------------------------------------
    // GPU block selection: exactly the host rule (largest score first, lower block id on equal
    // scores, output ascending) plus the position list, on random and on tied scores.
    // ---------------------------------------------------------------------------
    {
        std::printf("\n=== QSA GPU block selection vs the host rule (top-512 up to 256K, ties) ===\n");
        const int32_t nvs[] = {513, 1000, 2048, 4095, 4096, 4097, 5375, 8651, 16384, 16385, 32768, 65535, 65536};
        constexpr int32_t MAX_NV = 65536;
        float *    d_sc  = sycl::malloc_device<float>(MAX_NV, q);
        int32_t * d_blk = sycl::malloc_device<int32_t>(IDX_TOP_BLOCKS, q);
        int32_t * d_pos = sycl::malloc_device<int32_t>(gpu::QSA_SEL_MAX, q);
        int32_t * d_ns  = sycl::malloc_device<int32_t>(1, q);
        int32_t * d_p   = sycl::malloc_device<int32_t>(1, q);
        std::mt19937 rng(4242);
        std::uniform_real_distribution<float> ud(-1.0f, 1.0f);
        for (int mode = 0; mode < 4; ++mode) {
            for (int32_t nv : nvs) {
                // mode 0: distinct random scores; mode 1: heavy ties (quantised to 64 levels);
                // mode 2: all scores equal (every tie resolves to the lowest block ids).
                // mode 3: a small bucket straddles the cutoff, with both signs of zero.
                std::vector<float> sc(nv);
                for (int32_t b = 0; b < nv; ++b) {
                    if (mode == 3) {
                        const int32_t rank = (b + nv / 3) % nv;
                        if (rank < IDX_TOP_BLOCKS - 5) sc[b] = 1.0f;
                        else if (rank < IDX_TOP_BLOCKS + 8) sc[b] = (b % 2) ? -0.0f : 0.0f;
                        else sc[b] = -1.0f;
                    } else {
                        sc[b] = (mode == 0) ? ud(rng) : ((mode == 1) ? std::round(ud(rng) * 16.0f) / 16.0f : 0.25f);
                    }
                }
                // The kernel derives nv from pos: pos + 1 = nv * 4 + n_tail.
                const int32_t n_tail = (mode == 2) ? 0 : (nv % 3);
                const int32_t pos    = nv * IDX_KPOOL + n_tail - 1;
                std::vector<int32_t> ref_blk(nv);
                for (int32_t b = 0; b < nv; ++b) ref_blk[b] = b;
                std::partial_sort(ref_blk.begin(), ref_blk.begin() + IDX_TOP_BLOCKS, ref_blk.end(),
                                  [&](int32_t a, int32_t b) {
                                      if (sc[a] != sc[b]) return sc[a] > sc[b];
                                      return a < b;
                                  });
                std::sort(ref_blk.begin(), ref_blk.begin() + IDX_TOP_BLOCKS);
                q.memcpy(d_sc, sc.data(), sc.size() * sizeof(float));
                q.memcpy(d_p, &pos, sizeof(int32_t));
                gpu::launch_qsa_select_blocks_t1(q, d_sc, d_blk, d_pos, d_ns, 0, d_p);
                std::vector<int32_t> got_blk(IDX_TOP_BLOCKS), got_pos(gpu::QSA_SEL_MAX);
                int32_t got_ns = 0;
                q.memcpy(got_blk.data(), d_blk, got_blk.size() * sizeof(int32_t));
                q.memcpy(got_pos.data(), d_pos, got_pos.size() * sizeof(int32_t));
                q.memcpy(&got_ns, d_ns, sizeof(int32_t));
                q.wait_and_throw();
                bool ok = (got_ns == IDX_TOP_BLOCKS * IDX_KPOOL + n_tail);
                for (int32_t i = 0; ok && i < IDX_TOP_BLOCKS; ++i) ok = ok && (got_blk[i] == ref_blk[i]);
                for (int32_t i = 0; ok && i < got_ns; ++i) {
                    const int32_t want = (i < IDX_TOP_BLOCKS * IDX_KPOOL)
                        ? ref_blk[i / IDX_KPOOL] * IDX_KPOOL + (i % IDX_KPOOL)
                        : nv * IDX_KPOOL + (i - IDX_TOP_BLOCKS * IDX_KPOOL);
                    ok = ok && (got_pos[i] == want);
                }
                char label[96];
                std::snprintf(label, sizeof(label), "QSA select nv=%d (mode %d, n_tail=%d)", nv, mode, n_tail);
                if (!ok) {
                    std::printf("  [FAIL] %s: n_sel=%d (want %d)\n", label, got_ns, IDX_TOP_BLOCKS * IDX_KPOOL + n_tail);
                    for (int32_t i = 0; i < IDX_TOP_BLOCKS && i < 8; ++i) {
                        std::printf("      rank %d: got %d want %d\n", i, got_blk[i], ref_blk[i]);
                    }
                } else {
                    std::printf("  [ok] %s\n", label);
                }
                all_ok = all_ok && ok;
            }
        }
        // The dense case (nv <= 512): the identity list 0..pos.
        {
            const int32_t pos = 2050;
            q.memcpy(d_p, &pos, sizeof(int32_t));
            gpu::launch_qsa_select_blocks_t1(q, d_sc, d_blk, d_pos, d_ns, 0, d_p);
            std::vector<int32_t> got_pos(gpu::QSA_SEL_MAX);
            int32_t got_ns = 0;
            q.memcpy(got_pos.data(), d_pos, got_pos.size() * sizeof(int32_t));
            q.memcpy(&got_ns, d_ns, sizeof(int32_t));
            q.wait_and_throw();
            bool ok = (got_ns == pos + 1);
            for (int32_t i = 0; ok && i < pos + 1; ++i) ok = ok && (got_pos[i] == i);
            std::printf("  %s QSA select dense identity list (pos=%d, n_sel=%d)\n", ok ? "[ok]" : "[FAIL]", pos, got_ns);
            all_ok = all_ok && ok;
        }
        sycl::free(d_sc, q); sycl::free(d_blk, q); sycl::free(d_pos, q); sycl::free(d_ns, q); sycl::free(d_p, q);
    }

    // ---------------------------------------------------------------------------
    // Sparse decode attention over a position list vs a plain CPU reference.
    // ---------------------------------------------------------------------------
    {
        std::printf("\n=== QSA sparse decode attention over a position list vs a plain CPU reference ===\n");
        constexpr int32_t ROW        = N_KV_HEADS * HEAD_DIM;
        constexpr int32_t STAGE_ROWS = 2100;
        constexpr int32_t PART_ROWS  = N_KV_HEADS * gpu::QSA_SPARSE_SPLITS * GQA_GROUP;
        std::mt19937 rng(777);
        std::normal_distribution<float> nd(0.0f, 1.0f);
        std::vector<float> h_q(N_Q_HEADS * HEAD_DIM), h_gate(N_Q_HEADS * HEAD_DIM);
        std::vector<float> h_k(static_cast<size_t>(STAGE_ROWS) * ROW), h_v(h_k.size());
        for (auto & x : h_q) x = nd(rng);
        for (auto & x : h_gate) x = 2.0f * nd(rng);
        for (auto & x : h_k) x = nd(rng);
        for (auto & x : h_v) x = nd(rng);
        std::vector<uint16_t> h_k16(h_k.size()), h_v16(h_v.size());
        for (size_t i = 0; i < h_k.size(); ++i) {
            h_k16[i] = gpu::float_to_f16_bits(h_k[i]);
            h_v16[i] = gpu::float_to_f16_bits(h_v[i]);
        }
        auto row_f16 = [&](int32_t p, int32_t i, bool is_k) {
            const uint16_t bits = is_k ? h_k16[static_cast<size_t>(p) * ROW + i]
                                       : h_v16[static_cast<size_t>(p) * ROW + i];
            return static_cast<float>(sycl::bit_cast<sycl::half>(bits));
        };
        const float kq_scale = 1.0f / std::sqrt(static_cast<float>(HEAD_DIM));
        auto reference = [&](const std::vector<int32_t> & sel, std::vector<float> & ref) {
            ref.assign(static_cast<size_t>(N_Q_HEADS) * HEAD_DIM, 0.0f);
            std::vector<double> sc(sel.size());
            for (int32_t h = 0; h < N_Q_HEADS; ++h) {
                const int32_t kvh = h / GQA_GROUP;
                double m = -1e300;
                for (size_t j = 0; j < sel.size(); ++j) {
                    double dot = 0.0;
                    for (int32_t d = 0; d < HEAD_DIM; ++d) {
                        dot += static_cast<double>(h_q[static_cast<size_t>(h) * HEAD_DIM + d]) *
                               row_f16(sel[j], kvh * HEAD_DIM + d, true);
                    }
                    sc[j] = dot * kq_scale;
                    m = std::max(m, sc[j]);
                }
                double l = 0.0;
                for (size_t j = 0; j < sel.size(); ++j) { sc[j] = std::exp(sc[j] - m); l += sc[j]; }
                for (int32_t d = 0; d < HEAD_DIM; ++d) {
                    double o = 0.0;
                    for (size_t j = 0; j < sel.size(); ++j) o += sc[j] * row_f16(sel[j], kvh * HEAD_DIM + d, false);
                    const double g = 1.0 / (1.0 + std::exp(-static_cast<double>(h_gate[static_cast<size_t>(h) * HEAD_DIM + d])));
                    ref[static_cast<size_t>(h) * HEAD_DIM + d] = static_cast<float>(o / l * g);
                }
            }
        };
        uint16_t * d_k = sycl::malloc_device<uint16_t>(h_k16.size(), q);
        uint16_t * d_v = sycl::malloc_device<uint16_t>(h_v16.size(), q);
        float * d_q    = sycl::malloc_device<float>(h_q.size(), q);
        float * d_gate = sycl::malloc_device<float>(h_gate.size(), q);
        float * d_out  = sycl::malloc_device<float>(h_q.size(), q);
        float * d_po   = sycl::malloc_device<float>(static_cast<size_t>(PART_ROWS) * HEAD_DIM, q);
        float * d_pml  = sycl::malloc_device<float>(static_cast<size_t>(PART_ROWS) * 2, q);
        int32_t * d_sel = sycl::malloc_device<int32_t>(gpu::QSA_SEL_MAX, q);
        int32_t * d_ns  = sycl::malloc_device<int32_t>(1, q);
        gpu::QsaKvSource source{};
        source.k_stage = d_k;
        source.v_stage = d_v;
        q.memcpy(d_k, h_k16.data(), h_k16.size() * sizeof(uint16_t));
        q.memcpy(d_v, h_v16.data(), h_v16.size() * sizeof(uint16_t));
        q.memcpy(d_q, h_q.data(), h_q.size() * sizeof(float));
        q.memcpy(d_gate, h_gate.data(), h_gate.size() * sizeof(float));
        q.wait_and_throw();
        const int32_t n_sels[] = {1, 17, 1023, 1024, 1025, 2048, 2051};
        std::vector<float> got(h_q.size()), ref;
        for (int32_t n_sel : n_sels) {
            // A scattered list: every third position, wrapped, so the gather is exercised.
            std::vector<int32_t> sel(n_sel);
            for (int32_t i = 0; i < n_sel; ++i) sel[i] = (i * 3) % STAGE_ROWS;
            // Make the list a set (the kernel does not care, but the reference must not
            // double count): use a stride that is coprime with STAGE_ROWS when possible.
            const int32_t stride = (n_sel == 17) ? 1000 : 3;
            for (int32_t i = 0; i < n_sel; ++i) sel[i] = (i * stride) % STAGE_ROWS;
            q.memcpy(d_sel, sel.data(), sel.size() * sizeof(int32_t));
            q.memcpy(d_ns, &n_sel, sizeof(int32_t));
            gpu::launch_qsa_sparse_attn<1>(q, d_q, nullptr, source, d_sel, d_ns, d_po, d_pml);
            gpu::launch_qsa_sparse_merge<1>(q, d_po, d_pml, d_gate, nullptr, d_out, nullptr);
            q.memcpy(got.data(), d_out, got.size() * sizeof(float));
            q.wait_and_throw();
            reference(sel, ref);
            char label[64];
            std::snprintf(label, sizeof(label), "QSA sparse attention n_sel=%d", n_sel);
            const bool ok = check_pass(label, compare_f32(ref.data(), got.data(), got.size()), 0.999999, 1e-4);
            all_ok = all_ok && ok;
        }
        sycl::free(d_k, q); sycl::free(d_v, q); sycl::free(d_q, q); sycl::free(d_gate, q);
        sycl::free(d_out, q); sycl::free(d_po, q); sycl::free(d_pml, q);
        sycl::free(d_sel, q); sycl::free(d_ns, q);
    }

    // ---------------------------------------------------------------------------
    // T=2 256K indexer score + radix top-512 + hybrid VRAM/pinned-host/cur_kv sparse verify attention
    // ---------------------------------------------------------------------------
    {
        std::printf("\n=== QSA T=2 256K indexer + radix select + hybrid VRAM/pinned-host sparse verify attention ===\n");
        constexpr int32_t MAX_NV = DEFAULT_MAX_CTX / IDX_KPOOL;
        // Only the second query can see the final complete block at the context limit.
        const int32_t pos_pair[2] = {DEFAULT_MAX_CTX - 2, DEFAULT_MAX_CTX - 1};
        std::mt19937 rng(20261207);
        std::normal_distribution<float> nd(0.0f, 1.0f);
        std::vector<float> h_iq(2 * IDX_HEADS * IDX_DIM);
        for (auto & x : h_iq) x = nd(rng);
        std::vector<uint16_t> h_pk(static_cast<size_t>(MAX_NV) * IDX_DIM);
        for (size_t i = 0; i < h_pk.size(); ++i) h_pk[i] = gpu::float_to_f16_bits(nd(rng) * 0.5f);

        float * d_iq   = sycl::malloc_device<float>(h_iq.size(), q);
        uint16_t * d_pk = sycl::malloc_device<uint16_t>(h_pk.size(), q);
        float * d_sc   = sycl::malloc_device<float>(static_cast<size_t>(2) * MAX_NV, q);
        int32_t * d_blk = sycl::malloc_device<int32_t>(2 * IDX_TOP_BLOCKS, q);
        int32_t * d_sel = sycl::malloc_device<int32_t>(2 * gpu::QSA_SEL_MAX, q);
        int32_t * d_ns  = sycl::malloc_device<int32_t>(2, q);
        int32_t * d_pp  = sycl::malloc_device<int32_t>(2, q);
        q.memcpy(d_iq, h_iq.data(), h_iq.size() * sizeof(float));
        q.memcpy(d_pk, h_pk.data(), h_pk.size() * sizeof(uint16_t));
        q.memcpy(d_pp, pos_pair, sizeof(pos_pair));
        gpu::launch_qsa_indexer_score_t2(q, d_iq, d_pk, d_sc, MAX_NV, MAX_NV, d_pp);
        gpu::launch_qsa_select_blocks_radix<2>(q, d_sc, MAX_NV, d_blk, d_sel, d_ns, 0, d_pp);
        std::vector<float> got_sc(static_cast<size_t>(2) * MAX_NV);
        std::vector<int32_t> got_sel(2 * gpu::QSA_SEL_MAX);
        int32_t got_ns[2] = {};
        q.memcpy(got_sc.data(), d_sc, got_sc.size() * sizeof(float));
        q.memcpy(got_sel.data(), d_sel, got_sel.size() * sizeof(int32_t));
        q.memcpy(got_ns, d_ns, sizeof(got_ns));
        q.wait_and_throw();

        const float idx_scale = 1.0f / std::sqrt(static_cast<float>(IDX_DIM));
        for (int t = 0; t < 2; ++t) {
            const int32_t nv = (pos_pair[t] + 1) / IDX_KPOOL;
            const int32_t n_tail = (pos_pair[t] + 1) % IDX_KPOOL;
            std::vector<float> ref_sc(nv);
            for (int32_t b = 0; b < nv; ++b) {
                float sum = 0.0f;
                for (int h = 0; h < IDX_HEADS; ++h) {
                    float dot = 0.0f;
                    for (int d = 0; d < IDX_DIM; ++d) {
                        const float kv = static_cast<float>(sycl::bit_cast<sycl::half>(h_pk[static_cast<size_t>(b) * IDX_DIM + d]));
                        dot += h_iq[(t * IDX_HEADS + h) * IDX_DIM + d] * kv;
                    }
                    if (dot > 0.0f) sum += dot;
                }
                ref_sc[b] = sum * idx_scale;
            }
            char lbl[96];
            std::snprintf(lbl, sizeof(lbl), "QSA T=2 256K indexer score tok=%d (nv=%d)", t, nv);
            all_ok = all_ok && check_pass(lbl, compare_f32(ref_sc.data(), got_sc.data() + static_cast<size_t>(t) * MAX_NV, nv), 0.999999, 1e-4);

            // Check radix selection matches CPU partial_sort on the exact GPU score array.
            const float * gsc = got_sc.data() + static_cast<size_t>(t) * MAX_NV;
            std::vector<int32_t> ref_blk(nv);
            for (int32_t b = 0; b < nv; ++b) ref_blk[b] = b;
            std::partial_sort(ref_blk.begin(), ref_blk.begin() + IDX_TOP_BLOCKS, ref_blk.end(),
                              [&](int32_t a, int32_t b) { return (gsc[a] != gsc[b]) ? (gsc[a] > gsc[b]) : (a < b); });
            std::sort(ref_blk.begin(), ref_blk.begin() + IDX_TOP_BLOCKS);
            const int32_t want_ns = IDX_TOP_BLOCKS * IDX_KPOOL + n_tail;
            bool sel_ok = (got_ns[t] == want_ns);
            const int32_t * gsel = got_sel.data() + static_cast<size_t>(t) * gpu::QSA_SEL_MAX;
            for (int32_t i = 0; sel_ok && i < want_ns; ++i) {
                const int32_t want = (i < IDX_TOP_BLOCKS * IDX_KPOOL)
                    ? ref_blk[i / IDX_KPOOL] * IDX_KPOOL + (i % IDX_KPOOL)
                    : nv * IDX_KPOOL + (i - IDX_TOP_BLOCKS * IDX_KPOOL);
                sel_ok = sel_ok && (gsel[i] == want);
            }
            std::printf("  %s QSA T=2 256K radix select tok=%d (n_sel=%d)\n", sel_ok ? "[ok]" : "[FAIL]", t, got_ns[t]);
            all_ok = all_ok && sel_ok;
        }
        q.memset(d_sel, 0xff, 2 * gpu::QSA_SEL_MAX * sizeof(int32_t));
        q.memset(d_ns, 0, 2 * sizeof(int32_t));
        gpu::launch_qsa_select_blocks_radix<0>(q, d_sc, MAX_NV, d_blk, d_sel, d_ns, pos_pair[0], nullptr, 2);
        std::vector<int32_t> prefill_sel(got_sel.size());
        int32_t prefill_ns[2] = {};
        q.memcpy(prefill_sel.data(), d_sel, prefill_sel.size() * sizeof(int32_t));
        q.memcpy(prefill_ns, d_ns, sizeof(prefill_ns)).wait_and_throw();
        for (int token = 0; token < 2; ++token) {
            const size_t offset = token * gpu::QSA_SEL_MAX;
            const bool matched = prefill_ns[token] == got_ns[token] &&
                std::equal(got_sel.begin() + offset, got_sel.begin() + offset + got_ns[token], prefill_sel.begin() + offset);
            std::printf("  %s QSA prefill causal selection token=%d\n", matched ? "[ok]" : "[FAIL]", token);
            all_ok &= matched;
        }
        sycl::free(d_iq, q); sycl::free(d_pk, q); sycl::free(d_sc, q);
        sycl::free(d_blk, q); sycl::free(d_sel, q); sycl::free(d_ns, q); sycl::free(d_pp, q);

        // Hybrid VRAM stage (0..4095) + pinned host pages (4096..12287) + VRAM cur_kv (12288, 12289)
        constexpr int32_t ROW        = N_KV_HEADS * HEAD_DIM;
        constexpr int32_t STAGE_ROWS = KV_PAGE_TOKENS; // 4096
        constexpr int32_t N_PAGES    = 3;              // 0..12287 (page 0 in VRAM stage, pages 1-2 in pinned host)
        constexpr int32_t CUR0       = N_PAGES * KV_PAGE_TOKENS;     // 12288
        constexpr int32_t CUR1       = N_PAGES * KV_PAGE_TOKENS + 1; // 12289
        constexpr int32_t PART_ROWS  = 2 * N_KV_HEADS * gpu::QSA_SPARSE_SPLITS * GQA_GROUP;
        std::vector<float> h_q(2 * N_Q_HEADS * HEAD_DIM), h_gate(2 * N_Q_HEADS * HEAD_DIM);
        for (auto & x : h_q) x = nd(rng);
        for (auto & x : h_gate) x = 2.0f * nd(rng);
        std::vector<uint16_t> h_k_stage(static_cast<size_t>(STAGE_ROWS) * ROW);
        std::vector<uint16_t> h_v_stage(static_cast<size_t>(STAGE_ROWS) * ROW);
        for (size_t i = 0; i < h_k_stage.size(); ++i) {
            h_k_stage[i] = gpu::float_to_f16_bits(nd(rng) * 0.5f);
            h_v_stage[i] = gpu::float_to_f16_bits(nd(rng) * 0.5f);
        }
        uint16_t * hp_k[N_PAGES] = {nullptr, sycl::malloc_host<uint16_t>(static_cast<size_t>(KV_PAGE_TOKENS) * ROW, q),
                                             sycl::malloc_host<uint16_t>(static_cast<size_t>(KV_PAGE_TOKENS) * ROW, q)};
        uint16_t * hp_v[N_PAGES] = {nullptr, sycl::malloc_host<uint16_t>(static_cast<size_t>(KV_PAGE_TOKENS) * ROW, q),
                                             sycl::malloc_host<uint16_t>(static_cast<size_t>(KV_PAGE_TOKENS) * ROW, q)};
        for (int pg = 1; pg < N_PAGES; ++pg) {
            for (size_t i = 0; i < static_cast<size_t>(KV_PAGE_TOKENS) * ROW; ++i) {
                hp_k[pg][i] = gpu::float_to_f16_bits(nd(rng) * 0.5f);
                hp_v[pg][i] = gpu::float_to_f16_bits(nd(rng) * 0.5f);
            }
        }
        std::vector<uint16_t> h_ck0(ROW), h_cv0(ROW), h_ck1(ROW), h_cv1(ROW);
        for (int i = 0; i < ROW; ++i) {
            h_ck0[i] = gpu::float_to_f16_bits(nd(rng) * 0.5f); h_cv0[i] = gpu::float_to_f16_bits(nd(rng) * 0.5f);
            h_ck1[i] = gpu::float_to_f16_bits(nd(rng) * 0.5f); h_cv1[i] = gpu::float_to_f16_bits(nd(rng) * 0.5f);
        }

        uint16_t * d_ks = sycl::malloc_device<uint16_t>(h_k_stage.size(), q);
        uint16_t * d_vs = sycl::malloc_device<uint16_t>(h_v_stage.size(), q);
        const uint16_t ** d_kp = sycl::malloc_device<const uint16_t *>(N_PAGES, q);
        const uint16_t ** d_vp = sycl::malloc_device<const uint16_t *>(N_PAGES, q);
        uint16_t * d_ck0 = sycl::malloc_device<uint16_t>(ROW, q);
        uint16_t * d_cv0 = sycl::malloc_device<uint16_t>(ROW, q);
        uint16_t * d_ck1 = sycl::malloc_device<uint16_t>(ROW, q);
        uint16_t * d_cv1 = sycl::malloc_device<uint16_t>(ROW, q);
        int32_t * d_cpos = sycl::malloc_device<int32_t>(2, q);
        const int32_t cpos[2] = {CUR0, CUR1};
        q.memcpy(d_ks, h_k_stage.data(), h_k_stage.size() * sizeof(uint16_t));
        q.memcpy(d_vs, h_v_stage.data(), h_v_stage.size() * sizeof(uint16_t));
        const uint16_t * h_kp_tbl[N_PAGES] = {hp_k[0], hp_k[1], hp_k[2]};
        const uint16_t * h_vp_tbl[N_PAGES] = {hp_v[0], hp_v[1], hp_v[2]};
        q.memcpy(d_kp, h_kp_tbl, sizeof(h_kp_tbl));
        q.memcpy(d_vp, h_vp_tbl, sizeof(h_vp_tbl));
        q.memcpy(d_ck0, h_ck0.data(), ROW * sizeof(uint16_t));
        q.memcpy(d_cv0, h_cv0.data(), ROW * sizeof(uint16_t));
        q.memcpy(d_ck1, h_ck1.data(), ROW * sizeof(uint16_t));
        q.memcpy(d_cv1, h_cv1.data(), ROW * sizeof(uint16_t));
        q.memcpy(d_cpos, cpos, sizeof(cpos));

        std::vector<int32_t> h_sel(2 * gpu::QSA_SEL_MAX, 0);
        const int32_t h_ns[2] = {2049, 2050};
        for (int t = 0; t < 2; ++t) {
            int32_t * dst = h_sel.data() + static_cast<size_t>(t) * gpu::QSA_SEL_MAX;
            for (int i = 0; i < 2048; ++i) dst[i] = (i * 5 + t * 3) % (N_PAGES * KV_PAGE_TOKENS);
            dst[2048] = CUR0;
            if (t == 1) dst[2049] = CUR1;
        }
        float * d_qt   = sycl::malloc_device<float>(h_q.size(), q);
        float * d_gt   = sycl::malloc_device<float>(h_gate.size(), q);
        float * d_ot   = sycl::malloc_device<float>(h_q.size(), q);
        float * d_pot  = sycl::malloc_device<float>(static_cast<size_t>(PART_ROWS) * HEAD_DIM, q);
        float * d_pmlt = sycl::malloc_device<float>(static_cast<size_t>(PART_ROWS) * 2, q);
        int32_t * d_st = sycl::malloc_device<int32_t>(h_sel.size(), q);
        int32_t * d_nt = sycl::malloc_device<int32_t>(2, q);
        q.memcpy(d_qt, h_q.data(), h_q.size() * sizeof(float));
        q.memcpy(d_gt, h_gate.data(), h_gate.size() * sizeof(float));
        q.memcpy(d_st, h_sel.data(), h_sel.size() * sizeof(int32_t));
        q.memcpy(d_nt, h_ns, sizeof(h_ns));
        q.wait_and_throw();

        gpu::QsaKvSource kv{};
        kv.k_stage = d_ks; kv.v_stage = d_vs; kv.stage_rows = STAGE_ROWS;
        kv.k_pages = d_kp; kv.v_pages = d_vp;
        kv.cur_n = 2; kv.cur_pos_dev = d_cpos;
        kv.cur_k0 = d_ck0; kv.cur_v0 = d_cv0; kv.cur_k1 = d_ck1; kv.cur_v1 = d_cv1;
        gpu::launch_qsa_sparse_attn<2>(
            q, d_qt, d_qt + N_Q_HEADS * HEAD_DIM, kv, d_st, d_nt, d_pot, d_pmlt);
        std::vector<float> got_t2(h_q.size()), ref_merge(h_q.size());
        std::vector<gpu::BlockQ8_1> got_quant(h_q.size() / 32), ref_quant(got_quant.size());
        auto * d_quant = sycl::malloc_device<gpu::BlockQ8_1>(got_quant.size(), q);
        const size_t quant_bytes = got_quant.size() * sizeof(gpu::BlockQ8_1);
        gpu::launch_qsa_sparse_merge<2>(
            q, d_pot, d_pmlt, d_gt, d_gt + N_Q_HEADS * HEAD_DIM, d_ot, d_quant);
        q.memcpy(got_t2.data(), d_ot, got_t2.size() * sizeof(float)).wait_and_throw();
        q.memcpy(got_quant.data(), d_quant, quant_bytes).wait_and_throw();
        gpu::launch_qsa_verify_attn_merge_t2<gpu::QSA_SPARSE_SPLITS>(
            q, d_pot, d_pmlt, d_gt, d_gt + N_Q_HEADS * HEAD_DIM, d_ot, d_quant);
        q.memcpy(ref_merge.data(), d_ot, ref_merge.size() * sizeof(float)).wait_and_throw();
        q.memcpy(ref_quant.data(), d_quant, quant_bytes).wait_and_throw();
        sycl::free(d_quant, q);
        const bool merge_ok = std::memcmp(got_t2.data(), ref_merge.data(), got_t2.size() * sizeof(float)) == 0 &&
                              std::memcmp(got_quant.data(), ref_quant.data(), quant_bytes) == 0;
        std::printf("  %s QSA sparse merge FP32 and Q8_1 bit equality\n", merge_ok ? "[ok]" : "[FAIL]");
        all_ok &= merge_ok;
        gpu::launch_qsa_sparse_attn<0, 16>(q, d_qt, nullptr, kv, d_st, d_nt, d_pot, d_pmlt, 2);
        gpu::launch_qsa_sparse_merge<0, 16>(q, d_pot, d_pmlt, d_gt, nullptr, d_ot, nullptr, 2);
        std::vector<float> prefill_out(h_q.size());
        q.memcpy(prefill_out.data(), d_ot, prefill_out.size() * sizeof(float)).wait_and_throw();
        all_ok &= check_pass("QSA batched prefill vs two-row verify",
            compare_f32(got_t2.data(), prefill_out.data(), prefill_out.size()), 0.999999, 1e-4);

        auto get_kv_ref = [&](int32_t p, int32_t idx, bool is_k) -> float {
            uint16_t bits = 0;
            if (p == CUR0) bits = is_k ? h_ck0[idx] : h_cv0[idx];
            else if (p == CUR1) bits = is_k ? h_ck1[idx] : h_cv1[idx];
            else if (p < STAGE_ROWS) bits = is_k ? h_k_stage[static_cast<size_t>(p) * ROW + idx]
                                                 : h_v_stage[static_cast<size_t>(p) * ROW + idx];
            else {
                const int32_t pg = p / KV_PAGE_TOKENS, off = p % KV_PAGE_TOKENS;
                bits = is_k ? hp_k[pg][static_cast<size_t>(off) * ROW + idx]
                            : hp_v[pg][static_cast<size_t>(off) * ROW + idx];
            }
            return static_cast<float>(sycl::bit_cast<sycl::half>(bits));
        };
        const float kq_scale = 1.0f / std::sqrt(static_cast<float>(HEAD_DIM));
        std::vector<float> refs_t2[2];
        for (int t = 0; t < 2; ++t) {
            std::vector<float> ref(N_Q_HEADS * HEAD_DIM, 0.0f);
            const int32_t ns = h_ns[t];
            const int32_t * sp = h_sel.data() + static_cast<size_t>(t) * gpu::QSA_SEL_MAX;
            std::vector<double> sc(ns);
            for (int32_t h = 0; h < N_Q_HEADS; ++h) {
                const int32_t kvh = h / GQA_GROUP;
                double m = -1e300;
                for (int32_t j = 0; j < ns; ++j) {
                    double dot = 0.0;
                    for (int32_t d = 0; d < HEAD_DIM; ++d) {
                        dot += static_cast<double>(h_q[(t * N_Q_HEADS + h) * HEAD_DIM + d]) *
                               get_kv_ref(sp[j], kvh * HEAD_DIM + d, true);
                    }
                    sc[j] = dot * kq_scale;
                    m = std::max(m, sc[j]);
                }
                double l = 0.0;
                for (int32_t j = 0; j < ns; ++j) { sc[j] = std::exp(sc[j] - m); l += sc[j]; }
                for (int32_t d = 0; d < HEAD_DIM; ++d) {
                    double o = 0.0;
                    for (int32_t j = 0; j < ns; ++j) o += sc[j] * get_kv_ref(sp[j], kvh * HEAD_DIM + d, false);
                    const double g = 1.0 / (1.0 + std::exp(-static_cast<double>(h_gate[(t * N_Q_HEADS + h) * HEAD_DIM + d])));
                    ref[static_cast<size_t>(h) * HEAD_DIM + d] = static_cast<float>(o / l * g);
                }
            }
            char lbl[96];
            std::snprintf(lbl, sizeof(lbl), "QSA T=2 hybrid sparse attn tok=%d (n_sel=%d)", t, ns);
            all_ok = all_ok && check_pass(lbl, compare_f32(ref.data(), got_t2.data() + static_cast<size_t>(t) * N_Q_HEADS * HEAD_DIM, ref.size()), 0.999999, 1e-4);
            refs_t2[t] = std::move(ref);
        }

        // Check sparse attention without and with the host-page block
        // cache. The cache is small (64 blocks = 8 sets) so sets overflow, ways get evicted and
        // part of the rows still come from the host pages; pass 2 reuses what pass 1 cached.
        {
            constexpr int32_t HC_BLOCKS = 64;
            constexpr int32_t BLK_ROWS = IDX_KPOOL * ROW;
            uint16_t * d_hck = sycl::malloc_device<uint16_t>(static_cast<size_t>(HC_BLOCKS) * BLK_ROWS, q);
            uint16_t * d_hcv = sycl::malloc_device<uint16_t>(static_cast<size_t>(HC_BLOCKS) * BLK_ROWS, q);
            int32_t * d_hct = sycl::malloc_device<int32_t>(2 * HC_BLOCKS, q);
            int32_t * d_sb  = sycl::malloc_device<int32_t>(2 * IDX_TOP_BLOCKS, q);
            q.memset(d_hct, 0xFF, 2 * HC_BLOCKS * sizeof(int32_t));
            // Selected blocks per token: the distinct host blocks of its position list (up to 512).
            std::vector<int32_t> h_sb(2 * IDX_TOP_BLOCKS, 0);
            for (int t = 0; t < 2; ++t) {
                int32_t n = 0, last = -1;
                const int32_t * sp = h_sel.data() + static_cast<size_t>(t) * gpu::QSA_SEL_MAX;
                for (int32_t j = 0; j < h_ns[t] && n < IDX_TOP_BLOCKS; ++j) {
                    const int32_t b = sp[j] / IDX_KPOOL;
                    if (sp[j] < STAGE_ROWS || sp[j] >= CUR0 || b == last) continue;
                    h_sb[static_cast<size_t>(t) * IDX_TOP_BLOCKS + n++] = last = b;
                }
            }
            q.memcpy(d_sb, h_sb.data(), h_sb.size() * sizeof(int32_t)).wait_and_throw();
            for (int pass = 0; pass < 3; ++pass) {
                gpu::QsaKvSource kc = kv;
                if (pass > 0) {
                    kc.cache_k = d_hck; kc.cache_v = d_hcv; kc.cache_tags = d_hct; kc.cache_blocks = HC_BLOCKS;
                    gpu::launch_qsa_host_cache_fill<2>(q, d_sb, d_cpos, kc, d_hck, d_hcv, d_hct);
                }
                q.memset(d_ot, 0, h_q.size() * sizeof(float));
                gpu::launch_qsa_sparse_attn<2>(q, d_qt, d_qt + N_Q_HEADS * HEAD_DIM, kc, d_st, d_nt, d_pot, d_pmlt);
                gpu::launch_qsa_sparse_merge<2>(q, d_pot, d_pmlt, d_gt, d_gt + N_Q_HEADS * HEAD_DIM, d_ot, nullptr);
                std::vector<float> got(h_q.size());
                q.memcpy(got.data(), d_ot, got.size() * sizeof(float)).wait_and_throw();
                for (int t = 0; t < 2; ++t) {
                    char lbl[96];
                    std::snprintf(lbl, sizeof(lbl), "QSA T=2 sparse attn %s tok=%d",
                                  pass == 0 ? "no cache" : pass == 1 ? "cache fill" : "cache reuse", t);
                    all_ok = all_ok && check_pass(lbl, compare_f32(refs_t2[t].data(), got.data() + static_cast<size_t>(t) * N_Q_HEADS * HEAD_DIM, refs_t2[t].size()), 0.999999, 1e-4);
                }
            }
            // Every valid way must hold an exact copy of its host block.
            std::vector<int32_t> tags(HC_BLOCKS);
            std::vector<uint16_t> ck(static_cast<size_t>(HC_BLOCKS) * BLK_ROWS), cv(ck.size());
            q.memcpy(tags.data(), d_hct, HC_BLOCKS * sizeof(int32_t));
            q.memcpy(ck.data(), d_hck, ck.size() * sizeof(uint16_t));
            q.memcpy(cv.data(), d_hcv, cv.size() * sizeof(uint16_t));
            q.wait_and_throw();
            int32_t valid = 0;
            bool copy_ok = true;
            for (int32_t w = 0; w < HC_BLOCKS; ++w) {
                if (tags[w] < 0) continue;
                ++valid;
                const int32_t first = tags[w] * IDX_KPOOL;
                const int32_t pg = first / KV_PAGE_TOKENS, off = first % KV_PAGE_TOKENS;
                copy_ok = copy_ok && ((w / gpu::QSA_HCACHE_WAYS) == (tags[w] & (HC_BLOCKS / gpu::QSA_HCACHE_WAYS - 1)));
                copy_ok = copy_ok && pg >= 1 && pg < N_PAGES &&
                          std::memcmp(ck.data() + static_cast<size_t>(w) * BLK_ROWS, hp_k[pg] + static_cast<size_t>(off) * ROW, BLK_ROWS * sizeof(uint16_t)) == 0 &&
                          std::memcmp(cv.data() + static_cast<size_t>(w) * BLK_ROWS, hp_v[pg] + static_cast<size_t>(off) * ROW, BLK_ROWS * sizeof(uint16_t)) == 0;
            }
            copy_ok = copy_ok && valid == HC_BLOCKS;
            std::printf("  %s QSA host block cache contents (valid ways=%d/%d)\n", copy_ok ? "[ok]" : "[FAIL]", valid, HC_BLOCKS);
            all_ok = all_ok && copy_ok;
            sycl::free(d_hck, q); sycl::free(d_hcv, q); sycl::free(d_hct, q); sycl::free(d_sb, q);
        }
        for (int pg = 1; pg < N_PAGES; ++pg) { sycl::free(hp_k[pg], q); sycl::free(hp_v[pg], q); }
        sycl::free(d_ks, q); sycl::free(d_vs, q); sycl::free(d_kp, q); sycl::free(d_vp, q);
        sycl::free(d_ck0, q); sycl::free(d_cv0, q); sycl::free(d_ck1, q); sycl::free(d_cv1, q);
        sycl::free(d_cpos, q); sycl::free(d_qt, q); sycl::free(d_gt, q); sycl::free(d_ot, q);
        sycl::free(d_pot, q); sycl::free(d_pmlt, q); sycl::free(d_st, q); sycl::free(d_nt, q);
    }

    return all_ok ? 0 : 1;
}
