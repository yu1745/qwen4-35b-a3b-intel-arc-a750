#include "gguf_loader.hpp"
#include "quant.hpp"
#include "runtime_env.hpp"
#include "ggml.h"
#include "ggml-cpu.h"

#include <cmath>
#include <cstdio>
#include <cstring>
#include <omp.h>
#include <random>
#include <string>
#include <vector>

using namespace qwen4;

static ggml_type to_ggml_c_type(GGMLType t) {
    return static_cast<ggml_type>(static_cast<uint32_t>(t));
}

static bool verify_tensor(const TensorRef & tr, int64_t row_idx, const std::vector<float> & x, float tol_deq, float tol_dot) {
    const int64_t n_cols = static_cast<int64_t>(tr.ne[0]);
    const size_t row_bytes = (static_cast<size_t>(n_cols) / ggml_type_block_size(tr.type)) * ggml_type_byte_size(tr.type);
    const uint8_t * row_ptr = tr.data + static_cast<size_t>(row_idx) * row_bytes;

    std::vector<float> ours(n_cols), ref(n_cols);
    dequantize_row(tr.type, row_ptr, ours.data(), n_cols);

    const auto * traits = ggml_get_type_traits(to_ggml_c_type(tr.type));
    if (tr.type == GGMLType::F32) {
        std::memcpy(ref.data(), row_ptr, static_cast<size_t>(n_cols) * sizeof(float));
    } else if (traits->to_float) {
        traits->to_float(row_ptr, ref.data(), n_cols);
    } else {
        std::fprintf(stderr, "ggml has no to_float for %s\n", ggml_type_name(tr.type));
        return false;
    }

    double max_err = 0.0;
    for (int64_t i = 0; i < n_cols; ++i) {
        double err = std::abs(static_cast<double>(ours[i]) - static_cast<double>(ref[i]));
        if (err > max_err) max_err = err;
    }

    double ref_dot = 0.0;
    for (int64_t i = 0; i < n_cols; ++i) {
        ref_dot += static_cast<double>(ref[i]) * static_cast<double>(x[i % x.size()]);
    }
    double our_dot = static_cast<double>(vec_dot_f32(tr.type, row_ptr, x.data(), n_cols));
    double dot_err = std::abs(our_dot - ref_dot);

    bool ok = (max_err <= tol_deq) && (dot_err <= tol_dot);
    std::printf("  %-8s %-36s max_deq_err=%.3e  dot_err=%.3e (ref=%.6f our=%.6f) %s\n",
                ggml_type_name(tr.type), tr.name.c_str(), max_err, dot_err, ref_dot, our_dot, ok ? "OK" : "FAIL");
    return ok;
}

static bool verify_ggml_matmul(
        const char * label,
        const void * w_data,
        GGMLType w_type,
        int64_t n_in,
        int64_t n_out,
        const std::vector<float> & x_all,
        int64_t n_tokens,
        float tol) {
    std::vector<float> y_our(static_cast<size_t>(n_tokens) * n_out, 0.0f);
    matmul_f32(w_data, w_type, n_in, n_out, x_all.data(), n_in, y_our.data(), n_out, n_tokens);

    std::vector<uint8_t> buf(32 * 1024 * 1024);
    ggml_init_params gp{buf.size(), buf.data(), false};
    ggml_context * ctx = ggml_init(gp);
    if (!ctx) return false;

    ggml_tensor * t_x = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, n_in, n_tokens);
    std::memcpy(t_x->data, x_all.data(), static_cast<size_t>(n_tokens) * n_in * sizeof(float));

    ggml_tensor * t_w = ggml_new_tensor_2d(ctx, to_ggml_c_type(w_type), n_in, n_out);
    t_w->data = const_cast<void *>(w_data);

    ggml_tensor * t_y = ggml_mul_mat(ctx, t_w, t_x);
    ggml_cgraph * gf = ggml_new_graph(ctx);
    ggml_build_forward_expand(gf, t_y);
    ggml_graph_compute_with_ctx(ctx, gf, omp_get_num_procs());

    const float * y_ref = static_cast<const float *>(t_y->data);
    double max_err = 0.0;
    for (int64_t i = 0; i < n_tokens * n_out; ++i) {
        double err = std::abs(static_cast<double>(y_our[i]) - static_cast<double>(y_ref[i]));
        if (err > max_err) max_err = err;
    }
    ggml_free(ctx);

    bool ok = (max_err <= tol);
    std::printf("  [ggml_mul_mat] %-8s %-28s n_tok=%lld max_err=%.3e %s\n",
                ggml_type_name(w_type), label, static_cast<long long>(n_tokens), max_err, ok ? "OK" : "FAIL");
    return ok;
}

int main(int argc, char ** argv) {
    const std::string model_path = argc > 1 ? argv[1] : model_path_from_env();
    if (model_path.empty()) {
        std::fprintf(stderr, "Usage: %s <model.gguf> (or set QWEN4_MODEL_PATH)\n", argv[0]);
        return 1;
    }

    Qwen4Weights w;
    std::string err;
    if (!load_qwen4_gguf(model_path, w, err)) {
        std::fprintf(stderr, "Load failed: %s\n", err.c_str());
        return 1;
    }
    std::printf("Loaded %zu tensors across %zu shards.\n", w.by_name.size(), w.shards.size());

    std::mt19937 rng(42);
    std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
    std::vector<float> x(8192);
    for (float & v : x) v = dist(rng);

    bool all_ok = true;
    {
        bool exact = true;
        for (int first = 0; first < 256; ++first) {
            float input[256]{};
            input[first] = (first % 2) ? 127.0f : -127.0f;
            if (first < 255) input[255] = -input[first];
            BlockQ8_K block{};
            quantize_row_q8_K(input, &block, 256);
            exact &= block.d == -input[first] / 127.0f && block.qs[first] == -127;
            if (first < 255) exact &= block.qs[255] == 127;
        }
        std::printf("Q8_K first signed peak at every block offset %s\n", exact ? "OK" : "FAIL");
        all_ok &= exact;
    }
    all_ok &= verify_tensor(w.layers[0].hc_attn_norm,        0, x, 1e-6f, 1e-4f); // F32
    all_ok &= verify_tensor(w.layers[1].ple_conv1d,          7, x, 1e-6f, 1e-4f); // F16
    all_ok &= verify_tensor(w.layers[1].ple_key,            13, x, 1e-6f, 1e-3f); // BF16
    all_ok &= verify_tensor(w.layers[0].ssm_out,            17, x, 1e-6f, 1e-3f); // Q8_0
    all_ok &= verify_tensor(w.layers[0].ffn_down_exps,      42, x, 1e-5f, 1e-3f); // Q4_K
    all_ok &= verify_tensor(w.layers[0].attn_qkv_gate,      99, x, 1e-5f, 1e-3f); // Q5_K
    all_ok &= verify_tensor(w.output,                      123, x, 1e-5f, 1e-3f); // Q6_K
    all_ok &= verify_tensor(w.per_layer_token_embd,   12345678, x, 1e-5f, 1e-3f); // IQ4_NL (shard 2 > 1GB offset!)
    all_ok &= verify_tensor(w.layers[0].ffn_gate_exps,      77, x, 1e-5f, 1e-3f); // IQ4_XS

    std::printf("\nChecking quantized-activation matmul_f32 vs ggml_mul_mat:\n");
    std::vector<float> x_mat(5 * 4096);
    for (float & v : x_mat) v = dist(rng);
    for (int64_t nt : {1, 5}) {
        all_ok &= verify_ggml_matmul("ple_key",          w.layers[1].ple_key.data,        GGMLType::BF16,   128,  64, x_mat, nt, 1e-4f);
        all_ok &= verify_ggml_matmul("ssm_out",          w.layers[0].ssm_out.data,        GGMLType::Q8_0,  4096,  64, x_mat, nt, 1e-4f);
        all_ok &= verify_ggml_matmul("ffn_down_exps[0]", w.layers[0].ffn_down_exps.data,  GGMLType::Q4_K,   512,  64, x_mat, nt, 1e-4f);
        all_ok &= verify_ggml_matmul("attn_qkv_gate",    w.layers[0].attn_qkv_gate.data,  GGMLType::Q5_K,  2048,  64, x_mat, nt, 1e-4f);
        all_ok &= verify_ggml_matmul("output",           w.output.data,                   GGMLType::Q6_K,  2048,  64, x_mat, nt, 1e-4f);
        all_ok &= verify_ggml_matmul("ffn_gate_exps[0]", w.layers[0].ffn_gate_exps.data,  GGMLType::IQ4_XS,2048,  64, x_mat, nt, 1e-4f);
    }

    std::printf("\nChecking multi-token AVX2 vec_dot_{iq4_xs,q4_K}_q8_K_multi (nt=1..4):\n");
    {
        std::vector<BlockQ8_K> q8k_rows(4 * (2048 / 256));
        const BlockQ8_K * ptrs[4];
        for (int t = 0; t < 4; ++t) {
            std::vector<float> xt(2048);
            for (float & v : xt) v = dist(rng);
            quantize_row_q8_K(xt.data(), q8k_rows.data() + t * (2048 / 256), 2048);
            ptrs[t] = q8k_rows.data() + t * (2048 / 256);
        }
        const uint8_t * iq4_row = w.layers[0].ffn_gate_exps.expert_ptr(5, EXP_GATE_BYTES);
        const uint8_t * q4k_row = w.layers[0].ffn_down_exps.expert_ptr(5, EXP_DOWN_BYTES);
        for (int nt = 1; nt <= 4; ++nt) {
            float out_iq[4]{}, out_q4[4]{};
            vec_dot_iq4_xs_q8_K_multi(iq4_row, ptrs, nt, D_MODEL, out_iq);
            vec_dot_q4_K_q8_K_multi(q4k_row, ptrs, nt, D_FF_EXP, out_q4);
            double max_eiq = 0.0, max_eq4 = 0.0;
            for (int t = 0; t < nt; ++t) {
                max_eiq = std::max(max_eiq, std::abs(static_cast<double>(out_iq[t]) - vec_dot_iq4_xs_q8_K(iq4_row, ptrs[t], D_MODEL)));
                max_eq4 = std::max(max_eq4, std::abs(static_cast<double>(out_q4[t]) - vec_dot_q4_K_q8_K(q4k_row, ptrs[t], D_FF_EXP)));
            }
            const bool ok = (max_eiq <= 1e-5) && (max_eq4 <= 1e-5);
            std::printf("  [multi nt=%d] iq4_xs_err=%.3e q4_K_err=%.3e %s\n", nt, max_eiq, max_eq4, ok ? "OK" : "FAIL");
            all_ok &= ok;
        }
    }

    std::printf("Result: %s\n", all_ok ? "ALL PASSED" : "FAILED");
    return all_ok ? 0 : 1;
}
