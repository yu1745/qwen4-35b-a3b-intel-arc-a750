#pragma once

#include <array>
#include <cstdint>
#include <cstddef>

namespace qwen4 {

// Dedicated compile-time configuration for Qwen4-35B-A3B (qwen4exp).
// Trunk layers: 0..39; blk.40 is the optional MTP head.
inline constexpr int32_t N_LAYERS          = 40;
inline constexpr int32_t N_LAYER_ALL       = 41;
inline constexpr int32_t D_MODEL           = 2048;
inline constexpr int32_t HC_MULT           = 4;
inline constexpr int32_t HC_DIM            = D_MODEL * HC_MULT; // 8192
inline constexpr int32_t HC_LOW_RANK       = 256;
inline constexpr int32_t HC_DOWN_INJ_ROWS  = HC_LOW_RANK + HC_MULT; // 260
inline constexpr int32_t VOCAB_SIZE        = 248320;
inline constexpr float   RMS_EPS           = 1e-6f;

// MoE parameters (identical across blk.0..39)
inline constexpr int32_t N_EXPERTS         = 256;
inline constexpr int32_t N_EXPERTS_USED    = 8;
inline constexpr int32_t D_FF_EXP          = 512;
inline constexpr int32_t D_FF_SHEXP        = 512;

// Exact expert byte sizes for Qwen4-35B-A3B-UD-IQ4_XS
// gate: (2048, 512) IQ4_XS -> 512 * (2048/256 * 136) = 557056
// up:   (2048, 512) IQ4_XS -> 512 * (2048/256 * 136) = 557056
// down: (512, 2048) Q4_K   -> 2048 * (512/256 * 144) = 589824
inline constexpr size_t EXP_GATE_BYTES     = 557056;
inline constexpr size_t EXP_UP_BYTES       = 557056;
inline constexpr size_t EXP_DOWN_BYTES     = 589824;
inline constexpr size_t EXP_TOTAL_BYTES    = EXP_GATE_BYTES + EXP_UP_BYTES + EXP_DOWN_BYTES; // 1703936 (1.625 MiB)

// Recurrent layers (Gated DeltaNet): il % 4 != 3 (30 layers)
inline constexpr int32_t N_RECR_LAYERS     = 30;
inline constexpr int32_t SSM_CONV_K        = 4;
inline constexpr int32_t SSM_CONV_HIST     = SSM_CONV_K - 1; // 3
inline constexpr int32_t SSM_D_STATE       = 128;
inline constexpr int32_t SSM_N_GROUP       = 16;   // Q/K heads
inline constexpr int32_t SSM_DT_RANK       = 32;   // V heads
inline constexpr int32_t SSM_INNER         = 4096; // 32 * 128
inline constexpr int32_t SSM_KEY_DIM       = SSM_N_GROUP * SSM_D_STATE; // 2048
inline constexpr int32_t SSM_VAL_DIM       = SSM_DT_RANK * SSM_D_STATE; // 4096
inline constexpr int32_t SSM_CONV_DIM      = 2 * SSM_KEY_DIM + SSM_VAL_DIM; // 8192
inline constexpr int32_t SSM_QKV_GATE_ROWS = SSM_CONV_DIM + SSM_VAL_DIM;    // 12288

// Full attention / QSA layers: il % 4 == 3 (10 layers)
inline constexpr int32_t N_QSA_LAYERS      = 10;
inline constexpr int32_t N_Q_HEADS         = 16;
inline constexpr int32_t N_KV_HEADS        = 2;
inline constexpr int32_t HEAD_DIM          = 256;
inline constexpr int32_t GQA_GROUP         = N_Q_HEADS / N_KV_HEADS; // 8
inline constexpr int32_t ROPE_DIM          = 64;
inline constexpr float   ROPE_FREQ_BASE    = 10000000.0f;
inline constexpr int32_t ROPE_SECTIONS[4]  = {11, 11, 10, 0};

// QSA Indexer
inline constexpr int32_t IDX_HEADS         = 4;
inline constexpr int32_t IDX_DIM           = 128;
inline constexpr int32_t IDX_KPOOL         = 4;
inline constexpr int32_t IDX_TOP_K         = 2048;
inline constexpr int32_t IDX_TOP_BLOCKS    = IDX_TOP_K / IDX_KPOOL; // 512

// PLE / Engram (layer 1 only)
inline constexpr int32_t PLE_LAYER         = 1;
inline constexpr int32_t PLE_NGRAM         = 3;
inline constexpr int32_t PLE_HEADS_PER_NG  = 8;
inline constexpr int32_t PLE_N_HEADS       = (PLE_NGRAM - 1) * PLE_HEADS_PER_NG; // 16
inline constexpr int32_t PLE_HEAD_DIM      = 128;
inline constexpr int32_t PLE_EMB_DIM       = PLE_N_HEADS * PLE_HEAD_DIM; // 2048
inline constexpr int32_t PLE_CONV_K        = 4;
inline constexpr int32_t PLE_CONV_DIL      = 3;
inline constexpr int32_t PLE_CONV_HIST     = (PLE_CONV_K - 1) * PLE_CONV_DIL; // 9
inline constexpr int32_t PLE_EOS_ID        = 248044;
inline constexpr int32_t PLE_IMG_ID        = 248056;
inline constexpr int32_t VISION_START_ID   = 248053;
inline constexpr int32_t VISION_END_ID     = 248054;
inline constexpr int32_t IMAGE_PAD_ID      = 248056;
inline constexpr int32_t VIDEO_PAD_ID      = 248057;

// QSA Offload KV paging
inline constexpr int32_t DEFAULT_MAX_CTX   = 262144; // 256K
inline constexpr int32_t DEFAULT_QSA_CTX   = 24576;  // trunk KV rows resident in VRAM
inline constexpr int32_t KV_PAGE_TOKENS    = 4096;

constexpr bool is_qsa_layer(int32_t il) {
    return (il >= 0 && il < N_LAYERS) && ((il + 1) % 4 == 0);
}

constexpr bool is_recr_layer(int32_t il) {
    return (il >= 0 && il < N_LAYERS) && ((il + 1) % 4 != 0);
}

constexpr int32_t qsa_layer_index(int32_t il) {
    return il / 4; // 3->0, 7->1, ..., 39->9
}

constexpr int32_t recr_layer_index(int32_t il) {
    return il - (il / 4); // 0->0, 1->1, 2->2, 4->3, ...
}

} // namespace qwen4
