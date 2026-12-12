#pragma once

#include "gpu_kernels.hpp"

#include <sycl/ext/oneapi/matrix/matrix.hpp>

namespace qwen4::gpu {

struct XmxOutputQ8 {
    static constexpr int rows = 8;
    static constexpr int blocks = SSM_VAL_DIM / 32;
    static constexpr int count = rows * blocks;
    static constexpr int tile_bytes = count * 36;
    static_assert(blocks == 128 && D_MODEL % rows == 0);

    static void layout(sycl::queue & queue, uint8_t * weights, bool pack) {
        constexpr int threads = 512;
        queue.submit([&](sycl::handler & handler) {
            sycl::local_accessor<uint32_t, 1> original(tile_bytes / 4, handler);
            handler.parallel_for(sycl::nd_range<1>(D_MODEL / rows * threads, threads),
                [=](sycl::nd_item<1> item) {
                    auto * tile = weights + item.get_group(0) * tile_bytes;
                    auto * data = reinterpret_cast<uint32_t *>(tile);
                    auto * scales = reinterpret_cast<uint16_t *>(tile + count * 32);
                    const int thread = item.get_local_id(0);
                    if (pack) {
                        for (int index = thread; index < tile_bytes / 4; index += threads)
                            original[index] = data[index];
                    } else {
                        for (int index = thread; index < count; index += threads) {
                            const int base = (index % rows * blocks + index / rows) * 9;
                            original[base] = scales[index];
                            #pragma unroll
                            for (int word = 0; word < 8; ++word)
                                original[base + 1 + word] = data[index / rows * 64 + word * rows + index % rows];
                        }
                    }
                    sycl::group_barrier(item.get_group());
                    if (pack) {
                        for (int index = thread; index < count; index += threads) {
                            const int base = (index % rows * blocks + index / rows) * 9;
                            scales[index] = static_cast<uint16_t>(original[base]);
                            #pragma unroll
                            for (int word = 0; word < 8; ++word)
                                data[index / rows * 64 + word * rows + index % rows] = original[base + 1 + word];
                        }
                    } else {
                        for (int index = thread; index < tile_bytes / 4; index += threads)
                            data[index] = original[index];
                    }
                });
        });
    }

    static void project(sycl::queue & queue, const uint8_t * weights, const BlockQ8_1 * input, float * output) {
        namespace matrix = sycl::ext::oneapi::experimental::matrix;
        constexpr int parts = 64;
        constexpr int threads = parts * rows;
        queue.submit([&](sycl::handler & handler) {
            sycl::local_accessor<sycl::float2, 1> partial(threads, handler);
            handler.parallel_for(sycl::nd_range<1>(D_MODEL / rows * threads, threads),
                [=](sycl::nd_item<1> item) [[sycl::reqd_sub_group_size(8)]] {
                    auto group = item.get_sub_group();
                    const int tile = item.get_group(0);
                    const int part = item.get_local_id(0) / rows;
                    const int lane = item.get_local_id(0) % rows;
                    const auto * data = weights + tile * tile_bytes;
                    const auto * scales = reinterpret_cast<const sycl::half *>(data + count * 32);
                    sycl::float2 sum(0.0f);
                    #pragma unroll
                    for (int step = 0; step < blocks / parts; ++step) {
                        const int block = part * (blocks / parts) + step;
                        const auto * left = reinterpret_cast<const int8_t *>(input[block].qs);
                        const auto * right = reinterpret_cast<const int8_t *>(data + block * 32 * rows);
                        matrix::joint_matrix<sycl::sub_group, int8_t, matrix::use::a, 2, 32, matrix::layout::row_major> act;
                        matrix::joint_matrix<sycl::sub_group, int8_t, matrix::use::b, 32, rows, matrix::layout::ext_intel_packed> weight;
                        matrix::joint_matrix<sycl::sub_group, int, matrix::use::accumulator, 2, rows> result;
                        using sycl::access::address_space;
                        using sycl::access::decorated;
                        matrix::joint_matrix_load(group, act, sycl::address_space_cast<address_space::global_space, decorated::no>(left),
                                                  blocks * sizeof(BlockQ8_1));
                        matrix::joint_matrix_load(group, weight, sycl::address_space_cast<address_space::global_space, decorated::no>(right), 32);
                        matrix::joint_matrix_fill(group, result, 0);
                        matrix::joint_matrix_mad(group, result, act, weight, result);
                        const float scale = static_cast<float>(scales[block * rows + lane]);
                        int index = 0;
                        int products[2];
                        matrix::joint_matrix_apply(group, result, [&](int & value) { products[index++] = value; });
                        sum.x() += scale * input[block].d * static_cast<float>(products[0]);
                        sum.y() += scale * input[blocks + block].d * static_cast<float>(products[1]);
                    }
                    partial[item.get_local_id(0)] = sum;
                    sycl::group_barrier(item.get_group());
                    if (part < rows) {
                        sycl::float2 total(0.0f);
                        #pragma unroll
                        for (int index = 0; index < parts; index += rows)
                            total += partial[(index + lane) * rows + part];
                        const float first = sycl::reduce_over_group(group, total.x(), sycl::plus<float>());
                        const float second = sycl::reduce_over_group(group, total.y(), sycl::plus<float>());
                        if (lane == 0) {
                            output[tile * rows + part] = first;
                            output[D_MODEL + tile * rows + part] = second;
                        }
                    }
                });
        });
    }
};

}
