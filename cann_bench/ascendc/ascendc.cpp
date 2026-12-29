#include "acl/acl.h"
#include "kernel_operator.h"

namespace cann_bench {


using namespace AscendC;
constexpr uint32_t kVectorWidth = 2048;

__aicore__ inline LocalTensor<float> vector_buffer(uint32_t index) {
    return LocalTensor<float>(TPosition::VECCALC,
                              index * kVectorWidth * sizeof(float), kVectorWidth);
}

__aicore__ inline GlobalTensor<float> float_tensor(GM_ADDR address) {
    GlobalTensor<float> tensor;
    tensor.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(address));
    return tensor;
}

}  // namespace cann_bench

extern "C" [[bisheng::core_ratio(0, 1)]] __global__ __aicore__
void cann_bench_exp(GM_ADDR input, GM_ADDR output, uint32_t count, float scale,
                     float shift, float base_log) {
    if ASCEND_IS_AIC {
        return;
    }
    AscendC::TPipe pipe;
    auto input_tensor = cann_bench::float_tensor(input);
    auto output_tensor = cann_bench::float_tensor(output);
    auto values = cann_bench::vector_buffer(0);
    for (uint32_t offset = AscendC::GetBlockIdx() * cann_bench::kVectorWidth;
         offset < count;
         offset += AscendC::GetBlockNum() * cann_bench::kVectorWidth) {
        uint32_t width = count - offset < cann_bench::kVectorWidth
                             ? count - offset
                             : cann_bench::kVectorWidth;
        DataCopy(values, input_tensor[offset], width);
        AscendC::PipeBarrier<PIPE_ALL>();
        Muls(values, values, scale, width);
        AscendC::PipeBarrier<PIPE_V>();
        Adds(values, values, shift, width);
        AscendC::PipeBarrier<PIPE_ALL>();
        Muls(values, values, base_log, width);
        AscendC::PipeBarrier<PIPE_V>();
        Exp(values, values, width);
        AscendC::PipeBarrier<PIPE_ALL>();
        DataCopy(output_tensor[offset], values, width);
        AscendC::PipeBarrier<PIPE_ALL>();
    }
}

extern "C" [[bisheng::core_ratio(0, 1)]] __global__ __aicore__
void cann_bench_swiglu(GM_ADDR first, GM_ADDR second, GM_ADDR output,
                        uint32_t count) {
    if ASCEND_IS_AIC {
        return;
    }
    AscendC::TPipe pipe;
    auto first_tensor = cann_bench::float_tensor(first);
    auto second_tensor = cann_bench::float_tensor(second);
    auto output_tensor = cann_bench::float_tensor(output);
    auto first_values = cann_bench::vector_buffer(0);
    auto second_values = cann_bench::vector_buffer(1);
    auto denominator = cann_bench::vector_buffer(2);
    auto activated = cann_bench::vector_buffer(3);
    for (uint32_t offset = AscendC::GetBlockIdx() * cann_bench::kVectorWidth;
         offset < count;
         offset += AscendC::GetBlockNum() * cann_bench::kVectorWidth) {
        uint32_t width = count - offset < cann_bench::kVectorWidth
                             ? count - offset
                             : cann_bench::kVectorWidth;
        DataCopy(first_values, first_tensor[offset], width);
        DataCopy(second_values, second_tensor[offset], width);
        AscendC::PipeBarrier<PIPE_ALL>();
        Muls(denominator, first_values, -1.0f, width);
        AscendC::PipeBarrier<PIPE_V>();
        Exp(denominator, denominator, width);
        AscendC::PipeBarrier<PIPE_V>();
        Adds(denominator, denominator, 1.0f, width);
        AscendC::PipeBarrier<PIPE_V>();
        Div(activated, first_values, denominator, width);
        AscendC::PipeBarrier<PIPE_V>();
        Mul(activated, activated, second_values, width);
        AscendC::PipeBarrier<PIPE_ALL>();
        DataCopy(output_tensor[offset], activated, width);
        AscendC::PipeBarrier<PIPE_ALL>();
    }
}

extern "C" [[bisheng::core_ratio(0, 1)]] __global__ __aicore__
void cann_bench_gcd(GM_ADDR first, GM_ADDR second, GM_ADDR output,
                     uint32_t count) {
    if ASCEND_IS_AIC {
        return;
    }
    auto first_values = reinterpret_cast<__gm__ int32_t *>(first);
    auto second_values = reinterpret_cast<__gm__ int32_t *>(second);
    auto output_values = reinterpret_cast<__gm__ int32_t *>(output);
    for (uint32_t index = AscendC::GetBlockIdx(); index < count;
         index += AscendC::GetBlockNum()) {
        int32_t a = first_values[index];
        int32_t b = second_values[index];
        a = a < 0 ? -a : a;
        b = b < 0 ? -b : b;
        while (b != 0) {
            int32_t remainder = a % b;
            a = b;
            b = remainder;
        }
        output_values[index] = a;
    }
}

extern "C" [[bisheng::core_ratio(0, 1)]] __global__ __aicore__
void cann_bench_argmax(GM_ADDR input, GM_ADDR output, uint32_t rows,
                        uint32_t width) {
    if ASCEND_IS_AIC {
        return;
    }
    auto input_values = reinterpret_cast<__gm__ float *>(input);
    auto output_values = reinterpret_cast<__gm__ int64_t *>(output);
    for (uint32_t row = AscendC::GetBlockIdx(); row < rows;
         row += AscendC::GetBlockNum()) {
        uint32_t base = row * width;
        float best = input_values[base];
        int64_t index = 0;
        for (uint32_t column = 1; column < width; ++column) {
            float value = input_values[base + column];
            if (value > best) {
                best = value;
                index = column;
            }
        }
        output_values[row] = index;
    }
}

extern "C" [[bisheng::core_ratio(0, 1)]] __global__ __aicore__
void cann_bench_transpose(GM_ADDR input, GM_ADDR output, uint32_t rows,
                           uint32_t columns) {
    if ASCEND_IS_AIC {
        return;
    }
    auto input_values = reinterpret_cast<__gm__ float *>(input);
    auto output_values = reinterpret_cast<__gm__ float *>(output);
    uint32_t total = rows * columns;
    for (uint32_t index = AscendC::GetBlockIdx(); index < total;
         index += AscendC::GetBlockNum()) {
        uint32_t row = index / columns;
        uint32_t column = index - row * columns;
        output_values[column * rows + row] = input_values[index];
    }
}

extern "C" [[bisheng::core_ratio(0, 1)]] __global__ __aicore__
void cann_bench_gather_f32_dim0(GM_ADDR input, GM_ADDR indices, GM_ADDR output,
                                 uint32_t output_rows, uint32_t columns) {
    if ASCEND_IS_AIC {
        return;
    }
    auto input_values = reinterpret_cast<__gm__ float *>(input);
    auto index_values = reinterpret_cast<__gm__ int32_t *>(indices);
    auto output_values = reinterpret_cast<__gm__ float *>(output);
    uint32_t count = output_rows * columns;
    for (uint32_t index = AscendC::GetBlockIdx(); index < count;
         index += AscendC::GetBlockNum()) {
        uint32_t column = index - (index / columns) * columns;
        uint32_t source_row = static_cast<uint32_t>(index_values[index]);
        output_values[index] = input_values[source_row * columns + column];
    }
}

extern "C" [[bisheng::core_ratio(0, 1)]] __global__ __aicore__
void cann_bench_gather_i32_dim0(GM_ADDR input, GM_ADDR indices, GM_ADDR output,
                                 uint32_t output_rows, uint32_t columns) {
    if ASCEND_IS_AIC {
        return;
    }
    auto input_values = reinterpret_cast<__gm__ int32_t *>(input);
    auto index_values = reinterpret_cast<__gm__ int32_t *>(indices);
    auto output_values = reinterpret_cast<__gm__ int32_t *>(output);
    uint32_t count = output_rows * columns;
    for (uint32_t index = AscendC::GetBlockIdx(); index < count;
         index += AscendC::GetBlockNum()) {
        uint32_t column = index - (index / columns) * columns;
        uint32_t source_row = static_cast<uint32_t>(index_values[index]);
        output_values[index] = input_values[source_row * columns + column];
    }
}

extern "C" [[bisheng::core_ratio(0, 1)]] __global__ __aicore__
void cann_bench_strided_slice_f32(GM_ADDR input, GM_ADDR output,
                                   uint32_t output_count, uint32_t begin,
                                   uint32_t stride) {
    if ASCEND_IS_AIC {
        return;
    }
    auto input_values = reinterpret_cast<__gm__ float *>(input);
    auto output_values = reinterpret_cast<__gm__ float *>(output);
    for (uint32_t index = AscendC::GetBlockIdx(); index < output_count;
         index += AscendC::GetBlockNum()) {
        output_values[index] = input_values[begin + index * stride];
    }
}

extern "C" [[bisheng::core_ratio(0, 1)]] __global__ __aicore__
void cann_bench_strided_slice_i32(GM_ADDR input, GM_ADDR output,
                                   uint32_t output_count, uint32_t begin,
                                   uint32_t stride) {
    if ASCEND_IS_AIC {
        return;
    }
    auto input_values = reinterpret_cast<__gm__ int32_t *>(input);
    auto output_values = reinterpret_cast<__gm__ int32_t *>(output);
    for (uint32_t index = AscendC::GetBlockIdx(); index < output_count;
         index += AscendC::GetBlockNum()) {
        output_values[index] = input_values[begin + index * stride];
    }
}

extern "C" [[bisheng::core_ratio(0, 1)]] __global__ __aicore__
void cann_bench_scatter_f32_dim0(GM_ADDR data, GM_ADDR indices, GM_ADDR updates,
                                  GM_ADDR output, uint32_t data_count,
                                  uint32_t update_count) {
    if ASCEND_IS_AIC {
        return;
    }
    auto data_values = reinterpret_cast<__gm__ float *>(data);
    auto index_values = reinterpret_cast<__gm__ int32_t *>(indices);
    auto update_values = reinterpret_cast<__gm__ float *>(updates);
    auto output_values = reinterpret_cast<__gm__ float *>(output);
    for (uint32_t index = AscendC::GetBlockIdx(); index < data_count;
         index += AscendC::GetBlockNum()) {
        output_values[index] = data_values[index];
    }
    for (uint32_t index = AscendC::GetBlockIdx(); index < update_count;
         index += AscendC::GetBlockNum()) {
        output_values[static_cast<uint32_t>(index_values[index])] = update_values[index];
    }
}

extern "C" [[bisheng::core_ratio(0, 1)]] __global__ __aicore__
void cann_bench_scatter_i32_dim0(GM_ADDR data, GM_ADDR indices, GM_ADDR updates,
                                  GM_ADDR output, uint32_t data_count,
                                  uint32_t update_count) {
    if ASCEND_IS_AIC {
        return;
    }
    auto data_values = reinterpret_cast<__gm__ int32_t *>(data);
    auto index_values = reinterpret_cast<__gm__ int32_t *>(indices);
    auto update_values = reinterpret_cast<__gm__ int32_t *>(updates);
    auto output_values = reinterpret_cast<__gm__ int32_t *>(output);
    for (uint32_t index = AscendC::GetBlockIdx(); index < data_count;
         index += AscendC::GetBlockNum()) {
        output_values[index] = data_values[index];
    }
    for (uint32_t index = AscendC::GetBlockIdx(); index < update_count;
         index += AscendC::GetBlockNum()) {
        output_values[static_cast<uint32_t>(index_values[index])] = update_values[index];
    }
}

extern "C" [[bisheng::core_ratio(0, 1)]] __global__ __aicore__
void cann_bench_unsorted_segment_sum_f32(GM_ADDR data, GM_ADDR segment_ids,
                                          GM_ADDR output, uint32_t rows,
                                          uint32_t inner, uint32_t num_segments) {
    if ASCEND_IS_AIC {
        return;
    }
    auto data_values = reinterpret_cast<__gm__ float *>(data);
    auto segment_values = reinterpret_cast<__gm__ int32_t *>(segment_ids);
    auto output_values = reinterpret_cast<__gm__ float *>(output);
    uint32_t output_count = num_segments * inner;
    for (uint32_t index = AscendC::GetBlockIdx(); index < output_count;
         index += AscendC::GetBlockNum()) {
        output_values[index] = 0.0f;
    }
    for (uint32_t row = AscendC::GetBlockIdx(); row < rows;
         row += AscendC::GetBlockNum()) {
        uint32_t segment = static_cast<uint32_t>(segment_values[row]);
        uint32_t output_offset = segment * inner;
        uint32_t data_offset = row * inner;
        for (uint32_t column = 0; column < inner; ++column) {
            output_values[output_offset + column] += data_values[data_offset + column];
        }
    }
}

extern "C" [[bisheng::core_ratio(0, 1)]] __global__ __aicore__
void cann_bench_unsorted_segment_sum_i32(GM_ADDR data, GM_ADDR segment_ids,
                                          GM_ADDR output, uint32_t rows,
                                          uint32_t inner, uint32_t num_segments) {
    if ASCEND_IS_AIC {
        return;
    }
    auto data_values = reinterpret_cast<__gm__ int32_t *>(data);
    auto segment_values = reinterpret_cast<__gm__ int32_t *>(segment_ids);
    auto output_values = reinterpret_cast<__gm__ int32_t *>(output);
    uint32_t output_count = num_segments * inner;
    for (uint32_t index = AscendC::GetBlockIdx(); index < output_count;
         index += AscendC::GetBlockNum()) {
        output_values[index] = 0;
    }
    for (uint32_t row = AscendC::GetBlockIdx(); row < rows;
         row += AscendC::GetBlockNum()) {
        uint32_t segment = static_cast<uint32_t>(segment_values[row]);
        uint32_t output_offset = segment * inner;
        uint32_t data_offset = row * inner;
        for (uint32_t column = 0; column < inner; ++column) {
            output_values[output_offset + column] += data_values[data_offset + column];
        }
    }
}

extern "C" [[bisheng::core_ratio(0, 1)]] __global__ __aicore__
void cann_bench_topk_f32_1d(GM_ADDR input, GM_ADDR output_values,
                             GM_ADDR output_indices, uint32_t count,
                             uint32_t k, bool largest) {
    if ASCEND_IS_AIC {
        return;
    }
    auto input_values = reinterpret_cast<__gm__ float *>(input);
    auto values = reinterpret_cast<__gm__ float *>(output_values);
    auto indices = reinterpret_cast<__gm__ int64_t *>(output_indices);
    for (uint32_t slot = 0; slot < k; ++slot) {
        values[slot] = largest ? -3.402823e38f : 3.402823e38f;
        indices[slot] = -1;
    }
    for (uint32_t input_index = 0; input_index < count; ++input_index) {
        float candidate = input_values[input_index];
        uint32_t position = k;
        for (uint32_t slot = 0; slot < k; ++slot) {
            bool better = largest ? candidate > values[slot] : candidate < values[slot];
            if (better) {
                position = slot;
                break;
            }
        }
        if (position == k) {
            continue;
        }
        for (uint32_t slot = k - 1; slot > position; --slot) {
            values[slot] = values[slot - 1];
            indices[slot] = indices[slot - 1];
        }
        values[position] = candidate;
        indices[position] = static_cast<int64_t>(input_index);
    }
}

extern "C" [[bisheng::core_ratio(0, 1)]] __global__ __aicore__
void cann_bench_kv_cache_append_f32(GM_ADDR k_cache, GM_ADDR v_cache,
                                     GM_ADDR new_k, GM_ADDR new_v,
                                     GM_ADDR slot_mapping, GM_ADDR k_output,
                                     GM_ADDR v_output, uint32_t cache_count,
                                     uint32_t token_count, uint32_t token_size) {
    if ASCEND_IS_AIC {
        return;
    }
    auto k_cache_values = reinterpret_cast<__gm__ float *>(k_cache);
    auto v_cache_values = reinterpret_cast<__gm__ float *>(v_cache);
    auto new_k_values = reinterpret_cast<__gm__ float *>(new_k);
    auto new_v_values = reinterpret_cast<__gm__ float *>(new_v);
    auto slots = reinterpret_cast<__gm__ int32_t *>(slot_mapping);
    auto k_output_values = reinterpret_cast<__gm__ float *>(k_output);
    auto v_output_values = reinterpret_cast<__gm__ float *>(v_output);
    for (uint32_t index = 0; index < cache_count; ++index) {
        k_output_values[index] = k_cache_values[index];
        v_output_values[index] = v_cache_values[index];
    }
    for (uint32_t token = 0; token < token_count; ++token) {
        uint32_t destination = static_cast<uint32_t>(slots[token]) * token_size;
        uint32_t source = token * token_size;
        for (uint32_t offset = 0; offset < token_size; ++offset) {
            k_output_values[destination + offset] = new_k_values[source + offset];
            v_output_values[destination + offset] = new_v_values[source + offset];
        }
    }
}

extern "C" [[bisheng::core_ratio(0, 1)]] __global__ __aicore__
void cann_bench_rope_f32(GM_ADDR query, GM_ADDR key, GM_ADDR cosine,
                          GM_ADDR sine, GM_ADDR query_output, GM_ADDR key_output,
                          uint32_t batch, uint32_t sequence, uint32_t heads,
                          uint32_t dimension, uint32_t layout, bool interleaved) {
    if ASCEND_IS_AIC {
        return;
    }
    auto query_values = reinterpret_cast<__gm__ float *>(query);
    auto key_values = reinterpret_cast<__gm__ float *>(key);
    auto cosine_values = reinterpret_cast<__gm__ float *>(cosine);
    auto sine_values = reinterpret_cast<__gm__ float *>(sine);
    auto query_output_values = reinterpret_cast<__gm__ float *>(query_output);
    auto key_output_values = reinterpret_cast<__gm__ float *>(key_output);
    uint32_t half = dimension / 2;
    uint32_t count = batch * sequence * heads * dimension;
    for (uint32_t index = 0; index < count; ++index) {
        uint32_t d = index % dimension;
        uint32_t packed = index / dimension;
        uint32_t position = layout == 0 ? (packed / heads) % sequence : packed % sequence;
        uint32_t pair;
        float sign;
        uint32_t cosine_index;
        if (interleaved) {
            pair = d ^ 1U;
            sign = (d & 1U) == 0 ? -1.0f : 1.0f;
            cosine_index = d / 2;
        } else {
            pair = d < half ? d + half : d - half;
            sign = d < half ? -1.0f : 1.0f;
            cosine_index = d < half ? d : d - half;
        }
        float c = cosine_values[position * half + cosine_index];
        float s = sine_values[position * half + cosine_index];
        query_output_values[index] = query_values[index] * c + sign * query_values[packed * dimension + pair] * s;
        key_output_values[index] = key_values[index] * c + sign * key_values[packed * dimension + pair] * s;
    }
}

extern "C" [[bisheng::core_ratio(0, 1)]] __global__ __aicore__
void cann_bench_cummin_f32(GM_ADDR input, GM_ADDR output, GM_ADDR indices,
                            uint32_t rows, uint32_t width) {
    if ASCEND_IS_AIC {
        return;
    }
    auto input_values = reinterpret_cast<__gm__ float *>(input);
    auto output_values = reinterpret_cast<__gm__ float *>(output);
    auto index_values = reinterpret_cast<__gm__ int64_t *>(indices);
    for (uint32_t row = 0; row < rows; ++row) {
        uint32_t base = row * width;
        float best = input_values[base];
        int64_t best_index = 0;
        output_values[base] = best;
        index_values[base] = best_index;
        for (uint32_t column = 1; column < width; ++column) {
            float candidate = input_values[base + column];
            if (candidate <= best) {
                best = candidate;
                best_index = column;
            }
            output_values[base + column] = best;
            index_values[base + column] = best_index;
        }
    }
}

extern "C" [[bisheng::core_ratio(0, 1)]] __global__ __aicore__
void cann_bench_cummin_i32(GM_ADDR input, GM_ADDR output, GM_ADDR indices,
                            uint32_t rows, uint32_t width) {
    if ASCEND_IS_AIC {
        return;
    }
    auto input_values = reinterpret_cast<__gm__ int32_t *>(input);
    auto output_values = reinterpret_cast<__gm__ int32_t *>(output);
    auto index_values = reinterpret_cast<__gm__ int64_t *>(indices);
    for (uint32_t row = 0; row < rows; ++row) {
        uint32_t base = row * width;
        int32_t best = input_values[base];
        int64_t best_index = 0;
        output_values[base] = best;
        index_values[base] = best_index;
        for (uint32_t column = 1; column < width; ++column) {
            int32_t candidate = input_values[base + column];
            if (candidate <= best) {
                best = candidate;
                best_index = column;
            }
            output_values[base + column] = best;
            index_values[base + column] = best_index;
        }
    }
}

extern "C" [[bisheng::core_ratio(0, 1)]] __global__ __aicore__
void cann_bench_dynamic_quant_f32(GM_ADDR input, GM_ADDR output, GM_ADDR scales,
                                  uint32_t rows, uint32_t width) {
    if ASCEND_IS_AIC {
        return;
    }
    auto x = reinterpret_cast<__gm__ float *>(input);
    auto q = reinterpret_cast<__gm__ int8_t *>(output);
    auto s = reinterpret_cast<__gm__ float *>(scales);
    for (uint32_t row = 0; row < rows; ++row) {
        uint32_t base = row * width;
        float maximum = 0.0f;
        for (uint32_t col = 0; col < width; ++col) {
            float value = x[base + col];
            float absolute = value < 0.0f ? -value : value;
            if (absolute > maximum) maximum = absolute;
        }
        float scale = maximum > 1.0e-12f ? maximum / 127.0f : 1.0e-12f / 127.0f;
        s[row] = scale;
        for (uint32_t col = 0; col < width; ++col) {
            float scaled = x[base + col] / scale;
            int32_t rounded = scaled >= 0.0f ? static_cast<int32_t>(scaled + 0.5f)
                                             : static_cast<int32_t>(scaled - 0.5f);
            if (rounded > 127) rounded = 127;
            if (rounded < -128) rounded = -128;
            q[base + col] = static_cast<int8_t>(rounded);
        }
    }
}

// Stable FP32 softmax for a packed two-dimensional [rows, width] tensor.
// The row width is bounded by the vector buffer size by the Python launcher.
extern "C" [[bisheng::core_ratio(0, 1)]] __global__ __aicore__
void cann_bench_softmax(GM_ADDR input, GM_ADDR output, uint32_t rows,
                         uint32_t width) {
    if ASCEND_IS_AIC {
        return;
    }
    AscendC::TPipe pipe;
    auto input_tensor = cann_bench::float_tensor(input);
    auto output_tensor = cann_bench::float_tensor(output);
    auto values = cann_bench::vector_buffer(0);
    auto max_value = cann_bench::vector_buffer(1);
    auto sum_value = cann_bench::vector_buffer(2);
    auto reduce_tmp = cann_bench::vector_buffer(3);
    for (uint32_t row = AscendC::GetBlockIdx(); row < rows;
         row += AscendC::GetBlockNum()) {
        uint32_t offset = row * width;
        DataCopy(values, input_tensor[offset], width);
        AscendC::PipeBarrier<PIPE_ALL>();
        ReduceMax(max_value, values, reduce_tmp, static_cast<int32_t>(width));
        AscendC::PipeBarrier<PIPE_ALL>();
        Adds(values, values, -max_value.GetValue(0), width);
        AscendC::PipeBarrier<PIPE_V>();
        Exp(values, values, width);
        AscendC::PipeBarrier<PIPE_ALL>();
        ReduceSum(sum_value, values, reduce_tmp, static_cast<int32_t>(width));
        AscendC::PipeBarrier<PIPE_ALL>();
        Muls(values, values, 1.0f / sum_value.GetValue(0), width);
        AscendC::PipeBarrier<PIPE_V>();
        DataCopy(output_tensor[offset], values, width);
        AscendC::PipeBarrier<PIPE_ALL>();
    }
}

// Row-wise RMS normalization. Inputs and output are FP32 buffers. The Python
// adapter performs dtype conversion and restores the original dtype.
extern "C" [[bisheng::core_ratio(0, 1)]] __global__ __aicore__
void cann_bench_rms_norm(GM_ADDR input, GM_ADDR gamma, GM_ADDR output,
                         uint32_t rows, uint32_t width, float epsilon,
                         float inverse_width) {
    if ASCEND_IS_AIC {
        return;
    }
    auto input_values = reinterpret_cast<__gm__ float *>(input);
    auto gamma_values = reinterpret_cast<__gm__ float *>(gamma);
    auto output_values = reinterpret_cast<__gm__ float *>(output);
    for (uint32_t row = 0; row < rows; ++row) {
        uint32_t base = row * width;
        float sum = 0.0f;
        for (uint32_t column = 0; column < width; ++column) {
            float value = input_values[base + column];
            sum += value * value;
        }
        float inverse = 1.0f / sqrt(sum * inverse_width + epsilon);
        for (uint32_t column = 0; column < width; ++column) {
            output_values[base + column] =
                input_values[base + column] * inverse * gamma_values[column];
        }
    }
}

extern "C" int launch_rms_norm(void* stream, uint32_t grid, uint8_t* input,
                                 uint8_t* gamma, uint8_t* output,
                                 uint32_t rows, uint32_t width, float epsilon,
                                 float inverse_width) {
    cann_bench_rms_norm<<<grid, nullptr, stream>>>(input, gamma, output, rows,
                                                    width, epsilon, inverse_width);
    return aclrtPeekAtLastError(ACL_RT_THREAD_LEVEL);
}

extern "C" [[bisheng::core_ratio(0, 1)]] __global__ __aicore__
void cann_bench_aggregate_hidden(GM_ADDR input, GM_ADDR weight, GM_ADDR mask,
                                 GM_ADDR output, uint32_t sequence,
                                 uint32_t batch, uint32_t hidden) {
    if ASCEND_IS_AIC {
        return;
    }
    auto input_values = reinterpret_cast<__gm__ float *>(input);
    auto weight_values = reinterpret_cast<__gm__ float *>(weight);
    auto output_values = reinterpret_cast<__gm__ float *>(output);
    auto mask_values = reinterpret_cast<__gm__ uint8_t *>(mask);
    uint32_t total = sequence * batch * hidden;
    for (uint32_t index = AscendC::GetBlockIdx(); index < total;
         index += AscendC::GetBlockNum()) {
        uint32_t h = index % hidden;
        uint32_t b = (index / hidden) % batch;
        uint32_t token = index / (hidden * batch);
        float value = 0.0f;
        if (token < sequence) {
            value += input_values[(token * batch + b) * hidden + h] * weight_values[2 * hidden + h];
        }
        if (token >= 1) {
            value += input_values[((token - 1) * batch + b) * hidden + h] * weight_values[hidden + h];
        }
        if (token >= 2) {
            value += input_values[((token - 2) * batch + b) * hidden + h] * weight_values[h];
        }
        output_values[index] = mask == nullptr || mask_values[b * sequence + token] ? value : 0.0f;
    }
}

extern "C" int launch_aggregate_hidden(void* stream, uint32_t grid,
                                         uint8_t* input, uint8_t* weight,
                                         uint8_t* mask, uint8_t* output,
                                         uint32_t sequence, uint32_t batch,
                                         uint32_t hidden) {
    cann_bench_aggregate_hidden<<<grid, nullptr, stream>>>(input, weight, mask,
        output, sequence, batch, hidden);
    return aclrtPeekAtLastError(ACL_RT_THREAD_LEVEL);
}

extern "C" [[bisheng::core_ratio(0, 1)]] __global__ __aicore__
void cann_bench_aggregate_hidden_grad(GM_ADDR grad_output, GM_ADDR input,
                                      GM_ADDR weight, GM_ADDR mask,
                                      GM_ADDR grad_input, GM_ADDR grad_weight,
                                      uint32_t sequence, uint32_t batch,
                                      uint32_t hidden) {
    if ASCEND_IS_AIC { return; }
    auto go = reinterpret_cast<__gm__ float *>(grad_output);
    auto in = reinterpret_cast<__gm__ float *>(input);
    auto wt = reinterpret_cast<__gm__ float *>(weight);
    auto gi = reinterpret_cast<__gm__ float *>(grad_input);
    auto gw = reinterpret_cast<__gm__ float *>(grad_weight);
    auto mk = reinterpret_cast<__gm__ uint8_t *>(mask);
    for (uint32_t h = 0; h < hidden; ++h) {
        for (uint32_t k = 0; k < 3; ++k) {
            float sum = 0.0f;
            for (uint32_t t = k; t < sequence; ++t) {
                for (uint32_t b = 0; b < batch; ++b) {
                    uint32_t oi = (t * batch + b) * hidden + h;
                    if (mask == nullptr || mk[b * sequence + t]) {
                        sum += go[oi] * in[((t - k) * batch + b) * hidden + h];
                    }
                }
            }
            // The forward window is stored in reverse temporal order.  The
            // k-th backward offset therefore writes to weight[2-k].
            gw[(2 - k) * hidden + h] = sum;
        }
    }
    for (uint32_t t = 0; t < sequence; ++t) {
        for (uint32_t b = 0; b < batch; ++b) {
            for (uint32_t h = 0; h < hidden; ++h) {
                uint32_t output_index = (t * batch + b) * hidden + h;
                float value = (mask == nullptr || mk[b * sequence + t])
                    ? go[output_index] * wt[2 * hidden + h] : 0.0f;
                if (t + 1 < sequence &&
                    (mask == nullptr || mk[b * sequence + t + 1])) {
                    value += go[((t + 1) * batch + b) * hidden + h] * wt[hidden + h];
                }
                if (t + 2 < sequence &&
                    (mask == nullptr || mk[b * sequence + t + 2])) {
                    value += go[((t + 2) * batch + b) * hidden + h] * wt[h];
                }
                gi[(t * batch + b) * hidden + h] = value;
            }
        }
    }
}

extern "C" int launch_aggregate_hidden_grad(void* stream, uint32_t grid,
    uint8_t* grad_output, uint8_t* input, uint8_t* weight, uint8_t* mask,
    uint8_t* grad_input, uint8_t* grad_weight, uint32_t sequence,
    uint32_t batch, uint32_t hidden) {
    cann_bench_aggregate_hidden_grad<<<grid, nullptr, stream>>>(grad_output, input,
        weight, mask, grad_input, grad_weight, sequence, batch, hidden);
    return aclrtPeekAtLastError(ACL_RT_THREAD_LEVEL);
}

extern "C" [[bisheng::core_ratio(0, 1)]] __global__ __aicore__
void cann_bench_scatter_block_update(GM_ADDR input, GM_ADDR indices,
                                     GM_ADDR updates, GM_ADDR output,
                                     uint32_t blocks, uint32_t rows,
                                     uint32_t cols, uint32_t depth) {
    if ASCEND_IS_AIC { return; }
    auto src = reinterpret_cast<__gm__ float *>(input);
    auto idx = reinterpret_cast<__gm__ int32_t *>(indices);
    auto upd = reinterpret_cast<__gm__ float *>(updates);
    auto dst = reinterpret_cast<__gm__ float *>(output);
    uint32_t total = rows * cols * depth;
    for (uint32_t i = 0; i < total; ++i) dst[i] = src[i];
    for (uint32_t block = 0; block < blocks; ++block) {
        int32_t r = idx[block * 2];
        int32_t c = idx[block * 2 + 1];
        if (r < 0 || c < 0 || (uint32_t)r >= rows || (uint32_t)c >= cols) continue;
        uint32_t dst_base = ((uint32_t)r * cols + (uint32_t)c) * depth;
        uint32_t src_base = block * depth;
        for (uint32_t d = 0; d < depth; ++d) dst[dst_base + d] = upd[src_base + d];
    }
}

extern "C" int launch_scatter_block_update(void* stream, uint32_t grid,
    uint8_t* input, uint8_t* indices, uint8_t* updates, uint8_t* output,
    uint32_t blocks, uint32_t rows, uint32_t cols, uint32_t depth) {
    cann_bench_scatter_block_update<<<grid, nullptr, stream>>>(input, indices,
        updates, output, blocks, rows, cols, depth);
    return aclrtPeekAtLastError(ACL_RT_THREAD_LEVEL);
}

extern "C" [[bisheng::core_ratio(0, 1)]] __global__ __aicore__
void cann_bench_dilation_2d(GM_ADDR input, GM_ADDR filter, GM_ADDR output,
    uint32_t batch, uint32_t in_h, uint32_t in_w, uint32_t channels,
    uint32_t filter_h, uint32_t filter_w, uint32_t stride_h, uint32_t stride_w,
    uint32_t rate_h, uint32_t rate_w, uint32_t out_h, uint32_t out_w) {
    if ASCEND_IS_AIC { return; }
    auto x = reinterpret_cast<__gm__ float *>(input);
    auto f = reinterpret_cast<__gm__ float *>(filter);
    auto y = reinterpret_cast<__gm__ float *>(output);
    uint32_t total = batch * out_h * out_w * channels;
    for (uint32_t index = AscendC::GetBlockIdx(); index < total; index += AscendC::GetBlockNum()) {
        uint32_t c = index % channels;
        uint32_t ox = (index / channels) % out_w;
        uint32_t oy = (index / (channels * out_w)) % out_h;
        uint32_t b = index / (channels * out_w * out_h);
        float best = -3.402823466e+38f;
        for (uint32_t fy = 0; fy < filter_h; ++fy) {
            for (uint32_t fx = 0; fx < filter_w; ++fx) {
                uint32_t iy = oy * stride_h + fy * rate_h;
                uint32_t ix = ox * stride_w + fx * rate_w;
                float value = x[((b * in_h + iy) * in_w + ix) * channels + c]
                    + f[(fy * filter_w + fx) * channels + c];
                if (value > best) best = value;
            }
        }
        y[index] = best;
    }
}

extern "C" int launch_dilation_2d(void* stream, uint32_t grid, uint8_t* input,
    uint8_t* filter, uint8_t* output, uint32_t batch, uint32_t in_h,
    uint32_t in_w, uint32_t channels, uint32_t filter_h, uint32_t filter_w,
    uint32_t stride_h, uint32_t stride_w, uint32_t rate_h, uint32_t rate_w,
    uint32_t out_h, uint32_t out_w) {
    cann_bench_dilation_2d<<<grid, nullptr, stream>>>(input, filter, output,
        batch, in_h, in_w, channels, filter_h, filter_w, stride_h, stride_w,
        rate_h, rate_w, out_h, out_w);
    return aclrtPeekAtLastError(ACL_RT_THREAD_LEVEL);
}

extern "C" [[bisheng::core_ratio(0, 1)]] __global__ __aicore__
void cann_bench_categorical_embedding_bag(GM_ADDR indices, GM_ADDR table,
    GM_ADDR bias, GM_ADDR output, uint32_t batch, uint32_t features,
    uint32_t bag, uint32_t vocab, uint32_t dim, bool mean_pool, int32_t padding_idx) {
    if ASCEND_IS_AIC { return; }
    auto ids = reinterpret_cast<__gm__ int32_t *>(indices);
    auto emb = reinterpret_cast<__gm__ float *>(table);
    auto b = reinterpret_cast<__gm__ float *>(bias);
    auto out = reinterpret_cast<__gm__ float *>(output);
    uint32_t total = batch * features * dim;
    for (uint32_t index = 0; index < total; ++index) {
        uint32_t d = index % dim;
        uint32_t feature = (index / dim) % features;
        uint32_t batch_id = index / (dim * features);
        float sum = 0.0f;
        uint32_t valid_count = 0;
        for (uint32_t k = 0; k < bag; ++k) {
            int32_t id = ids[(batch_id * features + feature) * bag + k];
            if (id != padding_idx && id >= 0 && (uint32_t)id < vocab) {
                sum += emb[(uint32_t)id * dim + d];
                ++valid_count;
            }
        }
        if (mean_pool && valid_count > 0) sum /= valid_count;
        if (bias != nullptr) sum += b[feature * dim + d];
        out[index] = sum;
    }
}

extern "C" int launch_categorical_embedding_bag(void* stream, uint32_t grid,
    uint8_t* indices, uint8_t* table, uint8_t* bias, uint8_t* output,
    uint32_t batch, uint32_t features, uint32_t bag, uint32_t vocab,
    uint32_t dim, bool mean_pool, int32_t padding_idx) {
    cann_bench_categorical_embedding_bag<<<grid, nullptr, stream>>>(indices, table,
        bias, output, batch, features, bag, vocab, dim, mean_pool, padding_idx);
    return aclrtPeekAtLastError(ACL_RT_THREAD_LEVEL);
}

extern "C" [[bisheng::core_ratio(0, 1)]] __global__ __aicore__
void cann_bench_grid_sampler_nearest(GM_ADDR input, GM_ADDR indices, GM_ADDR output,
    uint32_t batch, uint32_t channels, uint32_t in_d, uint32_t in_h, uint32_t in_w,
    uint32_t out_d, uint32_t out_h, uint32_t out_w) {
    if ASCEND_IS_AIC { return; }
    auto x = reinterpret_cast<__gm__ float *>(input);
    auto ids = reinterpret_cast<__gm__ int32_t *>(indices);
    auto y = reinterpret_cast<__gm__ float *>(output);
    uint32_t total = batch * channels * out_d * out_h * out_w;
    for (uint32_t index = 0; index < total; ++index) {
        uint32_t ow = index % out_w;
        uint32_t oh = (index / out_w) % out_h;
        uint32_t od = (index / (out_w * out_h)) % out_d;
        uint32_t c = (index / (out_w * out_h * out_d)) % channels;
        uint32_t b = index / (out_w * out_h * out_d * channels);
        uint32_t voxel = ((b * out_d + od) * out_h + oh) * out_w + ow;
        int32_t base = ids[voxel * 3];
        int32_t h = ids[voxel * 3 + 1];
        int32_t w = ids[voxel * 3 + 2];
        if (base < 0 || h < 0 || w < 0) y[index] = 0.0f;
        // PyTorch's public contract is NCDHW.  Keep the channel dimension
        // outside the spatial product when translating the packed address.
        // The previous expression treated the input as NDHWC and silently
        // returned wrong values for every channel count greater than one.
        else y[index] = x[(((b * channels + c) * in_d + (uint32_t)base) * in_h + (uint32_t)h) * in_w + (uint32_t)w];
    }
}

extern "C" int launch_grid_sampler_nearest(void* stream, uint32_t grid,
    uint8_t* input, uint8_t* indices, uint8_t* output, uint32_t batch,
    uint32_t channels, uint32_t in_d, uint32_t in_h, uint32_t in_w,
    uint32_t out_d, uint32_t out_h, uint32_t out_w) {
    cann_bench_grid_sampler_nearest<<<grid, nullptr, stream>>>(input, indices,
        output, batch, channels, in_d, in_h, in_w, out_d, out_h, out_w);
    return aclrtPeekAtLastError(ACL_RT_THREAD_LEVEL);
}

extern "C" [[bisheng::core_ratio(0, 1)]] __global__ __aicore__
void cann_bench_nms(GM_ADDR boxes, GM_ADDR scores, GM_ADDR output, GM_ADDR count,
                    uint32_t n, float threshold) {
    if ASCEND_IS_AIC { return; }
    auto b = reinterpret_cast<__gm__ float *>(boxes);
    auto s = reinterpret_cast<__gm__ float *>(scores);
    auto out = reinterpret_cast<__gm__ int64_t *>(output);
    auto cnt = reinterpret_cast<__gm__ int32_t *>(count);
    uint32_t kept = 0;
    for (uint32_t iter = 0; iter < n; ++iter) {
        float best = -3.402823466e+38f; int32_t best_id = -1;
        for (uint32_t i = 0; i < n; ++i) {
            bool suppressed = false;
            for (uint32_t k = 0; k < kept; ++k) {
                int32_t j = (int32_t)out[k];
                float xx1 = b[i*4] > b[j*4] ? b[i*4] : b[j*4];
                float yy1 = b[i*4+1] > b[j*4+1] ? b[i*4+1] : b[j*4+1];
                float xx2 = b[i*4+2] < b[j*4+2] ? b[i*4+2] : b[j*4+2];
                float yy2 = b[i*4+3] < b[j*4+3] ? b[i*4+3] : b[j*4+3];
                float iw = xx2 - xx1 > 0 ? xx2 - xx1 : 0;
                float ih = yy2 - yy1 > 0 ? yy2 - yy1 : 0;
                float inter = iw * ih;
                float ai = (b[i*4+2]-b[i*4])*(b[i*4+3]-b[i*4+1]);
                float aj = (b[j*4+2]-b[j*4])*(b[j*4+3]-b[j*4+1]);
                float iou = inter / (ai + aj - inter + 1e-6f);
                if (iou > threshold) { suppressed = true; break; }
            }
            if (!suppressed && s[i] > best) { best = s[i]; best_id = (int32_t)i; }
        }
        if (best_id < 0) break;
        out[kept++] = best_id;
    }
    *cnt = (int32_t)kept;
}

extern "C" int launch_nms(void* stream, uint32_t grid, uint8_t* boxes,
    uint8_t* scores, uint8_t* output, uint8_t* count, uint32_t n, float threshold) {
    cann_bench_nms<<<grid, nullptr, stream>>>(boxes, scores, output, count, n, threshold);
    return aclrtPeekAtLastError(ACL_RT_THREAD_LEVEL);
}

extern "C" [[bisheng::core_ratio(0, 1)]] __global__ __aicore__
void cann_bench_unique_i32(GM_ADDR input, GM_ADDR output, GM_ADDR inverse,
                           GM_ADDR count, uint32_t n) {
    if ASCEND_IS_AIC { return; }
    auto x = reinterpret_cast<__gm__ int32_t *>(input);
    auto y = reinterpret_cast<__gm__ int32_t *>(output);
    auto inv = reinterpret_cast<__gm__ int64_t *>(inverse);
    auto cnt = reinterpret_cast<__gm__ int32_t *>(count);
    // torch.unique's default contract returns sorted unique values.  Select
    // the next minimum value in ascending order, then fill inverse indices
    // against that sorted table.  The task sizes are intentionally bounded,
    // and this scalar implementation keeps the ordering deterministic across
    // cores and CANN versions.
    uint32_t unique_count = 0;
    for (uint32_t i = 0; i < n; ++i) {
        int32_t value = x[i];
        bool already_present = false;
        for (uint32_t j = 0; j < unique_count; ++j) {
            if (y[j] == value) {
                already_present = true;
                break;
            }
        }
        if (!already_present) {
            uint32_t position = unique_count;
            while (position > 0 && y[position - 1] > value) {
                y[position] = y[position - 1];
                --position;
            }
            y[position] = value;
            ++unique_count;
        }
    }
    for (uint32_t i = 0; i < n; ++i) {
        int32_t position = 0;
        while (position < static_cast<int32_t>(unique_count) && y[position] != x[i]) {
            ++position;
        }
        inv[i] = position;
    }
    *cnt = (int32_t)unique_count;
}

extern "C" int launch_unique_i32(void* stream, uint32_t grid, uint8_t* input,
    uint8_t* output, uint8_t* inverse, uint8_t* count, uint32_t n) {
    cann_bench_unique_i32<<<grid, nullptr, stream>>>(input, output, inverse, count, n);
    return aclrtPeekAtLastError(ACL_RT_THREAD_LEVEL);
}

extern "C" [[bisheng::core_ratio(0, 1)]] __global__ __aicore__
void cann_bench_moe_reroute_f32(GM_ADDR tokens, GM_ADDR indices, GM_ADDR output,
                                uint32_t token_count, uint32_t hidden) {
    if ASCEND_IS_AIC { return; }
    auto src = reinterpret_cast<__gm__ float *>(tokens);
    auto idx = reinterpret_cast<__gm__ int32_t *>(indices);
    auto dst = reinterpret_cast<__gm__ float *>(output);
    uint32_t total = token_count * hidden;
    for (uint32_t i = 0; i < total; ++i) {
        uint32_t d = i % hidden;
        uint32_t row = i / hidden;
        dst[i] = src[(uint32_t)idx[row] * hidden + d];
    }
}

extern "C" int launch_moe_reroute_f32(void* stream, uint32_t grid, uint8_t* tokens,
    uint8_t* indices, uint8_t* output, uint32_t token_count, uint32_t hidden) {
    cann_bench_moe_reroute_f32<<<grid, nullptr, stream>>>(tokens, indices, output, token_count, hidden);
    return aclrtPeekAtLastError(ACL_RT_THREAD_LEVEL);
}

extern "C" [[bisheng::core_ratio(0, 1)]] __global__ __aicore__
void cann_bench_conv2d(GM_ADDR input, GM_ADDR filter, GM_ADDR bias, GM_ADDR output,
    uint32_t batch, uint32_t in_channels, uint32_t in_h, uint32_t in_w,
    uint32_t out_channels, uint32_t kernel_h, uint32_t kernel_w,
    uint32_t stride_h, uint32_t stride_w, uint32_t dilation_h, uint32_t dilation_w,
    int32_t pad_top, int32_t pad_left, uint32_t out_h, uint32_t out_w) {
    if ASCEND_IS_AIC { return; }
    auto x = reinterpret_cast<__gm__ float *>(input);
    auto w = reinterpret_cast<__gm__ float *>(filter);
    auto b = reinterpret_cast<__gm__ float *>(bias);
    auto y = reinterpret_cast<__gm__ float *>(output);
    uint32_t total = batch * out_channels * out_h * out_w;
    for (uint32_t index = 0; index < total; ++index) {
        uint32_t ow = index % out_w;
        uint32_t oh = (index / out_w) % out_h;
        uint32_t oc = (index / (out_w * out_h)) % out_channels;
        uint32_t n = index / (out_w * out_h * out_channels);
        float sum = b[oc];
        for (uint32_t ic = 0; ic < in_channels; ++ic) {
            for (uint32_t kh = 0; kh < kernel_h; ++kh) {
                int32_t ih = (int32_t)(oh * stride_h + kh * dilation_h) - pad_top;
                if (ih < 0 || (uint32_t)ih >= in_h) continue;
                for (uint32_t kw = 0; kw < kernel_w; ++kw) {
                    int32_t iw = (int32_t)(ow * stride_w + kw * dilation_w) - pad_left;
                    if (iw < 0 || (uint32_t)iw >= in_w) continue;
                    sum += x[((n * in_channels + ic) * in_h + (uint32_t)ih) * in_w + (uint32_t)iw]
                        * w[((oc * in_channels + ic) * kernel_h + kh) * kernel_w + kw];
                }
            }
        }
        y[index] = sum;
    }
}

extern "C" int launch_conv2d(void* stream, uint32_t grid, uint8_t* input,
    uint8_t* filter, uint8_t* bias, uint8_t* output, uint32_t batch,
    uint32_t in_channels, uint32_t in_h, uint32_t in_w, uint32_t out_channels,
    uint32_t kernel_h, uint32_t kernel_w, uint32_t stride_h, uint32_t stride_w,
    uint32_t dilation_h, uint32_t dilation_w, int32_t pad_top, int32_t pad_left,
    uint32_t out_h, uint32_t out_w) {
    cann_bench_conv2d<<<grid, nullptr, stream>>>(input, filter, bias, output,
        batch, in_channels, in_h, in_w, out_channels, kernel_h, kernel_w,
        stride_h, stride_w, dilation_h, dilation_w, pad_top, pad_left, out_h, out_w);
    return aclrtPeekAtLastError(ACL_RT_THREAD_LEVEL);
}

extern "C" [[bisheng::core_ratio(0, 1)]] __global__ __aicore__
void cann_bench_depthwise_conv2d(GM_ADDR input, GM_ADDR filter, GM_ADDR bias,
    GM_ADDR output, uint32_t batch, uint32_t channels, uint32_t in_h, uint32_t in_w,
    uint32_t kernel_h, uint32_t kernel_w, uint32_t stride_h, uint32_t stride_w,
    uint32_t dilation_h, uint32_t dilation_w, int32_t pad_top, int32_t pad_left,
    uint32_t out_h, uint32_t out_w) {
    if ASCEND_IS_AIC { return; }
    auto x = reinterpret_cast<__gm__ float *>(input); auto w = reinterpret_cast<__gm__ float *>(filter);
    auto b = reinterpret_cast<__gm__ float *>(bias); auto y = reinterpret_cast<__gm__ float *>(output);
    uint32_t total = batch * channels * out_h * out_w;
    for (uint32_t index = 0; index < total; ++index) {
        uint32_t ow=index%out_w, oh=(index/out_w)%out_h, c=(index/(out_w*out_h))%channels, n=index/(out_w*out_h*channels);
        float sum=b[c];
        for (uint32_t kh=0; kh<kernel_h; ++kh) { int32_t ih=(int32_t)(oh*stride_h+kh*dilation_h)-pad_top; if(ih<0||(uint32_t)ih>=in_h) continue;
            for (uint32_t kw=0; kw<kernel_w; ++kw) { int32_t iw=(int32_t)(ow*stride_w+kw*dilation_w)-pad_left; if(iw<0||(uint32_t)iw>=in_w) continue;
                sum += x[((n*channels+c)*in_h+(uint32_t)ih)*in_w+(uint32_t)iw] * w[(c*kernel_h+kh)*kernel_w+kw];
            }
        }
        y[index]=sum;
    }
}

extern "C" int launch_depthwise_conv2d(void* stream, uint32_t grid, uint8_t* input,
    uint8_t* filter, uint8_t* bias, uint8_t* output, uint32_t batch, uint32_t channels,
    uint32_t in_h, uint32_t in_w, uint32_t kernel_h, uint32_t kernel_w,
    uint32_t stride_h, uint32_t stride_w, uint32_t dilation_h, uint32_t dilation_w,
    int32_t pad_top, int32_t pad_left, uint32_t out_h, uint32_t out_w) {
    cann_bench_depthwise_conv2d<<<grid, nullptr, stream>>>(input, filter, bias, output, batch, channels, in_h, in_w, kernel_h, kernel_w, stride_h, stride_w, dilation_h, dilation_w, pad_top, pad_left, out_h, out_w);
    return aclrtPeekAtLastError(ACL_RT_THREAD_LEVEL);
}



extern "C" int launch_exp(void* stream, uint32_t grid, uint8_t* input,
                           uint8_t* output, uint32_t count, float scale,
                           float shift, float base_log) {
    cann_bench_exp<<<grid, nullptr, stream>>>(input, output, count, scale, shift,
                                                base_log);
    return aclrtPeekAtLastError(ACL_RT_THREAD_LEVEL);
}

extern "C" int launch_swiglu(void* stream, uint32_t grid, uint8_t* first,
                              uint8_t* second, uint8_t* output, uint32_t count) {
    cann_bench_swiglu<<<grid, nullptr, stream>>>(first, second, output, count);
    return aclrtPeekAtLastError(ACL_RT_THREAD_LEVEL);
}

extern "C" int launch_gcd(void* stream, uint32_t grid, uint8_t* first,
                           uint8_t* second, uint8_t* output, uint32_t count) {
    cann_bench_gcd<<<grid, nullptr, stream>>>(first, second, output, count);
    return aclrtPeekAtLastError(ACL_RT_THREAD_LEVEL);
}

extern "C" int launch_argmax(void* stream, uint32_t grid, uint8_t* input,
                              uint8_t* output, uint32_t rows,
                              uint32_t width) {
    cann_bench_argmax<<<grid, nullptr, stream>>>(input, output, rows, width);
    return aclrtPeekAtLastError(ACL_RT_THREAD_LEVEL);
}

extern "C" int launch_transpose(void* stream, uint32_t grid, uint8_t* input,
                                  uint8_t* output, uint32_t rows,
                                  uint32_t columns) {
    cann_bench_transpose<<<grid, nullptr, stream>>>(input, output, rows, columns);
    return aclrtPeekAtLastError(ACL_RT_THREAD_LEVEL);
}

extern "C" int launch_gather_f32_dim0(void* stream, uint32_t grid,
                                        uint8_t* input, uint8_t* indices,
                                        uint8_t* output, uint32_t output_rows,
                                        uint32_t columns) {
    cann_bench_gather_f32_dim0<<<grid, nullptr, stream>>>(
        input, indices, output, output_rows, columns);
    return aclrtPeekAtLastError(ACL_RT_THREAD_LEVEL);
}

extern "C" int launch_gather_i32_dim0(void* stream, uint32_t grid,
                                        uint8_t* input, uint8_t* indices,
                                        uint8_t* output, uint32_t output_rows,
                                        uint32_t columns) {
    cann_bench_gather_i32_dim0<<<grid, nullptr, stream>>>(
        input, indices, output, output_rows, columns);
    return aclrtPeekAtLastError(ACL_RT_THREAD_LEVEL);
}

extern "C" int launch_strided_slice_f32(void* stream, uint32_t grid,
                                          uint8_t* input, uint8_t* output,
                                          uint32_t output_count, uint32_t begin,
                                          uint32_t stride) {
    cann_bench_strided_slice_f32<<<grid, nullptr, stream>>>(
        input, output, output_count, begin, stride);
    return aclrtPeekAtLastError(ACL_RT_THREAD_LEVEL);
}

extern "C" int launch_strided_slice_i32(void* stream, uint32_t grid,
                                          uint8_t* input, uint8_t* output,
                                          uint32_t output_count, uint32_t begin,
                                          uint32_t stride) {
    cann_bench_strided_slice_i32<<<grid, nullptr, stream>>>(
        input, output, output_count, begin, stride);
    return aclrtPeekAtLastError(ACL_RT_THREAD_LEVEL);
}

extern "C" int launch_scatter_f32_dim0(void* stream, uint32_t grid,
                                         uint8_t* data, uint8_t* indices,
                                         uint8_t* updates, uint8_t* output,
                                         uint32_t data_count, uint32_t update_count) {
    cann_bench_scatter_f32_dim0<<<grid, nullptr, stream>>>(
        data, indices, updates, output, data_count, update_count);
    return aclrtPeekAtLastError(ACL_RT_THREAD_LEVEL);
}

extern "C" int launch_scatter_i32_dim0(void* stream, uint32_t grid,
                                         uint8_t* data, uint8_t* indices,
                                         uint8_t* updates, uint8_t* output,
                                         uint32_t data_count, uint32_t update_count) {
    cann_bench_scatter_i32_dim0<<<grid, nullptr, stream>>>(
        data, indices, updates, output, data_count, update_count);
    return aclrtPeekAtLastError(ACL_RT_THREAD_LEVEL);
}

extern "C" int launch_unsorted_segment_sum_f32(void* stream, uint32_t grid,
                                                 uint8_t* data, uint8_t* segment_ids,
                                                 uint8_t* output, uint32_t rows,
                                                 uint32_t inner, uint32_t num_segments) {
    cann_bench_unsorted_segment_sum_f32<<<grid, nullptr, stream>>>(
        data, segment_ids, output, rows, inner, num_segments);
    return aclrtPeekAtLastError(ACL_RT_THREAD_LEVEL);
}

extern "C" int launch_unsorted_segment_sum_i32(void* stream, uint32_t grid,
                                                 uint8_t* data, uint8_t* segment_ids,
                                                 uint8_t* output, uint32_t rows,
                                                 uint32_t inner, uint32_t num_segments) {
    cann_bench_unsorted_segment_sum_i32<<<grid, nullptr, stream>>>(
        data, segment_ids, output, rows, inner, num_segments);
    return aclrtPeekAtLastError(ACL_RT_THREAD_LEVEL);
}

extern "C" int launch_topk_f32_1d(void* stream, uint32_t grid, uint8_t* input,
                                    uint8_t* output_values, uint8_t* output_indices,
                                    uint32_t count, uint32_t k, bool largest) {
    cann_bench_topk_f32_1d<<<grid, nullptr, stream>>>(
        input, output_values, output_indices, count, k, largest);
    return aclrtPeekAtLastError(ACL_RT_THREAD_LEVEL);
}

extern "C" int launch_kv_cache_append_f32(void* stream, uint32_t grid,
                                            uint8_t* k_cache, uint8_t* v_cache,
                                            uint8_t* new_k, uint8_t* new_v,
                                            uint8_t* slot_mapping, uint8_t* k_output,
                                            uint8_t* v_output, uint32_t cache_count,
                                            uint32_t token_count, uint32_t token_size) {
    cann_bench_kv_cache_append_f32<<<grid, nullptr, stream>>>(
        k_cache, v_cache, new_k, new_v, slot_mapping, k_output, v_output,
        cache_count, token_count, token_size);
    return aclrtPeekAtLastError(ACL_RT_THREAD_LEVEL);
}

extern "C" int launch_rope_f32(void* stream, uint32_t grid, uint8_t* query,
                                 uint8_t* key, uint8_t* cosine, uint8_t* sine,
                                 uint8_t* query_output, uint8_t* key_output,
                                 uint32_t batch, uint32_t sequence, uint32_t heads,
                                 uint32_t dimension, uint32_t layout, bool interleaved) {
    cann_bench_rope_f32<<<grid, nullptr, stream>>>(
        query, key, cosine, sine, query_output, key_output, batch, sequence,
        heads, dimension, layout, interleaved);
    return aclrtPeekAtLastError(ACL_RT_THREAD_LEVEL);
}

extern "C" int launch_cummin_f32(void* stream, uint32_t grid, uint8_t* input,
                                  uint8_t* output, uint8_t* indices,
                                  uint32_t rows, uint32_t width) {
    cann_bench_cummin_f32<<<grid, nullptr, stream>>>(input, output, indices, rows, width);
    return aclrtPeekAtLastError(ACL_RT_THREAD_LEVEL);
}

extern "C" int launch_cummin_i32(void* stream, uint32_t grid, uint8_t* input,
                                  uint8_t* output, uint8_t* indices,
                                  uint32_t rows, uint32_t width) {
    cann_bench_cummin_i32<<<grid, nullptr, stream>>>(input, output, indices, rows, width);
    return aclrtPeekAtLastError(ACL_RT_THREAD_LEVEL);
}

extern "C" int launch_dynamic_quant_f32(void* stream, uint32_t grid, uint8_t* input,
                                          uint8_t* output, uint8_t* scales,
                                          uint32_t rows, uint32_t width) {
    cann_bench_dynamic_quant_f32<<<grid, nullptr, stream>>>(input, output, scales, rows, width);
    return aclrtPeekAtLastError(ACL_RT_THREAD_LEVEL);
}

extern "C" int launch_softmax(void* stream, uint32_t grid, uint8_t* input,
                                uint8_t* output, uint32_t rows,
                                uint32_t width) {
    cann_bench_softmax<<<grid, nullptr, stream>>>(input, output, rows, width);
    return aclrtPeekAtLastError(ACL_RT_THREAD_LEVEL);
}
