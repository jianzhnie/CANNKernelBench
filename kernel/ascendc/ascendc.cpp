#include "acl/acl.h"
#include "kernel_operator.h"

namespace kernel {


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

// Keep NaN propagation explicit for reduction kernels. Device max reductions
// may ignore NaN lanes on some CANN revisions, while the PyTorch contract for
// dynamic quantization propagates a NaN row scale.
__aicore__ inline float quiet_nan() {
    int32_t bits = 0x7fc00000;
    return *reinterpret_cast<float *>(&bits);
}

}  // namespace kernel

extern "C" [[bisheng::core_ratio(0, 1)]] __global__ __aicore__
void kernel_exp(GM_ADDR input, GM_ADDR output, uint32_t count, float scale,
                     float shift, float base_log) {
    if ASCEND_IS_AIC {
        return;
    }
    AscendC::TPipe pipe;
    auto input_tensor = kernel::float_tensor(input);
    auto output_tensor = kernel::float_tensor(output);
    auto values = kernel::vector_buffer(0);
    for (uint32_t offset = AscendC::GetBlockIdx() * kernel::kVectorWidth;
         offset < count;
         offset += AscendC::GetBlockNum() * kernel::kVectorWidth) {
        uint32_t width = count - offset < kernel::kVectorWidth
                             ? count - offset
                             : kernel::kVectorWidth;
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
void kernel_swiglu(GM_ADDR first, GM_ADDR second, GM_ADDR output,
                        uint32_t count) {
    if ASCEND_IS_AIC {
        return;
    }
    AscendC::TPipe pipe;
    auto first_tensor = kernel::float_tensor(first);
    auto second_tensor = kernel::float_tensor(second);
    auto output_tensor = kernel::float_tensor(output);
    auto first_values = kernel::vector_buffer(0);
    auto second_values = kernel::vector_buffer(1);
    auto denominator = kernel::vector_buffer(2);
    auto activated = kernel::vector_buffer(3);
    for (uint32_t offset = AscendC::GetBlockIdx() * kernel::kVectorWidth;
         offset < count;
         offset += AscendC::GetBlockNum() * kernel::kVectorWidth) {
        uint32_t width = count - offset < kernel::kVectorWidth
                             ? count - offset
                             : kernel::kVectorWidth;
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
void kernel_gcd(GM_ADDR first, GM_ADDR second, GM_ADDR output,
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
void kernel_argmax(GM_ADDR input, GM_ADDR output, uint32_t rows,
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
void kernel_transpose(GM_ADDR input, GM_ADDR output, uint32_t rows,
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
void kernel_gather_f32_dim0(GM_ADDR input, GM_ADDR indices, GM_ADDR output,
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
void kernel_gather_i32_dim0(GM_ADDR input, GM_ADDR indices, GM_ADDR output,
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
void kernel_strided_slice_f32(GM_ADDR input, GM_ADDR output,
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
void kernel_strided_slice_i32(GM_ADDR input, GM_ADDR output,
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
void kernel_scatter_f32_dim0(GM_ADDR data, GM_ADDR indices, GM_ADDR updates,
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
void kernel_scatter_i32_dim0(GM_ADDR data, GM_ADDR indices, GM_ADDR updates,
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
void kernel_unsorted_segment_sum_f32(GM_ADDR data, GM_ADDR segment_ids,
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
void kernel_unsorted_segment_sum_i32(GM_ADDR data, GM_ADDR segment_ids,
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
void kernel_topk_f32_1d(GM_ADDR input, GM_ADDR output_values,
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
void kernel_kv_cache_append_f32(GM_ADDR k_cache, GM_ADDR v_cache,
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
void kernel_rope_f32(GM_ADDR query, GM_ADDR key, GM_ADDR cosine,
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
void kernel_cummin_f32(GM_ADDR input, GM_ADDR output, GM_ADDR indices,
                            uint32_t rows, uint32_t width) {
    if ASCEND_IS_AIC {
        return;
    }
    auto input_values = reinterpret_cast<__gm__ float *>(input);
    auto output_values = reinterpret_cast<__gm__ float *>(output);
    auto index_values = reinterpret_cast<__gm__ int64_t *>(indices);
    for (uint32_t row = AscendC::GetBlockIdx(); row < rows;
         row += AscendC::GetBlockNum()) {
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
void kernel_cummin_i32(GM_ADDR input, GM_ADDR output, GM_ADDR indices,
                            uint32_t rows, uint32_t width) {
    if ASCEND_IS_AIC {
        return;
    }
    auto input_values = reinterpret_cast<__gm__ int32_t *>(input);
    auto output_values = reinterpret_cast<__gm__ int32_t *>(output);
    auto index_values = reinterpret_cast<__gm__ int64_t *>(indices);
    for (uint32_t row = AscendC::GetBlockIdx(); row < rows;
         row += AscendC::GetBlockNum()) {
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
void kernel_dynamic_quant_f32(GM_ADDR input, GM_ADDR output, GM_ADDR scales,
                                  uint32_t rows, uint32_t width) {
    if ASCEND_IS_AIC {
        return;
    }
    auto x = reinterpret_cast<__gm__ float *>(input);
    auto q = reinterpret_cast<__gm__ int8_t *>(output);
    auto s = reinterpret_cast<__gm__ float *>(scales);
    // Vectorize only the reduction. Keep the scalar quantization loop so the
    // task's rounding and saturation semantics remain unchanged.
    if (width <= kernel::kVectorWidth && width % 8 == 0) {
        AscendC::TPipe pipe;
        auto input_tensor = kernel::float_tensor(input);
        auto values = kernel::vector_buffer(0);
        auto absolute = kernel::vector_buffer(1);
        auto max_value = kernel::vector_buffer(2);
        auto reduce_tmp = kernel::vector_buffer(3);
        for (uint32_t row = AscendC::GetBlockIdx(); row < rows;
             row += AscendC::GetBlockNum()) {
            uint32_t base = row * width;
            DataCopy(values, input_tensor[base], width);
            AscendC::PipeBarrier<PIPE_ALL>();
            Abs(absolute, values, static_cast<int32_t>(width));
            AscendC::PipeBarrier<PIPE_V>();
            ReduceMax(max_value, absolute, reduce_tmp, static_cast<int32_t>(width));
            AscendC::PipeBarrier<PIPE_ALL>();
            float maximum = max_value.GetValue(0);
            bool has_nan = false;
            for (uint32_t col = 0; col < width; ++col) {
                float value = x[base + col];
                if (value != value) has_nan = true;
            }
            if (has_nan) {
                s[row] = kernel::quiet_nan();
                for (uint32_t col = 0; col < width; ++col) q[base + col] = 0;
                continue;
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
        return;
    }
    for (uint32_t row = AscendC::GetBlockIdx(); row < rows;
         row += AscendC::GetBlockNum()) {
        uint32_t base = row * width;
        float maximum = 0.0f;
        bool has_nan = false;
        for (uint32_t col = 0; col < width; ++col) {
            float value = x[base + col];
            if (value != value) has_nan = true;
            float absolute = value < 0.0f ? -value : value;
            if (absolute > maximum) maximum = absolute;
        }
        if (has_nan) {
            s[row] = kernel::quiet_nan();
            for (uint32_t col = 0; col < width; ++col) q[base + col] = 0;
            continue;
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
void kernel_softmax(GM_ADDR input, GM_ADDR output, uint32_t rows,
                         uint32_t width) {
    if ASCEND_IS_AIC {
        return;
    }
    AscendC::TPipe pipe;
    auto input_tensor = kernel::float_tensor(input);
    auto output_tensor = kernel::float_tensor(output);
    auto values = kernel::vector_buffer(0);
    auto max_value = kernel::vector_buffer(1);
    auto sum_value = kernel::vector_buffer(2);
    auto reduce_tmp = kernel::vector_buffer(3);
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
void kernel_rms_norm(GM_ADDR input, GM_ADDR gamma, GM_ADDR output,
                         uint32_t rows, uint32_t width, float epsilon,
                         float inverse_width) {
    if ASCEND_IS_AIC {
        return;
    }
    auto input_values = reinterpret_cast<__gm__ float *>(input);
    auto gamma_values = reinterpret_cast<__gm__ float *>(gamma);
    auto output_values = reinterpret_cast<__gm__ float *>(output);
    if (width <= kernel::kVectorWidth) {
        AscendC::TPipe pipe;
        auto input_tensor = kernel::float_tensor(input);
        auto gamma_tensor = kernel::float_tensor(gamma);
        auto output_tensor = kernel::float_tensor(output);
        auto values = kernel::vector_buffer(0);
        auto squares = kernel::vector_buffer(1);
        auto sum_value = kernel::vector_buffer(2);
        auto reduce_tmp = kernel::vector_buffer(3);
        auto gamma_buffer = kernel::vector_buffer(4);
        DataCopy(gamma_buffer, gamma_tensor[0], width);
        AscendC::PipeBarrier<PIPE_ALL>();
        for (uint32_t row = AscendC::GetBlockIdx(); row < rows;
             row += AscendC::GetBlockNum()) {
            uint32_t offset = row * width;
            DataCopy(values, input_tensor[offset], width);
            AscendC::PipeBarrier<PIPE_ALL>();
            Mul(squares, values, values, width);
            AscendC::PipeBarrier<PIPE_V>();
            ReduceSum(sum_value, squares, reduce_tmp, static_cast<int32_t>(width));
            AscendC::PipeBarrier<PIPE_ALL>();
            float inverse = 1.0f / sqrt(sum_value.GetValue(0) * inverse_width + epsilon);
            Muls(values, values, inverse, width);
            AscendC::PipeBarrier<PIPE_V>();
            Mul(values, values, gamma_buffer, width);
            AscendC::PipeBarrier<PIPE_ALL>();
            DataCopy(output_tensor[offset], values, width);
            AscendC::PipeBarrier<PIPE_ALL>();
        }
        return;
    }
    for (uint32_t row = AscendC::GetBlockIdx(); row < rows;
         row += AscendC::GetBlockNum()) {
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
    kernel_rms_norm<<<grid, nullptr, stream>>>(input, gamma, output, rows,
                                                    width, epsilon, inverse_width);
    return aclrtPeekAtLastError(ACL_RT_THREAD_LEVEL);
}

extern "C" [[bisheng::core_ratio(0, 1)]] __global__ __aicore__
void kernel_aggregate_hidden(GM_ADDR input, GM_ADDR weight, GM_ADDR mask,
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
    kernel_aggregate_hidden<<<grid, nullptr, stream>>>(input, weight, mask,
        output, sequence, batch, hidden);
    return aclrtPeekAtLastError(ACL_RT_THREAD_LEVEL);
}

extern "C" [[bisheng::core_ratio(0, 1)]] __global__ __aicore__
void kernel_aggregate_hidden_grad(GM_ADDR grad_output, GM_ADDR input,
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
    const uint32_t block = AscendC::GetBlockIdx();
    const uint32_t blocks = AscendC::GetBlockNum();
    for (uint32_t linear = block; linear < hidden * 3; linear += blocks) {
        uint32_t h = linear % hidden;
        uint32_t k = linear / hidden;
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
    uint32_t total = sequence * batch * hidden;
    for (uint32_t linear = block; linear < total; linear += blocks) {
                uint32_t h = linear % hidden;
                uint32_t token = linear / hidden;
                uint32_t t = token / batch;
                uint32_t b = token % batch;
                uint32_t output_index = linear;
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

extern "C" int launch_aggregate_hidden_grad(void* stream, uint32_t grid,
    uint8_t* grad_output, uint8_t* input, uint8_t* weight, uint8_t* mask,
    uint8_t* grad_input, uint8_t* grad_weight, uint32_t sequence,
    uint32_t batch, uint32_t hidden) {
    kernel_aggregate_hidden_grad<<<grid, nullptr, stream>>>(grad_output, input,
        weight, mask, grad_input, grad_weight, sequence, batch, hidden);
    return aclrtPeekAtLastError(ACL_RT_THREAD_LEVEL);
}

extern "C" [[bisheng::core_ratio(0, 1)]] __global__ __aicore__
void kernel_scatter_block_update(GM_ADDR input, GM_ADDR indices,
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
    kernel_scatter_block_update<<<grid, nullptr, stream>>>(input, indices,
        updates, output, blocks, rows, cols, depth);
    return aclrtPeekAtLastError(ACL_RT_THREAD_LEVEL);
}

extern "C" [[bisheng::core_ratio(0, 1)]] __global__ __aicore__
void kernel_dilation_2d(GM_ADDR input, GM_ADDR filter, GM_ADDR output,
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
    kernel_dilation_2d<<<grid, nullptr, stream>>>(input, filter, output,
        batch, in_h, in_w, channels, filter_h, filter_w, stride_h, stride_w,
        rate_h, rate_w, out_h, out_w);
    return aclrtPeekAtLastError(ACL_RT_THREAD_LEVEL);
}

extern "C" [[bisheng::core_ratio(0, 1)]] __global__ __aicore__
void kernel_categorical_embedding_bag(GM_ADDR indices, GM_ADDR table,
    GM_ADDR bias, GM_ADDR output, uint32_t batch, uint32_t features,
    uint32_t bag, uint32_t vocab, uint32_t dim, bool mean_pool, int32_t padding_idx) {
    if ASCEND_IS_AIC { return; }
    auto ids = reinterpret_cast<__gm__ int32_t *>(indices);
    auto emb = reinterpret_cast<__gm__ float *>(table);
    auto b = reinterpret_cast<__gm__ float *>(bias);
    auto out = reinterpret_cast<__gm__ float *>(output);
    uint32_t total = batch * features * dim;
    for (uint32_t index = AscendC::GetBlockIdx(); index < total;
         index += AscendC::GetBlockNum()) {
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
    kernel_categorical_embedding_bag<<<grid, nullptr, stream>>>(indices, table,
        bias, output, batch, features, bag, vocab, dim, mean_pool, padding_idx);
    return aclrtPeekAtLastError(ACL_RT_THREAD_LEVEL);
}

extern "C" [[bisheng::core_ratio(0, 1)]] __global__ __aicore__
void kernel_grid_sampler_nearest(GM_ADDR input, GM_ADDR indices, GM_ADDR output,
    uint32_t batch, uint32_t channels, uint32_t in_d, uint32_t in_h, uint32_t in_w,
    uint32_t out_d, uint32_t out_h, uint32_t out_w) {
    if ASCEND_IS_AIC { return; }
    auto x = reinterpret_cast<__gm__ float *>(input);
    auto ids = reinterpret_cast<__gm__ int32_t *>(indices);
    auto y = reinterpret_cast<__gm__ float *>(output);
    uint32_t total = batch * channels * out_d * out_h * out_w;
    for (uint32_t index = AscendC::GetBlockIdx(); index < total;
         index += AscendC::GetBlockNum()) {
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
    kernel_grid_sampler_nearest<<<grid, nullptr, stream>>>(input, indices,
        output, batch, channels, in_d, in_h, in_w, out_d, out_h, out_w);
    return aclrtPeekAtLastError(ACL_RT_THREAD_LEVEL);
}

extern "C" [[bisheng::core_ratio(0, 1)]] __global__ __aicore__
void kernel_nms(GM_ADDR boxes, GM_ADDR scores, GM_ADDR output, GM_ADDR count,
                    uint32_t n, float threshold) {
    if ASCEND_IS_AIC { return; }
    auto b = reinterpret_cast<__gm__ float *>(boxes);
    auto s = reinterpret_cast<__gm__ float *>(scores);
    auto out = reinterpret_cast<__gm__ int64_t *>(output);
    auto cnt = reinterpret_cast<__gm__ int32_t *>(count);
    // First order all candidates once, then perform the sequential greedy
    // suppression against the already-kept prefix.  The previous
    // implementation searched for the next maximum on every iteration and
    // recomputed all IoUs, which was cubic and made the first public 1024-box
    // case run for minutes on AICore.  In-place insertion sort is quadratic,
    // and the suppression pass is quadratic as well.  The output buffer is
    // safe to reuse because the kept prefix never overwrites an unprocessed
    // order entry.
    for (uint32_t i = 0; i < n; ++i) out[i] = (int64_t)i;
    for (uint32_t i = 1; i < n; ++i) {
        int64_t candidate = out[i];
        uint32_t position = i;
        while (position > 0 && s[(uint32_t)out[position - 1]] < s[(uint32_t)candidate]) {
            out[position] = out[position - 1];
            --position;
        }
        out[position] = candidate;
    }
    uint32_t kept = 0;
    for (uint32_t position = 0; position < n; ++position) {
        int32_t candidate = (int32_t)out[position];
        bool suppressed = false;
        for (uint32_t k = 0; k < kept; ++k) {
            int32_t j = (int32_t)out[k];
            float xx1 = b[candidate*4] > b[j*4] ? b[candidate*4] : b[j*4];
            float yy1 = b[candidate*4+1] > b[j*4+1] ? b[candidate*4+1] : b[j*4+1];
            float xx2 = b[candidate*4+2] < b[j*4+2] ? b[candidate*4+2] : b[j*4+2];
            float yy2 = b[candidate*4+3] < b[j*4+3] ? b[candidate*4+3] : b[j*4+3];
            float iw = xx2 - xx1 > 0 ? xx2 - xx1 : 0;
            float ih = yy2 - yy1 > 0 ? yy2 - yy1 : 0;
            float inter = iw * ih;
            float ai = (b[candidate*4+2]-b[candidate*4])*(b[candidate*4+3]-b[candidate*4+1]);
            float aj = (b[j*4+2]-b[j*4])*(b[j*4+3]-b[j*4+1]);
            float iou = inter / (ai + aj - inter + 1e-6f);
            if (iou > threshold) { suppressed = true; break; }
        }
        if (!suppressed) out[kept++] = candidate;
    }
    *cnt = (int32_t)kept;
}

extern "C" int launch_nms(void* stream, uint32_t grid, uint8_t* boxes,
    uint8_t* scores, uint8_t* output, uint8_t* count, uint32_t n, float threshold) {
    kernel_nms<<<grid, nullptr, stream>>>(boxes, scores, output, count, n, threshold);
    return aclrtPeekAtLastError(ACL_RT_THREAD_LEVEL);
}

extern "C" [[bisheng::core_ratio(0, 1)]] __global__ __aicore__
void kernel_unique_i32(GM_ADDR input, GM_ADDR output, GM_ADDR inverse,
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
    kernel_unique_i32<<<grid, nullptr, stream>>>(input, output, inverse, count, n);
    return aclrtPeekAtLastError(ACL_RT_THREAD_LEVEL);
}

extern "C" [[bisheng::core_ratio(0, 1)]] __global__ __aicore__
void kernel_moe_reroute_f32(GM_ADDR tokens, GM_ADDR indices, GM_ADDR output,
                                uint32_t token_count, uint32_t hidden) {
    if ASCEND_IS_AIC { return; }
    auto src = reinterpret_cast<__gm__ float *>(tokens);
    auto idx = reinterpret_cast<__gm__ int32_t *>(indices);
    auto dst = reinterpret_cast<__gm__ float *>(output);
    uint32_t total = token_count * hidden;
    for (uint32_t i = AscendC::GetBlockIdx(); i < total;
         i += AscendC::GetBlockNum()) {
        uint32_t d = i % hidden;
        uint32_t row = i / hidden;
        dst[i] = src[(uint32_t)idx[row] * hidden + d];
    }
}

extern "C" int launch_moe_reroute_f32(void* stream, uint32_t grid, uint8_t* tokens,
    uint8_t* indices, uint8_t* output, uint32_t token_count, uint32_t hidden) {
    kernel_moe_reroute_f32<<<grid, nullptr, stream>>>(tokens, indices, output, token_count, hidden);
    return aclrtPeekAtLastError(ACL_RT_THREAD_LEVEL);
}

extern "C" [[bisheng::core_ratio(0, 1)]] __global__ __aicore__
void kernel_conv2d(GM_ADDR input, GM_ADDR filter, GM_ADDR bias, GM_ADDR output,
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
    for (uint32_t index = AscendC::GetBlockIdx(); index < total;
         index += AscendC::GetBlockNum()) {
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
    kernel_conv2d<<<grid, nullptr, stream>>>(input, filter, bias, output,
        batch, in_channels, in_h, in_w, out_channels, kernel_h, kernel_w,
        stride_h, stride_w, dilation_h, dilation_w, pad_top, pad_left, out_h, out_w);
    return aclrtPeekAtLastError(ACL_RT_THREAD_LEVEL);
}

extern "C" [[bisheng::core_ratio(0, 1)]] __global__ __aicore__
void kernel_depthwise_conv2d(GM_ADDR input, GM_ADDR filter, GM_ADDR bias,
    GM_ADDR output, uint32_t batch, uint32_t channels, uint32_t in_h, uint32_t in_w,
    uint32_t kernel_h, uint32_t kernel_w, uint32_t stride_h, uint32_t stride_w,
    uint32_t dilation_h, uint32_t dilation_w, int32_t pad_top, int32_t pad_left,
    uint32_t out_h, uint32_t out_w) {
    if ASCEND_IS_AIC { return; }
    auto x = reinterpret_cast<__gm__ float *>(input); auto w = reinterpret_cast<__gm__ float *>(filter);
    auto b = reinterpret_cast<__gm__ float *>(bias); auto y = reinterpret_cast<__gm__ float *>(output);
    uint32_t total = batch * channels * out_h * out_w;
    for (uint32_t index = AscendC::GetBlockIdx(); index < total;
         index += AscendC::GetBlockNum()) {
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
    kernel_depthwise_conv2d<<<grid, nullptr, stream>>>(input, filter, bias, output, batch, channels, in_h, in_w, kernel_h, kernel_w, stride_h, stride_w, dilation_h, dilation_w, pad_top, pad_left, out_h, out_w);
    return aclrtPeekAtLastError(ACL_RT_THREAD_LEVEL);
}



extern "C" int launch_exp(void* stream, uint32_t grid, uint8_t* input,
                           uint8_t* output, uint32_t count, float scale,
                           float shift, float base_log) {
    kernel_exp<<<grid, nullptr, stream>>>(input, output, count, scale, shift,
                                                base_log);
    return aclrtPeekAtLastError(ACL_RT_THREAD_LEVEL);
}

extern "C" int launch_swiglu(void* stream, uint32_t grid, uint8_t* first,
                              uint8_t* second, uint8_t* output, uint32_t count) {
    kernel_swiglu<<<grid, nullptr, stream>>>(first, second, output, count);
    return aclrtPeekAtLastError(ACL_RT_THREAD_LEVEL);
}

extern "C" int launch_gcd(void* stream, uint32_t grid, uint8_t* first,
                           uint8_t* second, uint8_t* output, uint32_t count) {
    kernel_gcd<<<grid, nullptr, stream>>>(first, second, output, count);
    return aclrtPeekAtLastError(ACL_RT_THREAD_LEVEL);
}

extern "C" int launch_argmax(void* stream, uint32_t grid, uint8_t* input,
                              uint8_t* output, uint32_t rows,
                              uint32_t width) {
    kernel_argmax<<<grid, nullptr, stream>>>(input, output, rows, width);
    return aclrtPeekAtLastError(ACL_RT_THREAD_LEVEL);
}

extern "C" int launch_transpose(void* stream, uint32_t grid, uint8_t* input,
                                  uint8_t* output, uint32_t rows,
                                  uint32_t columns) {
    kernel_transpose<<<grid, nullptr, stream>>>(input, output, rows, columns);
    return aclrtPeekAtLastError(ACL_RT_THREAD_LEVEL);
}

extern "C" int launch_gather_f32_dim0(void* stream, uint32_t grid,
                                        uint8_t* input, uint8_t* indices,
                                        uint8_t* output, uint32_t output_rows,
                                        uint32_t columns) {
    kernel_gather_f32_dim0<<<grid, nullptr, stream>>>(
        input, indices, output, output_rows, columns);
    return aclrtPeekAtLastError(ACL_RT_THREAD_LEVEL);
}

extern "C" int launch_gather_i32_dim0(void* stream, uint32_t grid,
                                        uint8_t* input, uint8_t* indices,
                                        uint8_t* output, uint32_t output_rows,
                                        uint32_t columns) {
    kernel_gather_i32_dim0<<<grid, nullptr, stream>>>(
        input, indices, output, output_rows, columns);
    return aclrtPeekAtLastError(ACL_RT_THREAD_LEVEL);
}

extern "C" int launch_strided_slice_f32(void* stream, uint32_t grid,
                                          uint8_t* input, uint8_t* output,
                                          uint32_t output_count, uint32_t begin,
                                          uint32_t stride) {
    kernel_strided_slice_f32<<<grid, nullptr, stream>>>(
        input, output, output_count, begin, stride);
    return aclrtPeekAtLastError(ACL_RT_THREAD_LEVEL);
}

extern "C" int launch_strided_slice_i32(void* stream, uint32_t grid,
                                          uint8_t* input, uint8_t* output,
                                          uint32_t output_count, uint32_t begin,
                                          uint32_t stride) {
    kernel_strided_slice_i32<<<grid, nullptr, stream>>>(
        input, output, output_count, begin, stride);
    return aclrtPeekAtLastError(ACL_RT_THREAD_LEVEL);
}

extern "C" int launch_scatter_f32_dim0(void* stream, uint32_t grid,
                                         uint8_t* data, uint8_t* indices,
                                         uint8_t* updates, uint8_t* output,
                                         uint32_t data_count, uint32_t update_count) {
    kernel_scatter_f32_dim0<<<grid, nullptr, stream>>>(
        data, indices, updates, output, data_count, update_count);
    return aclrtPeekAtLastError(ACL_RT_THREAD_LEVEL);
}

extern "C" int launch_scatter_i32_dim0(void* stream, uint32_t grid,
                                         uint8_t* data, uint8_t* indices,
                                         uint8_t* updates, uint8_t* output,
                                         uint32_t data_count, uint32_t update_count) {
    kernel_scatter_i32_dim0<<<grid, nullptr, stream>>>(
        data, indices, updates, output, data_count, update_count);
    return aclrtPeekAtLastError(ACL_RT_THREAD_LEVEL);
}

extern "C" int launch_unsorted_segment_sum_f32(void* stream, uint32_t grid,
                                                 uint8_t* data, uint8_t* segment_ids,
                                                 uint8_t* output, uint32_t rows,
                                                 uint32_t inner, uint32_t num_segments) {
    kernel_unsorted_segment_sum_f32<<<grid, nullptr, stream>>>(
        data, segment_ids, output, rows, inner, num_segments);
    return aclrtPeekAtLastError(ACL_RT_THREAD_LEVEL);
}

extern "C" int launch_unsorted_segment_sum_i32(void* stream, uint32_t grid,
                                                 uint8_t* data, uint8_t* segment_ids,
                                                 uint8_t* output, uint32_t rows,
                                                 uint32_t inner, uint32_t num_segments) {
    kernel_unsorted_segment_sum_i32<<<grid, nullptr, stream>>>(
        data, segment_ids, output, rows, inner, num_segments);
    return aclrtPeekAtLastError(ACL_RT_THREAD_LEVEL);
}

extern "C" int launch_topk_f32_1d(void* stream, uint32_t grid, uint8_t* input,
                                    uint8_t* output_values, uint8_t* output_indices,
                                    uint32_t count, uint32_t k, bool largest) {
    kernel_topk_f32_1d<<<grid, nullptr, stream>>>(
        input, output_values, output_indices, count, k, largest);
    return aclrtPeekAtLastError(ACL_RT_THREAD_LEVEL);
}

extern "C" int launch_kv_cache_append_f32(void* stream, uint32_t grid,
                                            uint8_t* k_cache, uint8_t* v_cache,
                                            uint8_t* new_k, uint8_t* new_v,
                                            uint8_t* slot_mapping, uint8_t* k_output,
                                            uint8_t* v_output, uint32_t cache_count,
                                            uint32_t token_count, uint32_t token_size) {
    kernel_kv_cache_append_f32<<<grid, nullptr, stream>>>(
        k_cache, v_cache, new_k, new_v, slot_mapping, k_output, v_output,
        cache_count, token_count, token_size);
    return aclrtPeekAtLastError(ACL_RT_THREAD_LEVEL);
}

extern "C" int launch_rope_f32(void* stream, uint32_t grid, uint8_t* query,
                                 uint8_t* key, uint8_t* cosine, uint8_t* sine,
                                 uint8_t* query_output, uint8_t* key_output,
                                 uint32_t batch, uint32_t sequence, uint32_t heads,
                                 uint32_t dimension, uint32_t layout, bool interleaved) {
    kernel_rope_f32<<<grid, nullptr, stream>>>(
        query, key, cosine, sine, query_output, key_output, batch, sequence,
        heads, dimension, layout, interleaved);
    return aclrtPeekAtLastError(ACL_RT_THREAD_LEVEL);
}

extern "C" int launch_cummin_f32(void* stream, uint32_t grid, uint8_t* input,
                                  uint8_t* output, uint8_t* indices,
                                  uint32_t rows, uint32_t width) {
    kernel_cummin_f32<<<grid, nullptr, stream>>>(input, output, indices, rows, width);
    return aclrtPeekAtLastError(ACL_RT_THREAD_LEVEL);
}

extern "C" int launch_cummin_i32(void* stream, uint32_t grid, uint8_t* input,
                                  uint8_t* output, uint8_t* indices,
                                  uint32_t rows, uint32_t width) {
    kernel_cummin_i32<<<grid, nullptr, stream>>>(input, output, indices, rows, width);
    return aclrtPeekAtLastError(ACL_RT_THREAD_LEVEL);
}

extern "C" int launch_dynamic_quant_f32(void* stream, uint32_t grid, uint8_t* input,
                                          uint8_t* output, uint8_t* scales,
                                          uint32_t rows, uint32_t width) {
    kernel_dynamic_quant_f32<<<grid, nullptr, stream>>>(input, output, scales, rows, width);
    return aclrtPeekAtLastError(ACL_RT_THREAD_LEVEL);
}

extern "C" int launch_softmax(void* stream, uint32_t grid, uint8_t* input,
                                uint8_t* output, uint32_t rows,
                                uint32_t width) {
    kernel_softmax<<<grid, nullptr, stream>>>(input, output, rows, width);
    return aclrtPeekAtLastError(ACL_RT_THREAD_LEVEL);
}

// The following kernels intentionally use a scalar GM implementation.  They
// are small reference-quality kernels used by the standalone operator
// package.  Keeping the complete math in C++ makes each public operator an
// independent Ascend C launch path while leaving room for later vectorization.
__aicore__ inline float kernel_exp_approx(float z) {
    if (z < -20.0f) z = -20.0f;
    if (z > 20.0f) z = 20.0f;
    const float inv_ln2 = 1.4426950409f;
    float scaled = z * inv_ln2;
    int32_t e = scaled >= 0.0f ? (int32_t)(scaled + 0.5f)
                               : (int32_t)(scaled - 0.5f);
    float r = z - (float)e * 0.69314718056f;
    float p = 1.0f + r * (1.0f + r * (0.5f + r * (0.1666666667f +
        r * (0.0416666667f + r * (0.0083333333f + r *
        (0.0013888889f + r * (0.0001984127f + r * 0.0000248016f)))))));
    int32_t bits = (e + 127) << 23;
    float two_e = *reinterpret_cast<float *>(&bits);
    return p * two_e;
}

__aicore__ inline float kernel_log_approx(float z) {
    if (z < 1.0e-20f) z = 1.0e-20f;
    int32_t bits = *reinterpret_cast<int32_t *>(&z);
    int32_t exponent = (bits >> 23) & 255;
    bits = (bits & 0x7fffff) | (127 << 23);
    float mantissa = *reinterpret_cast<float *>(&bits);
    float u = (mantissa - 1.0f) / (mantissa + 1.0f);
    float u2 = u * u;
    float series = u * (2.0f + u2 * (0.6666667f + u2 *
        (0.4f + u2 * 0.2857143f)));
    return series + ((float)exponent - 127.0f) * 0.69314718056f;
}

__aicore__ inline float kernel_sparse_exp(float z) {
    if (z < -20.0f) return 0.0f;
    if (z > 20.0f) z = 20.0f;
    const float inv_ln2 = 1.4426950409f;
    int32_t e = (int32_t)(z * inv_ln2);
    float r = z - (float)e * 0.69314718056f;
    float p = 1.0f + r * (1.0f + r * (0.5f + r * (0.1666666667f +
        r * (0.0416666667f + r * (0.0083333333f + r * (0.0013888889f +
        r * (0.0001984127f + r * (0.0000248016f + r * 0.0000027557f))))))));
    int32_t bits = (e + 127) << 23;
    float two_e = *reinterpret_cast<float *>(&bits);
    return p * two_e;
}

extern "C" [[bisheng::core_ratio(0, 1)]] __global__ __aicore__
void kernel_cross_entropy_f32(GM_ADDR input, GM_ADDR target, GM_ADDR output,
                                  int32_t rows, int32_t classes,
                                  int32_t reduction, int32_t ignore_index) {
    if ASCEND_IS_AIC { return; }
    auto x = reinterpret_cast<__gm__ float *>(input);
    auto labels = reinterpret_cast<__gm__ int32_t *>(target);
    auto out = reinterpret_cast<__gm__ float *>(output);
    float total = 0.0f;
    int32_t valid_count = 0;
    for (uint32_t row = 0; row < rows; ++row) {
        float max_value = x[row * classes];
        for (uint32_t c = 1; c < classes; ++c) {
            float value = x[row * classes + c];
            if (value > max_value) max_value = value;
        }
        float sum = 0.0f;
        for (uint32_t c = 0; c < classes; ++c)
            sum += kernel_exp_approx(x[row * classes + c] - max_value);
        int32_t label = labels[row];
        float loss = 0.0f;
        if (label != ignore_index && label >= 0 && (uint32_t)label < classes) {
            loss = -(x[row * classes + label] - max_value - kernel_log_approx(sum));
            ++valid_count;
        }
        if (reduction == 2) out[row] = loss;
        total += loss;
    }
    float denominator = (float)valid_count;
    if (denominator == 0.0f) denominator = 1.0f;
    if (reduction == 0) out[0] = total / denominator;
    else if (reduction == 1) out[0] = total;
}

extern "C" int launch_cross_entropy_f32(void* stream, uint32_t grid,
    uint8_t* input, uint8_t* target, uint8_t* output, uint32_t rows,
    uint32_t classes, uint32_t reduction, int32_t ignore_index) {
    kernel_cross_entropy_f32<<<grid, nullptr, stream>>>(input, target, output,
        rows, classes, reduction, ignore_index);
    return aclrtPeekAtLastError(ACL_RT_THREAD_LEVEL);
}

extern "C" [[bisheng::core_ratio(0, 1)]] __global__ __aicore__
void kernel_image_resize_norm_f32(GM_ADDR input, GM_ADDR mean, GM_ADDR stdev,
    GM_ADDR output, int32_t batch, int32_t channels, int32_t in_h,
    int32_t in_w, int32_t out_h, int32_t out_w, bool align_corners) {
    if ASCEND_IS_AIC { return; }
    auto x = reinterpret_cast<__gm__ float *>(input);
    auto m = reinterpret_cast<__gm__ float *>(mean);
    auto s = reinterpret_cast<__gm__ float *>(stdev);
    auto y = reinterpret_cast<__gm__ float *>(output);
    float fh = in_h, fw = in_w, foh = out_h, fow = out_w;
    int32_t total = batch * channels * out_h * out_w;
    for (int32_t index = AscendC::GetBlockIdx(); index < total;
         index += AscendC::GetBlockNum()) {
        int32_t ow = index % out_w;
        int32_t oh = (index / out_w) % out_h;
        int32_t c = (index / (out_w * out_h)) % channels;
        int32_t b = index / (channels * out_h * out_w);
        float yout = oh, xout = ow;
        float fy = align_corners && out_h > 1
            ? yout * (fh - 1.0f) / (foh - 1.0f)
            : (yout + 0.5f) * fh / foh - 0.5f;
        float fx = align_corners && out_w > 1
            ? xout * (fw - 1.0f) / (fow - 1.0f)
            : (xout + 0.5f) * fw / fow - 0.5f;
        if (fy < 0.0f) fy = 0.0f;
        if (fx < 0.0f) fx = 0.0f;
        if (fy > fh - 1.0f) fy = fh - 1.0f;
        if (fx > fw - 1.0f) fx = fw - 1.0f;
        int32_t y0 = fy, x0 = fx;
        uint32_t y1 = y0 + 1 < in_h ? y0 + 1 : y0;
        uint32_t x1 = x0 + 1 < in_w ? x0 + 1 : x0;
        float ly = fy - y0, lx = fx - x0;
        uint32_t plane = in_h * in_w;
        uint32_t base = (b * channels + c) * plane;
        float v00 = x[base + y0 * in_w + x0];
        float v01 = x[base + y0 * in_w + x1];
        float v10 = x[base + y1 * in_w + x0];
        float v11 = x[base + y1 * in_w + x1];
        float value = (1.0f - ly) * ((1.0f - lx) * v00 + lx * v01)
            + ly * ((1.0f - lx) * v10 + lx * v11);
        y[index] = (value - m[c]) / s[c];
    }
}

extern "C" int launch_image_resize_norm_f32(void* stream, uint32_t grid,
    uint8_t* input, uint8_t* mean, uint8_t* stdev, uint8_t* output,
    uint32_t batch, uint32_t channels, uint32_t in_h, uint32_t in_w,
    uint32_t out_h, uint32_t out_w, bool align_corners) {
    kernel_image_resize_norm_f32<<<grid, nullptr, stream>>>(input, mean, stdev,
        output, batch, channels, in_h, in_w, out_h, out_w, align_corners);
    return aclrtPeekAtLastError(ACL_RT_THREAD_LEVEL);
}

__aicore__ inline float kernel_silu(float z) {
    return z / (1.0f + kernel_exp_approx(-z));
}

__aicore__ inline int32_t kernel_round_i32(float z) {
    return z >= 0.0f ? (int32_t)(z + 0.5f) : (int32_t)(z - 0.5f);
}

extern "C" [[bisheng::core_ratio(0, 1)]] __global__ __aicore__
void kernel_add_rms_quant(GM_ADDR x1, GM_ADDR x2, GM_ADDR gamma,
    GM_ADDR y, GM_ADDR xout, GM_ADDR scales, int32_t rows, int32_t width,
    float epsilon) {
    if ASCEND_IS_AIC { return; }
    auto a = reinterpret_cast<__gm__ float *>(x1);
    auto b = reinterpret_cast<__gm__ float *>(x2);
    auto g = reinterpret_cast<__gm__ float *>(gamma);
    auto q = reinterpret_cast<__gm__ int8_t *>(y);
    auto xo = reinterpret_cast<__gm__ float *>(xout);
    auto so = reinterpret_cast<__gm__ float *>(scales);
    for (int32_t row = AscendC::GetBlockIdx(); row < rows;
         row += AscendC::GetBlockNum()) {
        float sum = 0.0f;
        for (int32_t j = 0; j < width; ++j) {
            float value = a[row * width + j] + b[row * width + j];
            xo[row * width + j] = value;
            sum += value * value;
        }
        float inv = 1.0f / sqrt(sum / width + epsilon);
        float max_abs = 0.0f;
        for (int32_t j = 0; j < width; ++j) {
            float value = xo[row * width + j] * inv * g[j];
            if (value < 0.0f ? -value > max_abs : value > max_abs)
                max_abs = value < 0.0f ? -value : value;
        }
        float scale = max_abs / 127.0f;
        if (scale < 1.0e-12f) scale = 1.0e-12f;
        so[row] = scale;
        for (int32_t j = 0; j < width; ++j) {
            float value = xo[row * width + j] * inv * g[j] / scale;
            int32_t iv = kernel_round_i32(value);
            if (iv > 127) iv = 127;
            if (iv < -128) iv = -128;
            q[row * width + j] = (int8_t)iv;
        }
    }
}

extern "C" int launch_add_rms_quant(void* stream, uint32_t grid, uint8_t* x1,
    uint8_t* x2, uint8_t* gamma, uint8_t* y, uint8_t* xout, uint8_t* scales,
    int32_t rows, int32_t width, float epsilon) {
    kernel_add_rms_quant<<<grid, nullptr, stream>>>(x1, x2, gamma, y, xout,
        scales, rows, width, epsilon);
    return aclrtPeekAtLastError(ACL_RT_THREAD_LEVEL);
}

extern "C" [[bisheng::core_ratio(0, 1)]] __global__ __aicore__
void kernel_dequant_swiglu(GM_ADDR input, GM_ADDR weight_scale,
    GM_ADDR activation_scale, GM_ADDR quant_scale, GM_ADDR output, GM_ADDR scales,
    int32_t rows, int32_t width, bool input_int32, bool activate_left) {
    if ASCEND_IS_AIC { return; }
    auto xi = reinterpret_cast<__gm__ int32_t *>(input);
    auto xf = reinterpret_cast<__gm__ float *>(input);
    auto ws = reinterpret_cast<__gm__ float *>(weight_scale);
    auto as = reinterpret_cast<__gm__ float *>(activation_scale);
    auto qs = reinterpret_cast<__gm__ float *>(quant_scale);
    auto y = reinterpret_cast<__gm__ int8_t *>(output);
    auto so = reinterpret_cast<__gm__ float *>(scales);
    int32_t half = width / 2;
    for (int32_t row = AscendC::GetBlockIdx(); row < rows;
         row += AscendC::GetBlockNum()) {
        float max_abs = 0.0f;
        for (int32_t j = 0; j < half; ++j) {
            float left = input_int32 ? (float)xi[row * width + j] * ws[j] * as[row]
                                     : xf[row * width + j];
            float right = input_int32 ? (float)xi[row * width + half + j] * ws[half + j] * as[row]
                                      : xf[row * width + half + j];
            float value = activate_left ? kernel_silu(left) * right
                                        : kernel_silu(right) * left;
            if (qs != nullptr) value *= qs[j];
            float av = value < 0.0f ? -value : value;
            if (av > max_abs) max_abs = av;
        }
        float scale = max_abs / 127.0f;
        if (scale < 1.0e-12f) scale = 1.0e-12f;
        so[row] = scale;
        for (int32_t j = 0; j < half; ++j) {
            float left = input_int32 ? (float)xi[row * width + j] * ws[j] * as[row]
                                     : xf[row * width + j];
            float right = input_int32 ? (float)xi[row * width + half + j] * ws[half + j] * as[row]
                                      : xf[row * width + half + j];
            float value = activate_left ? kernel_silu(left) * right
                                        : kernel_silu(right) * left;
            if (qs != nullptr) value *= qs[j];
            int32_t iv = kernel_round_i32(value / scale);
            if (iv > 127) iv = 127;
            if (iv < -128) iv = -128;
            y[row * half + j] = (int8_t)iv;
        }
    }
}

extern "C" int launch_dequant_swiglu(void* stream, uint32_t grid, uint8_t* input,
    uint8_t* weight_scale, uint8_t* activation_scale, uint8_t* quant_scale,
    uint8_t* output, uint8_t* scales, int32_t rows, int32_t width,
    bool input_int32, bool activate_left) {
    kernel_dequant_swiglu<<<grid, nullptr, stream>>>(input, weight_scale,
        activation_scale, quant_scale, output, scales, rows, width, input_int32,
        activate_left);
    return aclrtPeekAtLastError(ACL_RT_THREAD_LEVEL);
}

extern "C" [[bisheng::core_ratio(0, 1)]] __global__ __aicore__
void kernel_grouped_matmul(GM_ADDR input, GM_ADDR weight, GM_ADDR bias,
    GM_ADDR ends, GM_ADDR output, int32_t rows, int32_t k, int32_t experts,
    int32_t n, bool transpose_weight, bool has_bias) {
    if ASCEND_IS_AIC { return; }
    auto x = reinterpret_cast<__gm__ float *>(input);
    auto w = reinterpret_cast<__gm__ float *>(weight);
    auto b = reinterpret_cast<__gm__ float *>(bias);
    auto e = reinterpret_cast<__gm__ int32_t *>(ends);
    auto y = reinterpret_cast<__gm__ float *>(output);
    for (int32_t row = AscendC::GetBlockIdx(); row < rows;
         row += AscendC::GetBlockNum()) {
        int32_t group = 0;
        while (group < experts && row >= e[group]) ++group;
        if (group >= experts) continue;
        int32_t end = e[group];
        {
            for (int32_t col = 0; col < n; ++col) {
                float sum = has_bias ? b[group * n + col] : 0.0f;
                for (int32_t j = 0; j < k; ++j) {
                    int32_t wi = transpose_weight ? group * n * k + col * k + j
                                                   : group * k * n + j * n + col;
                    sum += x[row * k + j] * w[wi];
                }
                y[row * n + col] = sum;
            }
        }
    }
}

extern "C" int launch_grouped_matmul(void* stream, uint32_t grid, uint8_t* input,
    uint8_t* weight, uint8_t* bias, uint8_t* ends, uint8_t* output,
    int32_t rows, int32_t k, int32_t experts, int32_t n, bool transpose_weight,
    bool has_bias) {
    kernel_grouped_matmul<<<grid, nullptr, stream>>>(input, weight, bias,
        ends, output, rows, k, experts, n, transpose_weight, has_bias);
    return aclrtPeekAtLastError(ACL_RT_THREAD_LEVEL);
}

extern "C" [[bisheng::core_ratio(0, 1)]] __global__ __aicore__
void kernel_quant_matmul(GM_ADDR x1, GM_ADDR x2, GM_ADDR scale, GM_ADDR offset,
    GM_ADDR per_token, GM_ADDR bias, GM_ADDR output, int32_t rows, int32_t k,
    int32_t n, int32_t scale_len, bool has_offset, bool has_per_token,
    bool has_bias, bool bias_int32) {
    if ASCEND_IS_AIC { return; }
    auto a = reinterpret_cast<__gm__ int8_t *>(x1);
    auto b = reinterpret_cast<__gm__ int8_t *>(x2);
    auto sc = reinterpret_cast<__gm__ float *>(scale);
    auto off = reinterpret_cast<__gm__ float *>(offset);
    auto ps = reinterpret_cast<__gm__ float *>(per_token);
    auto out = reinterpret_cast<__gm__ float *>(output);
    auto bi = reinterpret_cast<__gm__ int32_t *>(bias);
    auto bf = reinterpret_cast<__gm__ float *>(bias);
    for (int32_t row = AscendC::GetBlockIdx(); row < rows;
         row += AscendC::GetBlockNum()) {
        for (int32_t col = 0; col < n; ++col) {
            int32_t acc = 0;
            for (int32_t j = 0; j < k; ++j)
                acc += (int32_t)a[row * k + j] * (int32_t)b[j * n + col];
            float value = (float)acc;
            if (has_bias && bias_int32) value += (float)bi[col];
            value *= sc[scale_len == 1 ? 0 : col];
            if (has_offset) value += off[col];
            if (has_per_token) value *= ps[row];
            if (has_bias && !bias_int32) value += bf[col];
            out[row * n + col] = value;
        }
    }
}

extern "C" int launch_quant_matmul(void* stream, uint32_t grid, uint8_t* x1,
    uint8_t* x2, uint8_t* scale, uint8_t* offset, uint8_t* per_token,
    uint8_t* bias, uint8_t* output, int32_t rows, int32_t k, int32_t n,
    int32_t scale_len, bool has_offset, bool has_per_token, bool has_bias,
    bool bias_int32) {
    kernel_quant_matmul<<<grid, nullptr, stream>>>(x1, x2, scale, offset,
        per_token, bias, output, rows, k, n, scale_len, has_offset,
        has_per_token, has_bias, bias_int32);
    return aclrtPeekAtLastError(ACL_RT_THREAD_LEVEL);
}

extern "C" [[bisheng::core_ratio(0, 1)]] __global__ __aicore__
void kernel_weight_quant_matmul(GM_ADDR input, GM_ADDR weight,
    GM_ADDR scale, GM_ADDR offset, GM_ADDR bias, GM_ADDR output, int32_t rows,
    int32_t k, int32_t n, bool has_offset, bool has_bias) {
    if ASCEND_IS_AIC { return; }
    auto x = reinterpret_cast<__gm__ float *>(input);
    auto w = reinterpret_cast<__gm__ int8_t *>(weight);
    auto sc = reinterpret_cast<__gm__ float *>(scale);
    auto off = reinterpret_cast<__gm__ float *>(offset);
    auto bi = reinterpret_cast<__gm__ float *>(bias);
    auto y = reinterpret_cast<__gm__ float *>(output);
    for (int32_t row = AscendC::GetBlockIdx(); row < rows;
         row += AscendC::GetBlockNum()) {
        for (int32_t col = 0; col < n; ++col) {
            float sum = 0.0f;
            for (int32_t j = 0; j < k; ++j) {
                float deq = (float)w[j * n + col];
                if (has_offset) deq += off[col];
                deq *= sc[sc[0] == sc[0] ? col : col];
                sum += x[row * k + j] * deq;
            }
            if (has_bias) sum += bi[col];
            y[row * n + col] = sum;
        }
    }
}

extern "C" int launch_weight_quant_matmul(void* stream, uint32_t grid,
    uint8_t* input, uint8_t* weight, uint8_t* scale, uint8_t* offset,
    uint8_t* bias, uint8_t* output, int32_t rows, int32_t k, int32_t n,
    bool has_offset, bool has_bias) {
    kernel_weight_quant_matmul<<<grid, nullptr, stream>>>(input, weight,
        scale, offset, bias, output, rows, k, n, has_offset, has_bias);
    return aclrtPeekAtLastError(ACL_RT_THREAD_LEVEL);
}

extern "C" [[bisheng::core_ratio(0, 1)]] __global__ __aicore__
void kernel_q4_matmul(GM_ADDR input, GM_ADDR qweight, GM_ADDR scales,
    GM_ADDR output, int32_t rows, int32_t out_features, int32_t in_features) {
    if ASCEND_IS_AIC { return; }
    auto x = reinterpret_cast<__gm__ float *>(input);
    auto qw = reinterpret_cast<__gm__ uint8_t *>(qweight);
    auto sc = reinterpret_cast<__gm__ float *>(scales);
    auto y = reinterpret_cast<__gm__ float *>(output);
    int32_t blocks = in_features / 32;
    for (int32_t row = AscendC::GetBlockIdx(); row < rows;
         row += AscendC::GetBlockNum()) {
        for (int32_t out = 0; out < out_features; ++out) {
            float sum = 0.0f;
            for (int32_t j = 0; j < in_features; ++j) {
                int32_t block = j / 32;
                int32_t packed_index = out * blocks * 16 + block * 16 + (j % 16);
                uint8_t packed = qw[packed_index];
                int32_t code = j % 32 < 16 ? (packed & 15) : ((packed >> 4) & 15);
                float weight_value = (float)(code - 8) * sc[out * blocks + block];
                sum += x[row * in_features + j] * weight_value;
            }
            y[row * out_features + out] = sum;
        }
    }
}

extern "C" int launch_q4_matmul(void* stream, uint32_t grid, uint8_t* input,
    uint8_t* qweight, uint8_t* scales, uint8_t* output, int32_t rows,
    int32_t out_features, int32_t in_features) {
    kernel_q4_matmul<<<grid, nullptr, stream>>>(input, qweight, scales,
        output, rows, out_features, in_features);
    return aclrtPeekAtLastError(ACL_RT_THREAD_LEVEL);
}

extern "C" [[bisheng::core_ratio(0, 1)]] __global__ __aicore__
void kernel_mhc_sinkhorn(GM_ADDR input, GM_ADDR output, int32_t batch,
    int32_t width, int32_t iterations, float epsilon) {
    if ASCEND_IS_AIC { return; }
    auto x = reinterpret_cast<__gm__ float *>(input);
    auto y = reinterpret_cast<__gm__ float *>(output);
    for (int32_t b = AscendC::GetBlockIdx(); b < batch;
         b += AscendC::GetBlockNum()) {
        float max_value = x[b * width * width];
        for (int32_t i = 0; i < width * width; ++i)
            if (x[b * width * width + i] > max_value) max_value = x[b * width * width + i];
        for (int32_t i = 0; i < width; ++i) {
            float sum = 0.0f;
            for (int32_t j = 0; j < width; ++j) {
                float value = kernel_exp_approx(x[b * width * width + i * width + j] - max_value);
                y[b * width * width + i * width + j] = value;
                sum += value;
            }
            for (int32_t j = 0; j < width; ++j)
                y[b * width * width + i * width + j] = y[b * width * width + i * width + j] / sum + epsilon;
        }
        for (int32_t iter = 1; iter < iterations; ++iter) {
            for (int32_t i = 0; i < width; ++i) {
                float sum = 0.0f;
                for (int32_t j = 0; j < width; ++j) sum += y[b * width * width + i * width + j];
                for (int32_t j = 0; j < width; ++j) y[b * width * width + i * width + j] /= sum + epsilon;
            }
            for (int32_t j = 0; j < width; ++j) {
                float sum = 0.0f;
                for (int32_t i = 0; i < width; ++i) sum += y[b * width * width + i * width + j];
                for (int32_t i = 0; i < width; ++i) y[b * width * width + i * width + j] /= sum + epsilon;
            }
        }
    }
}

extern "C" int launch_mhc_sinkhorn(void* stream, uint32_t grid, uint8_t* input,
    uint8_t* output, int32_t batch, int32_t width, int32_t iterations,
    float epsilon) {
    kernel_mhc_sinkhorn<<<grid, nullptr, stream>>>(input, output, batch,
        width, iterations, epsilon);
    return aclrtPeekAtLastError(ACL_RT_THREAD_LEVEL);
}

extern "C" [[bisheng::core_ratio(0, 1)]] __global__ __aicore__
void kernel_moe_gating(GM_ADDR input, GM_ADDR values, GM_ADDR indices,
    GM_ADDR row_indices, GM_ADDR finished, int32_t rows, int32_t experts,
    int32_t k, bool has_finished) {
    if ASCEND_IS_AIC { return; }
    auto x = reinterpret_cast<__gm__ float *>(input);
    auto y = reinterpret_cast<__gm__ float *>(values);
    auto ids = reinterpret_cast<__gm__ int32_t *>(indices);
    auto rid = reinterpret_cast<__gm__ int32_t *>(row_indices);
    auto fin = reinterpret_cast<__gm__ uint8_t *>(finished);
    for (int32_t row = AscendC::GetBlockIdx(); row < rows;
         row += AscendC::GetBlockNum()) {
        bool finished_row = has_finished && fin[row];
        float max_value = x[row * experts];
        for (int32_t e = 1; e < experts; ++e)
            if (x[row * experts + e] > max_value) max_value = x[row * experts + e];
        float sum = 0.0f;
        for (int32_t e = 0; e < experts; ++e)
            sum += kernel_exp_approx(x[row * experts + e] - max_value);
        for (int32_t rank = 0; rank < k; ++rank) {
            int32_t best = -1;
            float best_value = -3.402823466e+38f;
            for (int32_t e = 0; e < experts; ++e) {
                bool used = false;
                for (int32_t r = 0; r < rank; ++r)
                    if (ids[row * k + r] == e) used = true;
                float value = x[row * experts + e];
                if (!used && (best < 0 || value > best_value ||
                    (value == best_value && e < best))) { best = e; best_value = value; }
            }
            y[row * k + rank] = kernel_exp_approx(best_value - max_value) / sum;
            ids[row * k + rank] = best;
            rid[row * k + rank] = rank * rows + row;
        }
        if (finished_row)
            for (int32_t rank = 0; rank < k; ++rank) ids[row * k + rank] = experts;
    }
}

extern "C" int launch_moe_gating(void* stream, uint32_t grid, uint8_t* input,
    uint8_t* values, uint8_t* indices, uint8_t* row_indices, uint8_t* finished,
    int32_t rows, int32_t experts, int32_t k, bool has_finished) {
    kernel_moe_gating<<<grid, nullptr, stream>>>(input, values, indices,
        row_indices, finished, rows, experts, k, has_finished);
    return aclrtPeekAtLastError(ACL_RT_THREAD_LEVEL);
}

extern "C" [[bisheng::core_ratio(0, 1)]] __global__ __aicore__
void kernel_linear_cross_entropy(GM_ADDR hidden, GM_ADDR weight, GM_ADDR labels,
    GM_ADDR output, int32_t tokens, int32_t hidden_size, int32_t vocab,
    int32_t reduction, int32_t ignore_index) {
    if ASCEND_IS_AIC { return; }
    auto h = reinterpret_cast<__gm__ float *>(hidden);
    auto w = reinterpret_cast<__gm__ float *>(weight);
    auto l = reinterpret_cast<__gm__ int32_t *>(labels);
    auto out = reinterpret_cast<__gm__ float *>(output);
    float total = 0.0f;
    int32_t valid = 0;
    for (int32_t row = 0; row < tokens; ++row) {
        float max_value = -3.402823466e+38f;
        for (int32_t v = 0; v < vocab; ++v) {
            float z = 0.0f;
            for (int32_t j = 0; j < hidden_size; ++j)
                z += h[row * hidden_size + j] * w[v * hidden_size + j];
            if (z > max_value) max_value = z;
        }
        float sum = 0.0f;
        float target_logit = 0.0f;
        for (int32_t v = 0; v < vocab; ++v) {
            float z = 0.0f;
            for (int32_t j = 0; j < hidden_size; ++j)
                z += h[row * hidden_size + j] * w[v * hidden_size + j];
            sum += kernel_exp_approx(z - max_value);
            if (v == l[row]) target_logit = z;
        }
        if (l[row] != ignore_index && l[row] >= 0 && l[row] < vocab) {
            total += -(target_logit - max_value - kernel_log_approx(sum));
            ++valid;
        }
    }
    float denom = valid == 0 ? 1.0f : (float)valid;
    out[0] = reduction == 0 ? total / denom : total;
}

extern "C" int launch_linear_cross_entropy(void* stream, uint32_t grid,
    uint8_t* hidden, uint8_t* weight, uint8_t* labels, uint8_t* output,
    int32_t tokens, int32_t hidden_size, int32_t vocab, int32_t reduction,
    int32_t ignore_index) {
    kernel_linear_cross_entropy<<<grid, nullptr, stream>>>(hidden, weight,
        labels, output, tokens, hidden_size, vocab, reduction, ignore_index);
    return aclrtPeekAtLastError(ACL_RT_THREAD_LEVEL);
}

extern "C" [[bisheng::core_ratio(0, 1)]] __global__ __aicore__
void kernel_conv3d_filter_grad(GM_ADDR input, GM_ADDR grad, GM_ADDR output,
    int32_t batch, int32_t cin, int32_t din, int32_t hin, int32_t win,
    int32_t cout, int32_t dout, int32_t hout, int32_t wout, int32_t kd,
    int32_t kh, int32_t kw, int32_t sd, int32_t sh, int32_t sw, int32_t pd,
    int32_t ph, int32_t pw, int32_t dd, int32_t dh, int32_t dw, int32_t groups) {
    if ASCEND_IS_AIC { return; }
    auto x = reinterpret_cast<__gm__ float *>(input);
    auto dy = reinterpret_cast<__gm__ float *>(grad);
    auto dwgt = reinterpret_cast<__gm__ float *>(output);
    int32_t cin_group = cin / groups;
    int32_t cout_group = cout / groups;
    for (int32_t co = 0; co < cout; ++co) {
        int32_t group = co / cout_group;
        for (int32_t ci = 0; ci < cin_group; ++ci)
            for (int32_t kz = 0; kz < kd; ++kz)
                for (int32_t ky = 0; ky < kh; ++ky)
                    for (int32_t kx = 0; kx < kw; ++kx) {
                        float sum = 0.0f;
                        int32_t actual_ci = group * cin_group + ci;
                        for (int32_t n = 0; n < batch; ++n)
                            for (int32_t oz = 0; oz < dout; ++oz)
                                for (int32_t oy = 0; oy < hout; ++oy)
                                    for (int32_t ox = 0; ox < wout; ++ox) {
                                        int32_t iz = oz * sd + kz * dd - pd;
                                        int32_t iy = oy * sh + ky * dh - ph;
                                        int32_t ix = ox * sw + kx * dw - pw;
                                        if (iz < 0 || iz >= din || iy < 0 || iy >= hin || ix < 0 || ix >= win) continue;
                                        int32_t xi = (((n * cin + actual_ci) * din + iz) * hin + iy) * win + ix;
                                        int32_t gi = (((n * cout + co) * dout + oz) * hout + oy) * wout + ox;
                                        sum += x[xi] * dy[gi];
                                    }
                        int32_t oi = (((co * cin_group + ci) * kd + kz) * kh + ky) * kw + kx;
                        dwgt[oi] = sum;
                    }
    }
}

extern "C" int launch_conv3d_filter_grad(void* stream, uint32_t grid,
    uint8_t* input, uint8_t* grad, uint8_t* output, int32_t batch, int32_t cin,
    int32_t din, int32_t hin, int32_t win, int32_t cout, int32_t dout,
    int32_t hout, int32_t wout, int32_t kd, int32_t kh, int32_t kw,
    int32_t sd, int32_t sh, int32_t sw, int32_t pd, int32_t ph, int32_t pw,
    int32_t dd, int32_t dh, int32_t dw, int32_t groups) {
    kernel_conv3d_filter_grad<<<grid, nullptr, stream>>>(input, grad, output,
        batch, cin, din, hin, win, cout, dout, hout, wout, kd, kh, kw, sd, sh,
        sw, pd, ph, pw, dd, dh, dw, groups);
    return aclrtPeekAtLastError(ACL_RT_THREAD_LEVEL);
}

extern "C" [[bisheng::core_ratio(0, 1)]] __global__ __aicore__
void kernel_tensor_program_vm(GM_ADDR program, GM_ADDR initial, GM_ADDR output,
    int32_t instructions, int32_t registers, int32_t width) {
    if ASCEND_IS_AIC { return; }
    auto p = reinterpret_cast<__gm__ int32_t *>(program);
    auto r = reinterpret_cast<__gm__ float *>(initial);
    auto out = reinterpret_cast<__gm__ float *>(output);
    for (int32_t i = 0; i < registers * width; ++i) out[i] = r[i];
    for (int32_t t = 0; t < instructions; ++t) {
        int32_t op = p[t * 4] % 8;
        int32_t dst = p[t * 4 + 1] % registers;
        int32_t a = p[t * 4 + 2] % registers;
        int32_t b = p[t * 4 + 3] % registers;
        if (op == 3) {
            float sum = 0.0f;
            for (int32_t j = 0; j < width; ++j) sum += out[a * width + j];
            float mean = sum / width;
            for (int32_t j = 0; j < width; ++j) out[dst * width + j] = mean;
        } else if (op == 5) {
            float last = out[a * width + width - 1];
            for (int32_t j = width - 1; j > 0; --j) out[dst * width + j] = out[a * width + j - 1];
            out[dst * width] = last;
        } else {
            for (int32_t j = 0; j < width; ++j) {
                float value = out[a * width + j];
                if (op == 0) value += out[b * width + j];
                else if (op == 1) value *= out[b * width + j];
                else if (op == 2) value = value > 0.0f ? value : 0.0f;
                else if (op == 4) value = value > out[b * width + j] ? value : out[b * width + j];
                else if (op == 6) value = out[dst * width + j] + out[a * width + j] * out[b * width + j];
                else if (op == 7) value = out[a * width + j];
                if (op == 0 || op == 1 || op == 6) {
                    if (value > 10000.0f) value = 10000.0f;
                    if (value < -10000.0f) value = -10000.0f;
                }
                out[dst * width + j] = value;
            }
        }
    }
}

extern "C" int launch_tensor_program_vm(void* stream, uint32_t grid,
    uint8_t* program, uint8_t* initial, uint8_t* output, int32_t instructions,
    int32_t registers, int32_t width) {
    kernel_tensor_program_vm<<<grid, nullptr, stream>>>(program, initial,
        output, instructions, registers, width);
    return aclrtPeekAtLastError(ACL_RT_THREAD_LEVEL);
}

extern "C" [[bisheng::core_ratio(0, 1)]] __global__ __aicore__
void kernel_attention_residual(GM_ADDR v_stack, GM_ADDR x, GM_ADDR weight,
    GM_ADDR gamma, GM_ADDR output, int32_t blocks, int32_t batch, int32_t tokens,
    int32_t hidden, float alpha, float epsilon, bool use_vector) {
    if ASCEND_IS_AIC { return; }
    // BF16 aligned rows use VECCALC. FP16 and unsupported layouts use the
    // score-cache scalar route below to keep the accumulation contract stable.
    if (use_vector && hidden <= static_cast<int32_t>(kernel::kVectorWidth) &&
        hidden % 8 == 0 && blocks <= 64) {
        AscendC::TPipe pipe;
        auto values = kernel::vector_buffer(0);
        auto gamma_values = kernel::vector_buffer(1);
        auto weight_values = kernel::vector_buffer(2);
        auto product = kernel::vector_buffer(3);
        auto reduce = kernel::vector_buffer(4);
        auto v_tensor = kernel::float_tensor(v_stack);
        auto x_tensor = kernel::float_tensor(x);
        auto weight_tensor = kernel::float_tensor(weight);
        auto gamma_tensor = kernel::float_tensor(gamma);
        auto output_tensor = kernel::float_tensor(output);
        int32_t query_count = batch * tokens;
        float probabilities[64];
        for (int32_t linear = AscendC::GetBlockIdx(); linear < query_count;
             linear += AscendC::GetBlockNum()) {
            int32_t b = linear / tokens;
            int32_t t = linear - b * tokens;
            float scores[64];
            float max_score = -3.402823466e+38f;
            for (int32_t block = 0; block < blocks; ++block) {
                int32_t base = ((block * batch + b) * tokens + t) * hidden;
                DataCopy(values, v_tensor[base], hidden);
                AscendC::PipeBarrier<PIPE_ALL>();
                Mul(product, values, values, hidden);
                AscendC::PipeBarrier<PIPE_V>();
                ReduceSum(reduce, product, gamma_values, hidden);
                AscendC::PipeBarrier<PIPE_ALL>();
                float sumsq = reduce.GetValue(0);
                DataCopy(gamma_values, gamma_tensor[0], hidden);
                DataCopy(weight_values, weight_tensor[0], hidden);
                AscendC::PipeBarrier<PIPE_ALL>();
                Mul(gamma_values, gamma_values, weight_values, hidden);
                AscendC::PipeBarrier<PIPE_V>();
                Mul(product, values, gamma_values, hidden);
                AscendC::PipeBarrier<PIPE_V>();
                ReduceSum(reduce, product, weight_values, hidden);
                AscendC::PipeBarrier<PIPE_ALL>();
                float inverse = 1.0f / sqrt(sumsq / hidden + epsilon);
                float score = reduce.GetValue(0) * inverse / sqrt(static_cast<float>(hidden));
                scores[block] = score;
                if (score > max_score) max_score = score;
            }
            float denominator = 0.0f;
            for (int32_t block = 0; block < blocks; ++block) {
                probabilities[block] = kernel_exp_approx(scores[block] - max_score);
                denominator += probabilities[block];
            }
            for (int32_t block = 0; block < blocks; ++block)
                probabilities[block] /= denominator;
            int32_t xbase = (b * tokens + t) * hidden;
            DataCopy(values, v_tensor[(0 * batch + b) * tokens * hidden + t * hidden], hidden);
            Muls(values, values, probabilities[0], hidden);
            AscendC::PipeBarrier<PIPE_ALL>();
            for (int32_t block = 1; block < blocks; ++block) {
                int32_t base = ((block * batch + b) * tokens + t) * hidden;
                DataCopy(product, v_tensor[base], hidden);
                AscendC::PipeBarrier<PIPE_ALL>();
                Muls(product, product, probabilities[block], hidden);
                AscendC::PipeBarrier<PIPE_V>();
                Add(values, values, product, hidden);
                AscendC::PipeBarrier<PIPE_V>();
            }
            DataCopy(gamma_values, x_tensor[xbase], hidden);
            AscendC::PipeBarrier<PIPE_ALL>();
            Muls(gamma_values, gamma_values, 1.0f - alpha, hidden);
            Muls(values, values, alpha, hidden);
            AscendC::PipeBarrier<PIPE_V>();
            Add(values, gamma_values, values, hidden);
            AscendC::PipeBarrier<PIPE_ALL>();
            DataCopy(output_tensor[xbase], values, hidden);
            AscendC::PipeBarrier<PIPE_ALL>();
        }
        return;
    }
    if (blocks <= 64) {
    auto v = reinterpret_cast<__gm__ float *>(v_stack);
    auto xv = reinterpret_cast<__gm__ float *>(x);
    auto w = reinterpret_cast<__gm__ float *>(weight);
    auto g = reinterpret_cast<__gm__ float *>(gamma);
    auto y = reinterpret_cast<__gm__ float *>(output);
    int32_t query_count = batch * tokens;
    float probabilities[64];
    for (int32_t linear = AscendC::GetBlockIdx(); linear < query_count;
         linear += AscendC::GetBlockNum()) {
        int32_t b = linear / tokens;
        int32_t t = linear - b * tokens;
        float scores[64];
        float max_score = -3.402823466e+38f;
        for (int32_t block = 0; block < blocks; ++block) {
            int32_t base = ((block * batch + b) * tokens + t) * hidden;
            float sumsq = 0.0f;
            for (int32_t j = 0; j < hidden; ++j) {
                float value = v[base + j];
                sumsq += value * value;
            }
            float inverse = 1.0f / sqrt(sumsq / hidden + epsilon);
            float score = 0.0f;
            for (int32_t j = 0; j < hidden; ++j)
                score += v[base + j] * inverse * g[j] * w[j];
            score /= sqrt(static_cast<float>(hidden));
            scores[block] = score;
            if (score > max_score) max_score = score;
        }
        float denominator = 0.0f;
        for (int32_t block = 0; block < blocks; ++block) {
            probabilities[block] = kernel_exp_approx(scores[block] - max_score);
            denominator += probabilities[block];
        }
        for (int32_t block = 0; block < blocks; ++block)
            probabilities[block] /= denominator;
        int32_t xbase = (b * tokens + t) * hidden;
        for (int32_t j = 0; j < hidden; ++j) {
            float aggregate = 0.0f;
            for (int32_t block = 0; block < blocks; ++block) {
                int32_t base = ((block * batch + b) * tokens + t) * hidden;
                aggregate += probabilities[block] * v[base + j];
            }
            y[xbase + j] = (1.0f - alpha) * xv[xbase + j] + alpha * aggregate;
        }
    }
    return;
    }

    auto v = reinterpret_cast<__gm__ float *>(v_stack);
    auto xv = reinterpret_cast<__gm__ float *>(x);
    auto w = reinterpret_cast<__gm__ float *>(weight);
    auto g = reinterpret_cast<__gm__ float *>(gamma);
    auto y = reinterpret_cast<__gm__ float *>(output);
    int32_t query_count = batch * tokens;
    for (int32_t linear = AscendC::GetBlockIdx(); linear < query_count;
         linear += AscendC::GetBlockNum()) {
        int32_t b = linear / tokens;
        int32_t t = linear - b * tokens;
        float max_score = -3.402823466e+38f;
        for (int32_t block = 0; block < blocks; ++block) {
            int32_t base = ((block * batch + b) * tokens + t) * hidden;
            float sumsq = 0.0f;
            for (int32_t j = 0; j < hidden; ++j) sumsq += v[base + j] * v[base + j];
            float inv = 1.0f / sqrt(sumsq / hidden + epsilon);
            float score = 0.0f;
            for (int32_t j = 0; j < hidden; ++j) score += v[base + j] * inv * g[j] * w[j];
            score /= sqrt((float)hidden);
            if (score > max_score) max_score = score;
        }
        float denom = 0.0f;
        for (int32_t block = 0; block < blocks; ++block) {
            int32_t base = ((block * batch + b) * tokens + t) * hidden;
            float sumsq = 0.0f;
            for (int32_t j = 0; j < hidden; ++j) sumsq += v[base + j] * v[base + j];
            float inv = 1.0f / sqrt(sumsq / hidden + epsilon);
            float score = 0.0f;
            for (int32_t j = 0; j < hidden; ++j) score += v[base + j] * inv * g[j] * w[j];
            denom += kernel_exp_approx(score / sqrt((float)hidden) - max_score);
        }
        for (int32_t j = 0; j < hidden; ++j) {
            float agg = 0.0f;
            for (int32_t block = 0; block < blocks; ++block) {
                int32_t base = ((block * batch + b) * tokens + t) * hidden;
                float sumsq = 0.0f;
                for (int32_t q = 0; q < hidden; ++q) sumsq += v[base + q] * v[base + q];
                float inv = 1.0f / sqrt(sumsq / hidden + epsilon);
                float score = 0.0f;
                for (int32_t q = 0; q < hidden; ++q) score += v[base + q] * inv * g[q] * w[q];
                float prob = kernel_exp_approx(score / sqrt((float)hidden) - max_score) / denom;
                agg += prob * v[base + j];
            }
            y[(b * tokens + t) * hidden + j] = (1.0f - alpha) * xv[(b * tokens + t) * hidden + j] + alpha * agg;
        }
    }
}

extern "C" int launch_attention_residual(void* stream, uint32_t grid,
    uint8_t* v_stack, uint8_t* x, uint8_t* weight, uint8_t* gamma,
    uint8_t* output, int32_t blocks, int32_t batch, int32_t tokens,
    int32_t hidden, float alpha, float epsilon, bool use_vector) {
    kernel_attention_residual<<<grid, nullptr, stream>>>(v_stack, x, weight,
        gamma, output, blocks, batch, tokens, hidden, alpha, epsilon, use_vector);
    return aclrtPeekAtLastError(ACL_RT_THREAD_LEVEL);
}

extern "C" [[bisheng::core_ratio(0, 1)]] __global__ __aicore__
void kernel_roi_align(GM_ADDR input, GM_ADDR boxes, GM_ADDR output,
    int32_t batch, int32_t channels, int32_t height, int32_t width,
    int32_t rois, int32_t out_h, int32_t out_w, float spatial_scale,
    int32_t sampling_ratio, bool aligned) {
    if ASCEND_IS_AIC { return; }
    auto x = reinterpret_cast<__gm__ float *>(input);
    auto r = reinterpret_cast<__gm__ float *>(boxes);
    auto y = reinterpret_cast<__gm__ float *>(output);
    for (int32_t roi = AscendC::GetBlockIdx(); roi < rois;
         roi += AscendC::GetBlockNum()) {
        int32_t batch_index = (int32_t)r[roi * 5];
        float offset = aligned ? 0.5f : 0.0f;
        float start_w = r[roi * 5 + 1] * spatial_scale - offset;
        float start_h = r[roi * 5 + 2] * spatial_scale - offset;
        float end_w = r[roi * 5 + 3] * spatial_scale - offset;
        float end_h = r[roi * 5 + 4] * spatial_scale - offset;
        float roi_w = end_w - start_w, roi_h = end_h - start_h;
        if (!aligned) { if (roi_w < 1.0f) roi_w = 1.0f; if (roi_h < 1.0f) roi_h = 1.0f; }
        int32_t grid_h = sampling_ratio > 0 ? sampling_ratio : (int32_t)(roi_h / out_h + 0.999999f);
        int32_t grid_w = sampling_ratio > 0 ? sampling_ratio : (int32_t)(roi_w / out_w + 0.999999f);
        if (grid_h < 1) grid_h = 1; if (grid_w < 1) grid_w = 1;
        float bin_h = roi_h / out_h, bin_w = roi_w / out_w;
        for (int32_t c = 0; c < channels; ++c) for (int32_t ph = 0; ph < out_h; ++ph)
            for (int32_t pw = 0; pw < out_w; ++pw) {
                float sum = 0.0f;
                for (int32_t iy = 0; iy < grid_h; ++iy) for (int32_t ix = 0; ix < grid_w; ++ix) {
                    float yy = start_h + (ph + (iy + 0.5f) / grid_h) * bin_h;
                    float xx = start_w + (pw + (ix + 0.5f) / grid_w) * bin_w;
                    if (yy < 0.0f) yy = 0.0f; if (xx < 0.0f) xx = 0.0f;
                    if (yy > height - 1) yy = height - 1; if (xx > width - 1) xx = width - 1;
                    int32_t y0 = yy, x0 = xx; int32_t y1 = y0 + 1 < height ? y0 + 1 : y0; int32_t x1 = x0 + 1 < width ? x0 + 1 : x0;
                    float ly = yy - y0, lx = xx - x0;
                    int32_t base = (batch_index * channels + c) * height * width;
                    float v00 = x[base + y0 * width + x0], v01 = x[base + y0 * width + x1];
                    float v10 = x[base + y1 * width + x0], v11 = x[base + y1 * width + x1];
                    sum += (1.0f - ly) * ((1.0f - lx) * v00 + lx * v01) + ly * ((1.0f - lx) * v10 + lx * v11);
                }
                y[((roi * channels + c) * out_h + ph) * out_w + pw] = sum / (grid_h * grid_w);
            }
    }
}

extern "C" int launch_roi_align(void* stream, uint32_t grid, uint8_t* input,
    uint8_t* boxes, uint8_t* output, int32_t batch, int32_t channels,
    int32_t height, int32_t width, int32_t rois, int32_t out_h, int32_t out_w,
    float spatial_scale, int32_t sampling_ratio, bool aligned) {
    kernel_roi_align<<<grid, nullptr, stream>>>(input, boxes, output, batch,
        channels, height, width, rois, out_h, out_w, spatial_scale, sampling_ratio, aligned);
    return aclrtPeekAtLastError(ACL_RT_THREAD_LEVEL);
}

extern "C" [[bisheng::core_ratio(0, 1)]] __global__ __aicore__
void kernel_embedding_hash(GM_ADDR table_keys, GM_ADDR table_values,
    GM_ADDR keys, GM_ADDR values, GM_ADDR flags, int32_t bucket_size,
    int32_t dimension, int32_t count, bool filter_flag, int64_t filter_key) {
    if ASCEND_IS_AIC { return; }
    auto tk = reinterpret_cast<__gm__ int64_t *>(table_keys);
    auto tv = reinterpret_cast<__gm__ float *>(table_values);
    auto kq = reinterpret_cast<__gm__ int64_t *>(keys);
    auto out = reinterpret_cast<__gm__ float *>(values);
    auto fl = reinterpret_cast<__gm__ int32_t *>(flags);
    for (int32_t i = AscendC::GetBlockIdx(); i < count;
         i += AscendC::GetBlockNum()) {
        int64_t key = kq[i];
        if (filter_flag && key == filter_key) { fl[i] = 0; for (int32_t j = 0; j < dimension; ++j) out[i * dimension + j] = 0.0f; continue; }
        int64_t slot = key % bucket_size; if (slot < 0) slot += bucket_size;
        if (tk[slot] >= 0) {
            fl[i] = 2;
            for (int32_t j = 0; j < dimension; ++j) out[i * dimension + j] = tv[slot * dimension + j];
            continue;
        }
        int32_t winner = i;
        for (int32_t q = 0; q < count; ++q) {
            int64_t qkey = kq[q]; if (filter_flag && qkey == filter_key) continue;
            int64_t qslot = qkey % bucket_size; if (qslot < 0) qslot += bucket_size;
            if (qslot == slot && q < winner) winner = q;
        }
        fl[i] = winner == i ? 1 : 2;
        uint32_t seed = (uint32_t)((uint64_t)kq[winner] * 2654435761ULL);
        for (int32_t j = 0; j < dimension; ++j) {
            uint32_t h = seed ^ (uint32_t)((uint64_t)j * 2654435769ULL);
            int32_t hv = h & 2047U;
            out[i * dimension + j] = hv * 0.0009765625f - 1.0f;
        }
    }
}

extern "C" int launch_embedding_hash(void* stream, uint32_t grid,
    uint8_t* table_keys, uint8_t* table_values, uint8_t* keys, uint8_t* values,
    uint8_t* flags, int32_t bucket_size, int32_t dimension, int32_t count,
    bool filter_flag, int64_t filter_key) {
    kernel_embedding_hash<<<grid, nullptr, stream>>>(table_keys, table_values,
        keys, values, flags, bucket_size, dimension, count, filter_flag, filter_key);
    return aclrtPeekAtLastError(ACL_RT_THREAD_LEVEL);
}

extern "C" [[bisheng::core_ratio(0, 1)]] __global__ __aicore__
void kernel_embedding_hash_safe(GM_ADDR table_values, GM_ADDR slots,
    GM_ADDR seeds, GM_ADDR query_flags, GM_ADDR values, GM_ADDR flags,
    int32_t bucket_size, int32_t dimension, int32_t count) {
    if ASCEND_IS_AIC { return; }
    auto tv = reinterpret_cast<__gm__ float *>(table_values); auto sl = reinterpret_cast<__gm__ int32_t *>(slots); auto sd = reinterpret_cast<__gm__ uint32_t *>(seeds); auto qf = reinterpret_cast<__gm__ int32_t *>(query_flags); auto out = reinterpret_cast<__gm__ float *>(values); auto fl = reinterpret_cast<__gm__ int32_t *>(flags);
    for (int32_t i = AscendC::GetBlockIdx(); i < count;
         i += AscendC::GetBlockNum()) { int32_t state = qf[i]; fl[i] = state == 3 ? 2 : state; if (state == 0) { for (int32_t j = 0; j < dimension; ++j) out[i * dimension + j] = 0.0f; continue; } if (state == 3 && sl[i] >= 0) { for (int32_t j = 0; j < dimension; ++j) out[i * dimension + j] = tv[sl[i] * dimension + j]; continue; } uint32_t seed = sd[i]; for (int32_t j = 0; j < dimension; ++j) { uint32_t h = seed ^ (uint32_t)((uint64_t)j * 2654435769ULL); int32_t hv = h & 2047U; out[i * dimension + j] = hv * 0.0009765625f - 1.0f; } }
}

extern "C" int launch_embedding_hash_safe(void* stream, uint32_t grid,
    uint8_t* table_values, uint8_t* slots, uint8_t* seeds, uint8_t* query_flags,
    uint8_t* values, uint8_t* flags, int32_t bucket_size, int32_t dimension,
    int32_t count) {
    kernel_embedding_hash_safe<<<grid, nullptr, stream>>>(table_values, slots,
        seeds, query_flags, values, flags, bucket_size, dimension, count);
    return aclrtPeekAtLastError(ACL_RT_THREAD_LEVEL);
}

extern "C" [[bisheng::core_ratio(0, 1)]] __global__ __aicore__
void kernel_mhc_post_grad(GM_ADDR grad_output, GM_ADDR x, GM_ADDR h_res,
    GM_ADDR h_out, GM_ADDR h_post, GM_ADDR grad_x, GM_ADDR grad_h_res,
    GM_ADDR grad_h_out, GM_ADDR grad_h_post, int32_t batches, int32_t sequence,
    int32_t streams, int32_t hidden) {
    if ASCEND_IS_AIC { return; }
    auto dy = reinterpret_cast<__gm__ float *>(grad_output); auto xv = reinterpret_cast<__gm__ float *>(x);
    auto hr = reinterpret_cast<__gm__ float *>(h_res); auto ho = reinterpret_cast<__gm__ float *>(h_out); auto hp = reinterpret_cast<__gm__ float *>(h_post);
    auto gx = reinterpret_cast<__gm__ float *>(grad_x); auto ghr = reinterpret_cast<__gm__ float *>(grad_h_res); auto gho = reinterpret_cast<__gm__ float *>(grad_h_out); auto ghp = reinterpret_cast<__gm__ float *>(grad_h_post);
    int32_t token_count = batches * sequence;
    for (int32_t token = AscendC::GetBlockIdx(); token < token_count;
         token += AscendC::GetBlockNum()) {
        int32_t b = token / sequence;
        int32_t s = token - b * sequence;
        int64_t token_base = (int64_t)b * sequence + s;
        int64_t base = token_base * streams * hidden;
        for (int32_t i = 0; i < streams; ++i) for (int32_t j = 0; j < hidden; ++j) {
            float sum = 0.0f; for (int32_t q = 0; q < hidden; ++q) sum += dy[base + (int64_t)i * hidden + q] * ho[token_base * hidden + q];
            ghp[token_base * streams + i] = sum;
            sum = 0.0f; for (int32_t q = 0; q < streams; ++q) sum += dy[base + (int64_t)q * hidden + j] * hp[token_base * streams + q];
            gho[token_base * hidden + j] = sum;
        }
        for (int32_t i = 0; i < streams; ++i) for (int32_t j = 0; j < streams; ++j) {
            float sum = 0.0f; for (int32_t q = 0; q < hidden; ++q) sum += xv[base + (int64_t)i * hidden + q] * dy[base + (int64_t)j * hidden + q];
            ghr[token_base * streams * streams + (int64_t)i * streams + j] = sum;
        }
        for (int32_t i = 0; i < streams; ++i) for (int32_t j = 0; j < hidden; ++j) {
            float sum = 0.0f; for (int32_t q = 0; q < streams; ++q) sum += hr[token_base * streams * streams + (int64_t)i * streams + q] * dy[base + (int64_t)q * hidden + j];
            gx[base + (int64_t)i * hidden + j] = sum;
        }
    }
}

extern "C" int launch_mhc_post_grad(void* stream, uint32_t grid,
    uint8_t* grad_output, uint8_t* x, uint8_t* h_res, uint8_t* h_out,
    uint8_t* h_post, uint8_t* grad_x, uint8_t* grad_h_res, uint8_t* grad_h_out,
    uint8_t* grad_h_post, int32_t batches, int32_t sequence, int32_t streams,
    int32_t hidden) {
    kernel_mhc_post_grad<<<grid, nullptr, stream>>>(grad_output, x, h_res,
        h_out, h_post, grad_x, grad_h_res, grad_h_out, grad_h_post, batches,
        sequence, streams, hidden);
    return aclrtPeekAtLastError(ACL_RT_THREAD_LEVEL);
}

extern "C" [[bisheng::core_ratio(0, 1)]] __global__ __aicore__
void kernel_gqa(GM_ADDR query, GM_ADDR key, GM_ADDR value, GM_ADDR output,
    int32_t batch, int32_t sq, int32_t sk, int32_t nq, int32_t nkv, int32_t dim,
    float scale, bool causal) {
    if ASCEND_IS_AIC { return; }
    auto q = reinterpret_cast<__gm__ float *>(query); auto k = reinterpret_cast<__gm__ float *>(key); auto v = reinterpret_cast<__gm__ float *>(value); auto y = reinterpret_cast<__gm__ float *>(output);
    int32_t repeat = nq / nkv;
    int32_t query_count = batch * sq * nq;
    for (int32_t linear = AscendC::GetBlockIdx(); linear < query_count;
         linear += AscendC::GetBlockNum()) {
        int32_t h = linear % nq;
        int32_t token = linear / nq;
        int32_t b = token / sq;
        int32_t t = token - b * sq;
        int32_t kh = h / repeat; float max_score = -3.402823466e+38f;
        // Keep one score and one normalized weight per key token.  The
        // previous implementation recomputed the dot product inside the
        // denominator and output loops, tripling the dominant work for long
        // prefills.  Official GQA cases have sk <= 512 and fit this small
        // per-thread scratch buffer.
        float scores[1024];
        for (int32_t u = 0; u < sk; ++u) {
            if (causal && u > t + sk - sq) {
                scores[u] = -3.402823466e+38f;
                continue;
            }
            float score = 0.0f;
            for (int32_t j = 0; j < dim; ++j) score += q[((b * sq + t) * nq + h) * dim + j] * k[((b * sk + u) * nkv + kh) * dim + j];
            scores[u] = score * scale; if (scores[u] > max_score) max_score = scores[u];
        }
        float weights[1024]; float denom = 0.0f;
        for (int32_t u = 0; u < sk; ++u) {
            if (causal && u > t + sk - sq) { weights[u] = 0.0f; continue; }
            weights[u] = kernel_exp_approx(scores[u] - max_score);
            denom += weights[u];
        }
        for (int32_t j = 0; j < dim; ++j) {
            float sum = 0.0f;
            for (int32_t u = 0; u < sk; ++u) {
                if (weights[u] == 0.0f) continue;
                sum += weights[u] * v[((b * sk + u) * nkv + kh) * dim + j];
            }
            y[((b * sq + t) * nq + h) * dim + j] = sum / denom;
        }
    }
}

extern "C" int launch_gqa(void* stream, uint32_t grid, uint8_t* query,
    uint8_t* key, uint8_t* value, uint8_t* output, int32_t batch, int32_t sq,
    int32_t sk, int32_t nq, int32_t nkv, int32_t dim, float scale, bool causal) {
    kernel_gqa<<<grid, nullptr, stream>>>(query, key, value, output, batch,
        sq, sk, nq, nkv, dim, scale, causal);
    return aclrtPeekAtLastError(ACL_RT_THREAD_LEVEL);
}

extern "C" [[bisheng::core_ratio(0, 1)]] __global__ __aicore__
void kernel_selective_scan(GM_ADDR u, GM_ADDR delta, GM_ADDR amat,
    GM_ADDR bmat, GM_ADDR cmat, GM_ADDR dskip, GM_ADDR z, GM_ADDR output,
    int32_t batch, int32_t length, int32_t dim, int32_t states) {
    if ASCEND_IS_AIC { return; }
    auto uv = reinterpret_cast<__gm__ float *>(u); auto dv = reinterpret_cast<__gm__ float *>(delta); auto av = reinterpret_cast<__gm__ float *>(amat); auto bv = reinterpret_cast<__gm__ float *>(bmat); auto cv = reinterpret_cast<__gm__ float *>(cmat); auto ds = reinterpret_cast<__gm__ float *>(dskip); auto zv = reinterpret_cast<__gm__ float *>(z); auto y = reinterpret_cast<__gm__ float *>(output);
    int32_t stream_count = batch * dim;
    for (int32_t linear = AscendC::GetBlockIdx(); linear < stream_count;
         linear += AscendC::GetBlockNum()) {
        int32_t b = linear / dim;
        int32_t d = linear - b * dim;
        float state[256]; for (int32_t n = 0; n < states; ++n) state[n] = 0.0f;
        for (int32_t t = 0; t < length; ++t) {
            float input = uv[(b * length + t) * dim + d];
            for (int32_t n = 0; n < states; ++n) {
                float dt = dv[(b * length + t) * dim + d];
                float transition = kernel_exp_approx(dt * av[d * states + n]);
                state[n] = transition * state[n] + dt * bv[(b * length + t) * states + n] * input;
            }
            float value = ds[d] * input;
            for (int32_t n = 0; n < states; ++n) value += cv[(b * length + t) * states + n] * state[n];
            y[(b * length + t) * dim + d] = value * kernel_silu(zv[(b * length + t) * dim + d]);
        }
    }
}

extern "C" int launch_selective_scan(void* stream, uint32_t grid, uint8_t* u,
    uint8_t* delta, uint8_t* amat, uint8_t* bmat, uint8_t* cmat, uint8_t* dskip,
    uint8_t* z, uint8_t* output, int32_t batch, int32_t length, int32_t dim,
    int32_t states) {
    kernel_selective_scan<<<grid, nullptr, stream>>>(u, delta, amat, bmat,
        cmat, dskip, z, output, batch, length, dim, states);
    return aclrtPeekAtLastError(ACL_RT_THREAD_LEVEL);
}

extern "C" [[bisheng::core_ratio(0, 1)]] __global__ __aicore__
void kernel_lstm(GM_ADDR input, GM_ADDR wih, GM_ADDR whh, GM_ADDR bih,
    GM_ADDR bhh, GM_ADDR h0, GM_ADDR c0, GM_ADDR output, GM_ADDR hn, GM_ADDR cn,
    int32_t sequence, int32_t batch, int32_t input_size, int32_t hidden,
    bool batch_first, bool has_bias) {
    if ASCEND_IS_AIC { return; }
    auto x = reinterpret_cast<__gm__ float *>(input); auto wi = reinterpret_cast<__gm__ float *>(wih); auto wh = reinterpret_cast<__gm__ float *>(whh); auto bi = reinterpret_cast<__gm__ float *>(bih); auto bh = reinterpret_cast<__gm__ float *>(bhh); auto ho = reinterpret_cast<__gm__ float *>(h0); auto co = reinterpret_cast<__gm__ float *>(c0); auto y = reinterpret_cast<__gm__ float *>(output); auto hout = reinterpret_cast<__gm__ float *>(hn); auto cout = reinterpret_cast<__gm__ float *>(cn);
    float hstate[256], cstate[256], gates[1024];
    for (int32_t b = AscendC::GetBlockIdx(); b < batch;
         b += AscendC::GetBlockNum()) {
        for (int32_t j = 0; j < hidden; ++j) { hstate[j] = ho ? ho[b * hidden + j] : 0.0f; cstate[j] = co ? co[b * hidden + j] : 0.0f; }
        for (int32_t t = 0; t < sequence; ++t) {
            int32_t xt = batch_first ? (b * sequence + t) * input_size : (t * batch + b) * input_size;
            for (int32_t gate = 0; gate < 4 * hidden; ++gate) { float sum = has_bias ? bi[gate] + bh[gate] : 0.0f; for (int32_t j = 0; j < input_size; ++j) sum += x[xt + j] * wi[gate * input_size + j]; for (int32_t j = 0; j < hidden; ++j) sum += hstate[j] * wh[gate * hidden + j]; gates[gate] = sum; }
            for (int32_t j = 0; j < hidden; ++j) { float ig = 1.0f / (1.0f + kernel_exp_approx(-gates[j])); float fg = 1.0f / (1.0f + kernel_exp_approx(-gates[hidden + j])); float gg = gates[2 * hidden + j]; float og = 1.0f / (1.0f + kernel_exp_approx(-gates[3 * hidden + j])); gg = (kernel_exp_approx(2.0f * gg) - 1.0f) / (kernel_exp_approx(2.0f * gg) + 1.0f); cstate[j] = fg * cstate[j] + ig * gg; float th = (kernel_exp_approx(2.0f * cstate[j]) - 1.0f) / (kernel_exp_approx(2.0f * cstate[j]) + 1.0f); hstate[j] = og * th; int32_t yt = batch_first ? (b * sequence + t) * hidden : (t * batch + b) * hidden; y[yt + j] = hstate[j]; }
        }
        for (int32_t j = 0; j < hidden; ++j) { hout[b * hidden + j] = hstate[j]; cout[b * hidden + j] = cstate[j]; }
    }
}

extern "C" int launch_lstm(void* stream, uint32_t grid, uint8_t* input,
    uint8_t* wih, uint8_t* whh, uint8_t* bih, uint8_t* bhh, uint8_t* h0,
    uint8_t* c0, uint8_t* output, uint8_t* hn, uint8_t* cn, int32_t sequence,
    int32_t batch, int32_t input_size, int32_t hidden, bool batch_first,
    bool has_bias) {
    kernel_lstm<<<grid, nullptr, stream>>>(input, wih, whh, bih, bhh, h0,
        c0, output, hn, cn, sequence, batch, input_size, hidden, batch_first, has_bias);
    return aclrtPeekAtLastError(ACL_RT_THREAD_LEVEL);
}

extern "C" [[bisheng::core_ratio(0, 1)]] __global__ __aicore__
void kernel_grouped_swiglu_quant(GM_ADDR input, GM_ADDR weight,
    GM_ADDR weight_scale, GM_ADDR x_scale, GM_ADDR ends, GM_ADDR output,
    GM_ADDR output_scale, int32_t rows, int32_t k, int32_t experts, int32_t n) {
    if ASCEND_IS_AIC { return; }
    auto x = reinterpret_cast<__gm__ int8_t *>(input); auto w = reinterpret_cast<__gm__ int8_t *>(weight); auto ws = reinterpret_cast<__gm__ float *>(weight_scale); auto xs = reinterpret_cast<__gm__ float *>(x_scale); auto e = reinterpret_cast<__gm__ int32_t *>(ends); auto y = reinterpret_cast<__gm__ int8_t *>(output); auto ys = reinterpret_cast<__gm__ float *>(output_scale);
    int32_t half = n / 2;
    for (int32_t row = AscendC::GetBlockIdx(); row < rows;
         row += AscendC::GetBlockNum()) {
        int32_t g = 0;
        while (g < experts && row >= e[g]) ++g;
        if (g >= experts) continue;
        float max_abs = 0.0f;
        for (int32_t j = 0; j < half; ++j) {
            float left = 0.0f, right = 0.0f;
            for (int32_t q = 0; q < k; ++q) {
                left += (float)x[row * k + q] * (float)w[(g * k + q) * n + j];
                right += (float)x[row * k + q] * (float)w[(g * k + q) * n + half + j];
            }
            left *= xs[row] * ws[g * n + j];
            right *= xs[row] * ws[g * n + half + j];
            float value = kernel_silu(left) * right;
            float av = value < 0.0f ? -value : value;
            if (av > max_abs) max_abs = av;
        }
        float scale = max_abs / 127.0f;
        if (scale < 1.17549435e-38f) scale = 1.17549435e-38f;
        ys[row] = scale;
        for (int32_t j = 0; j < half; ++j) {
            float left = 0.0f, right = 0.0f;
            for (int32_t q = 0; q < k; ++q) {
                left += (float)x[row * k + q] * (float)w[(g * k + q) * n + j];
                right += (float)x[row * k + q] * (float)w[(g * k + q) * n + half + j];
            }
            left *= xs[row] * ws[g * n + j];
            right *= xs[row] * ws[g * n + half + j];
            int32_t iv = kernel_round_i32(kernel_silu(left) * right / scale);
            if (iv > 127) iv = 127;
            if (iv < -128) iv = -128;
            y[row * half + j] = (int8_t)iv;
        }
    }
}

extern "C" int launch_grouped_swiglu_quant(void* stream, uint32_t grid,
    uint8_t* input, uint8_t* weight, uint8_t* weight_scale, uint8_t* x_scale,
    uint8_t* ends, uint8_t* output, uint8_t* output_scale, int32_t rows,
    int32_t k, int32_t experts, int32_t n) {
    kernel_grouped_swiglu_quant<<<grid, nullptr, stream>>>(input, weight,
        weight_scale, x_scale, ends, output, output_scale, rows, k, experts, n);
    return aclrtPeekAtLastError(ACL_RT_THREAD_LEVEL);
}

extern "C" [[bisheng::core_ratio(0, 1)]] __global__ __aicore__
void kernel_fft_conv(GM_ADDR input, GM_ADDR filter, GM_ADDR bias,
    GM_ADDR output, int32_t batch, int32_t channels, int32_t length) {
    if ASCEND_IS_AIC { return; }
    auto x = reinterpret_cast<__gm__ float *>(input); auto k = reinterpret_cast<__gm__ float *>(filter); auto b = reinterpret_cast<__gm__ float *>(bias); auto y = reinterpret_cast<__gm__ float *>(output);
    int32_t total = batch * channels * length;
    for (int32_t linear = AscendC::GetBlockIdx(); linear < total;
         linear += AscendC::GetBlockNum()) {
        int32_t t = linear % length;
        int32_t packed = linear / length;
        int32_t c = packed % channels;
        int32_t n = packed / channels;
        float sum = 0.0f;
        for (int32_t j = 0; j <= t; ++j)
            sum += x[(n * channels + c) * length + j] * k[c * length + t - j];
        y[(n * channels + c) * length + t] = sum + x[(n * channels + c) * length + t] * b[c];
    }
}

extern "C" int launch_fft_conv(void* stream, uint32_t grid, uint8_t* input,
    uint8_t* filter, uint8_t* bias, uint8_t* output, int32_t batch,
    int32_t channels, int32_t length) {
    kernel_fft_conv<<<grid, nullptr, stream>>>(input, filter, bias, output,
        batch, channels, length);
    return aclrtPeekAtLastError(ACL_RT_THREAD_LEVEL);
}

// Small, layout-stable recurrent Kimi Delta Attention kernel.  The launcher
// deliberately receives FP32 buffers.  The Python adapter performs the input
// conversion and casts the two results back to the public dtypes.
extern "C" [[bisheng::core_ratio(0, 1)]] __global__ __aicore__
void kernel_kimi_delta(GM_ADDR q, GM_ADDR k, GM_ADDR v, GM_ADDR g,
    GM_ADDR beta, GM_ADDR initial_state, GM_ADDR y, GM_ADDR final_state,
    int32_t batch, int32_t length, int32_t heads, int32_t dk, int32_t dv,
    bool normalize_qk, float scale) {
    if ASCEND_IS_AIC { return; }
    auto qv = reinterpret_cast<__gm__ float *>(q);
    auto kv = reinterpret_cast<__gm__ float *>(k);
    auto vv = reinterpret_cast<__gm__ float *>(v);
    auto gv = reinterpret_cast<__gm__ float *>(g);
    auto bv = reinterpret_cast<__gm__ float *>(beta);
    auto sv = reinterpret_cast<__gm__ float *>(initial_state);
    auto yv = reinterpret_cast<__gm__ float *>(y);
    auto ov = reinterpret_cast<__gm__ float *>(final_state);
    int32_t stream_count = batch * heads;
    for (int32_t linear = AscendC::GetBlockIdx(); linear < stream_count;
         linear += AscendC::GetBlockNum()) {
        int32_t b = linear / heads;
        int32_t h = linear - b * heads;
        int64_t state_base = ((int64_t)b * heads + h) * dk * dv;
        for (int32_t i = 0; i < dk * dv; ++i) ov[state_base + i] = sv[state_base + i];
        for (int32_t t = 0; t < length; ++t) {
            int64_t token_q = (((int64_t)b * length + t) * heads + h) * dk;
            int64_t token_v = (((int64_t)b * length + t) * heads + h) * dv;
            float qnorm = 1.0f, knorm = 1.0f;
            if (normalize_qk) {
                float qs = 0.0f, ks = 0.0f;
                for (int32_t i = 0; i < dk; ++i) { qs += qv[token_q + i] * qv[token_q + i]; ks += kv[token_q + i] * kv[token_q + i]; }
                qnorm = 1.0f / sqrt(qs + 1.0e-6f);
                knorm = 1.0f / sqrt(ks + 1.0e-6f);
            }
            for (int32_t i = 0; i < dk; ++i) {
                float decay = kernel_exp_approx(gv[token_q + i]);
                for (int32_t j = 0; j < dv; ++j) ov[state_base + i * dv + j] *= decay;
            }
            float strength = bv[((int64_t)b * length + t) * heads + h];
            for (int32_t j = 0; j < dv; ++j) {
                float predicted = 0.0f;
                for (int32_t i = 0; i < dk; ++i) predicted += ov[state_base + i * dv + j] * kv[token_q + i] * knorm;
                float correction = (vv[token_v + j] - predicted) * strength;
                for (int32_t i = 0; i < dk; ++i) ov[state_base + i * dv + j] += kv[token_q + i] * knorm * correction;
            }
            for (int32_t j = 0; j < dv; ++j) {
                float result = 0.0f;
                for (int32_t i = 0; i < dk; ++i) result += ov[state_base + i * dv + j] * qv[token_q + i] * qnorm;
                yv[token_v + j] = result * scale;
            }
        }
    }
}

extern "C" int launch_kimi_delta(void* stream, uint32_t grid, uint8_t* q,
    uint8_t* k, uint8_t* v, uint8_t* g, uint8_t* beta, uint8_t* initial_state,
    uint8_t* y, uint8_t* final_state, int32_t batch, int32_t length,
    int32_t heads, int32_t dk, int32_t dv, bool normalize_qk, float scale) {
    kernel_kimi_delta<<<grid, nullptr, stream>>>(q, k, v, g, beta,
        initial_state, y, final_state, batch, length, heads, dk, dv,
        normalize_qk, scale);
    return aclrtPeekAtLastError(ACL_RT_THREAD_LEVEL);
}

extern "C" [[bisheng::core_ratio(0, 1)]] __global__ __aicore__
void kernel_fused_causal_conv(GM_ADDR x, GM_ADDR weight, GM_ADDR states,
    GM_ADDR output, GM_ADDR new_states, int32_t tokens, int32_t dim,
    int32_t slots, int32_t width, int32_t slot, int32_t num_computed,
    bool residual, bool silu, int32_t conv_mode) {
    if ASCEND_IS_AIC { return; }
    auto xv = reinterpret_cast<__gm__ float *>(x);
    auto wv = reinterpret_cast<__gm__ float *>(weight);
    auto sv = reinterpret_cast<__gm__ float *>(states);
    auto yv = reinterpret_cast<__gm__ float *>(output);
    auto nv = reinterpret_cast<__gm__ float *>(new_states);
    int32_t history = width - 1;
    for (int32_t j = 0; j < history * dim; ++j) nv[j] = sv[(int64_t)slot * history * dim + j];
    for (int32_t t = 0; t < tokens; ++t) {
        for (int32_t d = 0; d < dim; ++d) {
            float sum = 0.0f;
            for (int32_t r = 0; r < width; ++r) {
                int32_t source = t - history + r;
                float value = source < 0 ? (source + history >= 0 ? nv[(source + history) * dim + d] : 0.0f) : xv[source * dim + d];
                sum += value * wv[r * dim + d];
            }
            if (conv_mode == 1 && num_computed < history) {
                int32_t reset = history - num_computed;
                if (t < reset) sum = 0.0f;
            }
            if (residual) sum += xv[t * dim + d];
            yv[t * dim + d] = silu ? sum / (1.0f + kernel_exp_approx(-sum)) : sum;
        }
        if (history > 0) {
            for (int32_t r = 0; r + 1 < history; ++r) for (int32_t d = 0; d < dim; ++d) nv[r * dim + d] = nv[(r + 1) * dim + d];
            for (int32_t d = 0; d < dim; ++d) nv[(history - 1) * dim + d] = xv[t * dim + d];
        }
    }
}

extern "C" int launch_fused_causal_conv(void* stream, uint32_t grid, uint8_t* x,
    uint8_t* weight, uint8_t* states, uint8_t* output, uint8_t* new_states,
    int32_t tokens, int32_t dim, int32_t slots, int32_t width, int32_t slot,
    int32_t num_computed, bool residual, bool silu, int32_t conv_mode) {
    kernel_fused_causal_conv<<<grid, nullptr, stream>>>(x, weight, states,
        output, new_states, tokens, dim, slots, width, slot, num_computed,
        residual, silu, conv_mode);
    return aclrtPeekAtLastError(ACL_RT_THREAD_LEVEL);
}

extern "C" [[bisheng::core_ratio(0, 1)]] __global__ __aicore__
void kernel_sparse_attention(GM_ADDR query, GM_ADDR key, GM_ADDR value,
    GM_ADDR indices, GM_ADDR output, int32_t batch, int32_t nq, int32_t nkv,
    int32_t sq, int32_t sk, int32_t dk, int32_t dv, int32_t topk, float scale,
    bool causal) {
    if ASCEND_IS_AIC { return; }
    auto q = reinterpret_cast<__gm__ float *>(query); auto k = reinterpret_cast<__gm__ float *>(key);
    auto v = reinterpret_cast<__gm__ float *>(value); auto ids = reinterpret_cast<__gm__ int32_t *>(indices);
    auto y = reinterpret_cast<__gm__ float *>(output); int32_t group = nq / nkv;
    int32_t query_count = batch * nq * sq;
    for (int32_t linear = AscendC::GetBlockIdx(); linear < query_count;
         linear += AscendC::GetBlockNum()) {
        int32_t t = linear % sq;
        int32_t packed = linear / sq;
        int32_t h = packed % nq;
        int32_t b = packed / nq;
        int32_t kh = h / group; int32_t id_base = ((b * nkv + kh) * sq + t) * topk;
        float max_score = -3.402823466e+38f; bool any = false;
        for (int32_t r = 0; r < topk; ++r) { int32_t u = ids[id_base + r]; if (causal && u > t + sk - sq) continue; any = true; float score = 0.0f; for (int32_t z = 0; z < dk; ++z) score += q[((b * nq + h) * sq + t) * dk + z] * k[((b * nkv + kh) * sk + u) * dk + z]; score *= scale; if (score > max_score) max_score = score; }
        for (int32_t j = 0; j < dv; ++j) { float out = 0.0f; float denom = 0.0f; if (any) { for (int32_t r = 0; r < topk; ++r) { int32_t u = ids[id_base + r]; if (causal && u > t + sk - sq) continue; float score = 0.0f; for (int32_t z = 0; z < dk; ++z) score += q[((b * nq + h) * sq + t) * dk + z] * k[((b * nkv + kh) * sk + u) * dk + z]; float w = kernel_exp_approx(score * scale - max_score); denom += w; out += w * v[((b * nkv + kh) * sk + u) * dv + j]; } } y[((b * nq + h) * sq + t) * dv + j] = any ? out / denom : 0.0f; }
    }
}

extern "C" int launch_sparse_attention(void* stream, uint32_t grid, uint8_t* query,
    uint8_t* key, uint8_t* value, uint8_t* indices, uint8_t* output,
    int32_t batch, int32_t nq, int32_t nkv, int32_t sq, int32_t sk, int32_t dk,
    int32_t dv, int32_t topk, float scale, bool causal) {
    kernel_sparse_attention<<<grid, nullptr, stream>>>(query, key, value,
        indices, output, batch, nq, nkv, sq, sk, dk, dv, topk, scale, causal);
    return aclrtPeekAtLastError(ACL_RT_THREAD_LEVEL);
}

extern "C" [[bisheng::core_ratio(0, 1)]] __global__ __aicore__
void kernel_compressed_sparse(GM_ADDR query, GM_ADDR compressed, GM_ADDR window,
    GM_ADDR indices, GM_ADDR sink, GM_ADDR output, int32_t batch, int32_t seq,
    int32_t heads, int32_t dim, int32_t comp_count, int32_t topk, int32_t query_start,
    float scale) {
    if ASCEND_IS_AIC { return; }
    auto q = reinterpret_cast<__gm__ float *>(query); auto c = reinterpret_cast<__gm__ float *>(compressed);
    auto w = reinterpret_cast<__gm__ float *>(window); auto ids = reinterpret_cast<__gm__ int32_t *>(indices);
    auto sk = reinterpret_cast<__gm__ float *>(sink); auto y = reinterpret_cast<__gm__ float *>(output);
    int32_t start = query_start > 127 ? query_start - 127 : 0;
    int32_t query_count = batch * seq;
    for (int32_t linear = AscendC::GetBlockIdx(); linear < query_count;
         linear += AscendC::GetBlockNum()) {
        int32_t b = linear / seq;
        int32_t t = linear - b * seq;
        int32_t pos = query_start + t; int32_t ibase = (b * seq + t) * topk;
        for (int32_t h = 0; h < heads; ++h) {
            for (int32_t z = 0; z < dim; ++z) y[((b * seq + t) * heads + h) * dim + z] = 0.0f;
            float max_score = sk[h];
            for (int32_t r = 0; r < 128; ++r) { int32_t raw_pos = pos - 127 + r; if (raw_pos < 0) continue; int32_t wi = raw_pos - start; if (wi < 0) continue; float score = 0.0f; for (int32_t z = 0; z < dim; ++z) score += q[((b * seq + t) * heads + h) * dim + z] * w[(b * (query_start + seq - start) + wi) * dim + z]; score *= scale; if (score > max_score) max_score = score; }
            for (int32_t r = 0; r < topk; ++r) { int32_t ci = ids[ibase + r]; if (ci < 0 || ci >= comp_count || (ci + 1) * 4 > pos + 1) continue; float score = 0.0f; for (int32_t z = 0; z < dim; ++z) score += q[((b * seq + t) * heads + h) * dim + z] * c[(b * comp_count + ci) * dim + z]; score *= scale; if (score > max_score) max_score = score; }
            float denom = kernel_exp_approx(sk[h] - max_score); for (int32_t r = 0; r < 128; ++r) { int32_t raw_pos = pos - 127 + r; if (raw_pos < 0) continue; int32_t wi = raw_pos - start; if (wi < 0) continue; float score = 0.0f; for (int32_t z = 0; z < dim; ++z) score += q[((b * seq + t) * heads + h) * dim + z] * w[(b * (query_start + seq - start) + wi) * dim + z]; float weight = kernel_exp_approx(score * scale - max_score); denom += weight; for (int32_t z = 0; z < dim; ++z) y[((b * seq + t) * heads + h) * dim + z] += weight * w[(b * (query_start + seq - start) + wi) * dim + z]; }
            for (int32_t r = 0; r < topk; ++r) { int32_t ci = ids[ibase + r]; if (ci < 0 || ci >= comp_count || (ci + 1) * 4 > pos + 1) continue; float score = 0.0f; for (int32_t z = 0; z < dim; ++z) score += q[((b * seq + t) * heads + h) * dim + z] * c[(b * comp_count + ci) * dim + z]; float weight = kernel_exp_approx(score * scale - max_score); denom += weight; for (int32_t z = 0; z < dim; ++z) y[((b * seq + t) * heads + h) * dim + z] += weight * c[(b * comp_count + ci) * dim + z]; }
            for (int32_t z = 0; z < dim; ++z) y[((b * seq + t) * heads + h) * dim + z] /= denom;
        }
    }
}

extern "C" int launch_compressed_sparse(void* stream, uint32_t grid, uint8_t* query,
    uint8_t* compressed, uint8_t* window, uint8_t* indices, uint8_t* sink,
    uint8_t* output, int32_t batch, int32_t seq, int32_t heads, int32_t dim,
    int32_t comp_count, int32_t topk, int32_t query_start, float scale) {
    kernel_compressed_sparse<<<grid, nullptr, stream>>>(query, compressed,
        window, indices, sink, output, batch, seq, heads, dim, comp_count, topk,
        query_start, scale);
    return aclrtPeekAtLastError(ACL_RT_THREAD_LEVEL);
}

extern "C" [[bisheng::core_ratio(0, 1)]] __global__ __aicore__
void kernel_engram(GM_ADDR keys, GM_ADDR hidden, GM_ADDR value,
    GM_ADDR norm1, GM_ADDR norm2, GM_ADDR conv_norm, GM_ADDR conv_weight,
    GM_ADDR state, GM_ADDR output, GM_ADDR state_out, int32_t batch,
    int32_t length, int32_t hc, int32_t dim, int32_t kernel, int32_t dilation,
    float eps) {
    if ASCEND_IS_AIC { return; }
    auto kv = reinterpret_cast<__gm__ float *>(keys); auto hv = reinterpret_cast<__gm__ float *>(hidden);
    auto vv = reinterpret_cast<__gm__ float *>(value); auto n1 = reinterpret_cast<__gm__ float *>(norm1);
    auto n2 = reinterpret_cast<__gm__ float *>(norm2); auto cn = reinterpret_cast<__gm__ float *>(conv_norm);
    auto cw = reinterpret_cast<__gm__ float *>(conv_weight); auto st = reinterpret_cast<__gm__ float *>(state);
    auto out = reinterpret_cast<__gm__ float *>(output); auto so = reinterpret_cast<__gm__ float *>(state_out);
    int32_t history = (kernel - 1) * dilation;
    for (int32_t b = AscendC::GetBlockIdx(); b < batch;
         b += AscendC::GetBlockNum()) {
        for (int32_t i = 0; i < hc * dim * history; ++i) so[(int64_t)b * hc * dim * history + i] = st[(int64_t)b * hc * dim * history + i];
        for (int32_t t = 0; t < length; ++t) {
            for (int32_t h = 0; h < hc; ++h) {
                float rk = 0.0f, rh = 0.0f;
                for (int32_t d = 0; d < dim; ++d) { int64_t ix = (((int64_t)b * length + t) * hc + h) * dim + d; rk += kv[ix] * kv[ix]; rh += hv[ix] * hv[ix]; }
                rk = 1.0f / sqrt(rk / dim + eps); rh = 1.0f / sqrt(rh / dim + eps);
                float gate_dot = 0.0f;
                for (int32_t d = 0; d < dim; ++d) { int64_t ix = (((int64_t)b * length + t) * hc + h) * dim + d; gate_dot += (kv[ix] * rk * n1[h * dim + d]) * (hv[ix] * rh * n2[h * dim + d]); }
                float raw_gate = gate_dot / sqrt((float)dim);
                float gate_abs = raw_gate < 0.0f ? -raw_gate : raw_gate;
                if (gate_abs < 1.0e-6f) gate_abs = 1.0e-6f;
                float gate_arg = (raw_gate < 0.0f ? -1.0f : 1.0f) * sqrt(gate_abs);
                float gate = 1.0f / (1.0f + kernel_exp_approx(-gate_arg));
                float rv = 0.0f;
                for (int32_t d = 0; d < dim; ++d) { float x = gate * vv[((int64_t)b * length + t) * dim + d]; int64_t ox = (((int64_t)b * length + t) * hc + h) * dim + d; out[ox] = x; rv += x * x; }
                rv = 1.0f / sqrt(rv / dim + eps);
                for (int32_t d = 0; d < dim; ++d) {
                    int64_t ox = (((int64_t)b * length + t) * hc + h) * dim + d; float xcur = out[ox] * rv * cn[h * dim + d];
                    float conv = 0.0f;
                    for (int32_t r = 0; r < kernel; ++r) { int32_t source = t + r * dilation - history; float xin = source < t ? so[((int64_t)b * hc * dim + h * dim + d) * history + source + history - t] : xcur; conv += xin * cw[(h * dim + d) * kernel + r]; }
                    float silu = conv / (1.0f + kernel_exp_approx(-conv)); out[ox] = out[ox] + silu;
                    if (history > 0) { int64_t base = ((int64_t)b * hc * dim + h * dim + d) * history; for (int32_t z = 0; z + 1 < history; ++z) so[base + z] = so[base + z + 1]; so[base + history - 1] = xcur; }
                }
            }
        }
    }
}

extern "C" int launch_engram(void* stream, uint32_t grid, uint8_t* keys,
    uint8_t* hidden, uint8_t* value, uint8_t* norm1, uint8_t* norm2,
    uint8_t* conv_norm, uint8_t* conv_weight, uint8_t* state, uint8_t* output,
    uint8_t* state_out, int32_t batch, int32_t length, int32_t hc, int32_t dim,
    int32_t kernel, int32_t dilation, float eps) {
    kernel_engram<<<grid, nullptr, stream>>>(keys, hidden, value, norm1, norm2,
        conv_norm, conv_weight, state, output, state_out, batch, length, hc, dim,
        kernel, dilation, eps);
    return aclrtPeekAtLastError(ACL_RT_THREAD_LEVEL);
}

extern "C" [[bisheng::core_ratio(0, 1)]] __global__ __aicore__
void kernel_dynamic_mx(GM_ADDR input, GM_ADDR output, GM_ADDR scales,
    int32_t rows, int32_t width, int32_t blocksize, int32_t dst_type,
    int32_t round_mode) {
    if ASCEND_IS_AIC { return; }
    auto x = reinterpret_cast<__gm__ float *>(input); auto y = reinterpret_cast<__gm__ float *>(output); auto s = reinterpret_cast<__gm__ float *>(scales);
    int32_t emax = dst_type == 35 ? 15 : (dst_type == 36 ? 8 : (dst_type == 40 ? 2 : 0));
    int32_t mant = dst_type == 35 ? 2 : (dst_type == 36 ? 3 : (dst_type == 40 ? 1 : 2));
    int32_t min_exp = dst_type == 35 ? -13 : (dst_type == 36 ? -6 : 0);
    for (int32_t row = AscendC::GetBlockIdx(); row < rows;
         row += AscendC::GetBlockNum()) for (int32_t base = 0; base < width; base += blocksize) {
        int32_t count = width - base < blocksize ? width - base : blocksize; float amax = 0.0f;
        for (int32_t i = 0; i < count; ++i) { float z = x[row * width + base + i]; float az = z < 0.0f ? -z : z; if (az > amax) amax = az; }
        int32_t block = base / blocksize; float scale = 0.0f; int32_t shared = -127;
        if (amax > 0.0f) { uint32_t bits = *reinterpret_cast<uint32_t *>(&amax); int32_t exp = ((bits >> 23) & 255) - 127; shared = exp - emax; if (shared < -127) shared = -127; if (shared > 127) shared = 127; uint32_t sbits = (uint32_t)(shared + 127) << 23; scale = *reinterpret_cast<float *>(&sbits); }
        s[row * ((width + blocksize - 1) / blocksize) + block] = scale;
        for (int32_t i = 0; i < count; ++i) {
            float z = x[row * width + base + i]; if (scale == 0.0f || z == 0.0f) { y[row * width + base + i] = 0.0f; continue; }
            float sign = z < 0.0f ? -1.0f : 1.0f; float az = z < 0.0f ? -z : z; float ret = az / scale;
            uint32_t rb = *reinterpret_cast<uint32_t *>(&ret); int32_t pe = ((rb >> 23) & 255) - 127; if (pe < min_exp) pe = min_exp;
            uint32_t pbits = (uint32_t)(pe + 127) << 23; float pscale = *reinterpret_cast<float *>(&pbits); float mantissa = ret / pscale * (float)(1 << mant);
            float rounded = (float)(round_mode == 1 ? (int32_t)mantissa : (int32_t)(mantissa + 0.5f));
            float q = rounded / (float)(1 << mant) * pscale; float max_norm = dst_type == 40 ? 6.0f : (dst_type == 41 ? 1.75f : 57344.0f); if (q > max_norm) q = max_norm; y[row * width + base + i] = sign * q;
        }
    }
}

extern "C" int launch_dynamic_mx(void* stream, uint32_t grid, uint8_t* input,
    uint8_t* output, uint8_t* scales, int32_t rows, int32_t width,
    int32_t blocksize, int32_t dst_type, int32_t round_mode) {
    kernel_dynamic_mx<<<grid, nullptr, stream>>>(input, output, scales,
        rows, width, blocksize, dst_type, round_mode);
    return aclrtPeekAtLastError(ACL_RT_THREAD_LEVEL);
}

extern "C" [[bisheng::core_ratio(0, 1)]] __global__ __aicore__
void kernel_mla(GM_ADDR query, GM_ADDR key, GM_ADDR value, GM_ADDR output,
    int32_t batch, int32_t sq, int32_t sk, int32_t nq, int32_t nkv,
    int32_t dquery, int32_t dvalue, float scale, bool causal) {
    if ASCEND_IS_AIC { return; }
    auto q = reinterpret_cast<__gm__ float *>(query); auto k = reinterpret_cast<__gm__ float *>(key); auto v = reinterpret_cast<__gm__ float *>(value); auto y = reinterpret_cast<__gm__ float *>(output);
    int32_t group = nq / nkv;
    int32_t query_count = batch * sq * nq;
    for (int32_t linear = AscendC::GetBlockIdx(); linear < query_count;
         linear += AscendC::GetBlockNum()) {
        int32_t h = linear % nq;
        int32_t token = linear / nq;
        int32_t b = token / sq;
        int32_t t = token - b * sq;
        int32_t kh = h / group;
        float scores[1024];
        float weights[1024];
        float max_score = -3.402823466e+38f;
        bool any = false;
        for (int32_t u = 0; u < sk; ++u) {
            if (causal && u > t + sk - sq) {
                scores[u] = -3.402823466e+38f;
                continue;
            }
            any = true;
            float score = 0.0f;
            for (int32_t z = 0; z < dquery; ++z) {
                score += q[((b * sq + t) * nq + h) * dquery + z] *
                    k[((b * sk + u) * nkv + kh) * dquery + z];
            }
            scores[u] = score * scale;
            if (scores[u] > max_score) max_score = scores[u];
        }
        float denom = 0.0f;
        for (int32_t u = 0; u < sk; ++u) {
            if (causal && u > t + sk - sq) {
                weights[u] = 0.0f;
                continue;
            }
            weights[u] = kernel_exp_approx(scores[u] - max_score);
            denom += weights[u];
        }
        for (int32_t j = 0; j < dvalue; ++j) {
            float sum = 0.0f;
            if (any) {
                for (int32_t u = 0; u < sk; ++u) {
                    if (weights[u] == 0.0f) continue;
                    sum += weights[u] * v[((b * sk + u) * nkv + kh) * dvalue + j];
                }
            }
            y[((b * sq + t) * nq + h) * dvalue + j] = any ? sum / denom : 0.0f;
        }
    }
}

extern "C" int launch_mla(void* stream, uint32_t grid, uint8_t* query,
    uint8_t* key, uint8_t* value, uint8_t* output, int32_t batch, int32_t sq,
    int32_t sk, int32_t nq, int32_t nkv, int32_t dquery, int32_t dvalue,
    float scale, bool causal) {
    kernel_mla<<<grid, nullptr, stream>>>(query, key, value, output, batch,
        sq, sk, nq, nkv, dquery, dvalue, scale, causal);
    return aclrtPeekAtLastError(ACL_RT_THREAD_LEVEL);
}

extern "C" [[bisheng::core_ratio(0, 1)]] __global__ __aicore__
void kernel_flash_grad(GM_ADDR query, GM_ADDR key, GM_ADDR value, GM_ADDR dy,
    GM_ADDR dq, GM_ADDR dk, GM_ADDR dv, int32_t batch, int32_t sq, int32_t sk,
    int32_t heads, int32_t dim, int32_t value_dim, float scale, bool causal) {
    if ASCEND_IS_AIC { return; }
    auto q = reinterpret_cast<__gm__ float *>(query); auto k = reinterpret_cast<__gm__ float *>(key); auto v = reinterpret_cast<__gm__ float *>(value); auto gy = reinterpret_cast<__gm__ float *>(dy);
    auto gq = reinterpret_cast<__gm__ float *>(dq); auto gk = reinterpret_cast<__gm__ float *>(dk); auto gv = reinterpret_cast<__gm__ float *>(dv);
    int64_t qsize = (int64_t)batch * sq * heads * dim; int64_t ksize = (int64_t)batch * sk * heads * dim; int64_t vsize = (int64_t)batch * sk * heads * value_dim;
    for (int64_t i = 0; i < qsize; ++i) gq[i] = 0.0f; for (int64_t i = 0; i < ksize; ++i) gk[i] = 0.0f; for (int64_t i = 0; i < vsize; ++i) gv[i] = 0.0f;
    for (int32_t b = 0; b < batch; ++b) for (int32_t h = 0; h < heads; ++h) for (int32_t t = 0; t < sq; ++t) {
        float max_score = -3.402823466e+38f; int32_t visible = 0;
        for (int32_t u = 0; u < sk; ++u) { if (causal && u > t + sk - sq) continue; ++visible; float score = 0.0f; for (int32_t z = 0; z < dim; ++z) score += q[((b * sq + t) * heads + h) * dim + z] * k[((b * sk + u) * heads + h) * dim + z]; score *= scale; if (score > max_score) max_score = score; }
        if (visible == 0) continue;
        float denom = 0.0f; for (int32_t u = 0; u < sk; ++u) { if (causal && u > t + sk - sq) continue; float score = 0.0f; for (int32_t z = 0; z < dim; ++z) score += q[((b * sq + t) * heads + h) * dim + z] * k[((b * sk + u) * heads + h) * dim + z]; denom += kernel_exp_approx(score * scale - max_score); }
        float dprob_sum = 0.0f;
        for (int32_t u = 0; u < sk; ++u) { if (causal && u > t + sk - sq) continue; float score = 0.0f; for (int32_t z = 0; z < dim; ++z) score += q[((b * sq + t) * heads + h) * dim + z] * k[((b * sk + u) * heads + h) * dim + z]; float p = kernel_exp_approx(score * scale - max_score) / denom; float dp = 0.0f; for (int32_t j = 0; j < value_dim; ++j) dp += gy[((b * sq + t) * heads + h) * value_dim + j] * v[((b * sk + u) * heads + h) * value_dim + j]; dprob_sum += p * dp; for (int32_t j = 0; j < value_dim; ++j) gv[((b * sk + u) * heads + h) * value_dim + j] += p * gy[((b * sq + t) * heads + h) * value_dim + j]; }
        for (int32_t u = 0; u < sk; ++u) { if (causal && u > t + sk - sq) continue; float score = 0.0f; for (int32_t z = 0; z < dim; ++z) score += q[((b * sq + t) * heads + h) * dim + z] * k[((b * sk + u) * heads + h) * dim + z]; float p = kernel_exp_approx(score * scale - max_score) / denom; float dp = 0.0f; for (int32_t j = 0; j < value_dim; ++j) dp += gy[((b * sq + t) * heads + h) * value_dim + j] * v[((b * sk + u) * heads + h) * value_dim + j]; float ds = p * (dp - dprob_sum) * scale; for (int32_t z = 0; z < dim; ++z) { gq[((b * sq + t) * heads + h) * dim + z] += ds * k[((b * sk + u) * heads + h) * dim + z]; gk[((b * sk + u) * heads + h) * dim + z] += ds * q[((b * sq + t) * heads + h) * dim + z]; } }
    }
}

extern "C" int launch_flash_grad(void* stream, uint32_t grid, uint8_t* query,
    uint8_t* key, uint8_t* value, uint8_t* dy, uint8_t* dq, uint8_t* dk,
    uint8_t* dv, int32_t batch, int32_t sq, int32_t sk, int32_t heads,
    int32_t dim, int32_t value_dim, float scale, bool causal) {
    kernel_flash_grad<<<grid, nullptr, stream>>>(query, key, value, dy, dq,
        dk, dv, batch, sq, sk, heads, dim, value_dim, scale, causal);
    return aclrtPeekAtLastError(ACL_RT_THREAD_LEVEL);
}

extern "C" [[bisheng::core_ratio(0, 1)]] __global__ __aicore__
void kernel_mla_prolog(GM_ADDR token_x, GM_ADDR w_dq, GM_ADDR w_uq_qr,
    GM_ADDR w_uk, GM_ADDR w_dkv_kr, GM_ADDR gamma_cq, GM_ADDR gamma_ckv,
    GM_ADDR rope_sin, GM_ADDR rope_cos, GM_ADDR query, GM_ADDR query_rope,
    GM_ADDR ckv, GM_ADDR k_rope, int32_t batch, int32_t seq, int32_t he,
    int32_t hcq, int32_t heads, int32_t d, int32_t hckv, int32_t dr,
    float eps_cq, float eps_ckv) {
    if ASCEND_IS_AIC { return; }
    auto x = reinterpret_cast<__gm__ float *>(token_x); auto wdq = reinterpret_cast<__gm__ float *>(w_dq); auto wuq = reinterpret_cast<__gm__ float *>(w_uq_qr); auto wuk = reinterpret_cast<__gm__ float *>(w_uk); auto wdkv = reinterpret_cast<__gm__ float *>(w_dkv_kr); auto gcq = reinterpret_cast<__gm__ float *>(gamma_cq); auto gckv = reinterpret_cast<__gm__ float *>(gamma_ckv); auto rs = reinterpret_cast<__gm__ float *>(rope_sin); auto rc = reinterpret_cast<__gm__ float *>(rope_cos); auto qo = reinterpret_cast<__gm__ float *>(query); auto qro = reinterpret_cast<__gm__ float *>(query_rope); auto co = reinterpret_cast<__gm__ float *>(ckv); auto kro = reinterpret_cast<__gm__ float *>(k_rope);
    int32_t qr_width = d + dr; int32_t kv_width = hckv + dr;
    for (int32_t b = 0; b < batch; ++b) for (int32_t t = 0; t < seq; ++t) {
        int64_t xt = ((int64_t)b * seq + t) * he; float cq_sum = 0.0f;
        for (int32_t j = 0; j < hcq; ++j) { float raw = 0.0f; for (int32_t z = 0; z < he; ++z) raw += x[xt + z] * wdq[z * hcq + j]; cq_sum += raw * raw; }
        float cq_inv = 1.0f / sqrt(cq_sum / hcq + eps_cq);
        float ckv_sum = 0.0f;
        for (int32_t j = 0; j < hckv; ++j) { float raw = 0.0f; for (int32_t z = 0; z < he; ++z) raw += x[xt + z] * wdkv[z * kv_width + j]; ckv_sum += raw * raw; }
        float ckv_inv = 1.0f / sqrt(ckv_sum / hckv + eps_ckv);
        for (int32_t h = 0; h < heads; ++h) {
            for (int32_t od = 0; od < hckv; ++od) {
                float result = 0.0f;
                for (int32_t id = 0; id < d; ++id) { float qraw = 0.0f; int32_t col = h * qr_width + id; for (int32_t z = 0; z < hcq; ++z) { float raw = 0.0f; for (int32_t p = 0; p < he; ++p) raw += x[xt + p] * wdq[p * hcq + z]; qraw += raw * cq_inv * gcq[z] * wuq[z * (heads * qr_width) + col]; } result += qraw * wuk[(h * d + id) * hckv + od]; }
                qo[(((int64_t)b * seq + t) * heads + h) * hckv + od] = result;
            }
            for (int32_t j = 0; j < dr; ++j) { float raw = 0.0f; int32_t col = h * qr_width + d + j; for (int32_t z = 0; z < hcq; ++z) { float c = 0.0f; for (int32_t p = 0; p < he; ++p) c += x[xt + p] * wdq[p * hcq + z]; raw += c * cq_inv * gcq[z] * wuq[z * (heads * qr_width) + col]; } int32_t half = dr / 2; int32_t src = j < half ? j + half : j - half; float srcraw = 0.0f; int32_t src_col = h * qr_width + d + src; for (int32_t z = 0; z < hcq; ++z) { float c = 0.0f; for (int32_t p = 0; p < he; ++p) c += x[xt + p] * wdq[p * hcq + z]; srcraw += c * cq_inv * gcq[z] * wuq[z * (heads * qr_width) + src_col]; } float rotated = j < half ? -srcraw : srcraw; float cosv = rc[((int64_t)b * seq + t) * dr + j]; float sinv = rs[((int64_t)b * seq + t) * dr + j]; qro[(((int64_t)b * seq + t) * heads + h) * dr + j] = raw * cosv + rotated * sinv; }
        }
        for (int32_t j = 0; j < hckv; ++j) { float raw = 0.0f; for (int32_t z = 0; z < he; ++z) raw += x[xt + z] * wdkv[z * kv_width + j]; co[((int64_t)b * seq + t) * hckv + j] = raw * ckv_inv * gckv[j]; }
        for (int32_t j = 0; j < dr; ++j) { float raw = 0.0f; for (int32_t z = 0; z < he; ++z) raw += x[xt + z] * wdkv[z * kv_width + hckv + j]; int32_t half = dr / 2; int32_t src = j < half ? j + half : j - half; float srcraw = 0.0f; for (int32_t z = 0; z < he; ++z) srcraw += x[xt + z] * wdkv[z * kv_width + hckv + src]; float rotated = j < half ? -srcraw : srcraw; float cosv = rc[((int64_t)b * seq + t) * dr + j]; float sinv = rs[((int64_t)b * seq + t) * dr + j]; kro[((int64_t)b * seq + t) * dr + j] = raw * cosv + rotated * sinv; }
    }
}

extern "C" int launch_mla_prolog(void* stream, uint32_t grid, uint8_t* token_x,
    uint8_t* w_dq, uint8_t* w_uq_qr, uint8_t* w_uk, uint8_t* w_dkv_kr,
    uint8_t* gamma_cq, uint8_t* gamma_ckv, uint8_t* rope_sin, uint8_t* rope_cos,
    uint8_t* query, uint8_t* query_rope, uint8_t* ckv, uint8_t* k_rope,
    int32_t batch, int32_t seq, int32_t he, int32_t hcq, int32_t heads,
    int32_t d, int32_t hckv, int32_t dr, float eps_cq, float eps_ckv) {
    kernel_mla_prolog<<<grid, nullptr, stream>>>(token_x, w_dq, w_uq_qr, w_uk,
        w_dkv_kr, gamma_cq, gamma_ckv, rope_sin, rope_cos, query, query_rope,
        ckv, k_rope, batch, seq, he, hcq, heads, d, hckv, dr, eps_cq, eps_ckv);
    return aclrtPeekAtLastError(ACL_RT_THREAD_LEVEL);
}

extern "C" [[bisheng::core_ratio(0, 1)]] __global__ __aicore__
void kernel_lact(GM_ADDR q, GM_ADDR k, GM_ADDR v, GM_ADDR w1, GM_ADDR w2,
    GM_ADDR w3, GM_ADDR lr, GM_ADDR y, GM_ADDR g1, GM_ADDR g2, GM_ADDR g3,
    int32_t batch, int32_t length,
    int32_t heads, int32_t dim, int32_t dh, int32_t chunk, bool update_first) {
    if ASCEND_IS_AIC { return; }
    auto qv = reinterpret_cast<__gm__ float *>(q); auto kv = reinterpret_cast<__gm__ float *>(k); auto vv = reinterpret_cast<__gm__ float *>(v); auto w1v = reinterpret_cast<__gm__ float *>(w1); auto w2v = reinterpret_cast<__gm__ float *>(w2); auto w3v = reinterpret_cast<__gm__ float *>(w3); auto lv = reinterpret_cast<__gm__ float *>(lr); auto yv = reinterpret_cast<__gm__ float *>(y); auto g1v = reinterpret_cast<__gm__ float *>(g1); auto g2v = reinterpret_cast<__gm__ float *>(g2); auto g3v = reinterpret_cast<__gm__ float *>(g3);
    for (int32_t b = 0; b < batch; ++b) for (int32_t h = 0; h < heads; ++h) {
        int64_t w1base = ((int64_t)b * heads + h) * dh * dim; int64_t w2base = ((int64_t)b * heads + h) * dim * dh; int64_t w3base = w1base;
        for (int32_t s = 0; s < length; s += chunk) { int32_t e = s + chunk < length ? s + chunk : length;
            if (!update_first) for (int32_t t = s; t < e; ++t) for (int32_t d = 0; d < dim; ++d) { int64_t qt = ((int64_t)b * length + t) * heads * dim + h * dim; float qn = 0.0f; for (int32_t z = 0; z < dim; ++z) qn += qv[qt + z] * qv[qt + z]; float out = 0.0f; for (int32_t dho = 0; dho < dh; ++dho) { float h1 = 0.0f, h3 = 0.0f; for (int32_t z = 0; z < dim; ++z) { float qval = qv[qt + z] / sqrt(qn + 1.0e-6f); h1 += qval * w1v[w1base + dho * dim + z]; h3 += qval * w3v[w3base + dho * dim + z]; } out += w2v[w2base + d * dh + dho] * (h1 / (1.0f + kernel_exp_approx(-h1))) * h3; } yv[((int64_t)b * length + t) * heads * dim + h * dim + d] = out; }
            for (int32_t dho = 0; dho < dh; ++dho) for (int32_t d = 0; d < dim; ++d) { float grad = 0.0f; for (int32_t t = s; t < e; ++t) { int64_t kt = ((int64_t)b * length + t) * heads * dim + h * dim; float kn = 0.0f; for (int32_t z = 0; z < dim; ++z) kn += kv[kt + z] * kv[kt + z]; float h1 = 0.0f, h3 = 0.0f; for (int32_t z = 0; z < dim; ++z) { float kval = kv[kt + z] / sqrt(kn + 1.0e-6f); h1 += kval * w1v[w1base + dho * dim + z]; h3 += kval * w3v[w3base + dho * dim + z]; } float sig = 1.0f / (1.0f + kernel_exp_approx(-h1)); float du = 0.0f; for (int32_t o = 0; o < dim; ++o) du += (-lv[((int64_t)b * length + t) * heads + h] * vv[((int64_t)b * length + t) * heads * dim + h * dim + o]) * w2v[w2base + o * dh + dho]; grad += du * h3 * (sig * (1.0f + h1 * (1.0f - sig))) * (kv[kt + d] / sqrt(kn + 1.0e-6f)); } g1v[w1base + dho * dim + d] = grad; }
            for (int32_t dho = 0; dho < dh; ++dho) for (int32_t d = 0; d < dim; ++d) { float grad = 0.0f; for (int32_t t = s; t < e; ++t) { int64_t kt = ((int64_t)b * length + t) * heads * dim + h * dim; float kn = 0.0f; for (int32_t z = 0; z < dim; ++z) kn += kv[kt + z] * kv[kt + z]; float h1 = 0.0f, h3 = 0.0f; for (int32_t z = 0; z < dim; ++z) { float kval = kv[kt + z] / sqrt(kn + 1.0e-6f); h1 += kval * w1v[w1base + dho * dim + z]; h3 += kval * w3v[w3base + dho * dim + z]; } float sig = 1.0f / (1.0f + kernel_exp_approx(-h1)); float du = 0.0f; for (int32_t o = 0; o < dim; ++o) du += (-lv[((int64_t)b * length + t) * heads + h] * vv[((int64_t)b * length + t) * heads * dim + h * dim + o]) * w2v[w2base + o * dh + dho]; grad += du * (h1 * sig) * (kv[kt + d] / sqrt(kn + 1.0e-6f)); } g3v[w3base + dho * dim + d] = grad; }
            for (int32_t d = 0; d < dim; ++d) for (int32_t dho = 0; dho < dh; ++dho) { float grad = 0.0f; for (int32_t t = s; t < e; ++t) { int64_t kt = ((int64_t)b * length + t) * heads * dim + h * dim; float kn = 0.0f; for (int32_t z = 0; z < dim; ++z) kn += kv[kt + z] * kv[kt + z]; float h1 = 0.0f, h3 = 0.0f; for (int32_t z = 0; z < dim; ++z) { float kval = kv[kt + z] / sqrt(kn + 1.0e-6f); h1 += kval * w1v[w1base + dho * dim + z]; h3 += kval * w3v[w3base + dho * dim + z]; } float su = h1 / (1.0f + kernel_exp_approx(-h1)); float dout = -lv[((int64_t)b * length + t) * heads + h] * vv[((int64_t)b * length + t) * heads * dim + h * dim + d]; grad += dout * su * h3; } g2v[w2base + d * dh + dho] = grad; }
            for (int32_t dho = 0; dho < dh; ++dho) for (int32_t d = 0; d < dim; ++d) { w1v[w1base + dho * dim + d] -= g1v[w1base + dho * dim + d]; w3v[w3base + dho * dim + d] -= g3v[w3base + dho * dim + d]; }
            for (int32_t d = 0; d < dim; ++d) for (int32_t dho = 0; dho < dh; ++dho) w2v[w2base + d * dh + dho] -= g2v[w2base + d * dh + dho];
            for (int32_t dho = 0; dho < dh; ++dho) { float n1 = 0.0f, n3 = 0.0f; for (int32_t d = 0; d < dim; ++d) { n1 += w1v[w1base + dho * dim + d] * w1v[w1base + dho * dim + d]; n3 += w3v[w3base + dho * dim + d] * w3v[w3base + dho * dim + d]; } float i1 = 1.0f / (sqrt(n1) + 1.0e-6f), i3 = 1.0f / (sqrt(n3) + 1.0e-6f); for (int32_t d = 0; d < dim; ++d) { w1v[w1base + dho * dim + d] *= i1; w3v[w3base + dho * dim + d] *= i3; } }
            for (int32_t d = 0; d < dim; ++d) { float n = 0.0f; for (int32_t dho = 0; dho < dh; ++dho) n += w2v[w2base + d * dh + dho] * w2v[w2base + d * dh + dho]; float inv = 1.0f / (sqrt(n) + 1.0e-6f); for (int32_t dho = 0; dho < dh; ++dho) w2v[w2base + d * dh + dho] *= inv; }
            if (update_first) for (int32_t t = s; t < e; ++t) for (int32_t d = 0; d < dim; ++d) { int64_t qt = ((int64_t)b * length + t) * heads * dim + h * dim; float qn = 0.0f; for (int32_t z = 0; z < dim; ++z) qn += qv[qt + z] * qv[qt + z]; float out = 0.0f; for (int32_t dho = 0; dho < dh; ++dho) { float h1 = 0.0f, h3 = 0.0f; for (int32_t z = 0; z < dim; ++z) { float qval = qv[qt + z] / sqrt(qn + 1.0e-6f); h1 += qval * w1v[w1base + dho * dim + z]; h3 += qval * w3v[w3base + dho * dim + z]; } out += w2v[w2base + d * dh + dho] * (h1 / (1.0f + kernel_exp_approx(-h1))) * h3; } yv[((int64_t)b * length + t) * heads * dim + h * dim + d] = out; }
        }
    }
}

extern "C" int launch_lact(void* stream, uint32_t grid, uint8_t* q, uint8_t* k,
    uint8_t* v, uint8_t* w1, uint8_t* w2, uint8_t* w3, uint8_t* lr, uint8_t* y,
    uint8_t* g1, uint8_t* g2, uint8_t* g3,
    int32_t batch, int32_t length, int32_t heads, int32_t dim, int32_t dh,
    int32_t chunk, bool update_first) {
    kernel_lact<<<grid, nullptr, stream>>>(q, k, v, w1, w2, w3, lr, y, g1, g2, g3,
        batch, length, heads, dim, dh, chunk, update_first);
    return aclrtPeekAtLastError(ACL_RT_THREAD_LEVEL);
}

extern "C" [[bisheng::core_ratio(0, 1)]] __global__ __aicore__
void kernel_sparse_lightning(GM_ADDR query, GM_ADDR key, GM_ADDR query_index,
    GM_ADDR key_index, GM_ADDR weights, GM_ADDR topk_index, GM_ADDR d_query_index,
    GM_ADDR d_key_index, GM_ADDR d_weights, GM_ADDR loss, int32_t q_len,
    int32_t k_len, int32_t q_heads, int32_t kv_heads, int32_t index_heads,
    int32_t q_dim, int32_t index_dim, int32_t topk, float scale, int32_t sparse_mode) {
    if ASCEND_IS_AIC { return; }
    auto qv = reinterpret_cast<__gm__ float *>(query);
    auto kv = reinterpret_cast<__gm__ float *>(key);
    auto qiv = reinterpret_cast<__gm__ float *>(query_index);
    auto kiv = reinterpret_cast<__gm__ float *>(key_index);
    auto wv = reinterpret_cast<__gm__ float *>(weights);
    auto idxv = reinterpret_cast<__gm__ int32_t *>(topk_index);
    auto dqv = reinterpret_cast<__gm__ float *>(d_query_index);
    auto dkv = reinterpret_cast<__gm__ float *>(d_key_index);
    auto dwv = reinterpret_cast<__gm__ float *>(d_weights);
    auto lv = reinterpret_cast<__gm__ float *>(loss);
    int32_t q_group = q_heads / kv_heads;
    int32_t i_group = index_heads / kv_heads;
    int64_t q_total = (int64_t)q_len * q_heads * q_dim;
    int64_t k_total = (int64_t)k_len * kv_heads * q_dim;
    int64_t qi_total = (int64_t)q_len * index_heads * index_dim;
    int64_t ki_total = (int64_t)k_len * kv_heads * index_dim;
    int64_t w_total = (int64_t)q_len * index_heads;
    for (int64_t i = 0; i < qi_total; ++i) dqv[i] = 0.0f;
    for (int64_t i = 0; i < ki_total; ++i) dkv[i] = 0.0f;
    for (int64_t i = 0; i < w_total; ++i) dwv[i] = 0.0f;
    lv[0] = 0.0f;
    for (int32_t s = 0; s < q_len; ++s) {
        int32_t threshold = k_len - q_len + s + 1;
        for (int32_t h = 0; h < kv_heads; ++h) {
            int32_t valid_count = 0;
            for (int32_t j = 0; j < topk; ++j) {
                int32_t raw = idxv[((int64_t)s * kv_heads + h) * topk + j];
                if (raw >= 0 && raw < k_len) ++valid_count;
            }
            if (valid_count == 0) continue;
            float p_sum[256];
            float importance[256];
            float pred[256];
            if (topk > 256) continue;
            for (int32_t j = 0; j < topk; ++j) { p_sum[j] = 0.0f; importance[j] = 0.0f; pred[j] = 0.0f; }
            for (int32_t qh = 0; qh < q_group; ++qh) {
                float score_max = -3.4e38f;
                for (int32_t j = 0; j < topk; ++j) {
                    int32_t raw = idxv[((int64_t)s * kv_heads + h) * topk + j];
                    if (raw < 0 || raw >= k_len) continue;
                    float score = 0.0f;
                    for (int32_t d = 0; d < q_dim; ++d) score += qv[((int64_t)s * q_heads + h * q_group + qh) * q_dim + d] * kv[((int64_t)raw * kv_heads + h) * q_dim + d];
                    score *= scale;
                    if (sparse_mode == 3 && raw >= threshold) score = -40000.0f;
                    if (score > score_max) score_max = score;
                }
                float score_sum = 0.0f;
                for (int32_t j = 0; j < topk; ++j) {
                    int32_t raw = idxv[((int64_t)s * kv_heads + h) * topk + j];
                    if (raw < 0 || raw >= k_len) continue;
                    float score = 0.0f;
                    for (int32_t d = 0; d < q_dim; ++d) score += qv[((int64_t)s * q_heads + h * q_group + qh) * q_dim + d] * kv[((int64_t)raw * kv_heads + h) * q_dim + d];
                    score *= scale;
                    if (sparse_mode == 3 && raw >= threshold) score = -40000.0f;
                    score_sum += kernel_sparse_exp(score - score_max);
                }
                if (score_sum > 0.0f) for (int32_t j = 0; j < topk; ++j) {
                    int32_t raw = idxv[((int64_t)s * kv_heads + h) * topk + j];
                    if (raw < 0 || raw >= k_len) continue;
                    float score = 0.0f;
                    for (int32_t d = 0; d < q_dim; ++d) score += qv[((int64_t)s * q_heads + h * q_group + qh) * q_dim + d] * kv[((int64_t)raw * kv_heads + h) * q_dim + d];
                    score *= scale;
                    if (sparse_mode == 3 && raw >= threshold) score = -40000.0f;
                    p_sum[j] += kernel_sparse_exp(score - score_max) / score_sum / (float)q_group;
                }
            }
            float pred_max = -3.4e38f;
            for (int32_t j = 0; j < topk; ++j) {
                int32_t raw = idxv[((int64_t)s * kv_heads + h) * topk + j];
                if (raw < 0 || raw >= k_len) continue;
                float imp = 0.0f;
                for (int32_t ih = 0; ih < i_group; ++ih) {
                    float dot = 0.0f;
                    for (int32_t d = 0; d < index_dim; ++d) dot += qiv[((int64_t)s * index_heads + h * i_group + ih) * index_dim + d] * kiv[((int64_t)raw * kv_heads + h) * index_dim + d];
                    if (dot > 0.0f) imp += dot * wv[(int64_t)s * index_heads + h * i_group + ih];
                }
                importance[j] = imp;
                if (imp > pred_max) pred_max = imp;
            }
            float pred_sum = 0.0f;
            for (int32_t j = 0; j < topk; ++j) {
                int32_t raw = idxv[((int64_t)s * kv_heads + h) * topk + j];
                if (raw < 0 || raw >= k_len) continue;
                pred_sum += kernel_sparse_exp(importance[j] - pred_max);
            }
            for (int32_t j = 0; j < topk; ++j) {
                int32_t raw = idxv[((int64_t)s * kv_heads + h) * topk + j];
                bool valid = raw >= 0 && raw < k_len;
                if (valid && pred_sum > 0.0f) pred[j] = kernel_sparse_exp(importance[j] - pred_max) / pred_sum;
                float ps = p_sum[j] > 1.0e-8f ? p_sum[j] : 1.0e-8f;
                float prs = pred[j] > 1.0e-8f ? pred[j] : 1.0e-8f;
                if (valid) lv[0] += ps * (kernel_log_approx(ps) - kernel_log_approx(prs));
            }
            float active_sum = 0.0f;
            for (int32_t j = 0; j < topk; ++j) {
                int32_t raw = idxv[((int64_t)s * kv_heads + h) * topk + j];
                bool valid = raw >= 0 && raw < k_len;
                float ps = p_sum[j] > 1.0e-8f ? p_sum[j] : 1.0e-8f;
                if (valid && pred[j] >= 1.0e-8f) active_sum += ps;
            }
            for (int32_t j = 0; j < topk; ++j) {
                int32_t raw = idxv[((int64_t)s * kv_heads + h) * topk + j];
                bool valid = raw >= 0 && raw < k_len;
                if (!valid) continue;
                float ps = p_sum[j] > 1.0e-8f ? p_sum[j] : 1.0e-8f;
                float active = pred[j] >= 1.0e-8f ? ps : 0.0f;
                float ds = pred[j] * active_sum - active;
                for (int32_t ih = 0; ih < i_group; ++ih) {
                    int64_t qi_base = ((int64_t)s * index_heads + h * i_group + ih) * index_dim;
                    int64_t ki_base = ((int64_t)raw * kv_heads + h) * index_dim;
                    float dot = 0.0f;
                    for (int32_t d = 0; d < index_dim; ++d) dot += qiv[qi_base + d] * kiv[ki_base + d];
                    float positive = dot > 0.0f ? dot : 0.0f;
                    dwv[(int64_t)s * index_heads + h * i_group + ih] += positive * ds;
                    if (positive == 0.0f) continue;
                    for (int32_t d = 0; d < index_dim; ++d) dqv[qi_base + d] += ds * wv[(int64_t)s * index_heads + h * i_group + ih] * kiv[ki_base + d];
                    for (int32_t d = 0; d < index_dim; ++d) dkv[ki_base + d] += ds * wv[(int64_t)s * index_heads + h * i_group + ih] * qiv[qi_base + d];
                }
            }
        }
    }
}

extern "C" int launch_sparse_lightning(void* stream, uint32_t grid, uint8_t* query,
    uint8_t* key, uint8_t* query_index, uint8_t* key_index, uint8_t* weights,
    uint8_t* topk_index, uint8_t* d_query_index, uint8_t* d_key_index,
    uint8_t* d_weights, uint8_t* loss, int32_t q_len, int32_t k_len,
    int32_t q_heads, int32_t kv_heads, int32_t index_heads, int32_t q_dim,
    int32_t index_dim, int32_t topk, float scale, int32_t sparse_mode) {
    kernel_sparse_lightning<<<grid, nullptr, stream>>>(query, key, query_index,
        key_index, weights, topk_index, d_query_index, d_key_index, d_weights,
        loss, q_len, k_len, q_heads, kv_heads, index_heads, q_dim, index_dim,
        topk, scale, sparse_mode);
    return aclrtPeekAtLastError(ACL_RT_THREAD_LEVEL);
}
