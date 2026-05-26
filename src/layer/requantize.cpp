// ============================================================================
// NCNN INT8 重新量化层 - Requantize
// ============================================================================
//
// 功能：将 INT32 数据先反量化为 FP32，再量化为新的 INT8 数据
//
// 为什么需要 Requantize？
//   在 INT8 推理中，连续的卷积层之间需要传递 INT8 数据。
//   前一层的输出是 INT32（累加结果），需要：
//     1. 先反量化到 FP32（dequantize）
//     2. 可能加上激活函数（ReLU, Clip 等）
//     3. 再量化到新的 INT8（quantize）
//   为了性能，将这三步融合为一个 Requantize 操作
//
// Requantize 公式：
//   float_temp = int32_value * scale_in + bias
//   float_activated = activation(float_temp)    // 可选激活函数
//   int8_value = round(float_activated * scale_out)
//
// 数据流向：
//   INT32 ──► dequantize ──► FP32 ──► activation ──► quantize ──► INT8
//
// 支持的激活函数：
//   - activation_type = 0: 无激活函数
//   - activation_type = 1: ReLU (max(0, x))
//   - activation_type = 2: Leaky ReLU (x > 0 ? x : slope * x)
//   - activation_type = 3: Clip (min(max(x, min), max))
// ============================================================================

// Copyright 2019 BUG1989
// Copyright 2021 Tencent
// SPDX-License-Identifier: BSD-3-Clause

#include "requantize.h"
#include "fused_activation.h"

namespace ncnn {

// ============================================================================
// float2int8 - 单值量化函数
// ============================================================================
static inline signed char float2int8(float v)
{
    int int32 = static_cast<int>(round(v));
    if (int32 > 127) return 127;
    if (int32 < -127) return -127;
    return (signed char)int32;
}

Requantize::Requantize()
{
    one_blob_only = true;   // 只有一个输入 blob
    support_inplace = false; // 不支持原地计算（输入输出数据格式不同）
}

int Requantize::load_param(const ParamDict& pd)
{
    // 参数0：输入 scale 的数量（用于反量化 INT32 → FP32）
    scale_in_data_size = pd.get(0, 1);
    // 参数1：输出 scale 的数量（用于量化 FP32 → INT8）
    scale_out_data_size = pd.get(1, 1);
    // 参数2：bias 的数量
    bias_data_size = pd.get(2, 0);
    // 参数3：激活函数类型
    //   0 = None, 1 = ReLU, 2 = LeakyReLU, 3 = Clip
    activation_type = pd.get(3, 0);
    // 参数4：激活函数参数（如 LeakyReLU 的 slope, Clip 的 min/max）
    activation_params = pd.get(4, Mat());

    return 0;
}

int Requantize::load_model(const ModelBin& mb)
{
    // 加载输入 scale（反量化用）
    scale_in_data = mb.load(scale_in_data_size, 1);
    if (scale_in_data.empty())
        return -100;

    // 加载输出 scale（量化用）
    scale_out_data = mb.load(scale_out_data_size, 1);
    if (scale_out_data.empty())
        return -100;

    // 加载 bias
    if (bias_data_size)
    {
        bias_data = mb.load(bias_data_size, 1);
        if (bias_data.empty())
            return -100;
    }

    return 0;
}

// ============================================================================
// requantize - 批量重新量化函数
// ============================================================================
// 执行完整的 Requantize 流程：
//   1. 反量化：v = int32 * scale_in + bias
//   2. 激活：v = activation(v)
//   3. 量化：output = round(v * scale_out)
// ============================================================================
static void requantize(const int* intptr, signed char* ptr, float scale_in, float bias, float scale_out, int activation_type, const Mat& activation_params, int size)
{
    for (int i = 0; i < size; i++)
    {
        // 步骤1：反量化
        float v = *intptr * scale_in + bias;
        // 步骤2：应用激活函数
        v = activation_ss(v, activation_type, activation_params);
        // 步骤3：量化
        *ptr = float2int8(v * scale_out);
        intptr++;
        ptr++;
    }
}

int Requantize::forward(const Mat& bottom_blob, Mat& top_blob, const Option& opt) const
{
    const int dims = bottom_blob.dims;
    const int w = bottom_blob.w;
    const int h = bottom_blob.h;
    const int channels = bottom_blob.c;

    // ========================================================================
    // 处理 1D 张量
    // ========================================================================
    if (dims == 1)
    {
        top_blob.create(w, (size_t)1u, opt.blob_allocator);
        if (top_blob.empty())
            return -100;

        const int* intptr = bottom_blob;
        signed char* ptr = top_blob;

        const float scale_in = scale_in_data[0];
        const float bias = bias_data_size == 0 ? 0.f : bias_data[0];
        const float scale_out = scale_out_data[0];

        requantize(intptr, ptr, scale_in, bias, scale_out, activation_type, activation_params, w);
    }

    // ========================================================================
    // 处理 2D 张量
    // ========================================================================
    if (dims == 2)
    {
        top_blob.create(w, h, (size_t)1u, opt.blob_allocator);
        if (top_blob.empty())
            return -100;

        // 按行并行处理
        #pragma omp parallel for num_threads(opt.num_threads)
        for (int i = 0; i < h; i++)
        {
            const int* intptr = bottom_blob.row<const int>(i);
            signed char* ptr = top_blob.row<signed char>(i);

            // 选择各通道的 scale 和 bias
            const float scale_in = scale_in_data_size == 1 ? scale_in_data[0] : scale_in_data[i];
            const float bias = bias_data_size == 0 ? 0.f : bias_data_size == 1 ? bias_data[0] : bias_data[i];
            const float scale_out = scale_out_data_size == 1 ? scale_out_data[0] : scale_out_data[i];

            requantize(intptr, ptr, scale_in, bias, scale_out, activation_type, activation_params, w);
        }
    }

    // ========================================================================
    // 处理 3D 张量（最常见的卷积输出格式）
    // ========================================================================
    if (dims == 3)
    {
        top_blob.create(w, h, channels, (size_t)1u, opt.blob_allocator);
        if (top_blob.empty())
            return -100;

        // 按 channel 并行处理
        #pragma omp parallel for num_threads(opt.num_threads)
        for (int q = 0; q < channels; q++)
        {
            const int* intptr = bottom_blob.channel(q);
            signed char* ptr = top_blob.channel(q);

            // 选择各通道的 scale 和 bias
            const float scale_in = scale_in_data_size == 1 ? scale_in_data[0] : scale_in_data[q];
            const float bias = bias_data_size == 0 ? 0.f : bias_data_size == 1 ? bias_data[0] : bias_data[q];
            const float scale_out = scale_out_data_size == 1 ? scale_out_data[0] : scale_out_data[q];

            requantize(intptr, ptr, scale_in, bias, scale_out, activation_type, activation_params, w * h);
        }
    }

    return 0;
}

} // namespace ncnn
