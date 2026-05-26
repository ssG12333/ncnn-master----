// ============================================================================
// NCNN INT8 反量化层 - Dequantize
// ============================================================================
//
// 功能：将 INT32 整型数据反量化为 FP32 浮点数据
//
// 反量化公式：
//   float32_value = int32_value * scale + bias
//
// 为什么输入是 INT32 而不是 INT8？
//   因为卷积/全连接层的 INT8 计算结果通常累加为 INT32
//   需要先将 INT32 结果反量化回 FP32
//
// 数据流向：
//   INT32 数据 ───► 乘以 scale ───► 加上 bias ──► FP32 数据
//
// Bias 的作用：
//   在量化计算中，由于量化误差，需要加上 bias 来校准结果
//   bias 可以为 0（不校准）或 per-channel 校准值
//
// Scale 策略：
//   1. Per-tensor 反量化：整个 tensor 共用一个 scale
//   2. Per-channel 反量化：每个 channel 有独立的 scale + bias
// ============================================================================

// Copyright 2018 Tencent
// SPDX-License-Identifier: BSD-3-Clause

#include "dequantize.h"

namespace ncnn {

Dequantize::Dequantize()
{
    one_blob_only = true;   // 只有一个输入 blob
    support_inplace = false; // 不支持原地计算（输入输出数据格式不同）
}

int Dequantize::load_param(const ParamDict& pd)
{
    // 参数0：反量化 scale 的数量（1 = per-tensor, >1 = per-channel）
    scale_data_size = pd.get(0, 1);
    // 参数1：bias 的数量（0 = 无 bias, >0 = 使用 bias 校准）
    bias_data_size = pd.get(1, 0);

    return 0;
}

int Dequantize::load_model(const ModelBin& mb)
{
    // 加载反量化 scale 参数
    scale_data = mb.load(scale_data_size, 1);
    if (scale_data.empty())
        return -100;

    // 如果有 bias，加载 bias 参数
    if (bias_data_size)
    {
        bias_data = mb.load(bias_data_size, 1);
        if (bias_data.empty())
            return -100;
    }

    return 0;
}

// ============================================================================
// dequantize - 批量反量化函数
// ============================================================================
// 对连续内存块进行逐元素反量化
// ============================================================================
static void dequantize(const int* intptr, float* ptr, float scale, float bias, int size)
{
    for (int i = 0; i < size; i++)
    {
        *ptr = *intptr * scale + bias;
        intptr++;
        ptr++;
    }
}

int Dequantize::forward(const Mat& bottom_blob, Mat& top_blob, const Option& opt) const
{
    const int dims = bottom_blob.dims;
    const int w = bottom_blob.w;
    const int h = bottom_blob.h;
    const int channels = bottom_blob.c;

    // 输出张量与输入相同形状，但数据类型为 FP32
    top_blob.create_like(bottom_blob, opt.blob_allocator);
    if (top_blob.empty())
        return -100;

    // ========================================================================
    // 处理 1D 张量
    // ========================================================================
    if (dims == 1)
    {
        const int* intptr = bottom_blob;
        float* ptr = top_blob;

        const float scale = scale_data[0];
        const float bias = bias_data_size == 0 ? 0.f : bias_data[0];

        dequantize(intptr, ptr, scale, bias, w);
    }

    // ========================================================================
    // 处理 2D 张量
    // ========================================================================
    if (dims == 2)
    {
        // 按行并行处理
        #pragma omp parallel for num_threads(opt.num_threads)
        for (int i = 0; i < h; i++)
        {
            const int* intptr = bottom_blob.row<const int>(i);
            float* ptr = top_blob.row(i);

            // 选择 scale 和 bias
            const float scale = scale_data_size == 1 ? scale_data[0] : scale_data[i];
            const float bias = bias_data_size == 0 ? 0.f : bias_data_size == 1 ? bias_data[0] : bias_data[i];

            dequantize(intptr, ptr, scale, bias, w);
        }
    }

    // ========================================================================
    // 处理 3D 张量（最常见的卷积输出格式）
    // ========================================================================
    if (dims == 3)
    {
        // 按 channel 并行处理
        #pragma omp parallel for num_threads(opt.num_threads)
        for (int q = 0; q < channels; q++)
        {
            const int* intptr = bottom_blob.channel(q);
            float* ptr = top_blob.channel(q);

            // 选择 scale 和 bias
            // bias 有三种情况：
            //   - bias_data_size == 0: 无 bias
            //   - bias_data_size == 1: 全局共用 bias
            //   - bias_data_size == channels: 每通道独立 bias
            const float scale = scale_data_size == 1 ? scale_data[0] : scale_data[q];
            const float bias = bias_data_size == 0 ? 0.f : bias_data_size == 1 ? bias_data[0] : bias_data[q];

            dequantize(intptr, ptr, scale, bias, w * h);
        }
    }

    return 0;
}

} // namespace ncnn
