// ============================================================================
// NCNN INT8 量化层 - Quantize
// ============================================================================
//
// 功能：将 FP32 浮点数据量化为 INT8 整型数据
//
// 量化公式：
//   int8_value = round(float32_value * scale)
//   其中 scale = 127 / max(abs(data))
//
// 数据流向：
//   FP32 数据 ───► 乘以 scale ───► round() 取整 ───► 截断到 [-127, 127] ──► INT8 数据
//
// Scale 策略：
//   1. Per-tensor 量化：整个 tensor 共用一个 scale（scale_data_size == 1）
//   2. Per-channel 量化：每个 channel 有独立的 scale（scale_data_size == channels）
//
// 支持的数据维度：
//   - dims=1: 一维向量（仅支持 per-tensor）
//   - dims=2: 二维矩阵（支持 per-row 量化）
//   - dims=3: 三维张量（支持 per-channel 量化）
// ============================================================================

// Copyright 2018 Tencent
// SPDX-License-Identifier: BSD-3-Clause

#include "quantize.h"

namespace ncnn {

Quantize::Quantize()
{
    one_blob_only = true;   // 只有一个输入 blob
    support_inplace = false; // 不支持原地计算（输入输出数据格式不同）
}

int Quantize::load_param(const ParamDict& pd)
{
    // 参数0：量化 scale 的数量
    // - 1 表示 per-tensor 量化
    // - >1 表示 per-channel 量化
    scale_data_size = pd.get(0, 1);

    return 0;
}

int Quantize::load_model(const ModelBin& mb)
{
    // 从模型文件加载量化 scale 参数
    scale_data = mb.load(scale_data_size, 1);
    if (scale_data.empty())
        return -100;

    return 0;
}

// ============================================================================
// float2int8 - 单值量化函数
// ============================================================================
// 将单个浮点数转换为 INT8（范围 -127 到 127）
//
// 步骤：
//   1. 乘以 scale（scale 已经包含了 127/max_abs 的转换）
//   2. round() 四舍五入到最接近的整数
//   3. 截断到 [-127, 127] 范围
//
// 为什么是 127 而不是 128？
//   INT8 范围是 [-128, 127]，但 127 是对称的最大正值
//   使用对称范围可以避免一些边缘情况
// ============================================================================
static inline signed char float2int8(float v)
{
    int int32 = static_cast<int>(round(v));
    if (int32 > 127) return 127;
    if (int32 < -127) return -127;
    return (signed char)int32;
}

// ============================================================================
// quantize - 批量量化函数（无 SIMD 优化的基础版本）
// ============================================================================
// 对连续内存块进行逐元素量化
// ============================================================================
static void quantize(const float* ptr, signed char* s8ptr, float scale, int size)
{
    for (int i = 0; i < size; i++)
    {
        *s8ptr = float2int8(*ptr * scale);
        ptr++;
        s8ptr++;
    }
}

int Quantize::forward(const Mat& bottom_blob, Mat& top_blob, const Option& opt) const
{
    const int dims = bottom_blob.dims;
    const int w = bottom_blob.w;
    const int h = bottom_blob.h;
    const int channels = bottom_blob.c;

    // ========================================================================
    // 处理 1D 张量
    // ========================================================================
    // 示例：[128] 的向量 → 使用单个 scale 量化
    if (dims == 1)
    {
        top_blob.create(w, (size_t)1u, opt.blob_allocator);
        if (top_blob.empty())
            return -100;

        // 1D 数据仅支持 per-tensor 量化
        const float* ptr = bottom_blob;
        signed char* s8ptr = top_blob;

        const float scale = scale_data[0];

        quantize(ptr, s8ptr, scale, w);
    }

    // ========================================================================
    // 处理 2D 张量
    // ========================================================================
    // 示例：[256, 64] 的矩阵
    //   - scale_data_size == 1: 整个矩阵共用一个 scale
    //   - scale_data_size == h: 每行使用独立的 scale
    if (dims == 2)
    {
        top_blob.create(w, h, (size_t)1u, opt.blob_allocator);
        if (top_blob.empty())
            return -100;

        // 按行并行处理
        #pragma omp parallel for num_threads(opt.num_threads)
        for (int i = 0; i < h; i++)
        {
            const float* ptr = bottom_blob.row(i);
            signed char* s8ptr = top_blob.row<signed char>(i);

            // 选择 scale：per-tensor 用第一个，per-row 用对应行的
            const float scale = scale_data_size == 1 ? scale_data[0] : scale_data[i];

            quantize(ptr, s8ptr, scale, w);
        }
    }

    // ========================================================================
    // 处理 3D 张量（最常见的卷积特征图格式）
    // ========================================================================
    // 示例：[64, 64, 32] (w=64, h=64, c=32)
    //   - scale_data_size == 1: 整个张量共用一个 scale
    //   - scale_data_size == c: 每个 channel 使用独立的 scale（per-channel 量化）
    if (dims == 3)
    {
        top_blob.create(w, h, channels, (size_t)1u, opt.blob_allocator);
        if (top_blob.empty())
            return -100;

        // 按 channel 并行处理
        #pragma omp parallel for num_threads(opt.num_threads)
        for (int q = 0; q < channels; q++)
        {
            const float* ptr = bottom_blob.channel(q);
            signed char* s8ptr = top_blob.channel(q);

            // 选择 scale：per-tensor 用第一个，per-channel 用对应通道的
            const float scale = scale_data_size == 1 ? scale_data[0] : scale_data[q];

            quantize(ptr, s8ptr, scale, w * h);
        }
    }

    return 0;
}

} // namespace ncnn
