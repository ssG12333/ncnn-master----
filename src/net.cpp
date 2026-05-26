// ============================================================================
// NCNN 推理核心实现 - net.cpp
// ============================================================================
// 本文件实现了NCNN推理引擎的核心逻辑，包含以下主要流程：
//
// 完整推理流程概览：
// 
// 1. 模型加载阶段
//    ├── load_param()    - 解析网络结构（层类型、连接关系、参数）
//    └── load_model()    - 加载权重数据
//
// 2. 推理执行阶段
//    ├── create_extractor() - 创建推理执行器
//    ├── input()         - 设置输入数据
//    └── extract()       - 执行推理并获取输出
//
// 3. 前向传播内部流程（深度优先）
//    ├── forward_layer() - 递归执行每一层
//    │   ├── 检查输入blob是否已计算
//    │   │   └── 若未计算，递归调用forward_layer()
//    │   └── do_forward_layer() - 调用层的forward()方法
//    │       ├── convert_layout() - 转换数据布局（FP16/INT8打包）
//    │       └── layer->forward() - 执行实际计算
//    └── lightmode内存优化 - 计算完成后释放不再使用的blob
//
// 4. 平台优化
//    ├── CPU优化: ARM NEON / x86 SSE/AVX / RISC-V V
//    └── GPU优化: Vulkan计算
//
// Copyright 2017 Tencent
// SPDX-License-Identifier: BSD-3-Clause
// ============================================================================

#include "net.h"

#include "cpu.h"
#include "datareader.h"
#include "layer_type.h"
#include "modelbin.h"
#include "paramdict.h"

#include <stdarg.h>
#include <stdint.h>
#include <string.h>

#if NCNN_BENCHMARK
#include "benchmark.h"
#endif // NCNN_BENCHMARK

#if NCNN_VULKAN
#include "command.h"
#include "pipelinecache.h"
#endif // NCNN_VULKAN

namespace ncnn {

// ============================================================================
// NetPrivate类 - Net的内部实现
// ============================================================================
// 采用Pimpl设计模式，将实现细节与接口分离
// 主要职责：
//   - 管理网络结构（layers和blobs）
//   - 执行前向传播计算
//   - 管理内存分配器
//   - 处理Vulkan GPU计算（可选）
// ============================================================================
class NetPrivate
{
public:
    NetPrivate(Option& _opt);

    Option& opt;

    friend class Extractor;
    
    // -------------------------------------------------------------------------
    // 前向传播核心函数（CPU版本）
    // -------------------------------------------------------------------------
    // 功能：递归执行指定层及其所有依赖层的前向计算
    // 参数：
    //   layer_index - 要执行的层的索引
    //   blob_mats   - 所有blob的数据矩阵（输入输出都存储在这里）
    //   opt         - 推理配置选项
    // 执行流程：
    //   1. 检查是否为Input层（Input层不需要计算）
    //   2. 遍历当前层的所有输入blob
    //      - 如果输入blob还未计算，递归调用forward_layer计算其生产者层
    //   3. 调用do_forward_layer执行当前层的计算
    //   4. (可选) 基准测试计时
    // -------------------------------------------------------------------------
    int forward_layer(int layer_index, std::vector<Mat>& blob_mats, const Option& opt) const;

#if NCNN_VULKAN
    // -------------------------------------------------------------------------
    // 前向传播核心函数（Vulkan GPU版本）
    // -------------------------------------------------------------------------
    // 与CPU版本类似，但增加了GPU-CPU数据传输处理
    // 参数：
    //   blob_mats     - CPU内存中的数据
    //   blob_mats_gpu - GPU内存中的数据
    //   cmd           - Vulkan命令缓冲区，用于记录GPU命令
    // -------------------------------------------------------------------------
    int forward_layer(int layer_index, std::vector<Mat>& blob_mats, std::vector<VkMat>& blob_mats_gpu, VkCompute& cmd, const Option& opt) const;
#endif // NCNN_VULKAN

    // -------------------------------------------------------------------------
    // 数据布局转换函数（CPU版本）
    // -------------------------------------------------------------------------
    // 功能：根据硬件特性和层的需求，转换数据的存储格式
    // 转换类型：
    //   - FP32 <-> FP16/BF16 精度转换
    //   - 数据打包（packing）：将多个元素打包到SIMD寄存器宽度
    //     例如：AVX-512打包16个float，NEON打包8个float16
    // -------------------------------------------------------------------------
    int convert_layout(Mat& bottom_blob, const Layer* layer, const Option& opt) const;

#if NCNN_VULKAN
    // Vulkan版本的布局转换
    int convert_layout(VkMat& bottom_blob, const Layer* layer, VkCompute& cmd, const Option& opt) const;
#endif // NCNN_VULKAN

    // -------------------------------------------------------------------------
    // 单层前向执行函数（CPU版本）
    // -------------------------------------------------------------------------
    // 功能：执行单个层的forward计算
    // 执行流程：
    //   1. 获取输入blob
    //   2. (lightmode) 如果需要inplace计算且数据被共享，则深拷贝
    //   3. 调用convert_layout转换数据格式
    //   4. 调用layer->forward()或layer->forward_inplace()执行计算
    //   5. 存储输出blob
    //   6. (lightmode) 释放输入blob的内存
    // -------------------------------------------------------------------------
    int do_forward_layer(const Layer* layer, std::vector<Mat>& blob_mats, const Option& opt) const;

#if NCNN_VULKAN
    // Vulkan版本的单层前向执行
    int do_forward_layer(const Layer* layer, std::vector<VkMat>& blob_mats_gpu, VkCompute& cmd, const Option& opt) const;
#endif // NCNN_VULKAN

    // -------------------------------------------------------------------------
    // 更新输入输出索引
    // -------------------------------------------------------------------------
    // 功能：在网络加载完成后，识别哪些blob是网络输入，哪些是网络输出
    // 识别规则：
    //   - 输入blob：由Input层产生的blob
    //   - 输出blob：没有消费者的blob（即没有层使用该blob作为输入）
    // -------------------------------------------------------------------------
    void update_input_output_indexes();
#if NCNN_STRING
    void update_input_output_names();
#endif // NCNN_STRING

    // 网络数据结构
    std::vector<Blob> blobs;      // 所有数据blob的数组
    std::vector<Layer*> layers;   // 所有层的指针数组

    // 网络输入输出信息
    std::vector<int> input_blob_indexes;     // 输入blob的索引
    std::vector<int> output_blob_indexes;    // 输出blob的索引
#if NCNN_STRING
    std::vector<const char*> input_blob_names;   // 输入blob的名称
    std::vector<const char*> output_blob_names;  // 输出blob的名称
#endif // NCNN_STRING

    // 自定义层注册表
    std::vector<custom_layer_registry_entry> custom_layer_registry;
    std::vector<overwrite_builtin_layer_registry_entry> overwrite_builtin_layer_registry;

    // 内存分配器
    PoolAllocator* local_blob_allocator;       // Blob内存池分配器
    PoolAllocator* local_workspace_allocator;  // 工作空间内存池分配器

#if defined _WIN32 || __ANDROID__ || defined __OHOS__ || defined __linux__ || __APPLE__
    MappedFile mapped_model_file;  // 内存映射模型文件（用于快速加载）
#endif

#if NCNN_VULKAN
    const VulkanDevice* vkdev;           // Vulkan设备
    VkAllocator* weight_vkallocator;     // GPU权重内存分配器
    VkAllocator* weight_staging_vkallocator;  // GPU暂存内存分配器
    PipelineCache* pipeline_cache;       // 着色器管线缓存
#endif // NCNN_VULKAN
};

NetPrivate::NetPrivate(Option& _opt)
    : opt(_opt)
{
    local_blob_allocator = 0;
    local_workspace_allocator = 0;

#if NCNN_VULKAN
    vkdev = 0;
    weight_vkallocator = 0;
    weight_staging_vkallocator = 0;
    pipeline_cache = 0;
#endif // NCNN_VULKAN
}

// ============================================================================
// get_masked_option - 获取层特定的选项配置
// ============================================================================
// 功能：根据层的featmask，动态调整推理选项
// featmask是一个位掩码，用于控制特定层是否启用某些优化特性
// 位定义：
//   bit 0: 禁用FP16算术运算
//   bit 1: 禁用FP16打包/存储
//   bit 2: 禁用BF16打包/存储
//   bit 3: 禁用INT8打包/存储/算术
//   bit 4: 禁用Vulkan计算/张量存储
//   bit 5: 禁用SGEMM卷积
//   bit 6: 禁用Winograd卷积
//   bit 7: 强制单线程
// ============================================================================
static Option get_masked_option(const Option& opt, int featmask)
{
    Option opt1 = opt;
    opt1.use_fp16_arithmetic = opt1.use_fp16_arithmetic && !(featmask & (1 << 0));
    opt1.use_fp16_packed = opt1.use_fp16_packed && !(featmask & (1 << 1));
    opt1.use_fp16_storage = opt1.use_fp16_storage && !(featmask & (1 << 1));
    opt1.use_bf16_packed = opt1.use_bf16_packed && !(featmask & (1 << 2));
    opt1.use_bf16_storage = opt1.use_bf16_storage && !(featmask & (1 << 2));
    opt1.use_int8_packed = opt1.use_int8_packed && !(featmask & (1 << 3));
    opt1.use_int8_storage = opt1.use_int8_storage && !(featmask & (1 << 3));
    opt1.use_int8_arithmetic = opt1.use_int8_arithmetic && !(featmask & (1 << 3));
    opt1.use_vulkan_compute = opt1.use_vulkan_compute && !(featmask & (1 << 4));
    opt1.use_tensor_storage = opt1.use_tensor_storage && !(featmask & (1 << 4));
    opt1.use_sgemm_convolution = opt1.use_sgemm_convolution && !(featmask & (1 << 5));
    opt1.use_winograd_convolution = opt1.use_winograd_convolution && !(featmask & (1 << 6));

    if (featmask & (1 << 7))
        opt1.num_threads = 1;

    return opt1;
}

// ============================================================================
// forward_layer - 前向传播核心函数（CPU版本）
// ============================================================================
// 这是NCNN推理引擎的核心，采用深度优先递归策略执行网络计算
//
// 执行流程示例（以简单的 Conv -> ReLU -> Pool 网络为例）：
//
//   extract("pool_output") 被调用
//       └── forward_layer(Pool层)
//           ├── 检查输入blob "relu_output" 是否已计算? 否
//           │   └── forward_layer(ReLU层)
//           │       ├── 检查输入blob "conv_output" 是否已计算? 否
//           │       │   └── forward_layer(Conv层)
//           │       │       ├── 检查输入blob "conv_input" 是否已计算? 
//           │       │       │   └── 是Input层，直接返回
//           │       │       └── do_forward_layer(Conv层)  <- 执行卷积计算
//           │       └── do_forward_layer(ReLU层)  <- 执行ReLU计算
//           └── do_forward_layer(Pool层)  <- 执行池化计算
//
// 这种递归方式确保：
//   1. 只计算必要的层（按需计算）
//   2. 每个层只计算一次（结果缓存在blob_mats中）
//   3. 自动处理层的依赖关系
// ============================================================================
int NetPrivate::forward_layer(int layer_index, std::vector<Mat>& blob_mats, const Option& opt) const
{
    const Layer* layer = layers[layer_index];

    // Input层是数据入口，不需要计算，直接返回
    if (layer->typeindex == LayerType::Input)
        return 0;

    // ------------------------------------------------------------------------
    // 步骤1：递归加载输入blobs
    // ------------------------------------------------------------------------
    // 遍历当前层的所有输入，如果输入blob还未计算（dims==0表示未分配），
    // 则递归调用forward_layer计算其生产者层
    for (size_t i = 0; i < layer->bottoms.size(); i++)
    {
        int bottom_blob_index = layer->bottoms[i];

        if (blob_mats[bottom_blob_index].dims == 0)
        {
            // blobs[bottom_blob_index].producer 记录了产生该blob的层索引
            int ret = forward_layer(blobs[bottom_blob_index].producer, blob_mats, opt);
            if (ret != 0)
                return ret;
        }
    }

    // ------------------------------------------------------------------------
    // 步骤2：执行当前层的计算
    // ------------------------------------------------------------------------
    int ret = 0;
    // 根据层的featmask获取特定的选项配置
    if (layer->featmask)
    {
        ret = do_forward_layer(layer, blob_mats, get_masked_option(opt, layer->featmask));
    }
    else
    {
        ret = do_forward_layer(layer, blob_mats, opt);
    }

    if (ret != 0)
        return ret;

    return 0;
}

#if NCNN_VULKAN
// ============================================================================
// forward_layer - 前向传播核心函数（Vulkan GPU版本）
// ============================================================================
// 与CPU版本相比，增加了GPU-CPU数据传输管理：
//   - record_upload: CPU数据 -> GPU显存
//   - record_download: GPU显存 -> CPU数据
//   - 智能的命令提交策略，避免GPU命令队列过长导致驱动超时
// ============================================================================
int NetPrivate::forward_layer(int layer_index, std::vector<Mat>& blob_mats, std::vector<VkMat>& blob_mats_gpu, VkCompute& cmd, const Option& opt) const
{
    const Layer* layer = layers[layer_index];

    if (layer->typeindex == LayerType::Input)
        return 0;

    bool cmd_submit_and_wait = false;

    // ------------------------------------------------------------------------
    // 步骤1：递归加载输入blobs，并处理CPU-GPU数据传输
    // ------------------------------------------------------------------------
    for (size_t i = 0; i < layer->bottoms.size(); i++)
    {
        int bottom_blob_index = layer->bottoms[i];

        // 如果blob在CPU和GPU都未计算，递归计算
        if (blob_mats_gpu[bottom_blob_index].dims == 0 && blob_mats[bottom_blob_index].dims == 0)
        {
            int ret = forward_layer(blobs[bottom_blob_index].producer, blob_mats, blob_mats_gpu, cmd, opt);
            if (ret != 0)
                return ret;
        }

        // 根据层是否支持Vulkan，决定数据传输方向
        if (layer->support_vulkan)
        {
            // 层支持GPU计算，如果数据在CPU，则上传到GPU
            if (blob_mats_gpu[bottom_blob_index].dims == 0)
            {
                // host to buffer - 记录CPU到GPU的数据传输命令
                cmd.record_upload(blob_mats[bottom_blob_index], blob_mats_gpu[bottom_blob_index], opt);

                if (opt.lightmode)
                {
                    // lightmode下，上传完成后释放CPU内存
                    blob_mats[bottom_blob_index].release();
                }
            }
        }
        else
        {
            // 层不支持GPU计算，如果数据在GPU，则下载到CPU
            if (blob_mats[bottom_blob_index].dims == 0)
            {
                Option opt_download = opt;
                opt_download.use_packing_layout = layer->support_packing;

                // buffer to host - 记录GPU到CPU的数据传输命令
                cmd.record_download(blob_mats_gpu[bottom_blob_index], blob_mats[bottom_blob_index], opt_download);

                if (opt.lightmode)
                {
                    // lightmode下，下载完成后释放GPU内存
                    blob_mats_gpu[bottom_blob_index].release();
                }

                // 需要CPU计算的层，提前提交GPU命令
                cmd_submit_and_wait = true;
            }
        }
    }

    // ------------------------------------------------------------------------
    // 步骤2：智能命令提交策略
    // ------------------------------------------------------------------------
    // 防止GPU命令队列过长导致驱动超时（特别是Windows TDR机制）
    // 根据GPU性能等级设置不同的提交阈值
    const uint32_t rough_score = vkdev->info.rough_score();
    uint32_t pending_dispatch_threshold = 32 * 1024; // 32K
    if (rough_score > 75)
    {
        pending_dispatch_threshold = 8 * 1024 * 1024; // 8M - 高性能GPU
    }
    else if (rough_score > 50)
    {
        pending_dispatch_threshold = 4 * 1024 * 1024; // 4M
    }
    else if (rough_score > 15)
    {
        pending_dispatch_threshold = 1 * 1024 * 1024; // 1M
    }
    else if (rough_score > 10)
    {
        pending_dispatch_threshold = 256 * 1024; // 256K - 低性能GPU
    }
    if (cmd.pending_dispatch_total() > pending_dispatch_threshold)
    {
        cmd_submit_and_wait = true;
    }

    int ret;
    // 如果需要，提交并等待GPU命令完成
    if (cmd_submit_and_wait)
    {
        ret = cmd.submit_and_wait();
        cmd.reset();
        if (ret != 0)
            return ret;
    }

    // ------------------------------------------------------------------------
    // 步骤3：执行层计算（GPU或CPU）
    // ------------------------------------------------------------------------
    if (layer->support_vulkan)
    {
        // 在GPU上执行计算
        if (layer->featmask)
        {
            ret = do_forward_layer(layer, blob_mats_gpu, cmd, get_masked_option(opt, layer->featmask));
        }
        else
        {
            ret = do_forward_layer(layer, blob_mats_gpu, cmd, opt);
        }
    }
    else
    {
        // 在CPU上执行计算
        if (layer->featmask)
        {
            ret = do_forward_layer(layer, blob_mats, get_masked_option(opt, layer->featmask));
        }
        else
        {
            ret = do_forward_layer(layer, blob_mats, opt);
        }
    }
    if (ret != 0)
        return ret;

    return 0;
}
#endif // NCNN_VULKAN

// ============================================================================
// convert_layout - 数据布局转换（CPU版本）
// ============================================================================
// 功能：将输入数据转换为层所需的格式，以充分利用硬件加速
//
// 转换流程：
//
// 输入数据(FP32) ───┬──► FP16转换 (如果层支持FP16存储)
//                   ├──► BF16转换 (如果层支持BF16存储)
//                   └──► 保持FP32
//                         │
//                         ▼
// 打包处理 ──────────┬──► elempack=16 (AVX-512: 16个float)
//                   ├──► elempack=8  (AVX/NEON: 8个元素)
//                   ├──► elempack=4  (SSE/基本: 4个float)
//                   └──► elempack=1  (无打包)
//                         │
//                         ▼
//                   输出数据(转换后的格式)
//
// elempack的含义：
//   - 将多个元素打包在一起，便于SIMD指令并行处理
//   - 例如elempack=4时，一个"元素"实际上包含4个float
//   - 这样可以用一条SIMD指令同时处理4个数据
// ============================================================================
int NetPrivate::convert_layout(Mat& bottom_blob, const Layer* layer, const Option& opt) const
{
    if (bottom_blob.empty())
        return 0;

    // ------------------------------------------------------------------------
    // 步骤1：精度转换（FP32 -> FP16/BF16）
    // ------------------------------------------------------------------------
    if (bottom_blob.elembits() == 32)
    {
#if NCNN_ARM82
        // ARMv8.2+ 支持FP16指令，转换为FP16存储
        if (opt.use_fp16_storage && cpu_support_arm_asimdhp() && layer->support_fp16_storage)
        {
            Mat bottom_blob_fp16;
            cast_float32_to_float16(bottom_blob, bottom_blob_fp16, opt);
            bottom_blob = bottom_blob_fp16;
        }
        else
#endif // NCNN_ARM82
#if NCNN_BF16
        // BF16转换（Brain Float 16，常用于AI加速）
        if (opt.use_bf16_storage && layer->support_bf16_storage)
        {
            Mat bottom_blob_bf16;
            cast_float32_to_bfloat16(bottom_blob, bottom_blob_bf16, opt);
            bottom_blob = bottom_blob_bf16;
        }
        else
#endif // NCNN_BF16
        {
        }

        if (bottom_blob.empty())
            return -100;
    }

    // ------------------------------------------------------------------------
    // 步骤2：计算目标打包大小
    // ------------------------------------------------------------------------
    // 根据CPU支持的SIMD指令集和数据量，选择最优的打包大小
    int dst_elempack = 1;
    if (opt.use_packing_layout)
    {
        int dims = bottom_blob.dims;
        int elemcount = 0;
        if (dims == 1) elemcount = bottom_blob.elempack * bottom_blob.w;
        if (dims == 2) elemcount = bottom_blob.elempack * bottom_blob.h;
        if (dims == 3 || dims == 4) elemcount = bottom_blob.elempack * bottom_blob.c;

        int elembits = bottom_blob.elembits();

        if (layer->support_packing)
        {
            // 根据数据类型和元素数量选择打包大小
            if (elembits == 32)
            {
#if NCNN_AVX512
                // AVX-512: 512位寄存器 / 32位 = 16个float
                if (elemcount % 16 == 0 && ncnn::cpu_support_x86_avx512())
                    dst_elempack = 16;
                else if (elemcount % 8 == 0 && ncnn::cpu_support_x86_avx())
                    dst_elempack = 8;
                else if (elemcount % 4 == 0)
                    dst_elempack = 4;
#elif NCNN_AVX
                // AVX: 256位寄存器 / 32位 = 8个float
                if (elemcount % 8 == 0 && ncnn::cpu_support_x86_avx())
                    dst_elempack = 8;
                else if (elemcount % 4 == 0)
                    dst_elempack = 4;
#else
                // SSE: 128位寄存器 / 32位 = 4个float
                if (elemcount % 4 == 0)
                    dst_elempack = 4;
#endif
            }
            // ... 其他数据类型的处理类似
        }
    }

    // ------------------------------------------------------------------------
    // 步骤3：执行打包转换
    // ------------------------------------------------------------------------
    if (bottom_blob.elempack != dst_elempack)
    {
        Mat bottom_blob_packed;
        convert_packing(bottom_blob, bottom_blob_packed, dst_elempack, opt);
        bottom_blob = bottom_blob_packed;

        if (bottom_blob.empty())
            return -100;
    }

    // ------------------------------------------------------------------------
    // 步骤4：反向精度转换（FP16/BF16 -> FP32）
    // ------------------------------------------------------------------------
    // 如果层不支持低精度计算，需要转换回FP32
    if (bottom_blob.elembits() == 16)
    {
#if NCNN_ARM82
        if (opt.use_fp16_storage && cpu_support_arm_asimdhp() && !layer->support_fp16_storage)
        {
            Mat bottom_blob_fp32;
            cast_float16_to_float32(bottom_blob, bottom_blob_fp32, opt);
            bottom_blob = bottom_blob_fp32;
        }
#endif // NCNN_ARM82
        // ... 其他平台的处理
    }

    return 0;
}

// ============================================================================
// do_forward_layer - 单层前向执行（CPU版本）
// ============================================================================
// 功能：执行单个层的forward计算，处理输入输出和内存管理
//
// 执行流程（单输入单输出层）：
//
//   获取输入blob引用
//        │
//        ▼
//   [lightmode] 需要深拷贝？──是──► 克隆blob
//        │否
//        ▼
//   convert_layout() - 转换数据格式
//        │
//        ▼
//   [lightmode + support_inplace]
//        │
//        ├──是──► forward_inplace() - 原地计算，节省内存
//        │
//        └──否──► forward() - 正常计算，创建新输出blob
//        │
//        ▼
//   存储输出blob到blob_mats
//        │
//        ▼
//   [lightmode] 释放输入blob内存
//
// lightmode的作用：
//   - 计算完成后立即释放不再使用的blob内存
//   - 显著减少峰值内存占用（可减少50%以上）
//   - 代价是增加了内存分配/释放的频率
// ============================================================================
int NetPrivate::do_forward_layer(const Layer* layer, std::vector<Mat>& blob_mats, const Option& opt) const
{
    if (layer->one_blob_only)
    {
        // ====================================================================
        // 单输入单输出层的处理（大多数层属于此类）
        // ====================================================================
        int bottom_blob_index = layer->bottoms[0];
        int top_blob_index = layer->tops[0];

        Mat& bottom_blob_ref = blob_mats[bottom_blob_index];
        Mat bottom_blob;

        // lightmode下，如果需要原地计算但数据被共享，则深拷贝
        if (opt.lightmode)
        {
            if (layer->support_inplace && *bottom_blob_ref.refcount != 1)
            {
                bottom_blob = bottom_blob_ref.clone(opt.blob_allocator);
                if (bottom_blob.empty())
                    return -100;
            }
        }
        if (bottom_blob.dims == 0)
        {
            bottom_blob = bottom_blob_ref;
        }

        // 转换数据布局
        int ret = convert_layout(bottom_blob, layer, opt);
        if (ret != 0)
            return ret;

        // 执行前向计算
        if (opt.lightmode && layer->support_inplace)
        {
            // 原地计算：输入输出共用同一块内存
            Mat& bottom_top_blob = bottom_blob;
            int ret = layer->forward_inplace(bottom_top_blob, opt);
            if (ret != 0)
                return ret;

            // 存储结果
            blob_mats[top_blob_index] = bottom_top_blob;
        }
        else
        {
            // 正常计算：创建新的输出blob
            Mat top_blob;
            int ret = layer->forward(bottom_blob, top_blob, opt);
            if (ret != 0)
                return ret;

            // 存储结果
            blob_mats[top_blob_index] = top_blob;
        }

        // lightmode下，释放输入blob（不再需要）
        if (opt.lightmode)
        {
            blob_mats[bottom_blob_index].release();
        }
    }
    else
    {
        // ====================================================================
        // 多输入多输出层的处理（如Concat、Eltwise等）
        // ====================================================================
        std::vector<Mat> bottom_blobs(layer->bottoms.size());
        for (size_t i = 0; i < layer->bottoms.size(); i++)
        {
            int bottom_blob_index = layer->bottoms[i];

            Mat& bottom_blob_ref = blob_mats[bottom_blob_index];
            bottom_blobs[i].release();

            // 处理共享数据的深拷贝
            if (opt.lightmode)
            {
                if (layer->support_inplace && *bottom_blob_ref.refcount != 1)
                {
                    bottom_blobs[i] = bottom_blob_ref.clone(opt.blob_allocator);
                    if (bottom_blobs[i].empty())
                        return -100;
                }
            }
            if (bottom_blobs[i].dims == 0)
            {
                bottom_blobs[i] = bottom_blob_ref;
            }

            // 转换数据布局
            int ret = convert_layout(bottom_blobs[i], layer, opt);
            if (ret != 0)
                return ret;
        }

        // 执行前向计算
        if (opt.lightmode && layer->support_inplace)
        {
            std::vector<Mat>& bottom_top_blobs = bottom_blobs;
            int ret = layer->forward_inplace(bottom_top_blobs, opt);
            if (ret != 0)
                return ret;

            // 存储结果
            for (size_t i = 0; i < layer->tops.size(); i++)
            {
                int top_blob_index = layer->tops[i];
                blob_mats[top_blob_index] = bottom_top_blobs[i];
            }
        }
        else
        {
            std::vector<Mat> top_blobs(layer->tops.size());
            int ret = layer->forward(bottom_blobs, top_blobs, opt);
            if (ret != 0)
                return ret;

            // 存储结果
            for (size_t i = 0; i < layer->tops.size(); i++)
            {
                int top_blob_index = layer->tops[i];
                blob_mats[top_blob_index] = top_blobs[i];
            }
        }

        // lightmode下，释放所有输入blob
        if (opt.lightmode)
        {
            for (size_t i = 0; i < layer->bottoms.size(); i++)
            {
                int bottom_blob_index = layer->bottoms[i];
                blob_mats[bottom_blob_index].release();
            }
        }
    }

    return 0;
}

// ... (Vulkan版本的实现类似，省略部分注释以保持简洁)

// ============================================================================
// update_input_output_indexes - 识别网络的输入和输出
// ============================================================================
// 在网络加载完成后调用，用于确定：
//   1. 哪些blob是网络的输入（由Input层产生）
//   2. 哪些blob是网络的输出（没有消费者）
//
// 网络结构示例：
//   Input层 --> blob_0 --> Conv层 --> blob_1 --> ReLU层 --> blob_2 --> Pool层 --> blob_3
//
//   输入blob: blob_0 (由Input层产生)
//   输出blob: blob_3 (没有层消费它)
// ============================================================================
void NetPrivate::update_input_output_indexes()
{
    input_blob_indexes.clear();
    output_blob_indexes.clear();

    // 查找所有Input层产生的blob
    for (size_t i = 0; i < layers.size(); i++)
    {
        if (layers[i]->typeindex == LayerType::Input)
        {
            for (size_t j = 0; j < layers[i]->tops.size(); j++)
            {
                int blob_index = layers[i]->tops[j];
                input_blob_indexes.push_back(blob_index);
            }
        }
    }

    // 查找所有没有消费者的blob（即网络输出）
    for (size_t i = 0; i < blobs.size(); i++)
    {
        if (blobs[i].producer != -1 && blobs[i].consumer == -1)
        {
            output_blob_indexes.push_back(i);
        }
    }
}

// ============================================================================
// Net类的公共接口
// ============================================================================

Net::Net()
    : d(new NetPrivate(opt))
{
}

Net::~Net()
{
    clear();
    delete d;
}

// ============================================================================
// register_custom_layer - 注册自定义层
// ============================================================================
// 允许用户注册自己实现的层，扩展NCNN的功能
// 使用场景：
//   - 实现NCNN不支持的新操作
//   - 替换内置层的实现（用于优化）
//   - 集成第三方库的操作
// ============================================================================
int Net::register_custom_layer(int index, layer_creator_func creator, layer_destroyer_func destroyer, void* userdata)
{
    // ... 实现细节
}

// ============================================================================
// load_param - 加载网络参数（文本格式）
// ============================================================================
// 解析.param文件，构建网络结构
//
// .param文件格式示例：
//   7767517           <-- 魔数（标识文件格式版本）
//   5 6               <-- 层数量 5，blob数量 6
//   Input  data 0 1 data              <-- 层类型 名称 输入数 输出数 输出名
//   Convolution conv1 1 1 data conv1 0=32 1=3 2=1  <-- 0=输出通道 1=卷积核大小 2=步长
//   ReLU    relu1 1 1 conv1 relu1
//   Pooling pool1 1 1 relu1 pool1 0=0 1=2 2=2       <-- 0=池化类型 1=核大小 2=步长
//   InnerProduct fc 1 1 pool1 fc 0=10               <-- 0=输出维度
//
// 解析过程：
//   1. 读取魔数，验证文件格式
//   2. 读取层数量和blob数量
//   3. 逐行解析每层：
//      a. 创建层实例（根据层类型）
//      b. 解析输入输出blob名称，建立连接
//      c. 加载层参数
//      d. 设置shape hints
// ============================================================================
#if NCNN_STRING
int Net::load_param(const DataReader& dr)
{
#define SCAN_VALUE(fmt, v)                \
    if (dr.scan(fmt, &v) != 1)            \
    {                                     \
        NCNN_LOGE("parse " #v " failed"); \
        return -1;                        \
    }

    // 步骤1：验证魔数
    int magic = 0;
    SCAN_VALUE("%d", magic)
    if (magic != 7767517)
    {
        NCNN_LOGE("param is too old, please regenerate");
        return -1;
    }

    // 步骤2：读取网络规模
    int layer_count = 0;
    int blob_count = 0;
    SCAN_VALUE("%d", layer_count)
    SCAN_VALUE("%d", blob_count)
    if (layer_count <= 0 || blob_count <= 0)
    {
        NCNN_LOGE("invalid layer_count or blob_count");
        return -1;
    }

    d->layers.resize((size_t)layer_count);
    d->blobs.resize((size_t)blob_count);

    // ... Vulkan设备初始化 ...

    ParamDict pd;
    int blob_index = 0;
    
    // 步骤3：逐层解析
    for (int i = 0; i < layer_count; i++)
    {
        char layer_type[256];
        char layer_name[256];
        int bottom_count = 0;
        int top_count = 0;
        SCAN_VALUE("%255s", layer_type)
        SCAN_VALUE("%255s", layer_name)
        SCAN_VALUE("%d", bottom_count)
        SCAN_VALUE("%d", top_count)

        // 创建层实例（按优先级尝试）
        Layer* layer = create_overwrite_builtin_layer(layer_type);
#if NCNN_VULKAN
        if (!layer && opt.use_vulkan_compute && d->vkdev)
        {
            layer = create_layer_vulkan(layer_type);
        }
#endif // NCNN_VULKAN
        if (!layer)
        {
            layer = create_layer_cpu(layer_type);
        }
        if (!layer)
        {
            layer = create_custom_layer(layer_type);
        }
        if (!layer)
        {
            NCNN_LOGE("layer %s not exists or registered", layer_type);
            clear();
            return -1;
        }

        layer->type = std::string(layer_type);
        layer->name = std::string(layer_name);

        // 解析输入blob，建立消费者关系
        layer->bottoms.resize(bottom_count);
        for (int j = 0; j < bottom_count; j++)
        {
            char bottom_name[256];
            SCAN_VALUE("%255s", bottom_name)

            int bottom_blob_index = find_blob_index_by_name(bottom_name);
            if (bottom_blob_index == -1)
            {
                Blob& blob = d->blobs[blob_index];
                bottom_blob_index = blob_index;
                blob.name = std::string(bottom_name);
                blob_index++;
            }

            Blob& blob = d->blobs[bottom_blob_index];
            blob.consumer = i;  // 记录消费者层索引
            layer->bottoms[j] = bottom_blob_index;
        }

        // 解析输出blob，建立生产者关系
        layer->tops.resize(top_count);
        for (int j = 0; j < top_count; j++)
        {
            Blob& blob = d->blobs[blob_index];
            char blob_name[256];
            SCAN_VALUE("%255s", blob_name)
            blob.name = std::string(blob_name);
            blob.producer = i;  // 记录生产者层索引
            layer->tops[j] = blob_index;
            blob_index++;
        }

        // 加载层特定参数
        int pdlr = pd.load_param(dr);
        if (pdlr != 0)
        {
            NCNN_LOGE("ParamDict load_param %d %s failed", i, layer_name);
            delete layer;
            clear();
            return -1;
        }

        // 提取shape hints（用于预分配内存）
        Mat shape_hints = pd.get(30, Mat());
        if (!shape_hints.empty())
        {
            // ... 解析shape hints ...
        }

        // 提取featmask（层特定的功能禁用掩码）
        layer->featmask = pd.get(31, 0);

        // 调用层的load_param方法
        int lr = layer->load_param(pd);
        if (lr != 0)
        {
            NCNN_LOGE("layer load_param %d %s failed", i, layer_name);
            delete layer;
            clear();
            return -1;
        }

        d->layers[i] = layer;
    }

    // 更新输入输出索引
    d->update_input_output_indexes();
    d->update_input_output_names();

#undef SCAN_VALUE
    return 0;
}
#endif // NCNN_STRING

// ============================================================================
// load_model - 加载模型权重
// ============================================================================
// 解析.bin文件，加载每层的权重数据
//
// 执行流程：
//   对于每一层：
//     1. layer->load_model(mb)     - 加载权重数据
//     2. layer->create_pipeline(opt) - 创建计算管线（如预计算Winograd变换矩阵）
//     3. layer->upload_model(...)  - (Vulkan) 上传权重到GPU
// ============================================================================
int Net::load_model(const DataReader& dr)
{
    if (d->layers.empty())
    {
        NCNN_LOGE("network graph not ready");
        return -1;
    }

    int layer_count = (int)d->layers.size();
    int ret = 0;

#if NCNN_VULKAN
    // Vulkan权重上传准备
    ncnn::VkTransfer* cmd_upload = 0;
    Option opt_upload = opt;

    if (opt.use_vulkan_compute)
    {
        // 创建GPU内存分配器
        if (!d->weight_vkallocator)
        {
            d->weight_vkallocator = new VkWeightAllocator(d->vkdev, opt.use_weights_in_host_memory);
        }
        if (!d->weight_staging_vkallocator)
        {
            d->weight_staging_vkallocator = new VkWeightStagingAllocator(d->vkdev);
        }
        // ...
    }
#endif // NCNN_VULKAN

    ModelBinFromDataReader mb(dr);
    for (int i = 0; i < layer_count; i++)
    {
        Layer* layer = d->layers[i];

        // 加载权重数据
        int lret = layer->load_model(mb);
        if (lret != 0)
        {
            NCNN_LOGE("layer load_model %d failed", i);
            ret = -1;
            break;
        }

        // 创建计算管线
        int cret = layer->create_pipeline(opt);
        if (cret != 0)
        {
            NCNN_LOGE("layer create_pipeline %d failed", i);
            ret = -1;
            break;
        }

#if NCNN_VULKAN
        // 上传权重到GPU
        if (layer->support_vulkan && opt.use_vulkan_compute && cmd_upload)
        {
            int uret = layer->upload_model(*cmd_upload, opt);
            if (uret != 0)
            {
                ret = -1;
                break;
            }
        }
#endif // NCNN_VULKAN
    }

    // 初始化本地内存池分配器
    if (opt.use_local_pool_allocator)
    {
        if (opt.blob_allocator == 0)
        {
            if (!d->local_blob_allocator)
            {
                d->local_blob_allocator = new PoolAllocator;
                d->local_blob_allocator->set_size_compare_ratio(0.f);
            }
        }
        if (opt.workspace_allocator == 0)
        {
            if (!d->local_workspace_allocator)
            {
                d->local_workspace_allocator = new PoolAllocator;
                d->local_workspace_allocator->set_size_compare_ratio(0.f);
            }
        }
    }

    return ret;
}

// ============================================================================
// clear - 清理网络资源
// ============================================================================
// 功能：释放所有层、blobs和相关资源
// 调用时机：
//   - Net析构时
//   - 重新加载模型前
//   - 显式调用clear()时
// ============================================================================
void Net::clear()
{
    d->blobs.clear();
    for (size_t i = 0; i < d->layers.size(); i++)
    {
        Layer* layer = d->layers[i];
        if (!layer)
            continue;

        // 销毁层的计算管线
        layer->destroy_pipeline(opt);

        // 调用自定义销毁函数或默认delete
        if (layer->typeindex & ncnn::LayerType::CustomBit)
        {
            int custom_index = layer->typeindex & ~ncnn::LayerType::CustomBit;
            if (d->custom_layer_registry[custom_index].destroyer)
            {
                d->custom_layer_registry[custom_index].destroyer(layer, d->custom_layer_registry[custom_index].userdata);
            }
            else
            {
                delete layer;
            }
        }
        else
        {
            delete layer;
        }
    }
    d->layers.clear();

    // 释放内存分配器
    if (d->local_blob_allocator)
    {
        delete d->local_blob_allocator;
        d->local_blob_allocator = 0;
    }
    if (d->local_workspace_allocator)
    {
        delete d->local_workspace_allocator;
        d->local_workspace_allocator = 0;
    }

#if NCNN_VULKAN
    // 释放Vulkan资源
    if (d->weight_vkallocator) { delete d->weight_vkallocator; d->weight_vkallocator = 0; }
    if (d->weight_staging_vkallocator) { delete d->weight_staging_vkallocator; d->weight_staging_vkallocator = 0; }
    if (d->pipeline_cache) { delete d->pipeline_cache; d->pipeline_cache = 0; }
#endif // NCNN_VULKAN
}

// ============================================================================
// create_extractor - 创建推理执行器
// ============================================================================
// 返回一个Extractor对象，用于执行推理
// 每个Extractor维护自己的一套blob_mats（中间结果缓存）
// 多个Extractor可以并行执行同一个Net
// ============================================================================
Extractor Net::create_extractor() const
{
    return Extractor(this, d->blobs.size());
}

// ============================================================================
// Extractor类 - 推理执行器
// ============================================================================
// ExtractorPrivate存储推理执行器的状态：
//   - net: 指向Net的指针
//   - blob_mats: 存储每个blob的计算结果（推理时的中间数据）
//   - opt: 推理配置选项
//   - blob_mats_gpu: (Vulkan) GPU内存中的数据
// ============================================================================
class ExtractorPrivate
{
public:
    ExtractorPrivate(const Net* _net)
        : net(_net)
    {
    }
    const Net* net;
    std::vector<Mat> blob_mats;      // CPU内存中的数据
    Option opt;

#if NCNN_VULKAN
    VkAllocator* local_blob_vkallocator;
    VkAllocator* local_staging_vkallocator;
    std::vector<VkMat> blob_mats_gpu;  // GPU内存中的数据
#endif // NCNN_VULKAN
};

Extractor::Extractor(const Net* _net, size_t blob_count)
    : d(new ExtractorPrivate(_net))
{
    d->blob_mats.resize(blob_count);
    d->opt = d->net->opt;

#if NCNN_VULKAN
    if (d->net->opt.use_vulkan_compute)
    {
        d->blob_mats_gpu.resize(blob_count);
    }
#endif // NCNN_VULKAN
}

// ============================================================================
// Extractor::input - 设置输入数据
// ============================================================================
// 功能：将输入数据存放到指定的blob位置
// 参数：
//   blob_name - blob的名称（如"data"）
//   in        - 输入数据矩阵
// ============================================================================
#if NCNN_STRING
int Extractor::input(const char* blob_name, const Mat& in)
{
    int blob_index = d->net->find_blob_index_by_name(blob_name);
    if (blob_index == -1)
    {
        NCNN_LOGE("Try");
        const std::vector<const char*>& input_names = d->net->input_names();
        for (size_t i = 0; i < input_names.size(); i++)
        {
            NCNN_LOGE("    ex.input(\"%s\", in%d);", input_names[i], (int)i);
        }
        return -1;
    }
    return input(blob_index, in);
}
#endif // NCNN_STRING

int Extractor::input(int blob_index, const Mat& in)
{
    if (blob_index < 0 || blob_index >= (int)d->blob_mats.size())
        return -1;

    d->blob_mats[blob_index] = in;
    return 0;
}

// ============================================================================
// Extractor::extract - 执行推理并获取输出
// ============================================================================
// 这是推理的最后一步，触发整个网络的前向传播
//
// 执行流程：
//
//   extract("output") 被调用
//        │
//        ▼
//   检查blob_mats[blob_index]是否已计算？
//        │
//        ├──是──► 直接返回结果
//        │
//        └──否──► 获取该blob的生产者层索引
//                     │
//                     ▼
//                forward_layer(layer_index, blob_mats, opt)
//                     │
//                     ├── 递归计算所有依赖层
//                     ├── 执行数据格式转换
//                     └── 调用各层的forward()方法
//                     │
//                     ▼
//                结果存储在blob_mats中
//                     │
//                     ▼
//                后处理：
//                     ├── 解包数据（elempack > 1 -> elempack = 1）
//                     ├── 精度转换（FP16 -> FP32, INT8 -> FP32）
//                     └── 从本地内存池克隆（避免随Net销毁）
//                     │
//                     ▼
//                返回结果
// ============================================================================
int Extractor::extract(int blob_index, Mat& feat, int type)
{
    if (blob_index < 0 || blob_index >= (int)d->blob_mats.size())
        return -1;

    // 设置OpenMP块时间和非正规数处理
    int old_blocktime = get_kmp_blocktime();
    set_kmp_blocktime(d->opt.openmp_blocktime);

    int old_flush_denormals = get_flush_denormals();
    set_flush_denormals(d->opt.flush_denormals);

    int ret = 0;

    // ========================================================================
    // 如果blob还未计算，执行前向传播
    // ========================================================================
    if (d->blob_mats[blob_index].dims == 0)
    {
        // 获取产生该blob的层索引
        int layer_index = d->net->blobs()[blob_index].producer;

        // 使用本地内存池分配器
        if (d->opt.use_local_pool_allocator)
        {
            if (!d->opt.blob_allocator)
            {
                d->opt.blob_allocator = d->net->d->local_blob_allocator;
            }
            if (!d->opt.workspace_allocator)
            {
                d->opt.workspace_allocator = d->net->d->local_workspace_allocator;
            }
        }

#if NCNN_VULKAN
        if (d->opt.use_vulkan_compute)
        {
            // Vulkan GPU推理流程
            // ...
        }
        else
        {
            // CPU推理
            ret = d->net->d->forward_layer(layer_index, d->blob_mats, d->opt);
        }
#else
        // CPU推理（无Vulkan支持）
        ret = d->net->d->forward_layer(layer_index, d->blob_mats, d->opt);
#endif // NCNN_VULKAN
    }

    // ========================================================================
    // 获取结果并后处理
    // ========================================================================
    feat = d->blob_mats[blob_index];

    // 结果后处理
    if (!feat.empty())
    {
        // 1. 解包数据
        if (d->opt.use_packing_layout && (type == 0) && feat.elempack != 1)
        {
            Mat bottom_blob_unpacked;
            convert_packing(feat, bottom_blob_unpacked, 1, d->opt);
            feat = bottom_blob_unpacked;
            if (feat.empty())
                return -100;
        }

        // 2. 精度转换（FP16/BF16/INT8 -> FP32）
#if NCNN_ARM82
        if (d->opt.use_fp16_storage && cpu_support_arm_asimdhp() && (type == 0))
        {
            if (feat.elembits() == 16)
            {
                Mat feat_fp32;
                cast_float16_to_float32(feat, feat_fp32, d->opt);
                feat = feat_fp32;
            }
        }
#endif // NCNN_ARM82
        // ... 其他平台的处理

        // INT8 -> FP32转换
        if (feat.elembits() == 8 && (type == 0))
        {
            Mat feat_fp32;
            cast_int8_to_float32(feat, feat_fp32, d->opt);
            feat = feat_fp32;
        }

        // 3. 从本地内存池克隆（独立于Net生命周期）
        if (d->opt.use_local_pool_allocator && feat.allocator == d->net->d->local_blob_allocator)
        {
            feat = feat.clone();
            if (feat.empty())
                return -100;
        }
    }

    // 恢复原来的设置
    set_kmp_blocktime(old_blocktime);
    set_flush_denormals(old_flush_denormals);

    return ret;
}

} // namespace ncnn