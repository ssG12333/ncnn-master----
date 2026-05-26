# NCNN 量化代码详解

## 目录

- [基础知识](#基础知识)
  - [神经网络基本概念](#神经网络基本概念)
  - [权重 (Weights)](#权重-weights)
  - [偏置 (Bias)](#偏置-bias)
  - [激活函数 (Activation)](#激活函数-activation)
  - [数据格式与数据类型](#数据格式与数据类型)
  - [张量 (Tensor) 与 Blob](#张量-tensor-与-blob)
  - [卷积运算详解](#卷积运算详解)
  - [量化基础知识](#量化基础知识)
- [概述](#概述)
- [量化原理](#量化原理)
- [代码文件结构](#代码文件结构)
- [校准表生成工具 - ncnn2table](#校准表生成工具---ncnn2table)
  - [三种校准方法详解](#三种校准方法详解)
  - [KL 散度校准](#1-kl-散度校准)
  - [ACIQ 校准](#2-aciq-校准)
  - [EQ 校准](#3-eq-校准)
- [核心量化层](#核心量化层)
  - [Quantize (量化层)](#quantize-量化层)
  - [Dequantize (反量化层)](#dequantize-反量化层)
  - [Requantize (重新量化层)](#requantize-重新量化层)
- [量化 API](#量化-api)
  - [quantize\_to\_int8()](#quantize_to_int8)
  - [dequantize\_from\_int8()](#dequantize_from_int8)
- [各算子量化详解](#各算子量化详解)
  - [1. Convolution (标准卷积)](#1-convolution-标准卷积)
  - [2. ConvolutionDepthWise (深度可分离卷积)](#2-convolutiondepthwise-深度可分离卷积)
  - [3. InnerProduct (全连接层)](#3-innerproduct-全连接层)
  - [4. RNN (循环神经网络)](#4-rnn-循环神经网络)
  - [5. LSTM (长短期记忆网络)](#5-lstm-长短期记忆网络)
  - [6. GRU (门控循环单元)](#6-gru-门控循环单元)
  - [7. Embed (词嵌入层)](#7-embed-词嵌入层)
  - [8. Gemm (通用矩阵乘法)](#8-gemm-通用矩阵乘法)
  - [9. MultiHeadAttention (多头注意力)](#9-multiheadattention-多头注意力)
  - [10. SDPA (缩放点积注意力)](#10-sdpa-缩放点积注意力)
  - [11. Requantize 融合](#11-requantize-融合)
- [SIMD 优化实现](#simd-优化实现)
  - [ARM NEON 优化](#arm-neon-优化)
  - [x86 SSE/AVX 优化](#x86-sseavx-优化)
  - [INT8 卷积实现](#int8-卷积实现)
- [Vulkan GPU 量化](#vulkan-gpu-量化)
- [BN 折叠 (BatchNorm 融合)](#bn-折叠-batchnorm-融合)
  - [为什么需要 BN 折叠](#为什么需要-bn-折叠)
  - [BN 折叠原理](#bn-折叠原理)
  - [NCNN 中的 BN 折叠实现](#ncnn-中的-bn-折叠实现)
- [量化误差分析](#量化误差分析)
  - [量化精度评估指标](#量化精度评估指标)
  - [SNR (信噪比)](#snr-信噪比)
  - [PSNR (峰值信噪比)](#psnr-峰值信噪比)
  - [余弦相似度](#余弦相似度)
- [完整使用示例](#完整使用示例)
  - [ONNX 到 NCNN INT8 端到端流程](#onnx-到-ncnn-int8-端到端流程)
  - [C++ 推理代码示例](#c-推理代码示例)
- [量化精度对比表](#量化精度对比表)
- [内存管理](#内存管理)
  - [lightmode 内存优化](#lightmode-内存优化)
  - [内存池分配器](#内存池分配器)
- [动态量化 vs 静态量化](#动态量化-vs-静态量化)
- [完整量化推理流程](#完整量化推理流程)
- [常见问题](#常见问题)

***

## 基础知识

在深入学习 NCNN 量化之前，让我们先理解神经网络和量化涉及的基础概念。这些是理解后续量化代码的基石。

### 神经网络基本概念

```text
┌────────────────────────────────────────────────────────────────┐
│                  神经网络推理的核心组成                          │
├────────────────────────────────────────────────────────────────┤
│                                                                │
│  输入 (Input) ──► 网络计算 ──► 输出 (Output)                     │
│                                                                │
│  以图片分类为例：                                               │
│                                                                │
│  输入：一张 224×224 的 RGB 图片 (224×224×3 个像素)               │
│         │                                                      │
│         ▼                                                      │
│  ┌─────────────────────────────────────────────────────────┐   │
│  │                    神经网络模型                          │   │
│  │                                                         │   │
│  │  Layer 1: Conv2D (卷积层) ──► ReLU (激活)                │   │
│  │       │                                                 │   │
│  │       ▼                                                 │   │
│  │  Layer 2: Conv2D (卷积层) ──► BatchNorm (归一化)         │   │
│  │       │                                                 │   │
│  │       ▼                                                 │   │
│  │  Layer 3: MaxPool (池化层)                               │   │
│  │       │                                                 │   │
│  │       ▼                                                 │   │
│  │  ... (更多层) ...                                        │   │
│  │       │                                                 │   │
│  │       ▼                                                 │   │
│  │  Layer N: FullyConnected (全连接层) ──► Softmax          │   │
│  └─────────────────────────────────────────────────────────┘   │
│         │                                                       │
│         ▼                                                       │
│  输出：1000 个类别的概率 (如：猫=0.85, 狗=0.10, ...)               │
│                                                                 │
└─────────────────────────────────────────────────────────────────┘
```

**关键术语解释：**

| 术语                  | 解释                | 类比          |
| ------------------- | ----------------- | ----------- |
| **Layer (层)**       | 网络的基本计算单元         | 工厂的一道工序     |
| **Weight (权重)**     | 层中可学习的参数，决定数据如何变换 | 工序中的工具参数    |
| **Bias (偏置)**       | 层中的额外参数，调整输出偏移    | 工序的基准值      |
| **Blob (数据)**       | 层之间传递的数据          | 工序间的半成品     |
| **Activation (激活)** | 引入非线性，使网络能拟合复杂函数  | 决定是否传递信号    |
| **Forward (前向传播)**  | 输入→输出的计算过程        | 原材料→成品的生产流程 |

### 权重 (Weights)

**什么是权重？**

权重是神经网络中最核心的可学习参数。它们决定了输入数据的每个特征对输出的影响程度。

**直观理解：**

```text
想象你要预测一个人的体重：

体重 = w1 × 身高 + w2 × 年龄 + w3 × 运动量 + bias

其中：
  w1 = 0.5   ← 身高的权重（身高越高，体重越重）
  w2 = 0.1   ← 年龄的权重（年龄影响较小）
  w3 = -0.2  ← 运动量的权重（运动越多，体重可能越轻）
  bias = 30  ← 偏置（基础体重）

权重告诉模型："哪个特征更重要"
```

**在代码中的表示：**

```C++
// NCNN 中权重的存储方式
// 以卷积层为例：

// weight_data: 卷积核权重
// 形状: [num_output, num_input, kernel_h, kernel_w]
//
// 直观解释：
//   num_output: 有多少个不同的"滤波器"（每个学习不同的特征）
//   num_input:  输入有多少个通道
//   kernel_h, kernel_w: 每个滤波器的大小
//
// 示例：3x3 卷积，输入 64 通道，输出 128 通道
// weight_data 大小 = 128 × 64 × 3 × 3 = 73,728 个浮点数
// 内存 = 73,728 × 4 bytes = 294 KB (FP32)
// INT8 量化后 = 73,728 × 1 byte = 72 KB (减少 75%)

class Convolution : public Layer
{
public:
    // 卷积核权重
    Mat weight_data;          // FP32 原始权重
    Mat weight_data_int8_scales;  // 权重量化的 scale 参数
    
    // 卷积参数
    int num_input;            // 输入通道数
    int num_output;           // 输出通道数
    int kernel_w;             // 卷积核宽度
    int kernel_h;             // 卷积核高度
    
    // INT8 量化标记
    int int8_scale_term;      // 是否使用 INT8 推理
};
```

**权重是如何得到的？**

```text
┌─────────────────────────────────────────────────────────────────┐
│                     权重的学习过程                                │
├─────────────────────────────────────────────────────────────────┤
│                                                                 │
│  1. 初始化：权重随机赋值 (通常是小的随机数)                         │
│     weight = random(-0.1, 0.1)                                  │
│                                                                 │
│  2. 前向传播：用当前权重计算输出                                   │
│     output = input * weight + bias                              │
│                                                                 │
│  3. 计算损失：比较输出与真实标签的差距                              │
│     loss = (output - label)^2                                   │
│                                                                 │
│  4. 反向传播：计算梯度（权重应该如何调整）                          │
│     gradient = d(loss) / d(weight)                              │
│                                                                 │
│  5. 更新权重：向减小损失的方向调整                                 │
│     weight = weight - learning_rate * gradient                  │
│                                                                 │
│  6. 重复步骤 2-5，直到损失不再显著下降                             │
│                                                                 │
│  训练完成后，权重就"学会"了如何从输入提取有用的特征                  │
│                                                                 │
└─────────────────────────────────────────────────────────────────┘
```

**权重的值域分布：**

```text
训练好的权重通常集中在 [-1, 1] 范围内：

  频率
   ▲
   │    ╱╲
   │   ╱  ╲
   │  ╱    ╲
   │ ╱      ╲
   │╱        ╲
   └──────────────► 值
   -1    0    1

为什么量化是可行的？
  - 权重范围相对集中 → 容易找到合适的 scale
  - 不需要表示极大/极小值 → 8bit 精度足够
```

### 偏置 (Bias)

**什么是偏置？**

偏置是每个输出通道的一个额外参数，用于调整输出的基准值。

**直观理解：**

```text
线性方程：y = wx + b

  w = 权重（斜率，决定变化的快慢）
  b = 偏置（截距，决定起点在哪里）

示例：温度转换
  摄氏度转华氏度：F = 1.8 × C + 32
  
  1.8 是权重（比例因子）
  32  是偏置（基准偏移）
```

**在代码中的表示：**

```cpp
class Convolution : public Layer
{
public:
    Mat bias_data;            // 偏置，形状 [num_output]
    
    // 每个输出通道一个 bias 值
    // 例如 128 输出通道 → 128 个 bias 值
};
```

**Bias 在量化中的作用：**

```text
在反量化时，bias 用于校准量化误差：

  float32_value = int32_value * scale + bias

bias 的作用：
  - bias_data_size == 0: 无 bias，直接缩放
  - bias_data_size == 1: 全局共用 bias
  - bias_data_size == channels: 每通道独立 bias（精度更高）
```

### 激活函数 (Activation)

**什么是激活函数？**

激活函数为神经网络引入非线性变换，使网络能够拟合复杂的函数关系。没有激活函数，多层网络就等价于单层线性变换。

**常见激活函数对比：**

```text
┌─────────────────────────────────────────────────────────────────┐
│                    常见激活函数                                    │
├─────────────────────────────────────────────────────────────────┤
│                                                                 │
│  1. ReLU (Rectified Linear Unit) - 最常用                        │
│     f(x) = max(0, x)                                            │
│                                                                 │
│     y                                                          │
│     │   ╱                                                      │
│     │  ╱                                                       │
│     │ ╱                                                        │
│     │╱                                                         │
│     └───────────► x                                             │
│     -1   0   1                                                  │
│                                                                 │
│     量化友好：只保留正值，负值截断为 0                           │
│                                                                 │
│  2. Leaky ReLU                                                 │
│     f(x) = x > 0 ? x : slope * x                               │
│     (slope 通常为 0.01)                                         │
│                                                                 │
│     y                                                          │
│     │   ╱                                                      │
│     │  ╱                                                       │
│     │ ╱                                                        │
│     │╱.                                                        │
│     └───────────► x                                             │
│        ╱                                                       │
│       ╱                                                        │
│                                                                 │
│     量化友好：线性分段，易于量化                                │
│                                                                 │
│  3. Sigmoid - 较少用                                           │
│     f(x) = 1 / (1 + e^(-x))                                    │
│                                                                 │
│     y                                                          │
│     │         ─────                                            │
│     │      ╱╱                                                  │
│     │    ╱╱                                                    │
│     │  ╱╱                                                      │
│     │╱╱                                                        │
│     └───────────► x                                             │
│     范围：(0, 1)                                                │
│                                                                 │
│     量化不友好：两端饱和，中间梯度大                            │
│                                                                 │
│  4. Tanh                                                       │
│     f(x) = (e^x - e^(-x)) / (e^x + e^(-x))                     │
│                                                                 │
│     范围：(-1, 1)                                               │
│     量化不友好：类似 Sigmoid，有饱和区                          │
│                                                                 │
│  5. Clip - 限制值域                                            │
│     f(x) = min(max(x, min), max)                               │
│                                                                 │
│     y                                                          │
│     │         ───── max                                        │
│     │      ╱╱                                                  │
│     │    ╱╱                                                    │
│     │  ╱╱                                                      │
│     │╱                                                         │
│     └────── min                                                │
│     └───────────► x                                             │
│                                                                 │
│     量化友好：有限范围，非常适合量化                               │
│                                                                 │
└─────────────────────────────────────────────────────────────────┘
```

**激活函数在量化中的代码实现：**

```cpp
// src/layer/relu.cpp
int ReLU::forward_inplace(Mat& bottom_top_blob, const Option& opt) const
{
    int size = bottom_top_blob.total();
    float* ptr = bottom_top_blob;
    
    for (int i = 0; i < size; i++)
    {
        if (ptr[i] < 0)
            ptr[i] = 0;  // ReLU: 负值置为 0
    }
    
    return 0;
}

// 在 requantize 中的应用
static void requantize(..., int activation_type, ...)
{
    for (int i = 0; i < size; i++)
    {
        float v = *intptr * scale_in + bias;  // 反量化
        
        // 应用激活函数
        if (activation_type == 1) {          // ReLU
            v = v > 0 ? v : 0;
        } else if (activation_type == 2) {   // LeakyReLU
            v = v > 0 ? v : slope * v;
        } else if (activation_type == 3) {   // Clip
            v = std::min(std::max(v, min), max);
        }
        
        *ptr = float2int8(v * scale_out);    // 量化
    }
}
```

### 数据格式与数据类型

**常见数据类型：**

```text
┌─────────────────────────────────────────────────────────────────┐
│                    数据类型对比                                    │
├──────────┬────────┬────────┬──────────┬─────────────────────────┤
│  类型    │ 位数   │ 范围   │ 精度     │ 深度学习中的应用         │
├──────────┼────────┼────────┼──────────┼─────────────────────────┤
│  FP32    │ 32 bit │ ±3.4e38│ ~7 位    │ 训练、默认推理格式       │
│  (float) │        │        │          │                         │
├──────────┼────────┼────────┼──────────┼─────────────────────────┤
│  FP16    │ 16 bit │ ±6.5e4 │ ~3 位    │ GPU 推理、移动端         │
│  (half)  │        │        │          │                         │
├──────────┼────────┼────────┼──────────┼─────────────────────────┤
│  BF16    │ 16 bit │ ±3.4e38│ ~7 位    │ 大模型训练 (Brain Float) │
│  (bfloat)│        │        │          │                         │
├──────────┼────────┼────────┼──────────┼─────────────────────────┤
│  INT8    │ 8 bit  │ -128~127│ 整数    │ 量化推理、嵌入式设备     │
├──────────┼────────┼────────┼──────────┼─────────────────────────┤
│  INT4    │ 4 bit  │ -8~7   │ 整数     │ 极限压缩 (实验性)        │
├──────────┼────────┼────────┼──────────┼─────────────────────────┤
│  INT1    │ 1 bit  │ -1, 1  │ 二值     │ 二值网络 (实验性)        │
└──────────┴────────┴────────┴──────────┴─────────────────────────┘
```

**FP32 内部结构 (IEEE 754)：**

```text
FP32 (32 bits):
┌──────┬───────────┬────────────────────────┐
│ Sign │ Exponent  │        Mantissa        │
│ 1bit │  8 bits   │        23 bits         │
└──────┴───────────┴────────────────────────┘
  ↑          ↑                 ↑
  正负号    指数 (决定范围)     尾数 (决定精度)

示例：0.5 的 FP32 表示
  Sign = 0 (正数)
  Exponent = 126 (偏移后)
  Mantissa = 0
  值 = 1.0 × 2^(126-127) = 1.0 × 2^(-1) = 0.5
```

**为什么量化到 INT8？**

```text
FP32  vs  INT8

FP32:
  ┌────────────────────────────────────────────────┐
  │ 0.12345678  0.98765432  -0.45678901  ...       │
  │ 4 bytes each                                     │
  └────────────────────────────────────────────────┘
  优点：精度高，范围大
  缺点：内存大，计算慢

INT8:
  ┌────────────────────────────────────────────────┐
  │ 16  126  -58  ...                               │
  │ 1 byte each                                      │
  └────────────────────────────────────────────────┘
  优点：内存小 4x，计算快 2-4x
  缺点：精度有损，需要 scale 校准

量化 = 用更少的 bits 近似表示原来的值
```

### 张量 (Tensor) 与 Blob

**什么是张量？**

张量是多维数组，是神经网络中数据的基本表示形式。

```text
┌─────────────────────────────────────────────────────────────────┐
│                    张量维度示例                                    │
├─────────────────────────────────────────────────────────────────┤
│                                                                 │
│  0D (标量):  单个值                                             │
│    3.14                                                         │
│                                                                 │
│  1D (向量):  一维数组                                           │
│    [1.0, 2.0, 3.0, 4.0]    形状: [4]                            │
│                                                                 │
│  2D (矩阵):  二维数组                                           │
│    [[1.0, 2.0, 3.0],        形状: [2, 3]                        │
│     [4.0, 5.0, 6.0]]                                           │
│     行数=2  列数=3                                               │
│                                                                 │
│  3D (张量):  三维数组（卷积特征图）                               │
│    形状: [channels, height, width]                              │
│                                                                 │
│    Channel 0:  [[1,2,3],    Channel 1:  [[7,8,9],               │
│                  [4,5,6],                  [10,11,12]]           │
│                  [7,8,9]]                                       │
│                                                                 │
│    通道数=2, 高=3, 宽=3     形状: [2, 3, 3]                     │
│    总元素 = 2×3×3 = 18                                          │
│                                                                 │
│  4D (批量):  四维数组（一批图片）                                 │
│    形状: [batch, channels, height, width]                       │
│                                                                 │
│    Batch 0:  [2, 3, 3] 的 3D 张量                               │
│    Batch 1:  [2, 3, 3] 的 3D 张量                               │
│                                                                 │
│    批量大小=2, 通道=2, 高=3, 宽=3   形状: [2, 2, 3, 3]          │
│    总元素 = 2×2×3×3 = 36                                        │
│                                                                 │
└─────────────────────────────────────────────────────────────────┘
```

**NCNN 中的 Mat (Blob)：**

```cpp
// src/mat.h
class Mat
{
public:
    // 数据指针
    void* data;
    
    // 维度信息
    int dims;           // 维度数 (1, 2, 或 3)
    int w;              // 宽度 (最内层维度)
    int h;              // 高度 (第二层维度)
    int c;              // 通道数 (最外层维度)
    
    // 内存布局
    size_t elemsize;    // 每个元素的大小 (FP32=4, INT8=1)
    
    // 便捷访问
    float* row(int y);  // 获取第 y 行
    float* channel(int z);  // 获取第 z 个通道
    
    // 元素总数
    int total() const;  // w * h * c
};

// 创建不同维度的 Mat
Mat m1(128);           // 1D: [128], 内存 = 128 * 4 = 512 bytes
Mat m2(64, 32);        // 2D: [64, 32], 内存 = 64*32*4 = 8192 bytes
Mat m3(32, 32, 64);    // 3D: [32, 32, 64], 内存 = 32*32*64*4 = 262144 bytes

// 访问元素
Mat m(4, 4);
m.row(0)[0] = 1.0f;         // 第 0 行第 0 列
m.channel(0).row(0)[0];     // 第 0 通道第 0 行第 0 列

// INT8 Mat
Mat int8_m(32, 32, 64, (size_t)1u);  // elemsize=1 (INT8)
int8_m.channel(0).row<signed char>(0)[0] = 127;
```

**Blob 在网络中的作用：**

```text
┌─────────────────────────────────────────────────────────────────┐
│                  Blob 数据流示例                                   │
├─────────────────────────────────────────────────────────────────┤
│                                                                 │
│  输入图片: 224×224 RGB                                          │
│    Blob: [3, 224, 224]  (3 通道，224×224)                       │
│    内存: 3 × 224 × 224 × 4 = 602 KB (FP32)                      │
│         │                                                       │
│         ▼                                                       │
│  Conv1 (32 filters, 3×3):                                      │
│    Blob: [32, 222, 222]  (32 通道，222×222)                     │
│    内存: 32 × 222 × 222 × 4 = 6.3 MB (FP32)                     │
│         │                                                       │
│         ▼                                                       │
│  ReLU (原地计算):                                               │
│    Blob: [32, 222, 222]  (形状不变)                             │
│    内存: 6.3 MB (复用，无需额外分配)                             │
│         │                                                       │
│         ▼                                                       │
│  Pool (2×2, stride 2):                                         │
│    Blob: [32, 111, 111]  (宽高减半)                             │
│    内存: 32 × 111 × 111 × 4 = 1.6 MB (FP32)                     │
│         │                                                       │
│         ▼                                                       │
│  ...                                                            │
│         │                                                       │
│         ▼                                                       │
│  Output: [1000]  (1000 个类别概率)                              │
│    内存: 1000 × 4 = 4 KB (FP32)                                 │
│                                                                 │
└─────────────────────────────────────────────────────────────────┘
```

### 卷积运算详解

**什么是卷积？**

卷积是卷积神经网络 (CNN) 的核心操作。它使用一个小的"滤波器" (kernel/filter) 在输入数据上滑动，计算局部区域的加权和。

**直观理解：**

```text
想象你在用放大镜扫描图片：

输入图片 (5×5)              卷积核 (3×3)
┌──────────────┐           ┌─────────┐
│ 1  2  3  4  5│           │ 1  0 -1 │  这个滤波器会检测
│ 6  7  8  9 10│           │ 1  0 -1 │  垂直边缘
│11 12 13 14 15│  ◄──────► │ 1  0 -1 │
│16 17 18 19 20│           └─────────┘
│21 22 23 24 25│
└──────────────┘

滤波器在图片上滑动，每次计算：
  输出值 = 对应位置相乘后求和

位置 (0,0) 的输出：
  1×1 + 2×0 + 3×(-1) + 
  6×1 + 7×0 + 8×(-1) + 
  11×1 + 12×0 + 13×(-1)
  = 1 + 0 - 3 + 6 + 0 - 8 + 11 + 0 - 13
  = -6
```

**卷积计算过程：**

```text
┌─────────────────────────────────────────────────────────────────┐
│                    卷积计算详细流程                                │
├─────────────────────────────────────────────────────────────────┤
│                                                                 │
│  输入: [C_in, H_in, W_in]                                       │
│  卷积核: [C_out, C_in, K_h, K_w]                               │
│  输出: [C_out, H_out, W_out]                                    │
│                                                                 │
│  计算步骤:                                                      │
│                                                                 │
│  1. 对于每个输出通道 out (0 到 C_out-1):                         │
│     a. 初始化输出为 0                                           │
│     b. 对于每个输入通道 in (0 到 C_in-1):                        │
│        i.   取输入通道 in 的二维切片                              │
│        ii.  取卷积核 [out][in] 的二维切片                        │
│        iii. 在输入切片上滑动卷积核                               │
│        iv.  对每个位置，计算对应元素相乘后求和                    │
│        v.   将结果加到输出通道 out 上                            │
│     c. 加上偏置 bias[out]                                       │
│     d. 应用激活函数 (如 ReLU)                                   │
│                                                                 │
│  公式:                                                          │
│    Output[out][y][x] = bias[out] +                              │
│      sum over in, ky, kx:                                       │
│        Input[in][y*stride_h+ky][x*stride_w+kx] ×               │
│        Weight[out][in][ky][kx]                                  │
│                                                                 │
│  输出尺寸:                                                      │
│    H_out = (H_in - K_h + 2*padding_h) / stride_h + 1           │
│    W_out = (W_in - K_w + 2*padding_w) / stride_w + 1           │
│                                                                 │
└─────────────────────────────────────────────────────────────────┘
```

**卷积的代码实现：**

```cpp
// 简化的卷积实现 (伪代码)
void convolution_2d(
    const float* input,    // [C_in, H_in, W_in]
    const float* weight,   // [C_out, C_in, K_h, K_w]
    const float* bias,     // [C_out]
    float* output,         // [C_out, H_out, W_out]
    int C_in, int C_out,   // 输入输出通道数
    int H_in, int W_in,    // 输入宽高
    int K_h, int K_w,      // 卷积核大小
    int stride, int padding // 步长和填充
)
{
    int H_out = (H_in + 2*padding - K_h) / stride + 1;
    int W_out = (W_in + 2*padding - K_w) / stride + 1;
    
    // 遍历每个输出通道
    for (int out = 0; out < C_out; out++)
    {
        // 初始化输出
        for (int y = 0; y < H_out; y++)
        {
            for (int x = 0; x < W_out; x++)
            {
                float sum = 0.0f;
                
                // 遍历每个输入通道
                for (int in = 0; in < C_in; in++)
                {
                    // 遍历卷积核
                    for (int ky = 0; ky < K_h; ky++)
                    {
                        for (int kx = 0; kx < K_w; kx++)
                        {
                            int iy = y * stride + ky - padding;
                            int ix = x * stride + kx - padding;
                            
                            if (iy >= 0 && iy < H_in && ix >= 0 && ix < W_in)
                            {
                                sum += input[in * H_in * W_in + iy * W_in + ix] *
                                       weight[out * C_in * K_h * K_w + in * K_h * K_w + ky * K_w + kx];
                            }
                        }
                    }
                }
                
                output[out * H_out * W_out + y * W_out + x] = sum + bias[out];
            }
        }
    }
}
```

**卷积中的 INT8 计算：**

```text
FP32 卷积:
  output = sum(input_FP32 × weight_FP32) + bias_FP32

INT8 卷积:
  output_INT32 = sum(input_INT8 × weight_INT8) + bias_INT32
  output_FP32 = output_INT32 × scale_output + bias_FP32

为什么输出是 INT32？
  - INT8 × INT8 = INT16 (两数相乘可能超出 INT8 范围)
  - 累加多个 INT16 可能溢出，所以用 INT32 存储
  - 例如 3×3 卷积: 9 个 INT8×INT8 累加，最大可能值 9 × 127² = 145,281
    超过了 INT16 的范围 32767

量化卷积的流程:
  1. 输入 INT8 blob × 权重 INT8 → INT32 累加
  2. INT32 × scale (反量化) → FP32
  3. 加 bias (FP32)
  4. 激活函数 (如 ReLU)
  5. (如果下一层也是 INT8) 再量化到 INT8
```

### 量化基础知识

**为什么要量化？**

```text
┌─────────────────────────────────────────────────────────────────┐
│                    量化的动机                                      │
├─────────────────────────────────────────────────────────────────┤
│                                                                 │
│  1. 内存减少                                                    │
│     FP32 模型: 100 MB                                           │
│     INT8 模型: 25 MB (减少 75%)                                 │
│     意义: 模型可以加载到内存受限的设备上                         │
│                                                                 │
│  2. 计算加速                                                    │
│     INT8 乘法: 1 个时钟周期                                     │
│     FP32 乘法: 3-4 个时钟周期                                   │
│     意义: 推理速度提升 2-4 倍                                    │
│                                                                 │
│  3. 功耗降低                                                    │
│     整数运算比浮点运算功耗低                                    │
│     意义: 移动设备电池续航更长                                   │
│                                                                 │
│  4. 带宽减少                                                    │
│     数据传输量减少 75%                                          │
│     意义: 内存带宽不再是瓶颈                                    │
│                                                                 │
└─────────────────────────────────────────────────────────────────┘
```

**量化的本质：**

```text
量化 = 用更少的 bits 近似表示浮点数

类比：用尺子测量长度

FP32: 精度 0.001 mm 的尺子
  测量 12.345678 mm
  记录: 12.345678 mm

INT8: 精度 0.1 mm 的尺子
  测量 12.345678 mm
  记录: 12.3 mm (损失了精度，但"够用")

量化就是找一个"合适的尺子" (scale)

如果数据范围是 [-0.5, 0.5]:
  scale = 127 / 0.5 = 254
  
  FP32 值     INT8 值     反量化回 FP32    误差
  0.500  →    127      →   0.500       0.000
  0.300  →     76      →   0.299       0.001
  0.000  →      0      →   0.000       0.000
  -0.200 →    -51      →   -0.201      0.001
  -0.500 →   -127      →   -0.500      0.000

误差很小，但模型通常能容忍这种精度损失
```

***

## 概述

NCNN 支持 **INT8 量化推理**，将原本 32 位浮点数 (FP32) 计算转换为 8 位整数 (INT8) 计算，从而：

| 指标   | FP32    | INT8   | 提升         |
| ---- | ------- | ------ | ---------- |
| 内存占用 | 4 bytes | 1 byte | **4倍减少**   |
| 计算速度 | 基准      | 2-4倍   | **2-4倍加速** |
| 精度损失 | 无       | 约 1-2% | **可接受**    |

***

## 量化原理

### 基本公式

**量化 (FP32 → INT8):**

```
int8_value = round(float32_value * scale)
```

**反量化 (INT32 → FP32):**

```
float32_value = int32_value * scale + bias
```

### Scale 计算

Scale 决定了量化的精度：

```
scale = 127 / max(abs(data))
```

**示例：**

```
假设权重的最大值是 0.5：
  scale = 127 / 0.5 = 254

量化过程：
  FP32 值 0.5  →  round(0.5 * 254) = 127  (INT8 最大值)
  FP32 值 0.3  →  round(0.3 * 254) = 76
  FP32 值 -0.2 →  round(-0.2 * 254) = -51
  FP32 值 0.0  →  round(0.0 * 254) = 0

反量化过程：
  INT8 值 127  →  127 * (1/254) = 0.5
  INT8 值 76   →  76 * (1/254) ≈ 0.299
```

### Scale 策略

| 策略              | 说明                    | 优点     | 缺点   |
| --------------- | --------------------- | ------ | ---- |
| **Per-tensor**  | 整个 tensor 共用一个 scale  | 简单，存储少 | 精度较低 |
| **Per-channel** | 每个 channel 有独立的 scale | 精度高    | 存储多  |

```
Per-tensor:  scale_data_size = 1
             例如: [0.0234567]

Per-channel: scale_data_size = channels
             例如: [0.0123, 0.0234, 0.0345, 0.0456]
```

***

## 代码文件结构

```
NCNN 量化代码结构:

src/layer/
├── quantize.cpp              # 量化层 (FP32 → INT8) 基础实现
├── quantize.h
├── dequantize.cpp            # 反量化层 (INT32 → FP32) 基础实现
├── dequantize.h
├── requantize.cpp            # 重新量化层 (INT32 → INT8 + 激活) 基础实现
├── requantize.h
│
├── arm/                      # ARM 平台 SIMD 优化
│   ├── quantize_arm.cpp      # ARM NEON 量化优化
│   └── dequantize_arm.cpp    # ARM NEON 反量化优化
│
├── x86/                      # x86 平台 SIMD 优化
│   ├── quantize_x86.cpp      # SSE/AVX 量化优化
│   └── dequantize_x86.cpp    # SSE/AVX 反量化优化
│
└── vulkan/                   # GPU 实现
    ├── shader/
    │   ├── quantize.comp     # Vulkan 计算着色器 - 量化
    │   ├── dequantize.comp   # Vulkan 计算着色器 - 反量化
    │   └── requantize.comp   # Vulkan 计算着色器 - 重新量化
    └── ...

tools/quantize/
├── ncnn2int8.cpp             # 模型量化工具 (FP32 模型 → INT8 模型)
└── ncnn2table.cpp            # 校准表生成工具 (收集 activation scale)

mat.cpp                       # 提供便捷 API: quantize_to_int8(), dequantize_from_int8()
```

***

## 校准表生成工具 - ncnn2table

**文件:** `tools/quantize/ncnn2table.cpp`

**功能:** 通过分析校准数据集的激活值分布，为每个 blob 和权重计算量化 scale

**使用方式:**

```bash
# 使用图片校准
ncnn2table model.param model.bin filelist.txt calibration.table \
  mean=[104.0,117.0,123.0] norm=[1.0,1.0,1.0] shape=[227,227,3] pixel=BGR method=kl

# 使用 npy 数据校准
ncnn2table model.param model.bin filelist.txt calibration.table \
  shape=[227,227,3] method=kl type=1
```

**参数说明:**

| 参数     | 说明   | 示例                                      |
| ------ | ---- | --------------------------------------- |
| mean   | 均值减法 | `[104.0,117.0,123.0]`                   |
| norm   | 归一化  | `[1.0,1.0,1.0]` 或 `[0.017,0.017,0.017]` |
| shape  | 输入形状 | `[w,h,c]` 或 `[w,h]`                     |
| pixel  | 像素格式 | `RGB/BGR/GRAY/RGBA/BGRA`                |
| method | 校准方法 | `kl/aciq/eq`                            |
| thread | 线程数  | `8`                                     |
| type   | 输入类型 | `0:image` 或 `1:npy`                     |

### 三种校准方法详解

```
┌─────────────────────────────────────────────────────────────────────────┐
│                    校准方法对比                                           │
├─────────────────────────────────────────────────────────────────────────┤
│                                                                         │
│  1. KL (Kullback-Leibler divergence)                                    │
│     ├── 原理: 最小化 FP32 分布与 INT8 分布之间的 KL 散度                  │
│     ├── 优点: 精度高，适合非均匀分布                                      │
│     ├── 缺点: 速度慢，需要构建直方图                                      │
│     └── 应用: TensorRT 也使用类似方法                                    │
│                                                                         │
│  2. ACIQ (Activation Clipped Information Quantization)                  │
│     ├── 原理: 假设数据服从高斯分布，计算最优裁剪阈值                       │
│     ├── 优点: 速度快，计算简单                                            │
│     ├── 缺点: 精度略低于 KL，依赖高斯假设                                 │
│     └── 公式: threshold = alpha * std                                   │
│                                                                         │
│  3. EQ (Equalization)                                                   │
│     ├── 原理: 先用 KL 找初始 scale，再通过余弦相似度搜索最优              │
│     ├── 优点: 精度最高                                                   │
│     ├── 缺点: 速度最慢，需要多次前向传播                                  │
│     └── 搜索: 在 [0.5*scale, 2.0*scale] 范围内搜索 100 步               │
│                                                                         │
└─────────────────────────────────────────────────────────────────────────┘
```

### 1. KL 散度校准

**核心流程:**

```
┌─────────────────────────────────────────────────────────────────┐
│                     KL 校准流程                                   │
├─────────────────────────────────────────────────────────────────┤
│                                                                 │
│  步骤 1: 计算权重 scale (per-output-channel)                     │
│    for 每个卷积层:                                               │
│      for 每个输出通道:                                           │
│        absmax = max(abs(weight_channel))                        │
│        if Winograd 3x3:                                         │
│          scale = 31 / absmax  ← 6bit 量化                       │
│        else:                                                    │
│          scale = 127 / absmax  ← 8bit 量化                      │
│                                                                 │
│  步骤 2: 收集激活值统计信息 (遍历校准数据集)                       │
│    for 每张图片:                                                 │
│      推理模型，获取每个 blob 输出                                │
│      absmax_blob = max(max(abs(out)))  ← 全局最大绝对值          │
│                                                                 │
│  步骤 3: 构建直方图 (2048 bins)                                  │
│    for 每张图片:                                                 │
│      for 每个元素值 v:                                           │
│        bin = floor(abs(v) / absmax * 2048)                      │
│        histogram[bin] += 1                                      │
│                                                                 │
│  步骤 4: 用 KL 散度找最优阈值                                    │
│    normalize histogram → 概率分布 P                             │
│                                                                 │
│    for threshold in [128, 2048]:                                │
│      P_clip = P[0:threshold]  (裁剪分布)                        │
│      P_quant = quantize(P_clip, 128 bins)  (量化分布)           │
│      P_expand = expand(P_quant, threshold)  (扩展分布)          │
│                                                                 │
│      KL = sum(P_clip * log(P_clip / P_expand))                 │
│                                                                 │
│      if KL < min_KL:                                            │
│        best_threshold = threshold                               │
│                                                                 │
│    final_threshold = (best_threshold + 0.5) * absmax / 2048    │
│    final_scale = 127 / final_threshold                          │
│                                                                 │
│  步骤 5: 保存校准表                                              │
│    layer_param_0: scale1 scale2 ...  (权重 scale)               │
│    layer_name: scale               (激活值 scale)               │
│                                                                 │
└─────────────────────────────────────────────────────────────────┘
```

**KL 散度核心代码:**

```cpp
static float compute_kl_divergence(const std::vector<float>& a, const std::vector<float>& b)
{
    // KL(P || Q) = sum(P[i] * log(P[i] / Q[i]))
    // 衡量分布 P 和 Q 之间的差异
    float result = 0;
    for (size_t i = 0; i < a.size(); i++)
    {
        result += a[i] * log(a[i] / b[i]);
    }
    return result;
}

// 搜索最优阈值
const int target_bin = 128;  // INT8 量化后 128 个 bin (正半轴)
for (int threshold = target_bin; threshold < num_histogram_bins; threshold++)
{
    // 1. 裁剪原始分布
    std::vector<float> clip_distribution(threshold, kl_eps);
    for (int j = 0; j < threshold; j++)
        clip_distribution[j] += histogram_normed[j];
    // 将超出 threshold 的概率累积到最后一个 bin
    for (int j = threshold; j < num_histogram_bins; j++)
        clip_distribution[threshold - 1] += histogram_normed[j];

    // 2. 量化到 128 bins (模拟 INT8 量化效果)
    const float num_per_bin = (float)threshold / target_bin;
    std::vector<float> quantize_distribution(target_bin, 0.f);
    // ... 按区间平均分配概率

    // 3. 扩展回 threshold bins
    std::vector<float> expand_distribution(threshold, kl_eps);
    // ... 将量化分布扩展回原始维度

    // 4. 计算 KL 散度
    const float kl_divergence = compute_kl_divergence(clip_distribution, expand_distribution);
    
    // 5. 记录最小 KL
    if (kl_divergence < min_kl_divergence)
    {
        min_kl_divergence = kl_divergence;
        target_threshold = threshold;
    }
}
```

**为什么 Winograd 3x3 用 6bit 量化?**

```
Winograd F(2x2, 3x3) 算法会将权重转换到 Winograd 域:
  G * W * G^T

转换后权重的值域会扩大约 4 倍，如果使用 8bit 量化:
  原始值 127 → Winograd 域 ~508 → 溢出 INT8 范围

因此使用 6bit 量化 (范围 -31 到 31):
  scale = 31 / absmax  (而不是 127 / absmax)
  为 Winograd 转换留出足够的动态范围
```

### 2. ACIQ 校准

**原理:**

```
假设激活值服从高斯分布 N(0, σ^2)，最优裁剪阈值为:

  threshold = alpha * σ

其中:
  σ = absmax * 2 * gaussian_const / sqrt(2 * log(N))
  gaussian_const = 0.5 * 0.35 * (1 + sqrt(π * ln(4))) ≈ 0.5887
  alpha = 3.924 (对于 8bit 量化)
  N = 元素总数
```

**核心代码:**

```cpp
static float compute_aciq_gaussian_clip(float absmax, int N, int num_bits = 8)
{
    // 预计算的 alpha 值 (不同 bit 宽度的最优裁剪系数)
    const float alpha_gaussian[8] = {
        0, 1.71063519, 2.15159277, 2.55913646, 
        2.93620062, 3.28691474, 3.6151146, 3.92403714
    };

    // 高斯分布常数
    const double gaussian_const = (0.5 * 0.35) * (1 + sqrt(3.14159265358979323846 * log(4)));

    // 估计标准差
    double std = (absmax * 2 * gaussian_const) / sqrt(2 * log(N));

    // 最优裁剪阈值
    return (float)(alpha_gaussian[num_bits - 1] * std);
}
```

### 3. EQ 校准

**原理:**

```
Equalization 通过搜索使量化输出与 FP32 输出最相似的 scale。

步骤:
1. 用 KL 找初始 scale
2. 在 [0.5*scale, 2.0*scale] 范围内搜索
3. 对每个候选 scale:
   a. 用 INT8 推理得到 out_int8
   b. 与 FP32 输出 out 计算余弦相似度
   c. 选择相似度最高的 scale
```

**核心代码:**

```cpp
// 余弦相似度计算
static float cosine_similarity(const ncnn::Mat& a, const ncnn::Mat& b)
{
    // sim = (A · B) / (|A| * |B|)
    float sa = 0, sb = 0, sum = 0;
    for (int p = 0; p < channels; p++)
    {
        for (int i = 0; i < size; i++)
        {
            sa += a[i] * a[i];      // |A|^2
            sb += b[i] * b[i];      // |B|^2
            sum += a[i] * b[i];     // A · B
        }
    }
    return sum / sqrt(sa) / sqrt(sb);
}

// 搜索最优 scale
for (int k = 0; k < search_steps; k++)
{
    ncnn::Mat new_scale = scale.clone();
    new_scale[j] = scale_lower + k * scale_step;  // 候选 scale

    // INT8 推理
    layer_int8->load_model(weights + new_scale);
    layer_int8->forward(in, out_int8);

    // 计算相似度
    sims[k] = cosine_similarity(out, out_int8);
}

// 选择相似度最高的 scale
for (int k = 0; k < search_steps; k++)
{
    if (max_avgsim < avgsims[k])
    {
        max_avgsim = avgsims[k];
        best_scale = scale_lower + k * scale_step;
    }
}
```

**校准表格式示例:**

```
conv1_param_0 152.345678 148.234567 155.123456 ...  (输出通道权重 scale)
conv2_param_0 160.456789 162.345678 ...
conv1 25.123456  (输入 blob scale)
conv2 18.234567
```

***

## 量化 API

### quantize\_to\_int8

**定义:** `src/mat.cpp`

**功能:** 将 FP32 Mat 量化为 INT8 Mat

**函数签名:**

```cpp
int quantize_to_int8(const Mat& src, Mat& dst, const Mat& scale_data, const Option& opt);
```

**参数:**

| 参数          | 说明                                  |
| ----------- | ----------------------------------- |
| src         | 输入 FP32 数据                          |
| dst         | 输出 INT8 数据                          |
| scale\_data | 量化 scale (per-tensor 或 per-channel) |
| opt         | 选项 (线程数等)                           |

**使用示例:**

```cpp
// Per-tensor 量化
ncnn::Mat scale(1);
scale[0] = 127.0f / max_abs_value;

ncnn::Mat int8_data(src.w);
ncnn::quantize_to_int8(src, int8_data, scale, opt);

// Per-channel 量化
ncnn::Mat scale(channels);
for (int q = 0; q < channels; q++)
{
    float absmax = compute_absmax(src.channel(q));
    scale[q] = 127.0f / absmax;
}

ncnn::Mat int8_data(src.w, src.h, src.c);
ncnn::quantize_to_int8(src, int8_data, scale, opt);
```

### dequantize\_from\_int8

**定义:** `src/mat.cpp`

**功能:** 将 INT8 Mat 反量化为 FP32 Mat

**函数签名:**

```cpp
int dequantize_from_int8(const Mat& src, Mat& dst, const Mat& scale_data, const Option& opt);
```

**使用示例:**

```cpp
ncnn::Mat fp32_data(int8_data.w, int8_data.h, int8_data.c);
ncnn::dequantize_from_int8(int8_data, fp32_data, scale_data, opt);
```

***

## 核心量化层

### Quantize (量化层)

**文件:** `src/layer/quantize.cpp`

**功能:** 将 FP32 浮点数据量化为 INT8 整型数据

**量化公式:**

```
int8_value = round(float32_value * scale)
截断范围: [-127, 127]
```

**核心代码:**

```cpp
// 单值量化
static inline signed char float2int8(float v)
{
    int int32 = static_cast<int>(round(v));
    if (int32 > 127) return 127;      // 上界截断
    if (int32 < -127) return -127;    // 下界截断
    return (signed char)int32;
}

// 批量量化
static void quantize(const float* ptr, signed char* s8ptr, float scale, int size)
{
    for (int i = 0; i < size; i++)
    {
        *s8ptr = float2int8(*ptr * scale);
        ptr++;
        s8ptr++;
    }
}
```

**数据流向:**

```
FP32 数据 ───► 乘以 scale ───► round() 取整 ───► 截断到 [-127, 127] ──► INT8 数据
```

**支持维度:**

- 1D: `[128]` → per-tensor 量化
- 2D: `[256, 64]` → per-row 量化
- 3D: `[64, 64, 32]` → per-channel 量化

***

### Dequantize (反量化层)

**文件:** `src/layer/dequantize.cpp`

**功能:** 将 INT32 整型数据反量化为 FP32 浮点数据

**为什么输入是 INT32？**
因为卷积/全连接层的 INT8 计算结果通常累加为 INT32（防止溢出），需要先将 INT32 结果反量化回 FP32。

**反量化公式:**

```
float32_value = int32_value * scale + bias
```

**Bias 的作用:**

```
在量化计算中，由于量化误差，需要加上 bias 来校准结果。

三种情况:
  - bias_data_size == 0: 无 bias，直接返回 int32 * scale
  - bias_data_size == 1: 全局共用 bias
  - bias_data_size == channels: 每通道独立 bias（精度更高）
```

**核心代码:**

```cpp
static void dequantize(const int* intptr, float* ptr, float scale, float bias, int size)
{
    for (int i = 0; i < size; i++)
    {
        *ptr = *intptr * scale + bias;
        intptr++;
        ptr++;
    }
}
```

***

### Requantize (重新量化层)

**文件:** `src/layer/requantize.cpp`

**功能:** 将 INT32 数据先反量化为 FP32，再量化为新的 INT8 数据

**为什么需要 Requantize？**

在 INT8 推理中，连续的卷积层之间需要传递 INT8 数据：

```
Conv1(INT8) → INT32(累加) → Dequantize → FP32 → Activation → Quantize → INT8 → Conv2(INT8)
```

为了性能，将 Dequantize + Activation + Quantize 融合为一个 Requantize 操作。

**Requantize 公式:**

```
步骤1: float_temp = int32_value * scale_in + bias
步骤2: float_activated = activation(float_temp)    // 可选激活函数
步骤3: int8_value = round(float_activated * scale_out)
```

**支持的激活函数:**

```
activation_type = 0: None (无激活函数)
activation_type = 1: ReLU (max(0, x))
activation_type = 2: Leaky ReLU (x > 0 ? x : slope * x)
activation_type = 3: Clip (min(max(x, min), max))
```

**核心代码:**

```cpp
static void requantize(const int* intptr, signed char* ptr, 
                       float scale_in, float bias, float scale_out, 
                       int activation_type, const Mat& activation_params, int size)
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
```

***

## 各算子量化详解

以下逐一展示 NCNN 中每个算子是如何被量化的。量化工具位于 `tools/quantize/ncnn2int8.cpp`。

### 1. Convolution (标准卷积)

**函数:** `NetQuantize::quantize_convolution()`

**量化对象:** 卷积核权重 (weight\_data)

**权重形状:**

```
原始形状: [num_output, num_input, kernel_h, kernel_w]
Reshape后: [num_output, num_input * kernel_h * kernel_w]  (二维便于量化)
```

**量化步骤:**

```
┌─────────────────────────────────────────────────────────────────┐
│                     Convolution 量化流程                          │
├─────────────────────────────────────────────────────────────────┤
│                                                                 │
│  输入:                                                          │
│    - bottom_blob_int8_scales:  输入 blob 的 scale (per-channel) │
│    - weight_data_int8_scales:  权重的 scale (per-output-channel)│
│                                                                 │
│  步骤 1: 计算卷积核参数                                           │
│    maxk = kernel_w * kernel_h                                   │
│    num_input = weight_data_size / num_output / maxk             │
│                                                                 │
│  步骤 2: Reshape 权重                                            │
│    weight_data: [weight_data_size]                              │
│         ↓                                                       │
│    weight_data_r2: [maxk, num_input, num_output]                │
│                                                                 │
│  步骤 3: 量化权重                                                │
│    for 每个输出通道 out:                                         │
│      weight_data_r2[:, :, out] * weight_data_int8_scales[out]   │
│      → round() → 截断 [-127,127] → INT8                         │
│                                                                 │
│  步骤 4: 保存量化结果                                            │
│    convolution->weight_data = INT8 权重 (reshaped 回 1D)         │
│    convolution->int8_scale_term = 2                             │
│    convolution->weight_data_int8_scales = weight scales         │
│    convolution->bottom_blob_int8_scales = blob scales           │
│                                                                 │
│  输出:                                                          │
│    - 量化后的 INT8 权重                                          │
│    - 量化参数保存到模型文件                                       │
│                                                                 │
└─────────────────────────────────────────────────────────────────┘
```

**代码示例:**

```cpp
// 计算卷积核参数
const int maxk = convolution->kernel_w * convolution->kernel_h;
const int num_input = convolution->weight_data_size / convolution->num_output / maxk;

// Reshape 为 [maxk, num_input, num_output]
ncnn::Mat weight_data_r2 = convolution->weight_data.reshape(maxk, num_input, convolution->num_output);

// 量化: FP32 → INT8 (per-output-channel)
ncnn::Mat weight_data_int8;
ncnn::quantize_to_int8(weight_data_r2, weight_data_int8, weight_data_int8_scales, opt_q);

// 保存结果
convolution->weight_data = weight_data_int8.reshape(convolution->weight_data_size);
convolution->int8_scale_term = 2;
convolution->weight_data_int8_scales = weight_data_int8_scales;
convolution->bottom_blob_int8_scales = bottom_blob_int8_scales;
```

**Scale 使用方式 (推理时):**

```
输入 INT8 blob (scale_blob) → Conv INT8 权重 (scale_weight) → INT32 输出
INT32 输出 × (1/scale_blob) × (1/scale_weight) → 反量化回 FP32
```

***

### 2. ConvolutionDepthWise (深度可分离卷积)

**函数:** `NetQuantize::quantize_convolutiondepthwise()`

**量化对象:** 分组卷积核权重 (weight\_data)

**权重形状:**

```
原始形状: [group, channel_per_group, channel_per_group, kernel_h, kernel_w]
按 group 分别量化
```

**量化步骤:**

```
┌─────────────────────────────────────────────────────────────────┐
│               ConvolutionDepthWise 量化流程                       │
├─────────────────────────────────────────────────────────────────┤
│                                                                 │
│  输入:                                                          │
│    - bottom_blob_int8_scales:  输入 blob 的 scale (per-group)   │
│    - weight_data_int8_scales:  权重的 scale (per-group)         │
│                                                                 │
│  特点: 按 group 分别量化                                          │
│                                                                 │
│  步骤 1: 计算每个 group 的权重大小                                 │
│    weight_data_size_g = weight_data_size / group                │
│                                                                 │
│  步骤 2: 逐 group 量化                                           │
│    for g in range(group):                                       │
│      weight_data_g = weight_data[g * size_g : (g+1) * size_g]   │
│      scale_g = weight_data_int8_scales[g]                       │
│      int8_weight_data_g = quantize(weight_data_g, scale_g)      │
│                                                                 │
│  步骤 3: 保存量化结果                                            │
│    convdw->weight_data = INT8 权重                              │
│    convdw->int8_scale_term = 1                                  │
│    convdw->weight_data_int8_scales = weight scales              │
│    convdw->bottom_blob_int8_scales = blob scales                │
│                                                                 │
└─────────────────────────────────────────────────────────────────┘
```

**代码示例:**

```cpp
ncnn::Mat int8_weight_data(convdw->weight_data_size, (size_t)1u);

const int weight_data_size_g = convdw->weight_data_size / convdw->group;

// 逐 group 量化
for (int g = 0; g < convdw->group; g++)
{
    const ncnn::Mat weight_data_g = convdw->weight_data.range(weight_data_size_g * g, weight_data_size_g);
    ncnn::Mat int8_weight_data_g = int8_weight_data.range(weight_data_size_g * g, weight_data_size_g);
    const ncnn::Mat weight_data_int8_scales_g = weight_data_int8_scales.range(g, 1);
    
    ncnn::quantize_to_int8(weight_data_g, int8_weight_data_g, weight_data_int8_scales_g, opt_q);
}

convdw->weight_data = int8_weight_data;
convdw->int8_scale_term = 1;  // 注意：这里是 1，不是 2
convdw->weight_data_int8_scales = weight_data_int8_scales;
convdw->bottom_blob_int8_scales = bottom_blob_int8_scales;
```

**与 Convolution 的区别:**

| 特性                | Convolution        | ConvolutionDepthWise |
| ----------------- | ------------------ | -------------------- |
| int8\_scale\_term | 2                  | 1                    |
| 量化方式              | per-output-channel | per-group            |
| weight scale 数量   | num\_output        | group                |

***

### 3. InnerProduct (全连接层)

**函数:** `NetQuantize::quantize_innerproduct()`

**量化对象:** 全连接层权重 (weight\_data)

**权重形状:**

```
原始形状: [num_output, num_input]
Reshape后: [num_output, num_input]  (保持二维)
```

**量化步骤:**

```
┌─────────────────────────────────────────────────────────────────┐
│                  InnerProduct 量化流程                            │
├─────────────────────────────────────────────────────────────────┤
│                                                                 │
│  输入:                                                          │
│    - bottom_blob_int8_scales:  输入 blob 的 scale (per-tensor)  │
│    - weight_data_int8_scales:  权重的 scale (per-output-neuron) │
│                                                                 │
│  步骤 1: 计算输入维度                                             │
│    num_input = weight_data_size / num_output                    │
│                                                                 │
│  步骤 2: Reshape 权重                                            │
│    weight_data: [weight_data_size]                              │
│         ↓                                                       │
│    weight_data_r2: [num_input, num_output]                      │
│                                                                 │
│  步骤 3: 量化权重                                                │
│    for 每个输出神经元 out:                                       │
│      weight_data_r2[:, out] * weight_data_int8_scales[out]      │
│      → round() → 截断 [-127,127] → INT8                         │
│                                                                 │
│  步骤 4: 保存量化结果                                            │
│    fc->weight_data = INT8 权重                                   │
│    fc->int8_scale_term = 2                                      │
│    fc->weight_data_int8_scales = weight scales                  │
│    fc->bottom_blob_int8_scales = blob scales                    │
│                                                                 │
└─────────────────────────────────────────────────────────────────┘
```

**代码示例:**

```cpp
const int num_input = fc->weight_data_size / fc->num_output;

// Reshape 为 [num_input, num_output]
ncnn::Mat weight_data_r2 = fc->weight_data.reshape(num_input, fc->num_output);

// 量化: FP32 → INT8
ncnn::Mat weight_data_int8;
ncnn::quantize_to_int8(weight_data_r2, weight_data_int8, weight_data_int8_scales, opt_q);

fc->weight_data = weight_data_int8.reshape(fc->weight_data_size);
fc->int8_scale_term = 2;
fc->weight_data_int8_scales = weight_data_int8_scales;
fc->bottom_blob_int8_scales = bottom_blob_int8_scales;
```

***

### 4. RNN (循环神经网络)

**函数:** `NetQuantize::quantize_rnn()`

**量化对象:** 两组权重

- `weight_xc_data`: 输入到隐藏状态的权重 (input → hidden)
- `weight_hc_data`: 隐藏状态到隐藏状态的权重 (hidden → hidden)

**权重形状:**

```
weight_xc_data: [num_directions, num_output, size]
weight_hc_data: [num_directions, num_output, num_output]

其中 size = weight_data_size / num_directions / num_output
```

**Scale 计算 (内联计算):**

```
┌─────────────────────────────────────────────────────────────────┐
│                       RNN 量化流程                                │
├─────────────────────────────────────────────────────────────────┤
│                                                                 │
│  步骤 1: 计算 weight_xc_data 的 scale (per-output-row)           │
│    for d in range(num_directions):                              │
│      for q in range(num_output):                                │
│        row = weight_xc_data[d][q]                               │
│        absmax = max(abs(row))                                   │
│        weight_xc_data_int8_scales[d * num_output + q] = 127/absmax│
│                                                                 │
│  步骤 2: 计算 weight_hc_data 的 scale (per-output-row)           │
│    for d in range(num_directions):                              │
│      for q in range(num_output):                                │
│        row = weight_hc_data[d][q]                               │
│        absmax = max(abs(row))                                   │
│        weight_hc_data_int8_scales[d * num_output + q] = 127/absmax│
│                                                                 │
│  步骤 3: 量化 weight_xc_data                                     │
│    reshape 为 [size, num_output * num_directions]               │
│    quantize_to_int8(weight_xc_data, scales)                     │
│                                                                 │
│  步骤 4: 量化 weight_hc_data                                     │
│    reshape 为 [num_output, num_output * num_directions]         │
│    quantize_to_int8(weight_hc_data, scales)                     │
│                                                                 │
│  步骤 5: 保存量化结果                                            │
│    rnn->int8_scale_term = 2                                     │
│    rnn->weight_xc_data_int8_scales = xc scales                  │
│    rnn->weight_hc_data_int8_scales = hc scales                  │
│                                                                 │
└─────────────────────────────────────────────────────────────────┘
```

**代码示例:**

```cpp
const int num_directions = rnn->direction == 2 ? 2 : 1;
const int size = rnn->weight_data_size / num_directions / rnn->num_output;

// 计算 xc 权重 scale
for (int d = 0; d < num_directions; d++)
{
    for (int q = 0; q < rnn->num_output; q++)
    {
        const float* weight_xc_ptr = rnn->weight_xc_data.channel(d).row(q);
        float absmax = 0.f;
        for (int i = 0; i < size; i++)
        {
            absmax = std::max(absmax, (float)fabs(weight_xc_ptr[i]));
        }
        weight_xc_data_int8_scales[d * rnn->num_output + q] = 127 / absmax;
    }
}

// 量化 xc 权重
ncnn::Mat weight_xc_data_r2 = rnn->weight_xc_data.reshape(size, rnn->num_output * num_directions);
ncnn::Mat weight_xc_data_int8;
ncnn::quantize_to_int8(weight_xc_data_r2, weight_xc_data_int8, weight_xc_data_int8_scales, opt_q);
rnn->weight_xc_data = weight_xc_data_int8.reshape(size * rnn->num_output * num_directions);

// 量化 hc 权重 (类似)
...
```

***

### 5. LSTM (长短期记忆网络)

**函数:** `NetQuantize::quantize_lstm()`

**量化对象:** 两组权重（与 RNN 类似，但每个门有 4 倍权重）

- `weight_xc_data`: 输入到隐藏状态的权重
- `weight_hc_data`: 隐藏状态到隐藏状态的权重

**权重形状:**

```
weight_xc_data: [num_directions, hidden_size * 4, size]
weight_hc_data: [num_directions, hidden_size * 4, num_output]

其中 *4 是因为 LSTM 有 4 个门：输入门、遗忘门、细胞状态、输出门
```

**量化步骤:**

```
┌─────────────────────────────────────────────────────────────────┐
│                       LSTM 量化流程                               │
├─────────────────────────────────────────────────────────────────┤
│                                                                 │
│  步骤 1: 计算 scale (按每个门的输出行)                             │
│    for d in range(num_directions):                              │
│      for q in range(hidden_size * 4):  ← 注意这里是 *4          │
│        absmax = max(abs(weight_xc_data[d][q]))                  │
│        scale = 127 / absmax                                     │
│        absmax = max(abs(weight_hc_data[d][q]))                  │
│        scale = 127 / absmax                                     │
│                                                                 │
│  步骤 2: 量化 weight_xc_data                                     │
│    reshape 为 [size, hidden_size * 4 * num_directions]          │
│    quantize_to_int8()                                           │
│                                                                 │
│  步骤 3: 量化 weight_hc_data                                     │
│    reshape 为 [num_output, hidden_size * 4 * num_directions]    │
│    quantize_to_int8()                                           │
│                                                                 │
│  步骤 4: 保存量化结果                                            │
│    lstm->int8_scale_term = 2                                    │
│    lstm->weight_xc_data_int8_scales = xc scales                 │
│    lstm->weight_hc_data_int8_scales = hc scales                 │
│                                                                 │
└─────────────────────────────────────────────────────────────────┘
```

**与 RNN 的区别:**

| 特性              | RNN                            | LSTM                                 |
| --------------- | ------------------------------ | ------------------------------------ |
| 门数量             | 1                              | 4                                    |
| weight scale 数量 | num\_output \* num\_directions | hidden\_size \* 4 \* num\_directions |
| 内部结构            | 简单                             | 复杂 (4个门)                             |

***

### 6. GRU (门控循环单元)

**函数:** `NetQuantize::quantize_gru()`

**量化对象:** 两组权重（与 RNN 类似，但每个门有 3 倍权重）

- `weight_xc_data`: 输入到隐藏状态的权重
- `weight_hc_data`: 隐藏状态到隐藏状态的权重

**权重形状:**

```
weight_xc_data: [num_directions, num_output * 3, size]
weight_hc_data: [num_directions, num_output * 3, num_output]

其中 *3 是因为 GRU 有 3 个门：更新门、重置门、候选隐藏状态
```

**量化步骤:**

```
┌─────────────────────────────────────────────────────────────────┐
│                       GRU 量化流程                                │
├─────────────────────────────────────────────────────────────────┤
│                                                                 │
│  步骤 1: 计算 scale (按每个门的输出行)                             │
│    for d in range(num_directions):                              │
│      for q in range(num_output * 3):  ← 注意这里是 *3           │
│        absmax = max(abs(weight_xc_data[d][q]))                  │
│        scale = 127 / absmax                                     │
│        absmax = max(abs(weight_hc_data[d][q]))                  │
│        scale = 127 / absmax                                     │
│                                                                 │
│  步骤 2: 量化 weight_xc_data                                     │
│    reshape 为 [size, num_output * 3 * num_directions]           │
│    quantize_to_int8()                                           │
│                                                                 │
│  步骤 3: 量化 weight_hc_data                                     │
│    reshape 为 [num_output, num_output * 3 * num_directions]     │
│    quantize_to_int8()                                           │
│                                                                 │
│  步骤 4: 保存量化结果                                            │
│    gru->int8_scale_term = 2                                     │
│    gru->weight_xc_data_int8_scales = xc scales                  │
│    gru->weight_hc_data_int8_scales = hc scales                  │
│                                                                 │
└─────────────────────────────────────────────────────────────────┘
```

***

### 7. Embed (词嵌入层)

**函数:** `NetQuantize::quantize_embed()`

**量化对象:** 词嵌入矩阵 (weight\_data)

**权重形状:**

```
weight_data: [input_dim, num_output]
使用 per-tensor 量化 (整个矩阵共用一个 scale)
```

**量化步骤:**

```
┌─────────────────────────────────────────────────────────────────┐
│                      Embed 量化流程                               │
├─────────────────────────────────────────────────────────────────┤
│                                                                 │
│  步骤 1: 计算全局 scale                                          │
│    absmax = max(abs(weight_data))                               │
│    weight_data_int8_scales[0] = 127 / absmax                    │
│                                                                 │
│  步骤 2: 量化权重                                                │
│    weight_data_int8 = quantize_to_int8(weight_data, scale)      │
│                                                                 │
│  步骤 3: 保存量化结果                                            │
│    embed->weight_data = INT8 权重                                │
│    embed->int8_scale_term = 2                                   │
│    embed->weight_data_int8_scale = scale (单个值)               │
│                                                                 │
└─────────────────────────────────────────────────────────────────┘
```

**代码示例:**

```cpp
// 计算全局 scale
const float* ptr = embed->weight_data;
float absmax = 0.f;
for (int i = 0; i < embed->weight_data.w; i++)
{
    absmax = std::max(absmax, (float)fabs(ptr[i]));
}
weight_data_int8_scales[0] = absmax == 0.f ? 1.f : 127 / absmax;

// 量化
ncnn::Mat weight_data_int8;
ncnn::quantize_to_int8(embed->weight_data, weight_data_int8, weight_data_int8_scales, opt_q);
embed->weight_data = weight_data_int8;

embed->int8_scale_term = 2;
embed->weight_data_int8_scale = weight_data_int8_scales[0];
```

**特点:** Embed 使用 per-tensor 量化，因为词嵌入矩阵通常分布比较均匀。

***

### 8. Gemm (通用矩阵乘法)

**函数:** `NetQuantize::quantize_gemm()`

**量化对象:** 两个常量矩阵 (A\_data 和 B\_data)

**权重形状:**

```
A_data: [constantM, constantK] 或 [constantK, constantM] (取决于 transA)
B_data: [constantK, constantN] 或 [constantN, constantK] (取决于 transB)

Gemm 计算: Y = alpha * A * B + beta * C
```

**量化步骤:**

```
┌─────────────────────────────────────────────────────────────────┐
│                       Gemm 量化流程                               │
├─────────────────────────────────────────────────────────────────┤
│                                                                 │
│  步骤 1: 量化 A 矩阵                                             │
│    if gemm->transA == 1:                                        │
│      转置 A 矩阵 (为方便量化)                                    │
│      gemm->transA = 0                                           │
│                                                                 │
│    计算 per-row scale:                                          │
│    for i in range(constantM):                                   │
│      absmax = max(abs(A_data[i, :]))                            │
│      A_data_int8_scales[i] = 127 / absmax                       │
│                                                                 │
│    reshape 为 [constantK, constantM]                            │
│    quantize_to_int8()                                           │
│                                                                 │
│  步骤 2: 量化 B 矩阵                                             │
│    if gemm->transB == 0:                                        │
│      转置 B 矩阵 (为方便量化)                                    │
│      gemm->transB = 1                                           │
│                                                                 │
│    计算 per-tensor scale:                                       │
│    absmax = max(abs(B_data))                                    │
│    B_data_int8_scale = 127 / absmax                             │
│                                                                 │
│    quantize_to_int8()                                           │
│                                                                 │
│  步骤 3: 保存量化结果                                            │
│    gemm->int8_scale_term = 2                                    │
│                                                                 │
└─────────────────────────────────────────────────────────────────┘
```

**代码示例:**

```cpp
// 量化 A 矩阵
if (gemm->constantA)
{
    // 转置为方便量化
    if (gemm->transA == 1)
    {
        ncnn::Mat A_data_transposed(gemm->constantK * gemm->constantM);
        for (int i = 0; i < gemm->constantM; i++)
        {
            float* ptr = (float*)A_data_transposed + i * gemm->constantK;
            for (int j = 0; j < gemm->constantK; j++)
            {
                ptr[j] = gemm->A_data[j * gemm->constantM + i];
            }
        }
        gemm->A_data = A_data_transposed;
        gemm->transA = 0;
    }

    // 计算 per-row scale
    gemm->A_data_int8_scales.create(gemm->constantM);
    for (int i = 0; i < gemm->constantM; i++)
    {
        float absmax = 0.f;
        const float* ptr = (const float*)gemm->A_data + i * gemm->constantK;
        for (int j = 0; j < gemm->constantK; j++)
        {
            absmax = std::max(absmax, (float)fabs(ptr[j]));
        }
        gemm->A_data_int8_scales[i] = absmax == 0.f ? 1.f : 127 / absmax;
    }

    // 量化
    ncnn::Mat A_data = gemm->A_data.reshape(gemm->constantK, gemm->constantM);
    ncnn::Mat A_data_int8;
    ncnn::quantize_to_int8(A_data, A_data_int8, gemm->A_data_int8_scales, opt_q);
    gemm->A_data = A_data_int8.reshape(gemm->constantK * gemm->constantM);
}
```

***

### 9. MultiHeadAttention (多头注意力)

**函数:** `NetQuantize::quantize_multiheadattention()`

**量化对象:** 四组权重

- `q_weight_data`: Query 投影权重
- `k_weight_data`: Key 投影权重
- `v_weight_data`: Value 投影权重
- `out_weight_data`: 输出投影权重

**权重形状:**

```
q_weight_data: [embed_dim, qdim]
k_weight_data: [embed_dim, kdim]
v_weight_data: [embed_dim, vdim]
out_weight_data: [embed_dim, embed_dim]  (per-tensor 量化)
```

**量化步骤:**

```
┌─────────────────────────────────────────────────────────────────┐
│                MultiHeadAttention 量化流程                        │
├─────────────────────────────────────────────────────────────────┤
│                                                                 │
│  步骤 1: 量化 Q 权重                                             │
│    for i in range(embed_dim):                                   │
│      absmax = max(abs(q_weight_data[i, :]))                     │
│      q_scale[i] = 127 / absmax                                  │
│    reshape 为 [qdim, embed_dim]                                 │
│    quantize_to_int8()                                           │
│                                                                 │
│  步骤 2: 量化 K 权重 (类似)                                      │
│    for i in range(embed_dim):                                   │
│      absmax = max(abs(k_weight_data[i, :]))                     │
│      k_scale[i] = 127 / absmax                                  │
│    quantize_to_int8()                                           │
│                                                                 │
│  步骤 3: 量化 V 权重 (类似)                                      │
│    for i in range(embed_dim):                                   │
│      absmax = max(abs(v_weight_data[i, :]))                     │
│      v_scale[i] = 127 / absmax                                  │
│    quantize_to_int8()                                           │
│                                                                 │
│  步骤 4: 量化 Output 权重                                       │
│    absmax = max(abs(out_weight_data))                           │
│    out_scale = 127 / absmax                                     │
│    quantize_to_int8()                                           │
│                                                                 │
│  步骤 5: 保存量化结果                                            │
│    mha->int8_scale_term = 2                                     │
│                                                                 │
└─────────────────────────────────────────────────────────────────┘
```

**代码示例:**

```cpp
const int qdim = mha->weight_data_size / mha->embed_dim;

// 量化 Q 权重
mha->q_weight_data_int8_scales.create(mha->embed_dim);
for (int i = 0; i < mha->embed_dim; i++)
{
    float absmax = 0.f;
    const float* ptr = (const float*)mha->q_weight_data + i * qdim;
    for (int j = 0; j < qdim; j++)
    {
        absmax = std::max(absmax, (float)fabs(ptr[j]));
    }
    mha->q_weight_data_int8_scales[i] = absmax == 0.f ? 1.f : 127 / absmax;
}

ncnn::Mat q_weight_data = mha->q_weight_data.reshape(qdim, mha->embed_dim);
ncnn::Mat q_weight_data_int8;
ncnn::quantize_to_int8(q_weight_data, q_weight_data_int8, mha->q_weight_data_int8_scales, opt_q);
mha->q_weight_data = q_weight_data_int8.reshape(qdim * mha->embed_dim);

// K, V, Out 权重量化类似...
```

***

### 10. SDPA (缩放点积注意力)

**函数:** `NetQuantize::quantize_sdpa()`

**量化对象:** 无权重量化（仅标记）

**说明:**

```
SDPA 层目前只设置 int8_scale_term 标记，不进行权重量化。
因为 SDPA 的输入是动态的 Q/K/V 矩阵，不需要预训练的权重。
量化主要在运行时通过 blob scale 处理。
```

**代码:**

```cpp
ncnn::SDPA* sdpa = (ncnn::SDPA*)layers[i];
sdpa->int8_scale_term = 2;  // 仅标记，不量化权重
```

***

### 11. Requantize 融合

**函数:** `NetQuantize::fuse_requantize()`

**功能:** 将连续的 INT8 卷积层之间的 Requantize 操作融合

**融合场景 1: 直接相连**

```
Conv1(INT8) ──► Conv2(INT8)

融合:
  Conv1->int8_scale_term += 100  (2 → 102)
  Conv1->top_blob_int8_scales = Conv2->bottom_blob_int8_scales
```

**融合场景 2: 通过 Split 连接**

```
Conv1(INT8) ──► Split ──► Conv2a(INT8)
                     └──► Conv2b(INT8)

融合:
  检查所有分支是否都是 INT8 卷积
  如果是:
    Conv1->int8_scale_term += 100
    Conv1->top_blob_int8_scales = 分支的 blob scales
```

```
┌─────────────────────────────────────────────────────────────────┐
│                  Requantize 融合流程                              │
├─────────────────────────────────────────────────────────────────┤
│                                                                 │
│  int8_scale_term 值含义:                                        │
│    1:   仅有权重量化                                             │
│    2:   权重 + 激活 量化                                         │
│    101: 权重量化 + Requantize 融合                               │
│    102: 权重+激活量化 + Requantize 融合                          │
│                                                                 │
│  融合步骤:                                                      │
│                                                                 │
│  1. 查找 Conv1 → Conv2 模式                                    │
│     if Conv1.tops[0] == Conv2.bottoms[0]:                      │
│       Conv1.int8_scale_term += 100                             │
│       Conv1.top_blob_int8_scales = Conv2.bottom_blob_int8_scales│
│                                                                 │
│  2. 查找 Conv1 → Split → Conv2 模式                             │
│     if Conv1.tops[0] == Split.bottoms[0]:                      │
│       for 每个 Split 分支:                                      │
│         if 分支是 INT8 卷积:                                    │
│           Conv1.int8_scale_term += 100                         │
│           Conv1.top_blob_int8_scales = 分支的 blob scales       │
│                                                                 │
│  效果:                                                          │
│    融合后，Conv1 可以直接输出 INT8 到 Conv2，                    │
│    无需中间的 Dequantize + Quantize 操作，                      │
│    减少内存带宽消耗和计算开销。                                    │
│                                                                 │
└─────────────────────────────────────────────────────────────────┘
```

***

## 各算子量化对比表

| 算子                       | 量化对象                               | Scale 策略                        | 权重数量                                  | int8\_scale\_term |
| ------------------------ | ---------------------------------- | ------------------------------- | ------------------------------------- | ----------------- |
| **Convolution**          | weight\_data                       | per-output-channel              | num\_output                           | 2                 |
| **ConvolutionDepthWise** | weight\_data                       | per-group                       | group                                 | 1                 |
| **InnerProduct**         | weight\_data                       | per-output-neuron               | num\_output                           | 2                 |
| **RNN**                  | weight\_xc\_data, weight\_hc\_data | per-output-row                  | num\_output \* num\_directions        | 2                 |
| **LSTM**                 | weight\_xc\_data, weight\_hc\_data | per-gate-row                    | hidden\_size \* 4 \* num\_directions  | 2                 |
| **GRU**                  | weight\_xc\_data, weight\_hc\_data | per-gate-row                    | num\_output \* 3 \* num\_directions   | 2                 |
| **Embed**                | weight\_data                       | per-tensor                      | 1                                     | 2                 |
| **Gemm**                 | A\_data, B\_data                   | per-row (A), per-tensor (B)     | constantM, 1                          | 2                 |
| **MultiHeadAttention**   | q/k/v/out weight                   | per-row (QKV), per-tensor (Out) | embed\_dim, embed\_dim, embed\_dim, 1 | 2                 |
| **SDPA**                 | 无                                  | -                               | -                                     | 2 (仅标记)           |

***

## SIMD 优化实现

NCNN 为各平台提供了 SIMD 优化的量化实现：

### ARM NEON 优化

**文件:** `src/layer/arm/quantize_arm.cpp`

```
┌─────────────────────────────────────────────────────────────────┐
│                  ARM NEON 量化优化                                │
├─────────────────────────────────────────────────────────────────┤
│                                                                 │
│  一次处理 16 个 float:                                          │
│                                                                 │
│  步骤 1: 加载 (vld1q_f32)                                       │
│    float32x4_t _v0 = vld1q_f32(ptr + 0);  ← 4 个 float         │
│    float32x4_t _v1 = vld1q_f32(ptr + 4);  ← 4 个 float         │
│    float32x4_t _v2 = vld1q_f32(ptr + 8);  ← 4 个 float         │
│    float32x4_t _v3 = vld1q_f32(ptr + 12); ← 4 个 float         │
│                                                                 │
│  步骤 2: 乘 scale (vmulq_f32)                                   │
│    _v0 = vmulq_f32(_v0, _scale);                               │
│    _v1 = vmulq_f32(_v1, _scale);                               │
│    _v2 = vmulq_f32(_v2, _scale);                               │
│    _v3 = vmulq_f32(_v3, _scale);                               │
│                                                                 │
│  步骤 3: 转换为 INT8 (自定义 float2int8)                         │
│    int8x8_t v0 = float2int8(_v0, _v1);  ← 8 个 int8            │
│    int8x8_t v1 = float2int8(_v2, _v3);  ← 8 个 int8            │
│                                                                 │
│  步骤 4: 存储 (vst1_s8)                                         │
│    vst1_s8(s8ptr + 0, v0);                                     │
│    vst1_s8(s8ptr + 8, v1);                                     │
│                                                                 │
│  性能: 一次循环处理 16 个元素，比标量快 4-8 倍                   │
│                                                                 │
└─────────────────────────────────────────────────────────────────┘
```

**核心代码:**

```cpp
// 利用 ARM NEON 一次处理 16 个 float
for (; i + 15 < size; i += 16)
{
    // 加载 16 个 float (4 个 128 位寄存器)
    float32x4_t _v0 = vld1q_f32(ptr);
    float32x4_t _v1 = vld1q_f32(ptr + 4);
    float32x4_t _v2 = vld1q_f32(ptr + 8);
    float32x4_t _v3 = vld1q_f32(ptr + 12);
    
    // 并行乘以 scale
    _v0 = vmulq_f32(_v0, _scale);
    _v1 = vmulq_f32(_v1, _scale);
    _v2 = vmulq_f32(_v2, _scale);
    _v3 = vmulq_f32(_v3, _scale);
    
    // 转换为 INT8
    int8x8_t v0 = float2int8(_v0, _v1);
    int8x8_t v1 = float2int8(_v2, _v3);
    
    // 存储结果
    vst1_s8(s8ptr0, v0);
    vst1_s8(s8ptr1, v1);
    
    ptr += 16;
    s8ptr += 16;
}
```

### x86 SSE/AVX 优化

**文件:** `src/layer/x86/quantize_x86.cpp`

```
┌─────────────────────────────────────────────────────────────────┐
│                   x86 SIMD 量化优化                               │
├─────────────────────────────────────────────────────────────────┤
│                                                                 │
│  AVX-512 (一次处理 16 个 float):                                │
│    __m512 _v = _mm512_loadu_ps(ptr);        // 512 位加载      │
│    _v = _mm512_mul_ps(_v, _scale_avx512);   // 并行乘 scale    │
│    _mm_storeu_si128((__m128i*)s8ptr, float2int8_avx512(_v));   │
│                                                                 │
│  AVX (一次处理 8 个 float):                                     │
│    __m256 _v = _mm256_loadu_ps(ptr);        // 256 位加载      │
│    _v = _mm256_mul_ps(_v, _scale_avx);      // 并行乘 scale    │
│    *(uint64_t*)s8ptr = float2int8_avx(_v);                     │
│                                                                 │
│  SSE (一次处理 4 个 float):                                     │
│    __m128 _v = _mm_loadu_ps(ptr);           // 128 位加载      │
│    _v = _mm_mul_ps(_v, _scale);             // 并行乘 scale    │
│    *(int*)s8ptr = float2int8_sse(_v);                          │
│                                                                 │
└─────────────────────────────────────────────────────────────────┘
```

**代码示例:**

```cpp
// AVX-512: 一次处理 16 个 float
#if __AVX512F__
for (; i + 15 < size; i += 16)
{
    __m512 _v = _mm512_loadu_ps(ptr);        // 加载 16 个 float
    _v = _mm512_mul_ps(_v, _scale_avx512);   // 并行乘 scale
    // 转换为 INT8 并存储
    _mm_storeu_si128((__m128i*)s8ptr, float2int8_avx512(_v));
    ptr += 16;
    s8ptr += 16;
}
#endif

// AVX: 一次处理 8 个 float
#if __AVX__
for (; i + 7 < size; i += 8)
{
    __m256 _v = _mm256_loadu_ps(ptr);
    _v = _mm256_mul_ps(_v, _scale_avx);
    // 转换为 INT8 并存储
    *(uint64_t*)s8ptr = float2int8_avx(_v);
    ptr += 8;
    s8ptr += 8;
}
#endif

// SSE: 一次处理 4 个 float
#if __SSE2__
for (; i + 3 < size; i += 4)
{
    __m128 _v = _mm_loadu_ps(ptr);
    _v = _mm_mul_ps(_v, _scale);
    *(int*)s8ptr = float2int8_sse(_v);
    ptr += 4;
    s8ptr += 4;
}
#endif
```

### INT8 卷积实现

**文件:** `src/layer/x86/convolution_x86_avx512vnni.cpp`

**功能:** 使用 AVX-512 VNNI 指令集加速 INT8 卷积计算

**VNNI (Vector Neural Network Instructions):**

```
VNNI 是 Intel 推出的 AI 指令集，直接在硬件层面支持 INT8 矩阵乘法。

VPDPBUSD - 无符号 INT8 乘累加到 UINT32
  一次处理 16 对 INT8 值 → 累加到 4 个 UINT32
  
  伪代码:
  for i in 0..3:
    dst[i] += sum(src1[4*i:4*i+3] * src2[4*i:4*i+3])

性能对比:
  标量: 1 cycle → 1 次 INT8 乘加
  VNNI: 1 cycle → 16 次 INT8 乘加
  加速比: ~16x
```

**卷积计算流程:**

```
┌─────────────────────────────────────────────────────────────────┐
│                  INT8 卷积计算流程 (VNNI)                         │
├─────────────────────────────────────────────────────────────────┤
│                                                                 │
│  输入:                                                          │
│    - bottom_blob: INT8 数据 [w, h, channels]                    │
│    - weight_data: INT8 数据 [num_output, channels, kernel]      │
│    - bottom_blob_int8_scales: 输入 blob scale                   │
│    - weight_data_int8_scales: 权重 scale                        │
│                                                                 │
│  步骤 1: 数据打包 (im2col)                                       │
│    INT8 输入: [w*h, channels, kernel_w*kernel_h]                │
│    转换为: [w*h*kernel_w*kernel_h, channels] (便于矩阵乘法)       │
│                                                                 │
│  步骤 2: INT8 矩阵乘法 (GEMM)                                    │
│    for 每个输出位置:                                             │
│      for 每个输出通道 out:                                       │
│        INT32 acc = 0                                            │
│        for 每个输入通道 in:                                      │
│          // VNNI 指令: 4 对 INT8 乘加 → UINT32 累加              │
│          acc += vnni_multiply(                                  │
│            input[in*4:in*4+4],  // 4 个 INT8                    │
│            weight[out][in*4:in*4+4]  // 4 个 INT8              │
│          )                                                      │
│                                                                 │
│  步骤 3: 添加 bias                                               │
│    acc += bias[out]                                             │
│                                                                 │
│  步骤 4: 存储 INT32 输出                                         │
│    output[out] = acc                                            │
│                                                                 │
│  步骤 5: Requantize (如果需要)                                    │
│    output_requant = requantize(                                 │
│      output,                                                    │
│      scale_in = 1 / (bottom_scale * weight_scale),             │
│      scale_out = next_layer_scale                              │
│    )                                                            │
│                                                                 │
└─────────────────────────────────────────────────────────────────┘
```

**核心代码:**

```cpp
// VNNI INT8 卷积核心循环
#if __AVX512VNNI__
for (int n = 0; n < num_output; n++)
{
    __m512i _sum = _mm512_setzero_si512();  // INT32 累加器

    for (int m = 0; m < channels; m += 16)
    {
        // 加载 16 个输入值 (INT8)
        __m128i _inp = _mm_loadu_si128((const __m128i*)(input_data + m));
        // 加载 16 个权重值 (INT8)
        __m128i _wgt = _mm_loadu_si128((const __m128i*)(weight_data + n * channels + m));

        // VNNI 指令: INT8 乘累加到 UINT32
        _sum = _mm512_dpbusd_epi32(_sum, _inp, _wgt);
    }

    // 添加 bias
    if (bias_data)
    {
        __m512i _bias = _mm512_set1_epi32(bias_data[n]);
        _sum = _mm512_add_epi32(_sum, _bias);
    }

    // 存储 INT32 输出
    _mm512_storeu_si512((__m512i*)(output_data + n * out_size), _sum);
}
#endif
```

***

## Vulkan GPU 量化

**文件:** `src/layer/vulkan/shader/quantize.comp`

NCNN GPU 量化使用 Vulkan 计算着色器 (Compute Shader) 实现：

```glsl
#version 450

layout(constant_id = 0) const int scale_data_size = 0;
layout(constant_id = 1) const float scale_value = 1.f;

layout(binding = 0) readonly buffer bottom_blob { sfp bottom_blob_data[]; };
layout(binding = 1) writeonly buffer top_blob { sint8 top_blob_data[]; };
layout(binding = 2) readonly buffer scale_blob { sfp scale_blob_data[]; };

layout(push_constant) uniform parameter
{
    uint c;
    uint in_stride;
    uint out_stride;
} p;

void main()
{
    const uint gi = gl_GlobalInvocationID.x;
    
    if (gi >= p.in_stride * p.c)
        return;

    const uint gy = gi / p.in_stride;
    const uint gx = gi % p.in_stride;

    // 加载输入值
    afp v = buffer_ld1(bottom_blob_data, gi);

    // 获取 scale (per-tensor 或 per-channel)
    afp scale;
    if (scale_data_size == 1)
    {
        scale = afp(scale_value);
    }
    else
    {
        scale = buffer_ld1(scale_blob_data, gy);
    }

    // 量化: round(v * scale)，截断到 [-127, 127]
    int v_int = int(round(clamp(v * scale, afp(-127.f), afp(127.f))));

    // 存储结果
    const uint outgi = gy * p.out_stride + gx;
    i8buffer_st1(top_blob_data, outgi, v_int);
}
```

***

## BN 折叠 (BatchNorm 融合)

### 为什么需要 BN 折叠

Batch Normalization (BN) 层在推理时是**固定**的 (使用训练时的 running\_mean 和 running\_var)，可以合并到前面的卷积层中，从而：

| 优势       | 说明                     |
| -------- | ---------------------- |
| **减少层数** | Conv + BN 两层合并为一层 Conv |
| **加速推理** | 减少一次内存读写和一次函数调用        |
| **简化量化** | 量化前合并 BN，减少量化层数        |
| **减小模型** | 不需要保存 BN 层的参数          |

```
优化前:
  Input ──► Conv ──► BN ──► ReLU ──► Output
            3 层操作

优化后:
  Input ──► Conv'(融合后) ──► ReLU ──► Output
            2 层操作 (减少 33%)
```

### BN 折叠原理

**BatchNorm 公式 (推理阶段):**

```
y = (x - mean) / sqrt(var + eps) * gamma + beta

其中:
  x = 输入值
  mean = running_mean (训练时的移动平均)
  var = running_var (训练时的移动方差)
  gamma = weight (缩放参数)
  beta = bias (偏移参数)
  eps = epsilon (防止除零，通常 1e-5)
```

**简化为线性变换:**

```
y = a * x + b

其中:
  a = gamma / sqrt(var + eps)     ← 新的缩放系数
  b = beta - mean * a             ← 新的偏置
```

**合并到卷积:**

```
原始卷积: out = conv(x) + bias

卷积后 BN: out_bn = a * (conv(x) + bias) + b
         = a * conv(x) + (a * bias + b)
         = conv_new(x) + new_bias

其中:
  new_weight = a * weight          ← 权重乘以 BN 的缩放
  new_bias = a * bias + b          ← 偏置合并 BN 的变换
```

### NCNN 中的 BN 折叠实现

**文件:** `tools/optimize/ncnnoptimize.cpp`

```
┌─────────────────────────────────────────────────────────────────┐
│                  BN 折叠流程                                      │
├─────────────────────────────────────────────────────────────────┤
│                                                                 │
│  步骤 1: 找到 Conv + BN 模式                                     │
│    for 每个 Convolution 层:                                      │
│      if 下一层是 BatchNorm:                                      │
│        执行 BN 折叠                                               │
│                                                                 │
│  步骤 2: 计算融合后的权重和偏置                                   │
│    for 每个输出通道 out:                                         │
│      a = gamma[out] / sqrt(var[out] + eps)                      │
│      b = beta[out] - mean[out] * a                              │
│                                                                 │
│      new_weight[out] = weight[out] * a                          │
│      new_bias[out] = bias[out] * a + b                          │
│                                                                 │
│  步骤 3: 更新 Conv 层参数                                        │
│    convolution->weight_data = new_weight                        │
│    convolution->bias_data = new_bias                            │
│                                                                 │
│  步骤 4: 删除 BN 层                                              │
│    从网络中移除 BatchNorm 层                                     │
│                                                                 │
└─────────────────────────────────────────────────────────────────┘
```

**代码示例:**

```cpp
// 简化的 BN 折叠实现
void fuse_conv_bn(Convolution* conv, BatchNorm* bn)
{
    const int num_output = conv->num_output;
    const float eps = bn->eps;
    
    for (int i = 0; i < num_output; i++)
    {
        // 计算 BN 的缩放和偏移
        float a = bn->weight_data[i] / sqrt(bn->var_data[i] + eps);
        float b = bn->bias_data[i] - bn->mean_data[i] * a;
        
        // 融合权重
        float* weight_ptr = conv->weight_data.channel(i);
        for (int j = 0; j < conv->weight_data_size / num_output; j++)
        {
            weight_ptr[j] *= a;
        }
        
        // 融合偏置
        if (conv->bias_term)
        {
            conv->bias_data[i] = conv->bias_data[i] * a + b;
        }
        else
        {
            conv->bias_term = 1;
            conv->bias_data[i] = b;
        }
    }
}
```

**量化与 BN 折叠的关系:**

```
正确的量化流程:
  FP32 模型 (含 BN) ──► BN 折叠 ──► 量化 ──► INT8 模型

错误的量化流程:
  FP32 模型 (含 BN) ──► 量化 ──► 量化后 BN 折叠 ✗
  (BN 在量化后可能引入额外的量化误差)

原因:
  1. BN 折叠后再量化，卷积权重已经包含了 BN 的变换
  2. 这样 quantize 时可以直接使用融合后的权重范围计算 scale
  3. 避免量化权重后再做 BN 变换造成的精度损失
```

***

## 量化误差分析

### 量化精度评估指标

量化后需要评估精度损失，常用指标有：

| 指标                    | 全称                     | 适用场景    | 解释              |
| --------------------- | ---------------------- | ------- | --------------- |
| **SNR**               | Signal-to-Noise Ratio  | 信号质量评估  | 值越高，量化质量越好      |
| **PSNR**              | Peak SNR               | 图像/视频质量 | >30dB 通常人眼不可见差异 |
| **Cosine Similarity** | 余弦相似度                  | 向量方向一致性 | 1.0 表示完全相同      |
| **Top-1 Accuracy**    | 分类准确率                  | 图像分类任务  | 最关注指标           |
| **mAP**               | Mean Average Precision | 目标检测    | 综合精度指标          |

### SNR (信噪比)

```
SNR = 10 * log10(信号功率 / 噪声功率)
    = 10 * log10(sum(x^2) / sum((x - x_q)^2))

其中:
  x = 原始 FP32 数据
  x_q = 量化后反量化回 FP32 的数据

解释:
  - 信号功率: 原始数据的方差
  - 噪声功率: 量化引入的误差方差
  
SNR 等级:
  > 40dB: 极好，量化误差可忽略
  30-40dB: 良好，通常不影响精度
  20-30dB: 可接受，可能有轻微精度下降
  < 20dB: 较差，需要改进量化策略
```

**代码实现:**

```cpp
float compute_snr(const ncnn::Mat& fp32_data, const ncnn::Mat& int8_data, const ncnn::Mat& scale)
{
    float signal_power = 0;
    float noise_power = 0;
    
    int size = fp32_data.total();
    for (int i = 0; i < size; i++)
    {
        float original = fp32_data[i];
        float quantized = int8_data[i] / scale[0];  // 反量化回 FP32
        
        signal_power += original * original;
        noise_power += (original - quantized) * (original - quantized);
    }
    
    if (noise_power == 0) return 999.0f;  // 完美量化
    
    return 10.0f * log10(signal_power / noise_power);
}
```

### PSNR (峰值信噪比)

```
PSNR = 10 * log10(MAX^2 / MSE)
     = 20 * log10(MAX / RMSE)

其中:
  MAX = 数据最大值 (通常 1.0 或 255)
  MSE = Mean Squared Error = sum((x - x_q)^2) / N
  RMSE = sqrt(MSE)

PSNR 等级 (图像领域):
  > 40dB: 几乎无损
  30-40dB: 良好
  20-30dB: 可接受
  < 20dB: 明显可见差异
```

**代码实现:**

```cpp
float compute_psnr(const ncnn::Mat& fp32_data, const ncnn::Mat& int8_data, const ncnn::Mat& scale)
{
    int size = fp32_data.total();
    float mse = 0;
    float max_val = 0;
    
    for (int i = 0; i < size; i++)
    {
        float original = fp32_data[i];
        float quantized = int8_data[i] / scale[0];
        
        max_val = std::max(max_val, (float)fabs(original));
        float diff = original - quantized;
        mse += diff * diff;
    }
    
    mse /= size;
    
    if (mse == 0) return 999.0f;
    
    return 20.0f * log10(max_val / sqrt(mse));
}
```

### 余弦相似度

```
cos_sim(A, B) = (A · B) / (||A|| * ||B||)

其中:
  A · B = sum(A[i] * B[i])  ← 点积
  ||A|| = sqrt(sum(A[i]^2)) ← L2 范数

范围: [-1, 1]
  1.0: 完全相同 (方向一致)
  0.0: 正交 (无相关性)
  -1.0: 完全相反

在量化中:
  > 0.99: 极好
  0.95-0.99: 良好
  0.90-0.95: 可接受
  < 0.90: 需要改进
```

**代码实现:**

```cpp
float compute_cosine_similarity(const ncnn::Mat& a, const ncnn::Mat& b)
{
    float dot_product = 0;
    float norm_a = 0;
    float norm_b = 0;
    
    int size = a.total();
    for (int i = 0; i < size; i++)
    {
        dot_product += a[i] * b[i];
        norm_a += a[i] * a[i];
        norm_b += b[i] * b[i];
    }
    
    if (norm_a == 0 || norm_b == 0) return 0.0f;
    
    return dot_product / (sqrt(norm_a) * sqrt(norm_b));
}
```

**完整的量化精度评估流程:**

```
┌─────────────────────────────────────────────────────────────────┐
│                  量化精度评估流程                                  │
├─────────────────────────────────────────────────────────────────┤
│                                                                 │
│  输入:                                                          │
│    - fp32_model.param / fp32_model.bin                          │
│    - int8_model.param / int8_model.bin                          │
│    - 测试数据集 (100-1000 张图)                                  │
│                                                                 │
│  步骤 1: 逐层对比输出                                           │
│    for 每张图片:                                                 │
│      fp32_out = fp32_model.forward()                            │
│      int8_out = int8_model.forward()                            │
│                                                                 │
│      snr = compute_snr(fp32_out, int8_out)                      │
│      psnr = compute_psnr(fp32_out, int8_out)                    │
│      cos_sim = compute_cosine_similarity(fp32_out, int8_out)   │
│                                                                 │
│  步骤 2: 统计平均指标                                           │
│    avg_snr = mean(all_snr)                                      │
│    avg_psnr = mean(all_psnr)                                    │
│    avg_cos_sim = mean(all_cos_sim)                              │
│                                                                 │
│  步骤 3: 任务精度评估                                           │
│    fp32_top1 = evaluate_accuracy(fp32_model, test_data)         │
│    int8_top1 = evaluate_accuracy(int8_model, test_data)         │
│    accuracy_drop = fp32_top1 - int8_top1                        │
│                                                                 │
│  输出:                                                          │
│    ┌─────────────────────────────────────────────────────┐      │
│    │ 量化精度报告                                         │      │
│    ├─────────────────────────────────────────────────────┤      │
│    │ SNR:           35.2 dB                              │      │
│    │ PSNR:          38.7 dB                              │      │
│    │ Cos Sim:       0.996                                │      │
│    │ FP32 Top-1:    76.5%                                │      │
│    │ INT8 Top-1:    75.8%                                │      │
│    │ Accuracy Drop: 0.7%                                 │      │
│    └─────────────────────────────────────────────────────┘      │
│                                                                 │
└─────────────────────────────────────────────────────────────────┘
```

***

## 完整使用示例

### ONNX 到 NCNN INT8 端到端流程

```
┌─────────────────────────────────────────────────────────────────┐
│              ONNX 模型 → NCNN INT8 完整流程                       │
├─────────────────────────────────────────────────────────────────┤
│                                                                 │
│  步骤 1: 准备 PyTorch 模型                                      │
│                                                                 │
│    import torch                                                 │
│    from torchvision import models                               │
│                                                                 │
│    model = models.resnet18(pretrained=True)                     │
│    model.eval()                                                 │
│                                                                 │
│    dummy_input = torch.randn(1, 3, 224, 224)                    │
│    torch.onnx.export(model, dummy_input,                        │
│                      "resnet18.onnx",                           │
│                      opset_version=11,                          │
│                      input_names=['data'],                      │
│                      output_names=['output'])                   │
│                                                                 │
│  步骤 2: ONNX 转 NCNN                                           │
│                                                                 │
│    # 使用 onnx2ncnn 工具                                        │
│    ./onnx2ncnn resnet18.onnx resnet18.param resnet18.bin        │
│                                                                 │
│    # 优化模型 (BN 折叠、常量折叠等)                              │
│    ./ncnnoptimize resnet18.param resnet18.bin                   │
│        resnet18_opt.param resnet18_opt.bin                      │
│                                                                 │
│  步骤 3: 生成校准表                                             │
│                                                                 │
│    # 准备校准数据集 (filelist.txt 包含图片路径)                  │
│    echo "image1.jpg" > filelist.txt                             │
│    echo "image2.jpg" >> filelist.txt                            │
│    ...                                                          │
│    echo "image500.jpg" >> filelist.txt                          │
│                                                                 │
│    # 运行 ncnn2table                                           │
│    ./ncnn2table resnet18_opt.param resnet18_opt.bin             │
│        filelist.txt resnet18.table                              │
│        mean=[103.94,116.78,123.68] norm=[0.017,0.017,0.017]    │
│        shape=[224,224,3] pixel=BGR method=kl                    │
│                                                                 │
│  步骤 4: 量化模型                                               │
│                                                                 │
│    ./ncnn2int8 resnet18_opt.param resnet18_opt.bin              │
│        resnet18_int8.param resnet18_int8.bin                    │
│        resnet18.table                                           │
│                                                                 │
│  步骤 5: 验证 INT8 模型                                         │
│                                                                 │
│    # 编译测试程序                                               │
│    g++ -O2 benchmark.cpp -o benchmark -lncnn                    │
│                                                                 │
│    ./benchmark resnet18_int8.param resnet18_int8.bin 1 224      │
│                                                                 │
└─────────────────────────────────────────────────────────────────┘
```

### C++ 推理代码示例

**完整的 INT8 推理程序:**

```cpp
// benchmark.cpp - NCNN INT8 推理示例
#include <stdio.h>
#include "net.h"

int main(int argc, char** argv)
{
    if (argc != 4)
    {
        fprintf(stderr, "Usage: %s [param] [bin] [image]\n", argv[0]);
        return -1;
    }

    const char* param_file = argv[1];
    const char* bin_file = argv[2];
    const char* image_file = argv[3];

    // ========================================================================
    // 步骤 1: 加载 INT8 量化模型
    // ========================================================================
    ncnn::Net net;
    
    // 加载模型
    int ret = net.load_param(param_file);
    if (ret != 0)
    {
        fprintf(stderr, "Failed to load param: %s\n", param_file);
        return -1;
    }

    ret = net.load_model(bin_file);
    if (ret != 0)
    {
        fprintf(stderr, "Failed to load model: %s\n", bin_file);
        return -1;
    }

    fprintf(stdout, "Model loaded successfully.\n");

    // ========================================================================
    // 步骤 2: 配置内存分配器
    // ========================================================================
    ncnn::UnlockedPoolAllocator blob_allocator;
    blob_allocator.set_size_compare_ratio(0.0f);  // 不缓存小块内存
    blob_allocator.clear();

    // ========================================================================
    // 步骤 3: 准备输入数据
    // ========================================================================
    cv::Mat image = cv::imread(image_file, cv::IMREAD_COLOR);
    if (image.empty())
    {
        fprintf(stderr, "Failed to read image: %s\n", image_file);
        return -1;
    }

    // 预处理 (与训练时一致)
    ncnn::Mat in = ncnn::Mat::from_pixels_resize(
        image.data,
        ncnn::Mat::PIXEL_BGR,
        image.cols, image.rows,
        224, 224  // 目标尺寸
    );

    // 归一化
    const float mean_vals[3] = {103.94f, 116.78f, 123.68f};
    const float norm_vals[3] = {0.017f, 0.017f, 0.017f};
    in.substract_mean_normalize(mean_vals, norm_vals);

    // ========================================================================
    // 步骤 4: 创建 Extractor 并推理
    // ========================================================================
    ncnn::Extractor ex = net.create_extractor();
    
    // 设置内存分配器 (可选，提高性能)
    ex.set_blob_allocator(&blob_allocator);

    // 设置线程数
    ex.set_num_threads(4);

    // 开启 lightmode (减少内存占用)
    ex.set_light_mode(true);

    // 输入数据
    ex.input("data", in);

    // 获取输出
    ncnn::Mat out;
    ex.extract("output", out);

    // ========================================================================
    // 步骤 5: 处理输出
    // ========================================================================
    // 假设是 1000 类分类任务
    int top_k = 5;
    
    // 找到 top-k 类别
    std::vector<std::pair<float, int>> scores;
    for (int i = 0; i < out.w; i++)
    {
        scores.push_back(std::make_pair(out[i], i));
    }
    std::sort(scores.begin(), scores.end(),
              [](const std::pair<float, int>& a, const std::pair<float, int>& b)
              { return a.first > b.first; });

    // 打印结果
    fprintf(stdout, "Top %d predictions:\n", top_k);
    for (int i = 0; i < top_k && i < scores.size(); i++)
    {
        fprintf(stdout, "  %d: %.4f (class %d)\n",
                i + 1, scores[i].first, scores[i].second);
    }

    // ========================================================================
    // 步骤 6: (可选) 性能测试
    // ========================================================================
    const int repeat = 100;
    double time_start = ncnn::get_current_time();
    for (int i = 0; i < repeat; i++)
    {
        ncnn::Extractor ex2 = net.create_extractor();
        ex2.set_light_mode(true);
        ex2.input("data", in);
        ex2.extract("output", out);
    }
    double time_end = ncnn::get_current_time();
    
    fprintf(stdout, "\nPerformance:\n");
    fprintf(stdout, "  Average time: %.2f ms\n", (time_end - time_start) / repeat);
    fprintf(stdout, "  FPS: %.1f\n", 1000.0f / ((time_end - time_start) / repeat));

    // 清理
    blob_allocator.clear();

    return 0;
}
```

**CMakeLists.txt:**

```cmake
cmake_minimum_required(VERSION 3.10)
project(ncnn_int8_demo)

set(CMAKE_CXX_STANDARD 11)

# 查找 NCNN
find_package(ncnn REQUIRED)

# 查找 OpenCV (用于图像读取)
find_package(OpenCV REQUIRED)

add_executable(benchmark benchmark.cpp)
target_link_libraries(benchmark ncnn ${OpenCV_LIBS})
```

**编译与运行:**

```bash
# 编译
mkdir build && cd build
cmake -DCMAKE_PREFIX_PATH=/path/to/ncnn/build/install ..
make -j4

# 运行
./benchmark resnet18_int8.param resnet18_int8.bin test.jpg

# 输出示例:
# Model loaded successfully.
# Top 5 predictions:
#   1: 0.8532 (class 282)  ← tiger cat
#   2: 0.0921 (class 281)  ← tabby cat
#   3: 0.0234 (class 285)  ← Egyptian cat
#   4: 0.0112 (class 277)  ← ragdoll
#   5: 0.0056 (class 287)  ← lynx
#
# Performance:
#   Average time: 12.34 ms
#   FPS: 81.0
```

***

## 量化精度对比表

以下是常见模型在 NCNN INT8 量化后的典型精度对比：

```
┌─────────────────────────────────────────────────────────────────────────────────────┐
│                        量化精度对比表                                                 │
├─────────────────────┬──────────┬──────────┬────────────┬──────────┬─────────────────┤
│  模型               │ FP32 Top1│ INT8 Top1│ 精度下降   │ 速度提升 │ 内存减少        │
├─────────────────────┼──────────┼──────────┼────────────┼──────────┼─────────────────┤
│  MobileNetV2        │ 71.9%    │ 70.8%    │ -1.1%      │ 2.1x     │ 75%             │
│  ResNet-18          │ 69.8%    │ 68.5%    │ -1.3%      │ 2.3x     │ 75%             │
│  ResNet-50          │ 76.1%    │ 74.8%    │ -1.3%      │ 2.0x     │ 75%             │
│  EfficientNet-B0    │ 77.1%    │ 75.5%    │ -1.6%      │ 1.8x     │ 75%             │
│  ShuffleNetV2       │ 69.4%    │ 68.0%    │ -1.4%      │ 2.4x     │ 75%             │
│  SqueezeNet         │ 58.0%    │ 56.2%    │ -1.8%      │ 2.2x     │ 75%             │
│  VGG-16             │ 71.6%    │ 68.9%    │ -2.7%      │ 2.5x     │ 75%             │
│  YOLOv5s            │ 37.4 mAP │ 36.2 mAP │ -1.2 mAP   │ 2.0x     │ 75%             │
│  SSD-MobileNet      │ 25.1 mAP │ 23.8 mAP │ -1.3 mAP   │ 1.9x     │ 75%             │
└─────────────────────┴──────────┴──────────┴────────────┴──────────┴─────────────────┘

说明:
- 测试数据集: ImageNet validation set (50K images)
- 校准方法: KL 散度
- 校准数据量: 500 张训练集图片
- 硬件: ARM Cortex-A76 (移动端典型配置)

规律总结:
1. 轻量级网络 (MobileNet, ShuffleNet) 量化效果更好
2. VGG 等大型网络精度下降更明显
3. 目标检测任务 (YOLO, SSD) 精度下降通常略大于分类任务
4. Per-channel 量化比 Per-tensor 精度提高约 0.5-1%
```

***

## 内存管理

### lightmode 内存优化

**什么是 lightmode?**

lightmode 是 NCNN 的内存优化策略，通过**及时释放不再使用的中间结果**来减少内存峰值。

```
┌─────────────────────────────────────────────────────────────────┐
│              lightmode 工作原理                                   │
├─────────────────────────────────────────────────────────────────┤
│                                                                 │
│  网络结构: A → B → C → D                                        │
│                                                                 │
│  不使用 lightmode:                                              │
│    ┌─────┐  ┌─────┐  ┌─────┐  ┌─────┐                         │
│    │  A  │─►│  B  │─►│  C  │─►│  D  │                         │
│    └─────┘  └─────┘  └─────┘  └─────┘                         │
│                                                                 │
│    内存:  A 保持到推理结束                                        │
│           B 保持到推理结束                                        │
│           C 保持到推理结束                                        │
│           D 保持到推理结束                                        │
│    峰值内存: A + B + C + D                                      │
│                                                                 │
│  使用 lightmode:                                                │
│    ┌─────┐  ┌─────┐  ┌─────┐  ┌─────┐                         │
│    │  A  │─►│  B  │─►│  C  │─►│  D  │                         │
│    └──┬──┘  └──┬──┘  └──┬──┘  └─────┘                         │
│       │         │         │                                     │
│       └─释放    └─释放    └─释放                                 │
│                                                                 │
│    当 B 计算完成后，A 不再被使用 → 释放 A 的内存                  │
│    当 C 计算完成后，B 不再被使用 → 释放 B 的内存                  │
│    当 D 计算完成后，C 不再被使用 → 释放 C 的内存                  │
│    峰值内存: max(A+B, B+C, C+D)                                 │
│                                                                 │
└─────────────────────────────────────────────────────────────────┘
```

**代码实现:**

```cpp
// net.cpp - lightmode 核心逻辑
void Net::forward_layer(int layer_index, std::vector<Mat>& blob_mats) const
{
    const Layer* layer = layers[layer_index];

    // ... 执行层计算 ...
    
    if (lightmode)
    {
        // 检查每个输入 blob 是否不再被使用
        for (size_t i = 0; i < layer->bottoms.size(); i++)
        {
            int bottom_blob_index = layer->bottoms[i];
            
            // 如果该 blob 的消费者数量减到 0，释放内存
            blob_mats[bottom_blob_index].release();
        }
    }
}
```

**量化推理中的 lightmode:**

```cpp
ncnn::Extractor ex = net.create_extractor();

// 开启 lightmode (推荐用于移动端)
ex.set_light_mode(true);

// 关闭 lightmode (适合内存充足的场景，减少重复分配)
ex.set_light_mode(false);
```

**量化对内存的影响:**

```
FP32 推理:
  Conv1 输出: [32, 112, 112] × 4 bytes = 1.6 MB
  Conv2 输出: [64, 112, 112] × 4 bytes = 3.2 MB
  峰值: ~50 MB (典型 CNN)

INT8 推理 (量化):
  Conv1 输出: [32, 112, 112] × 1 byte  = 0.4 MB  ← 减少 75%
  Conv2 输出: [64, 112, 112] × 1 byte  = 0.8 MB  ← 减少 75%
  峰值: ~12.5 MB (减少 75%)

INT8 + lightmode:
  峰值: ~5 MB (进一步减少 60%)
```

### 内存池分配器

**为什么要用内存池?**

```
直接 malloc/free:
  每次推理都要分配/释放内存
  → 系统调用开销大
  → 内存碎片化
  
内存池:
  预分配一大块内存
  → 推理时从池中"借用"
  → 推理后"归还"（不真正释放）
  → 下次推理直接复用
```

**NCNN 内存分配器类型:**

```cpp
// 1. PoolAllocator - 单线程内存池
ncnn::PoolAllocator pool_allocator;
pool_allocator.set_size_compare_ratio(0.0f);  // 缓存所有大小

// 2. UnlockedPoolAllocator - 多线程内存池 (推荐)
ncnn::UnlockedPoolAllocator unlocked_allocator;
unlocked_allocator.set_size_compare_ratio(0.0f);

// 使用方式
ncnn::Extractor ex = net.create_extractor();
ex.set_blob_allocator(&unlocked_allocator);
ex.set_workspace_allocator(&unlocked_allocator);
```

**量化推理中的内存分配:**

```cpp
// 推荐配置
ncnn::Net net;
net.load_param("model_int8.param");
net.load_model("model_int8.bin");

// 为每个线程创建独立的分配器
std::vector<ncnn::UnlockedPoolAllocator> allocators(4);

ncnn::Extractor ex = net.create_extractor();
ex.set_blob_allocator(&allocators[0]);     // blob 内存
ex.set_workspace_allocator(&allocators[1]);// 工作空间内存
ex.set_num_threads(4);
ex.set_light_mode(true);
```

***

## 动态量化 vs 静态量化

### 两种量化策略对比

```
┌─────────────────────────────────────────────────────────────────┐
│                动态量化 vs 静态量化对比                            │
├──────────────────────────┬──────────────────────────────────────┤
│        动态量化          │           静态量化                   │
├──────────────────────────┼──────────────────────────────────────┤
│  权重: 离线量化          │  权重: 离线量化                      │
│  激活: 运行时量化        │  激活: 离线量化 (校准表)             │
│                          │                                      │
│  无需校准数据集          │  需要校准数据集                       │
│  部署简单                │  部署复杂 (需校准)                   │
│  精度稍低                │  精度较高                            │
│  推理有额外开销          │  推理无额外开销                       │
├──────────────────────────┼──────────────────────────────────────┤
│  适用场景:               │  适用场景:                           │
│  - 快速原型              │  - 生产部署                          │
│  - 数据敏感              │  - 性能优先                          │
│  - 不需要极致精度        │  - 需要最佳精度                      │
└──────────────────────────┴──────────────────────────────────────┘
```

### 静态量化 (NCNN 当前实现)

```
┌─────────────────────────────────────────────────────────────────┐
│                    静态量化流程                                    │
├─────────────────────────────────────────────────────────────────┤
│                                                                 │
│  离线阶段:                                                      │
│    1. 准备校准数据集 (100-500 张图)                              │
│    2. 运行 ncnn2table 收集激活值统计                             │
│       └── 每个 blob 的 scale = 127 / absmax                     │
│    3. 运行 ncnn2int8 量化模型                                    │
│       └── 权重 FP32 → INT8                                      │
│       └── blob scale 保存到模型                                 │
│                                                                 │
│  推理阶段:                                                      │
│    Input(FP32) ──► Quantize(使用预计算 scale) ──► INT8          │
│         │                                                       │
│         ▼                                                       │
│    INT8 Conv ──► INT32 ──► Requantize ──► INT8                  │
│         │                                                       │
│         ▼                                                       │
│    Dequantize(使用预计算 scale) ──► Output(FP32)                │
│                                                                 │
│  优点:                                                          │
│    - 推理时无需计算 scale                                       │
│    - 精度最高                                                   │
│    - 适合生产环境                                               │
│                                                                 │
│  缺点:                                                          │
│    - 需要校准数据集                                             │
│    - 校准数据分布必须与推理数据相似                              │
│                                                                 │
└─────────────────────────────────────────────────────────────────┘
```

### 动态量化 (概念)

```
┌─────────────────────────────────────────────────────────────────┐
│                    动态量化流程                                    │
├─────────────────────────────────────────────────────────────────┤
│                                                                 │
│  离线阶段:                                                      │
│    1. 仅权重量化: weight FP32 → INT8                            │
│    2. 不需要校准数据集                                          │
│                                                                 │
│  推理阶段:                                                      │
│    Input(FP32)                                                  │
│         │                                                       │
│         ▼                                                       │
│    动态计算 scale:                                              │
│      scale = 127 / max(abs(current_input))                      │
│         │                                                       │
│         ▼                                                       │
│    Quantize(使用动态 scale) ──► INT8                            │
│         │                                                       │
│         ▼                                                       │
│    INT8 Conv ──► INT32                                          │
│         │                                                       │
│         ▼                                                       │
│    Dequantize ──► Output(FP32)                                 │
│                                                                 │
│  优点:                                                          │
│    - 无需校准数据集                                             │
│    - 部署简单                                                   │
│    - 适应数据分布变化                                           │
│                                                                 │
│  缺点:                                                          │
│    - 每次推理都要计算 scale (额外开销)                           │
│    - 精度不如静态量化                                           │
│    - scale 计算可能引入误差                                     │
│                                                                 │
└─────────────────────────────────────────────────────────────────┘
```

### NCNN 当前状态

```
NCNN 目前使用的是**静态量化**：

┌─────────────────────────────────────────────────────────────────┐
│                  NCNN 量化状态                                    │
├─────────────────────────────────────────────────────────────────┤
│                                                                 │
│  权重:     ✅ 静态量化 (离线完成)                                 │
│  激活值:   ✅ 静态量化 (通过校准表)                               │
│  动态量化: ❌ 尚未支持                                           │
│                                                                 │
│  量化工具链:                                                     │
│    ncnn2table (校准) ──► ncnn2int8 (量化)                       │
│                                                                 │
│  如果未来需要动态量化，可以:                                     │
│    1. 在推理时动态计算 blob scale                               │
│    2. 不依赖校准表                                              │
│    3. 每个 batch 计算一次 scale                                 │
│                                                                 │
└─────────────────────────────────────────────────────────────────┘
```

***

## 完整量化推理流程

```
┌─────────────────────────────────────────────────────────────────────────┐
│                       INT8 量化推理完整流程                               │
├─────────────────────────────────────────────────────────────────────────┤
│                                                                         │
│  1. 模型准备阶段                                                         │
│     ┌───────────────────────────────────────────────────────────┐       │
│     │ FP32 模型 (.param + .bin)                                 │       │
│     │         │                                                 │       │
│     │         ▼                                                 │       │
│     │    ncnn2table 工具 → 收集 activation 统计信息                │       │
│     │         │                                                 │       │
│     │         ▼                                                 │       │
│     │    calibration.table                                     │       │
│     │         │                                                 │       │
│     │         ▼                                                 │       │
│     │    ncnn2int8 工具 → 量化权重，生成 INT8 模型                  │       │
│     │         │                                                 │       │
│     │         ▼                                                 │       │
│     │    INT8 量化模型 (model_int8.param + model_int8.bin)       │       │
│     └───────────────────────────────────────────────────────────┘       │
│                                                                         │
│  2. 推理执行阶段                                                         │
│     ┌───────────────────────────────────────────────────────────┐       │
│     │ 用户输入 (FP32 图片)                                       │       │
│     │         │                                                 │       │
│     │         ▼                                                 │       │
│     │  ┌──────────────┐                                         │       │
│     │  │ Quantize 层  │  FP32 → INT8 (使用 blob scale)           │       │
│     │  └──────┬───────┘                                         │       │
│     │         │                                                 │       │
│     │         ▼                                                 │       │
│     │  ┌──────────────────┐                                     │       │
│     │  │ INT8 Conv 层     │  INT8 x INT8 → INT32                │       │
│     │  │ (INT8 权重)      │  使用 weight_int8_scales            │       │
│     │  └──────┬───────────┘                                     │       │
│     │         │                                                 │       │
│     │         ▼                                                 │       │
│     │  ┌──────────────┐                                         │       │
│     │  │ Requantize 层│  INT32 → INT8 (带激活函数)               │       │
│     │  │              │  scale_in * int32 + bias → ReLU → scale_out│    │
│     │  └──────┬───────┘                                         │       │
│     │         │                                                 │       │
│     │         ▼                                                 │       │
│     │  ┌──────────────────┐                                     │       │
│     │  │ INT8 Conv 层     │  下一个 INT8 卷积                     │       │
│     │  └──────┬───────────┘                                     │       │
│     │         │                                                 │       │
│     │         ▼                                                 │       │
│     │  ... (重复 INT8 Conv + Requantize) ...                      │       │
│     │         │                                                 │       │
│     │         ▼                                                 │       │
│     │  ┌─────────────────┐                                      │       │
│     │  │ Dequantize 层   │  INT32 → FP32 (最后输出)              │       │
│     │  └──────┬──────────┘                                      │       │
│     │         │                                                 │       │
│     │         ▼                                                 │       │
│     │  输出结果 (FP32 概率/类别)                                  │       │
│     └───────────────────────────────────────────────────────────┘       │
│                                                                         │
└─────────────────────────────────────────────────────────────────────────┘
```

***

## 常见问题

### 1. 为什么使用 127 而不是 128？

INT8 范围是 \[-128, 127]，但 NCNN 使用 \[-127, 127] 作为量化范围。

**原因:**

- 对称范围避免边缘情况
- 简化计算逻辑
- 对于实际应用，损失 1/128 的精度影响可忽略

### 2. Per-channel 量化和 Per-tensor 量化怎么选？

| 场景     | 推荐          | 原因             |
| ------ | ----------- | -------------- |
| 卷积层权重  | Per-channel | 不同输出通道的权重分布差异大 |
| 全连接层权重 | Per-tensor  | 权重分布相对均匀       |
| 激活输出   | Per-tensor  | 推理时动态变化，简化处理   |

### 3. INT8 量化后精度下降怎么办？

**解决方案:**

1. **使用 Per-channel 量化** - 比 Per-tensor 精度高 1-2%
2. **增加校准数据量** - ncnn2table 使用更多校准数据
3. **使用 KL 散度校准** - 比简单的 max abs 更精确
4. **混合精度** - 敏感层保持 FP32，其他层用 INT8

### 4. 量化模型如何加载和推理？

```cpp
// 1. 加载模型
ncnn::Net net;
net.load_param("model_int8.param");
net.load_model("model_int8.bin");

// 2. 设置使用 INT8
ncnn::Extractor ex = net.create_extractor();
ex.set_blob_allocator(&allocator);

// 3. 推理（自动使用 INT8 路径）
ex.input("data", in);
ex.extract("output", out);

// 推理时，如果层标记了 int8_scale_term，
// 会自动调用 INT8 优化的 forward() 方法
```

### 5. 量化后推理速度没有提升？

**可能原因:**

1. **CPU 不支持 INT8 指令** - 需要 ARM82 或 x86 VNNI/AVX512
2. **模型太小** - 量化开销可能抵消收益
3. **内存带宽瓶颈** - 量化后计算更快，但可能受内存带宽限制
4. **没有正确启用 INT8** - 检查模型是否有 `int8_scale_term` 参数

**检查方法:**

```bash
# 查看模型是否有 INT8 标记
grep "int8_scale_term" model_int8.param

# 预期输出类似：
# 0=2  (表示 int8_scale_term=2)
```

## 其他框架量化模型支持

### PyTorch 量化模型导入

NCNN 通过 pnnx 工具支持 PyTorch 量化模型的导入。pnnx 可以直接转换 PyTorch 的量化模型到 NCNN 格式：

```bash
# 转换 PyTorch 量化模型
pnnx model_quantized.pt inputshape=[1,3,224,224]
```

**支持的 PyTorch 量化类型：**
- 动态量化 (Dynamic Quantization)
- 静态量化 (Static Quantization)
- 量化感知训练 (Quantization Aware Training)

### ONNX 量化模型导入

NCNN 支持 ONNX 量化模型的导入，包括：
- ONNX Runtime 量化的模型
- TensorRT 量化的模型
- 其他工具量化的 ONNX 模型

```bash
# 转换 ONNX 量化模型
onnx2ncnn model_quantized.onnx model_quantized.param model_quantized.bin
```

### MXNet 量化模型导入

NCNN 支持 MXNet 量化模型的导入：

```bash
# 转换 MXNet 量化模型
mxnet2ncnn model_quantized-symbol.json model_quantized-0000.params model_quantized.param model_quantized.bin
```

## 量化模型部署最佳实践

### 1. 模型选择与准备
- **选择对量化友好的模型结构**：避免使用对量化敏感的操作
- **使用足够的校准数据**：建议使用 100-1000 张代表性图片
- **在训练时考虑量化**：使用量化感知训练可以获得更好的精度

### 2. 量化流程优化
- **先优化浮点模型**：在量化前确保浮点模型已经优化到最佳状态
- **尝试不同的量化方法**：KL 散度校准通常比 min-max 校准精度更高
- **使用通道级量化**：对卷积层权重使用通道级量化可以提高精度

### 3. 部署与调优
- **针对目标硬件优化**：不同硬件平台对量化的支持程度不同
- **使用混合精度**：对精度敏感的层保持浮点计算，其他层使用量化
- **监控推理性能**：使用性能分析工具找出瓶颈

### 4. 常见问题排查
- **精度下降过多**：检查校准数据是否足够，尝试不同的量化方法
- **性能提升不明显**：检查硬件是否支持 INT8 指令，模型是否太小
- **推理错误**：检查模型转换是否正确，输入输出格式是否匹配

## ARM架构量化优化

### ARM架构概述

ARM是移动设备和嵌入式系统中最常用的处理器架构。NCNN针对ARM架构进行了深度优化，特别是在量化计算方面，充分利用ARM的NEON指令集和硬件特性，实现了高效的INT8推理。

### ARM NEON指令集在量化中的应用

NEON是ARM的单指令多数据（SIMD）扩展指令集，允许同时处理多个数据元素，显著提高量化计算的效率。

**NCNN中NEON优化的量化函数：**

```cpp
// src/layer/arm/quantize_arm.cpp
static void quantize(const float* ptr, signed char* s8ptr, const Mat& scale_data, int elemcount, int elempack)
{
    const int scale_data_size = scale_data.w;
    const int size = elemcount * elempack;

    float scale = scale_data[0];
#if __ARM_NEON
    float32x4_t _scale = vdupq_n_f32(scale);
    if (scale_data_size > 1)
    {
        if (elempack == 4)
        {
            _scale = vld1q_f32((const float*)scale_data);
        }
    }
#endif // __ARM_NEON

    int i = 0;
#if __ARM_NEON
    for (; i + 15 < size; i += 16)
    {
        float32x4_t _v0 = vld1q_f32(ptr);
        float32x4_t _v1 = vld1q_f32(ptr + 4);
        float32x4_t _v2 = vld1q_f32(ptr + 8);
        float32x4_t _v3 = vld1q_f32(ptr + 12);
        _v0 = vmulq_f32(_v0, _scale);
        _v1 = vmulq_f32(_v1, _scale);
        _v2 = vmulq_f32(_v2, _scale);
        _v3 = vmulq_f32(_v3, _scale);
        vst1q_s8(s8ptr, vcombine_s8(float2int8(_v0, _v1), float2int8(_v2, _v3)));
        ptr += 16;
        s8ptr += 16;
    }
    // ... 剩余数据处理
#endif // __ARM_NEON
}
```

**关键NEON指令说明：**
- `vld1q_f32`: 加载4个浮点数到NEON寄存器
- `vmulq_f32`: 4个浮点数同时乘以缩放因子
- `float2int8`: 自定义函数，将浮点数转换为INT8
- `vst1q_s8`: 将转换后的INT8数据存储到内存

### ARM架构下的量化性能优化

#### 1. 数据打包优化

NCNN使用数据打包技术，将多个INT8元素打包到一个寄存器中，提高数据处理效率：

```cpp
// src/layer/arm/quantize_arm.cpp
static void quantize_pack4to8(const float* ptr0, const float* ptr1, signed char* s8ptr, const Mat& scale_data, int elemcount)
{
    // 同时处理两个输入通道的数据
    // 将4个float转换为8个INT8
    // 充分利用NEON寄存器的宽度
}
```

#### 2. 汇编级优化

对于性能关键的卷积操作，NCNN使用ARM汇编进行优化：

```cpp
// src/layer/arm/convolutiondepthwise_arm.cpp
#if NCNN_GNU_INLINE_ASM
    if (kernel_w == 3 && kernel_h == 3 && dilation_w == 1 && dilation_h == 1 && stride_w == 1 && stride_h == 1 && (activation_type == 0 || activation_type == 1))
    {
        // 使用汇编实现的3x3深度可分离卷积
        convdw3x3s1_pack8_int8_neon(bottom_blob_bordered, top_blob_int32, weight_data_tm, opt);
        // ...
    }
#endif // NCNN_GNU_INLINE_ASM
```

#### 3. BF16支持

NCNN支持ARMv8.2+的BF16（Brain Float 16）格式，在保持精度的同时提高计算效率：

```cpp
// src/layer/arm/quantize_arm.cpp
#if NCNN_BF16
static void quantize_bf16s(const unsigned short* ptr, signed char* s8ptr, const Mat& scale_data, int elemcount, int elempack)
{
    // BF16到INT8的量化
    float32x4_t _v0 = bfloat2float(vld1_u16(ptr));
    _v0 = vmulq_f32(_v0, _scale0);
    // ...
}
#endif // NCNN_BF16
```

### 不同ARM版本的量化支持差异

| ARM版本 | NEON支持 | BF16支持 | INT8计算优化 | 性能提升 |
|--------|---------|---------|------------|--------|
| ARMv6  | ❌      | ❌      | ❌          | 0%     |
| ARMv7  | ✅      | ❌      | ✅          | 2-3x   |
| ARMv8  | ✅      | ❌      | ✅          | 3-4x   |
| ARMv8.2+ | ✅    | ✅      | ✅          | 4-5x   |
| ARMv9  | ✅      | ✅      | ✅          | 5-6x   |

### ARM平台量化部署最佳实践

1. **选择合适的ARM版本**：优先选择ARMv8.2+平台，支持BF16和更高效的INT8指令
2. **使用数据打包格式**：NCNN的pack4/pack8格式可以显著提高内存访问效率
3. **启用多线程**：利用ARM的多核处理器，通过OpenMP启用多线程计算
4. **针对特定硬件优化**：不同ARM芯片厂商（如Qualcomm、MediaTek、HiSilicon）有各自的优化特性
5. **性能测试**：使用NCNN的benchmark工具测试不同ARM平台的性能

```bash
# 测试ARM平台量化性能
./benchmark -model model_int8.param -model_bin model_int8.bin -input_shape 1,3,224,224 -run 10
```

## 量化前沿技术

### 1. 更低比特量化
NCNN 正在探索 4 比特甚至 2 比特量化技术，进一步压缩模型大小和提高推理速度。

### 2. 自动化量化
使用强化学习或神经网络自动搜索最优量化策略，减少人工调参的工作量。

### 3. 硬件专用量化
针对特定硬件平台优化量化策略，充分发挥硬件的计算能力。

### 4. 量化与其他优化技术结合
将量化与剪枝、知识蒸馏等技术结合，获得更高的压缩比和性能提升。

