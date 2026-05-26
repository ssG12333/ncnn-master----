# 第5章 网络加载与解析

## 5.1 模型文件格式

### 5.1.1 NCNN模型文件

NCNN使用两种文件来存储模型：

1. **.param文件**：存储网络结构和参数
2. **.bin文件**：存储网络权重

### 5.1.2 .param文件格式

.param文件是文本格式，包含以下内容：

1. **魔数**：标识文件版本
2. **层数量**：网络中层的总数
3. **Blob数量**：网络中Blob的总数
4. **层定义**：每个层的类型、名称、输入输出等
5. **参数定义**：每层的参数配置

### 5.1.3 .bin文件格式

.bin文件是二进制格式，包含：

1. **魔数**：标识文件版本
2. **层数量**：与.param文件对应
3. **Blob数量**：与.param文件对应
4. **权重数据**：按层存储的权重参数

## 5.2 参数加载流程

### 5.2.1 加载.param文件

`load_param`方法负责加载.param文件：

1. **读取魔数**：验证文件版本
2. **读取层和Blob数量**：确定网络规模
3. **创建层实例**：根据层类型创建对应的层实例
4. **解析层参数**：读取每层的参数配置
5. **构建网络结构**：建立层与层之间的连接关系

#### 核心代码分析

```cpp
int Net::load_param(const DataReader& dr)
{
    // 读取魔数
    int magic = 0;
    SCAN_VALUE("%d", magic)
    if (magic != 7767517)
    {
        NCNN_LOGE("param is too old, please regenerate");
        return -1;
    }

    // 读取层和Blob数量
    int layer_count = 0;
    int blob_count = 0;
    SCAN_VALUE("%d", layer_count)
    SCAN_VALUE("%d", blob_count)

    // 分配存储空间
    d->layers.resize((size_t)layer_count);
    d->blobs.resize((size_t)blob_count);

    // 解析每层
    for (int i = 0; i < layer_count; i++)
    {
        // 读取层类型和名称
        char layer_type[256];
        char layer_name[256];
        int bottom_count = 0;
        int top_count = 0;
        SCAN_VALUE("%255s", layer_type)
        SCAN_VALUE("%255s", layer_name)
        SCAN_VALUE("%d", bottom_count)
        SCAN_VALUE("%d", top_count)

        // 创建层实例
        Layer* layer = create_overwrite_builtin_layer(layer_type);
        // ... 其他层创建逻辑

        // 解析输入输出
        // ... 解析逻辑

        // 加载层参数
        int pdlr = pd.load_param(dr);
        int lr = layer->load_param(pd);

        // 设置层信息
        d->layers[i] = layer;
    }

    // 更新输入输出索引
    d->update_input_output_indexes();
    d->update_input_output_names();

    return 0;
}
```

### 5.2.2 加载.bin文件

`load_model`方法负责加载.bin文件：

1. **读取魔数**：验证文件版本
2. **读取层和Blob数量**：与.param文件验证
3. **加载权重数据**：为每层加载对应的权重
4. **内存管理**：优化权重数据的存储

## 5.3 网络构建过程

### 5.3.1 层的创建

NCNN支持多种方式创建层：

1. **内置层**：通过`create_layer_cpu`创建CPU实现的层
2. **Vulkan层**：通过`create_layer_vulkan`创建GPU实现的层
3. **自定义层**：通过`create_custom_layer`创建自定义层
4. **覆盖层**：通过`create_overwrite_builtin_layer`覆盖内置层

### 5.3.2 Blob的创建

Blob在网络构建过程中自动创建：

1. **输入Blob**：由输入层创建
2. **中间Blob**：由层的输出创建
3. **输出Blob**：没有消费者的Blob

### 5.3.3 网络拓扑构建

网络拓扑通过以下方式构建：

1. **层的连接**：通过bottoms和tops数组记录层之间的连接
2. **Blob的生产者/消费者**：记录每个Blob的来源和去向
3. **输入输出识别**：自动识别网络的输入和输出

## 5.4 自定义层注册

### 5.4.1 注册自定义层

NCNN支持注册自定义层：

1. **通过类型名称注册**：

```cpp
int Net::register_custom_layer(const char* type, layer_creator_func creator, layer_destroyer_func destroyer, void* userdata)
```

2. **通过索引注册**：

```cpp
int Net::register_custom_layer(int index, layer_creator_func creator, layer_destroyer_func destroyer, void* userdata)
```

### 5.4.2 自定义层实现

实现自定义层需要：

1. **继承Layer类**：

```cpp
class MyCustomLayer : public Layer
{
public:
    virtual int load_param(const ParamDict& pd);
    virtual int load_model(const ModelBin& mb);
    virtual int forward(const Mat& bottom_blob, Mat& top_blob, const Option& opt) const;
};
```

2. **实现必要方法**：
   - `load_param`：加载层参数
   - `load_model`：加载层权重
   - `forward`：执行前向计算

3. **注册层**：

```cpp
// 创建层的函数
static Layer* create_my_custom_layer()
{
    return new MyCustomLayer;
}

// 销毁层的函数
static void destroy_my_custom_layer(Layer* layer)
{
    delete layer;
}

// 注册层
net.register_custom_layer("MyCustom", create_my_custom_layer, destroy_my_custom_layer);
```

## 5.5 模型优化

### 5.5.1 模型转换

NCNN提供了多种模型转换工具：

1. **caffe2ncnn**：将Caffe模型转换为NCNN格式
2. **pytorch2ncnn**：将PyTorch模型转换为NCNN格式
3. **onnx2ncnn**：将ONNX模型转换为NCNN格式
4. **darknet2ncnn**：将Darknet模型转换为NCNN格式

### 5.5.2 模型压缩

NCNN支持多种模型压缩技术：

1. **量化**：将浮点模型转换为整数模型
2. **剪枝**：移除不重要的权重和神经元
3. **知识蒸馏**：将大模型的知识转移到小模型

### 5.5.3 模型优化策略

1. **层融合**：将多个层融合为一个层，减少计算和内存开销
2. **批量归一化折叠**：将批量归一化参数折叠到权重中
3. **内存布局优化**：根据硬件特性优化内存布局

## 5.6 加载过程的错误处理

### 5.6.1 常见错误

1. **文件格式错误**：模型文件格式不正确
2. **版本不兼容**：模型文件版本过旧
3. **层类型不存在**：模型中包含未注册的层类型
4. **参数错误**：层参数配置不正确
5. **内存不足**：内存不足以加载模型

### 5.6.2 错误处理策略

1. **错误检测**：在加载过程中进行各种错误检测
2. **错误报告**：详细报告错误原因和位置
3. **优雅降级**：在可能的情况下进行优雅降级
4. **资源清理**：在错误发生时清理已分配的资源

## 5.7 模型加载的性能优化

### 5.7.1 加载速度优化

1. **内存映射**：使用内存映射技术加载大型模型
2. **并行加载**：使用多线程并行加载模型
3. **缓存机制**：缓存已加载的模型，避免重复加载

### 5.7.2 内存使用优化

1. **按需加载**：只加载必要的部分
2. **内存复用**：复用内存缓冲区
3. **压缩存储**：对权重数据进行压缩存储

## 5.8 小结

网络加载与解析是NCNN推理的重要环节，它负责将训练好的模型转换为可执行的网络结构。理解NCNN的模型文件格式和加载流程，对于掌握NCNN的工作原理和优化方法至关重要。

在接下来的章节中，我们将深入探讨NCNN的推理执行流程，了解其如何高效地执行神经网络的前向传播。