#include <iostream>
#include <ncnn/net.h>
#include <ncnn/layer.h>

// 自定义层类
class MyCustomLayer : public ncnn::Layer
{
public:
    MyCustomLayer()
    {
        one_blob_only = true;
        support_inplace = false;
    }
    
    virtual int load_param(const ncnn::ParamDict& pd)
    {
        scale = pd.get(0, 1.0f);
        bias = pd.get(1, 0.0f);
        return 0;
    }
    
    virtual int forward(const ncnn::Mat& bottom_blob, ncnn::Mat& top_blob, const ncnn::Option& opt) const
    {
        int w = bottom_blob.w;
        int h = bottom_blob.h;
        int c = bottom_blob.c;
        
        top_blob.create(w, h, c, bottom_blob.elemsize, opt.blob_allocator);
        if (top_blob.empty())
            return -100;
        
        #pragma omp parallel for num_threads(opt.num_threads)
        for (int q = 0; q < c; q++)
        {
            const float* ptr = bottom_blob.channel(q);
            float* outptr = top_blob.channel(q);
            
            for (int i = 0; i < w * h; i++)
            {
                outptr[i] = ptr[i] * scale + bias;
            }
        }
        
        return 0;
    }
    
private:
    float scale;
    float bias;
};

// 创建层的函数
static ncnn::Layer* create_mycustomlayer()
{
    return new MyCustomLayer;
}

// 销毁层的函数
static void destroy_mycustomlayer(ncnn::Layer* layer)
{
    delete layer;
}

int main()
{
    // 创建网络
    ncnn::Net net;
    
    // 注册自定义层
    net.register_custom_layer("MyCustom", create_mycustomlayer, destroy_mycustomlayer);
    
    // 加载包含自定义层的模型
    std::cout << "Loading model with custom layer..." << std::endl;
    int ret = net.load_param("models/custom_model.param");
    if (ret != 0)
    {
        std::cerr << "Failed to load param file" << std::endl;
        return -1;
    }
    
    ret = net.load_model("models/custom_model.bin");
    if (ret != 0)
    {
        std::cerr << "Failed to load model file" << std::endl;
        return -1;
    }
    
    // 创建输入数据
    ncnn::Mat input(10, 10, 1);
    for (int i = 0; i < 100; i++)
    {
        input[i] = i * 0.1f;
    }
    
    // 执行推理
    ncnn::Extractor ex = net.create_extractor();
    ex.input("input", input);
    
    ncnn::Mat output;
    ex.extract("output", output);
    
    // 输出结果
    std::cout << "Input shape: " << input.w << "x" << input.h << "x" << input.c << std::endl;
    std::cout << "Output shape: " << output.w << "x" << output.h << "x" << output.c << std::endl;
    
    std::cout << "Input[0]: " << input[0] << std::endl;
    std::cout << "Output[0]: " << output[0] << std::endl;
    
    return 0;
}
