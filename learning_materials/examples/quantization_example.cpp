#include <iostream>
#include <ncnn/net.h>
#include <ncnn/mat.h>

int main()
{
    // 创建一个简单的网络
    ncnn::Net net;
    
    // 加载浮点模型
    std::cout << "Loading float model..." << std::endl;
    int ret = net.load_param("models/mobilenet.param");
    if (ret != 0)
    {
        std::cerr << "Failed to load param file" << std::endl;
        return -1;
    }
    
    ret = net.load_model("models/mobilenet.bin");
    if (ret != 0)
    {
        std::cerr << "Failed to load model file" << std::endl;
        return -1;
    }
    
    // 创建输入数据
    ncnn::Mat input(224, 224, 3);
    input.fill(0.5f);
    
    // 测试浮点模型
    std::cout << "Testing float model..." << std::endl;
    ncnn::Extractor ex = net.create_extractor();
    ex.set_num_threads(4);
    ex.input("data", input);
    
    ncnn::Mat float_output;
    ex.extract("prob", float_output);
    
    std::cout << "Float model output shape: " << float_output.w << "x" << float_output.h << "x" << float_output.c << std::endl;
    std::cout << "Float model output[0]: " << float_output[0] << std::endl;
    
    // 清理网络
    net.clear();
    
    // 加载量化模型
    std::cout << "\nLoading quantized model..." << std::endl;
    ret = net.load_param("models/mobilenet_int8.param");
    if (ret != 0)
    {
        std::cerr << "Failed to load quantized param file" << std::endl;
        return -1;
    }
    
    ret = net.load_model("models/mobilenet_int8.bin");
    if (ret != 0)
    {
        std::cerr << "Failed to load quantized model file" << std::endl;
        return -1;
    }
    
    // 测试量化模型
    std::cout << "Testing quantized model..." << std::endl;
    ex = net.create_extractor();
    ex.set_num_threads(4);
    ex.input("data", input);
    
    ncnn::Mat quantized_output;
    ex.extract("prob", quantized_output);
    
    std::cout << "Quantized model output shape: " << quantized_output.w << "x" << quantized_output.h << "x" << quantized_output.c << std::endl;
    std::cout << "Quantized model output[0]: " << quantized_output[0] << std::endl;
    
    // 比较结果
    float diff = 0.0f;
    for (int i = 0; i < float_output.w; i++)
    {
        diff += fabs(float_output[i] - quantized_output[i]);
    }
    std::cout << "\nAverage difference: " << diff / float_output.w << std::endl;
    
    return 0;
}
