#include <iostream>
#include <opencv2/opencv.hpp>
#include <ncnn/net.h>

int main()
{
    // 加载模型
    ncnn::Net net;
    
    std::cout << "Loading model..." << std::endl;
    int ret = net.load_param("models/squeezenet_v1.1.param");
    if (ret != 0)
    {
        std::cerr << "Failed to load param file" << std::endl;
        return -1;
    }
    
    ret = net.load_model("models/squeezenet_v1.1.bin");
    if (ret != 0)
    {
        std::cerr << "Failed to load model file" << std::endl;
        return -1;
    }
    
    // 加载图像
    cv::Mat img = cv::imread("test.jpg");
    if (img.empty())
    {
        std::cerr << "Failed to load image" << std::endl;
        return -1;
    }
    
    // 预处理
    cv::resize(img, img, cv::Size(227, 227));
    
    // 转换为NCNN格式
    ncnn::Mat input = ncnn::Mat::from_pixels(img.data, ncnn::Mat::PIXEL_BGR, img.cols, img.rows);
    
    // 归一化
    const float mean_vals[3] = {104.0f, 117.0f, 123.0f};
    input.substract_mean_normalize(mean_vals, nullptr);
    
    // 创建提取器
    ncnn::Extractor ex = net.create_extractor();
    ex.set_num_threads(4);
    ex.set_light_mode(true);
    
    // 设置输入
    ex.input("data", input);
    
    // 执行推理
    ncnn::Mat output;
    ex.extract("prob", output);
    
    // 后处理
    cv::Mat prob(output.w, 1, CV_32F, output.data);
    cv::Point classIdPoint;
    double confidence;
    cv::minMaxLoc(prob, NULL, &confidence, NULL, &classIdPoint);
    int classId = classIdPoint.x;
    
    // 加载标签
    std::vector<std::string> labels;
    std::ifstream label_file("synset_words.txt");
    if (label_file.is_open())
    {
        std::string line;
        while (std::getline(label_file, line))
        {
            labels.push_back(line);
        }
        label_file.close();
    }
    
    // 输出结果
    std::cout << "Predicted class: " << classId << std::endl;
    if (classId < labels.size())
    {
        std::cout << "Class name: " << labels[classId] << std::endl;
    }
    std::cout << "Confidence: " << confidence << std::endl;
    
    return 0;
}
