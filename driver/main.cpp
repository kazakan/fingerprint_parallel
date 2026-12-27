
#include "main.hpp"

#include <FreeImage.h>

#include <filesystem>
#include <memory>
#include <vector>

#include "ImgTransform.hpp"
#include "Matcher.hpp"
#include "MatrixBuffer.hpp"
#include "Minutiae.hpp"
#include "MinutiaeDetector.hpp"
#include "OclInfo.hpp"
#include "ScalarBuffer.hpp"

#define MAX_SOURCE_SIZE (0x100000)

using namespace std;

namespace fingerprint_parallel {
namespace driver {

using namespace fingerprint_parallel::core;

string readFile(string path) {
    ifstream ifs(path);
    return string((istreambuf_iterator<char>(ifs)),
                  (istreambuf_iterator<char>()));
}

vector<Minutiae> preprocess(Img& img, OclInfo& ocl_info,
                            ImgTransform& img_transformer,
                            ImgStatics& img_statics, MinutiaeDetector& detector,
                            const string& resultPrefix = "",
                            bool save = false) {
    cl::ImageFormat imgFormat(CL_RGBA, CL_UNSIGNED_INT8);
    unique_ptr<MatrixBuffer<BYTE>> mainBuffer =
        make_unique<MatrixBuffer<BYTE>>(img.width(), img.height());
    MatrixBuffer<BYTE> tmpBuffer(img.width(), img.height());

    cl::Image2D climg(ocl_info.ctx_, CL_MEM_READ_WRITE, imgFormat, img.width(),
                      img.height(), 0, 0);

    int err = ocl_info.queue_.enqueueWriteImage(climg, CL_FALSE, {0, 0, 0},
                                                {img.width(), img.height(), 1},
                                                0, 0, img.data());
    if (err) throw OclException("Error while enqueue image", err);

    mainBuffer->create_buffer(&ocl_info);
    tmpBuffer.create_buffer(&ocl_info);

    img_transformer.to_gray_scale(climg, tmpBuffer);
    img_transformer.copy(tmpBuffer, *mainBuffer);

    mainBuffer->to_host();

    if (save) {
        Img resultGray(*mainBuffer);
        resultGray.save_image(resultPrefix + "resultGray.png");
    }

    // negate

    img_transformer.negate(*mainBuffer, tmpBuffer);
    img_transformer.copy(tmpBuffer, *mainBuffer);
    mainBuffer->to_host();

    if (save) {
        Img resultNegate(*mainBuffer);
        resultNegate.save_image(resultPrefix + "resultNegate.png");
    }

    // gaussian filter
    img_transformer.gaussian_filter(*mainBuffer, tmpBuffer);
    img_transformer.copy(tmpBuffer, *mainBuffer);

    mainBuffer->to_host();

    if (save) {
        Img resultGaussian(*mainBuffer);
        resultGaussian.save_image(resultPrefix + "resultGaussian.png");
    }

    // normalize
    ScalarBuffer<float> mean;
    ScalarBuffer<float> var;

    mean.create_buffer(&ocl_info);
    var.create_buffer(&ocl_info);

    img_statics.mean(*mainBuffer, mean);
    img_statics.var(*mainBuffer, var);

    img_transformer.normalize(*mainBuffer, tmpBuffer, 128, 1000, mean, var);
    img_transformer.copy(tmpBuffer, *mainBuffer);

    mainBuffer->to_host();

    if (save) {
        Img resultNormalize(*mainBuffer);
        resultNormalize.save_image(resultPrefix + "resultNormalize.png");
    }

    // dynamic thresholding
    // img_transformer.applyDynamicThresholding(*mainBuffer, tmpBuffer,
    // 3, 1.001); img_transformer.copy(tmpBuffer, *mainBuffer);

    // mainBuffer->toHost(ocl_info);
    // Img resultDynamicThresholding(*mainBuffer);
    // resultDynamicThresholding.saveImage(resultPrefix+"resultDynamicThresholding.png");

    // binarize
    img_transformer.binarize(*mainBuffer, tmpBuffer, 200);
    img_transformer.copy(tmpBuffer, *mainBuffer);

    mainBuffer->to_host();

    if (save) {
        Img resultBinarize(*mainBuffer);
        resultBinarize.save_image(resultPrefix + "resultBinarize.png");
    }

    // thinning
    img_transformer.thinning8(*mainBuffer, tmpBuffer);
    img_transformer.copy(tmpBuffer, *mainBuffer);

    mainBuffer->to_host();

    if (save) {
        Img resultThinning(*mainBuffer);
        resultThinning.save_image(resultPrefix + "resultThinning.png");
    }

    // cross number
    detector.apply_cross_number(*mainBuffer, tmpBuffer);
    img_transformer.copy(tmpBuffer, *mainBuffer);
    tmpBuffer.to_host();

    detector.remove_false_minutiae(*mainBuffer, tmpBuffer);
    img_transformer.copy(tmpBuffer, *mainBuffer);
    tmpBuffer.to_host();

    Img resultCrossNumber(tmpBuffer);

    vector<Minutiae> minutiaes;

    for (int i = 0; i < tmpBuffer.size(); ++i) {
        BYTE val = tmpBuffer.data()[i];
        if (val != 0) {
            // cout << "Found type " << (int)val << " at " << i << "\n";
            tmpBuffer.data()[i] = 255;  // for visualize

            if (val == 1) {  // B
                resultCrossNumber.data()[i * 4] = 255;
                resultCrossNumber.data()[i * 4 + 1] = 0;
                resultCrossNumber.data()[i * 4 + 2] = 0;
                resultCrossNumber.data()[i * 4 + 3] = 255;
            } else if (val == 3) {  // G
                resultCrossNumber.data()[i * 4] = 0;
                resultCrossNumber.data()[i * 4 + 1] = 255;
                resultCrossNumber.data()[i * 4 + 2] = 0;
                resultCrossNumber.data()[i * 4 + 3] = 255;
            } else if (val == 4) {  // R
                resultCrossNumber.data()[i * 4] = 0;
                resultCrossNumber.data()[i * 4 + 1] = 0;
                resultCrossNumber.data()[i * 4 + 2] = 255;
                resultCrossNumber.data()[i * 4 + 3] = 255;
            }

            if (val == 3 || val == 4) {
                minutiaes.push_back(
                    Minutiae{static_cast<int16_t>(i % img.width()),
                             static_cast<int16_t>(i / img.height()), val});
            }

        } else {
            tmpBuffer.data()[i] = 0;
        }
    }

    resultCrossNumber.save_image(resultPrefix + "resultCrossNumber.png");

    return minutiaes;
}

void run(vector<pair<string, string>> path_pairs, ofstream& write_file) {
    cl_int err = 0;
    FreeImage_Initialise(true);

    // Show opencl information
    // OclInfo::showPlatformInfos();

    // LOG("Running");

    // init opencl
    OclInfo ocl_info = OclInfo::init_opencl();
    DLOG("Opencl initialized");

    // init kernels
    ImgTransform img_transformer(ocl_info);
    ImgStatics img_statics(ocl_info);
    MinutiaeDetector detector(ocl_info);
    Matcher matcher(ocl_info);

    LOG("kernel loaded");

    // load image
    for (const pair<string, string>& path_pair : path_pairs) {
        Img img1(path_pair.first);
        Img img2(path_pair.second);

        LOG("Image loaded");

        vector<Minutiae> minutiaes1 = preprocess(
            img1, ocl_info, img_transformer, img_statics, detector, "img1_");
        vector<Minutiae> minutiaes2 = preprocess(
            img2, ocl_info, img_transformer, img_statics, detector, "img2_");

        LOG("Image Preprocessed");

        float prob = matcher.matchAlg2_cpu_backend(minutiaes1, minutiaes2);

        LOG("Matching prob %f", prob);

        if (write_file.is_open()) {
            write_file << path_pair.first << " " << path_pair.second << " "
                       << prob << std::endl;
        }
    }

    FreeImage_DeInitialise();
}

}  // namespace driver
}  // namespace fingerprint_parallel

// driver code
int main(int argc, char** argv) {
    cout << argv[0] << endl;

    string pathPrefix = "./data/DB1_B/";
    string filePath = "test.txt";

    vector<std::string> file_names;

    vector<pair<string, string>> image_name_pairs;

    for (const auto& entry : std::filesystem::directory_iterator(pathPrefix)) {
        file_names.push_back(entry.path().string());
    }

    for (const string& path1 : file_names) {
        for (const string& path2 : file_names) {
            image_name_pairs.push_back({path1, path2});
        }
    }

    ofstream write_file(filePath.data());

    fingerprint_parallel::driver::run(image_name_pairs, write_file);

    if (write_file.is_open()) {
        write_file.close();
    }

    return 0;
}
