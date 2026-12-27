#pragma once

#include "Img.hpp"
#include "MatrixBuffer.hpp"
#include "Minutiae.hpp"

namespace fingerprint_parallel {
namespace core {

/**
 * @brief Class matches fingerprint
 */
class Matcher {
   private:
    OclInfo ocl_info;
    cl::Program program;

   public:
    Matcher(OclInfo ocl_info);

    /**
     * @brief Calculate matching score between 2 fingerprint
     *
     * @param fingerprint1
     * @param fingerprint2
     * @return float value which is matching score
     */
    float matchAlg1(MatrixBuffer<uint8_t> &fingerprint1,
                    MatrixBuffer<uint8_t> &fingerprint2);

    float matchAlg2(MatrixBuffer<uint8_t> &fingerprint1,
                    MatrixBuffer<uint8_t> &fingerprint2);

    float matchAlg2_cpu_backend(std::vector<Minutiae> &fingerprint1,
                    std::vector<Minutiae> &fingerprint2);
};

}  // namespace core
}  // namespace fingerprint_parallel