#include "Matcher.hpp"

#include <cmath>
#include <queue>
#include <utility>

#include "Minutiae.hpp"
#include "Triangle.hpp"
#include "ocl_core_src.hpp"

namespace fingerprint_parallel {
namespace core {

Matcher::Matcher(OclInfo ocl_info) {
    this->ocl_info = ocl_info;
    cl::Program::Sources sources;
    sources.push_back(ocl_src_match);
    this->program = cl::Program(ocl_info.ctx_, sources);

    cl_int err = this->program.build(ocl_info.devices_);
    if (err) throw OclBuildException(err);
}

float Matcher::matchAlg1(MatrixBuffer<uint8_t> &fingerprint1,
                         MatrixBuffer<uint8_t> &fingerprint2) {
    cl::Kernel kernel(program, "matchAlgorithm1");

    const size_t group_size = 8;
    const int W = fingerprint2.width();
    const int H = fingerprint2.height();

    cl::NDRange local_work_size(group_size, group_size);
    cl::NDRange n_groups((W + (group_size - 1)) / group_size,
                         (H + (group_size - 1)) / group_size);
    cl::NDRange global_work_size(group_size * n_groups.get()[0],
                                 group_size * n_groups.get()[1]);

    kernel.setArg(0, *fingerprint1.buffer());
    kernel.setArg(1, *fingerprint2.buffer());
    kernel.setArg(2, W);
    kernel.setArg(3, H);

    cl_int err = ocl_info.queue_.enqueueNDRangeKernel(
        kernel, cl::NullRange, global_work_size, local_work_size);

    if (err) throw OclKernelEnqueueError(err);

    return 0.64f;
}

float Matcher::matchAlg2(MatrixBuffer<uint8_t> &fingerprint1,
                         MatrixBuffer<uint8_t> &fingerprint2) {
    fingerprint1.to_host();
    fingerprint2.to_host();

    const int W = fingerprint2.width();
    const int H = fingerprint2.height();

    std::vector<std::pair<std::pair<int, int>, int>> points1;
    for (int i = 0; i < fingerprint1.size(); ++i) {
        const int cn = fingerprint1.data()[i];

        if (cn != 0) points1.push_back({{i % W, i / W}, cn});
    }

    std::vector<std::pair<std::pair<int, int>, int>> points2;
    for (int i = 0; i < fingerprint2.size(); ++i) {
        const int cn = fingerprint2.data()[i];

        if (cn != 0) points2.push_back({{i % W, i / W}, cn});
    }

    int p1 = 0;
    int p2 = 0;

    const auto distSquare = [](std::pair<std::pair<int, int>, int> &p1,
                               std::pair<std::pair<int, int>, int> &p2) {
        const int p1x = p1.first.first;
        const int p1y = p1.first.second;
        const int p2x = p2.first.first;
        const int p2y = p2.first.second;

        const int dx = p1x - p2x;
        const int dy = p1y - p2y;
        return dx * dx + dy * dy;
    };

    const auto abs = [](int a) { return a > 0 ? a : -a; };

    int match = 0;
    while ((p1 < points1.size() - 1) && (p2 < points2.size() - 1)) {
        int d1 = abs(distSquare(points1[p1], points1[p1 + 1]));
        int d2 = abs(distSquare(points2[p2], points2[p2 + 1]));
        if (abs(d1 - d2) < 1000) {
            ++match;
        }
        ++p1, ++p2;
    }

    return ((float)match) / (std::min(points1.size(), points2.size()) - 1);
}

float Matcher::matchAlg2_cpu_backend(std::vector<Minutiae> &fingerprint1,
                                     std::vector<Minutiae> &fingerprint2) {
    std::vector<Triangle> triangle_set1;
    std::vector<Triangle> triangle_set2;

    auto make_triangle_set = [](const std::vector<Minutiae> &fingerprint,
                                std::vector<Triangle> &triangle_set) {
        for (int i = 0; i < fingerprint.size(); ++i) {
            const Minutiae current_minutiae = fingerprint[i];

            const auto get_dist_square = [](const Minutiae &p1,
                                            const Minutiae &p2) {
                int dx = p1.x - p2.x;
                int dy = p1.y - p2.y;
                return dx * dx + dy * dy;
            };

            const auto compare_minutiae_by_dist = [&](const Minutiae p1,
                                                      const Minutiae p2) {
                float d1 = get_dist_square(current_minutiae, p1);
                float d2 = get_dist_square(current_minutiae, p2);

                return d1 < d2;
            };

            // Get two closest minutiae from current minutiae
            Minutiae p1{9999, 9999};  // closest
            Minutiae p2{9999, 9999};  // second closest

            int cnt = 0;

            for (int j = 0; j < fingerprint.size(); ++j) {
                if (i == j) continue;

                if (cnt == 0) {
                    p1 = fingerprint[j];
                    ++cnt;
                } else if (cnt == 1) {
                    if (compare_minutiae_by_dist(fingerprint[j], p1)) {
                        p2 = p1;
                        p1 = fingerprint[j];
                    } else {
                        p2 = fingerprint[j];
                    }
                    ++cnt;
                } else {
                    if (compare_minutiae_by_dist(fingerprint[j], p2)) {
                        p2 = fingerprint[j];
                    }

                    if (compare_minutiae_by_dist(fingerprint[j], p1)) {
                        p2 = p1;
                        p1 = fingerprint[j];
                    }
                }
            }

            // Create triangle
            const float distance1 = static_cast<float>(
                std::sqrt(get_dist_square(current_minutiae, p1)));
            const float distance2 = static_cast<float>(
                std::sqrt(get_dist_square(current_minutiae, p2)));

            const float dx1 = p1.x - current_minutiae.x;
            const float dy1 = p1.y - current_minutiae.y;
            const float dx2 = p2.x - current_minutiae.x;
            const float dy2 = p2.y - current_minutiae.y;
            const float cosine =
                (dx1 * dx2 + dy1 * dy2) / (distance1 * distance2);

            Triangle triangle{distance1,         distance2,
                              std::acos(cosine), current_minutiae.type,
                              p1.type,           p2.type};

            triangle_set.push_back(triangle);
        }
    };

    make_triangle_set(fingerprint1, triangle_set1);
    make_triangle_set(fingerprint2, triangle_set2);

    auto check_triangle_similar = [](const Triangle &t1, const Triangle &t2) {
        const float dist_threshold = 3;
        const float angle_threshold = (5.0f / 180.0f) * 3.141592;

        if (t1.type1 != t2.type1 || t1.type2 != t2.type2 ||
            t1.type3 != t2.type3) {
            return false;
        }

        if (std::abs(t1.len1 - t2.len1) > dist_threshold ||
            std::abs(t1.len2 - t2.len2) > dist_threshold ||
            std::abs(t1.angle - t2.angle) > angle_threshold) {
            return false;
        }

        return true;
    };

    const int N1 = triangle_set1.size();
    const int N2 = triangle_set2.size();

    int matched = 0;
    for (int i = 0; i < N1; ++i) {
        for (int j = 0; j < N2; ++j) {
            if (check_triangle_similar(triangle_set1[i], triangle_set2[j])) {
                ++matched;
                break;
            }
        }
    }

    return static_cast<float>(matched) / std::max(N1, N2);
}

}  // namespace core
}  // namespace fingerprint_parallel