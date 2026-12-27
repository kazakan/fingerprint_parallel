#pragma once

#include <cstdint>

namespace fingerprint_parallel {
namespace core {

/**
 * @brief Struct represents single minutiae
 */
struct Minutiae {
  int16_t x;
  int16_t y;
  uint8_t type;
};

}  // namespace core
}  // namespace fingerprint_parallel