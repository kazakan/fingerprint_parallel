#pragma once

#include <cstdint>

namespace fingerprint_parallel {
namespace core {

/**
 * @brief Triangle data without absolute position
 */
struct Triangle {
  float len1;
  float len2;
  float angle;
  
  uint8_t type1;
  uint8_t type2;
  uint8_t type3;
};

}  // namespace core
}  // namespace fingerprint_parallel