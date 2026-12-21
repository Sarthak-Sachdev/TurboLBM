#pragma once

#include <cstdint>

namespace turbolbm::model {

std::uint16_t f16c_soft_encode(std::uint32_t fp32_bits) noexcept;
std::uint32_t f16c_soft_decode(std::uint16_t h) noexcept;

}
