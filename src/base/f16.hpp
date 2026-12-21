#pragma once

#include <cstdint>

namespace turbolbm {

std::uint16_t f16s_encode(float x) noexcept;
float         f16s_decode(std::uint16_t h) noexcept;

}
