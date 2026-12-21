#include "model/gen_storage/f16c_soft.hpp"

#include <bit>

namespace turbolbm::model {
namespace {

using uint = std::uint32_t;
using ushort = std::uint16_t;

uint CLZ(const uint x) { return static_cast<uint>(std::countl_zero(x)); }

#include "model/gen_storage/f16c_soft.inc"

TURBOLBM_F16C_SOFT_DEC_TOKENS
TURBOLBM_F16C_SOFT_ENC_TOKENS

}

std::uint16_t f16c_soft_encode(std::uint32_t fp32_bits) noexcept { return turbolbm_f16c_enc(fp32_bits); }
std::uint32_t f16c_soft_decode(std::uint16_t h) noexcept { return turbolbm_f16c_dec(h); }

}
