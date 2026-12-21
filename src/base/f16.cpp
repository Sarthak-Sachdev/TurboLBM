#include "base/f16.hpp"

#include <bit>

namespace turbolbm {

std::uint16_t f16s_encode(float x) noexcept {
    const float scaled = x * 32768.0f;
    const std::uint32_t b = std::bit_cast<std::uint32_t>(scaled);
    const std::uint32_t sign = (b >> 16) & 0x8000u;
    const std::uint32_t exp = (b >> 23) & 0xFFu;
    const std::uint32_t man = b & 0x7FFFFFu;

    if (exp == 0xFFu) {
        if (man != 0u) return static_cast<std::uint16_t>(sign | 0x7E00u);
        return static_cast<std::uint16_t>(sign | 0x7C00u);
    }
    const int e = static_cast<int>(exp) - 127;
    if (e > 15) return static_cast<std::uint16_t>(sign | 0x7C00u);
    if (exp == 0u || e < -25) return static_cast<std::uint16_t>(sign);

    std::uint32_t mant = man | 0x800000u;
    int shift;
    std::uint32_t base;
    if (e >= -14) {
        shift = 13;
        base = static_cast<std::uint32_t>(e + 15) << 10;
        mant &= 0x7FFFFFu;
    } else {
        shift = 13 + (-14 - e);
        base = 0u;
    }
    std::uint32_t q = mant >> shift;
    const std::uint32_t rem = mant & ((1u << shift) - 1u);
    const std::uint32_t half = 1u << (shift - 1);
    if (rem > half || (rem == half && (q & 1u))) ++q;
    return static_cast<std::uint16_t>(sign | (base + q));
}

float f16s_decode(std::uint16_t h) noexcept {
    const std::uint32_t sign = (static_cast<std::uint32_t>(h) & 0x8000u) << 16;
    const std::uint32_t exp = (h >> 10) & 0x1Fu;
    const std::uint32_t man = h & 0x3FFu;
    std::uint32_t bits;
    if (exp == 0x1Fu) {
        bits = sign | 0x7F800000u | (man << 13);
        return std::bit_cast<float>(bits);
    }
    if (exp == 0u) {
        if (man == 0u) return std::bit_cast<float>(sign);
        const float v = static_cast<float>(man) * 5.9604644775390625e-8f;
        return std::bit_cast<float>(sign | std::bit_cast<std::uint32_t>(v * 3.0517578125e-5f));
    }
    bits = sign | ((exp + 112u) << 23) | (man << 13);
    return std::bit_cast<float>(bits) * 3.0517578125e-5f;
}

}
