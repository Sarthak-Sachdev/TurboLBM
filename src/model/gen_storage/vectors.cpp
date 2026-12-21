#include <array>

#include "model/gen_storage/selftest.hpp"

namespace turbolbm::model {

std::span<const F16sVector> f16s_vectors() {
    static const std::array<F16sVector, 19> rows{{
        {"zero", 0x00000000u, 0x0000, 0x00000000u, false},
        {"negative zero", 0x80000000u, 0x8000, 0x80000000u, false},
        {"negative FP32 subnormal", 0x80000001u, 0x8000, 0x80000000u, false},
        {"one", 0x3F800000u, 0x7800, 0x3F800000u, false},
        {"1/3", 0x3EAAAAABu, 0x7155, 0x3EAAA000u, false},
        {"1/36", 0x3CE38E39u, 0x631C, 0x3CE38000u, false},
        {"-0.7", 0xBF333333u, 0xF59A, 0xBF334000u, false},
        {"tie 1+2^-11", 0x3F801000u, 0x7800, 0x3F800000u, false},
        {"tie 1+3*2^-11", 0x3F803000u, 0x7802, 0x3F804000u, false},
        {"largest value", 0x3FFFE000u, 0x7BFF, 0x3FFFE000u, false},
        {"tie 2-2^-11", 0x3FFFF000u, 0x7C00, 0x7F800000u, false},
        {"just below 2-2^-11", 0x3FFFEFFFu, 0x7BFF, 0x3FFFE000u, false},
        {"2", 0x40000000u, 0x7C00, 0x7F800000u, false},
        {"smallest normal 2^-29", 0x31000000u, 0x0400, 0x31000000u, false},
        {"smallest subnormal 2^-39", 0x2C000000u, 0x0001, 0x2C000000u, false},
        {"tie 2^-40", 0x2B800000u, 0x0000, 0x00000000u, false},
        {"tie 3*2^-40", 0x2C400000u, 0x0002, 0x2C800000u, false},
        {"1e-10", 0x2EDBE6FFu, 0x0037, 0x2EDC0000u, false},
        {"NaN", 0x7FC00000u, 0x7E00, 0x7FC00000u, true},
    }};
    return rows;
}

std::span<const F16cVector> f16c_vectors() {
    static const std::array<F16cVector, 31> rows{{
        {"zero", 0x00000000u, 0x0000, 0x00000000u},
        {"negative zero", 0x80000000u, 0x8000, 0x80000000u},
        {"negative FP32 subnormal", 0x80000001u, 0x8000, 0x80000000u},
        {"one", 0x3F800000u, 0x7800, 0x3F800000u},
        {"minus one", 0xBF800000u, 0xF800, 0xBF800000u},
        {"1/3", 0x3EAAAAABu, 0x6AAB, 0x3EAAB000u},
        {"1/9", 0x3DE38E39u, 0x5E39, 0x3DE39000u},
        {"1/36", 0x3CE38E39u, 0x4E39, 0x3CE39000u},
        {"0.1", 0x3DCCCCCDu, 0x5CCD, 0x3DCCD000u},
        {"-0.7", 0xBF333333u, 0xF333, 0xBF333000u},
        {"tie 1+2^-12 (away)", 0x3F800800u, 0x7801, 0x3F801000u},
        {"tie 1+3x2^-12", 0x3F801800u, 0x7802, 0x3F802000u},
        {"just below tie 1+2^-12", 0x3F8007FFu, 0x7800, 0x3F800000u},
        {"largest value", 0x3FFFF000u, 0x7FFF, 0x3FFFF000u},
        {"2-2^-12 (saturates)", 0x3FFFF800u, 0x7FFF, 0x3FFFF000u},
        {"2", 0x40000000u, 0x7FFF, 0x3FFFF000u},
        {"-3", 0xC0400000u, 0xFFFF, 0xBFFFF000u},
        {"10^30", 0x7149F2CAu, 0x7FFF, 0x3FFFF000u},
        {"+inf", 0x7F800000u, 0x7FFF, 0x3FFFF000u},
        {"-inf", 0xFF800000u, 0xFFFF, 0xBFFFF000u},
        {"NaN, positive", 0x7FC00000u, 0x7FFF, 0x3FFFF000u},
        {"NaN, negative", 0xFFFFFFFFu, 0xFFFF, 0xBFFFF000u},
        {"smallest normal 2^-14", 0x38800000u, 0x0800, 0x38800000u},
        {"largest subnormal", 0x387FE000u, 0x07FF, 0x387FE000u},
        {"10^-3", 0x3A83126Fu, 0x2831, 0x3A831000u},
        {"3x10^-5 (subnormal range)", 0x37FBA882u, 0x03EF, 0x37FBC000u},
        {"-3x10^-5", 0xB7FBA882u, 0x83EF, 0xB7FBC000u},
        {"smallest subnormal 2^-25", 0x33000000u, 0x0001, 0x33000000u},
        {"tie 2^-26 (away)", 0x32800000u, 0x0001, 0x33000000u},
        {"just below 2^-26", 0x327FFFFFu, 0x0000, 0x00000000u},
        {"-10^-10 (underflow)", 0xAEDBE6FFu, 0x8000, 0x80000000u},
    }};
    return rows;
}

}
