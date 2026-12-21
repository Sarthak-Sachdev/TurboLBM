// Implements spec chapter 03 section 6.3 (MEM-13, ARCH-36): the integer-only f16c codec, written once.
// Same rules as f16s_soft.inc: common subset of C++20 and OpenCL C 1.2, only the types uint and ushort (host: typedefs),
// integer operations and the function-like name CLZ(x) (device: macro for clz; host: a function over std::countl_zero,
// never a macro, so that stringizing leaves the name alone).
// No floating-point type, literal, conversion or comparison appears below. The tokens are used as host functions
// (f16c_soft.cpp) and, stringized, as device text (gen_storage.cpp).

// Decode: f16c pattern (sign 1, exponent 4, bias 15, mantissa 11) to FP32 bits. No NaN, no infinity, exact; every
// non-zero value is an FP32 normal number.
#define TURBOLBM_F16C_SOFT_DEC_TOKENS                                                          \
    static inline uint turbolbm_f16c_dec(const ushort h) {                                     \
        const uint s = ((uint)h & 0x8000u) << 16;                                          \
        const uint e = ((uint)h >> 11) & 0xFu;                                             \
        const uint m = (uint)h & 0x7FFu;                                                   \
        if (e != 0u) return s | ((e + 112u) << 23) | (m << 12);                            \
        if (m == 0u) return s;                                                             \
        const uint z = CLZ(m);                                                             \
        return s | ((133u - z) << 23) | ((m << (z - 8u)) & 0x7FFFFFu);                     \
    }

// Encode: FP32 bit pattern to the f16c pattern. The sign bit is always kept; NaN and |x| >= 2 - 2^-11 saturate to
// magnitude 0x7FFF; otherwise the nearest of the 32768 magnitudes, an exact tie going to the larger one.
#define TURBOLBM_F16C_SOFT_ENC_TOKENS                                                          \
    static inline ushort turbolbm_f16c_enc(const uint x) {                                     \
        const uint s = (x >> 16) & 0x8000u;                                                \
        const uint a = x & 0x7FFFFFFFu;                                                    \
        if (a >= 0x3FFFF000u) return (ushort)(s | 0x7FFFu);                                \
        if (a < 0x32800000u) return (ushort)s;                                             \
        uint r;                                                                            \
        if (a >= 0x38800000u) {                                                            \
            const uint v = a - (112u << 23);                                               \
            r = v >> 12;                                                                   \
            if ((v & 0xFFFu) >= 0x800u) r += 1u;                                           \
        } else {                                                                           \
            const uint sh = 125u - (a >> 23);                                              \
            const uint mant = (a & 0x7FFFFFu) | 0x800000u;                                 \
            r = mant >> sh;                                                                \
            if ((mant & ((1u << sh) - 1u)) >= (1u << (sh - 1u))) r += 1u;                  \
        }                                                                                  \
        return (ushort)(s | r);                                                            \
    }
