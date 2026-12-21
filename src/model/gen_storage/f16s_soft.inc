// Implements spec chapter 03 section 6.3 (MEM-12, software variant): the integer-only f16s codec, written once.
// Common subset of C++20 and OpenCL C 1.2: only the types uint and ushort (host: typedefs), integer operations and
// the function-like name CLZ(x) (device: macro for clz; host: a function over std::countl_zero, never a macro, so
// that stringizing leaves the name alone).
// No floating-point type, literal, conversion or comparison appears below. The tokens are used as host functions
// (f16s_soft.cpp) and, stringized, as device text (gen_storage.cpp).

// Decode: f16s pattern to FP32 bits. Binary16 value times 2^-15, exact.
#define TURBOLBM_F16S_SOFT_DEC_TOKENS                                                          \
    static inline uint turbolbm_f16s_dec(const ushort h) {                                     \
        const uint s = ((uint)h & 0x8000u) << 16;                                          \
        const uint e = ((uint)h >> 10) & 0x1Fu;                                            \
        uint m = (uint)h & 0x3FFu;                                                         \
        if (e == 31u) return s | 0x7F800000u | (m << 13);                                  \
        if (e != 0u) return s | ((e + 97u) << 23) | (m << 13);                             \
        if (m == 0u) return s;                                                             \
        const uint z = CLZ(m) - 21u;                                                       \
        m <<= z;                                                                           \
        return s | ((98u - z) << 23) | ((m & 0x3FFu) << 13);                               \
    }

// Encode: FP32 bit pattern to the f16s pattern. Round to nearest even of x * 2^15, gradual underflow, overflow to
// infinity from 2 - 2^-11 on, NaN gives sign | 0x7E00.
#define TURBOLBM_F16S_SOFT_ENC_TOKENS                                                          \
    static inline ushort turbolbm_f16s_enc(const uint x) {                                     \
        const uint s = (x >> 16) & 0x8000u;                                                \
        const uint a = x & 0x7FFFFFFFu;                                                    \
        if (a > 0x7F800000u) return (ushort)(s | 0x7E00u);                                 \
        if (a >= 0x40000000u) return (ushort)(s | 0x7C00u);                                \
        if (a < 0x2B800000u) return (ushort)s;                                             \
        uint r;                                                                            \
        if (a >= 0x31000000u) {                                                            \
            const uint v = a - (97u << 23);                                                \
            r = v >> 13;                                                                   \
            const uint rem = v & 0x1FFFu;                                                  \
            if (rem > 0x1000u || (rem == 0x1000u && (r & 1u) != 0u)) r += 1u;              \
        } else {                                                                           \
            const uint sh = 111u - (a >> 23);                                              \
            const uint mant = (a & 0x7FFFFFu) | 0x800000u;                                 \
            r = mant >> sh;                                                                \
            const uint rem = mant & ((1u << sh) - 1u);                                     \
            const uint tie = 1u << (sh - 1u);                                              \
            if (rem > tie || (rem == tie && (r & 1u) != 0u)) r += 1u;                      \
        }                                                                                  \
        return (ushort)(s | r);                                                            \
    }
