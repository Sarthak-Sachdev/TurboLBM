#include <ostream>

#include <doctest/doctest.h>

#include <string>
#include <vector>

#include "model/gen_storage/gen_storage.hpp"

using namespace turbolbm::model;

namespace {

const std::string kPreF32 = R"TURBOLBM(/* ==== storage portability ==== */
#define AS_FLOAT(x) as_float(x)
#define AS_UINT(x) as_uint(x)
typedef float st_t;
static inline float st_ld(const GLOBAL st_t* b, const ulong a) { return b[a]; }
static inline void st_st(GLOBAL st_t* b, const ulong a, const float v) { b[a] = v; }
)TURBOLBM";
const std::string kPreF16sHw = R"TURBOLBM(/* ==== storage portability ==== */
#define AS_FLOAT(x) as_float(x)
#define AS_UINT(x) as_uint(x)
#define HALF_LD(a, p) vload_half((a), (const GLOBAL half*)(p))
#define HALF_ST_RTE(v, a, p) vstore_half_rte((v), (a), (GLOBAL half*)(p))
typedef ushort st_t;
static inline float st_ld(const GLOBAL st_t* b, const ulong a) { return HALF_LD(a, b) * 0x1p-15f; }
static inline void st_st(GLOBAL st_t* b, const ulong a, const float v) { HALF_ST_RTE(v * 0x1p15f, a, b); }
)TURBOLBM";
const std::string kPreF16sSw = R"TURBOLBM(/* ==== storage portability ==== */
#define AS_FLOAT(x) as_float(x)
#define AS_UINT(x) as_uint(x)
#define CLZ(x) clz(x)
static inline uint turbolbm_f16s_dec(const ushort h) { const uint s = ((uint)h & 0x8000u) << 16; const uint e = ((uint)h >> 10) & 0x1Fu; uint m = (uint)h & 0x3FFu; if (e == 31u) return s | 0x7F800000u | (m << 13); if (e != 0u) return s | ((e + 97u) << 23) | (m << 13); if (m == 0u) return s; const uint z = CLZ(m) - 21u; m <<= z; return s | ((98u - z) << 23) | ((m & 0x3FFu) << 13); }
static inline ushort turbolbm_f16s_enc(const uint x) { const uint s = (x >> 16) & 0x8000u; const uint a = x & 0x7FFFFFFFu; if (a > 0x7F800000u) return (ushort)(s | 0x7E00u); if (a >= 0x40000000u) return (ushort)(s | 0x7C00u); if (a < 0x2B800000u) return (ushort)s; uint r; if (a >= 0x31000000u) { const uint v = a - (97u << 23); r = v >> 13; const uint rem = v & 0x1FFFu; if (rem > 0x1000u || (rem == 0x1000u && (r & 1u) != 0u)) r += 1u; } else { const uint sh = 111u - (a >> 23); const uint mant = (a & 0x7FFFFFu) | 0x800000u; r = mant >> sh; const uint rem = mant & ((1u << sh) - 1u); const uint tie = 1u << (sh - 1u); if (rem > tie || (rem == tie && (r & 1u) != 0u)) r += 1u; } return (ushort)(s | r); }
typedef ushort st_t;
static inline float st_ld(const GLOBAL st_t* b, const ulong a) { return AS_FLOAT(turbolbm_f16s_dec(b[a])); }
static inline void st_st(GLOBAL st_t* b, const ulong a, const float v) { b[a] = turbolbm_f16s_enc(AS_UINT(v)); }
)TURBOLBM";

const std::string kF16cWhole = R"TURBOLBM(/* ==== storage portability ==== */
#define AS_FLOAT(x) as_float(x)
#define AS_UINT(x) as_uint(x)
#define CLZ(x) clz(x)
static inline uint turbolbm_f16c_dec(const ushort h) { const uint s = ((uint)h & 0x8000u) << 16; const uint e = ((uint)h >> 11) & 0xFu; const uint m = (uint)h & 0x7FFu; if (e != 0u) return s | ((e + 112u) << 23) | (m << 12); if (m == 0u) return s; const uint z = CLZ(m); return s | ((133u - z) << 23) | ((m << (z - 8u)) & 0x7FFFFFu); }
static inline ushort turbolbm_f16c_enc(const uint x) { const uint s = (x >> 16) & 0x8000u; const uint a = x & 0x7FFFFFFFu; if (a >= 0x3FFFF000u) return (ushort)(s | 0x7FFFu); if (a < 0x32800000u) return (ushort)s; uint r; if (a >= 0x38800000u) { const uint v = a - (112u << 23); r = v >> 12; if ((v & 0xFFFu) >= 0x800u) r += 1u; } else { const uint sh = 125u - (a >> 23); const uint mant = (a & 0x7FFFFFu) | 0x800000u; r = mant >> sh; if ((mant & ((1u << sh) - 1u)) >= (1u << (sh - 1u))) r += 1u; } return (ushort)(s | r); }
typedef ushort st_t;
static inline float st_ld(const GLOBAL st_t* b, const ulong a) { return AS_FLOAT(turbolbm_f16c_dec(b[a])); }
static inline void st_st(GLOBAL st_t* b, const ulong a, const float v) { b[a] = turbolbm_f16c_enc(AS_UINT(v)); }
)TURBOLBM";

const std::vector<StorageBuffer> kF32{{"st", Elem::f32}};
const std::vector<StorageBuffer> kF16s{{"st", Elem::f16s}};
const std::vector<StorageBuffer> kF16c{{"st", Elem::f16c}};

}

TEST_CASE("section without f16c is byte-identical to the text before the change") {
    CHECK(accessor_section(kF32, F16sVariant::hardware) == kPreF32);
    CHECK(accessor_section(kF32, F16sVariant::software) == kPreF32);
    CHECK(accessor_section(kF16s, F16sVariant::hardware) == kPreF16sHw);
    CHECK(accessor_section(kF16s, F16sVariant::software) == kPreF16sSw);
}

TEST_CASE("f16c accessor section whole string") {
    CHECK(accessor_section(kF16c, F16sVariant::hardware) == kF16cWhole);
    CHECK(accessor_section(kF16c, F16sVariant::software) == kF16cWhole);
}
