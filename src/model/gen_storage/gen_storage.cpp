#include "model/gen_storage/gen_storage.hpp"

#include <algorithm>
#include <string>

#include "base/error.hpp"
#include "model/gen_storage/f16c_soft.inc"
#include "model/gen_storage/f16s_soft.inc"

#define TURBOLBM_STRINGIZE_IMPL(...) #__VA_ARGS__
#define TURBOLBM_STRINGIZE(...) TURBOLBM_STRINGIZE_IMPL(__VA_ARGS__)

namespace turbolbm::model {
namespace {

struct TypeNames {
    const char* storage;
    const char* value;
};

TypeNames type_names(Elem e) {
    switch (e) {
        case Elem::f32: return {"float", "float"};
        case Elem::f16s: return {"ushort", "float"};
        case Elem::u8: return {"uchar", "uchar"};
        case Elem::u16: return {"ushort", "ushort"};
        case Elem::u32: return {"uint", "uint"};
        case Elem::i32: return {"int", "int"};
        case Elem::f16c: return {"ushort", "float"};
        case Elem::f64: throw Error(ErrorKind::InvalidArgument, "storage accessor: element kind f64 is not supported");
        case Elem::i64: throw Error(ErrorKind::InvalidArgument, "storage accessor: element kind i64 is not supported");
        case Elem::u64: throw Error(ErrorKind::InvalidArgument, "storage accessor: element kind u64 is not supported");
    }
    throw Error(ErrorKind::InvalidArgument, "storage accessor: unknown element kind");
}

std::string hardware_macros(F16sFault fault) {
    std::string s;
    if (fault == F16sFault::hardware_build_error) {
        s += "#define HALF_LD(a, p) turbolbm_undeclared_half_load((a), (p))\n";
    } else if (fault == F16sFault::load_flush_subnormal) {
        s += "#define HALF_LD(a, p) ((((const GLOBAL ushort*)(p))[(a)] & 0x7C00u) == 0u ? "
             "AS_FLOAT(((uint)(((const GLOBAL ushort*)(p))[(a)] & 0x8000u)) << 16) : "
             "vload_half((a), (const GLOBAL half*)(p)))\n";
    } else {
        s += "#define HALF_LD(a, p) vload_half((a), (const GLOBAL half*)(p))\n";
    }
    switch (fault) {
        case F16sFault::store_truncate:
            s += "#define HALF_ST_RTE(v, a, p) vstore_half_rtz((v), (a), (GLOBAL half*)(p))\n";
            break;
        case F16sFault::software_corrupt:
            s += "#define HALF_ST_RTE(v, a, p) vstore_half_rte(0.0f, (a), (GLOBAL half*)(p))\n";
            break;
        default:
            s += "#define HALF_ST_RTE(v, a, p) vstore_half_rte((v), (a), (GLOBAL half*)(p))\n";
            break;
    }
    return s;
}

std::string software_helpers(F16sFault fault) {
    std::string s = TURBOLBM_STRINGIZE(TURBOLBM_F16S_SOFT_DEC_TOKENS) "\n";
    if (fault == F16sFault::software_corrupt)
        s += "static inline ushort turbolbm_f16s_enc(const uint x) { return (ushort)(x & 0u); }\n";
    else
        s += TURBOLBM_STRINGIZE(TURBOLBM_F16S_SOFT_ENC_TOKENS) "\n";
    return s;
}

const char* const kF16cEncTiesEven =
    "static inline ushort turbolbm_f16c_enc(const uint x) {\n"
    "    const uint s = (x >> 16) & 0x8000u;\n"
    "    const uint a = x & 0x7FFFFFFFu;\n"
    "    if (a >= 0x3FFFF000u) return (ushort)(s | 0x7FFFu);\n"
    "    if (a < 0x32800000u) return (ushort)s;\n"
    "    uint r;\n"
    "    uint rem;\n"
    "    uint tie;\n"
    "    if (a >= 0x38800000u) {\n"
    "        const uint v = a - (112u << 23);\n"
    "        r = v >> 12;\n"
    "        rem = v & 0xFFFu;\n"
    "        tie = 0x800u;\n"
    "    } else {\n"
    "        const uint sh = 125u - (a >> 23);\n"
    "        const uint mant = (a & 0x7FFFFFu) | 0x800000u;\n"
    "        r = mant >> sh;\n"
    "        rem = mant & ((1u << sh) - 1u);\n"
    "        tie = 1u << (sh - 1u);\n"
    "    }\n"
    "    if (rem > tie || (rem == tie && (r & 1u) != 0u)) r += 1u;\n"
    "    return (ushort)(s | r);\n"
    "}\n";

const char* const kF16cDecFlush =
    "static inline uint turbolbm_f16c_dec(const ushort h) {\n"
    "    const uint s = ((uint)h & 0x8000u) << 16;\n"
    "    const uint e = ((uint)h >> 11) & 0xFu;\n"
    "    const uint m = (uint)h & 0x7FFu;\n"
    "    if (e == 0u) return s;\n"
    "    return s | ((e + 112u) << 23) | (m << 12);\n"
    "}\n";

std::string f16c_helpers(F16cFault fault) {
    std::string s;
    if (fault == F16cFault::decode_flush_subnormal)
        s += kF16cDecFlush;
    else
        s += TURBOLBM_STRINGIZE(TURBOLBM_F16C_SOFT_DEC_TOKENS) "\n";
    if (fault == F16cFault::encode_ties_even)
        s += kF16cEncTiesEven;
    else
        s += TURBOLBM_STRINGIZE(TURBOLBM_F16C_SOFT_ENC_TOKENS) "\n";
    return s;
}

const char* const kSr16 =
    "static inline float turbolbm_sr16(const float v, const ulong a, const int emin, const int mb) {\n"
    "    const float x = fabs(v);\n"
    "    int e = (int)((AS_UINT(x) >> 23) & 0xFFu) - 127;\n"
    "    e = e < emin ? emin : e;\n"
    "    const float q = AS_FLOAT((uint)(e - mb + 127) << 23);\n"
    "    const float qi = AS_FLOAT((uint)(127 - e + mb) << 23);\n"
    "    const float lo = floor(x * qi) * q;\n"
    "    const float r = (x - lo) * qi;\n"
    "    uint h = AS_UINT(v) ^ ((uint)a * 0x9E3779B1u) ^ ((uint)(a >> 32) * 0x85EBCA77u);\n"
    "    h ^= h >> 16; h *= 0x7FEB352Du; h ^= h >> 15; h *= 0x846CA68Bu; h ^= h >> 16;\n"
    "    return copysign((float)(h >> 8) * 0x1p-24f < r && lo + q < 2.0f ? lo + q : lo, v);\n"
    "}\n";

}

std::string_view variant_name(F16sVariant v) { return v == F16sVariant::hardware ? "hardware" : "software"; }

std::string accessor_section(std::span<const StorageBuffer> buffers, F16sVariant variant, F16sFault fault, F16cFault f16c_fault) {
    bool has_f16s = false;
    bool has_f16c = false;
    for (const StorageBuffer& b : buffers) {
        (void)type_names(b.elem);
        if (b.elem == Elem::f16s) has_f16s = true;
        if (b.elem == Elem::f16c) has_f16c = true;
    }

    std::string s = "/* ==== storage portability ==== */\n"
                    "#define AS_FLOAT(x) as_float(x)\n"
                    "#define AS_UINT(x) as_uint(x)\n";
    if (has_f16s && variant == F16sVariant::hardware) s += hardware_macros(fault);
    const bool soft_f16s = has_f16s && variant == F16sVariant::software;
    if (soft_f16s || has_f16c) s += "#define CLZ(x) clz(x)\n";
    if (soft_f16s) s += software_helpers(fault);
    if (has_f16c) s += f16c_helpers(f16c_fault);
    if (std::any_of(buffers.begin(), buffers.end(), [](const StorageBuffer& b) { return b.sr && (b.elem == Elem::f16s || b.elem == Elem::f16c); })) s += kSr16;

    for (const StorageBuffer& b : buffers) {
        const TypeNames t = type_names(b.elem);
        const std::string& p = b.prefix;
        const std::string v = !b.sr ? "v" : b.elem == Elem::f16s ? "turbolbm_sr16(v, a, -29, 10)" : "turbolbm_sr16(v, a, -14, 11)";
        s += "typedef " + std::string(t.storage) + " " + p + "_t;\n";
        const std::string ld = "static inline " + std::string(t.value) + " " + p + "_ld(const GLOBAL " + p + "_t* b, const ulong a) ";
        const std::string st = "static inline void " + p + "_st(GLOBAL " + p + "_t* b, const ulong a, const " + t.value + " v) ";
        if (b.elem == Elem::f16s && variant == F16sVariant::hardware) {
            s += ld + "{ return HALF_LD(a, b) * 0x1p-15f; }\n";
            s += st + "{ HALF_ST_RTE(" + v + " * 0x1p15f, a, b); }\n";
        } else if (b.elem == Elem::f16s) {
            s += ld + "{ return AS_FLOAT(turbolbm_f16s_dec(b[a])); }\n";
            s += st + "{ b[a] = turbolbm_f16s_enc(AS_UINT(" + v + ")); }\n";
        } else if (b.elem == Elem::f16c) {
            s += ld + "{ return AS_FLOAT(turbolbm_f16c_dec(b[a])); }\n";
            s += st + "{ b[a] = turbolbm_f16c_enc(AS_UINT(" + v + ")); }\n";
        } else {
            s += ld + "{ return b[a]; }\n";
            s += st + "{ b[a] = v; }\n";
        }
    }
    return s;
}

std::string round_trip_function(const StorageBuffer& b, F16sVariant variant, F16sFault fault, F16cFault f16c_fault) {
    const std::string head = "static inline float " + b.prefix + "_rt(const float v) ";
    const auto trunc = [&](const char* enc, const char* dec) {
        return head + "{ uint h = (uint)" + enc + "(AS_UINT(v)); const float d = AS_FLOAT(" + dec + "((ushort)h)); if (fabs(d) > fabs(v)) h -= 1u; return AS_FLOAT(" + dec + "((ushort)h)); }";
    };
    switch (b.elem) {
        case Elem::f32: return head + "{ return v; }";
        case Elem::f16s:
            if (variant == F16sVariant::hardware) {
                if (fault == F16sFault::storage_round_trip_truncates)
                    return head + "{ ushort t; vstore_half_rtz(v * 0x1p15f, 0, (half*)&t); return vload_half(0, (const half*)&t) * 0x1p-15f; }";
                return head + "{ ushort t; vstore_half_rte(v * 0x1p15f, 0, (half*)&t); return vload_half(0, (const half*)&t) * 0x1p-15f; }";
            }
            if (fault == F16sFault::storage_round_trip_truncates) return trunc("turbolbm_f16s_enc", "turbolbm_f16s_dec");
            return head + "{ return AS_FLOAT(turbolbm_f16s_dec(turbolbm_f16s_enc(AS_UINT(v)))); }";
        case Elem::f16c:
            if (f16c_fault == F16cFault::storage_round_trip_truncates) return trunc("turbolbm_f16c_enc", "turbolbm_f16c_dec");
            return head + "{ return AS_FLOAT(turbolbm_f16c_dec(turbolbm_f16c_enc(AS_UINT(v)))); }";
        default: break;
    }
    throw Error(ErrorKind::InvalidArgument, "round_trip_function: the storage element of '" + b.prefix + "' is not a floating-point type");
}

}
