#include <ostream>

#include <doctest/doctest.h>

#include <regex>
#include <string>
#include <vector>

#include "base/error.hpp"
#include "model/gen_storage/gen_storage.hpp"
#include "../../common/text_util.hpp"

using namespace turbolbm::model;

namespace {

bool contains(const std::string& s, const std::string& what) { return s.find(what) != std::string::npos; }

using turbolbm::test::ends_with;

const std::string kMarker = "/* ==== storage portability ==== */\n";

const std::string kF32Pop =
    "typedef float pop_f_t;\n"
    "static inline float pop_f_ld(const GLOBAL pop_f_t* b, const ulong a) { return b[a]; }\n"
    "static inline void pop_f_st(GLOBAL pop_f_t* b, const ulong a, const float v) { b[a] = v; }\n";

const std::string kF16sHw =
    "typedef ushort st_t;\n"
    "static inline float st_ld(const GLOBAL st_t* b, const ulong a) { return HALF_LD(a, b) * 0x1p-15f; }\n"
    "static inline void st_st(GLOBAL st_t* b, const ulong a, const float v) { HALF_ST_RTE(v * 0x1p15f, a, b); }\n";

const std::string kF16sSw =
    "typedef ushort st_t;\n"
    "static inline float st_ld(const GLOBAL st_t* b, const ulong a) { return AS_FLOAT(turbolbm_f16s_dec(b[a])); }\n"
    "static inline void st_st(GLOBAL st_t* b, const ulong a, const float v) { b[a] = turbolbm_f16s_enc(AS_UINT(v)); }\n";

std::size_t count(const std::string& s, const std::string& what) {
    std::size_t n = 0;
    for (std::size_t p = s.find(what); p != std::string::npos; p = s.find(what, p + what.size())) ++n;
    return n;
}

std::string f16s_section(F16sVariant v, F16sFault f = F16sFault::none) {
    const std::vector<StorageBuffer> b{{"st", Elem::f16s}};
    return accessor_section(b, v, f);
}

std::string one_buffer(Elem e) {
    const std::vector<StorageBuffer> b{{"v", e}};
    return accessor_section(b, F16sVariant::hardware);
}

}

TEST_CASE("f32 accessor text") {
    const std::vector<StorageBuffer> b{{"pop_f", Elem::f32}};
    const std::string s = accessor_section(b, F16sVariant::hardware);
    CHECK(s.rfind(kMarker, 0) == 0);
    CHECK(ends_with(s, kF32Pop));
    CHECK(count(s, "pop_f_ld(") == 1);
    CHECK(count(s, "pop_f_st(") == 1);
    CHECK_FALSE(contains(s, "turbolbm_f16s_dec"));
    CHECK_FALSE(contains(s, "vload_half"));

    CHECK(accessor_section(b, F16sVariant::software) == s);
}

TEST_CASE("f16s hardware accessor text") {
    const std::string s = f16s_section(F16sVariant::hardware);
    CHECK(s.rfind(kMarker, 0) == 0);
    CHECK(ends_with(s, kF16sHw));
    CHECK(contains(s, "#define HALF_LD(a, p) vload_half((a), (const GLOBAL half*)(p))\n"));
    CHECK(contains(s, "#define HALF_ST_RTE(v, a, p) vstore_half_rte((v), (a), (GLOBAL half*)(p))\n"));
    CHECK(count(s, "vstore_half_rte") == 1);
    CHECK_FALSE(contains(s, "vstore_half("));
    CHECK_FALSE(contains(s, "vstore_half_rtz"));
    CHECK_FALSE(contains(s, "_rtp"));
    CHECK_FALSE(contains(s, "_rtn"));
    CHECK_FALSE(contains(s, "turbolbm_f16s_dec"));
    CHECK_FALSE(contains(s, "turbolbm_f16s_enc"));
}

TEST_CASE("f16s software accessor text") {
    const std::string s = f16s_section(F16sVariant::software);
    CHECK(s.rfind(kMarker, 0) == 0);
    CHECK(ends_with(s, kF16sSw));
    CHECK(contains(s, "#define AS_FLOAT(x) as_float(x)\n"));
    CHECK(contains(s, "#define AS_UINT(x) as_uint(x)\n"));
    CHECK(count(s, "static inline uint turbolbm_f16s_dec(const ushort h)") == 1);
    CHECK(count(s, "static inline ushort turbolbm_f16s_enc(const uint x)") == 1);
    CHECK(s.find("#define AS_FLOAT") < s.find("turbolbm_f16s_dec(const ushort h)"));
    CHECK(s.find("turbolbm_f16s_dec(const ushort h)") < s.find("typedef ushort st_t;"));
    CHECK_FALSE(contains(s, "vstore_half"));
    CHECK_FALSE(contains(s, "vload_half"));
}

TEST_CASE("software accessor is integer-only") {
    const std::vector<StorageBuffer> two{{"a", Elem::f16s}, {"b", Elem::f16s}};
    const std::string s2 = accessor_section(two, F16sVariant::software);
    CHECK(count(s2, "turbolbm_f16s_dec(const ushort h)") == 1);
    CHECK(count(s2, "turbolbm_f16s_enc(const uint x)") == 1);

    const std::string s = f16s_section(F16sVariant::software);
    const std::size_t from = s.find("static inline uint turbolbm_f16s_dec");
    const std::size_t to = s.find("typedef ushort st_t;");
    REQUIRE(from != std::string::npos);
    REQUIRE(to != std::string::npos);
    REQUIRE(from < to);
    const std::string helpers = s.substr(from, to - from);
    CHECK(helpers.size() > 200);
    CHECK(count(helpers, "turbolbm_f16s_enc(const uint x)") == 1);

    CHECK_FALSE(contains(helpers, "half"));
    CHECK_FALSE(contains(helpers, "float"));
    CHECK_FALSE(contains(helpers, "double"));
    CHECK_FALSE(contains(helpers, "as_float"));
    CHECK_FALSE(contains(helpers, "AS_FLOAT"));

    CHECK_FALSE(std::regex_search(helpers, std::regex(R"(0[xX][0-9a-fA-F.]*[pP])")));
    const std::string no_hex = std::regex_replace(helpers, std::regex(R"(0[xX][0-9a-fA-F]+[uUlL]*)"), "H");
    CHECK_FALSE(std::regex_search(no_hex, std::regex(R"([0-9]\.|\.[0-9]|[0-9][eE][-+]?[0-9]|[0-9][fF]\b)")));
}

TEST_CASE("element and value types") {
    struct Row {
        Elem elem;
        const char* type;
    };
    const Row rows[] = {{Elem::f32, "float"}, {Elem::f16s, "ushort"}, {Elem::u8, "uchar"},
                        {Elem::u16, "ushort"}, {Elem::u32, "uint"}, {Elem::i32, "int"}};
    for (const Row& r : rows) {
        CAPTURE(r.type);
        const std::string s = one_buffer(r.elem);
        CHECK(contains(s, std::string("typedef ") + r.type + " v_t;\n"));
        CHECK(contains(s, "v_ld(const GLOBAL v_t* b, const ulong a)"));
        CHECK(contains(s, "v_st(GLOBAL v_t* b, const ulong a, const "));
    }
    CHECK(contains(one_buffer(Elem::f32), "static inline float v_ld(const GLOBAL v_t* b, const ulong a) { return b[a]; }\n"));
    CHECK(contains(one_buffer(Elem::f16s), "static inline float v_ld("));
    CHECK(contains(one_buffer(Elem::f16s), "static inline void v_st(GLOBAL v_t* b, const ulong a, const float v)"));
    CHECK(contains(one_buffer(Elem::u8), "static inline uchar v_ld(const GLOBAL v_t* b, const ulong a) { return b[a]; }\n"));
    CHECK(contains(one_buffer(Elem::u8), "static inline void v_st(GLOBAL v_t* b, const ulong a, const uchar v) { b[a] = v; }\n"));
    CHECK(contains(one_buffer(Elem::u16), "static inline ushort v_ld(const GLOBAL v_t* b, const ulong a) { return b[a]; }\n"));
    CHECK(contains(one_buffer(Elem::u16), "static inline void v_st(GLOBAL v_t* b, const ulong a, const ushort v) { b[a] = v; }\n"));
    CHECK(contains(one_buffer(Elem::u32), "static inline uint v_ld(const GLOBAL v_t* b, const ulong a) { return b[a]; }\n"));
    CHECK(contains(one_buffer(Elem::u32), "static inline void v_st(GLOBAL v_t* b, const ulong a, const uint v) { b[a] = v; }\n"));
    CHECK(contains(one_buffer(Elem::i32), "static inline int v_ld(const GLOBAL v_t* b, const ulong a) { return b[a]; }\n"));
    CHECK(contains(one_buffer(Elem::i32), "static inline void v_st(GLOBAL v_t* b, const ulong a, const int v) { b[a] = v; }\n"));

    for (Elem e : {Elem::f64, Elem::i64}) {
        bool threw = false;
        try {
            (void)one_buffer(e);
        } catch (const turbolbm::Error& err) {
            threw = true;
            CHECK(err.kind() == turbolbm::ErrorKind::InvalidArgument);
        }
        CHECK(threw);
    }

    const std::vector<StorageBuffer> many{{"pop_f", Elem::f32}, {"st", Elem::f16s}, {"fld_c", Elem::u8}};
    const std::string a = accessor_section(many, F16sVariant::hardware);
    CHECK(a == accessor_section(many, F16sVariant::hardware));
    CHECK(a.find("typedef float pop_f_t;") < a.find("typedef ushort st_t;"));
    CHECK(a.find("typedef ushort st_t;") < a.find("typedef uchar fld_c_t;"));
    CHECK(contains(a, kF32Pop));
    CHECK(contains(a, kF16sHw));

    CHECK(variant_name(F16sVariant::hardware) == "hardware");
    CHECK(variant_name(F16sVariant::software) == "software");
}

TEST_CASE("test faults change only macro or helper text") {
    const std::string base_hw = f16s_section(F16sVariant::hardware);
    const std::string trunc = f16s_section(F16sVariant::hardware, F16sFault::store_truncate);
    CHECK(trunc != base_hw);
    CHECK(contains(trunc, "vstore_half_rtz"));
    CHECK_FALSE(contains(trunc, "vstore_half_rte"));
    CHECK(ends_with(trunc, kF16sHw));

    const std::string flush = f16s_section(F16sVariant::hardware, F16sFault::load_flush_subnormal);
    CHECK(flush != base_hw);
    CHECK(contains(flush, "vload_half"));
    CHECK(contains(flush, "#define HALF_LD(a, p)"));
    CHECK(ends_with(flush, kF16sHw));

    CHECK(f16s_section(F16sVariant::hardware, F16sFault::software_corrupt) != base_hw);
    const std::string base_sw = f16s_section(F16sVariant::software);
    CHECK(f16s_section(F16sVariant::software, F16sFault::software_corrupt) != base_sw);
    CHECK(f16s_section(F16sVariant::software, F16sFault::store_truncate) == base_sw);
    CHECK(f16s_section(F16sVariant::software, F16sFault::load_flush_subnormal) == base_sw);
}
