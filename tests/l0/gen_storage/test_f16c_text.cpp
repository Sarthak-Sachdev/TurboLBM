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

std::size_t count(const std::string& s, const std::string& what) {
    std::size_t n = 0;
    for (std::size_t p = s.find(what); p != std::string::npos; p = s.find(what, p + what.size())) ++n;
    return n;
}

const std::string kMarker = "/* ==== storage portability ==== */\n";

const std::string kF16cBuf =
    "typedef ushort st_t;\n"
    "static inline float st_ld(const GLOBAL st_t* b, const ulong a) { return AS_FLOAT(turbolbm_f16c_dec(b[a])); }\n"
    "static inline void st_st(GLOBAL st_t* b, const ulong a, const float v) { b[a] = turbolbm_f16c_enc(AS_UINT(v)); }\n";

const std::string kDecSig = "static inline uint turbolbm_f16c_dec(const ushort h)";
const std::string kEncSig = "static inline ushort turbolbm_f16c_enc(const uint x)";

std::string f16c_section(F16cFault f = F16cFault::none, const char* prefix = "st") {
    const std::vector<StorageBuffer> b{{prefix, Elem::f16c}};
    return accessor_section(b, F16sVariant::hardware, F16sFault::none, f);
}

std::string helpers_of(const std::string& s) {
    const std::size_t from = s.find(kDecSig);
    const std::size_t to = s.find("typedef ushort st_t;");
    REQUIRE(from != std::string::npos);
    REQUIRE(to != std::string::npos);
    REQUIRE(from < to);
    return s.substr(from, to - from);
}

}

TEST_CASE("f16c accessor text") {
    const std::string s = f16c_section();
    CHECK(s.rfind(kMarker, 0) == 0);
    CHECK(ends_with(s, kF16cBuf));
    CHECK(contains(s, "#define AS_FLOAT(x) as_float(x)\n"));
    CHECK(contains(s, "#define AS_UINT(x) as_uint(x)\n"));
    CHECK(count(s, "#define CLZ(x) clz(x)\n") == 1);
    CHECK(count(s, kDecSig) == 1);
    CHECK(count(s, kEncSig) == 1);
    CHECK(s.find("#define AS_UINT") < s.find("#define CLZ(x)"));
    CHECK(s.find("#define CLZ(x)") < s.find(kDecSig));
    CHECK(s.find(kDecSig) < s.find(kEncSig));
    CHECK(s.find(kEncSig) < s.find("typedef ushort st_t;"));
    CHECK_FALSE(contains(s, "turbolbm_f16s_dec"));
    CHECK_FALSE(contains(s, "turbolbm_f16s_enc"));
    CHECK_FALSE(contains(s, "HALF_LD"));
    CHECK_FALSE(contains(s, "vstore_half"));
    CHECK_FALSE(contains(s, "vload_half"));

    const std::vector<StorageBuffer> b{{"st", Elem::f16c}};
    CHECK(accessor_section(b, F16sVariant::software) == s);
    CHECK(accessor_section(b, F16sVariant::hardware, F16sFault::store_truncate) == s);
    CHECK(accessor_section(b, F16sVariant::software, F16sFault::software_corrupt) == s);

    const std::vector<StorageBuffer> two{{"a", Elem::f16c}, {"b", Elem::f16c}};
    const std::string s2 = accessor_section(two, F16sVariant::hardware);
    CHECK(count(s2, kDecSig) == 1);
    CHECK(count(s2, kEncSig) == 1);
    CHECK(count(s2, "#define CLZ(x) clz(x)\n") == 1);
    CHECK(count(s2, "typedef ushort a_t;\n") == 1);
    CHECK(count(s2, "typedef ushort b_t;\n") == 1);
    CHECK(contains(s2, "static inline float a_ld(const GLOBAL a_t* b, const ulong a) { return AS_FLOAT(turbolbm_f16c_dec(b[a])); }\n"));
    CHECK(contains(s2, "static inline void b_st(GLOBAL b_t* b, const ulong a, const float v) { b[a] = turbolbm_f16c_enc(AS_UINT(v)); }\n"));
    CHECK(s2.find(kEncSig) < s2.find("typedef ushort a_t;"));

    const std::vector<StorageBuffer> mixed{{"pop_s", Elem::f16s}, {"pop_c", Elem::f16c}};
    const std::string sm = accessor_section(mixed, F16sVariant::software);
    CHECK(count(sm, "#define CLZ(x) clz(x)\n") == 1);
    CHECK(count(sm, "turbolbm_f16s_dec(const ushort h)") == 1);
    CHECK(count(sm, "turbolbm_f16s_enc(const uint x)") == 1);
    CHECK(count(sm, kDecSig) == 1);
    CHECK(count(sm, kEncSig) == 1);
    CHECK(sm.find("#define CLZ(x)") < sm.find("turbolbm_f16s_dec(const ushort h)"));
    CHECK(sm.find("turbolbm_f16s_enc(const uint x)") < sm.find(kDecSig));
    CHECK(sm.find(kEncSig) < sm.find("typedef ushort pop_s_t;"));
    CHECK(contains(sm, "static inline float pop_c_ld(const GLOBAL pop_c_t* b, const ulong a) { return AS_FLOAT(turbolbm_f16c_dec(b[a])); }\n"));
    CHECK(contains(sm, "static inline float pop_s_ld(const GLOBAL pop_s_t* b, const ulong a) { return AS_FLOAT(turbolbm_f16s_dec(b[a])); }\n"));

    const std::string sh = accessor_section(mixed, F16sVariant::hardware);
    CHECK(count(sh, "#define CLZ(x) clz(x)\n") == 1);
    CHECK(contains(sh, "#define HALF_LD(a, p) vload_half((a), (const GLOBAL half*)(p))\n"));
    CHECK(contains(sh, "HALF_ST_RTE(v * 0x1p15f, a, b); }\n"));
    CHECK(count(sh, kDecSig) == 1);
    CHECK_FALSE(contains(sh, "turbolbm_f16s_dec"));

    const std::string helpers = helpers_of(s);
    CHECK(helpers.size() > 200);
    CHECK_FALSE(contains(helpers, "half"));
    CHECK_FALSE(contains(helpers, "float"));
    CHECK_FALSE(contains(helpers, "double"));
    CHECK_FALSE(contains(helpers, "as_float"));
    CHECK_FALSE(contains(helpers, "AS_FLOAT"));
    CHECK_FALSE(contains(helpers, "vload_half"));
    CHECK_FALSE(contains(helpers, "vstore_half"));
    CHECK_FALSE(std::regex_search(helpers, std::regex(R"(0[xX][0-9a-fA-F.]*[pP])")));
    const std::string no_hex = std::regex_replace(helpers, std::regex(R"(0[xX][0-9a-fA-F]+[uUlL]*)"), "H");
    CHECK_FALSE(std::regex_search(no_hex, std::regex(R"([0-9]\.|\.[0-9]|[0-9][eE][-+]?[0-9]|[0-9][fF]\b)")));

    const std::vector<StorageBuffer> none{{"pop_f", Elem::f32}, {"st", Elem::f16s}};
    CHECK_FALSE(contains(accessor_section(none, F16sVariant::software), "turbolbm_f16c"));
    CHECK_FALSE(contains(accessor_section(none, F16sVariant::hardware), "turbolbm_f16c"));
}

TEST_CASE("f16c element and value types") {
    const std::vector<StorageBuffer> b{{"v", Elem::f16c}};
    const std::string s = accessor_section(b, F16sVariant::hardware);
    CHECK(contains(s, "typedef ushort v_t;\n"));
    CHECK(contains(s, "static inline float v_ld(const GLOBAL v_t* b, const ulong a)"));
    CHECK(contains(s, "static inline void v_st(GLOBAL v_t* b, const ulong a, const float v)"));

    for (Elem e : {Elem::f64, Elem::i64}) {
        const std::vector<StorageBuffer> bad{{"v", e}};
        bool threw = false;
        try {
            (void)accessor_section(bad, F16sVariant::hardware);
        } catch (const turbolbm::Error& err) {
            threw = true;
            CHECK(err.kind() == turbolbm::ErrorKind::InvalidArgument);
        }
        CHECK(threw);
    }
    const std::vector<StorageBuffer> mixed{{"a", Elem::f16c}, {"b", Elem::f64}};
    CHECK_THROWS_AS((void)accessor_section(mixed, F16sVariant::hardware), turbolbm::Error);

    const std::vector<StorageBuffer> many{{"pop_f", Elem::f32}, {"st", Elem::f16c}, {"fld_c", Elem::u8}};
    const std::string a = accessor_section(many, F16sVariant::hardware);
    CHECK(a == accessor_section(many, F16sVariant::hardware));
    CHECK(a.find("typedef float pop_f_t;") < a.find("typedef ushort st_t;"));
    CHECK(a.find("typedef ushort st_t;") < a.find("typedef uchar fld_c_t;"));
    CHECK(contains(a, kF16cBuf));
}

TEST_CASE("f16c faults change only helper text") {
    const std::string clean = f16c_section();
    const std::size_t clean_dec = clean.find(kDecSig);
    const std::size_t clean_enc = clean.find(kEncSig);
    const std::size_t clean_buf = clean.find("typedef ushort st_t;");
    REQUIRE(clean_dec != std::string::npos);
    REQUIRE(clean_enc != std::string::npos);
    REQUIRE(clean_buf != std::string::npos);
    const std::string clean_head = clean.substr(0, clean_dec);
    const std::string clean_dec_text = clean.substr(clean_dec, clean_enc - clean_dec);
    const std::string clean_enc_text = clean.substr(clean_enc, clean_buf - clean_enc);
    const std::string clean_tail = clean.substr(clean_buf);

    struct Case {
        F16cFault fault;
        bool dec_changes, enc_changes;
    };
    for (const Case& c : {Case{F16cFault::encode_ties_even, false, true}, Case{F16cFault::decode_flush_subnormal, true, false}}) {
        const std::string s = f16c_section(c.fault);
        CHECK(s != clean);
        const std::size_t dec = s.find(kDecSig);
        const std::size_t enc = s.find(kEncSig);
        const std::size_t buf = s.find("typedef ushort st_t;");
        REQUIRE(dec != std::string::npos);
        REQUIRE(enc != std::string::npos);
        REQUIRE(buf != std::string::npos);
        REQUIRE(dec < enc);
        REQUIRE(enc < buf);
        CHECK(count(s, kDecSig) == 1);
        CHECK(count(s, kEncSig) == 1);
        CHECK(s.substr(0, dec) == clean_head);
        CHECK(s.substr(buf) == clean_tail);
        const bool dec_same = s.substr(dec, enc - dec) == clean_dec_text;
        const bool enc_same = s.substr(enc, buf - enc) == clean_enc_text;
        CHECK(dec_same == !c.dec_changes);
        CHECK(enc_same == !c.enc_changes);
        const std::vector<StorageBuffer> none{{"pop_f", Elem::f32}};
        CHECK(accessor_section(none, F16sVariant::hardware, F16sFault::none, c.fault) == accessor_section(none, F16sVariant::hardware));
        const std::vector<StorageBuffer> sw{{"st", Elem::f16s}};
        CHECK(accessor_section(sw, F16sVariant::software, F16sFault::none, c.fault) == accessor_section(sw, F16sVariant::software));
    }
    CHECK(f16c_section(F16cFault::encode_ties_even) != f16c_section(F16cFault::decode_flush_subnormal));
    const std::vector<StorageBuffer> mixed{{"pop_s", Elem::f16s}, {"pop_c", Elem::f16c}};
    const std::string base = accessor_section(mixed, F16sVariant::software);
    const std::string faulty = accessor_section(mixed, F16sVariant::software, F16sFault::none, F16cFault::encode_ties_even);
    CHECK(faulty != base);
    const std::size_t cut = base.find(kDecSig);
    REQUIRE(cut != std::string::npos);
    CHECK(faulty.substr(0, cut) == base.substr(0, cut));
}
