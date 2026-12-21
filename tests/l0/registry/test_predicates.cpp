#include <doctest/doctest.h>

#include <cstdio>

#include "support.hpp"

using namespace turbolbm::model;
using namespace turbolbm_test;

namespace {

std::string hex(std::uint32_t v, int digits) {
    char buf[16];
    std::snprintf(buf, sizeof buf, "0x%0*xu", digits, v);
    return buf;
}

std::string term(std::uint32_t m, std::uint32_t v, int digits) {
    return "(((uint)(c) & " + hex(m, digits) + ") == " + hex(v, digits) + ")";
}

std::string rstrip(std::string s) {
    while (!s.empty() && (s.back() == '\n' || s.back() == '\r')) s.pop_back();
    return s;
}

SetKinds hydro_kinds() {
    const std::vector<CellCondition> kinds{{"kind", "wall"}, {"kind", "moving_wall"}, {"kind", "pressure"}};
    return SetKinds{"f", kinds, kinds};
}

}

TEST_CASE("predicates: exact text") {
    const CelltypeLayout lay = allocate(plain_flow_requests());
    const std::string wl = "(" + term(0x07, 0x01, 2) + " || " + term(0x07, 0x02, 2) + " || " + term(0x07, 0x04, 2) + ")";
    const std::string expected =
        "static inline bool f_is_wall_like(const celltype_t c) { return " + wl + "; }\n"
        "static inline bool f_is_updated(const celltype_t c) { return !" + wl + "; }";
    CHECK(rstrip(predicate_source(hydro_kinds(), lay)) == expected);

    SUBCASE("kind = {fluid, wall} gives one term") {
        const std::vector<CellCondition> only{{"kind", "wall"}};
        const SetKinds k{"f", only, only};
        const std::string one = "(" + term(0x07, 0x01, 2) + ")";
        CHECK(rstrip(predicate_source(k, lay)) ==
              "static inline bool f_is_wall_like(const celltype_t c) { return " + one + "; }\n"
              "static inline bool f_is_updated(const celltype_t c) { return !" + one + "; }");
    }
    SUBCASE("a tag bit (value empty) tests that the bit is set") {
        const std::vector<CellCondition> tag{{"wall_adjacent", ""}};
        const SetKinds k{"g", tag, tag};
        const std::string one = "(" + term(0x40, 0x40, 2) + ")";
        CHECK(rstrip(predicate_source(k, lay)) ==
              "static inline bool g_is_wall_like(const celltype_t c) { return " + one + "; }\n"
              "static inline bool g_is_updated(const celltype_t c) { return !" + one + "; }");
    }
    SUBCASE("conditions naming an absent group or value are dropped; no term gives (false)") {
        const std::vector<CellCondition> absent{{"phase", "gas"}, {"kind", "no_such_value"}};
        const SetKinds k{"f", absent, absent};
        CHECK(rstrip(predicate_source(k, lay)) ==
              "static inline bool f_is_wall_like(const celltype_t c) { return (false); }\n"
              "static inline bool f_is_updated(const celltype_t c) { return !(false); }");
        const std::vector<CellCondition> mixed{{"phase", "gas"}, {"kind", "pressure"}};
        const SetKinds k2{"f", mixed, mixed};
        const std::string one = "(" + term(0x07, 0x04, 2) + ")";
        CHECK(rstrip(predicate_source(k2, lay)) ==
              "static inline bool f_is_wall_like(const celltype_t c) { return " + one + "; }\n"
              "static inline bool f_is_updated(const celltype_t c) { return !" + one + "; }");
    }
    SUBCASE("a tag condition on a group wider than 1 bit is InvalidArgument") {
        const std::vector<CellCondition> tag{{"kind", ""}};
        const SetKinds k{"f", tag, tag};
        CHECK(expect_error_kind([&] { (void)predicate_source(k, lay); }) == turbolbm::ErrorKind::InvalidArgument);
        CHECK(expect_error_kind([&] { (void)is_wall_like(k, lay, 0); }) == turbolbm::ErrorKind::InvalidArgument);
        CHECK(expect_error_kind([&] { (void)is_updated(k, lay, 0); }) == turbolbm::ErrorKind::InvalidArgument);
    }
    SUBCASE("a u16 field uses four hex digits") {
        const CelltypeLayout lay16 = allocate(free_surface_requests());
        const std::vector<CellCondition> one_c{{"kind", "wall"}, {"phase", "gas"}};
        const SetKinds k{"f", one_c, one_c};
        const std::string w = "(" + term(0x0007, 0x0001, 4) + " || " + term(0x0060, 0x0060, 4) + ")";
        CHECK(rstrip(predicate_source(k, lay16)) ==
              "static inline bool f_is_wall_like(const celltype_t c) { return " + w + "; }\n"
              "static inline bool f_is_updated(const celltype_t c) { return !" + w + "; }");
    }
}

TEST_CASE("predicates: host mirrors over all 128 words") {
    const CelltypeLayout lay = allocate(plain_flow_requests());
    const SetKinds k = hydro_kinds();
    for (std::uint32_t word = 0; word < 128; ++word) {
        const std::uint32_t code = word & 0x07u;
        const bool wall = (code == 1 || code == 2 || code == 4);
        CHECK(is_wall_like(k, lay, word) == wall);
        CHECK(is_updated(k, lay, word) == !wall);
    }
    SUBCASE("only kind = wall") {
        const std::vector<CellCondition> only{{"kind", "wall"}};
        const SetKinds k1{"f", only, only};
        for (std::uint32_t word = 0; word < 128; ++word) {
            CHECK(is_wall_like(k1, lay, word) == ((word & 7u) == 1u));
            CHECK(is_updated(k1, lay, word) == ((word & 7u) != 1u));
        }
    }
    SUBCASE("skipped may be wider than wall-like") {
        const std::vector<CellCondition> wall{{"kind", "wall"}};
        const std::vector<CellCondition> skip{{"kind", "wall"}, {"kind", "equilibrium"}};
        const SetKinds k2{"f", wall, skip};
        for (std::uint32_t word = 0; word < 128; ++word) {
            const std::uint32_t c = word & 7u;
            CHECK(is_wall_like(k2, lay, word) == (c == 1u));
            CHECK(is_updated(k2, lay, word) == (c != 1u && c != 3u));
        }
    }
}
