#include <doctest/doctest.h>

#include <string>

#include "base/kernel_types.hpp"

using turbolbm::LineMap;
using turbolbm::LineSpan;
using turbolbm::Origin;

namespace {

LineMap make_map() {
    LineMap m;
    m.add(LineSpan{10, 19, Origin{"core.stream", "stream.frag", 100}});
    m.add(LineSpan{30, 39, Origin{"mod.b", "b.frag", 1}});
    return m;
}

bool contains(const std::string& s, const std::string& what) { return s.find(what) != std::string::npos; }

}

TEST_CASE("line map: lookup") {
    const LineMap m = make_map();

    auto first = m.lookup(10);
    REQUIRE(first.has_value());
    CHECK(first->first.module == "core.stream");
    CHECK(first->first.file == "stream.frag");
    CHECK(first->second == 100);

    auto mid = m.lookup(15);
    REQUIRE(mid.has_value());
    CHECK(mid->first.module == "core.stream");
    CHECK(mid->second == 105);

    auto last = m.lookup(19);
    REQUIRE(last.has_value());
    CHECK(last->second == 109);

    auto second = m.lookup(39);
    REQUIRE(second.has_value());
    CHECK(second->first.module == "mod.b");
    CHECK(second->first.file == "b.frag");
    CHECK(second->second == 10);

    CHECK_FALSE(m.lookup(9).has_value());
    CHECK_FALSE(m.lookup(20).has_value());
    CHECK_FALSE(m.lookup(29).has_value());
    CHECK_FALSE(m.lookup(40).has_value());
    CHECK_FALSE(m.lookup(0).has_value());
    CHECK_FALSE(LineMap{}.lookup(1).has_value());
}

TEST_CASE("line map: remap_log") {
    const LineMap m = make_map();

    SUBCASE("colon form with column") {
        const std::string out = m.remap_log("prog.cl:12:7: error: use of undeclared identifier 'foo'");
        CHECK(contains(out, "core.stream, stream.frag:102:7"));
        CHECK_FALSE(contains(out, ":12:7:"));
        CHECK(contains(out, "error: use of undeclared identifier 'foo'"));
    }
    SUBCASE("parenthesis form drops the column") {
        const std::string out = m.remap_log("prog.cl(33): error: undeclared identifier");
        CHECK(contains(out, "mod.b, b.frag:4"));
        CHECK_FALSE(contains(out, "(33)"));
        CHECK(contains(out, "error: undeclared identifier"));
    }
    SUBCASE("several occurrences in a multi-line log") {
        const std::string out = m.remap_log("a.cl:10:1: error: one\nnote\na.cl:35:9: error: two\n");
        CHECK(contains(out, "core.stream, stream.frag:100:1"));
        CHECK(contains(out, "mod.b, b.frag:6:9"));
        CHECK(contains(out, "note"));
    }
    SUBCASE("a line outside every span is left alone") {
        const std::string log = "prog.cl:50:3: warning: something\nprog.cl(50): warning: other\n";
        CHECK(m.remap_log(log) == log);
        const std::string edge = "prog.cl:20:1: x\nprog.cl:9:1: y\nprog.cl(40): z\n";
        CHECK(m.remap_log(edge) == edge);
    }
    SUBCASE("line numbers match as whole numbers") {
        const std::string log = "prog.cl:120:7: error: not line 12\n";
        CHECK(m.remap_log(log) == log);
    }
    SUBCASE("parentheses inside quoted source are left alone") {
        const std::string log = "prog.cl:5:3: error: bad call\n  x = W(15) + W(33);\n";
        CHECK(m.remap_log(log) == log);
        const std::string start = "(15): error: at line start\n";
        CHECK(contains(m.remap_log(start), "core.stream, stream.frag:105"));
    }
    SUBCASE("text without positions and an empty map") {
        const std::string log = "nothing to see here: 12 items\n";
        CHECK(m.remap_log(log) == log);
        CHECK(LineMap{}.remap_log("prog.cl:12:7: error") == "prog.cl:12:7: error");
    }
}
