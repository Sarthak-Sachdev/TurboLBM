#include <doctest/doctest.h>

#include "support.hpp"

using namespace turbolbm::model;
using namespace turbolbm_test;

namespace {

void check_same(const CelltypeLayout& a, const CelltypeLayout& b) {
    REQUIRE(a.groups().size() == b.groups().size());
    for (std::size_t i = 0; i < a.groups().size(); ++i) {
        const BitGroup& x = a.groups()[i];
        const BitGroup& y = b.groups()[i];
        CHECK(x.name == y.name);
        CHECK(x.offset == y.offset);
        CHECK(x.width == y.width);
        CHECK(x.values == y.values);
        CHECK(x.module == y.module);
    }
    CHECK(a.bits_used() == b.bits_used());
    CHECK(a.elem() == b.elem());
}

}

TEST_CASE("allocator: 7 bits give u8") {
    const CelltypeLayout lay = allocate(plain_flow_requests());
    CHECK(lay.bits_used() == 7);
    CHECK(lay.elem() == Elem::u8);

    REQUIRE(lay.groups().size() == 4);
    CHECK(lay.groups()[0].name == "kind");
    CHECK(lay.groups()[1].name == "user");
    CHECK(lay.groups()[2].name == "moving_adjacent");
    CHECK(lay.groups()[3].name == "wall_adjacent");

    REQUIRE(lay.find("kind") != nullptr);
    REQUIRE(lay.find("user") != nullptr);
    REQUIRE(lay.find("moving_adjacent") != nullptr);
    REQUIRE(lay.find("wall_adjacent") != nullptr);
    CHECK(lay.find("phase") == nullptr);

    CHECK(lay.find("kind")->mask() == 0x07u);
    CHECK(lay.find("user")->mask() == 0x18u);
    CHECK(lay.find("moving_adjacent")->mask() == 0x20u);
    CHECK(lay.find("wall_adjacent")->mask() == 0x40u);
    CHECK(lay.find("kind")->offset == 0);
    CHECK(lay.find("user")->offset == 3);
    CHECK(lay.find("moving_adjacent")->offset == 5);
    CHECK(lay.find("wall_adjacent")->offset == 6);
    CHECK(lay.find("wall_adjacent")->module == "streaming.inplace");

    const BitGroup& kind = *lay.find("kind");
    CHECK(kind.code("fluid") == 0);
    CHECK(kind.code("wall") == 1);
    CHECK(kind.code("moving_wall") == 2);
    CHECK(kind.code("equilibrium") == 3);
    CHECK(kind.code("pressure") == 4);
    CHECK(lay.find("user")->code("u3") == (3u << 3));
    CHECK(lay.find("wall_adjacent")->code("set") == 0x40u);
}

TEST_CASE("allocator: 11 bits give u16") {
    const CelltypeLayout lay = allocate(free_surface_requests());
    CHECK(lay.bits_used() == 11);
    CHECK(lay.elem() == Elem::u16);

    REQUIRE(lay.groups().size() == 6);
    const char* order[] = {"kind", "mark", "phase", "user", "moving_adjacent", "wall_adjacent"};
    for (std::size_t i = 0; i < 6; ++i) CHECK(lay.groups()[i].name == order[i]);

    CHECK(lay.find("kind")->mask() == 0x007u);
    CHECK(lay.find("mark")->mask() == 0x018u);
    CHECK(lay.find("phase")->mask() == 0x060u);
    CHECK(lay.find("user")->mask() == 0x180u);
    CHECK(lay.find("moving_adjacent")->mask() == 0x200u);
    CHECK(lay.find("wall_adjacent")->mask() == 0x400u);
    CHECK(lay.find("phase")->code("gas") == (3u << 5));
}

TEST_CASE("allocator: 32-bit case") {
    auto two = [](std::uint32_t w1, std::uint32_t w2) {
        return std::vector<BitGroupRequest>{group("a", w1, {"x", "y"}, "moda"), group("b", w2, {"x", "y"}, "modb")};
    };
    const CelltypeLayout l17 = allocate(two(9, 8));
    CHECK(l17.bits_used() == 17);
    CHECK(l17.elem() == Elem::u32);
    const CelltypeLayout l16 = allocate(two(8, 8));
    CHECK(l16.bits_used() == 16);
    CHECK(l16.elem() == Elem::u16);
    const CelltypeLayout l8 = allocate(two(4, 4));
    CHECK(l8.elem() == Elem::u8);

    const CelltypeLayout l32 = allocate(two(16, 16));
    CHECK(l32.bits_used() == 32);
    CHECK(l32.elem() == Elem::u32);
    CHECK(l32.find("b")->mask() == 0xFFFF0000u);

    std::vector<BitGroupRequest> r33 = two(16, 16);
    r33.push_back(group("c", 1, {"x", "y"}, "modc"));
    const AssemblyError e = expect_assembly_error([&] { allocate(r33); });
    CHECK(e.code() == ErrorCode::E_MANIFEST);
    CHECK(e.module() == "modc");
    CHECK(e.requirement() == "ARCH-10");
}

TEST_CASE("allocator: invalid requests") {
    SUBCASE("width 0") {
        const std::vector<BitGroupRequest> r{group("z", 0, {"only"}, "modz")};
        const AssemblyError e = expect_assembly_error([&] { allocate(r); });
        CHECK(e.code() == ErrorCode::E_MANIFEST);
        CHECK(e.module() == "modz");
        CHECK(contains(e.what(), "modz"));
    }
    SUBCASE("9 values in 3 bits") {
        const std::vector<BitGroupRequest> r{
            group("many", 3, {"a", "b", "c", "d", "e", "f", "g", "h", "i"}, "modm")};
        const AssemblyError e = expect_assembly_error([&] { allocate(r); });
        CHECK(e.code() == ErrorCode::E_MANIFEST);
        CHECK(e.module() == "modm");
    }
    SUBCASE("8 values in 3 bits are accepted") {
        const std::vector<BitGroupRequest> r{group("ok", 3, {"a", "b", "c", "d", "e", "f", "g", "h"}, "modm")};
        CHECK(allocate(r).bits_used() == 3);
    }
    SUBCASE("identical duplicates are E_CONFLICT too (one module owns a group)") {
        std::vector<BitGroupRequest> r = plain_flow_requests();
        r.push_back(kind_group("other.module"));
        const AssemblyError e = expect_assembly_error([&] { allocate(r); });
        CHECK(e.code() == ErrorCode::E_CONFLICT);
        CHECK(contains(e.what(), "boundary.wall"));
        CHECK(contains(e.what(), "other.module"));
    }
    SUBCASE("conflicting duplicates name both modules") {
        std::vector<BitGroupRequest> r = plain_flow_requests();
        r.push_back(group("kind", 3, {"fluid", "wall", "other"}, "other.module"));
        const AssemblyError e = expect_assembly_error([&] { allocate(r); });
        CHECK(e.code() == ErrorCode::E_CONFLICT);
        CHECK(contains(e.what(), "boundary.wall"));
        CHECK(contains(e.what(), "other.module"));
    }
    SUBCASE("a different width conflicts") {
        std::vector<BitGroupRequest> r = plain_flow_requests();
        r.push_back(group("user", 3, {"u0", "u1", "u2", "u3"}, "other.module"));
        const AssemblyError e = expect_assembly_error([&] { allocate(r); });
        CHECK(e.code() == ErrorCode::E_CONFLICT);
    }
}

TEST_CASE("bit map round trip") {
    for (const auto& reqs : {plain_flow_requests(), free_surface_requests()}) {
        const CelltypeLayout lay = allocate(reqs);
        const std::string text = lay.to_text();
        CHECK_FALSE(text.empty());
        const CelltypeLayout back = CelltypeLayout::from_text(text);
        check_same(lay, back);
        CHECK(back.to_text() == text);
    }
    SUBCASE("malformed text throws turbolbm::Error") {
        CHECK(expect_error_kind([] { CelltypeLayout::from_text("this is [[[ not toml"); }) != turbolbm::ErrorKind::Internal);
        CHECK_THROWS_AS(CelltypeLayout::from_text("[[group]]\nname = \n"), turbolbm::Error);
        CHECK_THROWS_AS(CelltypeLayout::from_text("[[group]]\nname = \"kind\"\nwidth = \"three\"\n"), turbolbm::Error);
    }
}
