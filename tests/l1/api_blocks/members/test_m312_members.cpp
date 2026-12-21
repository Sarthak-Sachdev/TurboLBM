#include <ostream>

#include <doctest/doctest.h>

#include <optional>

#include "base/error.hpp"
#include "blocks/blocks_rig.hpp"

using namespace turbolbm_m24;

namespace {

Case two_by_one() {
    Case c;
    c.lattice = "d2q9";
    c.global = {12, 8, 1};
    c.cuts = {std::vector<std::uint32_t>{7}, {}, {}};
    c.seed = 31;
    return c;
}

Case two_by_two() {
    Case c;
    c.lattice = "d2q9";
    c.global = {9, 7, 1};
    c.cuts = {std::vector<std::uint32_t>{5}, std::vector<std::uint32_t>{3}, {}};
    c.seed = 32;
    return c;
}

}

TEST_CASE("run_record moments on a group") {
    for (const Case& c : {two_by_one(), two_by_two()}) {
        INFO(c.label());
        Pair p(c);
        p.start();
        p.advance(5);
        const std::vector<std::byte> before = p.group->read_field("rho");
        const std::vector<std::byte> rho = p.single->drv.read("rho"), u = p.single->drv.read("u");
        const std::optional<std::uint64_t> vt = p.single->drv.valid_time("rho");
        REQUIRE(vt.has_value());
        CHECK(*vt == 5);
        CHECK_FALSE(before == rho);
        p.group->run_record("moments");
        CHECK(p.group->step() == 5);
        CHECK(p.group->read_field("rho") == rho);
        CHECK(p.group->read_field("u") == u);
        for (std::size_t b = 0; b < p.group->size(); ++b) {
            CHECK_MESSAGE(p.group->driver(b).valid_time("rho") == vt, "valid_time of rho on block " << b);
            CHECK(p.group->driver(b).valid_time("u") == p.single->drv.valid_time("u"));
        }
        p.advance(3);
        const Diffs d = p.diff();
        CHECK(d.in == 0);
        CHECK(d.out == 0);
        CHECK(d.raw == 0);
        p.group->run_record("moments");
        p.group->invalidate_derived();
        for (std::size_t b = 0; b < p.group->size(); ++b) CHECK_FALSE(p.group->driver(b).valid_time("rho").has_value());
    }
}

TEST_CASE("raw_states and restore on a group") {
    const Case c = two_by_two();
    Pair p(c);
    p.start();
    p.advance(4);
    const std::vector<sm::RawState> st = p.group->raw_states();
    REQUIRE(st.size() == p.group->size());
    for (const sm::RawState& s : st) CHECK(s.step == 4);
    p.advance(6);
    const Views ref = views_of(*p.single);
    {
        const std::span<const sm::RawState> shorter(st.data(), st.size() - 1);
        bool thrown = false;
        try {
            p.group->restore(shorter);
        } catch (const turbolbm::Error& e) {
            thrown = true;
            CHECK(e.kind() == turbolbm::ErrorKind::InvalidArgument);
        }
        CHECK_MESSAGE(thrown, "restore of too few states was accepted");
    }
    p.group->restore(st);
    CHECK(p.group->step() == 4);
    CHECK(count_diff(ref.in, views_of(*p.group, false).in) > 0);
    p.group->run(6, "lean");
    CHECK(p.group->step() == 10);
    const Views got = views_of(*p.group, true);
    CHECK(count_diff(ref.in, got.in) == 0);
    CHECK(count_diff(ref.out, got.out) == 0);
    CHECK(raw_diff(ref.raw, got.raw, excluded_slots(c)) == 0);
}

TEST_CASE("restore while a record is open") {
    const Case c = two_by_one();
    Pair p(c);
    p.start();
    p.advance(2);
    const sm::RawState st = p.group->driver(1).raw_state();
    const sm::Segment open = p.group->driver(1).next_segment("lean");
    REQUIRE(open.exchange != nullptr);
    bool thrown = false;
    try {
        p.group->driver(1).restore(st);
    } catch (const turbolbm::Error& e) {
        thrown = true;
        CHECK(e.kind() == turbolbm::ErrorKind::InvalidArgument);
        CHECK_MESSAGE(std::string(e.what()).find("IO-20: restore while a record is open") != std::string::npos, e.what());
    }
    CHECK(thrown);
}

TEST_CASE("population writes on a split group are refused") {
    {
        const std::unique_ptr<sm::BlockGroup> g = make_group(two_by_one());
        bool thrown = false;
        try {
            g->write_field("f", std::vector<std::byte>(16));
        } catch (const turbolbm::Error& e) {
            thrown = true;
            CHECK(e.kind() == turbolbm::ErrorKind::InvalidArgument);
            CHECK_MESSAGE(std::string(e.what()).find("restart ghost fill") != std::string::npos, e.what());
        }
        CHECK(thrown);
    }
}
