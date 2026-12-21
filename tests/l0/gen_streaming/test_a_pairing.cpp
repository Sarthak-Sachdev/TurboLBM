#include <doctest/doctest.h>

#include <algorithm>
#include <array>
#include <utility>
#include <string>
#include <vector>

#include "base/error.hpp"
#include "model/gen_streaming/lattice_pairs.hpp"
#include "test_a_support.hpp"

using namespace turbolbm::model;
using namespace turbolbm::test_a;

namespace {

struct Outcome { bool threw = false; turbolbm::ErrorKind kind = turbolbm::ErrorKind::Internal; std::string msg; };

Outcome run_check(const turbolbm::Lattice& lat) {
    Outcome o;
    try {
        check_pairing(lat);
    } catch (const turbolbm::Error& e) {
        o.threw = true; o.kind = e.kind(); o.msg = e.what();
    }
    return o;
}

bool contains(const std::string& s, const std::string& part) { return s.find(part) != std::string::npos; }

}

TEST_CASE("pairing: the six velocity sets are accepted") {
    CHECK_FALSE(run_check(turbolbm::lattice("d3q19")).threw);
    CHECK_FALSE(run_check(d2q5()).threw);
    CHECK_FALSE(run_check(d3q7()).threw);
    CHECK_FALSE(run_check(d2q9()).threw);
    CHECK_FALSE(run_check(d3q15()).threw);
    CHECK_FALSE(run_check(d3q27()).threw);
}

TEST_CASE("pairing: D3Q19 with directions 2 and 3 exchanged is rejected at direction 1") {
    std::array<V3, 19> c{};
    for (int k = 0; k < 19; ++k) c[k] = kD3Q27[k];
    std::swap(c[2], c[3]);
    const auto lat = make_lattice("d3q19_swapped", 3, c);
    const Outcome o = run_check(lat);
    REQUIRE(o.threw);
    CHECK(o.kind == turbolbm::ErrorKind::Configuration);
    CHECK(contains(o.msg, "MEM-2"));
    CHECK(contains(o.msg, "direction 1"));
}

TEST_CASE("pairing: a non-zero rest vector is rejected at direction 0") {
    std::array<V3, 19> c{};
    for (int k = 0; k < 19; ++k) c[k] = kD3Q27[k];
    c[0] = {1, 0, 0};
    const Outcome o = run_check(make_lattice("d3q19_rest", 3, c));
    REQUIRE(o.threw);
    CHECK(o.kind == turbolbm::ErrorKind::Configuration);
    CHECK(contains(o.msg, "MEM-2"));
    CHECK(contains(o.msg, "direction 0"));
}

TEST_CASE("pairing: an even q is rejected") {
    std::array<V3, 18> c{};
    for (int k = 0; k < 18; ++k) c[k] = kD3Q27[k];
    const Outcome o = run_check(make_lattice("q18", 3, c));
    REQUIRE(o.threw);
    CHECK(o.kind == turbolbm::ErrorKind::Configuration);
    CHECK(contains(o.msg, "MEM-2"));
}

TEST_CASE("pairing: a repeated pair is rejected") {
    std::array<V3, 19> c{};
    for (int k = 0; k < 19; ++k) c[k] = kD3Q27[k];
    c[3] = c[1];
    c[4] = c[2];
    const Outcome o = run_check(make_lattice("d3q19_repeat", 3, c));
    REQUIRE(o.threw);
    CHECK(o.kind == turbolbm::ErrorKind::Configuration);
    CHECK(contains(o.msg, "MEM-2"));
    CHECK(contains(o.msg, "direction"));
}

TEST_CASE("pairing: a zero direction in an odd slot, a component outside {-1,0,1} and c_z in 2D are rejected") {
    {
        std::array<V3, 5> c = kD2Q5;
        c[3] = {0, 0, 0};
        c[4] = {0, 0, 0};
        const Outcome o = run_check(make_lattice("d2q5_zero", 2, c));
        REQUIRE(o.threw);
        CHECK(o.kind == turbolbm::ErrorKind::Configuration);
        CHECK(contains(o.msg, "MEM-2"));
    }
    {
        std::array<V3, 5> c = kD2Q5;
        c[1] = {2, 0, 0};
        c[2] = {-2, 0, 0};
        const Outcome o = run_check(make_lattice("d2q5_wide", 2, c));
        REQUIRE(o.threw);
        CHECK(o.kind == turbolbm::ErrorKind::Configuration);
        CHECK(contains(o.msg, "MEM-2"));
    }
    {
        std::array<V3, 5> c = kD2Q5;
        c[3] = {0, 0, 1};
        c[4] = {0, 0, -1};
        const Outcome o = run_check(make_lattice("d2q5_z", 2, c));
        REQUIRE(o.threw);
        CHECK(o.kind == turbolbm::ErrorKind::Configuration);
        CHECK(contains(o.msg, "MEM-2"));
    }
}

TEST_CASE("pairing: an opposite table that disagrees with the pairing is rejected") {
    const turbolbm::Lattice& d19 = turbolbm::lattice("d3q19");
    std::vector<int> opp(d19.opp.begin(), d19.opp.end());
    REQUIRE(opp.size() == 19);
    opp[1] = 3;
    turbolbm::Lattice lat = d19;
    lat.opp = opp;
    const Outcome o = run_check(lat);
    REQUIRE(o.threw);
    CHECK(o.kind == turbolbm::ErrorKind::Configuration);
    CHECK(contains(o.msg, "MEM-2"));
}

TEST_CASE("pairing: opposite() is 0 -> 0, odd k -> k + 1, even k -> k - 1") {
    CHECK(opposite(0) == 0);
    CHECK(opposite(7) == 8);
    CHECK(opposite(8) == 7);
    for (int k = 1; k < 27; ++k) CHECK(opposite(opposite(k)) == k);
    const turbolbm::Lattice& d19 = turbolbm::lattice("d3q19");
    for (int k = 0; k < 19; ++k) CHECK(opposite(k) == d19.opp[k]);
}
