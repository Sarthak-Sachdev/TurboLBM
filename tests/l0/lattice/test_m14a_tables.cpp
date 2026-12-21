#include <ostream>

#include <doctest/doctest.h>

#include <array>
#include <cstddef>
#include <set>
#include <span>
#include <string>
#include <string_view>
#include <vector>

#include "base/error.hpp"
#include "model/gen_streaming/lattice_pairs.hpp"
#include "model/lattice/lattice.hpp"

namespace {

struct Row {
    std::array<int, 3> c;
    int opp;
    int w_num;
    int w_den;
};

struct Spec {
    const char* name;
    int dim, q;
    double cs2;
    std::vector<Row> rows;
};

const std::vector<Spec>& specs() {
    static const std::vector<Spec> s = {
        {"d2q5", 2, 5, 1.0 / 3.0,
         {{{0, 0, 0}, 0, 1, 3},
          {{1, 0, 0}, 2, 1, 6},
          {{-1, 0, 0}, 1, 1, 6},
          {{0, 1, 0}, 4, 1, 6},
          {{0, -1, 0}, 3, 1, 6}}},
        {"d2q9", 2, 9, 1.0 / 3.0,
         {{{0, 0, 0}, 0, 4, 9},
          {{1, 0, 0}, 2, 1, 9},
          {{-1, 0, 0}, 1, 1, 9},
          {{0, 1, 0}, 4, 1, 9},
          {{0, -1, 0}, 3, 1, 9},
          {{1, 1, 0}, 6, 1, 36},
          {{-1, -1, 0}, 5, 1, 36},
          {{1, -1, 0}, 8, 1, 36},
          {{-1, 1, 0}, 7, 1, 36}}},
        {"d3q7", 3, 7, 1.0 / 4.0,
         {{{0, 0, 0}, 0, 1, 4},
          {{1, 0, 0}, 2, 1, 8},
          {{-1, 0, 0}, 1, 1, 8},
          {{0, 1, 0}, 4, 1, 8},
          {{0, -1, 0}, 3, 1, 8},
          {{0, 0, 1}, 6, 1, 8},
          {{0, 0, -1}, 5, 1, 8}}},
        {"d3q15", 3, 15, 1.0 / 3.0,
         {{{0, 0, 0}, 0, 2, 9},
          {{1, 0, 0}, 2, 1, 9},
          {{-1, 0, 0}, 1, 1, 9},
          {{0, 1, 0}, 4, 1, 9},
          {{0, -1, 0}, 3, 1, 9},
          {{0, 0, 1}, 6, 1, 9},
          {{0, 0, -1}, 5, 1, 9},
          {{1, 1, 1}, 8, 1, 72},
          {{-1, -1, -1}, 7, 1, 72},
          {{1, 1, -1}, 10, 1, 72},
          {{-1, -1, 1}, 9, 1, 72},
          {{1, -1, 1}, 12, 1, 72},
          {{-1, 1, -1}, 11, 1, 72},
          {{-1, 1, 1}, 14, 1, 72},
          {{1, -1, -1}, 13, 1, 72}}},
        {"d3q27", 3, 27, 1.0 / 3.0,
         {{{0, 0, 0}, 0, 8, 27},
          {{1, 0, 0}, 2, 2, 27},
          {{-1, 0, 0}, 1, 2, 27},
          {{0, 1, 0}, 4, 2, 27},
          {{0, -1, 0}, 3, 2, 27},
          {{0, 0, 1}, 6, 2, 27},
          {{0, 0, -1}, 5, 2, 27},
          {{1, 1, 0}, 8, 1, 54},
          {{-1, -1, 0}, 7, 1, 54},
          {{1, 0, 1}, 10, 1, 54},
          {{-1, 0, -1}, 9, 1, 54},
          {{0, 1, 1}, 12, 1, 54},
          {{0, -1, -1}, 11, 1, 54},
          {{1, -1, 0}, 14, 1, 54},
          {{-1, 1, 0}, 13, 1, 54},
          {{1, 0, -1}, 16, 1, 54},
          {{-1, 0, 1}, 15, 1, 54},
          {{0, 1, -1}, 18, 1, 54},
          {{0, -1, 1}, 17, 1, 54},
          {{1, 1, 1}, 20, 1, 216},
          {{-1, -1, -1}, 19, 1, 216},
          {{1, 1, -1}, 22, 1, 216},
          {{-1, -1, 1}, 21, 1, 216},
          {{1, -1, 1}, 24, 1, 216},
          {{-1, 1, -1}, 23, 1, 216},
          {{-1, 1, 1}, 26, 1, 216},
          {{1, -1, -1}, 25, 1, 216}}},
    };
    return s;
}

}

TEST_CASE("tables equal the documented tables") {
    for (const Spec& s : specs()) {
        INFO("lattice " << std::string(s.name));
        const turbolbm::Lattice& L = turbolbm::lattice(s.name);
        CHECK(L.name == std::string_view(s.name));
        CHECK(L.dim == s.dim);
        CHECK(L.q == s.q);
        CHECK(L.cs2 == s.cs2);
        REQUIRE(L.c.size() == s.rows.size());
        REQUIRE(L.w.size() == s.rows.size());
        REQUIRE(L.opp.size() == s.rows.size());
        for (std::size_t i = 0; i < s.rows.size(); ++i) {
            CAPTURE(i);
            CHECK(L.c[i] == s.rows[i].c);
            CHECK(L.opp[i] == s.rows[i].opp);
            CHECK(L.w[i] == static_cast<double>(s.rows[i].w_num) / static_cast<double>(s.rows[i].w_den));
        }
    }
}

TEST_CASE("every compiled set") {
    const std::vector<std::string_view> order = {"d2q5", "d2q9", "d3q7", "d3q15", "d3q19", "d3q27"};
    const std::span<const turbolbm::Lattice* const> all = turbolbm::all_lattices();
    REQUIRE(all.size() == order.size());
    for (std::size_t n = 0; n < order.size(); ++n) {
        REQUIRE(all[n] != nullptr);
        const turbolbm::Lattice& L = *all[n];
        INFO("lattice " << std::string(order[n]));
        CHECK(L.name == order[n]);
        CHECK(&L == &turbolbm::lattice(order[n]));
        REQUIRE(L.c.size() == static_cast<std::size_t>(L.q));
        REQUIRE(L.opp.size() == static_cast<std::size_t>(L.q));
        CHECK((L.c[0] == std::array<int, 3>{0, 0, 0}));
        CHECK(L.opp[0] == 0);
        for (int i = 0; i < L.q; ++i) {
            CAPTURE(i);
            const std::size_t u = static_cast<std::size_t>(i);
            const std::size_t o = static_cast<std::size_t>(L.opp[u]);
            REQUIRE(L.opp[u] >= 0);
            REQUIRE(L.opp[u] < L.q);
            for (std::size_t a = 0; a < 3; ++a) CHECK(L.c[o][a] == -L.c[u][a]);
            CHECK(L.opp[o] == i);
        }
        CHECK_NOTHROW(turbolbm::model::check_pairing(L));
    }

    try {
        (void)turbolbm::lattice("d3q13");
        FAIL("lattice(\"d3q13\") returned");
    } catch (const turbolbm::Error& e) {
        CHECK(e.kind() == turbolbm::ErrorKind::InvalidArgument);
    }

    for (const char* n : {"d2q9", "d3q15", "d3q19", "d3q27"}) {
        INFO("lattice " << std::string(n));
        CHECK(turbolbm::lattice_kind(turbolbm::lattice(n)) == turbolbm::LatticeKind::hydrodynamic);
    }
    for (const char* n : {"d2q5", "d3q7"}) {
        INFO("lattice " << std::string(n));
        CHECK(turbolbm::lattice_kind(turbolbm::lattice(n)) == turbolbm::LatticeKind::scalar);
    }
    const std::array<int, 1> opp = {0};
    const std::array<std::array<int, 3>, 1> c = {{{0, 0, 0}}};
    const std::array<double, 1> w = {1.0};
    const turbolbm::Lattice other{"d3q13", 3, 1, c, w, opp, 1.0 / 3.0};
    try {
        (void)turbolbm::lattice_kind(other);
        FAIL("lattice_kind of an unknown name returned");
    } catch (const turbolbm::Error& e) {
        CHECK(e.kind() == turbolbm::ErrorKind::InvalidArgument);
    }
}

TEST_CASE("d3q27 shares 0-18 with d3q19") {
    const turbolbm::Lattice& a = turbolbm::lattice("d3q19");
    const turbolbm::Lattice& b = turbolbm::lattice("d3q27");
    REQUIRE(a.q == 19);
    REQUIRE(b.q == 27);
    for (std::size_t k = 0; k < 19; ++k) {
        CAPTURE(k);
        CHECK(a.c[k] == b.c[k]);
        CHECK(a.opp[k] == b.opp[k]);
    }
    std::set<std::array<int, 3>> corners;
    for (std::size_t k = 19; k < 27; ++k) {
        CAPTURE(k);
        for (std::size_t ax = 0; ax < 3; ++ax) CHECK((b.c[k][ax] == 1 || b.c[k][ax] == -1));
        corners.insert(b.c[k]);
    }
    CHECK(corners.size() == 8);

    CHECK(b.w[0] == 8.0 / 27.0);
    for (std::size_t k = 1; k <= 6; ++k) CHECK(b.w[k] == 2.0 / 27.0);
    for (std::size_t k = 7; k <= 18; ++k) CHECK(b.w[k] == 1.0 / 54.0);
    for (std::size_t k = 19; k <= 26; ++k) CHECK(b.w[k] == 1.0 / 216.0);
    for (std::size_t k = 0; k < 19; ++k) {
        CAPTURE(k);
        CHECK(a.w[k] != b.w[k]);
    }
}
