#pragma once

#include <array>
#include <cstdint>
#include <span>
#include <string_view>
#include <string>
#include <vector>

#include "base/error.hpp"
#include "model/lattice/lattice.hpp"
#include "model/model.hpp"

namespace turbolbm::test_a {

using V3 = std::array<int, 3>;

inline constexpr std::array<V3, 27> kD3Q27 = {{
    {0, 0, 0},
    {1, 0, 0}, {-1, 0, 0}, {0, 1, 0}, {0, -1, 0}, {0, 0, 1}, {0, 0, -1},
    {1, 1, 0}, {-1, -1, 0}, {1, 0, 1}, {-1, 0, -1}, {0, 1, 1}, {0, -1, -1},
    {1, -1, 0}, {-1, 1, 0}, {1, 0, -1}, {-1, 0, 1}, {0, 1, -1}, {0, -1, 1},
    {1, 1, 1}, {-1, -1, -1}, {1, 1, -1}, {-1, -1, 1}, {1, -1, 1}, {-1, 1, -1}, {-1, 1, 1}, {1, -1, -1}}};

inline constexpr std::array<V3, 5> kD2Q5 = {{{0, 0, 0}, {1, 0, 0}, {-1, 0, 0}, {0, 1, 0}, {0, -1, 0}}};
inline constexpr std::array<V3, 7> kD3Q7 = {{{0, 0, 0}, {1, 0, 0}, {-1, 0, 0}, {0, 1, 0}, {0, -1, 0}, {0, 0, 1}, {0, 0, -1}}};
inline constexpr std::array<V3, 9> kD2Q9 = {{{0, 0, 0}, {1, 0, 0}, {-1, 0, 0}, {0, 1, 0}, {0, -1, 0},
                                              {1, 1, 0}, {-1, -1, 0}, {1, -1, 0}, {-1, 1, 0}}};
inline constexpr std::array<V3, 15> kD3Q15 = {{{0, 0, 0}, {1, 0, 0}, {-1, 0, 0}, {0, 1, 0}, {0, -1, 0}, {0, 0, 1}, {0, 0, -1},
                                               {1, 1, 1}, {-1, -1, -1}, {1, 1, -1}, {-1, -1, 1},
                                               {1, -1, 1}, {-1, 1, -1}, {-1, 1, 1}, {1, -1, -1}}};

inline turbolbm::Lattice make_lattice(std::string_view name, int dim, std::span<const V3> c) {
    return turbolbm::Lattice{name, dim, static_cast<int>(c.size()), c, {}, {}, 1.0 / 3.0};
}

inline turbolbm::Lattice d2q5() { return make_lattice("d2q5", 2, kD2Q5); }
inline turbolbm::Lattice d3q7() { return make_lattice("d3q7", 3, kD3Q7); }
inline turbolbm::Lattice d2q9() { return make_lattice("d2q9", 2, kD2Q9); }
inline turbolbm::Lattice d3q15() { return make_lattice("d3q15", 3, kD3Q15); }
inline turbolbm::Lattice d3q27() { return make_lattice("d3q27", 3, kD3Q27); }

inline std::vector<turbolbm::Lattice> six_lattices() {
    return {turbolbm::lattice("d3q19"), d2q5(), d3q7(), d2q9(), d3q15(), d3q27()};
}

inline turbolbm::model::BlockGeometry block(std::array<std::uint32_t, 3> owned, std::array<bool, 3> split = {false, false, false},
                                        std::uint32_t halo = 0) {
    turbolbm::model::BlockGeometry g;
    g.owned = owned;
    g.split = split;
    g.halo = halo;
    return g;
}

template <class F>
bool throws_kind(F&& f, turbolbm::ErrorKind kind) {
    try {
        f();
    } catch (const turbolbm::Error& e) {
        return e.kind() == kind;
    } catch (...) {
        return false;
    }
    return false;
}

}
