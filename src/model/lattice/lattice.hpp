#pragma once

#include <array>
#include <cstdint>
#include <span>
#include <string_view>

namespace turbolbm {

struct Lattice {
    std::string_view name;
    int dim;
    int q;
    std::span<const std::array<int, 3>> c;
    std::span<const double> w;
    std::span<const int> opp;
    double cs2;
};

const Lattice& lattice(std::string_view name);

enum class LatticeKind : std::uint8_t { hydrodynamic, scalar };

std::span<const Lattice* const> all_lattices();

LatticeKind lattice_kind(const Lattice&);

}
