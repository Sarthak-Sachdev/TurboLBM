#include "model/gen_streaming/lattice_pairs.hpp"

#include <string>

#include "base/error.hpp"

namespace turbolbm::model {

int opposite(int k) noexcept {
    if (k == 0) return 0;
    return (k % 2 == 1) ? k + 1 : k - 1;
}

namespace {

[[noreturn]] void fail(const Lattice& lat, int i, const std::string& reason) {
    throw Error(ErrorKind::Configuration,
                "MEM-2: lattice " + std::string(lat.name) + ": direction " + std::to_string(i) + ": " + reason);
}

}

void check_pairing(const Lattice& lat) {
    const int q = lat.q;
    if (q % 2 == 0 || q < 1) fail(lat, q, "q must be odd, got " + std::to_string(q));
    if (static_cast<int>(lat.c.size()) != q) fail(lat, q, "velocity table size differs from q");
    for (int i = 0; i < q; ++i)
        for (int a = 0; a < 3; ++a) {
            const int v = lat.c[static_cast<std::size_t>(i)][static_cast<std::size_t>(a)];
            if (v < -1 || v > 1) fail(lat, i, "component outside {-1, 0, 1}");
            if (a == 2 && lat.dim == 2 && v != 0) fail(lat, i, "c_z must be 0 in 2D");
        }
    const auto& c = lat.c;
    if (c[0][0] != 0 || c[0][1] != 0 || c[0][2] != 0) fail(lat, 0, "direction 0 must be the rest vector");
    for (int i = 1; i < q; i += 2) {
        const auto& u = c[static_cast<std::size_t>(i)];
        const auto& w = c[static_cast<std::size_t>(i + 1)];
        if (u[0] == 0 && u[1] == 0 && u[2] == 0) fail(lat, i, "odd direction must be non-zero");
        if (w[0] != -u[0] || w[1] != -u[1] || w[2] != -u[2]) fail(lat, i, "direction " + std::to_string(i + 1) + " is not its opposite");
    }
    for (int i = 0; i < q; ++i)
        for (int j = i + 1; j < q; ++j)
            if (c[static_cast<std::size_t>(i)] == c[static_cast<std::size_t>(j)])
                fail(lat, j, "repeats direction " + std::to_string(i));
    if (!lat.opp.empty()) {
        if (static_cast<int>(lat.opp.size()) != q) fail(lat, q, "opp table size differs from q");
        for (int k = 0; k < q; ++k)
            if (lat.opp[static_cast<std::size_t>(k)] != opposite(k)) fail(lat, k, "opp table differs from the pairing rule");
    }
}

void check_block(const Lattice& lat, const BlockGeometry& g) {
    if (lat.dim == 2 && (g.owned[2] != 1 || g.split[2]))
        throw Error(ErrorKind::Configuration,
                    "MEM-22: lattice " + std::string(lat.name) + ": a two-dimensional lattice needs one cell and no split along z");
}

}
