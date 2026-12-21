#pragma once

#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <random>
#include <string>
#include <vector>

#include <doctest/doctest.h>

#include "base/f16.hpp"
#include "boundary_mirror.hpp"
#include "reference/pair_rig.hpp"

namespace turbolbm_m17c {

namespace m13 = turbolbm_m13b;
namespace md = turbolbm::model;
namespace sm = turbolbm::sim;

inline const char* mode_name(md::WallMode m) { return m == md::WallMode::one_step ? "one_step" : "implicit"; }
inline const std::array<md::WallMode, 2>& wall_modes() {
    static const std::array<md::WallMode, 2> v = {md::WallMode::one_step, md::WallMode::implicit};
    return v;
}

struct Option {
    const char* name;
    bool local;
};
inline const std::array<Option, 2>& options() {
    static const std::array<Option, 2> v = {{{"reference", false}, {"local", true}}};
    return v;
}

inline m13::Row boundary_row(const m13::LatSpec& lat, md::WallMode mode, bool local, bool eq, md::Elem storage = md::Elem::f32) {
    m13::Row r{lat, m13::Coll::srt, storage, mode};
    r.moving = true;
    r.eq = eq;
    r.local = local;
    return r;
}

inline md::ModelConfig without_force(md::ModelConfig cfg) {
    std::vector<std::string> mods;
    for (const std::string& m : cfg.modules)
        if (m != "force.uniform") mods.push_back(m);
    cfg.modules = mods;
    cfg.params.erase("body_force");
    return cfg;
}

inline std::uint32_t bits(float f) { return turbolbm_m09b::bits_of(f); }

inline bool same_velocity(float device, float mirror, float d_term, float e_term) {
    if (bits(device) == bits(mirror)) return true;
    if (turbolbm::backend::test_device().info().cr_div_sqrt) return false;
    auto ulp = [](float x) { return static_cast<double>(std::nextafter(std::fabs(x), INFINITY)) - static_cast<double>(std::fabs(x)); };
    const double allowance = 4.0 * ulp(d_term) + 4.0 * ulp(e_term);
    return std::fabs(static_cast<double>(device) - static_cast<double>(mirror)) <= allowance;
}

inline std::vector<std::uint32_t> read_words(m13::Side& s) {
    const std::vector<std::byte> raw = s.drv->read_field("celltype");
    const std::size_t w = md::elem_bytes(s.built->registry.celltypes.elem());
    std::vector<std::uint32_t> out(raw.size() / w, 0u);
    for (std::size_t i = 0; i < out.size(); ++i) std::memcpy(&out[i], raw.data() + i * w, w);
    return out;
}

inline std::vector<std::uint8_t> moving_adjacent_brute(const m13::HostState& hs) {
    std::vector<std::uint8_t> out(static_cast<std::size_t>(hs.n_cells), 0u);
    for (std::uint64_t n = 0; n < hs.n_cells; ++n) {
        if (hs.kind[n] != m13::Kind::fluid) continue;
        for (int k = 1; k < hs.L->q; ++k) {
            const std::uint64_t m = md::neighbour_index(hs.block, *hs.L, n, k);
            if (m != n && hs.kind[m] == m13::Kind::moving_wall) {
                out[n] = 1u;
                break;
            }
        }
    }
    return out;
}

inline m13::HostState blank_state(const m13::LatSpec& lat, float rho0) {
    m13::HostState hs;
    hs.lat = lat;
    hs.L = &turbolbm::lattice(lat.name);
    hs.block = md::BlockGeometry{lat.box, {false, false, false}, 0};
    hs.n_cells = hs.block.cells_padded();
    const std::size_t n_cells = static_cast<std::size_t>(hs.n_cells);
    hs.kind.assign(n_cells, m13::Kind::fluid);
    hs.rho.assign(n_cells, rho0);
    hs.u.assign(3 * n_cells, 0.0f);
    return hs;
}

inline std::uint32_t encode(md::Elem storage, float v) {
    if (storage == md::Elem::f32) return bits(v);
    REQUIRE(storage == md::Elem::f16s);
    return static_cast<std::uint32_t>(turbolbm::f16s_encode(v));
}

inline std::array<float, 3> force_floats(const turbolbm::Lattice& lat) {
    const std::array<double, 3> f = m13::body_force(lat);
    return {static_cast<float>(f[0]), static_cast<float>(f[1]), static_cast<float>(f[2])};
}

}
