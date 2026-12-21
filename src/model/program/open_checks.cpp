#include "model/program/open_checks.hpp"

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstring>
#include <vector>
#include <string>

#include "base/error.hpp"
#include "model/lattice/lattice.hpp"
#include "model/modules/registry.hpp"
#include "model/registry/celltype.hpp"

namespace turbolbm::model {

namespace {

bool starts_with(const std::string& s, const char* prefix) { return s.rfind(prefix, 0) == 0; }

}

void check_open_model(const ModelConfig& cfg) {
    if (std::find(cfg.modules.begin(), cfg.modules.end(), "boundary.open") == cfg.modules.end()) return;
    const auto refuse = [](const std::string& what) { throw turbolbm::Error(turbolbm::ErrorKind::Configuration, "OPEN-12: the open face (module boundary.open) cannot be used with " + what + " (version 1)"); };
    for (const std::string& m : cfg.modules) {
        if (starts_with(m, "force.") && m != "force.stg") refuse("the force module '" + m + "'");
        if (starts_with(m, "thermal.")) refuse("the thermal module '" + m + "'");
        if (starts_with(m, "collision.mrt")) refuse("the MRT collision ('" + m + "')");
        if (m == "free_surface" || starts_with(m, "free_surface.")) refuse("free surface ('" + m + "')");
        if (m == "particles" || starts_with(m, "particles.")) refuse("particles ('" + m + "')");
        if (m == "body.moving") refuse("moving bodies ('" + m + "')");
    }
    if (cfg.wall != WallMode::one_step) refuse("the implicit wall mode (the module needs one_step)");
}

void check_open_model(const ModuleRegistry& reg, const ModelConfig& cfg) {
    check_open_model(cfg);
    if (std::find(cfg.modules.begin(), cfg.modules.end(), "boundary.open") == cfg.modules.end()) return;
    std::size_t sets = 0;
    for (const Module* m : resolve(reg, cfg).modules) sets += m->sets.size();
    if (sets > 1)
        throw turbolbm::Error(turbolbm::ErrorKind::Configuration, "OPEN-12: the open face (module boundary.open) cannot be used with a second population set (the model has " + std::to_string(sets) + " population sets; version 1)");
}

namespace {

std::string at_text(const std::array<std::int64_t, 3>& c) { return "(" + std::to_string(c[0]) + ", " + std::to_string(c[1]) + ", " + std::to_string(c[2]) + ")"; }

template <class W>
void scan_open(const FinaliseInput& in, const std::byte* words, int open_faces, int open_bounded) {
    const CelltypeLayout& layout = in.registry.celltypes;
    const BitGroup* kind = layout.find("kind");
    const BitGroup* open = layout.find("open");
    if (kind == nullptr || open == nullptr) return;
    const BlockGeometry& block = in.registry.fields.block();
    const std::int64_t n[3] = {block.owned[0], block.owned[1], block.owned[2]};
    const std::uint32_t kmask = kind->mask(), omask = open->mask();
    const std::uint32_t fluid = kind->code("fluid"), moving = kind->code("moving_wall"), pressure = kind->code("pressure"), equilibrium = kind->code("equilibrium");
    std::vector<std::array<int, 3>> offsets;
    for (const Module* m : in.active.modules)
        for (const SetDecl& s : m->sets)
            if (offsets.empty() && turbolbm::lattice(s.lattice).dim >= 2 && lattice_kind(turbolbm::lattice(s.lattice)) == LatticeKind::hydrodynamic)
                for (const auto& c : turbolbm::lattice(s.lattice).c)
                    if (c[0] != 0 || c[1] != 0 || c[2] != 0) offsets.push_back({c[0], c[1], c[2]});
    const auto word = [&](std::int64_t x, std::int64_t y, std::int64_t z) {
        W w;
        std::memcpy(&w, words + block.owned_index(static_cast<std::uint32_t>(x), static_cast<std::uint32_t>(y), static_cast<std::uint32_t>(z)) * sizeof(W), sizeof(W));
        return static_cast<std::uint32_t>(w);
    };
    const auto kind_name = [&](std::uint32_t k) -> std::string {
        if (k == fluid) return "fluid";
        if (k == moving) return "moving_wall";
        if (k == pressure) return "pressure";
        if (k == equilibrium) return "equilibrium";
        return "wall";
    };
    const auto bad_neighbour = [&](const std::array<std::int64_t, 3>& c, bool with_equilibrium, std::array<std::int64_t, 3>& found, std::string& what) {
        for (const auto& o : offsets) {
            std::array<std::int64_t, 3> p{};
            for (std::size_t a = 0; a < 3; ++a) p[a] = ((c[a] + o[a]) % n[a] + n[a]) % n[a];
            const std::uint32_t k = word(p[0], p[1], p[2]) & kmask;
            if (k == moving || k == pressure || (with_equilibrium && k == equilibrium)) {
                found = p;
                what = kind_name(k);
                return true;
            }
        }
        return false;
    };
    const auto refuse = [](const std::string& what) { throw turbolbm::Error(turbolbm::ErrorKind::Configuration, "OPEN-11: " + what); };
    for (std::int64_t z = 0; z < n[2]; ++z)
        for (std::int64_t y = 0; y < n[1]; ++y)
            for (std::int64_t x = 0; x < n[0]; ++x) {
                if ((word(x, y, z) & omask) == 0) continue;
                const std::array<std::int64_t, 3> c{x, y, z};
                std::array<std::int64_t, 3> found{};
                std::string what;
                if (bad_neighbour(c, false, found, what))
                    refuse("the open cell " + at_text(c) + " has the " + what + " cell " + at_text(found) + " as a neighbour; an open cell shall have no moving_wall or pressure neighbour");
                std::array<std::int64_t, 3> step{0, 0, 0};
                int planes = 0;
                for (int f = 0; f < 6; ++f) {
                    if (((open_faces >> f) & 1) == 0) continue;
                    const std::size_t a = static_cast<std::size_t>(f / 2);
                    if (c[a] == (f % 2 == 0 ? 0 : n[a] - 1)) {
                        step[a] = f % 2 == 0 ? 1 : -1;
                        ++planes;
                    }
                }
                if (planes == 0) continue;
                if (planes > 1) {
                    for (std::size_t a = 0; a < 3; ++a) {
                        std::vector<std::int64_t> d;
                        if (step[a] != 0) d = {step[a], 2 * step[a]};
                        else if (n[a] > 1 && ((open_bounded >> a) & 1) == 0) d = {-1, 1};
                        else if (n[a] > 1) d = c[a] == 1 ? std::vector<std::int64_t>{1, 2} : (c[a] == n[a] - 2 ? std::vector<std::int64_t>{-1, -2} : std::vector<std::int64_t>{-1, 1});
                        for (const std::int64_t o : d) {
                            std::array<std::int64_t, 3> r = c;
                            r[a] = ((c[a] + o) % n[a] + n[a]) % n[a];
                            const std::uint32_t w = word(r[0], r[1], r[2]);
                            if ((w & kmask) != fluid || (w & omask) == 0)
                                refuse("the cell " + at_text(r) + " (read by the edge or corner cell " + at_text(c) + ") is not an open cell; it shall be one");
                        }
                    }
                    continue;
                }
                for (int i = 0; i < 2; ++i) {
                    std::array<std::int64_t, 3> r{};
                    for (std::size_t a = 0; a < 3; ++a) r[a] = c[a] + step[a] * (i + 1);
                    const std::uint32_t w = word(r[0], r[1], r[2]);
                    const std::string role = "layer " + std::to_string(i + 1);
                    if ((w & kmask) != fluid)
                        refuse("the cell " + at_text(r) + " (" + role + " of the open cell " + at_text(c) + ") is a " + kind_name(w & kmask) + " cell; it shall be a fluid cell");
                    if ((w & omask) != 0) refuse("the cell " + at_text(r) + " (" + role + " of the open cell " + at_text(c) + ") is an open cell; it shall not be");
                    if (bad_neighbour(r, true, found, what))
                        refuse("the cell " + at_text(r) + " (" + role + " of the open cell " + at_text(c) + ") has the " + what + " cell " + at_text(found) +
                               " as a neighbour; it shall have no moving_wall, pressure or equilibrium neighbour");
                }
            }
}

}

void check_open_geometry(const FinaliseInput& in, std::span<const std::byte> celltype) {
    if (std::find(in.config.modules.begin(), in.config.modules.end(), "boundary.open") == in.config.modules.end()) return;
    const auto it = in.config.params.find("open_faces");
    const int faces = it == in.config.params.end() || it->second.v.empty() ? 0 : static_cast<int>(it->second.v.front());
    const auto ib = in.config.params.find("open_bounded");
    const int bounded = ib == in.config.params.end() || ib->second.v.empty() ? 0 : static_cast<int>(ib->second.v.front());
    const std::size_t width = elem_bytes(in.registry.celltypes.elem());
    if (width == 1) scan_open<std::uint8_t>(in, celltype.data(), faces, bounded);
    else if (width == 2) scan_open<std::uint16_t>(in, celltype.data(), faces, bounded);
    else scan_open<std::uint32_t>(in, celltype.data(), faces, bounded);
}

}
