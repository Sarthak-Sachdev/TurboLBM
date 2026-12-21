#include "sim/geometry/consistency.hpp"

#include <string>

#include "base/error.hpp"
#include "sim/geometry/faces_detail.hpp"

namespace turbolbm::sim::geo {

namespace {

const char* kind_name(unsigned k) {
    static const char* const names[] = {"fluid", "wall", "moving_wall", "equilibrium", "pressure"};
    return k < 5 ? names[k] : "unknown";
}

}

std::vector<Issue> consistency(const Grid& g, std::span<const FaceSpec> specs, std::array<bool, 5> enabled) {
    const std::size_t nx = g.shape[0], ny = g.shape[1], nz = g.shape[2];
    const std::size_t n = nx * ny * nz;
    if (g.kind.size() != n) throw Error(ErrorKind::InvalidArgument, "IO-3: kind array has the wrong size");
    const auto cell = [&](std::size_t c) { return std::array<std::uint32_t, 3>{static_cast<std::uint32_t>(c % nx), static_cast<std::uint32_t>((c / nx) % ny), static_cast<std::uint32_t>(c / (nx * ny))}; };
    std::vector<Issue> out;

    {
        Issue io3;
        io3.requirement = "IO-3";
        std::array<std::uint64_t, 5> per_kind{};
        std::uint64_t unknown = 0;
        std::size_t first = 0;
        for (std::size_t c = 0; c < n; ++c) {
            const std::uint8_t k = g.kind[c];
            if (k == 0 || (k < enabled.size() && enabled[k])) continue;
            if (io3.count == 0) first = c;
            ++io3.count;
            if (k < per_kind.size()) ++per_kind[k]; else ++unknown;
        }
        if (io3.count > 0) {
            io3.first = cell(first);
            io3.text = "cells of a kind whose module is not enabled:";
            for (unsigned k = 1; k < 5; ++k)
                if (per_kind[k]) io3.text += std::string(" ") + kind_name(k) + " (" + std::to_string(per_kind[k]) + ")";
            if (unknown) io3.text += " unknown kind (" + std::to_string(unknown) + ")";
            io3.text += "; first cell (" + std::to_string(io3.first[0]) + ", " + std::to_string(io3.first[1]) + ", " + std::to_string(io3.first[2]) + ")";
            out.push_back(std::move(io3));
        }
    }

    {
        const auto eff = detail::effective_faces_pos(specs);
        unsigned lined = 0;
        for (unsigned f = 0; f < 6; ++f)
            if (eff[f] && eff[f]->spec.cond != Condition::periodic) lined |= 1u << f;
        if (lined != 0) {
            Issue mem;
            mem.requirement = "MEM-23";
            std::size_t first = 0;
            detail::for_each_layer_cell(g.shape, [&](std::uint32_t i, std::uint32_t j, std::uint32_t k, std::size_t c) {
                if ((detail::faces_at(g.shape, i, j, k) & lined) == 0 || g.kind[c] != 0 || (!g.open.empty() && g.open[c] != 0) || (!g.wet.empty() && g.wet[c] != 0) || (!g.outflow.empty() && g.outflow[c] != 0)) return;
                if (mem.count == 0) first = c;
                ++mem.count;
            });
            if (mem.count > 0) {
                mem.first = cell(first);
                mem.text = std::to_string(mem.count) + " fluid cell(s) in the outermost layer of a face with a boundary condition; first cell (" + std::to_string(mem.first[0]) + ", " +
                           std::to_string(mem.first[1]) + ", " + std::to_string(mem.first[2]) + ")";
                out.push_back(std::move(mem));
            }
        }
    }
    return out;
}

}
