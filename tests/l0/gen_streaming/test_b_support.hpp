#pragma once

#include <array>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

#include "base/error.hpp"
#include "model/assembler/emitter.hpp"
#include "model/assembler/interfaces.hpp"
#include "model/lattice/lattice.hpp"
#include "model/model.hpp"
#include "model/registry/celltype.hpp"

namespace turbolbm_test_7b {

class RigIndexEmitter final : public turbolbm::model::IndexEmitter {
public:
    explicit RigIndexEmitter(const turbolbm::model::BlockGeometry& b)
        : owned_(b.owned), pad_(b.pad()), padded_(b.padded()), split_(b.split), suffix_(b.index64() ? "ul" : "u") {}

    void emit_cell(turbolbm::model::Emitter& e) const override {
        const std::uint64_t nx = owned_[0], ny = owned_[1], nz = owned_[2];
        e.line("const index_t id = (index_t)get_global_id(0);");
        e.line("if (id >= " + lit(nx * ny * nz) + ") return;");
        e.line("const uint4 xyz = (uint4)((uint)(id % " + lit(nx) + ")" + padterm(0) + ", (uint)((id / " + lit(nx) + ") % " + lit(ny) + ")" +
               padterm(1) + ", (uint)(id / " + lit(nx * ny) + ")" + padterm(2) + ", 0u);");
        e.line("const index_t n = (index_t)xyz.x + " + lit(padded_[0]) + " * ((index_t)xyz.y + " + lit(padded_[1]) + " * (index_t)xyz.z);");
    }

    std::string neighbour(int dx, int dy, int dz) const override {
        const int d[3] = {dx, dy, dz};
        const std::uint64_t stride[3] = {1, padded_[0], static_cast<std::uint64_t>(padded_[0]) * padded_[1]};
        const char axis[3] = {'x', 'y', 'z'};
        std::string out = "n";
        bool any = false;
        for (int a = 0; a < 3; ++a) {
            if (d[a] == 0) continue;
            any = true;
            const std::string op = d[a] > 0 ? " + " : " - ";
            if (split_[a]) {
                out += op + lit(stride[a]);
            } else {
                const std::uint64_t last = padded_[a] - 1u, x = last * stride[a];
                const std::uint64_t edge = d[a] > 0 ? last : 0u;
                out += op + "((xyz." + axis[a] + " == " + std::to_string(edge) + "u) ? " + lit(0) + " - " + lit(x) + " : " + lit(stride[a]) + ")";
            }
        }
        return any ? "(" + out + ")" : out;
    }

    std::string literal(std::uint64_t v) const override { return lit(v); }

private:
    std::string lit(std::uint64_t v) const { return std::to_string(v) + suffix_; }
    std::string padterm(int a) const { return pad_[a] != 0 ? " + " + std::to_string(pad_[a]) + "u" : ""; }

    std::array<std::uint32_t, 3> owned_, pad_, padded_;
    std::array<bool, 3> split_;
    const char* suffix_;
};

inline turbolbm::model::CelltypeLayout make_layout() {
    using turbolbm::model::BitGroupRequest;
    const std::vector<std::string> walls{"wall", "moving_wall", "pressure"};
    std::vector<BitGroupRequest> r;
    r.push_back(BitGroupRequest{"kind", 3, {"fluid", "wall", "moving_wall", "equilibrium", "pressure"}, walls, walls, "boundary.wall"});
    r.push_back(BitGroupRequest{"wall_adjacent", 1, {"clear", "set"}, {}, {}, "streaming.inplace"});
    r.push_back(BitGroupRequest{"user", 2, {"u0", "u1", "u2", "u3"}, {}, {}, "framework"});
    return turbolbm::model::CelltypeLayout::allocate(r);
}

inline turbolbm::model::SetKinds make_kinds(const std::string& set = "f") {
    turbolbm::model::SetKinds k;
    k.set = set;
    for (const char* v : {"wall", "moving_wall", "pressure"}) {
        k.wall_like.push_back({"kind", v});
        k.skipped.push_back({"kind", v});
    }
    return k;
}

struct Ctx {
    turbolbm::model::BlockGeometry geom;
    turbolbm::model::SetDecl set;
    turbolbm::model::CelltypeLayout layout;
    std::unique_ptr<turbolbm::model::IndexEmitter> index;
    turbolbm::model::SetContext sc;

    Ctx(const turbolbm::model::BlockGeometry& block, turbolbm::model::Elem storage, turbolbm::model::WallMode wall, const char* lattice_name = "d3q19")
        : geom(block),
          set{"f", lattice_name, storage, 0.0, {}},
          layout(make_layout()),
          index(std::make_unique<RigIndexEmitter>(block)),
          sc{set, turbolbm::lattice(lattice_name), storage, wall, *index, layout, geom} {}
    Ctx(const Ctx&) = delete;
    Ctx& operator=(const Ctx&) = delete;
};

}
