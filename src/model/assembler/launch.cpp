#include "model/assembler/launch.hpp"

#include <string>

#include "base/error.hpp"
#include "base/util.hpp"

namespace turbolbm::model {

namespace {

class BlockIndex final : public IndexEmitter {
public:
    BlockIndex(const BlockGeometry& b, LaunchShape shape) : shape_(shape) {
        padded_ = b.padded();
        pad_ = b.pad();
        owned_ = b.owned;
        split_ = b.split;
        halo_ = b.halo;
        suffix_ = b.index64() ? "ul" : "u";
    }

    void emit_cell(Emitter& e) const override {
        const std::uint64_t nx = owned_[0], ny = owned_[1], nz = owned_[2];
        if (shape_ == LaunchShape::linear) {
            e.line("if (get_global_id(0) >= " + lit(nx * ny * nz) + ") return;");
            e.line("const index_t id = (index_t)get_global_id(0);");
            e.line("if (id >= " + lit(nx * ny * nz) + ") return;");
            e.line("const uint4 xyz = (uint4)((uint)(id % " + lit(nx) + ")" + pad_term(0) + ", (uint)((id / " + lit(nx) + ") % " +
                   lit(ny) + ")" + pad_term(1) + ", (uint)(id / " + lit(nx * ny) + ")" + pad_term(2) + ", 0u);");
        } else {
            e.line("const uint ox = (uint)get_global_id(0);");
            e.line("if (ox >= " + std::to_string(nx) + "u) return;");
            e.line("const uint4 xyz = (uint4)(ox" + pad_term(0) + ", (uint)get_global_id(1)" + pad_term(1) +
                   ", (uint)get_global_id(2)" + pad_term(2) + ", 0u);");
        }
        e.line("const index_t n = (index_t)xyz.x + " + lit(padded_[0]) + " * ((index_t)xyz.y + " + lit(padded_[1]) +
               " * (index_t)xyz.z);");
    }

    std::string neighbour(int dx, int dy, int dz) const override {
        const int d[3] = {dx, dy, dz};
        const std::uint64_t stride[3] = {1, padded_[0], static_cast<std::uint64_t>(padded_[0]) * padded_[1]};
        const char axis[3] = {'x', 'y', 'z'};
        std::string out = "n";
        bool any = false;
        for (int a = 0; a < 3; ++a) {
            if (d[a] < -1 || d[a] > 1) throw Error(ErrorKind::InvalidArgument, "neighbour offset outside -1..1");
            if (d[a] == 0) continue;
            if (split_[a] && halo_ == 0)
                throw Error(ErrorKind::InvalidArgument, "neighbour across a split axis needs a halo (halo width 0)");
            any = true;
            const char* op = d[a] > 0 ? " + " : " - ";
            if (split_[a]) {
                out += op + lit(stride[a]);
            } else {
                const std::uint64_t last = padded_[a] - 1u;
                const std::uint64_t edge = d[a] > 0 ? last : 0u;
                out += std::string(op) + "((xyz." + axis[a] + " == " + std::to_string(edge) + "u) ? " + lit(0) + " - " +
                       lit(last * stride[a]) + " : " + lit(stride[a]) + ")";
            }
        }
        return any ? "(" + out + ")" : out;
    }

    std::string literal(std::uint64_t v) const override { return lit(v); }
    LaunchShape shape() const override { return shape_; }

private:
    std::string lit(std::uint64_t v) const { return std::to_string(v) + suffix_; }
    std::string pad_term(int a) const { return pad_[a] != 0 ? " + " + std::to_string(pad_[a]) + "u" : ""; }

    LaunchShape shape_;
    std::array<std::uint32_t, 3> padded_{}, pad_{}, owned_{};
    std::array<bool, 3> split_{};
    std::uint32_t halo_ = 0;
    const char* suffix_ = "u";
};

}

std::unique_ptr<IndexEmitter> make_index_emitter(const BlockGeometry& b, LaunchShape shape) {
    return std::make_unique<BlockIndex>(b, shape);
}

backend::Launch launch_for(const KernelInfo& k, std::uint32_t work_group) {
    backend::Launch l;
    if (work_group == 0) throw Error(ErrorKind::InvalidArgument, "launch_for: work group size 0");
    const std::uint64_t nx = k.domain[0], ny = k.domain[1], nz = k.domain[2];
    if (k.shape == LaunchShape::linear) {
        l.dims = 1;
        l.global = {round_up(nx * ny * nz, work_group), 1, 1};
        l.local = {work_group, 1, 1};
    } else {
        l.dims = 3;
        l.global = {round_up(nx, work_group), ny, nz};
        l.local = {work_group, 1, 1};
    }
    return l;
}

}
