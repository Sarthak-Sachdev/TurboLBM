#include <algorithm>
#include <array>
#include <cctype>
#include <cstdio>
#include <string>

#include "base/error.hpp"
#include "model/boundary_open/open_ref.hpp"
#include "sim/api/impl.hpp"

namespace turbolbm {

namespace geo = turbolbm::sim::geo;
namespace ob = turbolbm::model::open_bc;
using turbolbm::Error;
using turbolbm::ErrorKind;

namespace {

const char* const kFace[6] = {"x-", "x+", "y-", "y+", "z-", "z+"};

std::string lower_of(std::string s) {
    for (char& c : s) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    return s;
}

std::string g(double v) {
    char b[64];
    std::snprintf(b, sizeof b, "%g", v);
    return b;
}

std::string e3(double v) {
    char b[64];
    std::snprintf(b, sizeof b, "%.3e", v);
    return b;
}

}

template <class V>
static std::array<const typename V::value_type*, 6> last_faces(const V& faces) {
    std::array<const typename V::value_type*, 6> last{};
    for (const auto& f : faces) {
        const std::size_t i = static_cast<std::size_t>(f.spec.face);
        if (last[i] == nullptr || f.spec.order >= last[i]->spec.order) last[i] = &f;
    }
    return last;
}

static ob::FaceParams params_of(const geo::FaceSpec& s) {
    ob::FaceParams p;
    p.sigma = s.sigma;
    p.length = s.length;
    p.mach = s.mach;
    p.density = s.density;
    p.tangential_rate = s.tangential_rate;
    return p;
}

void Simulation::Impl::check_open_declarations() const {
    const auto last = last_faces(faces);
    bool any = false;
    for (const FaceDecl* f : last) any = any || (f != nullptr && f->spec.cond == geo::Condition::open);
    if (!any) return;
    const auto refuse = [](const std::string& what) { throw Error(ErrorKind::Configuration, "OPEN-12: the open face (CharacteristicBoundary) cannot be used with " + what + " (version 1)"); };
    if (opt.blocks[0] * opt.blocks[1] * opt.blocks[2] != 1) refuse("more than one block (" + std::to_string(opt.blocks[0]) + " x " + std::to_string(opt.blocks[1]) + " x " + std::to_string(opt.blocks[2]) + ")");
    if (lower_of(opt.collision.kind) == "mrt") refuse("the MRT collision");
    if (body_force) refuse("a uniform body force");
    if (opt.free_surface) refuse("free surface");
    if (thermal_on()) refuse("thermal");
    if (!opt.particles.empty()) refuse("particles");
    if (!moving.empty()) refuse("moving bodies");
    if (opt.wall_mode == "implicit") refuse("the implicit wall mode (the open face needs one_step)");
    std::vector<geo::FaceSpec> specs;
    for (const FaceDecl& f : faces) specs.push_back(f.spec);
    geo::check_open_faces(specs, opt.shape, static_cast<std::uint32_t>(dim));
}

void Simulation::Impl::add_open_model(turbolbm::model::ModelConfig& cfg) const {
    const auto last = last_faces(faces);
    std::vector<double> k1(6, 0.0), kt(6, 0.0), rinf(6, 1.0);
    bool any = false;
    for (std::size_t f = 0; f < 6; ++f) {
        if (last[f] == nullptr || last[f]->spec.cond != geo::Condition::open) continue;
        any = true;
        const ob::FaceParams p = params_of(last[f]->spec);
        const double extent = static_cast<double>(opt.shape[f / 2]);
        k1[f] = ob::k1(p, extent);
        kt[f] = ob::kt(p, extent);
        rinf[f] = p.density;
    }
    if (!any) return;
    cfg.modules.push_back("boundary.open");
    cfg.params["open_k1"] = turbolbm::model::ParamValue{k1, false};
    cfg.params["open_kt"] = turbolbm::model::ParamValue{kt, false};
    cfg.params["open_rho_inf"] = turbolbm::model::ParamValue{rinf, false};
    int face_mask = 0, bounded_mask = 0;
    for (std::size_t f = 0; f < 6; ++f) {
        if (last[f] != nullptr && last[f]->spec.cond == geo::Condition::open) face_mask |= 1 << f;
        if (last[f] != nullptr && last[f]->spec.cond != geo::Condition::periodic) bounded_mask |= 1 << (f / 2);
    }
    cfg.params["open_faces"] = turbolbm::model::ParamValue{{static_cast<double>(face_mask)}, true};
    cfg.params["open_bounded"] = turbolbm::model::ParamValue{{static_cast<double>(bounded_mask)}, true};
}

std::string Simulation::Impl::open_describe() const {
    const auto last = last_faces(faces);
    std::array<bool, 6> is_open{};
    bool any = false;
    for (std::size_t f = 0; f < 6; ++f) {
        is_open[f] = last[f] != nullptr && last[f]->spec.cond == geo::Condition::open;
        any = any || is_open[f];
    }
    if (!any) return {};
    std::string out;
    for (std::size_t f = 0; f < 6; ++f) {
        if (!is_open[f]) continue;
        const geo::FaceSpec& s = last[f]->spec;
        const ob::FaceParams p = params_of(s);
        const double extent = static_cast<double>(opt.shape[f / 2]);
        out += std::string("boundary.open: face ") + kFace[f] + " CharacteristicBoundary sigma " + g(s.sigma) + " length " + g(s.length ? *s.length : extent) + (s.length ? "" : " (box extent)") + " mach " + g(s.mach) +
               " density " + g(s.density) + " -> K1 " + e3(ob::k1(p, extent)) + ", Kt " + e3(ob::kt(p, extent)) + (s.tangential_rate ? " (given)" : " (= K1)") + " per step (OPEN-5)\n";
    }
    std::vector<geo::FaceSpec> specs;
    for (const FaceDecl& f : faces) specs.push_back(f.spec);
    const geo::OpenCounts n = geo::count_open_cells(specs, opt.shape);
    std::string edges;
    for (std::size_t a = 0; a < 6; ++a)
        for (std::size_t b = a + 1; b < 6; ++b)
            if (a / 2 != b / 2 && is_open[a] && is_open[b]) edges += (edges.empty() ? "" : ", ") + std::string(kFace[a]) + "/" + kFace[b];
    out += "boundary.open: cells " + std::to_string(n.face) + " face, " + std::to_string(n.edge) + " edge, " + std::to_string(n.corner) + " corner";
    if (!edges.empty()) out += "; edges " + edges + " sum the target increments of their faces and are rebuilt like face cells (OPEN-9)";
    out += "\n";
    out += "boundary.open: samples of the writing flavour show the open cells one step ahead (ARCH-9 exception, OPEN-4)\n";
    return out;
}

}
