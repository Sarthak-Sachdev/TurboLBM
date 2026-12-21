#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstring>

#include "base/error.hpp"
#include "model/free_surface/plic.hpp"
#include "sim/api/impl.hpp"
#include "sim/api/support.hpp"
#include "sim/geometry/shapes.hpp"

namespace turbolbm {

namespace geo = turbolbm::sim::geo;
using turbolbm::Error;
using turbolbm::ErrorKind;

namespace {

[[noreturn]] void bad(const std::string& msg) { throw Error(ErrorKind::InvalidArgument, msg); }
[[noreturn]] void refuse(const std::string& msg) { throw Error(ErrorKind::Configuration, msg); }

std::string lower(std::string s) {
    for (char& c : s) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    return s;
}

std::optional<geo::Vec3> analytic_normal(const ShapeSpec& spec, const geo::Vec3& p) {
    if (!spec.with.empty()) return std::nullopt;
    const std::string t = lower(spec.type);
    const auto arg3 = [&](const char* n) -> std::optional<geo::Vec3> {
        const auto it = spec.args.find(n);
        if (it == spec.args.end() || it->second.size() < 2) return std::nullopt;
        return geo::Vec3{it->second[0], it->second[1], it->second.size() > 2 ? it->second[2] : 0.0};
    };
    if (t == "sphere") {
        const auto c = arg3("center");
        if (!c) return std::nullopt;
        const double dx = p[0] - (*c)[0], dy = p[1] - (*c)[1], dz = p[2] - (*c)[2];
        const double r = std::sqrt(dx * dx + dy * dy + dz * dz);
        if (!(r > 1e-12)) return std::nullopt;
        return geo::Vec3{dx / r, dy / r, dz / r};
    }
    if (t == "cylinder" && !spec.args.count("length")) {
        const auto c = arg3("center");
        const auto ax = spec.args.find("axis");
        if (!c || ax == spec.args.end() || ax->second.empty()) return std::nullopt;
        const int axis = static_cast<int>(ax->second[0]);
        geo::Vec3 d{p[0] - (*c)[0], p[1] - (*c)[1], p[2] - (*c)[2]};
        d[static_cast<std::size_t>(axis)] = 0.0;
        const double r = std::sqrt(d[0] * d[0] + d[1] * d[1] + d[2] * d[2]);
        if (!(r > 1e-12)) return std::nullopt;
        return geo::Vec3{d[0] / r, d[1] / r, d[2] / r};
    }
    if (t == "halfspace" || t == "half_space") {
        const auto n = arg3("normal");
        if (!n) return std::nullopt;
        const double big = std::max({std::fabs((*n)[0]), std::fabs((*n)[1]), std::fabs((*n)[2])});
        if (!(big > 0)) return std::nullopt;
        const geo::Vec3 u{(*n)[0] / big, (*n)[1] / big, (*n)[2] / big};
        const double m = std::sqrt(u[0] * u[0] + u[1] * u[1] + u[2] * u[2]);
        return geo::Vec3{u[0] / m, u[1] / m, u[2] / m};
    }
    return std::nullopt;
}

}

void Simulation::Impl::fill(const ShapeSpec& shape) {
    require_open("fill");
    if (shape.si && !units) bad("IO-2: a fill given in SI units needs the units option");
    if (has_mesh(shape)) bad("IO-4: fill takes analytic shapes; a mesh has no signed distance for the fill level");
    (void)build_shape(shape);
    FillDecl d;
    d.shape = shape;
    fills.push_back(std::move(d));
    ops.push_back(Op{false, fills.size() - 1, true});
}

void Simulation::Impl::fs_fill_one(const FillDecl& d, std::vector<float>& out) const {
    const std::array<std::uint32_t, 3>& S = opt.shape;
    const double m = d.shape.si ? units->m() : 1.0;
    if (lower(d.shape.type) == "box" && d.shape.with.empty()) {
        const std::vector<double>& lo = d.shape.args.at("lo");
        const std::vector<double>& hi = d.shape.args.at("hi");
        std::size_t n = 0;
        for (std::uint32_t k = 0; k < S[2]; ++k)
            for (std::uint32_t j = 0; j < S[1]; ++j)
                for (std::uint32_t i = 0; i < S[0]; ++i, ++n) {
                    const std::array<double, 3> x{static_cast<double>(i), static_cast<double>(j), static_cast<double>(k)};
                    double phi = 1.0;
                    for (std::size_t a = 0; a < 3; ++a) {
                        const double l = a < lo.size() ? lo[a] / m : 0.0, h = a < hi.size() ? hi[a] / m : 0.0;
                        phi *= std::min(std::max(std::min(h, x[a] + 0.5) - std::max(l, x[a] - 0.5), 0.0), 1.0);
                    }
                    out[n] = std::max(out[n], static_cast<float>(phi));
                }
        return;
    }
    const geo::ShapePtr shape = build_shape(d.shape);
    const double h = 1e-3 * m;
    std::size_t n = 0;
    for (std::uint32_t k = 0; k < S[2]; ++k)
        for (std::uint32_t j = 0; j < S[1]; ++j)
            for (std::uint32_t i = 0; i < S[0]; ++i, ++n) {
                const geo::Vec3 p = d.shape.si ? geo::Vec3{i * m, j * m, k * m} : geo::Vec3{static_cast<double>(i), static_cast<double>(j), static_cast<double>(k)};
                const double s = shape->sd(p) / m;
                double phi;
                if (s <= -1.5) phi = 1.0;
                else if (s >= 1.5) phi = 0.0;
                else {
                    std::optional<geo::Vec3> nrm = analytic_normal(d.shape, p);
                    if (!nrm) {
                        geo::Vec3 g{};
                        for (std::size_t a = 0; a < 3; ++a) {
                            geo::Vec3 pp = p, pm = p;
                            pp[a] += h;
                            pm[a] -= h;
                            g[a] = (shape->sd(pp) - shape->sd(pm)) / (2.0 * h);
                        }
                        const double len = std::sqrt(g[0] * g[0] + g[1] * g[1] + g[2] * g[2]);
                        if (len > 1e-12) nrm = geo::Vec3{g[0] / len, g[1] / len, g[2] / len};
                    }
                    phi = nrm ? turbolbm::model::fs::plic_volume(-s, *nrm) : (s <= 0.0 ? 1.0 : 0.0);
                }
                out[n] = std::max(out[n], static_cast<float>(phi));
            }
}

void Simulation::Impl::check_output_fields() const {
    for (const OutputDecl& o : outs)
        for (const std::string& f : o.fields) {
            if (f == "T" && !thermal_on()) bad("IO-29: the field T can be written only with the thermal declaration (Options::thermal, lb.Thermal)");
            const bool fs_field = f == "fill_level" || f == "mass" || f == "excess_mass";
            const bool pf_field = f == "phi" || f == "p";
            const bool ok = output_dim(f) && (!fs_field || fs_on()) && (!pf_field || pf_on()) && (f != "curvature" || (fs_on() && opt.free_surface->curvature));
            if (!ok) {
                std::string avail = "rho, u, force_static, nu_t";
                if (thermal_on()) avail += ", T";
                if (fs_on()) avail += ", fill_level, mass, excess_mass";
                if (fs_on() && opt.free_surface->curvature) avail += ", curvature";
                if (pf_on()) avail += ", phi, p";
                bad("IO-16: field '" + f + "' cannot be written (" + avail + ")");
            }
        }
}

void Simulation::Impl::fs_check_declarations() const {
    if (!fs_on()) {
        const bool any_fill = !fills.empty() || std::any_of(inits.begin(), inits.end(), [](const InitDecl& d) { return d.field == "fill_level"; });
        if (any_fill) refuse("FS-4: fill() and init('fill_level') need the free-surface model (Options::free_surface, modules=[\"free_surface\"])");
        if (std::any_of(inits.begin(), inits.end(), [](const InitDecl& d) { return d.field == "phase"; }))
            refuse("FS-4: init('phase') (the free-surface types of path B) needs the free-surface model (Options::free_surface, modules=[\"free_surface\"])");
        return;
    }
    if (dim != 3) refuse("FS-1: the module free_surface needs a three-dimensional lattice (D3Q15, D3Q19, D3Q27), got '" + opt.lattice + "'");
    if (opt.wall_mode != "one_step") refuse("FS-37: the module free_surface needs the reflection rule one_step, wall_mode is '" + opt.wall_mode + "'");
    if (!opt.streaming.empty() && opt.streaming != "inplace" && opt.streaming != "streaming.inplace")
        refuse("ARCH-28: the module free_surface requires streaming.inplace, Options::streaming is '" + opt.streaming + "'");
    if (opt.free_surface->init_repair != "demote" && opt.free_surface->init_repair != "promote")
        refuse("FS-4: FreeSurface init_repair is '" + opt.free_surface->init_repair + "'; the repair of the initialisation is demote or promote");
    if (!moving.empty()) refuse("FS-51: the module free_surface conflicts with body.moving (a body with a prescribed motion changes the geometry during the run)");
    const Needs need = needs();
    if (need.moving) refuse("FS-51: the module free_surface conflicts with boundary.moving_wall (a wall face or a body with a velocity)");
    if (need.pressure) refuse("FS-51: the module free_surface conflicts with boundary.pressure (the pressure outlet, CORE-31)");
    if (thermal_on()) refuse("FS-51: the module free_surface conflicts with the thermal model (Thermal, module thermal." + std::string(dim == 2 ? "d2q5" : "d3q7") + "; version 1)");
    if (!opt.particles.empty()) refuse("FS-51: the module free_surface conflicts with particles (Particles '" + opt.particles.front().name + "', module particles; tracers and two-way coupled particles alike, version 1)");
}

void Simulation::Impl::fs_add_modules(turbolbm::model::ModelConfig& cfg) const {
    namespace md = turbolbm::model;
    if (!fs_on()) return;
    const FreeSurface& f = *opt.free_surface;
    if (!body_force) cfg.params["body_force"] = md::ParamValue{{0.0, 0.0, 0.0}, false};
    cfg.modules.push_back("free_surface");
    if (f.curvature) cfg.modules.push_back("free_surface.curvature");
    const auto value = [&](const char* name, double v) {
        for (const auto& p : params)
            if (p.first == name && !p.second.empty()) v = p.second.front();
        cfg.params[name] = md::ParamValue{{v}, false};
    };
    value("sigma", f.sigma);
    value("mark_epsilon", f.mark_epsilon);
    value("velocity_clamp", f.velocity_clamp);
}

FsMass Simulation::Impl::mass_total() {
    finalize();
    if (!fs_on()) bad("FS-34: mass_total needs the free-surface model (Options::free_surface)");
    (void)engine->bring_current("rho");
    const turbolbm::sim::FsMassSums s = engine->fs_mass_total();
    FsMass r;
    r.n_f = s.n_f, r.n_i = s.n_i, r.n_g = s.n_g, r.n_inv5 = s.n_inv5;
    r.mass = s.mass, r.fluid_mass = s.fluid_mass;
    r.step = time();
    return r;
}

FsCurvature Simulation::Impl::curvature_sums(double kappa_t) {
    finalize();
    if (!fs_on()) bad("FS-56: curvature_sums needs the free-surface model (Options::free_surface)");
    if (!(std::isfinite(kappa_t) && std::fabs(kappa_t) <= 1.0)) bad("FS-56: kappa_t must be finite with |kappa_t| <= 1");
    const turbolbm::sim::FsCurvatureSums s = engine->fs_curvature(static_cast<float>(kappa_t));
    FsCurvature r;
    r.abs_dev = s.abs_dev, r.sum = s.sum, r.count = s.count;
    return r;
}

void Simulation::Impl::fs_prepare_read(const std::string& field) {
    if (field == "curvature" && fs_on() && opt.free_surface->curvature) (void)engine->fs_curvature(0.0f);
}

FieldArray Simulation::Impl::fs_phase_view() {
    const turbolbm::sim::HostArray h = engine->host("celltype");
    const turbolbm::model::BitGroup* g = engine->celltypes().find("phase");
    if (g == nullptr) bad("ARCH-25: unknown field 'phase' (the module free_surface is not part of the model)");
    const std::size_t w = turbolbm::model::elem_bytes(engine->celltypes().elem());
    const std::size_t N = static_cast<std::size_t>(h.shape[0]) * h.shape[1] * h.shape[2];
    FieldArray a;
    a.field = "phase";
    a.element = "u8";
    a.shape = h.shape;
    a.components = 1;
    a.bytes.resize(N);
    for (std::size_t n = 0; n < N; ++n) {
        std::uint32_t word = 0;
        std::memcpy(&word, h.bytes.data() + n * w, w);
        a.bytes[n] = static_cast<std::byte>((word & g->mask()) >> g->offset);
    }
    return a;
}

void Simulation::Impl::fs_refuse_host_write(const std::string& field) const {
    if (!fs_on()) return;
    if (field != "fill_level" && field != "mass" && field != "excess_mass" && field != "phase" && field != "celltype") return;
    bad("FS-4: a host write of '" + field + "' after finalisation is refused: the initialisation S1 to S5 runs once at set-up, and the mass bookkeeping and the cell classes would go stale; "
        "declare the liquid with fill(...) or init('fill_level', ...) before finalisation");
}

void Simulation::fill(const ShapeSpec& s) { impl_->fill(s); }
FsMass Simulation::mass_total() { return impl_->mass_total(); }
FsCurvature Simulation::curvature_sums(double kappa_t) { return impl_->curvature_sums(kappa_t); }

}
