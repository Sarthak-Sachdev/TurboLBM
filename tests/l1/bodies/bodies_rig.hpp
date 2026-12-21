#pragma once

#include <doctest/doctest.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <memory>
#include <span>
#include <string>
#include <utility>
#include <vector>

#include "backend/backend.hpp"
#include "base/kernel_types.hpp"
#include "blocks/blocks_rig.hpp"
#include "l1_device.hpp"
#include "model/lattice/lattice.hpp"
#include "model/model.hpp"
#include "reference/pair_rig.hpp"
#include "sim/core/blocks.hpp"
#include "sim/core/driver.hpp"
#include "sim/scheduler/params.hpp"
#include "sim_core/sim_rig.hpp"

namespace turbolbm_m311a {

namespace be = turbolbm::backend;
namespace md = turbolbm::model;
namespace sm = turbolbm::sim;
namespace m24 = turbolbm_m24;

using U3 = std::array<std::uint32_t, 3>;
using F3 = std::array<float, 3>;

constexpr std::uint32_t kBody = 1;
constexpr double kPi = 3.14159265358979323846;

inline md::ModelConfig body_config(const char* lattice, const U3& global, const char* streaming = "streaming.inplace", md::WallMode mode = md::WallMode::one_step) {
    turbolbm_m13b::Row row{turbolbm_m13b::LatSpec{lattice, global}, turbolbm_m13b::Coll::srt, md::Elem::f32, mode};
    row.moving = true;
    md::ModelConfig cfg = turbolbm_m13b::config_of(row, streaming);
    cfg.modules.push_back("body.moving");
    const bool d3 = turbolbm::lattice(lattice).dim == 3;
    cfg.params["body_force"] = md::ParamValue{{3e-6, -2e-6, d3 ? 1e-6 : 0.0}, false};
    return cfg;
}

inline void set_vec3(md::ModelConfig& cfg, const char* name, const std::array<double, 3>& v) { cfg.params[name] = md::ParamValue{{v[0], v[1], v[2]}, false}; }

inline std::vector<std::byte> u32_bytes(const std::vector<std::uint32_t>& v) {
    std::vector<std::byte> b(v.size() * sizeof(std::uint32_t));
    if (!v.empty()) std::memcpy(b.data(), v.data(), b.size());
    return b;
}

struct Codes {
    std::uint32_t fluid = 0, moving = 0;
    std::size_t width = 4;
};
inline Codes codes_of(const md::ModelRegistry& reg) {
    const md::BitGroup* kind = reg.celltypes.find("kind");
    REQUIRE(kind != nullptr);
    return Codes{kind->code("fluid"), kind->code("moving_wall"), md::elem_bytes(reg.celltypes.elem())};
}
inline std::vector<std::byte> celltype_bytes(const Codes& c, const std::vector<std::uint8_t>& mask) {
    std::vector<std::byte> out(mask.size() * c.width);
    for (std::size_t n = 0; n < mask.size(); ++n) {
        const std::uint32_t w = mask[n] != 0 ? c.moving : c.fluid;
        std::memcpy(&out[n * c.width], &w, c.width);
    }
    return out;
}

inline std::array<std::int64_t, 3> coords_of(const m24::Case& c, std::size_t n) {
    return {static_cast<std::int64_t>(n % c.global[0]), static_cast<std::int64_t>((n / c.global[0]) % c.global[1]), static_cast<std::int64_t>(n / (static_cast<std::size_t>(c.global[0]) * c.global[1]))};
}

inline std::size_t neighbour_of(const m24::Case& c, const turbolbm::Lattice& lat, std::size_t n, int k) {
    const std::array<std::int64_t, 3> p = coords_of(c, n);
    std::int64_t q[3];
    for (std::size_t a = 0; a < 3; ++a) {
        const std::int64_t g = static_cast<std::int64_t>(c.global[a]);
        q[a] = ((p[a] + lat.c[static_cast<std::size_t>(k)][a]) % g + g) % g;
    }
    return c.index(static_cast<std::uint32_t>(q[0]), static_cast<std::uint32_t>(q[1]), static_cast<std::uint32_t>(q[2]));
}

inline std::vector<std::uint8_t> ball_mask(const m24::Case& c, double xc, double yc, double zc, double r) {
    std::vector<std::uint8_t> m(c.cells(), 0);
    for (std::size_t n = 0; n < m.size(); ++n) {
        const std::array<std::int64_t, 3> p = coords_of(c, n);
        const double dx = static_cast<double>(p[0]) - xc, dy = static_cast<double>(p[1]) - yc, dz = static_cast<double>(p[2]) - zc;
        m[n] = dx * dx + dy * dy + dz * dz <= r * r ? 1 : 0;
    }
    return m;
}

inline std::vector<std::uint64_t> body_cell_list(const m24::Case& c, const std::vector<std::uint8_t>& mask) {
    const turbolbm::Lattice& lat = turbolbm::lattice(c.lattice);
    std::vector<std::uint64_t> list;
    for (std::size_t n = 0; n < mask.size(); ++n) {
        if (mask[n] == 0) continue;
        for (int k = 1; k < lat.q; ++k)
            if (mask[neighbour_of(c, lat, n, k)] == 0) {
                list.push_back(n);
                break;
            }
    }
    return list;
}
inline std::vector<std::byte> id_payload(std::size_t cells) { return u32_bytes(std::vector<std::uint32_t>(cells, kBody)); }

struct Conversion {
    std::vector<std::uint64_t> cells;
    std::vector<std::uint32_t> words;
    std::vector<std::size_t> unc;
    std::vector<std::vector<std::uint64_t>> q;
    std::size_t covered = 0, empty_q = 0;
};

inline Conversion convert(const m24::Case& c, const Codes& codes, const std::vector<std::uint8_t>& old_m, const std::vector<std::uint8_t>& new_m) {
    const turbolbm::Lattice& lat = turbolbm::lattice(c.lattice);
    Conversion cv;
    for (std::size_t n = 0; n < old_m.size(); ++n) {
        if (old_m[n] == new_m[n]) continue;
        cv.cells.push_back(n);
        cv.words.push_back(new_m[n] != 0 ? codes.moving : codes.fluid);
        if (new_m[n] != 0) {
            ++cv.covered;
            continue;
        }
        cv.unc.push_back(cv.cells.size() - 1);
        std::vector<std::uint64_t> qn;
        for (int k = 1; k < lat.q; ++k) {
            const std::size_t m = neighbour_of(c, lat, n, k);
            if (old_m[m] == 0 && new_m[m] == 0) qn.push_back(m);
        }
        if (qn.empty()) ++cv.empty_q;
        cv.q.push_back(std::move(qn));
    }
    return cv;
}

inline std::vector<std::uint64_t> density_cells(const Conversion& cv) {
    std::vector<std::uint64_t> need;
    for (const auto& qn : cv.q) need.insert(need.end(), qn.begin(), qn.end());
    std::sort(need.begin(), need.end());
    need.erase(std::unique(need.begin(), need.end()), need.end());
    return need;
}

inline std::vector<float> mean_densities(const Conversion& cv, const std::vector<std::uint64_t>& need, const std::vector<float>& rho) {
    REQUIRE(need.size() == rho.size());
    std::vector<float> rho_a(cv.cells.size(), 0.0f);
    for (std::size_t j = 0; j < cv.unc.size(); ++j) {
        const std::vector<std::uint64_t>& qn = cv.q[j];
        if (qn.empty()) {
            rho_a[cv.unc[j]] = 1.0f;
            continue;
        }
        float s = 0.0f;
        for (const std::uint64_t n : qn) {
            const auto at = std::lower_bound(need.begin(), need.end(), n);
            REQUIRE(at != need.end());
            REQUIRE(*at == n);
            s += rho[static_cast<std::size_t>(at - need.begin())];
        }
        rho_a[cv.unc[j]] = s / static_cast<float>(qn.size());
    }
    return rho_a;
}

inline void move_single(sm::Driver& d, const Conversion& cv) {
    const std::vector<std::uint64_t> need = density_cells(cv);
    const std::vector<float> rho = need.empty() ? std::vector<float>{} : d.body_densities("f", need);
    const std::vector<float> rho_a = mean_densities(cv, need, rho);
    d.move_body(kBody, cv.cells, cv.words, rho_a);
}
inline void move_group(sm::BlockGroup& g, const Conversion& cv) { g.move_body(kBody, cv.cells, cv.words); }

class Cylinder {
public:
    static constexpr std::uint64_t kSteps = 300;
    static constexpr double kRadius = 5.0, kThreshold = 0.25;
    static constexpr double kOmegaZ = 0.003;

    Cylinder() {
        c_.lattice = "d2q9";
        c_.global = {48, 32, 1};
        c_.periodic = {true, true, true};
    }
    const m24::Case& grid() const { return c_; }
    static double X(double t) { return 24.0 + 8.0 * std::sin(2.0 * kPi * t / 400.0); }
    static double Y(double t) { return 16.0 + 2.5 * std::sin(2.0 * kPi * t / 250.0 + 0.5); }
    static double Ux(double t) { return 8.0 * (2.0 * kPi / 400.0) * std::cos(2.0 * kPi * t / 400.0); }
    static double Uy(double t) { return 2.5 * (2.0 * kPi / 250.0) * std::cos(2.0 * kPi * t / 250.0 + 0.5); }

    std::vector<std::uint8_t> mask_at(double t) const { return ball_mask(c_, X(t), Y(t), 0.0, kRadius); }

    static sm::ParamTable table_U() { return table([](double t) { return std::vector<double>{Ux(t), Uy(t), 0.0}; }); }
    static sm::ParamTable table_R() { return table([](double t) { return std::vector<double>{X(t), Y(t), 0.0}; }); }

    md::ModelConfig config(const char* streaming) const {
        md::ModelConfig cfg = body_config("d2q9", c_.global, streaming);
        set_vec3(cfg, "body1_Omega", {0.0, 0.0, kOmegaZ});
        return cfg;
    }
    template <class Write>
    void load(const Codes& codes, Write&& write) const {
        const std::vector<std::uint8_t> m = mask_at(0.0);
        write("celltype", celltype_bytes(codes, m));
        write("rho", turbolbm_m09b::bytes_of(std::vector<float>(c_.cells(), 1.0f)));
        write("u", turbolbm_m09b::bytes_of(std::vector<float>(static_cast<std::size_t>(c_.dim()) * c_.cells(), 0.0f)));
    }

    bool update(std::uint64_t t, Conversion& cv, const Codes& codes) {
        if (!started_) {
            mask_ = mask_at(0.0);
            vx_ = X(0.0);
            vy_ = Y(0.0);
            started_ = true;
        }
        const double tt = static_cast<double>(t);
        if (std::max(std::fabs(X(tt) - vx_), std::fabs(Y(tt) - vy_)) <= kThreshold) return false;
        const std::vector<std::uint8_t> next = mask_at(tt);
        vx_ = X(tt);
        vy_ = Y(tt);
        cv = convert(c_, codes, mask_, next);
        mask_ = next;
        ++revoxelisations;
        covered += cv.covered;
        uncovered += cv.unc.size();
        return !cv.cells.empty();
    }
    std::size_t revoxelisations = 0, covered = 0, uncovered = 0;

private:
    template <class Fn>
    static sm::ParamTable table(Fn fn) {
        sm::ParamTable t;
        for (std::uint64_t s = 0; s <= kSteps; ++s) {
            t.times.push_back(static_cast<double>(s));
            t.values.push_back(fn(static_cast<double>(s)));
        }
        return t;
    }
    m24::Case c_;
    std::vector<std::uint8_t> mask_;
    double vx_ = 0.0, vy_ = 0.0;
    bool started_ = false;
};

inline std::array<float, 3> wall_velocity(bool two_d, const F3& U, const F3& Om, const F3& R, std::int64_t xi, std::int64_t yi, std::int64_t zi) {
    const float x = static_cast<float>(xi), y = static_cast<float>(yi), z = static_cast<float>(zi);
    if (two_d) return {U[0] - Om[2] * (y - R[1]), U[1] + Om[2] * (x - R[0]), 0.0f};
    const float dx = x - R[0], dy = y - R[1], dz = z - R[2];
    const float cx = Om[1] * dz - Om[2] * dy, cy = Om[2] * dx - Om[0] * dz, cz = Om[0] * dy - Om[1] * dx;
    return {U[0] + cx, U[1] + cy, U[2] + cz};
}

inline F3 f32_of(const std::vector<double>& v) { return {static_cast<float>(v[0]), static_cast<float>(v[1]), static_cast<float>(v[2])}; }

class FeqKernel {
public:
    FeqKernel(const sm::BuiltModel& built, int q) : q_(q) {
        be::Device& dev = be::test_device();
        const std::string text = built.source.text + "\n__kernel void t311_feq(__global const float* t_inp, __global float* t_out, const uint t_n) {\n"
                                                      "    const uint t_g = (uint)get_global_id(0);\n"
                                                      "    if (t_g >= t_n) return;\n"
                                                      "    float t_u[3];\n"
                                                      "    t_u[0] = t_inp[4 * t_g + 1]; t_u[1] = t_inp[4 * t_g + 2]; t_u[2] = t_inp[4 * t_g + 3];\n"
                                                      "    float t_feq[" + std::to_string(q) + "];\n"
                                                      "    f_feq_from_moments(t_inp[4 * t_g], t_u, t_feq);\n"
                                                      "    for (int t_k = 0; t_k < " + std::to_string(q) + "; ++t_k) t_out[t_g * " + std::to_string(q) + " + (uint)t_k] = t_feq[t_k];\n"
                                                      "}\n";
        be::KernelSignature sig;
        sig.name = "t311_feq";
        sig.args = {{"t_inp", turbolbm::ArgType::buffer_const}, {"t_out", turbolbm::ArgType::buffer}, {"t_n", turbolbm::ArgType::u32}};
        be::BuildOptions opt;
        opt.deterministic = built.config.deterministic;
        opt.f16s_variant = built.config.f16s == md::F16sVariant::hardware ? "hardware" : "software";
        program_ = dev.build(text, std::span<const be::KernelSignature>(&sig, 1), opt, nullptr);
    }
    std::vector<float> operator()(const std::vector<float>& in) {
        be::Device& dev = be::test_device();
        const std::size_t n = in.size() / 4;
        std::vector<float> out(n * static_cast<std::size_t>(q_), 0.0f);
        if (n == 0) return out;
        std::unique_ptr<be::Buffer> bi = dev.allocate(be::BufferDesc{in.size() * sizeof(float), false, false});
        std::unique_ptr<be::Buffer> bo = dev.allocate(be::BufferDesc{out.size() * sizeof(float), false, false});
        std::unique_ptr<be::Queue> qu = dev.queue();
        qu->write(*bi, 0, in.size() * sizeof(float), in.data());
        be::Kernel& k = program_->kernel("t311_feq");
        k.set("t_inp", *bi);
        k.set("t_out", *bo);
        k.set("t_n", static_cast<std::uint32_t>(n));
        be::Launch l;
        l.dims = 1;
        l.global = {n, 1, 1};
        l.local = {1, 1, 1};
        const be::Event ev = qu->launch(k, l);
        (void)ev;
        qu->read(*bo, 0, out.size() * sizeof(float), out.data()).wait();
        qu->finish();
        return out;
    }

private:
    int q_;
    std::unique_ptr<be::Program> program_;
};

struct GroupDiff {
    std::size_t in = 0, out = 0, raw = 0, celltype = 0, u = 0;
    std::size_t total() const { return in + out + raw + celltype + u; }
};
inline GroupDiff diff_group(m24::Single& s, sm::BlockGroup& g) {
    const m24::Views a = m24::views_of(s), b = m24::views_of(g, true);
    GroupDiff d;
    d.in = m24::count_diff(a.in, b.in);
    d.out = m24::count_diff(a.out, b.out);
    d.raw = m24::count_diff(a.raw, b.raw);
    d.celltype = m24::count_diff(s.drv.read_field("celltype"), g.read_field("celltype"));
    d.u = m24::count_diff(s.drv.read_field("u"), g.read_field("u"));
    return d;
}

inline std::unique_ptr<sm::BlockGroup> make_body_group(const Cylinder& cyl, const md::ModelConfig& cfg, const std::array<std::vector<std::uint32_t>, 3>& cuts, sm::GeometryFault fault = sm::GeometryFault::none) {
    m24::Case c = cyl.grid();
    c.cuts = cuts;
    be::Device* dev = &be::test_device();
    sm::BlockGroupConfig bc;
    bc.model = cfg;
    bc.partition = c.partition(1, {});
    bc.driver.geometry_fault = fault;
    return std::make_unique<sm::BlockGroup>(std::span<be::Device* const>(&dev, 1), turbolbm_m13b::modules(), bc);
}

}
