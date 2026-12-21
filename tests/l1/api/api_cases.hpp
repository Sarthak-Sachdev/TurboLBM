#pragma once

#include "api_rig.hpp"

namespace turbolbm_api {

inline ol::FaceCondition fc_wall() {
    ol::FaceCondition c;
    c.kind = "Wall";
    return c;
}
inline ol::FaceCondition fc_periodic() {
    ol::FaceCondition c;
    c.kind = "Periodic";
    return c;
}
inline ol::FaceCondition fc_vel(const char* kind, std::array<double, 3> v) {
    ol::FaceCondition c;
    c.kind = kind;
    c.velocity = v;
    return c;
}
inline ol::FaceCondition fc_pressure(double density) {
    ol::FaceCondition c;
    c.kind = "PressureOutlet";
    c.density = density;
    return c;
}

inline ol::ShapeSpec shape_of(const char* type, std::map<std::string, std::vector<double>> args) {
    ol::ShapeSpec s;
    s.type = type;
    s.args = std::move(args);
    return s;
}
inline ol::ShapeSpec sphere(std::array<double, 3> c, double r, bool si = false) {
    ol::ShapeSpec s = shape_of("Sphere", {{"center", {c[0], c[1], c[2]}}, {"radius", {r}}});
    s.si = si;
    return s;
}
inline ol::ShapeSpec box(std::array<double, 3> lo, std::array<double, 3> hi) { return shape_of("Box", {{"lo", {lo[0], lo[1], lo[2]}}, {"hi", {hi[0], hi[1], hi[2]}}}); }

inline constexpr std::array<std::uint32_t, 3> kCase1{16, 12, 10};
inline constexpr double kCase1Nu = 0.1;
inline constexpr std::array<double, 3> kCase1Force{2e-5, 0.0, 0.0};
inline constexpr std::array<double, 3> kCase1Inlet{0.02, 0.0, 0.0};
inline constexpr std::array<double, 3> kCase1Lid{0.05, 0.0, 0.0};
inline constexpr std::array<double, 3> kCase1Centre{6.0, 6.0, 5.0};
inline constexpr double kCase1Radius = 2.5;

inline ol::Body declare_case1(ol::Simulation& sim, std::uint64_t every = 0, std::uint32_t flush = 1000, std::uint64_t start = 0, const char* diag_name = "drag") {
    sim.add_body_force(kCase1Force);
    sim.boundary("y-", fc_wall());
    sim.boundary("y+", fc_wall());
    sim.boundary("z-", fc_wall());
    const ol::Body b = sim.geometry_add(sphere(kCase1Centre, kCase1Radius), "wall", {}, true);
    sim.boundary("x-", fc_vel("VelocityInlet", kCase1Inlet));
    sim.boundary("z+", fc_vel("MovingWall", kCase1Lid));
    sim.boundary("x+", fc_pressure(1.0));
    if (every > 0) sim.diagnostic_force(diag_name, b, every, flush, start);
    return b;
}

struct HandFace {
    int axis;
    bool high;
    int rank;
    std::array<double, 3> velocity;
    double density;
};
inline HandSpec hand_case1() {
    const std::array<std::uint32_t, 3> S = kCase1;
    HandSpec h(S, 3);
    ModuleFlags mf;
    mf.body_force = mf.moving = mf.pressure = mf.force_body = true;
    h.modules = module_list(mf);
    h.omega = omega_of(kCase1Nu);
    h.body_force = kCase1Force;
    const std::vector<HandFace> faces = {
        {1, false, 3, {0, 0, 0}, 1.0}, {1, true, 3, {0, 0, 0}, 1.0}, {2, false, 3, {0, 0, 0}, 1.0},
        {0, false, 2, kCase1Inlet, 1.0}, {2, true, 2, kCase1Lid, 1.0}, {0, true, 1, {0, 0, 0}, 1.0}};
    const std::uint64_t N = cells_of(S);
    for (std::uint32_t k = 0; k < S[2]; ++k)
        for (std::uint32_t j = 0; j < S[1]; ++j)
            for (std::uint32_t i = 0; i < S[0]; ++i) {
                const std::size_t n = lin(S, i, j, k);
                const double dx = i - kCase1Centre[0], dy = j - kCase1Centre[1], dz = k - kCase1Centre[2];
                if (dx * dx + dy * dy + dz * dz <= 6.0) {
                    h.kind[n] = wall;
                    h.user[n] = 1;
                }
                const std::uint32_t c[3] = {i, j, k};
                int best = -1;
                for (std::size_t f = 0; f < faces.size(); ++f) {
                    const HandFace& hf = faces[f];
                    const bool on = hf.high ? c[hf.axis] == S[hf.axis] - 1 : c[hf.axis] == 0;
                    if (!on) continue;
                    if (best < 0 || faces[static_cast<std::size_t>(best)].rank <= hf.rank) best = static_cast<int>(f);
                }
                if (best < 0) continue;
                const HandFace& hf = faces[static_cast<std::size_t>(best)];
                if (hf.rank == 3) h.kind[n] = wall;
                else if (hf.rank == 2) {
                    h.kind[n] = moving;
                    for (int a = 0; a < 3; ++a) h.u[static_cast<std::size_t>(a) * N + n] = static_cast<float>(hf.velocity[static_cast<std::size_t>(a)]);
                } else {
                    h.kind[n] = pressure;
                    h.rho[n] = static_cast<float>(hf.density);
                }
            }
    return h;
}

}
