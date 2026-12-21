#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <functional>
#include <limits>
#include <random>
#include <string>
#include <vector>

#include "sim/lagrangian/particle_pass.hpp"

namespace turbolbm::test::m47 {

using turbolbm::sim::lagrangian::CellClass;
using turbolbm::sim::lagrangian::InterpKernel;
using turbolbm::sim::lagrangian::Integrator;

inline constexpr std::array<InterpKernel, 4> kKernels{InterpKernel::phi2, InterpKernel::phi3, InterpKernel::phi4, InterpKernel::phi4p};

inline std::string kernel_name(InterpKernel k) {
    switch (k) {
        case InterpKernel::phi2: return "phi2";
        case InterpKernel::phi3: return "phi3";
        case InterpKernel::phi4: return "phi4";
        default: return "phi4p";
    }
}

inline std::string integrator_name(Integrator i) { return i == Integrator::euler ? "euler" : "ab2"; }

inline double phi_d(InterpKernel k, double r) {
    r = std::fabs(r);
    const double pi = 3.14159265358979323846;
    switch (k) {
        case InterpKernel::phi2: return r <= 1 ? 1 - r : 0.0;
        case InterpKernel::phi3:
            if (r <= 0.5) return (1 + std::sqrt(std::max(0.0, 1 - 3 * r * r))) / 3;
            if (r <= 1.5) return (5 - 3 * r - std::sqrt(std::max(0.0, -2 + 6 * r - 3 * r * r))) / 6;
            return 0.0;
        case InterpKernel::phi4:
            if (r <= 1) return (3 - 2 * r + std::sqrt(std::max(0.0, 1 + 4 * r - 4 * r * r))) / 8;
            if (r <= 2) return (5 - 2 * r - std::sqrt(std::max(0.0, -7 + 12 * r - 4 * r * r))) / 8;
            return 0.0;
        default: return r <= 2 ? 0.25 * (1 + std::cos(pi * r / 2)) : 0.0;
    }
}

struct AxisNodes {
    int count = 0;
    std::array<int, 4> node{};
    std::array<float, 4> wf{};
    std::array<double, 4> wd{};
};

inline AxisNodes axis_nodes(InterpKernel k, int i, float s) {
    AxisNodes a;
    std::array<int, 4> ds{};
    int base = i;
    float r = s;
    if (k == InterpKernel::phi2) {
        a.count = 2;
        ds = {0, 1, 0, 0};
    } else if (k == InterpKernel::phi3) {
        a.count = 3;
        ds = {-1, 0, 1, 0};
        if (s >= 0.5f) {
            base = i + 1;
            r = s - 1.0f;
        }
    } else {
        a.count = 4;
        ds = {-1, 0, 1, 2};
    }
    for (int j = 0; j < a.count; ++j) {
        a.node[j] = base + ds[j];
        a.wf[j] = static_cast<float>(phi_d(k, static_cast<double>(r - static_cast<float>(ds[j]))));
        a.wd[j] = phi_d(k, static_cast<double>(r) - ds[j]);
    }
    return a;
}

struct Domain {
    std::array<int, 3> L{};
    std::array<bool, 3> periodic{};
};

struct CellField {
    Domain dom;
    std::vector<float> u;
    std::vector<CellClass> cls;

    explicit CellField(Domain d) : dom(d), u(3 * cells(d), 0.0f), cls(cells(d), CellClass::fluid) {}
    static std::size_t cells(const Domain& d) { return static_cast<std::size_t>(d.L[0]) * d.L[1] * d.L[2]; }
    std::size_t n() const { return cells(dom); }
    std::size_t at(int x, int y, int z) const { return static_cast<std::size_t>(x) + static_cast<std::size_t>(dom.L[0]) * (y + static_cast<std::size_t>(dom.L[1]) * z); }
    CellClass cls_at(int x, int y, int z) const { return cls[at(x, y, z)]; }
    void set_u(int x, int y, int z, const std::array<float, 3>& v) {
        for (int c = 0; c < 3; ++c) u[c * n() + at(x, y, z)] = v[c];
    }
    std::array<float, 3> u_at(int x, int y, int z) const {
        return {u[at(x, y, z)], u[n() + at(x, y, z)], u[2 * n() + at(x, y, z)]};
    }
    void fill_u(const std::array<float, 3>& v) {
        for (int z = 0; z < dom.L[2]; ++z)
            for (int y = 0; y < dom.L[1]; ++y)
                for (int x = 0; x < dom.L[0]; ++x) set_u(x, y, z, v);
    }
    void fill_u(const std::function<std::array<float, 3>(int, int, int)>& f) {
        for (int z = 0; z < dom.L[2]; ++z)
            for (int y = 0; y < dom.L[1]; ++y)
                for (int x = 0; x < dom.L[0]; ++x) set_u(x, y, z, f(x, y, z));
    }
    void set_class_where(const std::function<bool(int, int, int)>& pred, CellClass c) {
        for (int z = 0; z < dom.L[2]; ++z)
            for (int y = 0; y < dom.L[1]; ++y)
                for (int x = 0; x < dom.L[0]; ++x)
                    if (pred(x, y, z)) cls[at(x, y, z)] = c;
    }
};

struct NodeInfo {
    std::array<int, 3> cell{};
    bool outside = false;
};

inline NodeInfo resolve_node(const Domain& d, const std::array<int, 3>& node) {
    NodeInfo n;
    for (int a = 0; a < 3; ++a) {
        int v = node[a];
        if (d.periodic[a]) {
            v %= d.L[a];
            if (v < 0) v += d.L[a];
        } else if (v < 0 || v >= d.L[a]) {
            n.outside = true;
            v = std::min(std::max(v, 0), d.L[a] - 1);
        }
        n.cell[a] = v;
    }
    return n;
}

struct Rules {
    bool outside_as_zero = false;
    bool pressure_as_node = false;
    bool walls_from_field = false;
    bool fluid_outside_from_field = false;
    bool nearest_ignored = false;
};

struct InterpResult {
    std::array<float, 3> u{};
};

inline InterpResult interp_f(const CellField& f, InterpKernel k, const std::array<int, 3>& idx, const std::array<float, 3>& s, const Rules& rules = {}) {
    const AxisNodes ax[3] = {axis_nodes(k, idx[0], s[0]), axis_nodes(k, idx[1], s[1]), axis_nodes(k, idx[2], s[2])};
    std::array<float, 3> num{0, 0, 0};
    float den = 0.0f;
    for (int jz = 0; jz < ax[2].count; ++jz)
        for (int jy = 0; jy < ax[1].count; ++jy)
            for (int jx = 0; jx < ax[0].count; ++jx) {
                const float w = (ax[0].wf[jx] * ax[1].wf[jy]) * ax[2].wf[jz];
                const NodeInfo ni = resolve_node(f.dom, {ax[0].node[jx], ax[1].node[jy], ax[2].node[jz]});
                const CellClass c = f.cls_at(ni.cell[0], ni.cell[1], ni.cell[2]);
                if (c == CellClass::pressure && !rules.pressure_as_node) continue;
                std::array<float, 3> u{0, 0, 0};
                if (c == CellClass::wall) {
                    if (rules.walls_from_field) u = f.u_at(ni.cell[0], ni.cell[1], ni.cell[2]);
                } else if (ni.outside && rules.outside_as_zero) {
                } else if (ni.outside && c == CellClass::fluid && !rules.fluid_outside_from_field) {
                } else {
                    u = f.u_at(ni.cell[0], ni.cell[1], ni.cell[2]);
                }
                for (int a = 0; a < 3; ++a) num[a] = num[a] + w * u[a];
                den = den + w;
            }
    InterpResult r;
    for (int a = 0; a < 3; ++a) r.u[a] = num[a] / den;
    return r;
}

inline std::array<double, 3> interp_d(const CellField& f, InterpKernel k, const std::array<int, 3>& idx, const std::array<float, 3>& s) {
    const AxisNodes ax[3] = {axis_nodes(k, idx[0], s[0]), axis_nodes(k, idx[1], s[1]), axis_nodes(k, idx[2], s[2])};
    std::array<double, 3> num{0, 0, 0};
    double den = 0.0;
    for (int jz = 0; jz < ax[2].count; ++jz)
        for (int jy = 0; jy < ax[1].count; ++jy)
            for (int jx = 0; jx < ax[0].count; ++jx) {
                const double w = (ax[0].wd[jx] * ax[1].wd[jy]) * ax[2].wd[jz];
                const NodeInfo ni = resolve_node(f.dom, {ax[0].node[jx], ax[1].node[jy], ax[2].node[jz]});
                const CellClass c = f.cls_at(ni.cell[0], ni.cell[1], ni.cell[2]);
                if (c == CellClass::pressure) continue;
                std::array<float, 3> u{0, 0, 0};
                if (c != CellClass::wall && !(ni.outside && c == CellClass::fluid)) u = f.u_at(ni.cell[0], ni.cell[1], ni.cell[2]);
                for (int a = 0; a < 3; ++a) num[a] += w * static_cast<double>(u[a]);
                den += w;
            }
    return {num[0] / den, num[1] / den, num[2] / den};
}

inline double lost_share_d(const CellField& f, InterpKernel k, const std::array<int, 3>& idx, const std::array<float, 3>& s) {
    const AxisNodes ax[3] = {axis_nodes(k, idx[0], s[0]), axis_nodes(k, idx[1], s[1]), axis_nodes(k, idx[2], s[2])};
    double lost = 0.0;
    for (int jz = 0; jz < ax[2].count; ++jz)
        for (int jy = 0; jy < ax[1].count; ++jy)
            for (int jx = 0; jx < ax[0].count; ++jx) {
                const double w = (ax[0].wd[jx] * ax[1].wd[jy]) * ax[2].wd[jz];
                const NodeInfo ni = resolve_node(f.dom, {ax[0].node[jx], ax[1].node[jy], ax[2].node[jz]});
                if (ni.outside || f.cls_at(ni.cell[0], ni.cell[1], ni.cell[2]) != CellClass::fluid) lost += w;
            }
    return lost;
}

struct Scatter {
    std::array<int, 3> cell;
    double w;
};
inline std::vector<Scatter> scatter_nodes(const CellField& f, InterpKernel k, const std::array<int, 3>& idx, const std::array<float, 3>& s) {
    const AxisNodes ax[3] = {axis_nodes(k, idx[0], s[0]), axis_nodes(k, idx[1], s[1]), axis_nodes(k, idx[2], s[2])};
    std::vector<Scatter> out;
    for (int jz = 0; jz < ax[2].count; ++jz)
        for (int jy = 0; jy < ax[1].count; ++jy)
            for (int jx = 0; jx < ax[0].count; ++jx) {
                const double w = (ax[0].wd[jx] * ax[1].wd[jy]) * ax[2].wd[jz];
                const NodeInfo ni = resolve_node(f.dom, {ax[0].node[jx], ax[1].node[jy], ax[2].node[jz]});
                if (!ni.outside && f.cls_at(ni.cell[0], ni.cell[1], ni.cell[2]) == CellClass::fluid) out.push_back({ni.cell, w});
            }
    return out;
}

inline void carry(int& i, float& s, float d) {
    const float s1 = s + d;
    const int k = static_cast<int>(std::floor(s1));
    i += k;
    float s2 = s1 - static_cast<float>(k);
    if (s2 == 1.0f) {
        s2 = 0.0f;
        i += 1;
    }
    s = s2;
}

enum class Reason { none, face, outlet, wall };

struct Tracer {
    std::array<int, 3> i{};
    std::array<float, 3> s{};
    std::array<float, 3> vprev{0, 0, 0};
    bool valid = false;
    bool active = true;
    bool first = true;
    Reason why = Reason::none;
    std::array<float, 3> last_v{0, 0, 0}, last_d{0, 0, 0};
};

inline Tracer make_tracer(const std::array<double, 3>& xi) {
    Tracer t;
    for (int a = 0; a < 3; ++a) {
        t.i[a] = static_cast<int>(std::floor(xi[a]));
        t.s[a] = static_cast<float>(xi[a] - t.i[a]);
    }
    return t;
}

inline double xi_of(const Tracer& t, int a) { return static_cast<double>(t.i[a]) + static_cast<double>(t.s[a]); }

inline Reason deactivation_reason(const CellField& f, const Tracer& t, const Rules& rules = {}) {
    const Domain& d = f.dom;
    for (int a = 0; a < 3; ++a) {
        if (d.periodic[a]) continue;
        const int L = d.L[a];
        if (t.i[a] < -1 || (t.i[a] == -1 && t.s[a] < 0.5f) || (t.i[a] == L - 1 && t.s[a] >= 0.5f) || t.i[a] >= L) return Reason::face;
    }
    auto clamp = [&](const std::array<int, 3>& v) {
        std::array<int, 3> c{};
        for (int a = 0; a < 3; ++a) c[a] = d.periodic[a] ? ((v[a] % d.L[a]) + d.L[a]) % d.L[a] : std::min(std::max(v[a], 0), d.L[a] - 1);
        return c;
    };
    const std::array<int, 3> ic = clamp(t.i);
    if (f.cls_at(ic[0], ic[1], ic[2]) == CellClass::pressure) return Reason::outlet;
    std::array<int, 3> nearest{};
    for (int a = 0; a < 3; ++a) nearest[a] = t.i[a] + (t.s[a] < 0.5f ? 0 : 1);
    const std::array<int, 3> nc = clamp(nearest);
    if (!rules.nearest_ignored && f.cls_at(nc[0], nc[1], nc[2]) == CellClass::wall) return Reason::wall;
    return Reason::none;
}

inline bool host_pass(const CellField& f, InterpKernel k, Integrator integ, Tracer& t, const Rules& rules = {}) {
    if (!t.active) return false;
    if (t.first) {
        t.first = false;
        t.why = deactivation_reason(f, t, rules);
        if (t.why != Reason::none) {
            t.active = false;
            t.last_d = {0, 0, 0};
            return false;
        }
    }
    const std::array<float, 3> v = interp_f(f, k, t.i, t.s, rules).u;
    std::array<float, 3> d = v;
    if (integ == Integrator::adams_bashforth && t.valid)
        for (int a = 0; a < 3; ++a) d[a] = 1.5f * v[a] - 0.5f * t.vprev[a];
    t.vprev = v;
    t.valid = true;
    t.last_v = v;
    t.last_d = d;
    for (int a = 0; a < 3; ++a) {
        carry(t.i[a], t.s[a], d[a]);
        if (f.dom.periodic[a]) {
            t.i[a] %= f.dom.L[a];
            if (t.i[a] < 0) t.i[a] += f.dom.L[a];
        }
    }
    t.why = deactivation_reason(f, t, rules);
    if (t.why != Reason::none) t.active = false;
    return t.active;
}

inline int host_run_until_lost(const CellField& f, InterpKernel k, Integrator integ, Tracer& t, int max_steps, const Rules& rules = {}) {
    for (int n = 1; n <= max_steps; ++n) {
        host_pass(f, k, integ, t, rules);
        if (!t.active) return n;
    }
    return -1;
}

inline CellField p2a_field() {
    CellField f(Domain{{16, 16, 12}, {true, true, false}});
    f.fill_u({0.02f, 0.0f, -0.01f});
    f.set_class_where([](int, int, int z) { return z == 0 || z == 11; }, CellClass::wall);
    for (int z : {0, 11})
        for (int y = 0; y < 16; ++y)
            for (int x = 0; x < 16; ++x) f.set_u(x, y, z, {7.0f, 7.0f, 7.0f});
    return f;
}
inline CellField p2b_field() {
    CellField f(Domain{{16, 16, 12}, {true, true, false}});
    f.set_class_where([](int, int, int z) { return z == 0 || z == 11; }, CellClass::wall);
    return f;
}
inline CellField p2c_field() {
    CellField f(Domain{{16, 16, 12}, {false, true, true}});
    f.fill_u({0.02f, 0.0f, 0.0f});
    f.set_class_where([](int x, int, int) { return x == 0 || x == 15; }, CellClass::equilibrium);
    return f;
}
inline CellField p2d_field() {
    CellField f(Domain{{16, 16, 12}, {false, true, true}});
    f.fill_u({0.02f, 0.0f, 0.0f});
    f.set_class_where([](int x, int, int) { return x == 0; }, CellClass::equilibrium);
    f.set_class_where([](int x, int, int) { return x == 15; }, CellClass::pressure);
    const float nan = std::numeric_limits<float>::quiet_NaN();
    for (int z = 0; z < 12; ++z)
        for (int y = 0; y < 16; ++y) f.set_u(15, y, z, {nan, nan, nan});
    return f;
}

inline int p2a_time(InterpKernel k) { return k == InterpKernel::phi2 ? 609 : k == InterpKernel::phi3 ? 618 : k == InterpKernel::phi4 ? 632 : 631; }
inline constexpr int kP2cTime = 161, kP2dTime = 136;
inline double p2b_share(InterpKernel k) { return k == InterpKernel::phi2 ? 0.2000000 : k == InterpKernel::phi3 ? 0.2769861 : k == InterpKernel::phi4 ? 0.3500000 : 0.3394901; }

inline const std::array<double, 3> kP2aStart{8.3, 8.6, 6.4}, kP2bStart{8.3, 8.6, 0.8}, kP2cdStart{12.3, 8.6, 6.4};

struct Rotation {
    int n_rev = 2000;
    double cx = 24.37, cy = 23.81, R0 = 10.0, theta0 = 0.3, z0 = 8.25;
    double omega() const { return 2.0 * 3.14159265358979323846 / n_rev; }
    CellField field() const {
        CellField f(Domain{{48, 48, 16}, {false, false, false}});
        const double om = omega();
        f.fill_u([&](int x, int y, int) { return std::array<float, 3>{static_cast<float>(-om * (y - cy)), static_cast<float>(om * (x - cx)), 0.0f}; });
        return f;
    }
    std::array<double, 3> start() const { return {cx + R0 * std::cos(theta0), cy + R0 * std::sin(theta0), z0}; }
    std::array<double, 3> exact_at(int step) const {
        const double a = theta0 + omega() * step;
        return {cx + R0 * std::cos(a), cy + R0 * std::sin(a), z0};
    }
};

inline double dist3(const std::array<double, 3>& a, const std::array<double, 3>& b) {
    return std::sqrt((a[0] - b[0]) * (a[0] - b[0]) + (a[1] - b[1]) * (a[1] - b[1]) + (a[2] - b[2]) * (a[2] - b[2]));
}

inline std::filesystem::path out_dir(const std::string& name) {
    const std::filesystem::path d = std::filesystem::path("test-output") / name;
    std::filesystem::create_directories(d);
    return d;
}

inline bool contains(const std::string& hay, const std::string& needle) { return hay.find(needle) != std::string::npos; }

inline bool bits_equal(float a, float b) {
    std::uint32_t x, y;
    std::memcpy(&x, &a, 4);
    std::memcpy(&y, &b, 4);
    return x == y;
}

}
