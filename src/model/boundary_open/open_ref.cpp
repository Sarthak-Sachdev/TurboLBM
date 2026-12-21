#include "model/boundary_open/open_ref.hpp"

#include <cmath>
#include <string>

#include "base/error.hpp"

namespace turbolbm::model::open_bc {

namespace {

constexpr double kCs2 = 1.0 / 3.0;
constexpr double kInflowScale = 0.01;

[[noreturn]] void refuse(const std::string& what) { throw turbolbm::Error(turbolbm::ErrorKind::Configuration, "OPEN-5: " + what); }

constexpr int tidx(int a, int b) {
    if (a == b) return a;
    const int lo = a < b ? a : b, hi = a < b ? b : a;
    return lo == 0 ? (hi == 1 ? 3 : 4) : 5;
}

double checked_k1(const FaceParams& p, double default_length) {
    if (!(std::isfinite(p.sigma) && p.sigma >= 0.0)) refuse("sigma = " + std::to_string(p.sigma) + " must be finite and not negative");
    if (!(std::isfinite(p.mach) && p.mach >= 0.0 && p.mach < 1.0)) refuse("mach = " + std::to_string(p.mach) + " must lie in [0, 1)");
    if (!(std::isfinite(p.density) && p.density > 0.0)) refuse("density = " + std::to_string(p.density) + " must be finite and positive");
    if (p.length && !(std::isfinite(*p.length) && *p.length > 0.0)) refuse("length = " + std::to_string(*p.length) + " must be finite and positive");
    const double length = p.length ? *p.length : default_length;
    if (!(std::isfinite(length) && length > 0.0)) refuse("the length " + std::to_string(length) + " (the box extent along the face normal when none is given) must be finite and positive");
    if (p.tangential_rate && !(std::isfinite(*p.tangential_rate) && *p.tangential_rate >= 0.0 && *p.tangential_rate <= 1.0))
        refuse("tangential_rate = " + std::to_string(*p.tangential_rate) + " must lie in [0, 1]");
    const double k = p.sigma * (1.0 - p.mach * p.mach) * std::sqrt(kCs2) / length;
    if (k > 1.0) refuse("K1 = sigma (1 - mach^2) c_s / length = " + std::to_string(k) + " exceeds 1 (sigma " + std::to_string(p.sigma) + ", length " + std::to_string(length) + ")");
    return k;
}

}

Frame frame(Face f) {
    switch (f) {
        case Face::xm: return {0, -1, 1, 2};
        case Face::xp: return {0, 1, 1, 2};
        case Face::ym: return {1, -1, 0, 2};
        case Face::yp: return {1, 1, 0, 2};
        case Face::zm: return {2, -1, 0, 1};
        case Face::zp: break;
    }
    return {2, 1, 0, 1};
}

double k1(const FaceParams& p, double default_length) { return checked_k1(p, default_length); }

double kt(const FaceParams& p, double default_length) {
    const double k = checked_k1(p, default_length);
    return p.tangential_rate ? *p.tangential_rate : k;
}

double dn(double a0, double a1, double a2) { return 1.5 * a0 - 2.0 * a1 + 0.5 * a2; }

State target(Face f, double k1_, double kt_, double rho_inf, const State& s0, const State& s1, const State& s2) {
    const Frame fr = frame(f);
    const double cs = std::sqrt(kCs2);
    const double sgn = static_cast<double>(fr.sign);
    const double r0 = s0.rho, r1 = s1.rho, r2 = s2.rho;
    const double n0 = sgn * s0.u[fr.axis], n1 = sgn * s1.u[fr.axis], n2 = sgn * s2.u[fr.axis];
    const double l5 = (n0 + cs) * (kCs2 * dn(r0, r1, r2) + r0 * cs * dn(n0, n1, n2));
    const double un_in = std::fmin(0.0, n0);
    const double w_in = std::fmin(1.0, -un_in / kInflowScale);
    const double ut2 = s0.u[fr.t1] * s0.u[fr.t1] + s0.u[fr.t2] * s0.u[fr.t2];
    const double ke_in = 0.5 * r0 * (un_in * un_in + w_in * ut2);
    const double l1 = k1_ * kCs2 * (r0 - rho_inf) + k1_ * ke_in;
    State out;
    out.rho = r0 - (l5 + l1) / (2.0 * kCs2);
    const double un = n0 - (l5 - l1) / (2.0 * r0 * cs);
    out.u[fr.axis] = sgn * un;
    const int ts[2] = {fr.t1, fr.t2};
    for (const int t : ts) {
        if (n0 >= 0.0) out.u[t] = s0.u[t] - n0 * dn(s0.u[t], s1.u[t], s2.u[t]);
        else out.u[t] = s0.u[t] - kt_ * w_in * s0.u[t];
    }
    return out;
}

State edge_target(int count, const Face faces[], const double k1_[], const double kt_[], const double rho_inf[], const State& s0, const State s1[], const State s2[]) {
    State d;
    d.rho = 0.0;
    for (int i = 0; i < count; ++i) {
        const State o = target(faces[i], k1_[i], kt_[i], rho_inf[i], s0, s1[i], s2[i]);
        d.rho += o.rho - s0.rho;
        for (int a = 0; a < 3; ++a) d.u[a] += o.u[a] - s0.u[a];
    }
    if (count == 3) {
        d.rho *= 2.0 / 3.0;
        for (int a = 0; a < 3; ++a) d.u[a] *= 2.0 / 3.0;
    }
    State out;
    out.rho = s0.rho + d.rho;
    for (int a = 0; a < 3; ++a) out.u[a] = s0.u[a] + d.u[a];
    return out;
}

double tau_face(double tau0, double cs_les, const double S[6]) {
    const double ss = S[0] * S[0] + S[1] * S[1] + S[2] * S[2] + 2.0 * (S[3] * S[3] + S[4] * S[4] + S[5] * S[5]);
    return tau0 + 3.0 * cs_les * cs_les * std::sqrt(2.0 * ss);
}

void pi_from_strain(double rho_b, double tau, const double S[6], double Pi[6]) {
    const double c = -2.0 * kCs2 * rho_b * tau;
    for (int k = 0; k < 6; ++k) Pi[k] = c * S[k];
}

void reconstruct(const turbolbm::Lattice& lat, const State& b, const double Pi[6], double* pop_shifted) {
    const double uu = b.u[0] * b.u[0] + b.u[1] * b.u[1] + b.u[2] * b.u[2];
    const double C = -3.0 * uu;
    const double pref = 1.0 / (2.0 * kCs2 * kCs2);
    for (int i = 0; i < lat.q; ++i) {
        const auto& c = lat.c[static_cast<std::size_t>(i)];
        const double w = lat.w[static_cast<std::size_t>(i)];
        const double cx = static_cast<double>(c[0]), cy = static_cast<double>(c[1]), cz = static_cast<double>(c[2]);
        const double A = w * b.rho;
        const double B = 3.0 * (cx * b.u[0] + cy * b.u[1] + cz * b.u[2]);
        const double D = w * (b.rho - 1.0);
        const double eq = A * (0.5 * (B * B + C) + B) + D;
        const double cc[3] = {cx, cy, cz};
        double q = 0.0;
        for (int a = 0; a < 3; ++a)
            for (int d = 0; d < 3; ++d) q += (cc[a] * cc[d] - (a == d ? kCs2 : 0.0)) * Pi[tidx(a, d)];
        pop_shifted[i] = eq + (w * pref) * q;
    }
}

}
