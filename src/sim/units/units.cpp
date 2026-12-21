#include "sim/units/units.hpp"

#include <cmath>
#include <string>

#include "base/error.hpp"

namespace turbolbm::sim {

namespace {

void require_positive(double v, const char* name) {
    if (!std::isfinite(v) || !(v > 0.0))
        throw Error(ErrorKind::InvalidArgument, std::string("CORE-18: ") + name + " must be finite and > 0, got " + g6(v));
}

}

Units::Units(std::pair<double, double> length, std::pair<double, double> velocity, std::pair<double, double> density) {
    require_positive(length.first, "length (SI)");
    require_positive(length.second, "length (lattice)");
    require_positive(velocity.first, "velocity (SI)");
    require_positive(velocity.second, "velocity (lattice)");
    require_positive(density.first, "density (SI)");
    require_positive(density.second, "density (lattice)");
    m_ = length.first / length.second;
    kg_ = density.first / density.second * m_ * m_ * m_;
    s_ = velocity.second / velocity.first * m_;
    u_lat_ = velocity.second;
    require_positive(m_, "derived factor [m]");
    require_positive(kg_, "derived factor [kg]");
    require_positive(s_, "derived factor [s]");
}

double Units::factor(Dim d) const {
    return std::pow(m_, d.length) * std::pow(kg_, d.mass) * std::pow(s_, d.time);
}

double Units::length(double x) const { return to_lattice(x, kLength); }
double Units::velocity(double x) const { return to_lattice(x, kVelocity); }
double Units::density(double x) const { return to_lattice(x, kDensity); }
double Units::viscosity(double x) const { return to_lattice(x, kViscosity); }
double Units::time(double seconds) const { return to_lattice(seconds, kTime); }
double Units::acceleration(double x) const { return to_lattice(x, kAcceleration); }
double Units::surface_tension(double x) const { return to_lattice(x, kSurfaceTension); }
double Units::force_density(double x) const { return to_lattice(x, kForceDensity); }

double Units::re(double u, double L, double nu) { return u * L / nu; }
double Units::ma(double u) { return u * std::sqrt(3.0); }
double Units::we(double rho, double u, double L, double sigma) { return rho * u * u * L / sigma; }
double Units::fr(double u, double g, double L) { return u / std::sqrt(g * L); }
double Units::ca(double rho, double nu, double u, double sigma) { return rho * nu * u / sigma; }

double Units::viscosity_for_re(double re, double u, double L) { return u * L / re; }
double Units::velocity_for_re(double re, double L, double nu) { return re * nu / L; }
double Units::velocity_for_we(double we, double rho, double L, double sigma) { return std::sqrt(we * sigma / (rho * L)); }
double Units::velocity_for_fr(double fr, double g, double L) { return fr * std::sqrt(g * L); }

std::optional<Warning> reference_velocity_warning(const Units& u) {
    if (!(u.u_lat_ < 3e-4)) return std::nullopt;
    Warning w;
    w.requirement = "CORE-19";
    w.subject = "reference velocity";
    w.text = "CORE-19: the lattice reference velocity " + g6(u.u_lat_) +
             " is below 3e-4; the relative error of the method grows, choose a larger velocity or a finer grid";
    return w;
}

}
