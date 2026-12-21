#pragma once

#include <optional>
#include <utility>

#include "sim/core/stability.hpp"

namespace turbolbm::sim {

struct Dim {
    int length = 0, mass = 0, time = 0;
};

class Units {
public:
    Units(std::pair<double, double> length, std::pair<double, double> velocity, std::pair<double, double> density);

    double m() const { return m_; }
    double kg() const { return kg_; }
    double s() const { return s_; }
    double factor(Dim) const;
    double to_lattice(double si, Dim d) const { return si / factor(d); }
    double to_si(double lattice, Dim d) const { return lattice * factor(d); }

    double length(double) const;
    double velocity(double) const;
    double density(double) const;
    double viscosity(double) const;
    double time(double seconds) const;
    double acceleration(double) const;
    double surface_tension(double) const;
    double force_density(double) const;

    static double re(double u, double L, double nu);
    static double ma(double u);
    static double we(double rho, double u, double L, double sigma);
    static double fr(double u, double g, double L);
    static double ca(double rho, double nu, double u, double sigma);
    static double viscosity_for_re(double re, double u, double L);
    static double velocity_for_re(double re, double L, double nu);
    static double velocity_for_we(double we, double rho, double L, double sigma);
    static double velocity_for_fr(double fr, double g, double L);

private:
    friend std::optional<Warning> reference_velocity_warning(const Units&);
    double m_, kg_, s_;
    double u_lat_;
};

inline constexpr Dim kLength{1, 0, 0}, kVelocity{1, 0, -1}, kDensity{-3, 1, 0}, kViscosity{2, 0, -1}, kTime{0, 0, 1},
    kAcceleration{1, 0, -2}, kSurfaceTension{0, 1, -2}, kForceDensity{-2, 1, -2}, kPressure{-1, 1, -2}, kForce{1, 1, -2};

std::optional<Warning> reference_velocity_warning(const Units&);

}
