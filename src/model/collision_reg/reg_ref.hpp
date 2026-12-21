#pragma once
#include <array>
#include <vector>
#include "model/lattice/lattice.hpp"
namespace turbolbm::model::reg {
using turbolbm::Lattice;
using Vec3 = std::array<double, 3>;
using Sym6 = std::array<double, 6>;
struct State {double rho = 1.0; Vec3 u{}; Vec3 force{}; bool forcing = false; };
void moments(const Lattice& lat, const std::vector<double>& pop, const std::vector<double>& feq, const State& s, Vec3& a1, Sym6& pi_t);
Sym6 mix(const Sym6& pi_t, const Sym6& s_fd, double sigma, double rho, double omega);
std::vector<double> third(const Lattice& lat, const Sym6& a2, const Vec3& u);
std::vector<double> collide(const Lattice& lat, const std::vector<double>& pop, const State& s, double omega, const Sym6* s_fd, double sigma);
std::vector<float> collide_device(const Lattice& lat, const std::vector<float>& pop, const State& s, float omega, const float* s_fd, float sigma);
Sym6 strain(const double g[3][3]);
}
