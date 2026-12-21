#pragma once
#include <cstdint>
#include <optional>
#include "model/lattice/lattice.hpp"
namespace turbolbm::model::open_bc {
enum class Face : std::uint8_t { xm, xp, ym, yp, zm, zp };
struct Frame { int axis; int sign; int t1; int t2; };
Frame frame(Face f);
struct State { double rho = 1.0; double u[3] = {0.0, 0.0, 0.0}; };
struct FaceParams { double sigma = 0.25; std::optional<double> length; double mach = 0.0; double density = 1.0; std::optional<double> tangential_rate; };
double k1(const FaceParams& p, double default_length);
double kt(const FaceParams& p, double default_length);
double dn(double a0, double a1, double a2);
State target(Face f, double k1, double kt, double rho_inf, const State& s0, const State& s1, const State& s2);
State edge_target(int count, const Face faces[], const double k1[], const double kt[], const double rho_inf[], const State& s0, const State s1[], const State s2[]);
double tau_face(double tau0, double cs_les, const double S[6]);
void pi_from_strain(double rho_b, double tau, const double S[6], double Pi[6]);
void reconstruct(const turbolbm::Lattice& lat, const State& b, const double Pi[6], double* pop_shifted);
}
