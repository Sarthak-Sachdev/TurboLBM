#pragma once
#include <cstdint>
namespace turbolbm::model::wale {
enum class Nb : std::uint8_t { node, wall, absent };
struct Side { Nb kind = Nb::node; double v1 = 0.0; bool far_node = false; double v2 = 0.0; };
double ddx(const Side& minus, double q0, const Side& plus);
double op_reference(const double g[3][3]);
float  op_device(const float g[3][3]);
double nu_t(double cw, const double g[3][3]);
float  omega(float omega0, float nu_t);
}
