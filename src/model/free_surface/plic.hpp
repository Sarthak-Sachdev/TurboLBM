#pragma once

#include <array>

namespace turbolbm::model::fs {

double plic_volume(double d0, std::array<double, 3> n);

double plic_d0_analytic(double V0, std::array<double, 3> n);

}
