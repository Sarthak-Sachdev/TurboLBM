#pragma once

#include "sim/geometry/shapes.hpp"

namespace turbolbm::sim::geo {

double link_q(const Shape& shape, const Vec3& xb, const Vec3& c, double scale = 1.0);

}
