#pragma once

#include "sim/geometry/shapes.hpp"

namespace turbolbm::sim::geo {

Vec3 rotate_about(int axis, double angle, const Vec3& v);

ShapePtr posed(ShapePtr declared, const Vec3& P, int axis, double theta, const Vec3& X);

}
