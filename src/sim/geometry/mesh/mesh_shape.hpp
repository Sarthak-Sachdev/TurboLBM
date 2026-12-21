#pragma once

#include <string>

#include "sim/geometry/mesh/mesh.hpp"
#include "sim/geometry/shapes.hpp"

namespace turbolbm::sim::mesh {

geo::ShapePtr shape(Mesh mesh, bool repair, std::string name);

}
