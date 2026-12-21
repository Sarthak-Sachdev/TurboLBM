#pragma once

#include <filesystem>

#include "sim/io/output/snapshot.hpp"

namespace turbolbm::sim::out {

void write_vtk_legacy(const std::filesystem::path&, const Snapshot&);

}
