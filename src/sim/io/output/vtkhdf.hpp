#pragma once

#include <filesystem>

#include "sim/io/output/snapshot.hpp"

namespace turbolbm::sim::out {

void write_vtkhdf(const std::filesystem::path&, const Snapshot&);

}
