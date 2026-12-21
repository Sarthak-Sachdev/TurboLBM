#pragma once

#include <span>
#include <string>
#include <string_view>

#include "model/lattice/lattice.hpp"

namespace turbolbm::model {

std::span<const std::string_view> lattice_module_files();

std::string lattice_module_text(const turbolbm::Lattice&, std::string_view file);

}
