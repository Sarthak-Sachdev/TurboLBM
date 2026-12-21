#pragma once

#include <cstdint>
#include <string_view>
#include <vector>

#include "model/modules/manifest.hpp"

namespace turbolbm::sim {

struct ParamTable {
    std::vector<double> times;
    std::vector<std::vector<double>> values;
};
std::vector<double> evaluate(const ParamTable&, std::uint64_t t);
void check_table(const ParamTable&, const model::ParamDecl&, std::string_view module, bool two_d = false);
void check_constant(const std::vector<double>&, const model::ParamDecl&, std::string_view module, bool two_d = false);

}
