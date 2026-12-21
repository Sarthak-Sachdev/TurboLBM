#pragma once

#include <cstdint>
#include <filesystem>
#include <string>
#include <utility>
#include <vector>

#include "turbolbm/turbolbm.hpp"

namespace turbolbm::sim::cases {

struct CaseRun {
    std::uint64_t steps = 0;
    std::filesystem::path case_file;
};

std::pair<turbolbm::Simulation, CaseRun> load_case(const std::filesystem::path&, const std::string& device = {});

CaseRun read_case(const std::filesystem::path&);

const std::vector<std::string>& schema_keys();

}
