#pragma once

#include <cstdint>
#include <span>
#include <string>
#include <string_view>
#include <vector>

#include "backend/backend.hpp"

namespace turbolbm::backend {

struct ContractionProbe {
    bool unfused_ok;
    bool fma_ok;
};

ContractionProbe probe_contraction(Device& device);

std::string_view portability_prologue(bool deterministic = true);

struct CompilerProbe {
    std::string_view name;
    std::string_view source;
    std::uint32_t elements;
    std::uint32_t global, local;
};
std::span<const CompilerProbe> compiler_probes();
std::vector<float> probe_reference(const CompilerProbe&);
bool probe_result_ok(const CompilerProbe&, std::span<const float> out);
std::vector<std::string> failed_compiler_probes(const DeviceInfo& info);

}
