#pragma once

#include <cstdlib>
#include <string>
#include <vector>

#include "backend/backend.hpp"
#include "base/error.hpp"

namespace turbolbm_test {

inline std::string env_text(const char* name) {
    std::string text;
#ifdef _MSC_VER
    char* env = nullptr;
    std::size_t len = 0;
    if (_dupenv_s(&env, &len, name) == 0 && env != nullptr) {
        text = env;
        std::free(env);
    }
#else
    if (const char* env = std::getenv(name)) text = env;
#endif
    return text;
}

inline std::string wanted_test_device() { return env_text("TURBOLBM_TEST_DEVICE"); }

inline std::string resolve_devices(const std::string& wanted, const std::vector<turbolbm::backend::DeviceInfo>& all, bool cpu_required = false) {
    if (cpu_required || wanted == "cpu") return "cpu";
    if (wanted.empty()) return "auto";
    for (const turbolbm::backend::DeviceInfo& d : all)
        if (d.name.find(wanted) != std::string::npos) return std::to_string(d.platform_index) + ":" + std::to_string(d.device_index);
    throw turbolbm::Error(turbolbm::ErrorKind::InvalidArgument, "no device matches TURBOLBM_TEST_DEVICE=" + wanted);
}

inline std::string test_devices(bool cpu_required = false) {
    return resolve_devices(wanted_test_device(), turbolbm::backend::enumerate(), cpu_required);
}

}
