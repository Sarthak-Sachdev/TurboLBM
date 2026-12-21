#pragma once

#include <cstdlib>
#include <string>
#include <vector>

#include "backend/backend.hpp"
#include "base/error.hpp"

namespace turbolbm_test {

inline std::string wanted_test_device() {
    std::string wanted;
#ifdef _MSC_VER
    char* env = nullptr;
    std::size_t len = 0;
    if (_dupenv_s(&env, &len, "TURBOLBM_TEST_DEVICE") == 0 && env != nullptr) {
        wanted = env;
        std::free(env);
    }
#else
    if (const char* env = std::getenv("TURBOLBM_TEST_DEVICE")) wanted = env;
#endif
    return wanted;
}

inline std::string resolve_devices(const std::string& wanted, const std::vector<turbolbm::backend::DeviceInfo>& all, bool cpu_required = false) {
    if (cpu_required || wanted.empty()) return "cpu";
    for (const turbolbm::backend::DeviceInfo& d : all)
        if (d.name.find(wanted) != std::string::npos) return std::to_string(d.platform_index) + ":" + std::to_string(d.device_index);
    throw turbolbm::Error(turbolbm::ErrorKind::InvalidArgument, "no device matches TURBOLBM_TEST_DEVICE=" + wanted);
}

inline std::string test_devices(bool cpu_required = false) {
    const std::string wanted = cpu_required ? std::string() : wanted_test_device();
    return wanted.empty() ? std::string("cpu") : resolve_devices(wanted, turbolbm::backend::enumerate());
}

}
