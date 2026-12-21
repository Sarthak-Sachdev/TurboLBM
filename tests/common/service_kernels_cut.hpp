#pragma once

#include <algorithm>
#include <string>

namespace turbolbm_test {

inline std::string before_service_kernels(const std::string& text) {
    const std::size_t a = text.find("KERNEL void view_outgoing_");
    const std::size_t b = text.find("/* ==== kernel prepare_");
    return text.substr(0, std::min(a, b));
}

inline bool has_view_outgoing(const std::string& text) { return text.find("KERNEL void view_outgoing_") != std::string::npos; }

}
