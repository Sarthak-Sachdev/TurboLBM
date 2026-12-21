#pragma once

#include <filesystem>
#include <string>

#include "backend/backend.hpp"

namespace turbolbm::backend {

struct CacheKeyInput {
    std::string device, driver, platform, options, f16s_variant, source;
};

std::string cache_key(const CacheKeyInput& in);

std::string build_option_string(const DeviceInfo& info, const BuildOptions& options);

void set_cache_dir(const std::filesystem::path& dir);
std::filesystem::path cache_dir();

}
