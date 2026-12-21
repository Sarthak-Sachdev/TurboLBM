#pragma once

#include <cstdint>
#include <string>

#include "base/error.hpp"

namespace turbolbm::backend {

class BuildError : public Error {
public:
    BuildError(const std::string& remapped_log, std::string raw_log);
    const std::string& raw_log() const noexcept { return raw_log_; }

private:
    std::string raw_log_;
};

class BindError : public Error {
public:
    explicit BindError(const std::string& message);
};

class LaunchError : public Error {
public:
    explicit LaunchError(const std::string& message);
};

class DeviceError : public Error {
public:
    DeviceError(const std::string& call, std::int32_t code);
};

}
