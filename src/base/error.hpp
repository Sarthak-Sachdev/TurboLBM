#pragma once

#include <stdexcept>
#include <string>

namespace turbolbm {

enum class ErrorKind {
    InvalidArgument,
    Configuration,
    Device,
    Io,
    Numerical,
    Internal
};

class Error : public std::runtime_error {
public:
    Error(ErrorKind kind, const std::string& message) : std::runtime_error(message), kind_(kind) {}
    ErrorKind kind() const noexcept { return kind_; }

private:
    ErrorKind kind_;
};

}
