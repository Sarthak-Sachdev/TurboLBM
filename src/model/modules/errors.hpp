#pragma once

#include <cstdint>
#include <string>

#include "base/error.hpp"

namespace turbolbm::model {

struct SrcPos {
    std::string file;
    uint32_t line = 0;
};

enum class ErrorCode {
    E_MANIFEST, E_FILE_MISSING, E_REQUIRES, E_CONFLICT, E_UNKNOWN_NAME, E_MISSING_VALUE,
    E_LOCAL_FORBIDDEN, E_PROVIDER_COUNT, E_STAGE_EXCLUSIVE, E_ORDER_CYCLE, E_ORDER_AMBIGUOUS,
    E_UNKNOWN_GENERATOR,
    E_ACCESS_UNDECLARED, E_ACCESS_UNUSED, E_ACCESS_READONLY, E_ACCESS_FORM, E_CLASS, E_RACE, E_TWO_WRITERS
};

class AssemblyError : public turbolbm::Error {
public:
    AssemblyError(ErrorCode code, std::string requirement, std::string module, SrcPos pos,
                  const std::string& detail);
    ErrorCode code() const noexcept { return code_; }
    const std::string& requirement() const noexcept { return requirement_; }
    const std::string& module() const noexcept { return module_; }
    const SrcPos& pos() const noexcept { return pos_; }

private:
    ErrorCode code_;
    std::string requirement_, module_;
    SrcPos pos_;
};

}
