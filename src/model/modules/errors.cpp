#include "model/modules/errors.hpp"

#include <utility>

namespace turbolbm::model {

namespace {

std::string format(const std::string& requirement, const std::string& module, const SrcPos& pos,
                   const std::string& detail) {
    return "[" + requirement + "] " + module + " (" + pos.file + ":" + std::to_string(pos.line) + "): " + detail;
}

}

AssemblyError::AssemblyError(ErrorCode code, std::string requirement, std::string module, SrcPos pos,
                             const std::string& detail)
    : turbolbm::Error(ErrorKind::Configuration, format(requirement, module, pos, detail)),
      code_(code),
      requirement_(std::move(requirement)),
      module_(std::move(module)),
      pos_(std::move(pos)) {}

}
