#pragma once

#include "model/assembler/access.hpp"
#include "model/assembler/assembler.hpp"
#include "model/assembler/interfaces.hpp"
#include "model/gen_streaming/init.hpp"

namespace turbolbm::model {

AssemblerHooks production_hooks(const KernelFrontEnd&, InitFault fault = InitFault::none);

ProgramSource assemble(const ModuleRegistry&, const ModelConfig&);

ProgramAccess program_access(const ModuleRegistry&, const ModelConfig&);

}
