#pragma once

#include <cstdint>

#include "model/assembler/assembler.hpp"
#include "model/assembler/emitter.hpp"
#include "model/assembler/interfaces.hpp"

namespace turbolbm::model {

enum class InitFault : std::uint8_t { none, no_second_generation };

void emit_init(Emitter&, const SetContext&, InitFault = InitFault::none);

KernelInfo emit_init_kernel(Emitter&, const SetContext&);

}
