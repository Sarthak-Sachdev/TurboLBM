#pragma once

#include "model/assembler/assembler.hpp"
#include "model/assembler/emitter.hpp"
#include "model/assembler/interfaces.hpp"
#include "model/gen_streaming/init.hpp"

namespace turbolbm::model {

const StreamingGenerator& two_array_streaming();

void emit_two_array_init(Emitter&, const SetContext&, InitFault = InitFault::none);

KernelInfo emit_two_array_init_kernel(Emitter&, const SetContext&);

}
