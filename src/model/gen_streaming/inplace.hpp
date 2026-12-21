#pragma once

#include <span>

#include "model/assembler/assembler.hpp"
#include "model/assembler/emitter.hpp"
#include "model/assembler/interfaces.hpp"

namespace turbolbm::model {

const StreamingGenerator& inplace_streaming();

KernelInfo emit_tag_kernel(Emitter&, std::span<const SetContext* const> sets);

}
