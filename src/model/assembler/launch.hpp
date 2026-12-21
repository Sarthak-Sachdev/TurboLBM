#pragma once

#include <cstdint>
#include <memory>

#include "backend/backend.hpp"
#include "model/assembler/assembler.hpp"
#include "model/assembler/interfaces.hpp"
#include "model/model.hpp"

namespace turbolbm::model {

std::unique_ptr<IndexEmitter> make_index_emitter(const BlockGeometry&, LaunchShape);

backend::Launch launch_for(const KernelInfo&, std::uint32_t work_group);

}
