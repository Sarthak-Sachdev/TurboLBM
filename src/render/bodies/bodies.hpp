#pragma once

#include <array>
#include <memory>
#include <span>
#include <string>

#include "render/core/inputs.hpp"

namespace turbolbm::render {

std::string body_predicate_text(bool has_wall);

struct BodyDualBox {
    std::array<int, 3> lo, hi;
};
BodyDualBox body_dual_box(const BlockInputs&);

std::shared_ptr<backend::Buffer> make_body_buffer(const BlockInputs&, std::span<const float> padded);

}
