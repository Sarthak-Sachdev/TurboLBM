#pragma once

#include <array>
#include <cstdint>
#include <functional>
#include <string>
#include <utility>
#include <string_view>
#include <vector>

#include "backend/backend.hpp"
#include "base/error.hpp"
#include "model/model.hpp"
#include "model/registry/registry.hpp"

namespace turbolbm::render {

struct BlockInputs {
    backend::Device* device = nullptr;
    backend::Queue* queue = nullptr;
    std::function<backend::Buffer&(std::string_view)> buffer;
    const model::ModelRegistry* registry = nullptr;
    const model::ModelConfig* config = nullptr;
    model::BlockGeometry geometry;
    std::array<std::uint32_t, 3> offset{}, global{};
    std::array<bool, 3> periodic{};
    std::function<backend::Buffer&()> particles;
    std::function<std::uint32_t()> particles_owned;
};

inline std::function<backend::Buffer&(std::string_view)> restricted_lookup(std::function<backend::Buffer&(std::string_view)> inner, const model::FieldRegistry& reg, std::vector<std::string> allowed) {
    return [inner = std::move(inner), &reg, allowed = std::move(allowed)](std::string_view name) -> backend::Buffer& {
        bool ok = false;
        if (!allowed.empty()) {
            for (const std::string& a : allowed) ok = ok || a == name;
        } else if (name == "celltype") {
            ok = true;
        } else if (const model::FieldSpec* f = reg.find(name)) {
            ok = f->kind == model::FieldKind::scalar || f->kind == model::FieldKind::vector;
        }
        if (!ok) throw Error(ErrorKind::InvalidArgument, "GFX-25: the render component does not read '" + std::string(name) + "'");
        return inner(name);
    };
}

}
