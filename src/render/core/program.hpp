#pragma once

#include <cstdint>
#include <string>
#include <vector>

#include "base/kernel_types.hpp"
#include "model/assembler/assembler.hpp"
#include "render/core/inputs.hpp"

namespace turbolbm::render {

struct RenderSettings {
    std::uint32_t width = 0, height = 0;
    std::string iso_field;
    std::string colour_field;
    std::uint32_t test_triangles = 0;
    bool isosurface = false;
    bool iso_emit = false;
    bool tracers = false;
    bool count_points = false;
    bool count_fragments = false;
    bool ray_walls = true;
    bool raytrace = false;
    std::vector<std::string> slice_fields;
    bool qcriterion = false;
    bool bodies = false;
};

struct RenderProgram {
    std::string text;
    std::vector<model::KernelInfo> kernels;
    LineMap lines;
};

RenderProgram make_render_program(const BlockInputs&, const RenderSettings&);

}
