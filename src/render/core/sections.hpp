#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <span>
#include <string>
#include <vector>

#include "model/assembler/assembler.hpp"
#include "model/assembler/emitter.hpp"
#include "render/core/inputs.hpp"
#include "render/core/program.hpp"
#include "render/core/settings_layout.hpp"

namespace turbolbm::render {

struct SectionContext {
    const BlockInputs& in;
    const RenderSettings& st;
    const model::FieldSpec* iso = nullptr;
    const model::FieldSpec* colour = nullptr;
    model::Emitter& e;
    std::vector<model::KernelInfo>& kernels;
    void begin_kernel(const std::string& name, const std::string& attr, std::vector<model::KernelArg> args, std::array<std::uint32_t, 3> domain);
    std::vector<model::KernelArg> sim_args() const;
};

using SectionFn = void (*)(SectionContext&);
using SectionEnabledFn = bool (*)(const SectionContext&);
struct Section {
    const char* name;
    SectionFn emit;
    SectionEnabledFn enabled = nullptr;
};

std::span<const Section> render_sections();

inline constexpr const char* kFrameBuffer = "rd_frame";
inline constexpr const char* kRayBuffer = "rd_ray";
inline constexpr const char* kSettingsBuffer = "rd_settings";
inline constexpr const char* kCountBuffer = "rd_count";
inline constexpr const char* kTriBuffer = "rd_tris";
inline constexpr const char* kIsoTriBuffer = "rd_isotri";
inline constexpr const char* kTriCountBuffer = "rd_tcount";
inline constexpr const char *kQUBuffer = "rd_qu", *kQBuffer = "rd_q", *kQSendIdxBuffer = "rd_qsi", *kQSendBuffer = "rd_qs", *kQRecvIdxBuffer = "rd_qri", *kQRecvBuffer = "rd_qr";
inline constexpr const char* kBodyBuffer = "rd_sb";
inline constexpr const char* kPointCountBuffer = "rd_pcount";

}
