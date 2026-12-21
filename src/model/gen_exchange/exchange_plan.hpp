#pragma once

#include <array>
#include <cstdint>
#include <span>
#include <string>
#include <string_view>
#include <vector>

#include "model/assembler/assembler.hpp"
#include "model/assembler/emitter.hpp"
#include "model/assembler/plan.hpp"
#include "model/lattice/lattice.hpp"
#include "model/model.hpp"
#include "model/registry/registry.hpp"

namespace turbolbm::model {

using Offset = std::array<int, 3>;

int exchange_offset_code(const Offset&);

struct Box {
    std::array<std::uint32_t, 3> lo{}, ext{};
    std::uint64_t cells() const;
};

bool block_has_split(const BlockGeometry&);
std::vector<Offset> block_offsets(const BlockGeometry&);
bool shape_includes(HaloShape, const Offset&);
Box receive_box(const BlockGeometry&, const Offset&, std::uint32_t w);
Box send_box(const BlockGeometry&, const Offset&, std::uint32_t w);
std::vector<int> plus_pairs(const turbolbm::Lattice&, const Offset&);

struct Section {
    std::string name;
    HaloMode mode = HaloMode::read;
    std::uint64_t entries = 0, bytes = 0, offset = 0;
};
struct MessageLayout {
    std::vector<Section> sections;
    std::uint64_t bytes = 0;
};
void check_read_width(const BlockGeometry&, const FieldSpec&);

MessageLayout message_layout(const ModelRegistry&, const ModelConfig&, std::span<const std::string> names, const Offset&);

std::uint64_t payload_bytes(const ModelRegistry&, const ModelConfig&, std::string_view field, std::uint32_t width, HaloShape shape);

void emit_exchange_kernels(Emitter&, const ProgramPlan&, std::vector<KernelInfo>&);
void emit_merged_exchange_kernels(Emitter&, const ProgramPlan&, std::vector<KernelInfo>&);

std::vector<std::string> exchange_kinds(const ModelRegistry&, const ModelConfig&);
inline constexpr std::string_view kMergedPack = "xgpack", kMergedUnpack = "xgunpack";

}
