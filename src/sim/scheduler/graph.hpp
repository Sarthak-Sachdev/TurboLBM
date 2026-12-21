#pragma once

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

#include "model/assembler/access.hpp"
#include "model/assembler/assembler.hpp"
#include "model/assembler/classes.hpp"
#include "model/model.hpp"
#include "model/modules/manifest.hpp"
#include "model/modules/registry.hpp"
#include "model/registry/celltype.hpp"
#include "sim/core/schedule.hpp"

namespace turbolbm::sim {

enum class Reach : std::uint8_t { own, neighbours };
struct PartUse { std::string field, part; Reach reach = Reach::own; std::shared_ptr<const model::CellClass> cls = nullptr; };
enum class SlotUse : std::uint8_t { load, store, write_in, refile };
struct SlotAccess { std::string set; SlotUse use = SlotUse::load; };

struct PassNode {
    std::string name, module, domain = "cells";
    PassRole role = PassRole::pass;
    model::Flavour flavour = model::Flavour::lean;
    std::vector<model::PassPhase> phases{model::PassPhase::finalise};
    std::vector<std::string> reads_text, writes_text;
    std::vector<PartUse> reads, writes;
    std::vector<SlotAccess> slots;
    std::vector<std::string> sets;
    std::vector<std::string> after, before;
    bool generated = false;
};
struct FieldNode {
    std::string name;
    model::HaloMode halo = model::HaloMode::none;
    std::vector<std::string> parts{""};
    bool derived = false;
    bool lagrangian = false;
};
struct ProgramGraph {
    std::vector<FieldNode> fields;
    std::vector<std::string> sets;
    std::vector<PassNode> passes;
    std::vector<std::vector<PassNode>> instances;
    std::vector<std::string> modules;
    std::vector<PartUse> component_reads;
    model::CelltypeLayout layout;
};

ProgramGraph program_graph(const model::ModuleRegistry&, const model::ModelConfig&);
ProgramGraph program_graph(const model::ModuleRegistry&, const model::ModelConfig&, const model::ProgramAccess&);

struct ScheduleOptions {
    std::vector<std::string> halo_fields;
    std::vector<std::string> test_drop = {};
};
Schedule make_schedule(const ProgramGraph&, const ScheduleOptions& = {});
void bind_kernels(Schedule&, const model::ProgramSource&);

}
