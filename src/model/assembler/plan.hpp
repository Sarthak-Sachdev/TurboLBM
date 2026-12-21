#pragma once

#include <array>
#include <map>
#include <set>
#include <string>
#include <vector>

#include "model/assembler/interfaces.hpp"
#include "model/lattice/lattice.hpp"
#include "model/model.hpp"
#include "model/modules/manifest.hpp"
#include "model/modules/registry.hpp"
#include "model/registry/registry.hpp"

namespace turbolbm::model {

struct SetPlan {
    const SetDecl* decl = nullptr;
    const Module* owner = nullptr;
    const Lattice* lat = nullptr;
    Elem storage = Elem::f32;
    bool hydro = false;
    std::string generator;
    const StreamingGenerator* streaming = nullptr;
};

struct PlacedFragment {
    const Module* module = nullptr;
    const FragmentDecl* decl = nullptr;
};

struct StageGroup {
    std::string set;
    std::vector<PlacedFragment> fragments;
};

struct KernelPlan {
    std::string name, instance;
    Flavour flavour = Flavour::lean;
    FlavourRule rule;
    std::vector<std::string> sets;
    std::array<std::vector<StageGroup>, 12> stages;
    std::vector<std::string> params;
    std::vector<std::string> fields;
    std::set<std::string> fields_written;
    bool force = false;
};

struct ProgramPlan {
    const ModelConfig& config;
    const ActiveSet& active;
    const ModelRegistry& registry;
    std::map<std::string, SetPlan> sets;
    std::vector<KernelPlan> kernels;
};

}
