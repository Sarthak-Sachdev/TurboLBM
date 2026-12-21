#pragma once

#include <cstdint>
#include <string>
#include <string_view>
#include <vector>

#include "model/assembler/assembler.hpp"
#include "model/model.hpp"
#include "model/modules/registry.hpp"

namespace turbolbm::sim {

enum class PassRole : std::uint8_t { pass, fused, exchange, view };
struct ParityRef { std::string set; std::uint8_t shift = 0; };
struct ExchangePart { std::string field, part; model::HaloMode mode = model::HaloMode::read; };
struct SetParity { std::string set; std::uint8_t phase = 0; };

inline constexpr const char* kParticleExchange = "exchange_particles";

struct ScheduledPass {
    std::string name;
    std::string kernel;
    std::string domain = "cells";
    std::vector<std::string> reads, writes;
    PassRole role = PassRole::pass;
    model::Flavour flavour = model::Flavour::lean;
    std::vector<ParityRef> parity{};
    std::vector<ExchangePart> exchange{};
};
struct StepClass {
    std::string name;
    std::vector<ScheduledPass> passes;
    model::Flavour flavour = model::Flavour::lean;
    bool halo = false;
};
struct Schedule {
    std::vector<ScheduledPass> setup;
    std::vector<StepClass> steps;
    const StepClass& step_class(std::string_view) const;
    std::vector<ScheduledPass> moments{};
    std::vector<SetParity> sets{};
    std::vector<std::string> pins{};
};

Schedule prototype_schedule(const model::ProgramSource&, const model::ActiveSet&, const model::ModelConfig&);

}
