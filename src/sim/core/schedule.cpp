#include "sim/core/schedule.hpp"

#include <algorithm>

#include "base/error.hpp"

namespace turbolbm::sim {

const StepClass& Schedule::step_class(std::string_view name) const {
    for (const StepClass& c : steps)
        if (c.name == name) return c;
    std::string known;
    for (const StepClass& c : steps) known += (known.empty() ? "" : ", ") + c.name;
    throw Error(ErrorKind::InvalidArgument, "schedule has no step class '" + std::string(name) + "' (classes: " + (known.empty() ? "none" : known) + ")");
}

namespace {

const char* flavour_name(model::Flavour f) {
    switch (f) {
        case model::Flavour::lean: return "lean";
        case model::Flavour::writing: return "writing";
        case model::Flavour::moments_only: return "moments_only";
    }
    return "";
}

void add_unique(std::vector<std::string>& v, const std::string& s) {
    if (std::find(v.begin(), v.end(), s) == v.end()) v.push_back(s);
}

}

Schedule prototype_schedule(const model::ProgramSource& source, const model::ActiveSet& active, const model::ModelConfig& cfg) {
    Schedule sch;

    for (const model::Module* m : active.modules)
        for (const model::PassDecl& p : m->passes) {
            if (!model::pass_selected(active, p)) continue;
            ScheduledPass base;
            base.name = p.name;
            base.domain = p.domain.empty() ? "cells" : p.domain;
            for (const model::Access& a : p.reads) base.reads.push_back(a.text);
            for (const model::Access& a : p.writes) base.writes.push_back(a.text);
            bool found = false;
            for (const model::KernelInfo& k : source.kernels) {
                if (k.instance != p.name) continue;
                ScheduledPass sp = base;
                sp.kernel = k.name;
                sch.setup.push_back(std::move(sp));
                found = true;
            }
            if (!found && p.generator) continue;
            if (!found)
                throw Error(ErrorKind::Configuration, "pass '" + p.name + "' of module '" + m->name + "' has no kernel in the program");
        }

    std::vector<std::string> instances;
    for (const model::FusedInstance& i : cfg.instances) instances.push_back(i.name);
    if (instances.empty()) instances.push_back("main");

    for (const model::Flavour fl : cfg.flavours) {
        StepClass cls;
        cls.name = flavour_name(fl);
        for (const std::string& inst : instances) {
            bool found = false;
            for (const model::KernelInfo& k : source.kernels) {
                if (k.instance != inst || k.flavour != fl) continue;
                ScheduledPass sp;
                sp.name = inst;
                sp.kernel = k.name;
                for (const model::KernelArg& a : k.args) {
                    if (a.type != ArgType::buffer && a.type != ArgType::buffer_const) continue;
                    if (a.src.kind != model::ArgSource::Kind::population && a.src.kind != model::ArgSource::Kind::field) continue;
                    add_unique(sp.reads, a.src.name);
                    if (a.type == ArgType::buffer) add_unique(sp.writes, a.src.name);
                }
                cls.passes.push_back(std::move(sp));
                found = true;
            }
            if (!found)
                throw Error(ErrorKind::Configuration, "no fused kernel of instance '" + inst + "' with flavour '" + cls.name + "' in the program");
        }
        sch.steps.push_back(std::move(cls));
    }
    return sch;
}

}
