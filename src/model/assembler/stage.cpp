#include "model/assembler/stage.hpp"

#include <algorithm>

namespace turbolbm::model {

const char* stage_label(Stage s) {
    static const char* const names[] = {"guard", "load",     "incoming",   "moments",    "force",   "velocity",
                                        "equilibrium", "observe", "relaxation", "collide", "outgoing", "store"};
    return names[static_cast<int>(s) - 1];
}

bool is_streaming_module(const Module& m) { return m.generator && m.generator->rfind("streaming.", 0) == 0; }

bool is_stream_stage(Stage s) { return s == Stage::load || s == Stage::store; }

bool provides_velocity(const Module& m, const std::string& set) {
    return std::find(m.provides.begin(), m.provides.end(), "velocity:" + set) != m.provides.end();
}

void check_exclusive(const ProgramPlan& plan, const PlanExtra& x) {
    for (const Stage st : {Stage::load, Stage::equilibrium, Stage::collide, Stage::store})
        for (const FragmentDecl* d : plan.active.fragments(st))
            if (d->set.empty()) {
                const Module& m = *x.owner.at(d);
                throw AssemblyError(ErrorCode::E_STAGE_EXCLUSIVE, "ARCH-12", m.name, d->pos,
                                    std::string("stage ") + stage_label(st) + " needs a set; fragment '" + d->id + "' has none");
            }
    for (const Stage st : {Stage::load, Stage::store})
        for (const FragmentDecl* d : plan.active.fragments(st)) {
            const Module& m = *x.owner.at(d);
            if (!is_streaming_module(m))
                throw AssemblyError(ErrorCode::E_STAGE_EXCLUSIVE, "ARCH-12", m.name, d->pos,
                                    std::string("stage ") + stage_label(st) + " accepts streaming generators only; fragment '" +
                                        d->id + "' of module '" + m.name + "' has no streaming generator");
        }
}

namespace {

[[noreturn]] void provider_error(const ProgramPlan& plan, Stage st, const std::string& set, std::size_t n,
                                 const PlacedFragment* second) {
    const std::string detail = std::string("stage ") + stage_label(st) + ", set " + set + ": " + std::to_string(n) +
                               (n == 1 ? " provider" : " providers") + ", need 1";
    if (second) throw AssemblyError(ErrorCode::E_PROVIDER_COUNT, "ARCH-12", second->module->name, second->decl->pos, detail);
    const SetPlan& sp = plan.sets.at(set);
    throw AssemblyError(ErrorCode::E_PROVIDER_COUNT, "ARCH-12", sp.owner->name, sp.decl->pos, detail);
}

}

void check_providers(const ProgramPlan& plan, const KernelPlan& kp, const PlanExtra&) {
    for (const Stage st : {Stage::load, Stage::velocity, Stage::equilibrium, Stage::collide, Stage::store}) {
        if (static_cast<int>(st) > static_cast<int>(kp.rule.last)) continue;
        for (const std::string& set : kp.sets) {
            const SetPlan& sp = plan.sets.at(set);
            if (st == Stage::velocity && !sp.hydro) continue;
            std::vector<const PlacedFragment*> providers;
            for (const StageGroup& g : kp.stages[static_cast<int>(st) - 1])
                if (g.set == set)
                    for (const PlacedFragment& pf : g.fragments)
                        if (st != Stage::velocity || provides_velocity(*pf.module, set)) providers.push_back(&pf);
            if (providers.size() != 1) provider_error(plan, st, set, providers.size(), providers.size() > 1 ? providers[1] : nullptr);
        }
    }
}

}
