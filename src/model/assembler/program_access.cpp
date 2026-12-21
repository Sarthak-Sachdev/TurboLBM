#include <algorithm>
#include <optional>

#include "model/assembler/access.hpp"
#include "model/assembler/internal.hpp"
#include "model/assembler/locals.hpp"
#include "model/assembler/order.hpp"

namespace turbolbm::model {

CheckedProgram::CheckedProgram(const ModuleRegistry& reg, const ModelConfig& cfg, const AssemblerHooks& hooks)
    : active(resolve(reg, cfg)), mreg(build_registry(active, cfg)), plan{cfg, active, mreg, {}, {}} {
    for (const Module*& m : active.modules) {
        const FragmentGenerator* gen = m->generator && hooks.fragments ? hooks.fragments(*m->generator) : nullptr;
        if (gen == nullptr) continue;
        Module copy = *m;
        for (FragmentDecl& f : copy.fragments) {
            if (f.file) continue;
            const FragmentDecl declared = f;
            gen->narrow(f, cfg);
            for (const auto& [now, before] : {std::pair{&f.reads, &declared.reads}, std::pair{&f.writes, &declared.writes}})
                for (const Access& x : *now)
                    if (std::none_of(before->begin(), before->end(), [&](const Access& y) { return y.text == x.text && y.kind == x.kind; }))
                        throw AssemblyError(ErrorCode::E_ACCESS_UNDECLARED, "ARCH-42", m->name, f.pos,
                                            "generator '" + *m->generator + "' added access '" + x.text + "' to fragment '" + f.id + "'; a generator may only narrow the declared access");
        }
        narrowed.push_back(std::move(copy));
        m = &narrowed.back();
    }
    for (const Module*& m : active.modules) {
        std::optional<Module> copy;
        for (const PassDecl& p : m->passes) {
            const PassGenerator* g = p.generator && hooks.passes ? hooks.passes(*p.generator) : nullptr;
            if (g == nullptr) continue;
            for (std::size_t u = 0; u < m->uses.size(); ++u) {
                if (std::find(m->uses[u].by.begin(), m->uses[u].by.end(), p.name) == m->uses[u].by.end()) continue;
                UseDecl narrowed_use = copy ? copy->uses[u] : m->uses[u];
                if (!g->narrow_use(narrowed_use, p, cfg)) continue;
                if (!copy) copy = *m;
                copy->uses[u] = std::move(narrowed_use);
            }
        }
        if (!copy) continue;
        narrowed.push_back(std::move(*copy));
        m = &narrowed.back();
    }
    build_plan(reg, hooks, plan, extra);
    order_fragments(reg, plan, extra);
    fill_usage(plan, extra);
    check_locals(plan, extra);
    check_declared_access(reg, plan, extra, hooks);
    passes = pass_accesses(reg, plan, extra);
    for (PassAccess& p : passes)
        if (!p.generator.empty()) {
            const PassGenerator* g = hooks.passes ? hooks.passes(p.generator) : nullptr;
            p.driver_launched = g != nullptr && g->driver_launched();
        }
    check_ownership(passes, plan);
    check_races(passes, plan);
    hooks.front->check(plan);
}

ProgramAccess program_access(const ModuleRegistry& reg, const ModelConfig& cfg, const AssemblerHooks& hooks) {
    const CheckedProgram checked(reg, cfg, hooks);
    ProgramAccess out;
    out.passes = checked.passes;
    for (PassAccess& p : out.passes)
        if (p.module != nullptr) {
            const Module* registered = reg.find(p.module->name);
            if (registered == nullptr)
                for (const PassDecl& d : p.module->passes)
                    if (d.name == p.name) p.synthetic = d;
            p.module = registered;
        }
    for (const KernelPlan& kp : checked.plan.kernels) {
        KernelUsage u{kp.instance, kp.flavour, kp.sets, std::vector<std::string>(kp.fields_written.begin(), kp.fields_written.end())};
        for (const auto& groups : kp.stages)
            for (const StageGroup& g : groups)
                for (const PlacedFragment& pf : g.fragments)
                    for (const Access& a : pf.decl->writes)
                        if (a.kind == Access::Kind::celltype_out) {
                            const std::string w = a.part.empty() ? "celltype" : "celltype:" + a.part;
                            if (std::find(u.fields_written.begin(), u.fields_written.end(), w) == u.fields_written.end()) u.fields_written.push_back(w);
                        }
        out.kernels.push_back(std::move(u));
    }
    return out;
}

}
