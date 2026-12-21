#include "model/assembler/assembler.hpp"

#include "model/assembler/access.hpp"
#include "model/assembler/internal.hpp"
#include "model/assembler/lexer.hpp"
#include "model/assembler/locals.hpp"
#include "model/assembler/module_pass.hpp"
#include "model/assembler/order.hpp"

namespace turbolbm::model {

ProgramSource assemble_with(const ModuleRegistry& reg, const ModelConfig& cfg, const AssemblerHooks& hooks) {
    CheckedProgram checked(reg, cfg, hooks);
    const ProgramPlan& plan = checked.plan;
    const PlanExtra& x = checked.extra;
    const KernelFrontEnd& fe = *hooks.front;

    std::vector<KernelInfo> infos;
    std::vector<KernelTexts> texts;
    std::set<std::string> tokens;
    for (const KernelPlan& kp : plan.kernels) {
        infos.push_back(fe.signature(kp, plan));
        texts.push_back(build_texts(plan, kp, hooks));
        for (const auto& t : texts.back()) {
            const auto ids = identifier_tokens(t.second);
            tokens.insert(ids.begin(), ids.end());
        }
    }

    {
        const std::set<std::string> ids = module_text_tokens(checked.active);
        tokens.insert(ids.begin(), ids.end());
    }
    Emitter e;
    emit_portability(e, plan);
    emit_constants(e, plan, tokens);
    e.section("framework", "accessors");
    fe.emit_accessors(e, plan);
    e.section("framework", "accessors");
    e.line("");
    emit_streaming_sets(e, plan, x, fe);
    emit_module_macros(e, plan, x, fe, tokens);
    emit_locals(e, plan, x, infos, fe);
    emit_libraries(e, plan);
    emit_feq_functions(e, plan, x, texts);
    for (std::size_t k = 0; k < plan.kernels.size(); ++k) emit_kernel(e, plan, plan.kernels[k], infos[k], texts[k], fe);
    emit_module_pass_kernels(e, plan, x, fe, checked.passes, infos);
    if (hooks.tail) hooks.tail(e, plan, fe, infos);

    {
        std::string vset;
        for (const std::string& s : x.used_sets) { vset = s; break; }
        for (const Module* m : plan.active.modules)
            for (const PassDecl& p : m->passes) {
                if (!p.generator || !pass_selected(plan.active, p)) continue;
                const PassGenerator* g = hooks.passes ? hooks.passes(*p.generator) : nullptr;
                if (g == nullptr || g->driver_launched()) continue;
                KernelInfo k = g->emit_pass(e, plan, g->set_for(p, vset), p);
                k.shape = cfg.shape;
                if (k.instance.empty()) k.instance = p.name;
                k.role = KernelRole::pass;
                infos.push_back(std::move(k));
                std::vector<KernelInfo> more;
                g->emit_more_pass(e, plan, vset, p, more);
                for (KernelInfo& x_info : more) {
                    x_info.shape = cfg.shape;
                    if (x_info.instance.empty()) x_info.instance = p.name;
                    x_info.role = KernelRole::pass;
                    infos.push_back(std::move(x_info));
                }
            }
    }

    if (hooks.closing) hooks.closing(e, plan, infos);

    ProgramSource out;
    out.text = e.text();
    out.lines = e.lines();
    out.kernels = std::move(infos);
    return out;
}

}
