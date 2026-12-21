#include "model/program/prepare.hpp"

#include <algorithm>
#include <set>

#include "model/assembler/internal.hpp"

namespace turbolbm::model {

namespace {

bool scalar_moment(const ProgramPlan& plan, const Access& a) {
    const auto sp = plan.sets.find(a.set);
    if (sp == plan.sets.end() || sp->second.hydro || plan.registry.fields.find(a.name) == nullptr) return false;
    for (const KernelPlan& kp : plan.kernels)
        for (const StageGroup& g : kp.stages[static_cast<std::size_t>(Stage::moments) - 1])
            for (const PlacedFragment& pf : g.fragments)
                for (const Access& w : pf.decl->writes)
                    if (w.kind == Access::Kind::local && w.set == a.set && w.name == a.name) return true;
    return false;
}

[[noreturn]] void refuse(const Module& m, const FragmentDecl& d, const Access& a, const char* what) {
    throw AssemblyError(ErrorCode::E_ACCESS_FORM, "CORE-35", m.name, d.pos,
                        "fragment '" + d.id + "' of module '" + m.name + "' " + what + " '" + a.text +
                            "', which the preparation of the state at time 0 does not have (it provides celltype, F, P.*, fields at the own cell, <set>.rho, <set>.prescribed and the moment of a scalar set)");
}

void check_access(const ProgramPlan& plan, const PlacedFragment& pf, const std::string& set) {
    const Module& m = *pf.module;
    const FragmentDecl& d = *pf.decl;
    for (const Access& a : d.reads) {
        switch (a.kind) {
            case Access::Kind::celltype:
            case Access::Kind::force:
            case Access::Kind::param:
            case Access::Kind::field: break;
            case Access::Kind::local:
                if (a.set == set && (a.name == "rho" || a.name == "prescribed")) break;
                if (a.set != set && scalar_moment(plan, a)) break;
                refuse(m, d, a, "declares a read of");
            default: refuse(m, d, a, "declares a read of");
        }
    }
    for (const Access& a : d.writes) {
        if (a.kind == Access::Kind::force) continue;
        if (a.kind == Access::Kind::local && a.set == set && (a.name == "rho" || a.name == "u" || a.name == "prescribed")) continue;
        refuse(m, d, a, "declares a write of");
    }
}

bool writes_prescribed(const FragmentDecl& d, const std::string& set) {
    return std::any_of(d.writes.begin(), d.writes.end(), [&](const Access& a) { return a.kind == Access::Kind::local && a.set == set && a.name == "prescribed"; });
}

std::string element_ld(const std::string& cell, int a, const std::string& n) {
    return "(ulong)" + std::to_string(a) + " * " + n + "ul + " + cell;
}

}

bool has_prepare(const ProgramPlan& plan, const std::string& set) {
    const auto it = plan.sets.find(set);
    if (it == plan.sets.end() || !it->second.hydro) return false;
    const SetPlan& sp = it->second;
    return std::any_of(plan.active.modules.begin(), plan.active.modules.end(), [&](const Module* m) {
        return m->generator && *m->generator == sp.generator &&
               std::any_of(m->passes.begin(), m->passes.end(), [&](const PassDecl& p) { return p.name == "prepare" && pass_selected(plan.active, p); });
    });
}

std::vector<PlacedFragment> prepare_fragments(const ProgramPlan& plan, const std::string& set) {
    std::vector<PlacedFragment> out;
    for (const KernelPlan& kp : plan.kernels) {
        if (std::find(kp.sets.begin(), kp.sets.end(), set) == kp.sets.end()) continue;
        for (const StageGroup& g : kp.stages[static_cast<std::size_t>(Stage::moments) - 1])
            for (const PlacedFragment& pf : g.fragments)
                if (pf.decl->set == set && writes_prescribed(*pf.decl, set)) out.push_back(pf);
        for (const StageGroup& g : kp.stages[static_cast<std::size_t>(Stage::force) - 1])
            for (const PlacedFragment& pf : g.fragments) out.push_back(pf);
        break;
    }
    for (const PlacedFragment& pf : out) check_access(plan, pf, set);
    return out;
}

KernelInfo emit_prepare_kernel(Emitter& e, const ProgramPlan& plan, const KernelFrontEnd& fe, const std::string& set) {
    const std::vector<PlacedFragment> frags = prepare_fragments(plan, set);
    const std::size_t dim = static_cast<std::size_t>(plan.sets.at(set).lat->dim);

    KernelPlan kp;
    kp.name = "prepare_" + set;
    kp.instance = "prepare";
    kp.force = true;
    std::set<std::string> fields = {"rho", "u"};
    for (const PlacedFragment& pf : frags)
        for (const Access& a : pf.decl->reads) {
            if (a.kind == Access::Kind::param && std::find(kp.params.begin(), kp.params.end(), a.name) == kp.params.end()) kp.params.push_back(a.name);
            if (a.kind == Access::Kind::field) fields.insert(a.name);
            if (a.kind == Access::Kind::local && a.set != set) fields.insert(a.name);
        }
    kp.fields.assign(fields.begin(), fields.end());
    kp.fields_written = {"u"};

    KernelInfo info = fe.signature(kp, plan);
    info.shape = plan.config.shape;
    info.role = KernelRole::pass;

    std::vector<std::string> texts;
    for (const PlacedFragment& pf : frags) {
        const FragmentDecl& d = *pf.decl;
        const auto it = d.file ? pf.module->fragment_text.find(*d.file) : pf.module->fragment_text.end();
        if (it == pf.module->fragment_text.end())
            throw AssemblyError(ErrorCode::E_ACCESS_FORM, "CORE-35", pf.module->name, d.pos,
                                "fragment '" + d.id + "' is generated, and the preparation of the state at time 0 can only emit fragments that have a file");
        texts.push_back(normalise_fragment_text(it->second));
    }

    e.section("framework", "kernel");
    e.line("/* ==== kernel " + kp.name + " ==== */");
    e.section("framework", "locals");
    fe.emit_param_struct(e, kp, info);
    e.section("framework", "kernel_head");
    fe.emit_kernel_head(e, kp, info);
    e.section("framework", "kernel");
    e.indent(1);
    e.line("const celltype_t celltype = FIELD_READ(celltype, n);");
    e.line("if (!" + set + "_is_updated(celltype)) return;");
    e.line("struct locals_" + set + " " + set + ";");
    e.line(set + ".prescribed = false;");
    e.line(set + ".rho = FIELD_READ(rho, n);");
    std::set<std::string> scalar_sets, scalar_read;
    for (const PlacedFragment& pf : frags)
        for (const Access& a : pf.decl->reads)
            if (a.kind == Access::Kind::local && a.set != set && scalar_read.insert(a.text).second) {
                if (scalar_sets.insert(a.set).second) e.line("struct locals_" + a.set + " " + a.set + ";");
                e.line(a.set + "." + a.name + " = FIELD_READ(" + a.name + ", n);");
            }
    bool any_prescribed = false;
    for (std::size_t i = 0; i < frags.size(); ++i)
        if (frags[i].decl->stage == Stage::moments) {
            emit_text_fragment(e, frags[i], texts[i]);
            any_prescribed = true;
        }
    if (any_prescribed) e.line("if (" + set + ".prescribed) return;");
    e.line("float F[3] = { 0.0f, 0.0f, 0.0f };");
    for (std::size_t i = 0; i < frags.size(); ++i)
        if (frags[i].decl->stage == Stage::force) emit_text_fragment(e, frags[i], texts[i]);
    const std::string np = std::to_string(plan.config.block.cells_padded());
    for (std::size_t a = 0; a < dim; ++a) {
        const std::string addr = element_ld("(ulong)n", static_cast<int>(a), np);
        e.line("fld_u_st(fld_u, " + addr + ", fld_u_ld(fld_u, " + addr + ") - F[" + std::to_string(a) + "] / (2.0f * " + set + ".rho));");
    }
    e.indent(-1);
    e.line("}");
    return info;
}

}
