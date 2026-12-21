#include <algorithm>

#include "base/error.hpp"
#include "model/assembler/internal.hpp"
#include "model/assembler/locals.hpp"
#include "model/assembler/stage.hpp"
#include "model/lattice/lattice.hpp"

namespace turbolbm::model {

std::string normalise_fragment_text(std::string text) {
    std::string out;
    out.reserve(text.size());
    for (std::size_t i = 0; i < text.size(); ++i) {
        if (text[i] == '\r' && i + 1 < text.size() && text[i + 1] == '\n') continue;
        out += text[i];
    }
    if (!out.empty() && out.back() == '\n') out.pop_back();
    return out;
}

namespace {

bool contains_name(const std::vector<std::string>& v, const std::string& s) { return std::find(v.begin(), v.end(), s) != v.end(); }

void build_sets(ProgramPlan& plan, PlanExtra& x) {
    const Lattice* first = nullptr;
    const SetDecl* first_decl = nullptr;
    const bool any_hydro = std::any_of(plan.active.capabilities.begin(), plan.active.capabilities.end(), [](const std::string& c) { return c.rfind("velocity:", 0) == 0; });
    for (const Module* m : plan.active.modules)
        for (const SetDecl& s : m->sets) {
            SetPlan sp;
            sp.decl = &s;
            sp.owner = m;
            sp.lat = &turbolbm::lattice(s.lattice);
            const auto st = plan.config.storage.find(s.name);
            sp.storage = st != plan.config.storage.end() ? st->second : s.elem;
            sp.hydro = plan.active.provides("velocity:" + s.name);
            if (lattice_kind(*sp.lat) == LatticeKind::scalar || (!sp.hydro && any_hydro)) {
            } else if (first == nullptr) {
                first = sp.lat;
                first_decl = &s;
            } else if (sp.lat->name != first->name) {
                throw AssemblyError(ErrorCode::E_CONFLICT, "A.3", m->name, s.pos,
                                    "set '" + s.name + "' uses lattice '" + std::string(sp.lat->name) + "' but set '" +
                                        first_decl->name + "' uses '" + std::string(first->name) + "'; one lattice per program");
            }
            plan.sets.emplace(s.name, std::move(sp));
        }
    for (const Module* m : plan.active.modules)
        for (const FragmentDecl& f : m->fragments) x.owner[&f] = m;
}

std::vector<FusedInstance> instances_of(const ProgramPlan& plan) {
    if (!plan.config.instances.empty()) return plan.config.instances;
    FusedInstance main;
    main.name = "main";
    for (const Module* m : plan.active.modules)
        for (const SetDecl& s : m->sets) main.sets.push_back(s.name);
    return {main};
}

void check_set_names(const ProgramPlan& plan, const PlanExtra& x, const std::vector<FusedInstance>& instances) {
    for (const FusedInstance& inst : instances)
        if (inst.name == "init" || inst.name == "prepare" || inst.name == "view" || inst.name == "wall_adjacent_tag")
            throw AssemblyError(ErrorCode::E_CONFLICT, "ARCH-39", inst.name, SrcPos{},
                                "instance name '" + inst.name + "' is reserved for the kernels of the program tail (init, prepare, view, wall_adjacent_tag)");
    for (const FusedInstance& inst : instances)
        for (const std::string& s : inst.sets)
            if (plan.sets.find(s) == plan.sets.end())
                throw AssemblyError(ErrorCode::E_UNKNOWN_NAME, "ARCH-39", inst.name, SrcPos{},
                                    "instance '" + inst.name + "' names set '" + s + "', which no enabled module declares");
    for (int st = 1; st <= 12; ++st)
        for (const FragmentDecl* d : plan.active.fragments(static_cast<Stage>(st)))
            if (!d->set.empty() && plan.sets.find(d->set) == plan.sets.end()) {
                const Module& m = *x.owner.at(d);
                throw AssemblyError(ErrorCode::E_UNKNOWN_NAME, "ARCH-39", m.name, d->pos,
                                    "fragment '" + d->id + "' names set '" + d->set + "', which no enabled module declares");
            }
}

KernelPlan make_kernel(const ProgramPlan& plan, const PlanExtra& x, const FusedInstance& inst, Flavour fl, const FlavourRule& rule,
                       const std::array<std::vector<const FragmentDecl*>, 12>& selected) {
    KernelPlan kp;
    kp.name = "fused_" + inst.name + "_" + rule.suffix;
    kp.instance = inst.name;
    kp.flavour = fl;
    kp.rule = rule;
    kp.sets = inst.sets;
    const bool any_hydro = std::any_of(inst.sets.begin(), inst.sets.end(), [&](const std::string& s) { return plan.sets.at(s).hydro; });
    for (int st = 1; st <= static_cast<int>(rule.last); ++st) {
        std::vector<StageGroup> groups;
        for (const std::string& s : inst.sets) groups.push_back(StageGroup{s, {}});
        groups.push_back(StageGroup{"", {}});
        for (const FragmentDecl* d : selected[static_cast<std::size_t>(st - 1)]) {
            if (!d->flavours.test(static_cast<std::size_t>(fl))) continue;
            if (d->set.empty() && !any_hydro) continue;
            if (!d->set.empty() && !contains_name(inst.sets, d->set)) continue;
            for (StageGroup& g : groups)
                if (g.set == d->set) {
                    g.fragments.push_back(PlacedFragment{x.owner.at(d), d});
                    break;
                }
        }
        groups.erase(std::remove_if(groups.begin(), groups.end(), [](const StageGroup& g) { return g.fragments.empty(); }), groups.end());
        kp.stages[static_cast<std::size_t>(st - 1)] = std::move(groups);
    }
    return kp;
}

void collect_scalar_moments(const ProgramPlan& plan, PlanExtra& x) {
    static const std::set<std::string> base = {"update", "pop", "feq", "omega"};
    for (const KernelPlan& kp : plan.kernels)
        for (const StageGroup& g : kp.stages[static_cast<std::size_t>(Stage::moments) - 1])
            for (const PlacedFragment& pf : g.fragments)
                for (const Access& a : pf.decl->writes) {
                    if (a.kind != Access::Kind::local || plan.sets.count(a.set) == 0 || base.count(a.name) != 0) continue;
                    if (plan.sets.at(a.set).hydro && a.name != "p") continue;
                    auto& v = x.scalar_moments[a.set];
                    if (!contains_name(v, a.name)) v.push_back(a.name);
                }
}

void resolve_generators(ProgramPlan& plan, PlanExtra& x, const AssemblerHooks& hooks) {
    for (const FragmentDecl* d : plan.active.fragments(Stage::load)) {
        const Module* m = x.owner.at(d);
        if (!d->set.empty() && x.loader.find(d->set) == x.loader.end()) x.loader[d->set] = m;
    }
    for (const std::string& name : x.used_sets) {
        SetPlan& sp = plan.sets.at(name);
        const auto ov = plan.config.streaming.find(name);
        const Module* lm = x.loader.count(name) ? x.loader.at(name) : sp.owner;
        if (ov != plan.config.streaming.end()) sp.generator = ov->second;
        else if (lm->generator) sp.generator = *lm->generator;
        sp.streaming = hooks.streaming ? hooks.streaming(sp.generator) : nullptr;
        if (sp.streaming == nullptr)
            throw AssemblyError(ErrorCode::E_UNKNOWN_GENERATOR, "A.3", lm->name, sp.decl->pos,
                                "unknown streaming generator '" + sp.generator + "' for set '" + name + "'");
    }
    for (const KernelPlan& kp : plan.kernels)
        for (const auto& groups : kp.stages)
            for (const StageGroup& g : groups)
                for (const PlacedFragment& pf : g.fragments) {
                    const FragmentDecl& d = *pf.decl;
                    if (d.file || !pf.module->generator) continue;
                    if (is_streaming_module(*pf.module) && is_stream_stage(d.stage)) continue;
                    const FragmentGenerator* gen = hooks.fragments ? hooks.fragments(*pf.module->generator) : nullptr;
                    if (gen == nullptr)
                        throw AssemblyError(ErrorCode::E_UNKNOWN_GENERATOR, "A.3", pf.module->name, d.pos,
                                            "unknown generator '" + *pf.module->generator + "' of fragment '" + d.id + "'");
                }
    for (const Module* m : plan.active.modules)
        for (const PassDecl& p : m->passes) {
            if (!p.generator) continue;
            const PassGenerator* g = hooks.passes ? hooks.passes(*p.generator) : nullptr;
            if (g != nullptr && g->driver_launched() && p.when)
                throw AssemblyError(ErrorCode::E_MANIFEST, "6.1A", m->name, p.pos,
                                    "pass '" + p.name + "' has `when`, but the generator '" + *p.generator + "' is launched by the driver and cannot be selected by a capability");
            if (pass_selected(plan.active, p) && g == nullptr)
                throw AssemblyError(ErrorCode::E_UNKNOWN_GENERATOR, "6.1A", m->name, p.pos,
                                    "unknown generator '" + *p.generator + "' of pass '" + p.name + "'");
        }
}

void refuse_thermal_combinations(const ProgramPlan& plan) {
    const auto scalar = std::find_if(plan.sets.begin(), plan.sets.end(), [&](const auto& kv) { return lattice_kind(*kv.second.lat) == LatticeKind::scalar || !scalar_moment_field(plan, kv.first).empty(); });
    if (scalar == plan.sets.end()) return;
    if (plan.config.wall == WallMode::implicit)
        throw turbolbm::Error(turbolbm::ErrorKind::Configuration, "EXT-37: the thermal set '" + scalar->first + "' needs the wall mode one_step; reflect = implicit is rejected when the thermal module is enabled");
}

}

std::string scalar_moment_field(const ProgramPlan& plan, const std::string& set) {
    const auto sp = plan.sets.find(set);
    if (sp == plan.sets.end() || sp->second.hydro) return "";
    if (lattice_kind(*sp->second.lat) != LatticeKind::scalar) {
        bool lent = false;
        for (const Module* m : plan.active.modules)
            for (const PassDecl& q : m->passes) lent = lent || q.name == "init_" + set;
        if (!lent) return "";
    }
    static const std::set<std::string> base = {"update", "pop", "feq", "omega"};
    for (const Module* m : plan.active.modules)
        for (const FragmentDecl& f : m->fragments) {
            if (f.stage != Stage::moments || f.set != set) continue;
            for (const Access& w : f.writes)
                if (w.kind == Access::Kind::local && w.set == set && base.count(w.name) == 0 && plan.registry.fields.find(w.name) != nullptr) return w.name;
        }
    return "";
}

bool is_scalar_moment_field(const ProgramPlan& plan, const std::string& name) {
    for (const auto& kv : plan.sets)
        if (scalar_moment_field(plan, kv.first) == name) return true;
    return false;
}

void build_plan(const ModuleRegistry&, const AssemblerHooks& hooks, ProgramPlan& plan, PlanExtra& x) {
    build_sets(plan, x);
    refuse_thermal_combinations(plan);
    const std::vector<FusedInstance> instances = instances_of(plan);
    check_set_names(plan, x, instances);
    check_exclusive(plan, x);

    if (hooks.front == nullptr) throw turbolbm::Error(turbolbm::ErrorKind::Internal, "assemble_with: no kernel front end in the hooks");
    std::array<std::vector<const FragmentDecl*>, 12> selected;
    for (int st = 1; st <= 12; ++st) selected[static_cast<std::size_t>(st - 1)] = plan.active.fragments(static_cast<Stage>(st));
    std::vector<Flavour> flavours = plan.config.flavours;
    if (flavours.empty()) flavours = {Flavour::lean, Flavour::writing};
    for (const FusedInstance& inst : instances)
        for (const Flavour fl : flavours) {
            const FlavourRule rule = hooks.front->flavour(fl, plan);
            plan.kernels.push_back(make_kernel(plan, x, inst, fl, rule, selected));
            for (const std::string& s : inst.sets)
                if (!contains_name(x.used_sets, s)) x.used_sets.push_back(s);
        }
    collect_scalar_moments(plan, x);
    check_write_rules(plan, x);
    for (const KernelPlan& kp : plan.kernels) check_providers(plan, kp, x);
    resolve_generators(plan, x, hooks);
}

void fill_usage(ProgramPlan& plan, PlanExtra&) {
    for (KernelPlan& kp : plan.kernels) {
        kp.params.clear();
        kp.fields.clear();
        kp.fields_written.clear();
        kp.force = false;
        std::set<std::string> fields;
        for (const auto& groups : kp.stages)
            for (const StageGroup& g : groups)
                for (const PlacedFragment& pf : g.fragments) {
                    for (const Access& a : pf.decl->reads) {
                        if (a.kind == Access::Kind::param && !contains_name(kp.params, a.name)) kp.params.push_back(a.name);
                        if (a.kind == Access::Kind::field) fields.insert(a.name);
                    }
                    for (const Access& a : pf.decl->writes) {
                        if (a.kind == Access::Kind::force) kp.force = true;
                        if (a.kind == Access::Kind::field) {
                            fields.insert(a.name);
                            kp.fields_written.insert(a.name);
                        }
                    }
                }
        kp.fields.assign(fields.begin(), fields.end());
    }
}

}
