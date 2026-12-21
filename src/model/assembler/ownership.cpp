#include <algorithm>
#include <functional>
#include <map>
#include <set>

#include "model/assembler/access.hpp"
#include "model/assembler/access_util.hpp"
#include "model/assembler/module_pass.hpp"
#include "model/assembler/stage.hpp"
#include "model/program/prepare.hpp"

namespace turbolbm::model {

namespace {

CellClass make_class(CellClass::Op op, std::vector<CellClass> args = {}) {
    CellClass c;
    c.op = op;
    c.args = std::move(args);
    return c;
}

void collect_groups(const CellClass& c, std::set<std::string>& out) {
    if (c.op == CellClass::Op::atom) out.insert(c.group);
    for (const CellClass& a : c.args) collect_groups(a, out);
}

struct Env {
    const ModuleRegistry& reg;
    const ProgramPlan& plan;
    const PlanExtra& x;
    ClassScope scope;
    std::map<std::string, CellClass> updated_cache;

    Env(const ModuleRegistry& r, const ProgramPlan& p, const PlanExtra& e)
        : reg(r), plan(p), x(e), scope{r, p.registry.celltypes, p.registry.kinds} {}

    const CellClass& updated(const std::string& set) {
        auto it = updated_cache.find(set);
        if (it == updated_cache.end()) it = updated_cache.emplace(set, parse_class("updated(" + set + ")", scope, "", SrcPos{})).first;
        return it->second;
    }

    const FieldSpec* field_of(const Access& a, const Module& m, const std::string& owner, bool strict, std::string& name) const {
        if (a.kind == Access::Kind::celltype) {
            name = "celltype";
            return plan.registry.fields.find("celltype");
        }
        if (a.kind != Access::Kind::field) return nullptr;
        name = a.name;
        const FieldSpec* f = plan.registry.fields.find(a.name);
        if (f == nullptr && !a.part.empty())
            if (const FieldSpec* r = plan.registry.fields.find(a.name + ":" + a.part); r != nullptr && r->kind == FieldKind::lagrangian) {
                name = a.name + ":" + a.part;
                return r;
            }
        if (f == nullptr && strict)
            throw AssemblyError(ErrorCode::E_UNKNOWN_NAME, "ARCH-4", m.name, a.pos, owner + " declares field '" + a.name + "', which is not in the field registry");
        if (f != nullptr && f->kind == FieldKind::ddf) return nullptr;
        return f;
    }

    static std::string part_of(const Access& a, const std::string& field) { return field == a.name + ":" + a.part && !a.part.empty() ? std::string() : a.part; }

    CellClass write_class(const CellClass& base, const std::string& field) {
        if (const std::vector<std::string> core = core_input_classes(plan.active, field); !core.empty()) {
            std::vector<CellClass> inputs;
            for (const std::string& text : core) inputs.push_back(parse_class(text, scope, "", SrcPos{}));
            CellClass in = inputs.size() == 1 ? inputs[0] : make_class(CellClass::Op::or_, std::move(inputs));
            return make_class(CellClass::Op::and_, {base, make_class(CellClass::Op::not_, {std::move(in)})});
        }
        for (const Module* m : plan.active.modules)
            for (const FieldDecl& fd : m->fields) {
                if (fd.name != field) continue;
                std::vector<CellClass> inputs;
                for (const auto& [text, use] : fd.classes)
                    if (use == ClassUse::input) inputs.push_back(parse_class(text, scope, m->name, fd.pos));
                if (inputs.empty()) return base;
                CellClass in = inputs.size() == 1 ? inputs[0] : make_class(CellClass::Op::or_, std::move(inputs));
                return make_class(CellClass::Op::and_, {base, make_class(CellClass::Op::not_, {std::move(in)})});
            }
        return base;
    }

    CellClass use_classes(const UseDecl& u, const Module& m) {
        if (u.classes.empty()) return make_class(CellClass::Op::all);
        std::vector<CellClass> v;
        for (const std::string& c : u.classes) v.push_back(parse_class(c, scope, m.name, u.pos));
        return v.size() == 1 ? v[0] : make_class(CellClass::Op::or_, std::move(v));
    }
};

FieldUse make_use(const std::string& field, const std::string& part, bool write, Stencil where, CellClass classes, DeclRef decl) {
    FieldUse u;
    u.field = field;
    u.part = part;
    u.write = write;
    u.where = std::move(where);
    u.classes = std::move(classes);
    u.decl = std::move(decl);
    return u;
}

void add_reads(Env& env, PassAccess& pa, const Module& m, const std::vector<Access>& reads, const std::vector<Access>& writes,
               const std::function<bool(const UseDecl&)>& names, const std::string& owner, bool strict, std::set<const UseDecl*>& emitted) {
    const auto emit_use = [&](const UseDecl& u, const std::string& part) {
        if (!emitted.insert(&u).second) return;
        pa.uses.push_back(make_use(u.field, u.part.empty() ? part : u.part, false, parse_stencil(u, env.plan, m.name), env.use_classes(u, m),
                                   DeclRef{m.name, "[[uses]]", u.field + (u.part.empty() ? "" : ":" + u.part), u.pos}));
    };
    for (const Access& a : reads) {
        std::string field;
        if (env.field_of(a, m, owner, strict, field) == nullptr) continue;
        bool any = false;
        for (const UseDecl& u : m.uses)
            if (u.field == field && part_compat(a.part, u.part) && names(u)) {
                any = true;
                emit_use(u, a.part);
            }
        if (!any) pa.uses.push_back(make_use(field, Env::part_of(a, field), false, Stencil{}, make_class(CellClass::Op::all), DeclRef{m.name, owner, a.text, a.pos}));
    }
    for (const Access& a : writes) {
        std::string field;
        if (env.field_of(a, m, owner, false, field) == nullptr) continue;
        const FieldSpec* fs = env.plan.registry.fields.find(field);
        const bool sum = fs != nullptr && fs->halo == HaloMode::sum;
        for (const UseDecl& u : m.uses) {
            if (u.field != field || !part_compat(a.part, u.part) || !names(u)) continue;
            if (!sum) {
                emit_use(u, a.part);
            } else if (emitted.insert(&u).second) {
                pa.uses.push_back(make_use(u.field, u.part.empty() ? a.part : u.part, true, parse_stencil(u, env.plan, m.name), env.use_classes(u, m),
                                           DeclRef{m.name, "[[uses]]", u.field + (u.part.empty() ? "" : ":" + u.part), u.pos}));
            }
        }
    }
}

void add_writes(Env& env, PassAccess& pa, const Module& m, const std::vector<Access>& writes, const CellClass& base, const std::string& owner, bool strict,
                bool framework = false) {
    for (const Access& a : writes) {
        std::string field;
        if (framework && a.kind == Access::Kind::field) {
            const FieldSpec* pop = env.plan.registry.fields.find(a.name);
            if (pop != nullptr && pop->kind == FieldKind::ddf) {
                pa.uses.push_back(make_use(a.name, a.part, true, Stencil{}, base, DeclRef{m.name, owner, a.text, a.pos}));
                continue;
            }
        }
        if (a.kind == Access::Kind::celltype_out) field = "celltype";
        else if (env.field_of(a, m, owner, strict, field) == nullptr) continue;
        pa.uses.push_back(make_use(field, Env::part_of(a, field), true, Stencil{}, framework ? base : env.write_class(base, field), DeclRef{m.name, owner, a.text, a.pos}));
    }
}

Stencil lattice_stencil(Env& env, const std::string& set, const Module& m) {
    UseDecl u;
    u.where = "lattice(" + set + ")";
    return parse_stencil(u, env.plan, m.name);
}

void implicit_kind_reads(Env& env, PassAccess& pa, const Module& m, const std::string& set, const SrcPos& pos) {
    for (const SetKinds& k : env.plan.registry.kinds) {
        if (k.set != set) continue;
        std::vector<std::string> groups;
        for (const auto* list : {&k.wall_like, &k.skipped})
            for (const CellCondition& c : *list)
                if (env.plan.registry.celltypes.find(c.group) != nullptr && std::find(groups.begin(), groups.end(), c.group) == groups.end()) groups.push_back(c.group);
        for (const std::string& g : groups)
            pa.uses.push_back(make_use("celltype", g, false, lattice_stencil(env, set, m), make_class(CellClass::Op::all), DeclRef{m.name, "generated", "celltype:" + g, pos}));
    }
}

bool generator_set(const Env& env, const std::string& set, const char* generator) {
    const auto it = env.plan.sets.find(set);
    return it != env.plan.sets.end() && it->second.generator == generator;
}

bool inplace_set(const Env& env, const std::string& set) { return generator_set(env, set, "streaming.inplace"); }

bool two_array_set(const Env& env, const std::string& set) { return generator_set(env, set, "streaming.two_array"); }

void fused_fragment(Env& env, PassAccess& pa, const KernelPlan& kp, const PlacedFragment& pf, std::set<const UseDecl*>& emitted) {
    const Module& m = *pf.module;
    const FragmentDecl& d = *pf.decl;
    CellClass base;
    if (!d.set.empty()) {
        base = env.updated(d.set);
    } else {
        std::vector<CellClass> v;
        for (const std::string& s : kp.sets) v.push_back(env.updated(s));
        base = v.size() == 1 ? v[0] : make_class(CellClass::Op::or_, std::move(v));
    }
    const std::string owner = "fragment " + d.id;
    add_writes(env, pa, m, d.writes, base, owner, false);
    add_reads(env, pa, m, d.reads, d.writes, [&](const UseDecl& u) { return use_names_fragment(m, u, d); }, owner, false, emitted);
    if (d.stage == Stage::store && !d.file && is_streaming_module(m) && env.plan.config.wall == WallMode::one_step && inplace_set(env, d.set))
        implicit_kind_reads(env, pa, m, d.set, d.pos);
    if (d.stage == Stage::load && !d.file && is_streaming_module(m) && two_array_set(env, d.set)) implicit_kind_reads(env, pa, m, d.set, d.pos);
}

PassAccess make_pass(Env& env, const Module& m, const PassDecl& p) {
    PassAccess pa;
    pa.name = p.name;
    pa.module = &m;
    pa.order_independent = p.order_independent;
    pa.phases = p.phases;
    pa.after = p.after;
    pa.before = p.before;
    pa.domain = parse_domain(p.domain, env.scope, m.name, p.pos);
    if (p.write_in_from) {
        const bool writes_in = std::any_of(p.writes.begin(), p.writes.end(), [&](const Access& a) {
            return a.kind == Access::Kind::field && env.plan.sets.count(a.name) != 0 && a.part == "incoming";
        });
        if (!writes_in)
            throw AssemblyError(ErrorCode::E_MANIFEST, "ARCH-32", m.name, p.pos, "pass '" + p.name + "': the key `write_in_from` is only for a pass that writes a population view spelled '<set>:incoming' (a write spelled without a part is not enough)");
        pa.write_in_from = parse_class(*p.write_in_from, env.scope, m.name, p.pos);
    }
    for (const std::string& f : p.initialises) {
        const FieldSpec* fs = env.plan.registry.fields.find(f);
        if (fs == nullptr || fs->persistence != Persistence::derived)
            throw AssemblyError(ErrorCode::E_MANIFEST, "FS-54", m.name, p.pos, "pass '" + p.name + "': `initialises` names '" + f + "', which is not a derived field of the model");
    }
    const std::string owner = "pass " + p.name;
    for (const auto* list : {&p.reads, &p.writes})
        for (const Access& a : *list)
            if (a.kind == Access::Kind::local || a.kind == Access::Kind::force || a.kind == Access::Kind::nb || a.kind == Access::Kind::celltype_out)
                throw AssemblyError(ErrorCode::E_ACCESS_FORM, "ARCH-42", m.name, a.pos,
                                    "pass '" + p.name + "' declares '" + a.text + "': a pass reads and writes fields and celltype only (no locals, F, nb or celltype_out)");
    if (p.generator) pa.generator = *p.generator;
    add_writes(env, pa, m, p.writes, pa.domain, owner, true, p.generator.has_value());
    std::set<const UseDecl*> emitted;
    add_reads(env, pa, m, p.reads, p.writes, [&](const UseDecl& u) { return use_names_pass(m, u, p); }, owner, true, emitted);
    if (m.generator && (*m.generator == "streaming.inplace" || *m.generator == "streaming.two_array") && (p.name == "wall_adjacent_tag" || p.name == "init" || p.name == "prepare"))
        for (const std::string& s : env.x.used_sets) {
            if (*m.generator == "streaming.inplace" ? !inplace_set(env, s) : !two_array_set(env, s)) continue;
            if (p.name == "init" && (lattice_kind(*env.plan.sets.at(s).lat) == LatticeKind::scalar || !scalar_moment_field(env.plan, s).empty())) continue;
            if (p.name == "prepare") {
                if (!env.plan.sets.at(s).hydro) continue;
                std::set<std::string> done;
                for (const Access& a : p.reads) done.insert(a.name);
                for (const PlacedFragment& pf : prepare_fragments(env.plan, s))
                    for (const Access& a : pf.decl->reads) {
                        if (a.kind == Access::Kind::field && done.insert(a.name).second && env.plan.registry.fields.find(a.name) != nullptr)
                            pa.uses.push_back(make_use(a.name, "", false, Stencil{}, make_class(CellClass::Op::all), DeclRef{m.name, "generated", a.name, p.pos}));
                        if (a.kind == Access::Kind::local && a.set != s && done.insert(a.name).second && env.plan.registry.fields.find(a.name) != nullptr)
                            pa.uses.push_back(make_use(a.name, "", false, Stencil{}, make_class(CellClass::Op::all), DeclRef{m.name, "generated", a.name, p.pos}));
                    }
            } else if (p.name == "wall_adjacent_tag") {
                implicit_kind_reads(env, pa, m, s, p.pos);
            } else {
                implicit_kind_reads(env, pa, m, s, p.pos);
                for (const char* f : {"rho", "u"})
                    if (env.plan.registry.fields.find(f) != nullptr)
                        pa.uses.push_back(make_use(f, "", false, lattice_stencil(env, s, m), make_class(CellClass::Op::all), DeclRef{m.name, "generated", f, p.pos}));
            }
        }
    return pa;
}

std::string describe(const FieldUse& u) {
    std::string s = u.decl.module + " " + u.decl.owner + (u.write ? " writes '" : " reads '") + u.decl.text + "'";
    if (u.where.neighbours) s += " at " + u.where.text;
    if (u.classes.op != CellClass::Op::all) s += " in " + to_text(u.classes);
    return s + " (" + u.decl.pos.file + ":" + std::to_string(u.decl.pos.line) + ")";
}

std::string witness_suffix(const std::string& w) {
    if (w == "every cell") return "; for example at every cell";
    if (w == "undecided") return "; the classes name more than 65536 value combinations, so they are treated as overlapping";
    return "; for example at a cell with " + w;
}

std::string part_text(const std::string& field, const std::string& part) { return part.empty() ? field : field + ":" + part; }

}

std::vector<PassAccess> pass_accesses(const ModuleRegistry& reg, const ProgramPlan& plan, const PlanExtra& x) {
    Env env(reg, plan, x);
    std::vector<PassAccess> out;
    std::vector<std::string> instances;
    for (const KernelPlan& kp : plan.kernels)
        if (std::find(instances.begin(), instances.end(), kp.instance) == instances.end()) instances.push_back(kp.instance);
    for (const std::string& name : instances) {
        PassAccess pa;
        pa.name = name;
        pa.fused = true;
        pa.domain = make_class(CellClass::Op::all);
        std::set<const FragmentDecl*> seen;
        std::set<const UseDecl*> emitted;
        for (const KernelPlan& kp : plan.kernels) {
            if (kp.instance != name) continue;
            for (const auto& groups : kp.stages)
                for (const StageGroup& g : groups)
                    for (const PlacedFragment& pf : g.fragments)
                        if (seen.insert(pf.decl).second) fused_fragment(env, pa, kp, pf, emitted);
        }
        out.push_back(std::move(pa));
    }
    for (const Module* m : plan.active.modules)
        for (const PassDecl& p : m->passes)
            if (pass_selected(plan.active, p)) out.push_back(make_pass(env, *m, p));
    return out;
}

void check_ownership(const std::vector<PassAccess>& passes, const ProgramPlan& plan) {
    const std::size_t n = passes.size();
    std::vector<std::vector<bool>> unordered(n, std::vector<bool>(n, false));
    const auto names = [](const PassAccess& q, const std::string& s) {
        return s == q.name || (s == "fused" && q.fused) || (q.module != nullptr && (s == q.module->name || s == q.module->name + "/" + q.name));
    };
    for (const PassPhase ph : {PassPhase::finalise, PassPhase::step, PassPhase::geometry}) {
        std::vector<bool> in(n, false);
        for (std::size_t i = 0; i < n; ++i)
            in[i] = passes[i].fused ? ph == PassPhase::step : std::find(passes[i].phases.begin(), passes[i].phases.end(), ph) != passes[i].phases.end();
        std::vector<std::vector<bool>> before(n, std::vector<bool>(n, false));
        std::vector<std::size_t> fused;
        for (std::size_t i = 0; i < n; ++i)
            if (in[i] && passes[i].fused) fused.push_back(i);
        for (std::size_t a = 0; a < fused.size(); ++a)
            for (std::size_t b = a + 1; b < fused.size(); ++b) before[fused[a]][fused[b]] = true;
        for (std::size_t p = 0; p < n; ++p)
            for (std::size_t q = 0; q < n; ++q) {
                if (p == q || !in[p] || !in[q]) continue;
                for (const std::string& s : passes[p].after)
                    if (names(passes[q], s)) before[q][p] = true;
                for (const std::string& s : passes[p].before)
                    if (names(passes[q], s)) before[p][q] = true;
            }
        for (std::size_t k = 0; k < n; ++k)
            for (std::size_t i = 0; i < n; ++i)
                if (before[i][k])
                    for (std::size_t j = 0; j < n; ++j)
                        if (before[k][j]) before[i][j] = true;
        for (std::size_t i = 0; i < n; ++i)
            for (std::size_t j = 0; j < n; ++j)
                if (i != j && in[i] && in[j] && before[i][j] == before[j][i]) unordered[i][j] = true;
    }

    for (std::size_t j = 1; j < n; ++j)
        for (std::size_t i = 0; i < j; ++i) {
            if (!unordered[i][j]) continue;
            for (const FieldUse& wb : passes[j].uses) {
                if (!wb.write) continue;
                for (const FieldUse& wa : passes[i].uses) {
                    if (!wa.write || wa.field != wb.field || !part_compat(wa.part, wb.part)) continue;
                    const auto w = overlap(wa.classes, wb.classes, plan.registry.celltypes);
                    if (!w) continue;
                    throw AssemblyError(ErrorCode::E_TWO_WRITERS, "ARCH-35", wb.decl.module, wb.decl.pos,
                                        "'" + part_text(wb.field, wb.part) + "' is written by pass '" + passes[i].name + "' and by pass '" + passes[j].name +
                                            "' with no declared order (after / before): " + describe(wa) + "; " + describe(wb) + witness_suffix(*w));
                }
            }
        }
}

void check_races(const std::vector<PassAccess>& passes, const ProgramPlan& plan) {
    const auto module_index = [&](const std::string& name) {
        for (std::size_t i = 0; i < plan.active.modules.size(); ++i)
            if (plan.active.modules[i]->name == name) return i;
        return plan.active.modules.size();
    };
    for (const PassAccess& pa : passes) {
        if (pa.order_independent) continue;
        if (pa.module != nullptr && !pa.fused && pa.generator.empty())
            for (const PassDecl& d : pa.module->passes) {
                if (d.name != pa.name || !pass_selected(plan.active, d) || !pass_has_text(*pa.module, d)) continue;
                for (const Access& w : d.writes)
                    for (const Access& r : d.reads) {
                        if (w.kind != Access::Kind::field || r.kind != Access::Kind::field || w.name != r.name || plan.sets.count(w.name) == 0) continue;
                        const bool w_in = w.part == "incoming" || w.part.empty(), w_out = w.part == "outgoing" || w.part.empty();
                        const bool r_in = r.part == "incoming" || r.part.empty(), r_out = r.part == "outgoing" || r.part.empty();
                        if (w_in && r_out) {
                            std::string why;
                            if (!pa.write_in_from) {
                                why = "the pass declares no `write_in_from`";
                            } else if (const auto wit = overlap(pa.domain, *pa.write_in_from, plan.registry.celltypes)) {
                                why = "`write_in_from` and the domain have a cell in common" + std::string(wit->empty() ? "" : " (" + *wit + ")");
                            } else {
                                std::set<std::string> named;
                                collect_groups(pa.domain, named);
                                collect_groups(*pa.write_in_from, named);
                                for (const FieldUse& c : pa.uses) {
                                    if (!c.write || c.field != "celltype") continue;
                                    for (const std::string& g : named)
                                        if (c.part.empty() || c.part == g) why = "the pass writes the cell-type group '" + g + "' that the domain or `write_in_from` names";
                                }
                            }
                            if (!why.empty())
                                throw AssemblyError(ErrorCode::E_RACE, "ARCH-32", pa.module->name, d.pos,
                                                    "pass '" + pa.name + "': '" + w.text + "' is written and '" + r.text + "' is read in one launch; the incoming slot of a cell is the outgoing slot of its upstream neighbour (" + why +
                                                        "; declare `write_in_from` with a class disjoint from the domain, or order_independent)");
                        }
                        if (w_out && r_in)
                            throw AssemblyError(ErrorCode::E_RACE, "ARCH-32", pa.module->name, d.pos,
                                                "pass '" + pa.name + "': '" + w.text + "' is written and '" + r.text + "' is read in one launch; the outgoing slot of a cell is the incoming slot of its downstream neighbour (declare order_independent only if the values read do not depend on the writes)");
                    }
            }
        for (const FieldUse& r : pa.uses) {
            if (r.write || !r.where.neighbours) continue;
            for (const FieldUse& w : pa.uses) {
                if (!w.write || w.field != r.field || !part_compat(r.part, w.part)) continue;
                const auto key = [&](const FieldUse& u) { return std::make_pair(module_index(u.decl.module), u.decl.pos.line); };
                const FieldUse& later = key(w) > key(r) ? w : r;
                const std::string head = "pass '" + pa.name + "': '" + part_text(r.field, r.part) + "' is read at neighbours (" + r.where.text + ") and written: " +
                                         describe(r) + "; " + describe(w);

                std::set<std::string> named;
                collect_groups(r.classes, named);
                for (const FieldUse& c : pa.uses) {
                    if (!c.write || c.field != "celltype") continue;
                    for (const std::string& g : named)
                        if (c.part.empty() || c.part == g)
                            throw AssemblyError(ErrorCode::E_RACE, "ARCH-32", later.decl.module, later.decl.pos,
                                                head + "; class not stable: the pass writes the cell-type group '" + g + "' that the classes of the read name (" + to_text(r.classes) + "), " + describe(c));
                }
                const auto wit = overlap(r.classes, w.classes, plan.registry.celltypes);
                if (wit) throw AssemblyError(ErrorCode::E_RACE, "ARCH-32", later.decl.module, later.decl.pos, head + witness_suffix(*wit));
            }
        }
    }
}

}
