#include <algorithm>
#include <set>
#include <string>
#include <vector>

#include "model/modules/registry.hpp"
#include "model/program/program.hpp"
#include "model/registry/registry.hpp"
#include "sim/scheduler/graph.hpp"

namespace turbolbm::sim {

namespace {

bool has(const std::vector<std::string>& v, const std::string& s) { return std::find(v.begin(), v.end(), s) != v.end(); }

bool same_class(const std::shared_ptr<const model::CellClass>& a, const std::shared_ptr<const model::CellClass>& b) {
    if (!a || !b) return !a && !b;
    return model::to_text(*a) == model::to_text(*b);
}

void add_unique(std::vector<PartUse>& v, PartUse u) {
    const auto same = [&](const PartUse& x) { return x.field == u.field && x.part == u.part && x.reach == u.reach && same_class(x.cls, u.cls); };
    if (std::none_of(v.begin(), v.end(), same)) v.push_back(std::move(u));
}

void add_text(std::vector<std::string>& v, const std::string& s) {
    if (!has(v, s)) v.push_back(s);
}

std::shared_ptr<const model::CellClass> use_class(const std::set<std::string>& refined, const model::FieldUse& u) {
    if (refined.count(u.field) == 0 || u.classes.op == model::CellClass::Op::all) return nullptr;
    return std::make_shared<const model::CellClass>(u.classes);
}

void collect_uses(const model::PassAccess& rec, PassNode& n, bool with_writes, const std::set<std::string>& refined) {
    for (const model::FieldUse& u : rec.uses) {
        if (u.write) {
            if (with_writes) add_unique(n.writes, {u.field, u.part, u.where.neighbours ? Reach::neighbours : Reach::own, use_class(refined, u)});
        } else if (u.where.neighbours) {
            add_unique(n.reads, {u.field, u.part, Reach::neighbours, use_class(refined, u)});
        }
    }
}

std::shared_ptr<const model::CellClass> written_class(const std::set<std::string>& refined, const model::PassAccess& rec, const std::string& field) {
    if (refined.count(field) == 0) return nullptr;
    std::vector<model::CellClass> v;
    for (const model::FieldUse& u : rec.uses) {
        if (!u.write || u.field != field) continue;
        if (u.classes.op == model::CellClass::Op::all) return nullptr;
        v.push_back(u.classes);
    }
    if (v.empty()) return nullptr;
    if (v.size() == 1) return std::make_shared<const model::CellClass>(std::move(v[0]));
    model::CellClass c;
    c.op = model::CellClass::Op::or_;
    c.args = std::move(v);
    return std::make_shared<const model::CellClass>(std::move(c));
}

void add_slot(std::vector<SlotAccess>& v, const std::string& set, SlotUse use) {
    const auto same = [&](const SlotAccess& s) { return s.set == set && s.use == use; };
    if (std::none_of(v.begin(), v.end(), same)) v.push_back({set, use});
}

void population_slots(const model::PassDecl& d, const std::vector<std::string>& sets, PassNode& n) {
    const auto names_raw = [&](const std::vector<model::Access>& v, const std::string& set) {
        return std::any_of(v.begin(), v.end(), [&](const model::Access& a) {
            return a.kind == model::Access::Kind::field && a.name == set && a.part == "raw";
        });
    };
    for (const bool write : {false, true})
        for (const model::Access& a : write ? d.writes : d.reads) {
            if (a.kind != model::Access::Kind::field || !has(sets, a.name)) continue;
            if (a.part == "raw") {
                if (names_raw(d.reads, a.name) && names_raw(d.writes, a.name)) add_slot(n.slots, a.name, SlotUse::refile);
            } else if (!write) {
                add_slot(n.slots, a.name, SlotUse::load);
            } else {
                add_slot(n.slots, a.name, a.part == "incoming" ? SlotUse::write_in : SlotUse::store);
            }
        }
}

PassNode pass_node(const model::PassAccess& rec, const std::vector<std::string>& sets, const std::set<std::string>& refined, const model::ActiveSet& active) {
    PassNode n;
    n.name = rec.name;
    n.module = rec.module != nullptr ? rec.module->name : "";
    n.phases = rec.phases;
    n.after = rec.after;
    n.before = rec.before;
    collect_uses(rec, n, true, refined);
    const model::PassDecl* decl = nullptr;
    if (rec.module != nullptr)
        for (const model::PassDecl& d : rec.module->passes)
            if (d.name == rec.name && model::pass_selected(active, d)) decl = &d;
    if (decl == nullptr && rec.synthetic) decl = &*rec.synthetic;
    if (decl != nullptr) {
        n.domain = decl->domain;
        n.generated = decl->generator.has_value();
        for (const model::Access& a : decl->reads) n.reads_text.push_back(a.text);
        for (const model::Access& a : decl->writes) n.writes_text.push_back(a.text);
        population_slots(*decl, sets, n);
    }
    return n;
}

std::vector<PassNode> instance_nodes(const model::PassAccess& rec, const std::vector<model::KernelUsage>& kernels, const std::vector<FieldNode>& fields, const std::set<std::string>& refined) {
    std::vector<PassNode> out;
    for (const model::KernelUsage& k : kernels) {
        if (k.instance != rec.name) continue;
        PassNode n;
        n.name = rec.name;
        n.role = PassRole::fused;
        n.flavour = k.flavour;
        n.phases = {};
        n.sets = k.sets;
        collect_uses(rec, n, false, refined);
        n.reads_text.push_back("celltype");
        for (const std::string& s : k.sets) n.reads_text.push_back(s);
        for (const model::FieldUse& u : rec.uses)
            if (!u.write && u.field != "celltype" && !has(k.sets, u.field)) add_text(n.reads_text, u.field);
        const bool stores = k.flavour != model::Flavour::moments_only;
        for (const std::string& s : k.sets) {
            n.slots.push_back({s, SlotUse::load});
            if (stores) {
                n.slots.push_back({s, SlotUse::store});
                n.writes_text.push_back(s);
            }
        }
        for (const std::string& w : k.fields_written) {
            if (w.rfind("celltype:", 0) != 0) continue;
            add_unique(n.writes, {"celltype", w.substr(9), Reach::own});
        }
        for (const std::string& f : k.fields_written) {
            if (f.rfind("celltype:", 0) == 0) continue;
            if (std::none_of(fields.begin(), fields.end(), [&](const FieldNode& x) { return x.name == f; })) continue;
            n.writes.push_back({f, "", Reach::own, written_class(refined, rec, f)});
            n.writes_text.push_back(f);
        }
        out.push_back(std::move(n));
    }
    return out;
}

}

ProgramGraph program_graph(const model::ModuleRegistry& reg, const model::ModelConfig& cfg) {
    return program_graph(reg, cfg, model::program_access(reg, cfg));
}

ProgramGraph program_graph(const model::ModuleRegistry& reg, const model::ModelConfig& cfg, const model::ProgramAccess& access) {
    const model::ActiveSet active = model::resolve(reg, cfg);
    const model::ModelRegistry mreg = model::build_registry(active, cfg);

    ProgramGraph g;
    for (const model::FieldSpec& f : mreg.fields.fields()) {
        FieldNode n;
        n.name = f.name;
        n.halo = f.halo;
        n.derived = f.persistence == model::Persistence::derived;
        n.lagrangian = f.kind == model::FieldKind::lagrangian;
        if (f.name == "celltype") {
            n.parts.clear();
            for (const model::BitGroup& b : mreg.celltypes.groups()) n.parts.push_back(b.name);
        }
        g.fields.push_back(std::move(n));
    }
    g.layout = mreg.celltypes;
    for (const model::HaloRequest& r : cfg.component_halos) {
        bool parted = false;
        if (r.field == "celltype")
            for (const FieldNode& f : g.fields)
                if (f.name == r.field)
                    for (const std::string& part : f.parts)
                        if (part == "kind" || part == "phase") {
                            g.component_reads.push_back({r.field, part, Reach::neighbours});
                            parted = true;
                        }
        if (!parted) g.component_reads.push_back({r.field, "", Reach::neighbours});
    }
    std::set<std::string> refined;
    for (const model::Module* m : active.modules)
        for (const model::FieldDecl& fd : m->fields)
            if (!fd.classes.empty()) refined.insert(fd.name);
    for (const model::Module* m : active.modules) g.modules.push_back(m->name);
    for (const model::Module* m : active.modules)
        for (const model::SetDecl& s : m->sets) g.sets.push_back(s.name);

    for (const model::PassAccess& rec : access.passes) {
        if (!rec.fused && rec.driver_launched) continue;
        if (!rec.fused) g.passes.push_back(pass_node(rec, g.sets, refined, active));
        else g.instances.push_back(instance_nodes(rec, access.kernels, g.fields, refined));
    }
    return g;
}

}
