#pragma once

#include <cstdint>
#include <map>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "fixture_b.hpp"
#include "model/assembler/access.hpp"
#include "model/assembler/classes.hpp"
#include "model/assembler/internal.hpp"
#include "model/assembler/order.hpp"
#include "../../common/text_util.hpp"

namespace turbolbm_test_m11 {

using namespace turbolbm_test_b;

using turbolbm::test::ends_with;
using turbolbm::test::fnv1a64;

inline bool starts_with(const std::string& s, const std::string& prefix) { return s.rfind(prefix, 0) == 0; }

inline std::string witness_of(const std::string& what) {
    const std::string key = "; for example at a cell with ";
    const auto p = what.rfind(key);
    if (p != std::string::npos) return what.substr(p + key.size());
    const std::string every = "; for example at every cell";
    if (what.size() >= every.size() && what.compare(what.size() - every.size(), every.size(), every) == 0) return "every cell";
    return std::string();
}

inline void check_error(const AssemblyError& e, ErrorCode code, const std::string& module) {
    CHECK((e.code() == code));
    CHECK(e.module() == module);
    CHECK(starts_with(e.what(), "[" + e.requirement() + "] " + module + " ("));
}

inline void check_text_pos(const AssemblyError& e, const std::string& file, std::uint32_t line) {
    CHECK(ends_with(e.pos().file, file));
    CHECK(e.pos().line == line);
}

inline void check_manifest_pos(const AssemblyError& e, const std::string& module, std::uint32_t line) {
    CHECK(e.pos().file == "modules/" + module + "/module.toml");
    CHECK(e.pos().line == line);
}

inline Access acc_m(const std::string& text, std::uint32_t line = 0) {
    const auto colon = text.find(':');
    if (colon == std::string::npos || text.rfind("P.", 0) == 0) return acc(text, line);
    Access a = acc(text.substr(0, colon), line);
    a.part = text.substr(colon + 1);
    a.text = text;
    return a;
}

inline FragmentDecl& add_frag(Module& m, const FragSpec& s) {
    FragmentDecl& d = add_fragment(m, s);
    const auto fix = [](std::vector<Access>& v) {
        for (Access& a : v)
            if (a.text.find(':') != std::string::npos) {
                const SrcPos p = a.pos;
                a = acc_m(a.text, p.line);
                a.pos = p;
            }
    };
    fix(d.reads);
    fix(d.writes);
    return d;
}

inline Module frag_module(const std::string& name, Stage stage, const std::string& set, const std::string& file,
                          const std::string& text, std::vector<std::string> reads, std::vector<std::string> writes,
                          std::vector<std::string> after = {}) {
    Module m = make_module(name);
    FragSpec s;
    s.stage = stage;
    s.set = set;
    s.file = file;
    s.text = text;
    s.reads = std::move(reads);
    s.writes = std::move(writes);
    s.after = std::move(after);
    add_frag(m, s);
    return m;
}

inline Module obs_module(const std::string& name, const std::string& file, const std::string& text,
                         std::vector<std::string> reads, std::vector<std::string> writes) {
    return frag_module(name, Stage::observe, "f", file, text, std::move(reads), std::move(writes));
}

inline UseDecl& add_use(Module& m, const std::string& field, const std::string& where = "own",
                        std::vector<std::string> classes = {}, std::vector<std::string> by = {}, const std::string& part = "") {
    UseDecl u;
    u.field = field;
    u.part = part;
    u.where = where;
    u.classes = std::move(classes);
    u.by = std::move(by);
    u.pos = SrcPos{"modules/" + m.name + "/module.toml", 100u + static_cast<std::uint32_t>(m.uses.size())};
    m.uses.push_back(std::move(u));
    return m.uses.back();
}

inline PassDecl& add_pass(Module& m, const std::string& name, const std::string& domain, const std::vector<std::string>& reads,
                          const std::vector<std::string>& writes, std::vector<std::string> after = {},
                          std::vector<std::string> before = {}, bool order_independent = false) {
    const std::string file = "modules/" + m.name + "/module.toml";
    const std::uint32_t base = 200u + 10u * static_cast<std::uint32_t>(m.passes.size());
    PassDecl p;
    p.name = name;
    p.domain = domain;
    p.file = name + ".cl";
    m.fragment_text[*p.file] = "// hand-written pass text, not lexed\n";
    p.after = std::move(after);
    p.before = std::move(before);
    p.order_independent = order_independent;
    for (const auto& r : reads) {
        Access a = acc_m(r, base + 1);
        a.pos.file = file;
        p.reads.push_back(a);
    }
    for (const auto& w : writes) {
        Access a = acc_m(w, base + 2);
        a.pos.file = file;
        p.writes.push_back(a);
    }
    p.pos = SrcPos{file, base};
    m.passes.push_back(std::move(p));
    return m.passes.back();
}

inline Module pass_module(const std::string& name) { return make_module(name); }

inline FieldDecl field_decl(const std::string& module, const std::string& name, std::uint32_t components,
                            std::map<std::string, ClassUse> classes = {}) {
    FieldDecl f;
    f.name = name;
    f.element = Elem::f32;
    f.kind = components > 1 ? FieldKind::vector : FieldKind::scalar;
    f.components = components;
    f.classes = std::move(classes);
    f.pos = SrcPos{"modules/" + module + "/module.toml", 5};
    return f;
}

inline Module base_module(std::map<std::string, ClassUse> t_classes = {}) {
    Module m = make_module("m11.base");
    m.fields.push_back(field_decl(m.name, "T", 1, std::move(t_classes)));
    m.fields.push_back(field_decl(m.name, "T2", 3));
    BitGroupDecl g;
    g.name = "mark";
    g.width = 2;
    g.values = {"none", "up", "down", "new"};
    g.pos = SrcPos{"modules/m11.base/module.toml", 8};
    m.celltypes.push_back(g);
    return m;
}

inline Module phase2_module() {
    Module m = make_module("m11.phase2");
    BitGroupDecl g;
    g.name = "phase2";
    g.width = 2;
    g.values = {"none", "liq", "iface", "gas"};
    g.pos = SrcPos{"modules/m11.phase2/module.toml", 4};
    m.celltypes.push_back(g);
    return m;
}

class M11World : public World {
public:
    explicit M11World(std::map<std::string, ClassUse> t_classes = {}) {
        reg.add(phase2_module());
        add_enabled(base_module(std::move(t_classes)));
    }
};

struct PlanHolder {
    ActiveSet active;
    ModelRegistry mreg;
    ProgramPlan plan;
    PlanExtra extra;
    explicit PlanHolder(const World& w)
        : active(resolve(w.reg, w.cfg.modules)), mreg(build_registry(active, w.cfg)), plan{w.cfg, active, mreg, {}, {}} {
        build_plan(w.reg, w.hooks(), plan, extra);
        order_fragments(w.reg, plan, extra);
        fill_usage(plan, extra);
    }
    PlanHolder(const PlanHolder&) = delete;
    PlanHolder& operator=(const PlanHolder&) = delete;
};

class StubGen : public FragmentGenerator {
public:
    StubGen(std::string name, std::string body) : name_(std::move(name)), body_(std::move(body)) {}
    std::string_view name() const override { return name_; }
    std::string body(const FragmentDecl&, const KernelPlan&, const ProgramPlan&) const override { return body_; }

private:
    std::string name_, body_;
};

inline ProgramSource run_with_generator(const World& w, const StubGen& gen) {
    AssemblerHooks h = w.hooks();
    h.fragments = [&w, &gen](std::string_view n) -> const FragmentGenerator* {
        if (n == gen.name()) return &gen;
        if (n == "field_write") return &w.field_write;
        return nullptr;
    };
    return assemble_with(w.reg, w.cfg, h);
}

}
