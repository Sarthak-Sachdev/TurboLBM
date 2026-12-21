#pragma once

#include <ostream>

#include <doctest/doctest.h>

#include <algorithm>
#include <cstdint>
#include <memory>
#include <optional>
#include <set>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "model/assembler/assembler.hpp"
#include "model/assembler/emitter.hpp"
#include "model/assembler/interfaces.hpp"
#include "model/assembler/plan.hpp"
#include "model/model.hpp"
#include "model/modules/errors.hpp"
#include "model/modules/manifest.hpp"
#include "model/modules/registry.hpp"
#include "model/registry/celltype.hpp"
#include "model/registry/registry.hpp"
#include "../../common/text_util.hpp"

namespace turbolbm_test_a {

using namespace turbolbm::model;

inline bool contains(const std::string& hay, const std::string& needle) { return hay.find(needle) != std::string::npos; }

using turbolbm::test::count_of;
using turbolbm::test::split_lines;

inline std::size_t pos_of(const std::string& hay, const std::string& needle) { return hay.find(needle); }

inline std::string squash(const std::string& s) {
    std::string out;
    bool blank = false;
    for (char c : s) {
        if (c == ' ' || c == '\t') {
            if (!blank) out += ' ';
            blank = true;
        } else {
            out += c;
            blank = false;
        }
    }
    return out;
}

inline std::string trim(const std::string& s) {
    const auto b = s.find_first_not_of(" \t\r\n");
    if (b == std::string::npos) return "";
    return s.substr(b, s.find_last_not_of(" \t\r\n") - b + 1);
}

inline std::string to_crlf(const std::string& t) {
    std::string out;
    for (char c : t) {
        if (c == '\n') out += '\r';
        out += c;
    }
    return out;
}

inline std::string drop_trailing_newline(std::string t) {
    if (!t.empty() && t.back() == '\n') t.pop_back();
    return t;
}

inline std::string kernel_text(const std::string& program, const std::string& name) {
    const std::string key = "KERNEL void " + name + "(";
    const auto b = program.find(key);
    if (b == std::string::npos) return "";
    const auto e = program.find("KERNEL void ", b + key.size());
    return program.substr(b, e == std::string::npos ? std::string::npos : e - b);
}

inline std::string locals_struct(const std::string& program, const std::string& set) {
    const std::string squashed = squash(program);
    const std::string key = "struct locals_" + set + " {";
    const auto b = squashed.find(key);
    if (b == std::string::npos) return "";
    const auto e = squashed.find("};", b);
    return squashed.substr(b, e == std::string::npos ? std::string::npos : e + 2 - b);
}

inline std::uint32_t program_lines(const ProgramSource& p) {
    return static_cast<std::uint32_t>(std::count(p.text.begin(), p.text.end(), '\n'));
}

struct LineInfo {
    std::string module, file;
    std::uint32_t line = 0;
    bool operator==(const LineInfo& o) const { return module == o.module && file == o.file && line == o.line; }
};

inline std::vector<std::optional<LineInfo>> origins(const ProgramSource& p) {
    std::vector<std::optional<LineInfo>> v;
    for (std::uint32_t l = 1; l <= program_lines(p); ++l) {
        const auto r = p.lines.lookup(l);
        if (r) v.push_back(LineInfo{r->first.module, r->first.file, r->second});
        else v.push_back(std::nullopt);
    }
    return v;
}

inline std::string without_streaming_and_head(const ProgramSource& p) {
    const auto lines = split_lines(p.text);
    const auto org = origins(p);
    std::string out;
    for (std::size_t i = 0; i < lines.size(); ++i) {
        if (org[i] && (org[i]->file.rfind("gen:streaming.", 0) == 0 || org[i]->file == "gen:kernel_head")) continue;
        out += lines[i];
        out += '\n';
    }
    return out;
}

template <class F>
AssemblyError expect_assembly_error(F&& f) {
    try {
        f();
    } catch (const AssemblyError& e) {
        return e;
    } catch (...) {
        FAIL("threw something other than AssemblyError");
    }
    FAIL("expected an AssemblyError, none thrown");
    return AssemblyError(ErrorCode::E_MANIFEST, "", "", {}, "");
}

template <class F>
turbolbm::ErrorKind expect_error_kind(F&& f) {
    try {
        f();
    } catch (const turbolbm::Error& e) {
        return e.kind();
    } catch (...) {
        FAIL("threw something other than turbolbm::Error");
    }
    FAIL("expected a turbolbm::Error, none thrown");
    return turbolbm::ErrorKind::Internal;
}

class StubIndex : public IndexEmitter {
public:
    void emit_cell(Emitter& e) const override {
        e.line("const uint4 xyz = STUB_XYZ;");
        e.line("const index_t n = STUB_N;");
    }
    std::string neighbour(int dx, int dy, int dz) const override {
        return "STUB_NB(" + std::to_string(dx) + ", " + std::to_string(dy) + ", " + std::to_string(dz) + ")";
    }
    std::string literal(std::uint64_t v) const override { return std::to_string(v) + "u"; }
};

class StubStreaming : public StreamingGenerator {
public:
    explicit StubStreaming(std::string name) : name_(std::move(name)) {}
    std::string_view name() const override { return name_; }
    bool two() const { return name_ == "streaming.two_array"; }

    std::vector<KernelArg> buffer_args(const SetContext& c) const override {
        std::vector<KernelArg> v;
        const std::string s = c.set.name;
        auto arg = [&](const std::string& n, std::uint32_t comp) {
            KernelArg a;
            a.name = n;
            a.type = turbolbm::ArgType::buffer;
            a.elem = c.storage;
            a.src.kind = ArgSource::Kind::population;
            a.src.name = s;
            a.src.component = comp;
            v.push_back(a);
        };
        if (two()) {
            arg("pop_" + s + "_a", 0);
            arg("pop_" + s + "_b", 1);
        } else {
            arg("pop_" + s, 0);
        }
        return v;
    }
    void emit_functions(Emitter& e, const SetContext& c) const override {
        e.line("/* stub functions of " + name_ + " for set " + c.set.name + " */");
    }
    void emit_load(Emitter& e, const SetContext& c) const override {
        const std::string s = c.set.name;
        e.line(s + "_load_in(n, xyz, parity_" + s + ", " + (two() ? "pop_" + s + "_a, pop_" + s + "_b" : "pop_" + s) +
               ", " + s + ".pop);");
    }
    void emit_store(Emitter& e, const SetContext& c) const override {
        const std::string s = c.set.name;
        e.line(s + "_store(n, xyz, parity_" + s + ", " + (two() ? "pop_" + s + "_a, pop_" + s + "_b" : "pop_" + s) +
               ", " + s + ".pop);");
    }
    std::vector<PassDecl> passes(const SetContext&) const override { return {}; }

private:
    std::string name_;
};

class StubFieldWrite : public FragmentGenerator {
public:
    std::string_view name() const override { return "field_write"; }
    std::string body(const FragmentDecl&, const KernelPlan&, const ProgramPlan&) const override {
        return "FIELD_WRITE(rho, n, f.rho);\nFIELD_WRITE_C(u, n, 0, f.u[0]);\n";
    }
};

struct SeenKernel {
    std::string name, instance;
    Flavour flavour = Flavour::lean;
    std::string suffix;
    Stage last = Stage::store;
    bool force = false;
    std::vector<std::string> sets, params, fields;
    std::set<std::string> fields_written;
    std::vector<std::vector<std::string>> stage_ids;
    std::vector<std::vector<std::string>> stage_sets;
};

class StubFrontEnd : public KernelFrontEnd {
public:
    FlavourRule flavour(Flavour f, const ProgramPlan&) const override {
        ++flavour_calls;
        if (f == Flavour::lean) return {"lean", Stage::store, false};
        if (f == Flavour::writing) return {"writing", Stage::store, false};
        return {"moments", Stage::observe, true};
    }
    const IndexEmitter& index() const override { return index_; }
    void check(const ProgramPlan& plan) const override {
        ++check_calls;
        seen.clear();
        for (const KernelPlan& k : plan.kernels) {
            SeenKernel s;
            s.name = k.name;
            s.instance = k.instance;
            s.flavour = k.flavour;
            s.suffix = k.rule.suffix;
            s.last = k.rule.last;
            s.force = k.force;
            s.sets = k.sets;
            s.params = k.params;
            s.fields = k.fields;
            s.fields_written = k.fields_written;
            for (const auto& groups : k.stages) {
                std::vector<std::string> ids, sets;
                for (const StageGroup& g : groups)
                    for (const PlacedFragment& pf : g.fragments) {
                        ids.push_back(pf.decl->id);
                        sets.push_back(g.set);
                    }
                s.stage_ids.push_back(ids);
                s.stage_sets.push_back(sets);
            }
            seen.push_back(s);
        }
    }
    KernelInfo signature(const KernelPlan& k, const ProgramPlan& plan) const override {
        ++signature_calls;
        KernelInfo info;
        info.name = k.name;
        info.instance = k.instance;
        info.flavour = k.flavour;
        info.shape = LaunchShape::linear;
        info.domain = plan.config.block.owned;
        for (const std::string& s : k.sets) {
            const SetPlan& sp = plan.sets.at(s);
            const SetContext ctx{*sp.decl, *sp.lat, sp.storage, plan.config.wall, index_, plan.registry.celltypes, plan.config.block};
            for (KernelArg& a : sp.streaming->buffer_args(ctx)) info.args.push_back(std::move(a));
        }
        KernelArg ct;
        ct.name = "fld_celltype";
        ct.type = turbolbm::ArgType::buffer_const;
        ct.elem = plan.registry.celltypes.elem();
        ct.src.kind = ArgSource::Kind::field;
        ct.src.name = "celltype";
        info.args.push_back(ct);
        return info;
    }
    void emit_accessors(Emitter& e, const ProgramPlan&) const override {
        ++accessor_calls;
        e.line("/* stub accessors */");
    }
    void emit_param_struct(Emitter& e, const KernelPlan& k, const KernelInfo&) const override {
        ++param_calls;
        e.line("struct params_" + k.name + " { /* stub */ };");
    }
    void emit_kernel_head(Emitter& e, const KernelPlan& k, const KernelInfo& info) const override {
        ++head_calls;
        std::string args;
        for (const KernelArg& a : info.args) args += (args.empty() ? "" : ", ") + a.name;
        e.line("KERNEL void " + k.name + "(" + args + ")");
        e.line("{");
        e.indent(1);
        index_.emit_cell(e);
        e.indent(-1);
    }

    int total_calls() const { return flavour_calls + check_calls + signature_calls + accessor_calls + param_calls + head_calls; }

    mutable int flavour_calls = 0, check_calls = 0, signature_calls = 0, accessor_calls = 0, param_calls = 0, head_calls = 0;
    mutable std::vector<SeenKernel> seen;

private:
    StubIndex index_;
};

inline const char* stage_name(Stage s) {
    static const char* const n[] = {"guard", "load", "incoming", "moments", "force", "velocity",
                                    "equilibrium", "observe", "relaxation", "collide", "outgoing", "store"};
    return n[static_cast<int>(s) - 1];
}

inline Access acc(const std::string& text, std::uint32_t line = 0) {
    Access a;
    a.text = text;
    a.pos.line = line;
    if (text == "F") {
        a.kind = Access::Kind::force;
    } else if (text.rfind("P.", 0) == 0) {
        a.kind = Access::Kind::param;
        a.name = text.substr(2);
    } else if (text == "celltype") {
        a.kind = Access::Kind::celltype;
    } else if (text == "celltype_out") {
        a.kind = Access::Kind::celltype_out;
    } else if (text == "nb" || text.rfind("nb[", 0) == 0) {
        a.kind = Access::Kind::nb;
    } else if (const auto dot = text.find('.'); dot != std::string::npos) {
        a.kind = Access::Kind::local;
        a.set = text.substr(0, dot);
        a.name = text.substr(dot + 1);
    } else {
        a.kind = Access::Kind::field;
        a.name = text;
    }
    return a;
}

struct FragSpec {
    Stage stage = Stage::collide;
    std::string set = "f";
    std::string file;
    std::string text;
    std::vector<std::string> reads, writes, after, before;
    std::optional<std::string> when;
    FlavourSet flavours{0b011};
};

inline FragmentDecl& add_fragment(Module& m, const FragSpec& s) {
    const std::string file = "modules/" + m.name + "/module.toml";
    const std::uint32_t base = 10u * (static_cast<std::uint32_t>(m.fragments.size()) + 1u);
    FragmentDecl d;
    d.stage = s.stage;
    d.set = s.set;
    if (s.file.empty()) {
        d.id = m.name + "/" + stage_name(s.stage) + "." + s.set;
    } else {
        d.file = s.file;
        d.id = m.name + "/" + s.file.substr(0, s.file.rfind('.'));
        m.fragment_text[s.file] = s.text;
    }
    d.after = s.after;
    d.before = s.before;
    d.when = s.when;
    d.flavours = s.flavours;
    for (const auto& r : s.reads) d.reads.push_back(acc(r, base + 1));
    for (const auto& w : s.writes) d.writes.push_back(acc(w, base + 2));
    for (auto& a : d.reads) a.pos.file = file;
    for (auto& a : d.writes) a.pos.file = file;
    d.pos = SrcPos{file, base};
    m.fragments.push_back(std::move(d));
    return m.fragments.back();
}

inline Module make_module(const std::string& name) {
    Module m;
    m.name = name;
    m.manifest = "";
    m.pos = SrcPos{"modules/" + name + "/module.toml", 1};
    return m;
}

inline FragmentDecl& find_fragment(Module& m, const std::string& id) {
    for (auto& f : m.fragments)
        if (f.id == id) return f;
    FAIL("no fragment " << id << " in " << m.name);
    return m.fragments.front();
}

inline Module one_fragment_module(const std::string& name, Stage stage, const std::string& set, const std::string& file,
                                  const std::string& text, std::vector<std::string> reads, std::vector<std::string> writes) {
    Module m = make_module(name);
    FragSpec s;
    s.stage = stage;
    s.set = set;
    s.file = file;
    s.text = text;
    s.reads = std::move(reads);
    s.writes = std::move(writes);
    add_fragment(m, s);
    return m;
}

inline const std::string kMomentsText =
    "f.rho = 1.0f;\n"
    "f.j[0] = 0.0f;\n"
    "f.j[1] = 0.0f;\n"
    "f.j[2] = 0.0f;\n"
    "for (int k = 0; k < Q; k++) {\n"
    "    f.rho += f.pop[k];\n"
    "    f.j[0] += CX[k] * f.pop[k];\n"
    "    f.j[1] += CY[k] * f.pop[k];\n"
    "    f.j[2] += CZ[k] * f.pop[k];\n"
    "}\n";

inline const std::string kVelocityText =
    "const float inv = 1.0f / f.rho;\n"
    "if (!f.prescribed) {\n"
    "    f.u[0] = f.j[0] * inv;\n"
    "    f.u[1] = f.j[1] * inv;\n"
    "    f.u[2] = f.j[2] * inv;\n"
    "}\n";

inline const std::string kEquilibriumText =
    "const float uu = f.u[0] * f.u[0] + f.u[1] * f.u[1] + f.u[2] * f.u[2];\n"
    "for (int k = 0; k < Q; k++) {\n"
    "    const float cu = CX[k] * f.u[0] + CY[k] * f.u[1] + CZ[k] * f.u[2];\n"
    "    f.feq[k] = W[k] * f.rho * (1.0f + 3.0f * cu + 4.5f * cu * cu - 1.5f * uu) - W[k];\n"
    "}\n";

inline const char* const kEquilibriumLine = "f.feq[k] = W[k] * f.rho * (1.0f + 3.0f * cu + 4.5f * cu * cu - 1.5f * uu) - W[k];";

inline const std::string kGuardText = "if (!f_is_updated(celltype)) f.update = false;\n";
inline const std::string kRateText = "f.omega = P.omega;\n";
inline const std::string kCollideForceText =
    "const float keep = 1.0f - 0.5f * f.omega;\n"
    "for (int k = 0; k < Q; k++) {\n"
    "    const float cu = CX[k] * f.u[0] + CY[k] * f.u[1] + CZ[k] * f.u[2];\n"
    "    const float cF = CX[k] * F[0]   + CY[k] * F[1]   + CZ[k] * F[2];\n"
    "    const float uF = f.u[0] * F[0]  + f.u[1] * F[1]  + f.u[2] * F[2];\n"
    "    const float source = W[k] * (3.0f * (cF - uF) + 9.0f * cu * cF);\n"
    "    f.pop[k] = f.pop[k] - f.omega * (f.pop[k] - f.feq[k]) + keep * source;\n"
    "}\n";
inline const std::string kCollideNoForceText =
    "for (int k = 0; k < Q; k++) {\n"
    "    f.pop[k] = f.pop[k] - f.omega * (f.pop[k] - f.feq[k]);\n"
    "}\n";
inline const std::string kForceText =
    "F[0] += P.body_force[0];\n"
    "F[1] += P.body_force[1];\n"
    "F[2] += P.body_force[2];\n";

struct Modules {
    Module lattice, streaming, wall, srt, force, output;
};

inline Modules a1_modules() {
    Modules a;

    a.lattice = make_module("lattice.d3q19");
    a.lattice.provides = {"velocity:f", "moments:f", "equilibrium:f"};
    {
        SetDecl s;
        s.name = "f";
        s.lattice = "d3q19";
        s.elem = Elem::f32;
        s.pos = SrcPos{a.lattice.pos.file, 3};
        a.lattice.sets.push_back(s);
        FragSpec m;
        m.stage = Stage::moments;
        m.file = "moments.clh";
        m.text = kMomentsText;
        m.reads = {"f.pop"};
        m.writes = {"f.rho", "f.j"};
        add_fragment(a.lattice, m);
        FragSpec v;
        v.stage = Stage::velocity;
        v.file = "velocity.clh";
        v.text = kVelocityText;
        v.reads = {"f.rho", "f.j", "f.prescribed"};
        v.writes = {"f.u"};
        add_fragment(a.lattice, v);
        FragSpec q;
        q.stage = Stage::equilibrium;
        q.file = "equilibrium.clh";
        q.text = kEquilibriumText;
        q.reads = {"f.rho", "f.u"};
        q.writes = {"f.feq"};
        add_fragment(a.lattice, q);
    }

    a.streaming = make_module("streaming.inplace");
    a.streaming.generator = "streaming.inplace";
    {
        BitGroupDecl g;
        g.name = "wall_adjacent";
        g.width = 1;
        g.values = {"clear", "set"};
        a.streaming.celltypes.push_back(g);
        FragSpec l;
        l.stage = Stage::load;
        l.writes = {"f.pop"};
        add_fragment(a.streaming, l);
        FragSpec s;
        s.stage = Stage::store;
        s.reads = {"f.pop"};
        add_fragment(a.streaming, s);
    }

    a.wall = make_module("boundary.wall");
    {
        BitGroupDecl g;
        g.name = "kind";
        g.width = 3;
        g.values = {"fluid", "wall", "moving_wall", "equilibrium", "pressure"};
        g.wall_like = g.not_updated = {"wall", "moving_wall", "pressure"};
        a.wall.celltypes.push_back(g);
        FragSpec s;
        s.stage = Stage::guard;
        s.file = "wall_guard.clh";
        s.text = kGuardText;
        s.reads = {"celltype"};
        s.writes = {"f.update"};
        add_fragment(a.wall, s);
    }

    a.srt = make_module("collision.srt");
    a.srt.requires_ = {"equilibrium:f", "velocity:f"};
    a.srt.provides = {"collide:f"};
    {
        ParamDecl p;
        p.name = "omega";
        p.type = ParamType::f32;
        p.len = 1;
        p.def = {1.0};
        p.range = std::array<double, 2>{0.0, 2.0};
        a.srt.params.push_back(p);
        FragSpec r;
        r.stage = Stage::relaxation;
        r.file = "srt_rate.clh";
        r.text = kRateText;
        r.reads = {"P.omega"};
        r.writes = {"f.omega"};
        add_fragment(a.srt, r);
        FragSpec c;
        c.stage = Stage::collide;
        c.file = "srt_collide.clh";
        c.text = kCollideForceText;
        c.reads = {"f.pop", "f.feq", "f.u", "F", "f.omega"};
        c.writes = {"f.pop"};
        c.when = "force:f";
        add_fragment(a.srt, c);
        FragSpec n;
        n.stage = Stage::collide;
        n.file = "srt_collide_noforce.clh";
        n.text = kCollideNoForceText;
        n.reads = {"f.pop", "f.feq", "f.omega"};
        n.writes = {"f.pop"};
        n.when = "!force:f";
        add_fragment(a.srt, n);
    }

    a.force = make_module("force.uniform");
    a.force.provides = {"force:f"};
    {
        ParamDecl p;
        p.name = "body_force";
        p.type = ParamType::vec3;
        p.len = 3;
        p.def = {0.0, 0.0, 0.0};
        a.force.params.push_back(p);
        FragSpec s;
        s.stage = Stage::force;
        s.set = "";
        s.file = "uniform_force.clh";
        s.text = kForceText;
        s.reads = {"P.body_force"};
        s.writes = {"F"};
        add_fragment(a.force, s);
    }

    a.output = make_module("output.fields");
    a.output.generator = "field_write";
    {
        FragSpec s;
        s.stage = Stage::observe;
        s.reads = {"f.rho", "f.u"};
        s.writes = {"rho", "u"};
        s.flavours = FlavourSet{0b010};
        add_fragment(a.output, s);
    }
    return a;
}

inline std::pair<Module, Module> scalar_set_modules() {
    Module phase = make_module("phase.g");
    phase.provides = {"equilibrium:g", "collide:g"};
    SetDecl s;
    s.name = "g";
    s.lattice = "d3q19";
    s.elem = Elem::f32;
    s.pos = SrcPos{phase.pos.file, 3};
    phase.sets.push_back(s);
    FragSpec m;
    m.stage = Stage::moments;
    m.set = "g";
    m.file = "g_moments.clh";
    m.text = "g.T = 0.0f;\nfor (int k = 0; k < Q; k++) g.T += g.pop[k];\n";
    m.reads = {"g.pop"};
    m.writes = {"g.T"};
    add_fragment(phase, m);
    FragSpec q;
    q.stage = Stage::equilibrium;
    q.set = "g";
    q.file = "g_eq.clh";
    q.text = "for (int k = 0; k < Q; k++) g.feq[k] = W[k] * g.T;\n";
    q.reads = {"g.T"};
    q.writes = {"g.feq"};
    add_fragment(phase, q);
    FragSpec r;
    r.stage = Stage::relaxation;
    r.set = "g";
    r.file = "g_rate.clh";
    r.text = "g.omega = 1.0f;\n";
    r.writes = {"g.omega"};
    add_fragment(phase, r);
    FragSpec c;
    c.stage = Stage::collide;
    c.set = "g";
    c.file = "g_collide.clh";
    c.text = "for (int k = 0; k < Q; k++) g.pop[k] -= g.omega * (g.pop[k] - g.feq[k]);\n";
    c.reads = {"g.pop", "g.feq", "g.omega"};
    c.writes = {"g.pop"};
    add_fragment(phase, c);

    Module str = make_module("streaming.g");
    str.generator = "streaming.inplace";
    FragSpec l;
    l.stage = Stage::load;
    l.set = "g";
    l.writes = {"g.pop"};
    add_fragment(str, l);
    FragSpec st;
    st.stage = Stage::store;
    st.set = "g";
    st.reads = {"g.pop"};
    add_fragment(str, st);
    return {std::move(phase), std::move(str)};
}

class World {
public:
    explicit World(Modules m = a1_modules(), bool with_force = true) {
        reg.add(std::move(m.lattice));
        reg.add(std::move(m.streaming));
        reg.add(std::move(m.wall));
        reg.add(std::move(m.srt));
        reg.add(std::move(m.force));
        reg.add(std::move(m.output));
        cfg.modules = {"lattice.d3q19", "streaming.inplace", "boundary.wall", "collision.srt"};
        if (with_force) cfg.modules.push_back("force.uniform");
        cfg.storage["f"] = Elem::f32;
        cfg.flavours = {Flavour::lean, Flavour::writing};
        cfg.block = BlockGeometry{{8, 6, 4}, {false, false, false}, 0};
        cfg.shape = LaunchShape::linear;
    }
    World(const World&) = delete;
    World& operator=(const World&) = delete;

    void enable(const std::string& name) { cfg.modules.push_back(name); }
    void disable(const std::string& name) {
        cfg.modules.erase(std::remove(cfg.modules.begin(), cfg.modules.end(), name), cfg.modules.end());
    }
    void add_enabled(Module m) {
        const std::string n = m.name;
        reg.add(std::move(m));
        enable(n);
    }
    void add_enabled_first(Module m) {
        const std::string n = m.name;
        reg.add(std::move(m));
        cfg.modules.insert(cfg.modules.begin(), n);
    }

    AssemblerHooks hooks() const {
        AssemblerHooks h;
        h.streaming = [this](std::string_view n) -> const StreamingGenerator* {
            if (n == "streaming.inplace") return &inplace;
            if (n == "streaming.two_array") return &two_array;
            return nullptr;
        };
        h.fragments = [this](std::string_view n) -> const FragmentGenerator* {
            if (n == "field_write" && field_write_known) return &field_write;
            return nullptr;
        };
        h.front = &front;
        return h;
    }
    ProgramSource run() const { return assemble_with(reg, cfg, hooks()); }

    ModelRegistry model_registry() const { return build_registry(resolve(reg, cfg.modules), cfg); }

    ModuleRegistry reg;
    ModelConfig cfg;
    StubStreaming inplace{"streaming.inplace"};
    StubStreaming two_array{"streaming.two_array"};
    StubFieldWrite field_write;
    StubFrontEnd front;
    bool field_write_known = true;
};

inline void add_phase_set(World& w) {
    auto mods = scalar_set_modules();
    w.add_enabled(std::move(mods.first));
    w.add_enabled(std::move(mods.second));
    w.cfg.storage["g"] = Elem::f32;
}

}
