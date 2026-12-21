#pragma once

#include <ostream>

#include <doctest/doctest.h>

#include <cstdint>
#include <string>
#include <utility>
#include <vector>

#include "../modules_core/modules_root.hpp"
#include "base/error.hpp"
#include "model/assembler/assembler.hpp"
#include "model/model.hpp"
#include "model/modules/registry.hpp"
#include "sim/core/schedule.hpp"
#include "sim/scheduler/graph.hpp"

namespace turbolbm_test_m12a {

namespace sm = turbolbm::sim;
namespace md = turbolbm::model;

inline std::string part_text(const sm::ExchangePart& e) {
    std::string s = e.field;
    if (!e.part.empty()) s += ":" + e.part;
    if (e.mode == md::HaloMode::ddf) s += "/ddf";
    if (e.mode == md::HaloMode::sum) s += "/sum";
    return s;
}

inline std::string pass_text(const sm::ScheduledPass& p) {
    if (p.role == sm::PassRole::exchange) {
        std::string s = "X{";
        for (std::size_t i = 0; i < p.exchange.size(); ++i) s += (i ? "," : "") + part_text(p.exchange[i]);
        return s + "}";
    }
    return p.kernel.empty() ? p.name : p.kernel;
}

inline std::vector<std::string> seq(const std::vector<sm::ScheduledPass>& v) {
    std::vector<std::string> out;
    for (const sm::ScheduledPass& p : v) out.push_back(pass_text(p));
    return out;
}

inline std::string parity_text(const sm::ScheduledPass& p) {
    std::string s;
    for (std::size_t i = 0; i < p.parity.size(); ++i) s += (i ? " " : "") + p.parity[i].set + std::to_string(static_cast<int>(p.parity[i].shift));
    return s;
}

inline const sm::StepClass* find_class(const sm::Schedule& s, const std::string& name) {
    for (const sm::StepClass& c : s.steps)
        if (c.name == name) return &c;
    return nullptr;
}

inline std::vector<std::string> class_names(const sm::Schedule& s) {
    std::vector<std::string> out;
    for (const sm::StepClass& c : s.steps) out.push_back(c.name);
    return out;
}

inline bool contains(const std::string& hay, const std::string& needle) { return hay.find(needle) != std::string::npos; }

template <class F>
std::string config_error(F&& f) {
    try {
        f();
    } catch (const turbolbm::Error& e) {
        CHECK((e.kind() == turbolbm::ErrorKind::Configuration));
        return e.what();
    } catch (...) {
        FAIL("threw something other than turbolbm::Error");
    }
    FAIL("expected a turbolbm::Error, none thrown");
    return {};
}

inline std::string text_of(const std::string& field, const std::string& part) { return part.empty() ? field : field + ":" + part; }

inline std::vector<sm::FieldNode> mock_fields() {
    std::vector<sm::FieldNode> v;
    v.push_back({"celltype", md::HaloMode::read, {"kind", "mark", "phase"}, false});
    v.push_back({"f", md::HaloMode::ddf, {""}, false});
    v.push_back({"g", md::HaloMode::ddf, {""}, false});
    v.push_back({"rho", md::HaloMode::read, {""}, true});
    v.push_back({"u", md::HaloMode::read, {""}, true});
    v.push_back({"a", md::HaloMode::read, {""}, false});
    v.push_back({"b", md::HaloMode::read, {""}, false});
    v.push_back({"c", md::HaloMode::none, {""}, false});
    return v;
}

inline std::vector<sm::PassNode> fused_instance(const std::string& name, const std::vector<std::string>& sets,
                                                const std::vector<std::string>& lean_writes = {},
                                                const std::vector<sm::PartUse>& reads = {}) {
    std::vector<sm::PassNode> v;
    for (const md::Flavour fl : {md::Flavour::lean, md::Flavour::writing, md::Flavour::moments_only}) {
        sm::PassNode n;
        n.name = name;
        n.module = "";
        n.role = sm::PassRole::fused;
        n.flavour = fl;
        n.phases = {};
        n.sets = sets;
        n.reads = reads;
        for (const sm::PartUse& r : reads) n.reads_text.push_back(text_of(r.field, r.part));
        std::vector<std::string> w = lean_writes;
        if (fl != md::Flavour::lean) {
            w.push_back("rho");
            w.push_back("u");
        }
        if (fl == md::Flavour::moments_only) w = {"rho", "u"};
        for (const std::string& f : w) {
            n.writes.push_back({f, "", sm::Reach::own});
            n.writes_text.push_back(f);
        }
        for (const std::string& s : sets) {
            n.slots.push_back({s, sm::SlotUse::load});
            if (fl != md::Flavour::moments_only) n.slots.push_back({s, sm::SlotUse::store});
        }
        v.push_back(std::move(n));
    }
    return v;
}

inline sm::PassNode step_pass(const std::string& name, std::vector<std::string> after = {"fused"}, std::vector<std::string> before = {}) {
    sm::PassNode p;
    p.name = name;
    p.module = "mod." + name;
    p.phases = {md::PassPhase::step};
    p.after = std::move(after);
    p.before = std::move(before);
    return p;
}

inline sm::PassNode& reads_own(sm::PassNode& p, const std::string& field, const std::string& part = "") {
    p.reads_text.push_back(text_of(field, part));
    return p;
}
inline sm::PassNode& reads_nb(sm::PassNode& p, const std::string& field, const std::string& part = "") {
    p.reads.push_back({field, part, sm::Reach::neighbours});
    p.reads_text.push_back(text_of(field, part));
    return p;
}
inline sm::PassNode& writes_own(sm::PassNode& p, const std::string& field, const std::string& part = "") {
    p.writes.push_back({field, part, sm::Reach::own});
    p.writes_text.push_back(text_of(field, part));
    return p;
}
inline sm::PassNode& slot(sm::PassNode& p, const std::string& set, sm::SlotUse use) {
    p.slots.push_back({set, use});
    return p;
}

inline sm::ProgramGraph mock_graph(std::vector<sm::PassNode> passes) {
    sm::ProgramGraph g;
    g.fields = mock_fields();
    g.sets = {"f"};
    g.passes = std::move(passes);
    g.instances = {fused_instance("main", {"f"})};
    return g;
}

inline md::ModelConfig six_modules(md::WallMode wall, md::Elem storage = md::Elem::f32) {
    md::ModelConfig cfg;
    cfg.modules = {"lattice.d3q19", "streaming.inplace", "boundary.wall", "collision.srt", "force.uniform", "output.fields"};
    cfg.storage["f"] = storage;
    cfg.wall = wall;
    cfg.flavours = {md::Flavour::lean, md::Flavour::writing};
    cfg.block = md::BlockGeometry{{8, 6, 4}, {false, false, false}, 0};
    cfg.derived_outputs = {"rho", "u"};
    cfg.params["omega"] = md::ParamValue{{1.7}, false};
    return cfg;
}

inline md::ModuleRegistry load_modules() {
    md::ModuleRegistry reg;
    reg.load_tree(turbolbm_m08::modules_root());
    return reg;
}

}
