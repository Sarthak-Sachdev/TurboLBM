#include "fixture_m12a.hpp"

#include <algorithm>
#include <cctype>

using namespace turbolbm_test_m12a;
using Seq = std::vector<std::string>;

namespace {

bool has_word(const std::string& text, const std::string& word) {
    const auto is_name = [](char c) { return std::isalnum(static_cast<unsigned char>(c)) != 0 || c == '_'; };
    for (std::size_t p = text.find(word); p != std::string::npos; p = text.find(word, p + 1)) {
        const bool left = p == 0 || !is_name(text[p - 1]);
        const bool right = p + word.size() >= text.size() || !is_name(text[p + word.size()]);
        if (left && right) return true;
    }
    return false;
}

}

TEST_CASE("schedule classes") {
    SUBCASE("plain graph: lean and writing, no pins") {
        const sm::Schedule s = sm::make_schedule(mock_graph({}));
        CHECK(class_names(s) == Seq{"lean", "writing"});
        CHECK((s.step_class("lean").flavour == md::Flavour::lean));
        CHECK((s.step_class("writing").flavour == md::Flavour::writing));
        CHECK_FALSE(s.step_class("lean").halo);
        CHECK_FALSE(s.step_class("writing").halo);
        CHECK(s.pins.empty());
        CHECK(seq(s.step_class("lean").passes) == Seq{"main", "X{f/ddf}"});
        CHECK(seq(s.step_class("writing").passes) == Seq{"main", "X{f/ddf}"});
        CHECK(seq(s.moments) == Seq{"main"});
        CHECK((s.moments[0].flavour == md::Flavour::moments_only));
    }
    SUBCASE("halo_fields {rho, u}: a third class writing+halo exchanges them with the populations") {
        const sm::Schedule s = sm::make_schedule(mock_graph({}), sm::ScheduleOptions{{"rho", "u"}});
        CHECK(class_names(s) == Seq{"lean", "writing", "writing+halo"});
        const sm::StepClass& wh = s.step_class("writing+halo");
        CHECK((wh.flavour == md::Flavour::writing));
        CHECK(wh.halo);
        CHECK_FALSE(s.step_class("writing").halo);
        CHECK(seq(wh.passes) == Seq{"main", "X{f/ddf,rho,u}"});
        CHECK(seq(s.step_class("writing").passes) == Seq{"main", "X{f/ddf}"});
        CHECK(seq(s.step_class("lean").passes) == Seq{"main", "X{f/ddf}"});
        CHECK((wh.passes[0].flavour == md::Flavour::writing));
        CHECK(wh.passes[1].exchange.size() == 3);
    }
    SUBCASE("a step pass that reads a derived field pins the writing flavour") {
        sm::PassNode p = step_pass("P");
        reads_own(p, "rho");
        const sm::Schedule s = sm::make_schedule(mock_graph({p}));
        CHECK(class_names(s) == Seq{"writing"});
        CHECK(s.pins == Seq{"P"});
        CHECK(seq(s.step_class("writing").passes) == Seq{"main", "P", "X{f/ddf}"});
        try {
            (void)s.step_class("lean");
            FAIL("step_class(lean) did not throw");
        } catch (const turbolbm::Error& e) {
            CHECK((e.kind() == turbolbm::ErrorKind::InvalidArgument));
        }
        const sm::Schedule h = sm::make_schedule(mock_graph({p}), sm::ScheduleOptions{{"rho"}});
        CHECK(class_names(h) == Seq{"writing", "writing+halo"});
        CHECK(h.pins == Seq{"P"});
    }
    SUBCASE("a pass that reads a field that is not derived does not pin") {
        sm::PassNode p = step_pass("P");
        reads_own(p, "a");
        const sm::Schedule s = sm::make_schedule(mock_graph({p}));
        CHECK(class_names(s) == Seq{"lean", "writing"});
        CHECK(s.pins.empty());
    }
    SUBCASE("a derived field read by a finalise pass does not pin") {
        sm::PassNode p;
        p.name = "Q";
        p.module = "mod.Q";
        reads_own(p, "rho");
        const sm::Schedule s = sm::make_schedule(mock_graph({p}));
        CHECK(class_names(s) == Seq{"lean", "writing"});
        CHECK(s.pins.empty());
    }
    SUBCASE("a consumer halo for a field that is not derived is an error naming it") {
        const std::string msg = config_error([&] { (void)sm::make_schedule(mock_graph({}), sm::ScheduleOptions{{"a"}}); });
        CHECK(has_word(msg, "a"));
    }
}

TEST_CASE("order") {
    SUBCASE("after fused follows the fused pass, before fused precedes it") {
        const sm::PassNode late = step_pass("Late", {"fused"});
        const sm::PassNode early = step_pass("Early", {}, {"fused"});
        const sm::Schedule s = sm::make_schedule(mock_graph({late, early}));
        CHECK(seq(s.step_class("lean").passes) == Seq{"Early", "main", "Late", "X{f/ddf}"});
    }
    SUBCASE("ties keep the enable order, then the manifest order") {
        const sm::Schedule s = sm::make_schedule(mock_graph({step_pass("P1"), step_pass("P2"), step_pass("P3")}));
        CHECK(seq(s.step_class("lean").passes) == Seq{"main", "P1", "P2", "P3", "X{f/ddf}"});
    }
    SUBCASE("after names another pass") {
        const sm::Schedule s = sm::make_schedule(mock_graph({step_pass("Pr", {"Ps"}), step_pass("Ps")}));
        CHECK(seq(s.step_class("lean").passes) == Seq{"main", "Ps", "Pr", "X{f/ddf}"});
    }
    SUBCASE("before names another pass") {
        const sm::Schedule s = sm::make_schedule(mock_graph({step_pass("Pa"), step_pass("Pb", {"fused"}, {"Pa"})}));
        CHECK(seq(s.step_class("lean").passes) == Seq{"main", "Pb", "Pa", "X{f/ddf}"});
    }
    SUBCASE("after names a module: after every pass of that module") {
        sm::PassNode pm = step_pass("Pm");
        pm.module = "mod.x";
        sm::PassNode pq = step_pass("Pq", {"fused", "mod.x"});
        const sm::Schedule s = sm::make_schedule(mock_graph({pq, pm}));
        CHECK(seq(s.step_class("lean").passes) == Seq{"main", "Pm", "Pq", "X{f/ddf}"});
    }
    SUBCASE("after names a fused instance") {
        sm::ProgramGraph g = mock_graph({step_pass("P", {"B"}), step_pass("Q", {}, {"A"})});
        g.sets = {"f", "g"};
        g.instances = {fused_instance("A", {"f"}), fused_instance("B", {"g"})};
        const sm::Schedule s = sm::make_schedule(g);
        const Seq lean = seq(s.step_class("lean").passes);
        REQUIRE(lean.size() >= 4);
        CHECK(lean.front() == "Q");
        const auto at = [&](const std::string& n) { return std::find(lean.begin(), lean.end(), n) - lean.begin(); };
        CHECK(at("Q") < at("A"));
        CHECK(at("A") < at("B"));
        CHECK(at("B") < at("P"));
    }
    SUBCASE("the token fused names every fused instance") {
        sm::ProgramGraph g = mock_graph({step_pass("Early", {}, {"fused"}), step_pass("Late", {"fused"})});
        g.sets = {"f", "g"};
        g.instances = {fused_instance("A", {"f"}), fused_instance("B", {"g"})};
        const sm::Schedule s = sm::make_schedule(g);
        const Seq lean = seq(s.step_class("lean").passes);
        const auto at = [&](const std::string& n) { return std::find(lean.begin(), lean.end(), n) - lean.begin(); };
        CHECK(at("Early") < at("A"));
        CHECK(at("A") < at("B"));
        CHECK(at("B") < at("Late"));
    }
    SUBCASE("a step pass without after and before has no path to the fused pass") {
        const std::string msg = config_error([&] { (void)sm::make_schedule(mock_graph({step_pass("lonely", {}, {})})); });
        CHECK(has_word(msg, "lonely"));
    }
    SUBCASE("a cycle names its passes") {
        const std::string msg = config_error([&] {
            (void)sm::make_schedule(mock_graph({step_pass("C1", {"C2"}, {"fused"}), step_pass("C2", {"C1"}, {"fused"})}));
        });
        CHECK(has_word(msg, "C1"));
        CHECK(has_word(msg, "C2"));
    }
    SUBCASE("an instance named like a [[pass]]") {
        const std::string msg = config_error([&] { (void)sm::make_schedule(mock_graph({step_pass("main")})); });
        CHECK(has_word(msg, "main"));
    }
    SUBCASE("finalise passes are sorted like the passes of a step") {
        sm::PassNode f2;
        f2.name = "F2";
        f2.module = "mod.F2";
        f2.after = {"F1"};
        sm::PassNode f1;
        f1.name = "F1";
        f1.module = "mod.F1";
        const sm::Schedule s = sm::make_schedule(mock_graph({f2, f1}));
        CHECK(seq(s.setup) == Seq{"F1", "F2", "main"});
        CHECK(seq(s.step_class("lean").passes) == Seq{"main", "X{f/ddf}"});
    }
    SUBCASE("a pass of the phases finalise and step runs in both sequences") {
        sm::PassNode p = step_pass("P");
        p.phases = {md::PassPhase::finalise, md::PassPhase::step};
        const sm::Schedule s = sm::make_schedule(mock_graph({p}));
        CHECK(seq(s.setup) == Seq{"P", "main"});
        CHECK(seq(s.step_class("lean").passes) == Seq{"main", "P", "X{f/ddf}"});
    }
}

TEST_CASE("order, entries across sequences") {
    SUBCASE("a finalise pass after fused: in setup, in no step class") {
        sm::PassNode f = step_pass("F", {"fused"});
        f.phases = {md::PassPhase::finalise};
        sm::Schedule s;
        REQUIRE_NOTHROW(s = sm::make_schedule(mock_graph({f})));
        CHECK(seq(s.setup) == Seq{"F", "main"});
        for (const sm::StepClass& c : s.steps) CHECK(seq(c.passes) == Seq{"main", "X{f/ddf}"});
    }
}

TEST_CASE("order, unknown name") {
    SUBCASE("a step pass after a name that names nothing") {
        const std::string msg = config_error([&] { (void)sm::make_schedule(mock_graph({step_pass("P", {"fused", "nope"})})); });
        CHECK(has_word(msg, "P"));
        CHECK(has_word(msg, "nope"));
    }
    SUBCASE("a finalise pass before a name that names nothing") {
        sm::PassNode f;
        f.name = "F";
        f.module = "mod.F";
        f.before = {"nope"};
        const std::string msg = config_error([&] { (void)sm::make_schedule(mock_graph({f})); });
        CHECK(has_word(msg, "F"));
        CHECK(has_word(msg, "nope"));
    }
    SUBCASE("a name of a pass of the other sequence is ignored") {
        sm::PassNode q;
        q.name = "Q";
        q.module = "mod.Q";
        const sm::Schedule s = sm::make_schedule(mock_graph({step_pass("P", {"fused", "Q"}), q}));
        CHECK(seq(s.step_class("lean").passes) == Seq{"main", "P", "X{f/ddf}"});
        CHECK(seq(s.setup) == Seq{"Q", "main"});
    }
}

TEST_CASE("order, path through another pass") {
    sm::ProgramGraph g = mock_graph({step_pass("P", {"A"}, {"B"}), step_pass("Q", {}, {"P"})});
    g.sets = {"f", "g"};
    g.instances = {fused_instance("A", {"g"}), fused_instance("B", {"f"})};
    sm::Schedule s;
    REQUIRE_NOTHROW(s = sm::make_schedule(g));
    Seq passes;
    for (const std::string& n : seq(s.step_class("lean").passes))
        if (n.rfind("X{", 0) != 0) passes.push_back(n);
    CHECK(passes == Seq{"A", "Q", "P", "B"});
}

TEST_CASE("order, module without a pass") {
    SUBCASE("a module that is active but has no pass is a known name") {
        sm::ProgramGraph g = mock_graph({step_pass("P", {"fused", "collision.srt"})});
        g.modules = {"collision.srt"};
        sm::Schedule s;
        REQUIRE_NOTHROW(s = sm::make_schedule(g));
        CHECK(seq(s.step_class("lean").passes) == Seq{"main", "P", "X{f/ddf}"});
    }
    SUBCASE("program_graph lists the enabled modules in enable order") {
        const md::ModuleRegistry reg = load_modules();
        const md::ModelConfig cfg = six_modules(md::WallMode::one_step);
        CHECK(sm::program_graph(reg, cfg).modules ==
              Seq{"lattice.d3q19", "streaming.inplace", "boundary.wall", "collision.srt", "force.uniform", "output.fields"});
    }
}
