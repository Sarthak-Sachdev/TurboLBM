#include <algorithm>

#include "fixture_m12a.hpp"

using namespace turbolbm_test_m12a;
using Seq = std::vector<std::string>;

namespace {

std::shared_ptr<const md::CellClass> kind(const char* value) {
    md::CellClass c;
    c.op = md::CellClass::Op::atom;
    c.group = "kind";
    c.value = value;
    return std::make_shared<const md::CellClass>(std::move(c));
}

md::CelltypeLayout layout() {
    md::BitGroupRequest r;
    r.name = "kind";
    r.width = 2;
    r.values = {"fluid", "wall", "moving_wall"};
    return md::CelltypeLayout::allocate(std::vector<md::BitGroupRequest>{r});
}

sm::PassNode& writes_cls(sm::PassNode& p, std::shared_ptr<const md::CellClass> cls) {
    p.writes.push_back({"a", "", sm::Reach::own, std::move(cls)});
    p.writes_text.push_back("a");
    return p;
}
sm::PassNode& reads_cls(sm::PassNode& p, std::shared_ptr<const md::CellClass> cls) {
    p.reads.push_back({"a", "", sm::Reach::neighbours, std::move(cls)});
    p.reads_text.push_back("a");
    return p;
}

sm::ProgramGraph graph_of(std::vector<sm::PassNode> passes) {
    sm::ProgramGraph g = mock_graph(std::move(passes));
    g.layout = layout();
    return g;
}

}

TEST_CASE("a write of F in kind:wall and a neighbour read of F in kind:wall: an exchange of F right before the reader") {
    sm::PassNode a = step_pass("A");
    writes_cls(a, kind("wall"));
    sm::PassNode b = step_pass("B", {"A"});
    reads_cls(b, kind("wall"));
    const sm::Schedule s = sm::make_schedule(graph_of({a, b}));
    INFO("lean: " << [&] { std::string t; for (const std::string& x : seq(s.step_class("lean").passes)) t += x + " "; return t; }());
    CHECK(seq(s.step_class("lean").passes) == Seq{"main", "A", "X{a}", "B", "X{f/ddf}"});
}

TEST_CASE("a write of F in kind:wall and a neighbour read of F in kind:fluid: no exchange of F") {
    sm::PassNode a = step_pass("A");
    writes_cls(a, kind("wall"));
    sm::PassNode b = step_pass("B", {"A"});
    reads_cls(b, kind("fluid"));
    const sm::Schedule s = sm::make_schedule(graph_of({a, b}));
    INFO("lean: " << [&] { std::string t; for (const std::string& x : seq(s.step_class("lean").passes)) t += x + " "; return t; }());
    CHECK(seq(s.step_class("lean").passes) == Seq{"main", "A", "B", "X{f/ddf}"});
}

TEST_CASE("a write in kind:fluid followed by an unclassed write, then a neighbour read in kind:wall: an exchange before the reader") {
    sm::PassNode a = step_pass("A");
    writes_cls(a, kind("fluid"));
    sm::PassNode a2 = step_pass("A2", {"A"});
    writes_own(a2, "a");
    sm::PassNode b = step_pass("B", {"A2"});
    reads_cls(b, kind("wall"));
    const sm::Schedule s = sm::make_schedule(graph_of({a, a2, b}));
    INFO("lean: " << [&] { std::string t; for (const std::string& x : seq(s.step_class("lean").passes)) t += x + " "; return t; }());
    CHECK(seq(s.step_class("lean").passes) == Seq{"main", "A", "A2", "X{a}", "B", "X{f/ddf}"});
}

namespace {

sm::ProgramGraph fused_graph(std::shared_ptr<const md::CellClass> writing_cls) {
    sm::ProgramGraph g = graph_of({});
    std::vector<sm::PassNode> inst = fused_instance("main", {"f"});
    for (sm::PassNode& n : inst) {
        reads_cls(n, kind("wall"));
        if (n.flavour == md::Flavour::lean) writes_cls(n, kind("fluid"));
        if (n.flavour == md::Flavour::writing) writes_cls(n, writing_cls);
    }
    g.instances = {inst};
    return g;
}

}

TEST_CASE("fused instance: lean writes F in kind:fluid, writing writes F in kind:wall, both read F at neighbours in kind:wall: the lean class exchanges F before the fused pass") {
    const sm::Schedule s = sm::make_schedule(fused_graph(kind("wall")));
    const Seq lean = seq(s.step_class("lean").passes);
    INFO("lean: " << [&] { std::string t; for (const std::string& x : lean) t += x + " "; return t; }());
    REQUIRE(lean.size() >= 2);
    const auto main_at = std::find(lean.begin(), lean.end(), "main");
    REQUIRE(main_at != lean.end());
    CHECK(std::find(lean.begin(), main_at, "X{a}") != main_at);
}

TEST_CASE("fused instance as above with the writing node's write unclassed: the same expectation") {
    const sm::Schedule s = sm::make_schedule(fused_graph(nullptr));
    const Seq lean = seq(s.step_class("lean").passes);
    INFO("lean: " << [&] { std::string t; for (const std::string& x : lean) t += x + " "; return t; }());
    const auto main_at = std::find(lean.begin(), lean.end(), "main");
    REQUIRE(main_at != lean.end());
    CHECK(std::find(lean.begin(), main_at, "X{a}") != main_at);
}
