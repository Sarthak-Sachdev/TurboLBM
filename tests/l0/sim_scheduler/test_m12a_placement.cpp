#include "fixture_m12a.hpp"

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

TEST_CASE("first neighbour reader") {
    sm::PassNode p1 = step_pass("P1", {}, {"fused"});
    writes_own(p1, "a");
    sm::PassNode p2 = step_pass("P2", {}, {"fused"});
    reads_own(p2, "a");
    sm::PassNode p3 = step_pass("P3");
    reads_nb(p3, "a");
    const sm::Schedule s = sm::make_schedule(mock_graph({p1, p2, p3}));

    CHECK(class_names(s) == Seq{"lean", "writing"});
    CHECK(seq(s.step_class("lean").passes) == Seq{"P1", "P2", "main", "X{a}", "P3", "X{f/ddf}"});
    CHECK(seq(s.step_class("writing").passes) == Seq{"P1", "P2", "main", "X{a}", "P3", "X{f/ddf}"});
    const auto& lean = s.step_class("lean").passes;
    CHECK((lean[2].role == sm::PassRole::fused));
    CHECK((lean[2].flavour == md::Flavour::lean));
    CHECK((s.step_class("writing").passes[2].flavour == md::Flavour::writing));
    CHECK((lean[3].role == sm::PassRole::exchange));
    CHECK(lean[3].name == "exchange");
    CHECK(lean[3].kernel.empty());
    CHECK(lean[3].domain == "halo");
    CHECK((lean[3].exchange[0].mode == md::HaloMode::read));
    CHECK((lean[5].exchange[0].mode == md::HaloMode::ddf));
}

TEST_CASE("per part") {
    SUBCASE("only the part that changed travels") {
        sm::PassNode p1 = step_pass("P1");
        writes_own(p1, "celltype", "mark");
        sm::PassNode p2 = step_pass("P2");
        reads_nb(p2, "celltype");
        const sm::Schedule s = sm::make_schedule(mock_graph({p1, p2}));
        CHECK(seq(s.step_class("lean").passes) == Seq{"main", "P1", "X{celltype:mark}", "P2", "X{f/ddf}"});
    }
    SUBCASE("a part that nobody wrote is not exchanged") {
        sm::PassNode p1 = step_pass("P1");
        writes_own(p1, "celltype", "mark");
        sm::PassNode p2 = step_pass("P2");
        reads_nb(p2, "celltype", "phase");
        const sm::Schedule s = sm::make_schedule(mock_graph({p1, p2}));
        CHECK(seq(s.step_class("lean").passes) == Seq{"main", "P1", "P2", "X{f/ddf}"});
        CHECK(seq(s.setup) == Seq{"main", "X{celltype:phase}"});
    }
    SUBCASE("a pass that writes the whole field makes every part due") {
        sm::PassNode p1 = step_pass("P1");
        writes_own(p1, "celltype");
        sm::PassNode p2 = step_pass("P2");
        reads_nb(p2, "celltype", "phase");
        const sm::Schedule s = sm::make_schedule(mock_graph({p1, p2}));
        CHECK(seq(s.step_class("lean").passes) == Seq{"main", "P1", "X{celltype:phase}", "P2", "X{f/ddf}"});
    }
}

TEST_CASE("parts due together") {
    sm::PassNode p1 = step_pass("P1");
    writes_own(p1, "a");
    sm::PassNode p2 = step_pass("P2");
    writes_own(p2, "b");
    sm::PassNode p3 = step_pass("P3");
    reads_nb(p3, "a");
    reads_nb(p3, "b");
    const sm::Schedule s = sm::make_schedule(mock_graph({p1, p2, p3}));
    CHECK(seq(s.step_class("lean").passes) == Seq{"main", "P1", "P2", "X{a,b}", "P3", "X{f/ddf}"});
}

TEST_CASE("refile") {
    sm::PassNode r = step_pass("R");
    slot(r, "f", sm::SlotUse::refile);
    r.reads_text = {"f:raw"};
    r.writes_text = {"f:raw"};
    const sm::Schedule s = sm::make_schedule(mock_graph({r}));
    const auto& lean = s.step_class("lean").passes;
    CHECK(seq(lean) == Seq{"main", "X{f/ddf}", "R", "X{f/ddf}"});
    CHECK(parity_text(lean[0]) == "f0");
    CHECK(parity_text(lean[1]) == "f1");
    CHECK(parity_text(lean[2]) == "f1");
    CHECK(parity_text(lean[3]) == "f1");
}

TEST_CASE("write_in") {
    SUBCASE("before the fused pass: no exchange between the write_in and the load") {
        sm::PassNode w = step_pass("W", {}, {"fused"});
        slot(w, "f", sm::SlotUse::write_in);
        w.writes_text = {"f:incoming"};
        const sm::Schedule s = sm::make_schedule(mock_graph({w}));
        CHECK(seq(s.step_class("lean").passes) == Seq{"W", "main", "X{f/ddf}"});
        CHECK(seq(s.step_class("writing").passes) == Seq{"W", "main", "X{f/ddf}"});
    }
    SUBCASE("after the fused pass: an exchange falls between the write_in and the next load (the step boundary)") {
        sm::PassNode w = step_pass("W");
        slot(w, "f", sm::SlotUse::write_in);
        w.writes_text = {"f:incoming"};
        const std::string msg = config_error([&] { (void)sm::make_schedule(mock_graph({w})); });
        CHECK(has_word(msg, "W"));
        CHECK(has_word(msg, "f"));
        CHECK(contains(msg, "step boundary"));
    }
    SUBCASE("a store between the write_in and the fused pass: the exchange is due before the loading pass") {
        sm::PassNode w = step_pass("W", {}, {"fused"});
        slot(w, "f", sm::SlotUse::write_in);
        w.writes_text = {"f:incoming"};
        sm::PassNode st = step_pass("S", {}, {"fused"});
        slot(st, "f", sm::SlotUse::store);
        st.writes_text = {"f:outgoing"};
        const std::string msg = config_error([&] { (void)sm::make_schedule(mock_graph({w, st})); });
        CHECK(has_word(msg, "W"));
        CHECK(has_word(msg, "f"));
        CHECK(has_word(msg, "main"));
    }
}

TEST_CASE("halo errors") {
    SUBCASE("a read at neighbours of a field with halo none") {
        sm::PassNode p = step_pass("peek");
        p.reads.push_back({"c", "", sm::Reach::neighbours});
        p.reads_text = {"c"};
        const std::string msg = config_error([&] { (void)sm::make_schedule(mock_graph({p})); });
        CHECK(has_word(msg, "peek"));
        CHECK(has_word(msg, "c"));
    }
    SUBCASE("a write at neighbours of a field whose halo is read") {
        sm::PassNode p = step_pass("poke");
        p.writes.push_back({"a", "", sm::Reach::neighbours});
        p.writes_text = {"a"};
        const std::string msg = config_error([&] { (void)sm::make_schedule(mock_graph({p})); });
        CHECK(has_word(msg, "poke"));
        CHECK(has_word(msg, "a"));
    }
    SUBCASE("a read at neighbours of a field with halo read is fine") {
        sm::PassNode p = step_pass("peek");
        reads_nb(p, "a");
        CHECK_NOTHROW((void)sm::make_schedule(mock_graph({p})));
    }
}

TEST_CASE("two instances") {
    sm::PassNode p = step_pass("P", {"A"}, {"B"});
    slot(p, "g", sm::SlotUse::load);
    slot(p, "f", sm::SlotUse::load);
    sm::ProgramGraph g;
    g.fields = mock_fields();
    g.sets = {"f", "g"};
    g.passes = {p};
    g.instances = {fused_instance("A", {"g"}, {"a"}), fused_instance("B", {"f"}, {}, {{"a", "", sm::Reach::neighbours}})};
    const sm::Schedule s = sm::make_schedule(g);

    const auto& lean = s.step_class("lean").passes;
    CHECK(seq(lean) == Seq{"A", "X{g/ddf}", "P", "X{a}", "B", "X{f/ddf}"});
    CHECK(seq(s.step_class("writing").passes) == Seq{"A", "X{g/ddf}", "P", "X{a}", "B", "X{f/ddf}"});
    REQUIRE(lean.size() == 6);
    CHECK(parity_text(lean[0]) == "g0");
    CHECK(parity_text(lean[1]) == "g1");
    CHECK(parity_text(lean[2]) == "f0 g1");
    CHECK(parity_text(lean[4]) == "f0");
    CHECK(parity_text(lean[5]) == "f1");
    CHECK((lean[0].role == sm::PassRole::fused));
    CHECK((lean[4].role == sm::PassRole::fused));
    REQUIRE(s.sets.size() == 2);
    CHECK(s.sets[0].set == "f");
    CHECK(s.sets[0].phase == 0);
    CHECK(s.sets[1].set == "g");
    CHECK(s.sets[1].phase == 0);
}

TEST_CASE("raw read is no refile") {
    sm::PassNode r = step_pass("R");
    r.reads_text = {"f:raw"};
    const sm::Schedule s = sm::make_schedule(mock_graph({r}));
    CHECK(seq(s.step_class("lean").passes) == Seq{"main", "R", "X{f/ddf}"});
}

TEST_CASE("dirty part carried across steps") {
    sm::PassNode q = step_pass("Q", {}, {"fused"});
    reads_nb(q, "a");
    sm::PassNode p = step_pass("P");
    writes_own(p, "a");
    const sm::Schedule s = sm::make_schedule(mock_graph({q, p}));
    CHECK(seq(s.step_class("lean").passes) == Seq{"Q", "main", "P", "X{f/ddf,a}"});
}
