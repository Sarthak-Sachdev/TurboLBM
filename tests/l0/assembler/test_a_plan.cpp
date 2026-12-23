#include <doctest/doctest.h>

#include <algorithm>

#include "fixture_a.hpp"

using namespace turbolbm_test_a;

namespace {

std::vector<std::string> kernel_names(const ProgramSource& ps) {
    std::vector<std::string> v;
    for (const auto& k : ps.kernels) v.push_back(k.name);
    std::sort(v.begin(), v.end());
    return v;
}

}

TEST_CASE("requires and conflicts: a missing lattice names the requirement") {
    World w;
    w.disable("lattice.d3q19");
    const auto e = expect_assembly_error([&] { w.run(); });
    CHECK((e.code() == ErrorCode::E_REQUIRES));
    CHECK(e.module() == "collision.srt");
    CHECK(contains(e.what(), "equilibrium:f"));
    CHECK(w.front.total_calls() == 0);
}

TEST_CASE("requires and conflicts: a conflict") {
    World w;
    Module bad = make_module("conflict.x");
    bad.conflicts = {"collision.srt"};
    w.add_enabled(std::move(bad));
    const auto e = expect_assembly_error([&] { w.run(); });
    CHECK((e.code() == ErrorCode::E_CONFLICT));
    CHECK(contains(e.what(), "collision.srt"));
    CHECK(w.front.total_calls() == 0);
}

TEST_CASE("default instance: main with all declared sets, flavours lean and writing") {
    World w;
    const auto ps = w.run();
    CHECK(kernel_names(ps) == std::vector<std::string>{"fused_main_lean", "fused_main_writing"});
    for (const auto& k : ps.kernels) CHECK(k.instance == "main");
    CHECK(contains(ps.text, "KERNEL void fused_main_lean("));
    CHECK(contains(ps.text, "KERNEL void fused_main_writing("));
    CHECK(ps.kernels[0].args.size() == 2u);
    REQUIRE(w.front.seen.size() == 2u);
    for (const auto& k : w.front.seen) {
        CHECK(k.instance == "main");
        CHECK(k.sets == std::vector<std::string>{"f"});
        CHECK((k.last == Stage::store));
        CHECK(k.suffix == (k.flavour == turbolbm::model::Flavour::lean ? "lean" : "writing"));
        const std::set<std::string> params(k.params.begin(), k.params.end());
        CHECK(params == std::set<std::string>{"omega", "body_force"});
        CHECK(k.params.size() == 2u);
    }
}

TEST_CASE("two instances: four kernels, one per instance and flavour") {
    World w;
    add_phase_set(w);
    w.cfg.instances = {{"main", {"f"}}, {"phase", {"g"}}};
    const auto ps = w.run();
    CHECK(kernel_names(ps) == std::vector<std::string>{"fused_main_lean", "fused_main_writing", "fused_phase_lean",
                                                       "fused_phase_writing"});
    for (const auto& k : ps.kernels) CHECK(k.instance == (contains(k.name, "_main_") ? "main" : "phase"));
    REQUIRE(w.front.seen.size() == 4u);

    const auto phase = kernel_text(ps.text, "fused_phase_lean");
    REQUIRE(!phase.empty());
    CHECK(contains(squash(phase), "struct locals_g g;"));
    CHECK_FALSE(contains(phase, "locals_f"));
    CHECK_FALSE(contains(phase, "wall_guard"));
    CHECK_FALSE(contains(phase, "body_force"));
    CHECK(contains(phase, "g_load_in("));
    CHECK(contains(phase, "/* phase.g: g_collide.clh */"));
    CHECK(contains(squash(phase), "if (!g.update) return;"));

    const auto main = kernel_text(ps.text, "fused_main_lean");
    REQUIRE(!main.empty());
    CHECK(contains(squash(main), "struct locals_f f;"));
    CHECK_FALSE(contains(main, "locals_g"));
    CHECK_FALSE(contains(main, "g_collide"));
    CHECK(contains(main, "body_force"));

    CHECK(count_of(squash(ps.text), "struct locals_f {") == 1u);
    CHECK(count_of(squash(ps.text), "struct locals_g {") == 1u);
}

TEST_CASE("one instance with two sets: guard and per-set tests") {
    World w;
    add_phase_set(w);
    w.cfg.instances = {{"main", {"f", "g"}}};
    const auto ps = w.run();
    const auto body = squash(kernel_text(ps.text, "fused_main_lean"));
    CHECK(contains(body, "if (!f.update && !g.update) return;"));
    CHECK(contains(body, "if (g.update) {"));
    CHECK(contains(body, "if (f.update) {"));
    CHECK(contains(body, "struct locals_f f;"));
    CHECK(contains(body, "struct locals_g g;"));
    CHECK(pos_of(body, "collision.srt: srt_collide.clh") < pos_of(body, "phase.g: g_collide.clh"));
}

TEST_CASE("one instance with two sets: sets follow the instance order, not the enable order") {
    World w;
    add_phase_set(w);
    w.cfg.instances = {{"main", {"g", "f"}}};
    const auto body = squash(kernel_text(w.run().text, "fused_main_lean"));
    CHECK(pos_of(body, "phase.g: g_collide.clh") < pos_of(body, "collision.srt: srt_collide.clh"));
}

TEST_CASE("unknown names: instance set and fragment set") {
    SUBCASE("an instance names a set nobody declares") {
        World w;
        w.cfg.instances = {{"main", {"zzz"}}};
        const auto e = expect_assembly_error([&] { w.run(); });
        CHECK((e.code() == ErrorCode::E_UNKNOWN_NAME));
        CHECK(e.requirement() == "ARCH-39");
        CHECK(contains(e.what(), "zzz"));
    }
    SUBCASE("a fragment names a set nobody declares") {
        World w;
        w.add_enabled(one_fragment_module("set.h", Stage::observe, "h", "h.clh", "const int x = 0;\n", {}, {}));
        const auto e = expect_assembly_error([&] { w.run(); });
        CHECK((e.code() == ErrorCode::E_UNKNOWN_NAME));
        CHECK(e.module() == "set.h");
        CHECK(contains(e.what(), "h"));
    }
}

TEST_CASE("streaming swap: texts differ only in gen:streaming.* and gen:kernel_head spans") {
    World a;
    const auto pa = a.run();

    World b;
    b.cfg.streaming["f"] = "streaming.two_array";
    const auto pb = b.run();

    CHECK(pa.text != pb.text);
    CHECK(without_streaming_and_head(pa) == without_streaming_and_head(pb));
    CHECK_FALSE(without_streaming_and_head(pa).empty());

    REQUIRE(!pa.kernels.empty());
    REQUIRE(!pb.kernels.empty());
    CHECK(pa.kernels[0].args[0].name == "pop_f");
    CHECK(pb.kernels[0].args[0].name == "pop_f_a");
    CHECK(pb.kernels[0].args[1].name == "pop_f_b");
    CHECK(contains(pb.text, "pop_f_a"));
    CHECK_FALSE(contains(pa.text, "pop_f_a"));
    bool found = false;
    for (const auto& o : origins(pb))
        if (o && o->file == "gen:streaming.two_array") found = true;
    CHECK(found);
    for (const auto& o : origins(pb)) {
        REQUIRE(o.has_value());
        CHECK(o->file != "gen:streaming.inplace");
    }
}

TEST_CASE("A.3 generators: an unknown streaming generator") {
    World w;
    w.cfg.streaming["f"] = "streaming.bogus";
    const auto e = expect_assembly_error([&] { w.run(); });
    CHECK((e.code() == ErrorCode::E_UNKNOWN_GENERATOR));
    CHECK(contains(e.what(), "streaming.bogus"));
}

TEST_CASE("A.3 generators: a generated fragment whose generator the hooks do not know") {
    World w;
    w.field_write_known = false;
    w.cfg.derived_outputs = {"rho"};
    w.enable("output.fields");
    const auto e = expect_assembly_error([&] { w.run(); });
    CHECK((e.code() == ErrorCode::E_UNKNOWN_GENERATOR));
    CHECK(e.module() == "output.fields");
    CHECK(contains(e.what(), "field_write"));
}

TEST_CASE("A.3 generators: a module that is not enabled needs no generator") {
    World w;
    w.field_write_known = false;
    CHECK_NOTHROW(w.run());
}
