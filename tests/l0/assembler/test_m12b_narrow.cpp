#include "fixture_m11.hpp"

#include <cstdint>
#include <functional>
#include <string>
#include <vector>

#include "sim/scheduler/graph.hpp"

using namespace turbolbm_test_m11;
namespace sm = turbolbm::sim;

namespace {

class NarrowGen : public StubGen {
public:
    NarrowGen(std::string name, std::string body, std::function<void(FragmentDecl&)> edit) : StubGen(std::move(name), std::move(body)), edit_(std::move(edit)) {}
    void narrow(FragmentDecl& d, const ModelConfig&) const override { edit_(d); }

private:
    std::function<void(FragmentDecl&)> edit_;
};

Module generated_module(const std::string& name, std::vector<std::string> writes) {
    Module m = make_module(name);
    m.generator = "m12b_gen";
    FragSpec s;
    s.stage = Stage::observe;
    s.set = "f";
    s.reads = {"f.rho"};
    s.writes = std::move(writes);
    add_frag(m, s);
    return m;
}

const char* kBody = "FIELD_WRITE(rho, n, f.rho);\n";

}

TEST_CASE("a generator may only narrow: an added write or read is refused, naming generator, fragment and access") {
    SUBCASE("narrow() adds a write") {
        M11World w;
        w.add_enabled(generated_module("gen.add_w", {"rho"}));
        const NarrowGen gen("m12b_gen", kBody, [](FragmentDecl& d) { d.writes.push_back(acc("T", 0)); });
        const auto e = expect_assembly_error([&] { (void)run_with_generator(w, gen); });
        const std::string what = e.what();
        CHECK(contains(what, "ARCH-42"));
        CHECK(contains(what, "m12b_gen"));
        CHECK(contains(what, "gen.add_w/observe.f"));
        CHECK(contains(what, "T"));
    }
    SUBCASE("narrow() adds a read") {
        M11World w;
        w.add_enabled(generated_module("gen.add_r", {"rho"}));
        const NarrowGen gen("m12b_gen", kBody, [](FragmentDecl& d) { d.reads.push_back(acc("T", 0)); });
        const auto e = expect_assembly_error([&] { (void)run_with_generator(w, gen); });
        const std::string what = e.what();
        CHECK(contains(what, "ARCH-42"));
        CHECK(contains(what, "m12b_gen"));
        CHECK(contains(what, "gen.add_r/observe.f"));
        CHECK(contains(what, "T"));
    }
    SUBCASE("narrow() removes a declared write that the body does not use: assembles") {
        M11World w;
        w.add_enabled(generated_module("gen.rm", {"rho", "T"}));
        const NarrowGen gen("m12b_gen", kBody, [](FragmentDecl& d) {
            for (std::size_t i = 0; i < d.writes.size(); ++i)
                if (d.writes[i].text == "T") d.writes.erase(d.writes.begin() + static_cast<std::ptrdiff_t>(i--));
        });
        CHECK_NOTHROW((void)run_with_generator(w, gen));
    }
    SUBCASE("narrow() changes nothing: assembles") {
        M11World w;
        w.add_enabled(generated_module("gen.same", {"rho", "T"}));
        const NarrowGen gen("m12b_gen", kBody, [](FragmentDecl&) {});
        CHECK_NOTHROW((void)run_with_generator(w, gen));
    }
}

TEST_CASE("a narrowed generated module with a [[pass]]: the records of program_access name the module after the checked program is gone") {
    M11World w;
    Module m = generated_module("gen.np", {"rho", "T"});
    add_pass(m, "NP", "cells", {"T"}, {"T2:0"});
    w.add_enabled(std::move(m));

    ProgramAccess pa;
    {
        const NarrowGen gen("m12b_gen", kBody, [](FragmentDecl& d) {
            for (std::size_t i = 0; i < d.writes.size(); ++i)
                if (d.writes[i].text == "T") d.writes.erase(d.writes.begin() + static_cast<std::ptrdiff_t>(i--));
        });
        AssemblerHooks h = w.hooks();
        h.fragments = [&w, &gen](std::string_view n) -> const FragmentGenerator* {
            if (n == gen.name()) return &gen;
            if (n == "field_write") return &w.field_write;
            return nullptr;
        };
        pa = program_access(w.reg, w.cfg, h);
    }
    std::vector<std::vector<std::uint8_t>> junk;
    for (int i = 0; i < 6; ++i) junk.emplace_back(2u << 20, static_cast<std::uint8_t>(0xA0 + i));
    std::uint64_t sum = 0;
    for (const auto& v : junk) sum += v[v.size() / 2];
    CHECK(sum > 0);

    const sm::ProgramGraph g = sm::program_graph(w.reg, w.cfg, pa);
    const sm::PassNode* np = nullptr;
    for (const sm::PassNode& p : g.passes)
        if (p.name == "NP") np = &p;
    REQUIRE(np != nullptr);
    CHECK(np->module == "gen.np");
    CHECK(np->domain == "cells");
    CHECK(np->reads_text == std::vector<std::string>{"T"});
    CHECK(np->writes_text == std::vector<std::string>{"T2:0"});
    REQUIRE(np->writes.size() == 1);
    CHECK(np->writes[0].field == "T2");
    CHECK(np->writes[0].part == "0");
}
