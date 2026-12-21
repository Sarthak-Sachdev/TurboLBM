#include <ostream>

#include <doctest/doctest.h>

#include <algorithm>
#include <string>
#include <vector>

#include "../../common/m17a_support.hpp"
#include "../assembler/m17b_support.hpp"
#include "model/program/program.hpp"
#include "sim/core/schedule.hpp"
#include "sim/scheduler/graph.hpp"

using namespace turbolbm_m17b;
using turbolbm_m17a::TempTree;
using turbolbm_m17a::write_and_parse;

namespace {

namespace sm = turbolbm::sim;

const char* kProviderToml = "[module]\nname = \"test.provider_x\"\nprovides = [\"x:f\"]\n";

std::string pass_toml(const std::string& when_line) {
    return "[module]\nname = \"test.pass_when\"\n\n[[pass]]\nname = \"probe\"\ndomain = \"cells\"\nfile = \"probe.clh\"\nreads = [\"celltype\"]\nwrites = []\nphase = [\"finalise\"]\n" + when_line + "\n";
}

std::vector<std::string> names_of(const std::vector<sm::ScheduledPass>& v) {
    std::vector<std::string> n;
    for (const sm::ScheduledPass& p : v) n.push_back(p.name);
    return n;
}

bool contains_name(const std::vector<std::string>& v, const std::string& s) { return std::find(v.begin(), v.end(), s) != v.end(); }

std::vector<std::string> finalise_core(const std::vector<sm::ScheduledPass>& setup) {
    std::vector<std::string> out;
    for (const sm::ScheduledPass& p : setup)
        if (p.name == "wall_adjacent_tag" || p.name == "prepare" || p.name == "init") out.push_back(p.name);
    return out;
}

md::ModelConfig config_without_force(const Lat& lat, const char* streaming, md::WallMode wall) {
    md::ModelConfig c = config(lat, streaming, wall);
    c.modules.erase(std::find(c.modules.begin(), c.modules.end(), "force.uniform"));
    return c;
}

}

TEST_CASE("[[pass]] when: `when` is selected by an enabled provider, `!when` by its absence, no `when` always") {
    TempTree tmp("m16_when");
    const md::Module provider = write_and_parse(tmp, "provider", kProviderToml);
    const md::Module with_when = write_and_parse(tmp, "pass_when", pass_toml("when = \"x:f\""), {{"probe.clh", ""}});
    REQUIRE(with_when.passes.size() == 1);
    REQUIRE(with_when.passes[0].when.has_value());
    CHECK(*with_when.passes[0].when == "x:f");
    const md::Module no_when = write_and_parse(tmp, "pass_plain", pass_toml(""), {{"probe.clh", ""}});
    REQUIRE(no_when.passes.size() == 1);
    CHECK_FALSE(no_when.passes[0].when.has_value());

    md::ModuleRegistry reg = registry_with();
    reg.add(provider);
    const std::vector<std::string> base = {"lattice.d2q9", "streaming.inplace", "boundary.wall", "collision.srt", "output.fields"};
    std::vector<std::string> with_provider = base;
    with_provider.push_back("test.provider_x");
    const md::ActiveSet on = md::resolve(reg, with_provider);
    const md::ActiveSet off = md::resolve(reg, base);

    md::PassDecl positive = with_when.passes[0];
    md::PassDecl negative = positive;
    negative.when = "!x:f";
    md::PassDecl plain = no_when.passes[0];
    CHECK(md::pass_selected(on, positive));
    CHECK_FALSE(md::pass_selected(off, positive));
    CHECK_FALSE(md::pass_selected(on, negative));
    CHECK(md::pass_selected(off, negative));
    CHECK(md::pass_selected(on, plain));
    CHECK(md::pass_selected(off, plain));
    md::PassDecl by_name = positive;
    by_name.when = "test.provider_x";
    CHECK(md::pass_selected(on, by_name));
    CHECK_FALSE(md::pass_selected(off, by_name));
}

TEST_CASE("[[pass]] when: the grammar of the fragment key; an empty string and two words are E_MANIFEST") {
    TempTree tmp("m16_when_bad");
    for (const char* bad : {"when = \"\"", "when = \"a b\""}) {
        INFO(bad);
        const md::AssemblyError e = turbolbm_m17a::expect_assembly_error([&] { write_and_parse(tmp, "bad", pass_toml(bad), {{"probe.clh", ""}}); });
        CHECK(e.code() == md::ErrorCode::E_MANIFEST);
        CHECK(std::string(e.what()).find("when") != std::string::npos);
    }
    for (const char* good : {"when = \"x:f\"", "when = \"!x:f\""}) {
        INFO(good);
        CHECK_NOTHROW(write_and_parse(tmp, "good", pass_toml(good), {{"probe.clh", ""}}));
    }
}

TEST_CASE("key `force`: allowed on a vec3 parameter and an f32 vector(3) field, E_MANIFEST naming module and name elsewhere") {
    TempTree tmp("m16_force_key");
    const std::string vec_param =
        "[module]\nname = \"test.fvec\"\n\n[[param]]\nname = \"probe_force\"\ntype = \"vec3\"\ndefault = [0.0, 0.0, 0.0]\nforce = true\n";
    const std::string f32_param = "[module]\nname = \"test.fscalar_param\"\n\n[[param]]\nname = \"probe_scalar\"\ntype = \"f32\"\ndefault = 0.0\nforce = true\n";
    const std::string plain_param = "[module]\nname = \"test.fplain\"\n\n[[param]]\nname = \"probe_plain\"\ntype = \"f32\"\ndefault = 0.0\n";
    const auto field_toml = [](const std::string& name, const std::string& kind, const std::string& force_line) {
        return "[module]\nname = \"test.fld_" + name + "\"\n\n[[field]]\nname = \"" + name + "\"\nelement = \"f32\"\nkind = \"" + kind +
               "\"\nmirror = \"mirrored\"\nhalo = \"none\"\npersistence = \"checkpointed\"\nsi_exponents = [0, 0, 0, 0]\n" + force_line + "\n";
    };

    const md::Module ok_param = write_and_parse(tmp, "ok_param", vec_param);
    REQUIRE(ok_param.params.size() == 1);
    CHECK(ok_param.params[0].force);
    CHECK_FALSE(write_and_parse(tmp, "plain_param", plain_param).params[0].force);
    const md::Module ok_field = write_and_parse(tmp, "ok_field", field_toml("probe_vec", "vector(3)", "force = true"));
    REQUIRE(ok_field.fields.size() == 1);
    CHECK(ok_field.fields[0].force);
    CHECK_FALSE(write_and_parse(tmp, "plain_field", field_toml("probe_plain_vec", "vector(3)", "")).fields[0].force);

    {
        const md::AssemblyError e = turbolbm_m17a::expect_assembly_error([&] { write_and_parse(tmp, "bad_param", f32_param); });
        CHECK(e.code() == md::ErrorCode::E_MANIFEST);
        const std::string w = e.what();
        CHECK(w.find("test.fscalar_param") != std::string::npos);
        CHECK(w.find("probe_scalar") != std::string::npos);
    }
    {
        const md::AssemblyError e = turbolbm_m17a::expect_assembly_error([&] { write_and_parse(tmp, "bad_field", field_toml("probe_scalar_field", "scalar", "force = true")); });
        CHECK(e.code() == md::ErrorCode::E_MANIFEST);
        const std::string w = e.what();
        CHECK(w.find("test.fld_probe_scalar_field") != std::string::npos);
        CHECK(w.find("probe_scalar_field") != std::string::npos);
    }
}

TEST_CASE("a pass that is not selected is absent from the access records, both schedules and the tail kernels; the selected one is present") {
    const md::ModuleRegistry reg = registry_with();
    for (const Lat* lat : {&kD2Q9, &kD3Q19}) {
        for (const char* streaming : {"streaming.inplace", "streaming.two_array"}) {
            for (const bool force : {false, true}) {
                INFO(lat->module << " " << streaming << (force ? " with force.uniform" : " without a force module"));
                const md::ModelConfig cfg = force ? config(*lat, streaming, md::WallMode::one_step) : config_without_force(*lat, streaming, md::WallMode::one_step);
                const md::ProgramSource source = md::assemble(reg, cfg);
                const md::ActiveSet active = md::resolve(reg, cfg.modules);

                std::vector<std::string> pass_names;
                for (const md::PassAccess& p : md::program_access(reg, cfg).passes) pass_names.push_back(p.name);
                CHECK(contains_name(pass_names, "prepare") == force);
                CHECK(contains_name(pass_names, "init"));

                std::vector<std::string> kernel_names;
                for (const md::KernelInfo& k : source.kernels) kernel_names.push_back(k.name);
                CHECK(contains_name(kernel_names, "prepare_f") == force);
                CHECK(contains_name(kernel_names, "init_f"));
                CHECK((source.text.find("kernel prepare_") != std::string::npos) == force);

                const sm::Schedule proto = sm::prototype_schedule(source, active, cfg);
                sm::Schedule computed = sm::make_schedule(sm::program_graph(reg, cfg), sm::ScheduleOptions{});
                sm::bind_kernels(computed, source);
                const bool in_place = std::string(streaming) == "streaming.inplace";
                std::vector<std::string> want;
                if (in_place) want.push_back("wall_adjacent_tag");
                if (force) want.push_back("prepare");
                want.push_back("init");
                CHECK(finalise_core(proto.setup) == want);
                CHECK(finalise_core(computed.setup) == want);
                CHECK(contains_name(names_of(proto.setup), "prepare") == force);
                CHECK(contains_name(names_of(computed.setup), "prepare") == force);
                for (const sm::StepClass& c : proto.steps) CHECK_FALSE(contains_name(names_of(c.passes), "prepare"));
                for (const sm::StepClass& c : computed.steps) CHECK_FALSE(contains_name(names_of(c.passes), "prepare"));
                CHECK_FALSE(contains_name(names_of(computed.moments), "prepare"));
            }
        }
    }
}
