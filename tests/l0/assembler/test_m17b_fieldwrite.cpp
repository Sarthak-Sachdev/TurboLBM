#include <ostream>

#include <doctest/doctest.h>

#include <string>
#include <vector>

#include "m17b_support.hpp"
#include "model/assembler/field_write.hpp"

using namespace turbolbm_m17b;

namespace {

const char* kPrescribeText =
    "if (CELL_KIND(celltype) == KIND_EQUILIBRIUM) {\n"
    "    f.rho = 1.0f;\n"
    "    f.u[0] = 0.0f;\n"
    "    f.u[1] = 0.0f;\n"
    "    f.u[2] = 0.0f;\n"
    "    f.prescribed = true;\n"
    "}\n";

std::string prescribe_toml(const std::string& name, const Lat& lat) {
    return "[module]\nname = \"" + name + "\"\n\n[[fragment]]\nstage = \"moments\"\nset = \"f\"\nfile = \"frag.clh\"\nafter = [\"" + lat.module +
           "\"]\nreads = [\"celltype\"]\nwrites = [\"f.rho\", \"f.u\", \"f.prescribed\"]\n";
}

std::vector<std::string> field_write_body(const std::string& kernel) {
    const std::vector<std::string> lines = split_lines(kernel);
    std::size_t open = lines.size();
    for (std::size_t i = 0; i < lines.size(); ++i)
        if (has(lines[i], "output.fields: gen:field_write")) open = i;
    std::vector<std::string> body;
    if (open == lines.size()) return body;
    const std::size_t indent = lines[open].find_first_not_of(' ');
    for (std::size_t i = open + 1; i < lines.size(); ++i) {
        if (trim(lines[i]) == "}" && lines[i].find_first_not_of(' ') == indent) return body;
        body.push_back(trim(lines[i]));
    }
    return {};
}

}

TEST_CASE("field-write guard: with a fragment writing f.prescribed the field write is inside if (!f.prescribed), without it is unchanged") {
    for (const Lat* lat : {&kD2Q9, &kD3Q19}) {
        const ParsedModule pm(prescribe_toml("test.prescribe", *lat), {{"frag.clh", kPrescribeText}});
        const md::ModuleRegistry reg = registry_with({&pm.module});
        for (const char* gen : {"streaming.inplace", "streaming.two_array"})
            for (const md::WallMode wall : {md::WallMode::one_step, md::WallMode::implicit}) {
                INFO(lat->module << " " << gen << " " << wall_name(wall));
                md::ProgramSource base, with;
                REQUIRE_NOTHROW(base = md::assemble(reg, config(*lat, gen, wall)));
                REQUIRE_NOTHROW(with = md::assemble(reg, config(*lat, gen, wall, {"test.prescribe"})));

                for (const char* kernel : {"fused_main_writing", "fused_main_moments"}) {
                    INFO("kernel " << kernel);
                    const std::vector<std::string> plain = field_write_body(kernel_text(base, kernel));
                    const std::vector<std::string> guarded = field_write_body(kernel_text(with, kernel));
                    REQUIRE(plain.size() == 1u + lat->dim);
                    for (const std::string& l : plain) CHECK(l.rfind("FIELD_WRITE", 0) == 0);
                    REQUIRE(guarded.size() == plain.size() + 2u);
                    CHECK(guarded.front() == "if (!f.prescribed) {");
                    CHECK(guarded.back() == "}");
                    for (std::size_t i = 0; i < plain.size(); ++i) CHECK(guarded[i + 1] == plain[i]);
                    std::size_t guards = 0;
                    for (const std::string& l : guarded) guards += l == "if (!f.prescribed) {" ? 1u : 0u;
                    CHECK(guards == 1u);
                    for (const std::string& l : plain) CHECK_FALSE(has(l, "prescribed"));
                }
                CHECK(field_write_body(kernel_text(with, "fused_main_lean")).empty());
            }

        const md::ProgramSource off = md::assemble(reg, config(*lat, "streaming.inplace", md::WallMode::one_step));
        CHECK(field_write_body(kernel_text(off, "fused_main_writing")).size() == 1u + lat->dim);
        const md::ProgramSource bare = md::assemble(registry_with(), config(*lat, "streaming.inplace", md::WallMode::one_step));
        CHECK(off.text == bare.text);
    }
}

TEST_CASE("field-write guard: the declaration of output.fields always lists <s>.prescribed under reads") {
    for (const char* gen : {"streaming.inplace", "streaming.two_array"}) {
        const md::ModelConfig cfg = config(kD3Q19, gen, md::WallMode::one_step);
        const md::Module m = md::output_fields_module(cfg, "f");
        REQUIRE(m.fragments.size() == 1u);
        bool found = false;
        for (const md::Access& a : m.fragments[0].reads)
            if (a.kind == md::Access::Kind::local && a.set == "f" && a.name == "prescribed") found = true;
        CHECK_MESSAGE(found, "output.fields/observe.f does not declare f.prescribed under reads");
    }
}
