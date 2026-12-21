#include <ostream>

#include <doctest/doctest.h>

#include <filesystem>
#include <fstream>
#include <random>
#include <cstdint>
#include <string>
#include <utility>
#include <vector>

#include "../modules_core/modules_root.hpp"
#include "model/assembler/assembler.hpp"
#include "model/model.hpp"
#include "model/modules/errors.hpp"
#include "model/modules/manifest.hpp"
#include "model/modules/registry.hpp"
#include "../../common/text_util.hpp"

namespace md = turbolbm::model;
namespace fs = std::filesystem;

namespace {

bool has(const std::string& hay, const std::string& needle) { return hay.find(needle) != std::string::npos; }

std::string kernel_text(const md::ProgramSource& ps, const std::string& name) {
    const std::string key = "KERNEL void " + name + "(";
    const std::size_t a = ps.text.find(key);
    if (a == std::string::npos) return {};
    const std::size_t b = ps.text.find("KERNEL void ", a + key.size());
    return ps.text.substr(a, b == std::string::npos ? std::string::npos : b - a);
}

class ParsedModule {
public:
    ParsedModule(const std::string& toml, const std::string& file, const std::string& text) {
        std::random_device rd;
        dir_ = fs::temp_directory_path() / ("turbolbm-m12b-module-" + std::to_string(rd()) + std::to_string(rd()));
        fs::create_directories(dir_);
        std::ofstream(dir_ / "module.toml", std::ios::binary) << toml;
        std::ofstream(dir_ / file, std::ios::binary) << text;
        module = md::parse_manifest(dir_ / "module.toml");
    }
    ~ParsedModule() {
        std::error_code ec;
        fs::remove_all(dir_, ec);
    }
    ParsedModule(const ParsedModule&) = delete;
    ParsedModule& operator=(const ParsedModule&) = delete;
    md::Module module;

private:
    fs::path dir_;
};

std::string marker_toml(const std::string& flavours_line) {
    return "[module]\nname = \"test.marker\"\n\n[[fragment]]\nstage = \"observe\"\nset = \"f\"\nfile = \"marker.clh\"\n" + flavours_line + "\n";
}

std::string sidefx_toml(const std::string& flavours_line) {
    return "[module]\nname = \"test.sidefx\"\n\n[[field]]\nname = \"m12b_side\"\nelement = \"f32\"\nkind = \"scalar\"\n\n"
           "[[fragment]]\nstage = \"observe\"\nset = \"f\"\nfile = \"side.clh\"\nwrites = [\"m12b_side\"]\n" + flavours_line + "\n";
}

md::ModelConfig config_with(const std::string& extra_module, md::WallMode wall, std::vector<md::Flavour> flavours) {
    md::ModelConfig cfg;
    cfg.modules = {"lattice.d3q19", "streaming.inplace", "boundary.wall", "collision.srt", "force.uniform", "output.fields", extra_module};
    cfg.storage["f"] = md::Elem::f32;
    cfg.wall = wall;
    cfg.flavours = std::move(flavours);
    cfg.block = md::BlockGeometry{{8, 6, 4}, {false, false, false}, 0};
    cfg.derived_outputs = {"rho", "u"};
    cfg.params["omega"] = md::ParamValue{{1.7}, false};
    return cfg;
}

const std::vector<md::Flavour> kThree = {md::Flavour::lean, md::Flavour::writing, md::Flavour::moments_only};
const std::vector<md::Flavour> kTwo = {md::Flavour::lean, md::Flavour::writing};

}

TEST_CASE("an explicit flavour list excludes a fragment") {
    for (const md::WallMode wall : {md::WallMode::one_step, md::WallMode::implicit}) {
        CAPTURE(static_cast<int>(wall));
        const md::ModelConfig cfg = config_with("test.marker", wall, kThree);

        {
            ParsedModule pm(marker_toml("flavours = [\"lean\", \"writing\"]"), "marker.clh", "const int m12b_marker_listed = 0;\n");
            md::ModuleRegistry reg;
            reg.load_tree(turbolbm_m08::modules_root());
            reg.add(pm.module);
            const md::ProgramSource ps = md::assemble(reg, cfg);
            const std::string lean = kernel_text(ps, "fused_main_lean");
            const std::string writing = kernel_text(ps, "fused_main_writing");
            const std::string moments = kernel_text(ps, "fused_main_moments");
            REQUIRE_FALSE(lean.empty());
            REQUIRE_FALSE(writing.empty());
            REQUIRE_FALSE(moments.empty());
            CHECK(has(lean, "m12b_marker_listed"));
            CHECK(has(writing, "m12b_marker_listed"));
            CHECK_FALSE(has(moments, "m12b_marker_listed"));
        }
        {
            ParsedModule pm(marker_toml(""), "marker.clh", "const int m12b_marker_default = 0;\n");
            md::ModuleRegistry reg;
            reg.load_tree(turbolbm_m08::modules_root());
            reg.add(pm.module);
            const md::ProgramSource ps = md::assemble(reg, cfg);
            CHECK(has(kernel_text(ps, "fused_main_lean"), "m12b_marker_default"));
            CHECK(has(kernel_text(ps, "fused_main_writing"), "m12b_marker_default"));
            CHECK(has(kernel_text(ps, "fused_main_moments"), "m12b_marker_default"));
        }
    }
}

TEST_CASE("moments-only refuses a side effect") {
    for (const md::WallMode wall : {md::WallMode::one_step, md::WallMode::implicit}) {
        CAPTURE(static_cast<int>(wall));
        const std::string text = "FIELD_WRITE(m12b_side, n, 0.0f);\n";
        const std::string listed = "flavours = [\"lean\", \"writing\"]";

        const auto assemble_with = [&](const std::string& flavours_line, const std::vector<md::Flavour>& flavours) {
            ParsedModule pm(sidefx_toml(flavours_line), "side.clh", text);
            md::ModuleRegistry reg;
            reg.load_tree(turbolbm_m08::modules_root());
            reg.add(pm.module);
            return md::assemble(reg, config_with("test.sidefx", wall, flavours));
        };

        try {
            (void)assemble_with("", kThree);
            FAIL_CHECK("assemble accepted a moments-only fragment that writes a field that is not derived");
        } catch (const md::AssemblyError& e) {
            const std::string what = e.what();
            CHECK(has(what, "ARCH-19"));
            CHECK(has(what, "test.sidefx/side"));
            CHECK(has(what, "m12b_side"));
        }
        CHECK_NOTHROW((void)assemble_with(listed, kThree));
        CHECK_NOTHROW((void)assemble_with("", kTwo));
        CHECK_NOTHROW((void)assemble_with(listed, kTwo));
    }
}

namespace {

std::string bad_toml(const std::string& writes) {
    return "[module]\nname = \"test.bad\"\n\n[[fragment]]\nstage = \"observe\"\nset = \"f\"\nfile = \"bad.clh\"\nwrites = [\"" + writes + "\"]\n";
}

std::string refused(const std::string& writes, const std::string& text) {
    ParsedModule pm(bad_toml(writes), "bad.clh", text);
    md::ModuleRegistry reg;
    reg.load_tree(turbolbm_m08::modules_root());
    reg.add(pm.module);
    try {
        (void)md::assemble(reg, config_with("test.bad", md::WallMode::one_step, kThree));
    } catch (const md::AssemblyError& e) {
        return e.what();
    } catch (const turbolbm::Error& e) {
        return std::string("NOT AN ASSEMBLY ERROR: ") + e.what();
    }
    return "ACCEPTED";
}

using turbolbm::test::fnv1a64;

md::ModelConfig six(md::Elem storage, std::vector<std::string> outputs) {
    md::ModelConfig cfg = config_with("output.fields", md::WallMode::one_step, kThree);
    cfg.modules.pop_back();
    cfg.storage["f"] = storage;
    cfg.derived_outputs = std::move(outputs);
    return cfg;
}

}

TEST_CASE("moments-only refuses a write of kind nb and a cell-type write") {
    const std::string nb = refused("nb[1]", "nb[1] = 0.0f;\n");
    CAPTURE(nb);
    CHECK_FALSE(has(nb, "ACCEPTED"));
    CHECK(has(nb, "test.bad/bad"));
    CHECK(has(nb, "nb"));
    const std::string ct = refused("celltype:wall_adjacent", "celltype = 0u;\n");
    CAPTURE(ct);
    CHECK_FALSE(has(ct, "ACCEPTED"));
    CHECK(has(ct, "test.bad/bad"));
    CHECK(has(ct, "celltype"));
}

TEST_CASE("derived_outputs narrow the kernels: no argument for u with {rho}, text unchanged with {rho, u}") {
    const md::ModuleRegistry reg = [] {
        md::ModuleRegistry r;
        r.load_tree(turbolbm_m08::modules_root());
        return r;
    }();
    struct Frozen { md::Elem storage; std::uint64_t lean, writing; };
    const Frozen frozen[] = {{md::Elem::f32, 12720928061900554964ull, 9875461709261227311ull}, {md::Elem::f16s, 12720928061900554964ull, 9875461709261227311ull}};
    for (const Frozen& z : frozen) {
        const md::ProgramSource ps = md::assemble(reg, six(z.storage, {"rho", "u"}));
        CAPTURE(z.storage == md::Elem::f32 ? "f32" : "f16s");
        CHECK(fnv1a64(kernel_text(ps, "fused_main_lean")) == z.lean);
        CHECK(fnv1a64(kernel_text(ps, "fused_main_writing")) == z.writing);
    }
    for (const md::Elem storage : {md::Elem::f32, md::Elem::f16s}) {
        const md::ProgramSource only = md::assemble(reg, six(storage, {"rho"}));
        bool rho_arg = false;
        for (const md::KernelInfo& k : only.kernels) {
            if (k.role != md::KernelRole::fused) continue;
            for (const md::KernelArg& a : k.args) {
                CAPTURE(k.name);
                CHECK_FALSE((a.src.kind == md::ArgSource::Kind::field && a.src.name == "u"));
                rho_arg = rho_arg || (k.name == "fused_main_writing" && a.src.kind == md::ArgSource::Kind::field && a.src.name == "rho");
            }
        }
        CHECK(rho_arg);
    }
}
