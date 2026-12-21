#include <ostream>

#include <doctest/doctest.h>

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

#include "../modules_core/modules_root.hpp"
#include "model/assembler/assembler.hpp"
#include "model/gen_streaming/calls.hpp"
#include "model/gen_streaming/service_kernels.hpp"
#include "model/lattice/lattice.hpp"
#include "model/model.hpp"
#include "model/modules/registry.hpp"
#include "model/program/program.hpp"
#include "test_b_support.hpp"
#include "../../common/text_util.hpp"

using namespace turbolbm::model;

namespace {

ModelConfig config(const char* lattice, const char* streaming, WallMode wall, Elem storage, std::array<std::uint32_t, 3> owned) {
    ModelConfig c;
    c.modules = {std::string("lattice.") + lattice, streaming, "boundary.wall", "collision.srt", "force.uniform", "output.fields"};
    c.storage["f"] = storage;
    c.wall = wall;
    c.flavours = {Flavour::lean, Flavour::writing};
    c.block = BlockGeometry{owned, {false, false, false}, 0};
    c.derived_outputs = {"rho", "u"};
    c.params["omega"] = ParamValue{{1.7}, false};
    c.f16s = F16sVariant::software;
    return c;
}

ModuleRegistry load() {
    ModuleRegistry r;
    r.load_tree(turbolbm_m08::modules_root());
    return r;
}

using turbolbm::test::split_lines;
using turbolbm::test::trim;
using turbolbm::test::count_of;
using turbolbm::test::find_kernel;

std::vector<std::string> kernel_lines(const std::string& text, const std::string& head_prefix) {
    std::vector<std::string> out;
    bool in = false;
    for (const std::string& raw : split_lines(text)) {
        const std::string l = trim(raw);
        if (!in && l.rfind(head_prefix, 0) == 0) in = true;
        else if (in && (l.rfind("KERNEL void ", 0) == 0 || l.rfind("/* ==== kernel", 0) == 0)) break;
        if (in && !l.empty()) out.push_back(l);
    }
    return out;
}

void check_in_order(const std::vector<std::string>& lines, const std::vector<std::string>& want) {
    std::size_t at = 0;
    for (const std::string& w : want) {
        INFO("line: " << w);
        const auto it = std::find(lines.begin() + static_cast<std::ptrdiff_t>(at), lines.end(), w);
        REQUIRE(it != lines.end());
        at = static_cast<std::size_t>(it - lines.begin()) + 1;
    }
}

std::string join(const std::vector<std::string>& lines) {
    std::string j;
    for (const std::string& l : lines) j += l + "\n";
    return j;
}

struct LatticeCase {
    const char* name;
    std::array<std::uint32_t, 3> owned;
};

}

TEST_CASE("refile and activate text: D2Q9 and D3Q19, both streaming modules, both wall modes") {
    const ModuleRegistry reg = load();
    const LatticeCase lats[2] = {{"d2q9", {8, 6, 1}}, {"d3q19", {8, 6, 4}}};
    for (const LatticeCase& lc : lats)
        for (const char* module : {"streaming.inplace", "streaming.two_array"})
            for (const WallMode wall : {WallMode::one_step, WallMode::implicit}) {
                INFO("lattice " << std::string(lc.name) << ", streaming module " << std::string(module) << ", wall mode " << (wall == WallMode::one_step ? "one_step" : "implicit"));
                const ModelConfig cfg = config(lc.name, module, wall, Elem::f32, lc.owned);
                const ProgramSource ps = assemble(reg, cfg);
                const std::string& text = ps.text;
                const turbolbm::Lattice& lat = turbolbm::lattice(lc.name);
                const std::string q = std::to_string(lat.q);

                const std::string refile_head =
                    "KERNEL void refile_f(GLOBAL pop_f_t* restrict pop_f, const GLOBAL fld_celltype_t* restrict fld_celltype, "
                    "const GLOBAL fld_celltype_t* restrict celltype_next, const uint parity_f)";
                const std::string activate_head =
                    "KERNEL void activate_f(const GLOBAL index_t* restrict act_cell_f, const GLOBAL float* restrict act_val_f, const uint act_count_f, "
                    "GLOBAL pop_f_t* restrict pop_f, const GLOBAL fld_celltype_t* restrict fld_celltype, const uint parity_f)";
                CHECK(count_of(text, "KERNEL void refile_f(") == 1);
                CHECK(count_of(text, "KERNEL void activate_f(") == 1);
                CHECK(count_of(text, refile_head) == 1);
                CHECK(count_of(text, activate_head) == 1);
                const std::size_t vin = text.find("KERNEL void view_incoming_f(");
                const std::size_t vout = text.find("KERNEL void view_outgoing_f(");
                const std::size_t win = text.find("KERNEL void write_incoming_f(");
                const std::size_t ref = text.find("KERNEL void refile_f(");
                const std::size_t act = text.find("KERNEL void activate_f(");
                REQUIRE(vin != std::string::npos);
                REQUIRE(vout != std::string::npos);
                REQUIRE(win != std::string::npos);
                REQUIRE(ref != std::string::npos);
                REQUIRE(act != std::string::npos);
                CHECK(vin < vout);
                CHECK(vout < win);
                CHECK(win < ref);
                CHECK(ref < act);
                const std::size_t prep = text.find("/* ==== kernel prepare_");
                if (prep != std::string::npos) CHECK(act < prep);

                for (const char* macro : {"TURBOLBM_PLUS_END_TO_WALL", "TURBOLBM_PLUS_END_FROM_WALL", "TURBOLBM_MINUS_END_TO_WALL", "TURBOLBM_MINUS_END_FROM_WALL"}) {
                    INFO("macro " << macro);
                    const std::size_t def = text.find(std::string("#define ") + macro);
                    REQUIRE(def != std::string::npos);
                    CHECK(def < ref);
                }

                const turbolbm_test_7b::RigIndexEmitter idx(cfg.block);
                const std::vector<std::string> rlines = kernel_lines(text, "KERNEL void refile_f(");
                REQUIRE(rlines.size() >= 8);
                CHECK(rlines.front() == refile_head);
                CHECK(rlines[1] == "{");
                CHECK(rlines.back() == "}");
                std::vector<std::string> want = {"const bool w0 = f_is_wall_like(fld_celltype_ld(fld_celltype, (ulong)n));",
                                                 "const bool w1 = f_is_wall_like(fld_celltype_ld(celltype_next, (ulong)n));"};
                std::size_t blocks = 0;
                for (int k = 1; k < lat.q; k += 2) {
                    REQUIRE(lat.opp[static_cast<std::size_t>(k)] == k + 1);
                    const auto& c = lat.c[static_cast<std::size_t>(k)];
                    const std::string ks = std::to_string(k) + "u";
                    want.push_back("const index_t um = " + idx.neighbour(-c[0], -c[1], -c[2]) + ";");
                    want.push_back("const bool v0 = f_is_wall_like(fld_celltype_ld(fld_celltype, (ulong)um));");
                    want.push_back("const bool v1 = f_is_wall_like(fld_celltype_ld(celltype_next, (ulong)um));");
                    want.push_back("if (w0 != w1 && !v0 && !v1) f_refile(n, xyz, " + ks +
                                   ", 1u - parity_f, (w1 ? TURBOLBM_PLUS_END_TO_WALL : TURBOLBM_PLUS_END_FROM_WALL), pop_f);");
                    want.push_back("else if (v0 != v1 && !w0 && !w1) f_refile(n, xyz, " + ks +
                                   ", 1u - parity_f, (v1 ? TURBOLBM_MINUS_END_TO_WALL : TURBOLBM_MINUS_END_FROM_WALL), pop_f);");
                    ++blocks;
                }
                CHECK(blocks == static_cast<std::size_t>((lat.q - 1) / 2));
                check_in_order(rlines, want);
                const std::string rjoined = join(rlines);
                CHECK(count_of(rjoined, "const index_t um = ") == blocks);
                CHECK(count_of(rjoined, "f_refile(") == 2 * blocks);
                CHECK(count_of(rjoined, "1u - parity_f") == 2 * blocks);
                CHECK(count_of(rjoined, "parity_f)") == 1);
                CHECK(std::count_if(rlines.begin(), rlines.end(), [](const std::string& l) { return l.rfind("for (", 0) == 0; }) == 0);

                const std::array<std::uint32_t, 3> pad = cfg.block.padded();
                const std::string p0 = idx.literal(pad[0]), p1 = idx.literal(pad[1]), p01 = idx.literal(static_cast<std::uint64_t>(pad[0]) * pad[1]);
                const std::vector<std::string> alines = kernel_lines(text, "KERNEL void activate_f(");
                REQUIRE(alines.size() >= 8);
                CHECK(alines.front() == activate_head);
                CHECK(alines[1] == "{");
                CHECK(alines.back() == "}");
                const std::string store = std::string("f_store_out(n, xyz, 1u - parity_f, pop_f, fld_celltype, pop);");
                check_in_order(alines, {"if (get_global_id(0) >= (size_t)act_count_f) return;", "const uint i = (uint)get_global_id(0);", "const index_t n = act_cell_f[i];",
                                        "const uint4 xyz = (uint4)((uint)(n % " + p0 + "), (uint)((n / " + p0 + ") % " + p1 + "), (uint)(n / " + p01 + "), 0u);",
                                        "float pop[" + q + "];",
                                        "for (int k = 0; k < " + q + "; k++) pop[k] = act_val_f[(ulong)i * " + q + "ul + (ulong)k];", store, "}"});
                const std::string ajoined = join(alines);
                CHECK(count_of(ajoined, "f_store_out(") == 1);
                CHECK(count_of(ajoined, "1u - parity_f") == 1);
                CHECK(count_of(ajoined, "parity_f)") == 1);
                CHECK(std::count(alines.begin(), alines.end(), store) == 1);
                CHECK(count_of(ajoined, "for (") == 1);

                for (const std::string* body : {&rjoined, &ajoined}) {
                    CHECK(count_of(*body, "pop_f_ld(") == 0);
                    CHECK(count_of(*body, "pop_f_st(") == 0);
                    CHECK(count_of(*body, "pop_f[") == 0);
                }

                std::vector<std::string> names;
                for (const KernelInfo& k : ps.kernels) names.push_back(k.name);
                const auto win_at = std::find(names.begin(), names.end(), "write_incoming_f");
                REQUIRE(win_at != names.end());
                REQUIRE(names.end() - win_at >= 3);
                CHECK(*(win_at + 1) == "refile_f");
                CHECK(*(win_at + 2) == "activate_f");
                CHECK(std::count(names.begin(), names.end(), "refile_f") == 1);
                CHECK(std::count(names.begin(), names.end(), "activate_f") == 1);
                const KernelInfo* ri = find_kernel(ps, "refile_f");
                const KernelInfo* ai = find_kernel(ps, "activate_f");
                const KernelInfo* vi = find_kernel(ps, "view_incoming_f");
                REQUIRE(ri != nullptr);
                REQUIRE(ai != nullptr);
                REQUIRE(vi != nullptr);
                for (const KernelInfo* k : {ri, ai}) {
                    INFO("kernel " << k->name);
                    CHECK((k->role == KernelRole::view));
                    CHECK(k->instance == "view");
                    CHECK((k->shape == cfg.shape));
                    CHECK((k->domain == cfg.block.owned));
                }

                struct Want {
                    const char* name;
                    turbolbm::ArgType type;
                    ArgSource::Kind kind;
                    const char* src;
                };
                const Want rw[4] = {{"pop_f", turbolbm::ArgType::buffer, ArgSource::Kind::population, "f"},
                                    {"fld_celltype", turbolbm::ArgType::buffer_const, ArgSource::Kind::field, "celltype"},
                                    {"celltype_next", turbolbm::ArgType::buffer_const, ArgSource::Kind::output, "celltype_next"},
                                    {"parity_f", turbolbm::ArgType::u32, ArgSource::Kind::parity, "f"}};
                REQUIRE(ri->args.size() == 4);
                for (std::size_t i = 0; i < 4; ++i) {
                    INFO("refile_f argument " << i);
                    CHECK(ri->args[i].name == rw[i].name);
                    CHECK((ri->args[i].type == rw[i].type));
                    CHECK((ri->args[i].src.kind == rw[i].kind));
                    CHECK(ri->args[i].src.name == rw[i].src);
                    CHECK(ri->args[i].src.component == 0u);
                }
                CHECK((ri->args[0].elem == Elem::f32));
                CHECK((ri->args[1].elem == vi->args[2].elem));
                CHECK((ri->args[2].elem == vi->args[2].elem));
                CHECK((ri->args[3].elem == Elem::u32));

                const Want aw[6] = {{"act_cell_f", turbolbm::ArgType::buffer_const, ArgSource::Kind::output, "act_cell_f"},
                                    {"act_val_f", turbolbm::ArgType::buffer_const, ArgSource::Kind::output, "act_val_f"},
                                    {"act_count_f", turbolbm::ArgType::u32, ArgSource::Kind::output, "act_count_f"},
                                    {"pop_f", turbolbm::ArgType::buffer, ArgSource::Kind::population, "f"},
                                    {"fld_celltype", turbolbm::ArgType::buffer_const, ArgSource::Kind::field, "celltype"},
                                    {"parity_f", turbolbm::ArgType::u32, ArgSource::Kind::parity, "f"}};
                REQUIRE(ai->args.size() == 6);
                for (std::size_t i = 0; i < 6; ++i) {
                    INFO("activate_f argument " << i);
                    CHECK(ai->args[i].name == aw[i].name);
                    CHECK((ai->args[i].type == aw[i].type));
                    CHECK((ai->args[i].src.kind == aw[i].kind));
                    CHECK(ai->args[i].src.name == aw[i].src);
                    CHECK(ai->args[i].src.component == 0u);
                }
                CHECK((ai->args[0].elem == Elem::u32));
                CHECK((ai->args[1].elem == Elem::f32));
                CHECK((ai->args[2].elem == Elem::u32));
                CHECK((ai->args[3].elem == Elem::f32));
                CHECK((ai->args[4].elem == vi->args[2].elem));
                CHECK((ai->args[5].elem == Elem::u32));
            }
}

TEST_CASE("refile and activate text: software f16s keeps the texts and takes the pop element type") {
    const ModuleRegistry reg = load();
    for (const char* module : {"streaming.inplace", "streaming.two_array"}) {
        INFO("streaming module " << std::string(module));
        const ProgramSource ps = assemble(reg, config("d3q19", module, WallMode::one_step, Elem::f16s, {8, 6, 4}));
        const KernelInfo* ri = find_kernel(ps, "refile_f");
        const KernelInfo* ai = find_kernel(ps, "activate_f");
        REQUIRE(ri != nullptr);
        REQUIRE(ai != nullptr);
        CHECK((ri->args[0].elem == Elem::f16s));
        CHECK((ai->args[3].elem == Elem::f16s));
        CHECK((ai->args[1].elem == Elem::f32));
        CHECK(count_of(ps.text, "KERNEL void refile_f(") == 1);
        CHECK(count_of(ps.text, "KERNEL void activate_f(") == 1);
    }
}

TEST_CASE("activate text: a block with a 64-bit index lists its cells with 64-bit elements and 64-bit literals") {
    const ModuleRegistry reg = load();
    const ModelConfig cfg = config("d3q19", "streaming.inplace", WallMode::one_step, Elem::f32, {2048, 2048, 1024});
    REQUIRE(cfg.block.index64());
    const ProgramSource ps = assemble(reg, cfg);
    const KernelInfo* ai = find_kernel(ps, "activate_f");
    REQUIRE(ai != nullptr);
    REQUIRE(ai->args.size() == 6);
    CHECK((ai->args[0].elem == Elem::i64));
    CHECK(ai->args[0].name == "act_cell_f");
    const std::vector<std::string> alines = kernel_lines(ps.text, "KERNEL void activate_f(");
    check_in_order(alines, {"const uint4 xyz = (uint4)((uint)(n % 2048ul), (uint)((n / 2048ul) % 2048ul), (uint)(n / 4194304ul), 0u);"});
}
