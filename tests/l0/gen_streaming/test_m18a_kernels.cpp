#include <ostream>

#include <doctest/doctest.h>

#include <algorithm>
#include <cstddef>
#include <string>
#include <vector>

#include "../modules_core/modules_root.hpp"
#include "model/assembler/assembler.hpp"
#include "model/gen_streaming/calls.hpp"
#include "model/gen_streaming/service_kernels.hpp"
#include "model/model.hpp"
#include "model/modules/registry.hpp"
#include "model/program/program.hpp"
#include "../../common/text_util.hpp"

using namespace turbolbm::model;

namespace {

ModelConfig config(const char* streaming, WallMode wall, Elem storage) {
    ModelConfig c;
    c.modules = {"lattice.d3q19", streaming, "boundary.wall", "collision.srt", "force.uniform", "output.fields"};
    c.storage["f"] = storage;
    c.wall = wall;
    c.flavours = {Flavour::lean, Flavour::writing};
    c.block = BlockGeometry{{8, 6, 4}, {false, false, false}, 0};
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
using turbolbm::test::kernel_lines;
using turbolbm::test::find_kernel;

void check_in_order(const std::vector<std::string>& lines, const std::vector<std::string>& want) {
    std::size_t at = 0;
    for (const std::string& w : want) {
        INFO("line: " << w);
        const auto it = std::find(lines.begin() + static_cast<std::ptrdiff_t>(at), lines.end(), w);
        REQUIRE(it != lines.end());
        at = static_cast<std::size_t>(it - lines.begin()) + 1;
    }
}

}

TEST_CASE("view_outgoing and write_incoming text: Appendix A model, both wall modes, both streaming modules") {
    const ModuleRegistry reg = load();
    const char* const modules[2] = {"streaming.inplace", "streaming.two_array"};
    for (const char* module : modules)
        for (const WallMode wall : {WallMode::one_step, WallMode::implicit}) {
            const bool two_array = std::string(module) == "streaming.two_array";
            INFO("streaming module " << module << ", wall mode " << (wall == WallMode::one_step ? "one_step" : "implicit"));
            const ModelConfig cfg = config(module, wall, Elem::f32);
            const ProgramSource ps = assemble(reg, cfg);
            const std::string& text = ps.text;

            const std::string vout_head =
                "KERNEL void view_outgoing_f(GLOBAL float* restrict out_f, const GLOBAL pop_f_t* restrict pop_f, "
                "const GLOBAL fld_celltype_t* restrict fld_celltype, const uint parity_f)";
            const std::string win_head =
                "KERNEL void write_incoming_f(const GLOBAL float* restrict out_f, GLOBAL pop_f_t* restrict pop_f, "
                "const GLOBAL fld_celltype_t* restrict fld_celltype, const uint parity_f)";
            CHECK(count_of(text, "KERNEL void view_incoming_f(") == 1);
            CHECK(count_of(text, "KERNEL void view_outgoing_f(") == 1);
            CHECK(count_of(text, "KERNEL void write_incoming_f(") == 1);
            CHECK(count_of(text, vout_head) == 1);
            CHECK(count_of(text, win_head) == 1);
            const std::size_t vin = text.rfind("KERNEL void view_incoming_");
            const std::size_t vout = text.find("KERNEL void view_outgoing_f(");
            const std::size_t win = text.find("KERNEL void write_incoming_f(");
            REQUIRE(vin != std::string::npos);
            REQUIRE(vout != std::string::npos);
            REQUIRE(win != std::string::npos);
            CHECK(vin < vout);
            CHECK(vout < win);
            CHECK(text.rfind("KERNEL void view_incoming_") == vin);

            const std::vector<std::string> vlines = kernel_lines(text, "KERNEL void view_outgoing_f(");
            REQUIRE(vlines.size() >= 8);
            CHECK(vlines.front() == vout_head);
            CHECK(vlines[1] == "{");
            CHECK(vlines.back() == "}");
            check_in_order(vlines, {"const celltype_t c = fld_celltype_ld(fld_celltype, (ulong)n);", "float pop[19];", "for (int k = 0; k < 19; k++) pop[k] = 0.0f;",
                                    "if (f_is_updated(c)) f_load_out(n, xyz, parity_f, pop_f, fld_celltype, pop);",
                                    "for (int k = 0; k < 19; k++) out_f[(ulong)k * N_PAD + (ulong)n] = pop[k];", "}"});
            CHECK(std::count(vlines.begin(), vlines.end(), "if (f_is_updated(c)) f_load_out(n, xyz, parity_f, pop_f, fld_celltype, pop);") == 1);
            CHECK(count_of(text.substr(vout, win - vout), "_load_in(") == 0);

            const std::vector<std::string> wlines = kernel_lines(text, "KERNEL void write_incoming_f(");
            REQUIRE(wlines.size() >= 7);
            CHECK(wlines.front() == win_head);
            CHECK(wlines[1] == "{");
            CHECK(wlines.back() == "}");
            const std::string call = std::string("for (uint k = 0u; k < 19u; k++) f_write_in(n, xyz, k, parity_f, out_f[(ulong)k * N_PAD + (ulong)n], pop_f") +
                                     (two_array ? ", fld_celltype);" : ");");
            check_in_order(wlines, {"const celltype_t c = fld_celltype_ld(fld_celltype, (ulong)n);", "if (!f_is_updated(c)) return;", call, "}"});
            CHECK(std::count(wlines.begin(), wlines.end(), call) == 1);
            const auto ct_line = std::find(wlines.begin(), wlines.end(), "const celltype_t c = fld_celltype_ld(fld_celltype, (ulong)n);");
            CHECK(ct_line - wlines.begin() > 2);

            for (const std::vector<std::string>* lines : {&vlines, &wlines}) {
                std::string joined;
                for (const std::string& l : *lines) joined += l + "\n";
                CHECK(count_of(joined, "pop_f_ld(") == 0);
                CHECK(count_of(joined, "pop_f_st(") == 0);
                CHECK(count_of(joined, "pop_f[") == 0);
            }

            std::vector<std::string> names;
            for (const KernelInfo& k : ps.kernels) names.push_back(k.name);
            const auto vin_at = std::find(names.begin(), names.end(), "view_incoming_f");
            REQUIRE(vin_at != names.end());
            REQUIRE(names.end() - vin_at >= 3);
            CHECK(*(vin_at + 1) == "view_outgoing_f");
            CHECK(*(vin_at + 2) == "write_incoming_f");
            const KernelInfo* vi = find_kernel(ps, "view_incoming_f");
            const KernelInfo* vo = find_kernel(ps, "view_outgoing_f");
            const KernelInfo* wi = find_kernel(ps, "write_incoming_f");
            REQUIRE(vi != nullptr);
            REQUIRE(vo != nullptr);
            REQUIRE(wi != nullptr);
            for (const KernelInfo* k : {vo, wi}) {
                INFO("kernel " << k->name);
                CHECK((k->role == KernelRole::view));
                CHECK(k->instance == "view");
                CHECK((k->shape == cfg.shape));
                CHECK((k->domain == cfg.block.owned));
                REQUIRE(k->args.size() == 4);
            }
            REQUIRE(vi->args.size() == 4);
            for (std::size_t i = 0; i < 4; ++i) {
                INFO("view_outgoing_f argument " << i);
                CHECK(vo->args[i].name == vi->args[i].name);
                CHECK((vo->args[i].type == vi->args[i].type));
                CHECK((vo->args[i].elem == vi->args[i].elem));
                CHECK((vo->args[i].src.kind == vi->args[i].src.kind));
                CHECK(vo->args[i].src.name == vi->args[i].src.name);
                CHECK(vo->args[i].src.component == vi->args[i].src.component);
            }
            struct Want {
                const char* name;
                turbolbm::ArgType type;
                ArgSource::Kind kind;
                const char* src;
            };
            const Want vw[4] = {{"out_f", turbolbm::ArgType::buffer, ArgSource::Kind::output, "out_f"},
                                {"pop_f", turbolbm::ArgType::buffer_const, ArgSource::Kind::population, "f"},
                                {"fld_celltype", turbolbm::ArgType::buffer_const, ArgSource::Kind::field, "celltype"},
                                {"parity_f", turbolbm::ArgType::u32, ArgSource::Kind::parity, "f"}};
            const Want ww[4] = {{"out_f", turbolbm::ArgType::buffer_const, ArgSource::Kind::output, "out_f"},
                                {"pop_f", turbolbm::ArgType::buffer, ArgSource::Kind::population, "f"},
                                {"fld_celltype", turbolbm::ArgType::buffer_const, ArgSource::Kind::field, "celltype"},
                                {"parity_f", turbolbm::ArgType::u32, ArgSource::Kind::parity, "f"}};
            for (std::size_t i = 0; i < 4; ++i) {
                INFO("argument " << i);
                CHECK(vo->args[i].name == vw[i].name);
                CHECK((vo->args[i].type == vw[i].type));
                CHECK((vo->args[i].src.kind == vw[i].kind));
                CHECK(vo->args[i].src.name == vw[i].src);
                CHECK(wi->args[i].name == ww[i].name);
                CHECK((wi->args[i].type == ww[i].type));
                CHECK((wi->args[i].src.kind == ww[i].kind));
                CHECK(wi->args[i].src.name == ww[i].src);
                CHECK(wi->args[i].src.component == 0u);
            }
            CHECK((wi->args[0].elem == Elem::f32));
            CHECK((wi->args[1].elem == Elem::f32));
            CHECK((wi->args[2].elem == vi->args[2].elem));
            CHECK((wi->args[3].elem == Elem::u32));
            CHECK((vo->args[0].elem == Elem::f32));
        }
}

TEST_CASE("view_outgoing and write_incoming text: software f16s storage keeps the texts and the pop element type") {
    const ModuleRegistry reg = load();
    for (const char* module : {"streaming.inplace", "streaming.two_array"}) {
        INFO("streaming module " << module);
        const ProgramSource ps = assemble(reg, config(module, WallMode::one_step, Elem::f16s));
        const KernelInfo* wi = find_kernel(ps, "write_incoming_f");
        const KernelInfo* vo = find_kernel(ps, "view_outgoing_f");
        REQUIRE(wi != nullptr);
        REQUIRE(vo != nullptr);
        CHECK((wi->args[1].elem == Elem::f16s));
        CHECK((vo->args[1].elem == Elem::f16s));
        CHECK((wi->args[0].elem == Elem::f32));
        CHECK(count_of(ps.text, "KERNEL void view_outgoing_f(") == 1);
        CHECK(count_of(ps.text, "KERNEL void write_incoming_f(") == 1);
    }
}
