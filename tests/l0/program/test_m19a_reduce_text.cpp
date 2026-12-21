#include <ostream>

#include <doctest/doctest.h>

#include <algorithm>
#include <cstddef>
#include <string>
#include <vector>

#include "../../common/service_kernels_cut.hpp"
#include "../modules_core/modules_root.hpp"
#include "model/assembler/assembler.hpp"
#include "model/lattice/lattice.hpp"
#include "model/model.hpp"
#include "model/modules/registry.hpp"
#include "model/program/program.hpp"
#include "../../common/text_util.hpp"

using namespace turbolbm::model;

namespace {

ModelConfig config(const char* streaming, WallMode wall, bool with_sums, bool with_force) {
    ModelConfig c;
    c.modules = {"lattice.d3q19", streaming, "boundary.wall", "collision.srt", "output.fields"};
    if (with_force) c.modules.push_back("force.uniform");
    if (with_sums) c.modules.push_back("observe.sums");
    c.storage["f"] = Elem::f32;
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
using turbolbm::test::kernel_names;

std::ptrdiff_t find_run(const std::vector<std::string>& lines, const std::vector<std::string>& run, std::size_t from = 0) {
    if (from > lines.size()) return -1;
    const auto it = std::search(lines.begin() + static_cast<std::ptrdiff_t>(from), lines.end(), run.begin(), run.end());
    return it == lines.end() ? -1 : it - lines.begin();
}

const std::vector<std::string>& helper_lines() {
    static const std::vector<std::string> v = {
        "static inline long turbolbm_fx(const float v, const int s, uint* bad)",
        "{",
        "const float x = ldexp(v, s);",
        "return convert_long_rte(x);",
        "}",
        "static inline void turbolbm_acc(ulong* lo, ulong* hi, const long v)",
        "{",
        "const ulong u = (ulong)v;",
        "const ulong l = *lo + u;",
        "*hi = *hi + (v < 0l ? 0xFFFFFFFFFFFFFFFFul : 0ul) + (l < u ? 1ul : 0ul);",
        "*lo = l;",
        "}",
        "static void turbolbm_group_sum(__local ulong* rlo, __local ulong* rhi, const ulong lo, const ulong hi, GLOBAL ulong* restrict out, const ulong at)",
        "{",
        "const uint lid = (uint)get_local_id(0);",
        "rlo[lid] = lo;",
        "rhi[lid] = hi;",
        "barrier(CLK_LOCAL_MEM_FENCE);",
        "for (uint h = (uint)get_local_size(0) >> 1; h > 0u; h >>= 1) {",
        "if (lid < h) {",
        "const ulong bl = rlo[lid + h];",
        "const ulong l = rlo[lid] + bl;",
        "rhi[lid] = rhi[lid] + rhi[lid + h] + (l < bl ? 1ul : 0ul);",
        "rlo[lid] = l;",
        "}",
        "barrier(CLK_LOCAL_MEM_FENCE);",
        "}",
        "if (lid == 0u) { out[at] = rlo[0]; out[at + 1ul] = rhi[0]; }",
        "barrier(CLK_LOCAL_MEM_FENCE);",
        "}"};
    return v;
}

const std::vector<std::string>& combine_lines() {
    static const std::vector<std::string> v = {
        "{",
        "__local ulong red_lo[256];",
        "__local ulong red_hi[256];",
        "const uint lid = (uint)get_local_id(0);",
        "const uint lsz = (uint)get_local_size(0);",
        "for (uint c = 0u; c < red_ncomp; c++) {",
        "ulong lo = 0ul, hi = 0ul;",
        "for (ulong g = (ulong)lid; g < red_groups; g += (ulong)lsz) {",
        "const ulong at = 2ul * (g * (ulong)red_ncomp + (ulong)c);",
        "const ulong bl = red_part[at];",
        "const ulong l = lo + bl;",
        "hi = hi + red_part[at + 1ul] + (l < bl ? 1ul : 0ul);",
        "lo = l;",
        "}",
        "turbolbm_group_sum(red_lo, red_hi, lo, hi, red_res, 2ul * ((ulong)red_slot * (ulong)red_ncomp + (ulong)c));",
        "}",
        "}"};
    return v;
}

std::vector<std::string> helper_flag_head() { return std::vector<std::string>(helper_lines().begin(), helper_lines().begin() + 3); }
std::vector<std::string> helper_rest() { return std::vector<std::string>(helper_lines().begin() + 3, helper_lines().end()); }

}

TEST_CASE("reduction text: sum_incoming_f and exact_combine, Appendix A model, both generators, both wall modes") {
    const ModuleRegistry reg = load();
    const char* const modules[2] = {"streaming.inplace", "streaming.two_array"};
    for (const char* module : modules)
        for (const WallMode wall : {WallMode::one_step, WallMode::implicit})
            for (const bool with_force : {true, false}) {
                INFO("streaming module " << module << ", wall mode " << (wall == WallMode::one_step ? "one_step" : "implicit") << ", force.uniform " << with_force);
                const ModelConfig cfg = config(module, wall, true, with_force);
                const ProgramSource ps = assemble(reg, cfg);
                const ProgramSource base = assemble(reg, config(module, wall, false, with_force));
                const std::string& text = ps.text;

                const std::vector<std::string> all = split_lines(text);
                std::size_t first = 0, last = 0, in_section = 0;
                for (std::size_t i = 1; i <= all.size(); ++i) {
                    const auto o = ps.lines.lookup(static_cast<std::uint32_t>(i));
                    if (o && o->first.module == "framework" && o->first.file == "gen:reduce") {
                        if (in_section++ == 0) first = i;
                        last = i;
                    }
                }
                REQUIRE(in_section > 0);
                CHECK(last - first + 1 == in_section);

                std::string rest;
                for (std::size_t i = 1; i <= all.size(); ++i)
                    if (i < first || i > last) rest += all[i - 1] + "\n";
                CHECK(rest == base.text);
                CHECK(turbolbm_test::before_service_kernels(text) == turbolbm_test::before_service_kernels(base.text));
                CHECK(count_of(base.text, "sum_incoming") == 0);
                CHECK(count_of(base.text, "exact_combine") == 0);
                CHECK(count_of(base.text, "turbolbm_acc") == 0);
                CHECK(count_of(base.text, "turbolbm_fx") == 0);
                std::vector<std::string> names = kernel_names(ps);
                const std::vector<std::string> base_names = kernel_names(base);
                const auto sum_at = std::find(names.begin(), names.end(), "sum_incoming_f");
                REQUIRE(sum_at != names.end());
                REQUIRE(sum_at + 1 != names.end());
                CHECK(*(sum_at + 1) == "exact_combine");
                CHECK(std::count(names.begin(), names.end(), "exact_combine") == 1);
                CHECK(std::count(names.begin(), names.end(), "sum_incoming_f") == 1);
                std::vector<std::string> without = names;
                without.erase(std::remove_if(without.begin(), without.end(), [](const std::string& n) { return n == "sum_incoming_f" || n == "exact_combine"; }), without.end());
                CHECK(without == base_names);
                CHECK(std::find(names.begin(), names.end(), "write_incoming_f") < sum_at);
                if (with_force) {
                    REQUIRE(sum_at + 2 != names.end());
                    CHECK(*(sum_at + 2) == "prepare_f");
                    CHECK(names.back() == "prepare_f");
                } else {
                    CHECK(names.back() == "exact_combine");
                }
                CHECK(count_of(text, "KERNEL void sum_incoming_f(") == 1);
                CHECK(count_of(text, "KERNEL void exact_combine(") == 1);
                CHECK(count_of(text, "KERNEL void force_f(") == 0);
                CHECK(count_of(text, "turbolbm_in_body") == 0);
                {
                    std::size_t last_head = 0, marker = all.size() + 1;
                    for (std::size_t i = 1; i < first; ++i)
                        if (trim(all[i - 1]).rfind("KERNEL void ", 0) == 0) last_head = i;
                    for (std::size_t i = last + 1; i <= all.size(); ++i)
                        if (trim(all[i - 1]).rfind("/* ==== kernel prepare_f", 0) == 0) {
                            marker = i;
                            break;
                        }
                    REQUIRE(last_head > 0);
                    const std::string head = trim(all[last_head - 1]);
                    std::string last_kernel;
                    for (const std::string& n : base_names)
                        if (n != "prepare_f") last_kernel = n;
                    REQUIRE(!last_kernel.empty());
                    CHECK(head.rfind("KERNEL void " + last_kernel + "(", 0) == 0);
                    if (with_force) CHECK(marker == last + 1);
                    else CHECK(marker == all.size() + 1);
                }

                std::vector<std::string> sec;
                for (std::size_t i = first; i <= last; ++i) {
                    const std::string l = trim(all[i - 1]);
                    if (!l.empty()) sec.push_back(l);
                }
                const std::ptrdiff_t helpers_at = find_run(sec, helper_flag_head());
                REQUIRE(helpers_at >= 0);
                const std::ptrdiff_t rest_at = find_run(sec, helper_rest(), static_cast<std::size_t>(helpers_at) + 3);
                REQUIRE(rest_at >= 0);
                {
                    std::string flag;
                    for (std::ptrdiff_t i = helpers_at + 3; i < rest_at; ++i) flag += sec[static_cast<std::size_t>(i)] + '\n';
                    INFO("flag lines of turbolbm_fx:\n" << flag);
                    CHECK(rest_at - helpers_at - 3 >= 1);
                    CHECK(flag.find("(as_uint(x) & 0x7f800000u) == 0x7f800000u") != std::string::npos);
                    CHECK(flag.find("!(fabs(x)") == std::string::npos);
                    CHECK(flag.find("isnan") == std::string::npos);
                    CHECK(flag.find("isinf") == std::string::npos);
                    CHECK(flag.find("isfinite") == std::string::npos);
                    CHECK(flag.find("0x1.0p62f") != std::string::npos);
                    CHECK(count_of(flag, "*bad = *bad + 1u;") >= 1);
                    CHECK(count_of(flag, "return 0l;") == count_of(flag, "*bad = *bad + 1u;"));
                    CHECK(flag.find("return convert_long_rte") == std::string::npos);
                    CHECK(flag.find("0x7f800000u") < flag.find("0x1.0p62f"));
                }
                const std::string sum_head =
                    "KERNEL void sum_incoming_f(GLOBAL ulong* restrict red_part, const GLOBAL pop_f_t* restrict pop_f, const GLOBAL fld_celltype_t* restrict fld_celltype, const uint parity_f, const int red_s)";
                const std::string combine_head =
                    "KERNEL void exact_combine(const GLOBAL ulong* restrict red_part, GLOBAL ulong* restrict red_res, const ulong red_groups, const uint red_ncomp, const uint red_slot)";
                const std::ptrdiff_t sum_head_at = find_run(sec, {sum_head});
                const std::ptrdiff_t combine_head_at = find_run(sec, {combine_head});
                REQUIRE(sum_head_at >= 0);
                REQUIRE(combine_head_at >= 0);
                CHECK(static_cast<std::size_t>(rest_at) + helper_rest().size() <= static_cast<std::size_t>(sum_head_at));
                CHECK(sum_head_at < combine_head_at);
                CHECK(sec.front() == helper_lines().front());

                {
                    const std::vector<std::string> lines = kernel_lines(text, "KERNEL void exact_combine(");
                    REQUIRE(lines.size() == 1 + combine_lines().size());
                    CHECK(lines.front() == combine_head);
                    CHECK(std::vector<std::string>(lines.begin() + 1, lines.end()) == combine_lines());
                }

                const std::vector<std::string> lines = kernel_lines(text, "KERNEL void sum_incoming_f(");
                REQUIRE(lines.size() > 40);
                CHECK(lines.front() == sum_head);
                CHECK(lines[1] == "{");
                CHECK(lines.back() == "}");
                CHECK(std::count(lines.begin(), lines.end(), "barrier(CLK_LOCAL_MEM_FENCE);") == 0);
                for (const std::string& l : lines) CHECK(l.find("return") == std::string::npos);

                const std::vector<std::string> vlines = kernel_lines(text, "KERNEL void view_incoming_f(");
                std::vector<std::string> cell_lines, call;
                for (const std::string& l : vlines) {
                    if (l.rfind("const index_t id =", 0) == 0 || l.rfind("const uint4 xyz =", 0) == 0 || l.rfind("const index_t n =", 0) == 0) cell_lines.push_back(l);
                    if (l.rfind("if (f_is_updated(c)) ", 0) == 0) call.push_back(l.substr(std::string("if (f_is_updated(c)) ").size()));
                }
                REQUIRE(cell_lines.size() == 3);
                REQUIRE(call.size() == 1);

                std::vector<std::string> want = {"{", "__local ulong red_lo[256];", "__local ulong red_hi[256];"};
                for (int c = 0; c < 6; ++c) want.push_back("ulong a" + std::to_string(c) + "_lo = 0ul, a" + std::to_string(c) + "_hi = 0ul;");
                want.push_back("uint bad = 0u;");
                want.push_back("const ulong gid = (ulong)get_global_id(0);");
                want.push_back("if (gid < 192ul) {");
                for (const std::string& l : cell_lines) want.push_back(l);
                want.push_back("const celltype_t c = fld_celltype_ld(fld_celltype, (ulong)n);");
                want.push_back("if (f_is_updated(c)) {");
                want.push_back("float pop[19];");
                want.push_back(call[0]);
                const turbolbm::Lattice& lat = turbolbm::lattice("d3q19");
                for (int k = 0; k < lat.q; ++k) {
                    want.push_back("{");
                    want.push_back("const long v = turbolbm_fx(pop[" + std::to_string(k) + "], red_s, &bad);");
                    want.push_back("turbolbm_acc(&a0_lo, &a0_hi, v);");
                    for (int a = 0; a < 3; ++a) {
                        const int c = lat.c[static_cast<std::size_t>(k)][static_cast<std::size_t>(a)];
                        if (c == 0) continue;
                        const std::string acc = "&a" + std::to_string(1 + a) + "_lo, &a" + std::to_string(1 + a) + "_hi";
                        want.push_back("turbolbm_acc(" + acc + (c > 0 ? ", v);" : ", -v);"));
                    }
                    want.push_back("}");
                }
                want.push_back("turbolbm_acc(&a4_lo, &a4_hi, 1l);");
                want.push_back("}");
                want.push_back("}");
                want.push_back("turbolbm_acc(&a5_lo, &a5_hi, (long)bad);");
                want.push_back("const ulong grp = (ulong)get_group_id(0);");
                for (int c = 0; c < 6; ++c)
                    want.push_back("turbolbm_group_sum(red_lo, red_hi, a" + std::to_string(c) + "_lo, a" + std::to_string(c) + "_hi, red_part, 2ul * (grp * 6ul + " + std::to_string(c) + "ul));");
                want.push_back("}");
                REQUIRE(lines.size() == want.size() + 1);
                for (std::size_t i = 0; i < want.size(); ++i) {
                    INFO("line " << i + 1 << " of sum_incoming_f");
                    CHECK(lines[i + 1] == want[i]);
                }
                {
                    std::string joined;
                    for (const std::string& l : lines) joined += l + "\n";
                    CHECK(count_of(joined, "pop_f_ld(") == 0);
                    CHECK(count_of(joined, "pop_f_st(") == 0);
                    CHECK(count_of(joined, "pop_f[") == 0);
                    CHECK(count_of(joined, "load_in(") == 1);
                    CHECK(count_of(joined, "load_out(") == 0);
                    CHECK(count_of(joined, "atomic") == 0);
                }

                const KernelInfo* sum = find_kernel(ps, "sum_incoming_f");
                const KernelInfo* comb = find_kernel(ps, "exact_combine");
                const KernelInfo* vi = find_kernel(ps, "view_incoming_f");
                REQUIRE(sum != nullptr);
                REQUIRE(comb != nullptr);
                REQUIRE(vi != nullptr);
                for (const KernelInfo* k : {sum, comb}) {
                    INFO("kernel " << k->name);
                    CHECK((k->role == KernelRole::view));
                    CHECK(k->instance == "view");
                    CHECK((k->shape == LaunchShape::linear));
                    CHECK((k->domain == cfg.block.owned));
                }
                REQUIRE(sum->args.size() == 5);
                struct Want {
                    const char* name;
                    turbolbm::ArgType type;
                    ArgSource::Kind kind;
                    const char* src;
                };
                const Want w[5] = {{"red_part", turbolbm::ArgType::buffer, ArgSource::Kind::output, "red_part"},
                                   {"pop_f", turbolbm::ArgType::buffer_const, ArgSource::Kind::population, "f"},
                                   {"fld_celltype", turbolbm::ArgType::buffer_const, ArgSource::Kind::field, "celltype"},
                                   {"parity_f", turbolbm::ArgType::u32, ArgSource::Kind::parity, "f"},
                                   {"red_s", turbolbm::ArgType::i32, ArgSource::Kind::output, "red_s"}};
                for (std::size_t i = 0; i < 5; ++i) {
                    INFO("argument " << i);
                    CHECK(sum->args[i].name == w[i].name);
                    CHECK((sum->args[i].type == w[i].type));
                    CHECK((sum->args[i].src.kind == w[i].kind));
                    CHECK(sum->args[i].src.name == w[i].src);
                    CHECK(sum->args[i].src.component == 0u);
                }
                CHECK((sum->args[0].elem == Elem::i64));
                CHECK((sum->args[1].elem == Elem::f32));
                CHECK((sum->args[2].elem == vi->args[2].elem));
            }
}
