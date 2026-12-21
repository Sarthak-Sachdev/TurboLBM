#include <ostream>

#include <doctest/doctest.h>

#include <algorithm>
#include <cstddef>
#include <memory>
#include <regex>
#include <string>
#include <vector>

#include "../../common/m17a_support.hpp"
#include "../../common/service_kernels_cut.hpp"
#include "../modules_core/modules_root.hpp"
#include "model/assembler/assembler.hpp"
#include "model/assembler/front_end.hpp"
#include "model/assembler/internal.hpp"
#include "model/assembler/launch.hpp"
#include "model/assembler/order.hpp"
#include "model/lattice/lattice.hpp"
#include "model/model.hpp"
#include "model/modules/registry.hpp"
#include "model/program/program.hpp"

#include "model/program/force_pass.hpp"
#include "../../common/text_util.hpp"

using namespace turbolbm::model;

namespace {

struct Variant {
    const char* lat;
    const char* streaming;
    bool local;
    bool pressure = true;
    bool body_ids = true;
    bool sums = false;
    bool moving = true;
};

ModelConfig config(const Variant& v, bool with_observe = true) {
    ModelConfig c;
    const std::string lat = v.lat;
    c.modules = {"lattice." + lat, v.streaming, "boundary.wall", "collision.srt", "force.uniform", "output.fields"};
    if (v.moving) c.modules.push_back("boundary.moving_wall");
    if (v.local) c.modules.push_back("boundary.wall_density_local");
    if (v.pressure) c.modules.push_back("boundary.pressure");
    if (with_observe) {
        c.modules.push_back("observe.force");
        if (v.body_ids) c.modules.push_back("observe.body_ids");
        if (v.sums) c.modules.push_back("observe.sums");
    }
    c.storage["f"] = Elem::f32;
    c.wall = WallMode::one_step;
    c.flavours = {Flavour::lean, Flavour::writing};
    c.block = lat == "d2q9" ? BlockGeometry{{12, 10, 1}, {false, false, false}, 0} : BlockGeometry{{8, 6, 4}, {false, false, false}, 0};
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
using turbolbm::test::kernel_names;

std::ptrdiff_t find_run(const std::vector<std::string>& lines, const std::vector<std::string>& run, std::size_t from = 0) {
    if (from > lines.size() || run.empty()) return -1;
    const auto it = std::search(lines.begin() + static_cast<std::ptrdiff_t>(from), lines.end(), run.begin(), run.end());
    return it == lines.end() ? -1 : it - lines.begin();
}

std::pair<std::size_t, std::size_t> kernel_range(const std::vector<std::string>& all, const std::string& head_prefix) {
    std::size_t first = 0, last = 0;
    for (std::size_t i = 1; i <= all.size(); ++i) {
        const std::string l = trim(all[i - 1]);
        if (first == 0 && l.rfind(head_prefix, 0) == 0) {
            first = i;
            last = i;
        } else if (first != 0 && (l.rfind("KERNEL void ", 0) == 0 || l.rfind("/* ==== kernel ", 0) == 0)) {
            break;
        } else if (first != 0) {
            last = i;
        }
    }
    return {first, last};
}

std::string fnum(int c) { return c == 0 ? "0.0f" : (c > 0 ? "1.0f" : "-1.0f"); }
std::string hnum(int c) { return c == 0 ? "0.0f" : (c > 0 ? "0.5f" : "-0.5f"); }

std::vector<std::string> link_block(const turbolbm::Lattice& lat, int i, bool moving) {
    const std::string I = std::to_string(i);
    const int c[3] = {lat.c[static_cast<std::size_t>(i)][0], lat.c[static_cast<std::size_t>(i)][1], lat.c[static_cast<std::size_t>(i)][2]};
    const float w = static_cast<float>(lat.w[static_cast<std::size_t>(i)]);
    const std::string W = hex_float_literal(w);
    const char* axis[3] = {"x", "y", "z"};
    std::string twow[3];
    for (int a = 0; a < 3; ++a) twow[a] = hex_float_literal(2.0f * w * static_cast<float>(c[a]));
    std::vector<std::string> v;
    v.push_back("if (b" + I + ") {");
    v.push_back("float ux = 0.0f, uy = 0.0f, uz = 0.0f;");
    if (moving) {
        v.push_back("if (CELL_KIND(w" + I + ") == KIND_MOVING_WALL) {");
        v.push_back("ux = fld_u_ld(fld_u, (ulong)0 * N_PAD + (ulong)neighbour_at(n, xyz, " + I + "));");
        v.push_back("uy = fld_u_ld(fld_u, (ulong)1 * N_PAD + (ulong)neighbour_at(n, xyz, " + I + "));");
        if (lat.dim == 3) v.push_back("uz = fld_u_ld(fld_u, (ulong)2 * N_PAD + (ulong)neighbour_at(n, xyz, " + I + "));");
        v.push_back("}");
    }
    v.push_back("const float fo = po[" + I + "];");
    v.push_back("const float cu = " + fnum(c[0]) + " * ux + " + fnum(c[1]) + " * uy + " + fnum(c[2]) + " * uz;");
    v.push_back("const float fb = fo - 6.0f * " + W + " * rw * cu;");
    v.push_back("const float sp = fo + fb;");
    v.push_back("const float dm = fo - fb;");
    for (int a = 0; a < 3; ++a) v.push_back(std::string("const float p") + axis[a] + " = sp * " + fnum(c[a]) + " - dm * u" + axis[a] + ";");
    for (int a = 0; a < 3; ++a)
        v.push_back(std::string("const float r") + axis[a] + " = ((float)((int)xyz." + axis[a] + " + fp_o" + axis[a] + ") + " + hnum(c[a]) + ") - fp_r" + axis[a] + ";");
    auto acc = [&](int comp, const std::string& expr, const char* scale) {
        const std::string C = std::to_string(comp);
        v.push_back("turbolbm_acc(&a" + C + "_lo, &a" + C + "_hi, turbolbm_fx(" + expr + ", " + scale + ", &bad));");
    };
    acc(0, "px", "fp_sf");
    acc(1, "py", "fp_sf");
    acc(2, "pz", "fp_sf");
    acc(3, "ry * pz - rz * py", "fp_st");
    acc(4, "rz * px - rx * pz", "fp_st");
    acc(5, "rx * py - ry * px", "fp_st");
    acc(6, twow[0], "fp_sf");
    acc(7, twow[1], "fp_sf");
    acc(8, twow[2], "fp_sf");
    acc(9, "ry * " + twow[2] + " - rz * " + twow[1], "fp_st");
    acc(10, "rz * " + twow[0] + " - rx * " + twow[2], "fp_st");
    acc(11, "rx * " + twow[1] + " - ry * " + twow[0], "fp_st");
    v.push_back("turbolbm_acc(&a12_lo, &a12_hi, 1l);");
    v.push_back("}");
    return v;
}

std::vector<std::string> expected_arg_names(const Variant& v) {
    std::vector<std::string> fields;
    if (v.moving) fields.push_back("u");
    if (v.body_ids) fields.push_back("body_id");
    if (v.pressure) {
        fields.push_back("rho");
        fields.push_back("outlet_u_prev");
    }
    if (!v.local) fields.erase(std::remove_if(fields.begin(), fields.end(), [&](const std::string& f) { return f == "rho" || f == "outlet_u_prev"; }), fields.end());
    std::sort(fields.begin(), fields.end());
    fields.erase(std::unique(fields.begin(), fields.end()), fields.end());
    std::vector<std::string> n = {"red_part", "pop_f", "fld_celltype"};
    for (const std::string& f : fields) {
        n.push_back("fld_" + f);
        if (f == "body_id" || f == "outlet_u_prev")
            for (const char* s : {"key", "val", "bits", "count"}) n.push_back("sp_" + f + "_" + s);
    }
    n.push_back("parity_f");
    for (const char* s : {"fp_body", "fp_mask", "fp_value", "fp_ox", "fp_oy", "fp_oz", "fp_rx", "fp_ry", "fp_rz", "fp_sf", "fp_st"}) n.push_back(s);
    return n;
}

struct PlanOf {
    ModelConfig cfg;
    ActiveSet active;
    ModelRegistry mreg;
    std::unique_ptr<KernelFrontEnd> fe;
    AssemblerHooks hooks;
    ProgramPlan plan;
    PlanExtra extra;
    PlanOf(const ModuleRegistry& reg, ModelConfig c)
        : cfg(std::move(c)), active(resolve(reg, cfg)), mreg(build_registry(active, cfg)), fe(make_front_end(cfg)), hooks(production_hooks(*fe)), plan{cfg, active, mreg, {}, {}} {
        build_plan(reg, hooks, plan, extra);
        order_fragments(reg, plan, extra);
        fill_usage(plan, extra);
    }
    PlanOf(const PlanOf&) = delete;
    PlanOf& operator=(const PlanOf&) = delete;
};

void check_variant(const ModuleRegistry& reg, const Variant& v) {
    const ModelConfig cfg = config(v);
    const turbolbm::Lattice& lat = turbolbm::lattice(v.lat);
    INFO("lattice " << v.lat << ", streaming " << v.streaming << ", local " << v.local << ", pressure " << v.pressure << ", body_ids " << v.body_ids << ", sums " << v.sums << ", moving " << v.moving);

    {
        const PlanOf with(reg, cfg);
        const PlanOf without(reg, config(v, false));
        CHECK(has_force(with.plan, "f"));
        CHECK_FALSE(has_force(without.plan, "f"));
        const std::vector<PlacedFragment> frags = rho_w_fragments(with.plan, "f");
        std::vector<std::string> files;
        for (const PlacedFragment& pf : frags) files.push_back(pf.module->name + ":" + *pf.decl->file);
        std::vector<std::string> want;
        if (v.local) {
            if (v.pressure) want.push_back("boundary.pressure:pressure_incoming.clh");
            want.push_back("boundary.wall_density_local:wall_density.clh");
        }
        CHECK(files == want);
    }

    const ProgramSource ps = assemble(reg, cfg);
    const std::string& text = ps.text;
    const std::vector<std::string> all = split_lines(text);
    const std::vector<std::string> names = kernel_names(ps);

    const auto force_at = std::find(names.begin(), names.end(), "force_f");
    REQUIRE(force_at != names.end());
    CHECK(std::count(names.begin(), names.end(), "force_f") == 1);
    CHECK(std::count(names.begin(), names.end(), "exact_combine") == 1);
    REQUIRE(force_at + 1 != names.end());
    CHECK(*(force_at + 1) == "exact_combine");
    REQUIRE(force_at + 2 != names.end());
    CHECK(*(force_at + 2) == "prepare_f");
    CHECK(names.back() == "prepare_f");
    CHECK(std::find(names.begin(), names.end(), "write_incoming_f") < force_at);
    if (v.sums) {
        const auto sum_at = std::find(names.begin(), names.end(), "sum_incoming_f");
        REQUIRE(sum_at != names.end());
        CHECK(sum_at + 1 == force_at);
    }
    CHECK(count_of(text, "KERNEL void force_f(") == 1);
    CHECK(count_of(text, "KERNEL void exact_combine(") == 1);
    CHECK(count_of(text, "turbolbm_in_body(") == (v.body_ids ? 1u + static_cast<std::size_t>(lat.q - 1) : 0u));

    {
        std::size_t first = 0, last = 0, in_section = 0;
        for (std::size_t i = 1; i <= all.size(); ++i) {
            const auto o = ps.lines.lookup(static_cast<std::uint32_t>(i));
            if (o && o->first.module == "framework" && o->first.file == "gen:reduce") {
                if (in_section++ == 0) first = i;
                last = i;
            }
        }
        REQUIRE(in_section > 0);
        for (std::size_t i = first; i <= last; ++i) {
            const std::string l = trim(all[i - 1]);
            if (l.rfind("KERNEL void ", 0) != 0) continue;
            const bool ours = l.rfind("KERNEL void sum_incoming_f(", 0) == 0 || l.rfind("KERNEL void force_f(", 0) == 0 || l.rfind("KERNEL void exact_combine(", 0) == 0;
            CHECK(ours);
        }
        {
            const auto [ff, fl] = kernel_range(all, "KERNEL void force_f(");
            for (std::size_t i = ff; i <= fl; ++i) {
                const auto o = ps.lines.lookup(static_cast<std::uint32_t>(i));
                INFO("line " << i << ": " << trim(all[i - 1]));
                if (trim(all[i - 1]).empty()) continue;
                REQUIRE(o.has_value());
                const bool fw = o->first.module == "framework" && (o->first.file == "gen:reduce" || o->first.file == "gen:kernel");
                const bool frag = (o->first.module == "boundary.pressure" && o->first.file == "pressure_incoming.clh") || (o->first.module == "boundary.wall_density_local" && o->first.file == "wall_density.clh");
                CHECK((fw || frag));
            }
        }
        const std::size_t force_head = kernel_range(all, "KERNEL void force_f(").first;
        CHECK(force_head > first);
        CHECK(force_head < last);
        if (v.body_ids) {
            const ProgramSource base = assemble(reg, config(v, false));
            const std::vector<std::string> bl = split_lines(base.text);
            std::vector<std::string> rest_lines;
            for (std::size_t i = 1; i <= all.size(); ++i)
                if (i < first || i > last) rest_lines.push_back(all[i - 1]);
            std::size_t j = 0, inserted = 0;
            for (const std::string& l : rest_lines) {
                if (j < bl.size() && l == bl[j]) {
                    ++j;
                } else {
                    ++inserted;
                    INFO("extra line: " << l);
                    CHECK(l.find("body_id") != std::string::npos);
                }
            }
            CHECK(j == bl.size());
            CHECK(inserted > 0);
        }
        if (!v.body_ids) {
            const ProgramSource base = assemble(reg, config(v, false));
            std::string rest;
            for (std::size_t i = 1; i <= all.size(); ++i)
                if (i < first || i > last) rest += all[i - 1] + "\n";
            CHECK(rest == base.text);
            CHECK(turbolbm_test::before_service_kernels(text) == turbolbm_test::before_service_kernels(base.text));
            std::vector<std::string> without = names;
            without.erase(std::remove_if(without.begin(), without.end(), [](const std::string& n) { return n == "force_f" || n == "exact_combine" || n == "sum_incoming_f"; }), without.end());
            CHECK(without == kernel_names(base));
        }
    }

    const KernelInfo* k = find_kernel(ps, "force_f");
    REQUIRE(k != nullptr);
    CHECK((k->role == KernelRole::view));
    CHECK(k->instance == "view");
    CHECK((k->shape == LaunchShape::linear));
    CHECK((k->domain == cfg.block.owned));
    {
        std::vector<std::string> got;
        for (const KernelArg& a : k->args) got.push_back(a.name);
        CHECK(got == expected_arg_names(v));
        REQUIRE(k->args.size() >= 14);
        auto arg = [&](const std::string& name) -> const KernelArg* {
            for (const KernelArg& a : k->args)
                if (a.name == name) return &a;
            return nullptr;
        };
        const KernelArg* red = arg("red_part");
        REQUIRE(red != nullptr);
        CHECK((red->type == turbolbm::ArgType::buffer));
        CHECK((red->elem == Elem::i64));
        CHECK((red->src.kind == ArgSource::Kind::output));
        CHECK(red->src.name == "red_part");
        const KernelArg* pop = arg("pop_f");
        REQUIRE(pop != nullptr);
        CHECK((pop->type == turbolbm::ArgType::buffer_const));
        CHECK((pop->src.kind == ArgSource::Kind::population));
        CHECK(pop->src.name == "f");
        const KernelArg* par = arg("parity_f");
        REQUIRE(par != nullptr);
        CHECK((par->type == turbolbm::ArgType::u32));
        CHECK((par->src.kind == ArgSource::Kind::parity));
        struct Fp {
            const char* name;
            turbolbm::ArgType type;
        };
        const Fp fps[11] = {{"fp_body", turbolbm::ArgType::u32}, {"fp_mask", turbolbm::ArgType::u32}, {"fp_value", turbolbm::ArgType::u32}, {"fp_ox", turbolbm::ArgType::i32}, {"fp_oy", turbolbm::ArgType::i32}, {"fp_oz", turbolbm::ArgType::i32},
                            {"fp_rx", turbolbm::ArgType::f32}, {"fp_ry", turbolbm::ArgType::f32},   {"fp_rz", turbolbm::ArgType::f32},   {"fp_sf", turbolbm::ArgType::i32}, {"fp_st", turbolbm::ArgType::i32}};
        for (const Fp& f : fps) {
            INFO("argument " << f.name);
            const KernelArg* a = arg(f.name);
            REQUIRE(a != nullptr);
            CHECK((a->type == f.type));
            CHECK((a->src.kind == ArgSource::Kind::output));
            CHECK(a->src.name == f.name);
        }
        for (const KernelArg& a : k->args)
            if (a.name.rfind("fld_", 0) == 0) CHECK((a.type == turbolbm::ArgType::buffer_const));
    }

    const auto [first, last] = kernel_range(all, "KERNEL void force_f(");
    REQUIRE(first > 0);
    std::vector<std::string> lines;
    for (std::size_t i = first; i <= last; ++i) {
        const std::string l = trim(all[i - 1]);
        if (!l.empty()) lines.push_back(l);
    }
    REQUIRE(lines.size() > 100);
    {
        const std::string& head = lines.front();
        CHECK(head.rfind("KERNEL void force_f(GLOBAL ulong* restrict red_part, const GLOBAL pop_f_t* restrict pop_f, const GLOBAL fld_celltype_t* restrict fld_celltype", 0) == 0);
        const std::string tail =
            ", const uint parity_f, const uint fp_body, const uint fp_mask, const uint fp_value, const int fp_ox, const int fp_oy, const int fp_oz, const float fp_rx, const float fp_ry, const float fp_rz, const int fp_sf, const int fp_st)";
        CHECK(head.size() > tail.size());
        CHECK(head.compare(head.size() - tail.size(), tail.size(), tail) == 0);
    }
    CHECK(lines[1] == "{");
    CHECK(lines.back() == "}");
    CHECK(std::count(lines.begin(), lines.end(), "barrier(CLK_LOCAL_MEM_FENCE);") == 0);
    for (const std::string& l : lines) CHECK(l.find("return") == std::string::npos);
    {
        std::string joined;
        for (const std::string& l : lines) joined += l + "\n";
        CHECK(count_of(joined, "atomic") == 0);
        CHECK(count_of(joined, "load_out(") == 1);
        CHECK(count_of(joined, "load_in(") == (v.local ? 1u : 0u));
        CHECK(count_of(joined, "pop_f_ld(") == 0);
        CHECK(count_of(joined, "pop_f_st(") == 0);
        CHECK(count_of(joined, "pop_f[") == 0);
        CHECK(count_of(joined, "moving_wall_incoming") == 0);
        CHECK(count_of(joined, "pressure_incoming.clh") == (v.local && v.pressure ? 1u : 0u));
        CHECK(count_of(joined, "wall_density.clh") == (v.local ? 1u : 0u));
    }

    const std::vector<std::string> vlines = [&] {
        const auto [vf, vl] = kernel_range(all, "KERNEL void view_incoming_f(");
        std::vector<std::string> out;
        for (std::size_t i = vf; i <= vl; ++i) out.push_back(trim(all[i - 1]));
        return out;
    }();
    std::vector<std::string> cell_lines;
    for (const std::string& l : vlines)
        if (l.rfind("const index_t id =", 0) == 0 || l.rfind("const uint4 xyz =", 0) == 0 || l.rfind("const index_t n =", 0) == 0) cell_lines.push_back(l);
    REQUIRE(cell_lines.size() == 3);
    std::vector<std::string> frame = {"{", "__local ulong red_lo[256];", "__local ulong red_hi[256];"};
    for (int c = 0; c < 14; ++c) frame.push_back("ulong a" + std::to_string(c) + "_lo = 0ul, a" + std::to_string(c) + "_hi = 0ul;");
    frame.push_back("uint bad = 0u;");
    frame.push_back("const ulong gid = (ulong)get_global_id(0);");
    frame.push_back("if (gid < " + std::to_string(static_cast<std::uint64_t>(cfg.block.owned[0]) * cfg.block.owned[1] * cfg.block.owned[2]) + "ul) {");
    for (const std::string& l : cell_lines) frame.push_back(l);
    frame.push_back("const celltype_t celltype = fld_celltype_ld(fld_celltype, (ulong)n);");
    const bool inplace = std::string(v.streaming) == "streaming.inplace";
    frame.push_back(inplace ? "if (CELL_KIND(celltype) == KIND_FLUID && CELL_HAS(celltype, wall_adjacent)) {" : "if (CELL_KIND(celltype) == KIND_FLUID) {");
    REQUIRE(find_run(lines, frame, 1) == 1);
    const std::size_t nb_at = 1 + frame.size();
    REQUIRE(nb_at < lines.size());
    {
        std::vector<std::string> cases;
        for (std::size_t i = 1; i < first; ++i) {
            const std::string t = trim(all[i - 1]);
            const std::string tag = "case " + std::to_string(cases.size()) + ": return ";
            if (t.rfind(tag, 0) == 0 && t.back() == ';') cases.push_back(t.substr(tag.size(), t.size() - tag.size() - 1));
        }
        const std::unique_ptr<IndexEmitter> idx = make_index_emitter(cfg.block, LaunchShape::linear);
        std::vector<std::string> want = {"n"};
        for (int kk = 1; kk < lat.q; ++kk) {
            const auto& c = lat.c[static_cast<std::size_t>(kk)];
            want.push_back(idx->neighbour(c[0], c[1], c[2]));
        }
        CHECK(cases.size() >= want.size());
        CHECK(std::vector<std::string>(cases.end() - static_cast<std::ptrdiff_t>(std::min(cases.size(), want.size())), cases.end()) == want);
        for (const std::string& l : lines) CHECK(l.rfind("const index_t nb[", 0) != 0);
    }

    std::size_t at = nb_at;
    for (int i = 1; i < lat.q; ++i) {
        const std::string I = std::to_string(i);
        INFO("direction " << i);
        REQUIRE(at + 1 < lines.size());
        CHECK(lines[at] == "const celltype_t w" + I + " = fld_celltype_ld(fld_celltype, (ulong)neighbour_at(n, xyz, " + I + "));");
        const std::string sel = "(((uint)w" + I + " & fp_mask) == fp_value)";
        const std::string m = v.body_ids ? "(fp_mask != 0u ? " + sel + " : turbolbm_in_body(sp_body_id_key, sp_body_id_val, sp_body_id_bits, fld_body_id, neighbour_at(n, xyz, " + I + "), fp_body))" : sel;
        CHECK(lines[at + 1] == "const bool b" + I + " = (CELL_KIND(w" + I + ") == KIND_WALL || CELL_KIND(w" + I + ") == KIND_MOVING_WALL) && " + m + ";");
        at += 2;
    }
    {
        std::string any = "if (b1";
        for (int i = 2; i < lat.q; ++i) any += " || b" + std::to_string(i);
        any += ") {";
        REQUIRE(at < lines.size());
        CHECK(lines[at] == any);
        ++at;
    }
    CHECK(lines[at] == "float po[" + std::to_string(lat.q) + "];");
    ++at;
    std::size_t rw_at = at;
    while (rw_at < lines.size() && lines[rw_at] != "float rw = 1.0f;") ++rw_at;
    REQUIRE(rw_at < lines.size());
    CHECK(rw_at > at);
    std::size_t after = rw_at + 1;
    if (v.local) {
        REQUIRE(after + 3 < lines.size());
        CHECK(lines[after] == "{");
        CHECK(lines[after + 1] == "struct locals_f f;");
        CHECK(lines[after + 2] == "f.rho_w = 1.0f;");
        std::size_t rw_end = after + 3;
        while (rw_end < lines.size() && lines[rw_end] != "rw = f.rho_w;") ++rw_end;
        REQUIRE(rw_end + 1 < lines.size());
        CHECK(lines[rw_end + 1] == "}");
        std::vector<std::string> comments;
        for (std::size_t i = after + 3; i < rw_end; ++i)
            if (lines[i].rfind("{ /* ", 0) == 0) comments.push_back(lines[i]);
        std::vector<std::string> want;
        if (v.pressure) want.push_back("{ /* boundary.pressure: pressure_incoming.clh */");
        want.push_back("{ /* boundary.wall_density_local: wall_density.clh */");
        CHECK(comments == want);
        std::size_t first_frag = after + 3;
        while (first_frag < rw_end && lines[first_frag].rfind("{ /* ", 0) != 0) ++first_frag;
        CHECK(first_frag > after + 3);
        after = rw_end + 2;
    } else {
        CHECK(std::count(lines.begin(), lines.end(), "rw = f.rho_w;") == 0);
        CHECK(std::count(lines.begin(), lines.end(), "struct locals_f f;") == 0);
    }

    std::size_t cursor = after;
    for (int i = 1; i < lat.q; ++i) {
        INFO("link block " << i);
        const std::vector<std::string> block = link_block(lat, i, v.moving);
        const std::ptrdiff_t p = find_run(lines, block, cursor);
        REQUIRE(p >= 0);
        CHECK(static_cast<std::size_t>(p) == cursor);
        cursor = static_cast<std::size_t>(p) + block.size();
    }
    {
        std::vector<std::string> end = {"}", "}", "}", "turbolbm_acc(&a13_lo, &a13_hi, (long)bad);", "const ulong grp = (ulong)get_group_id(0);"};
        for (int c = 0; c < 14; ++c)
            end.push_back("turbolbm_group_sum(red_lo, red_hi, a" + std::to_string(c) + "_lo, a" + std::to_string(c) + "_hi, red_part, 2ul * (grp * 14ul + " + std::to_string(c) + "ul));");
        end.push_back("}");
        REQUIRE(cursor <= lines.size());
        const std::vector<std::string> got(lines.begin() + static_cast<std::ptrdiff_t>(cursor), lines.end());
        CHECK(got == end);
    }

    {
        const std::regex tables("\\b(CX|CY|CZ|W|OPP|DIM)\\b");
        std::size_t framework_lines = 0;
        for (std::size_t i = first; i <= last; ++i) {
            const auto o = ps.lines.lookup(static_cast<std::uint32_t>(i));
            const bool fragment_line = o && o->first.module != "framework";
            if (fragment_line) continue;
            ++framework_lines;
            const std::string l = trim(all[i - 1]);
            INFO("line " << i << ": " << l);
            CHECK_FALSE(std::regex_search(l, tables));
        }
        CHECK(framework_lines > 100);
    }
}

std::string reader_toml(const char* name, const char* order_key, const char* others) {
    return std::string("[module]\nname = \"") + name + "\"\nrequires = [\"boundary.wall\", \"velocity:f\"]\n\n[[fragment]]\nstage  = \"incoming\"\nset    = \"f\"\nfile   = \"read_p.clh\"\n" + order_key + " = [\"boundary.wall_density_local\", " + std::string(others) + "]\nreads  = [\"celltype\", \"P.omega\", \"f.pop\"]\nwrites = [\"f.pop\"]\n";
}
const char* kReadClh = "if (CELL_KIND(celltype) == KIND_FLUID) f.pop[1] = f.pop[1] * P.omega;\n";

}

TEST_CASE("force pass text: force_f of D2Q9 and D3Q19, both generators, wall density reference and local, with boundary.pressure and boundary.moving_wall") {
    const ModuleRegistry reg = load();
    for (const char* lat : {"d2q9", "d3q19"})
        for (const char* streaming : {"streaming.inplace", "streaming.two_array"})
            for (const bool local : {false, true}) check_variant(reg, Variant{lat, streaming, local});
}

TEST_CASE("force pass text: without observe.body_ids, without boundary.pressure or boundary.moving_wall, together with observe.sums") {
    const ModuleRegistry reg = load();
    check_variant(reg, Variant{"d2q9", "streaming.inplace", false, false, false, true, false});
    check_variant(reg, Variant{"d3q19", "streaming.two_array", true, false, false, false, true});
    check_variant(reg, Variant{"d2q9", "streaming.two_array", false, true, true, true, true});
}

TEST_CASE("rho_w_fragments: a stage-3 fragment before the rho_w writer that reads a parameter is refused with E_ACCESS_FORM; one after it is not copied") {
    for (const char* streaming : {"streaming.inplace", "streaming.two_array"}) {
        INFO("streaming " << streaming);
        const Variant v{"d2q9", streaming, true};
        turbolbm_m17a::TempTree tmp("m19b_badrho");
        ModuleRegistry reg = load();
        reg.add(turbolbm_m17a::write_and_parse(tmp, "badrho", reader_toml("test.badrho", "before", "\"boundary.pressure\", \"boundary.moving_wall\""), {{"read_p.clh", kReadClh}}));
        reg.add(turbolbm_m17a::write_and_parse(tmp, "latereader", reader_toml("test.latereader", "after", "\"boundary.pressure\", \"boundary.moving_wall\""), {{"read_p.clh", kReadClh}}));

        ModelConfig bad = config(v);
        bad.modules.push_back("test.badrho");
        const AssemblyError e = turbolbm_m17a::expect_assembly_error([&] { (void)assemble(reg, bad); });
        INFO("message: " << e.what());
        CHECK((e.code() == ErrorCode::E_ACCESS_FORM));
        CHECK(e.requirement() == "CORE-21");
        CHECK(e.module() == "test.badrho");
        CHECK(std::string(e.what()).find("read_p") != std::string::npos);
        CHECK(std::string(e.what()).find("omega") != std::string::npos);

        ModelConfig late = config(v);
        late.modules.push_back("test.latereader");
        const PlanOf plan(reg, late);
        std::vector<std::string> files;
        for (const PlacedFragment& pf : rho_w_fragments(plan.plan, "f")) files.push_back(*pf.decl->file);
        CHECK(files == std::vector<std::string>{"pressure_incoming.clh", "wall_density.clh"});
        const ProgramSource ps = assemble(reg, late);
        const auto [first, last] = kernel_range(split_lines(ps.text), "KERNEL void force_f(");
        REQUIRE(first > 0);
        std::string force_text;
        const std::vector<std::string> all = split_lines(ps.text);
        for (std::size_t i = first; i <= last; ++i) force_text += all[i - 1] + "\n";
        CHECK(force_text.find("read_p.clh") == std::string::npos);
    }
}
