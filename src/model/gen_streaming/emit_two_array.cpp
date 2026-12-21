#include <string>

#include "model/gen_streaming/emit_common.hpp"
#include "model/gen_streaming/lattice_pairs.hpp"
#include "model/gen_streaming/two_array.hpp"

namespace turbolbm::model {

namespace {

using inplace::SetPlan;
using inplace::ul;

std::string num(int v) { return std::to_string(v); }

std::string copy_size(const SetPlan& p) { return ul(static_cast<std::uint64_t>(p.q) * p.np); }

std::string slot_offset(const SetPlan& p, int k) { return ul(static_cast<std::uint64_t>(k) * p.np); }

void load_copy_line(Emitter& e, const SetPlan& p) { e.line("const ulong c_ld = parity ? " + copy_size(p) + " : 0ul;"); }
void store_copy_line(Emitter& e, const SetPlan& p) { e.line("const ulong c_st = parity ? 0ul : " + copy_size(p) + ";"); }

std::string load_address(const SetPlan& p, int k) {
    if (k == 0) return "c_ld + (ulong)n";
    const int o = opposite(k);
    const std::string wall_copy = p.one_step ? "c_ld" : "c_st";
    return "(" + inplace::wall_test(p, o) + " ? " + wall_copy + " + " + slot_offset(p, o) + " + (ulong)n : c_ld + " + slot_offset(p, k) + " + (ulong)nb" + num(o) + ")";
}

std::string own_address(const SetPlan& p, const char* copy, int k) {
    return k == 0 ? std::string(copy) + " + (ulong)n" : std::string(copy) + " + " + slot_offset(p, k) + " + (ulong)n";
}

void store_lines(Emitter& e, const SetPlan& p) {
    for (int k = 0; k < p.q; ++k) e.line("pop_" + p.s + "_st(pop_" + p.s + ", " + own_address(p, "c_st", k) + ", pop[" + num(k) + "]);");
}

}

namespace twoarray {

void emit_load_in(Emitter& e, const SetPlan& p) {
    inplace::emit_head(e, "static inline void " + p.s + "_load_in(const index_t n, const uint4 xyz, const uint parity, const GLOBAL pop_" + p.s + "_t* restrict pop_" + p.s +
                              ", const GLOBAL fld_celltype_t* restrict fld_celltype, float pop[" + num(p.q) + "]) {");
    e.indent(1);
    load_copy_line(e, p);
    if (!p.one_step) store_copy_line(e, p);
    inplace::emit_nb_prologue(e, p, true);
    for (int k = 0; k < p.q; ++k) e.line("pop[" + num(k) + "] = pop_" + p.s + "_ld(pop_" + p.s + ", " + load_address(p, k) + ");");
    e.indent(-1);
    e.line("}");
}

void emit_load_out(Emitter& e, const SetPlan& p) {
    inplace::emit_head(e, "static inline void " + p.s + "_load_out(const index_t n, const uint4 xyz, const uint parity, const GLOBAL pop_" + p.s + "_t* restrict pop_" + p.s +
                              ", const GLOBAL fld_celltype_t* restrict fld_celltype, float pop[" + num(p.q) + "]) {");
    e.indent(1);
    load_copy_line(e, p);
    e.line("(void)xyz;");
    e.line("(void)fld_celltype;");
    for (int k = 0; k < p.q; ++k) e.line("pop[" + num(k) + "] = pop_" + p.s + "_ld(pop_" + p.s + ", " + own_address(p, "c_ld", k) + ");");
    e.indent(-1);
    e.line("}");
}

void emit_store(Emitter& e, const SetPlan& p) {
    inplace::emit_head(e, "static inline void " + p.s + "_store(const index_t n, const uint4 xyz, const uint parity, const celltype_t celltype, GLOBAL pop_" + p.s +
                              "_t* restrict pop_" + p.s + ", const GLOBAL fld_celltype_t* restrict fld_celltype, const float pop[" + num(p.q) + "]) {");
    e.indent(1);
    store_copy_line(e, p);
    e.line("(void)xyz;");
    e.line("(void)celltype;");
    e.line("(void)fld_celltype;");
    store_lines(e, p);
    e.indent(-1);
    e.line("}");
}

void emit_store_out(Emitter& e, const SetPlan& p) {
    inplace::emit_head(e, "static inline void " + p.s + "_store_out(const index_t n, const uint4 xyz, const uint parity, GLOBAL pop_" + p.s + "_t* restrict pop_" + p.s +
                              ", const GLOBAL fld_celltype_t* restrict fld_celltype, const float pop[" + num(p.q) + "]) {");
    e.indent(1);
    store_copy_line(e, p);
    e.line("(void)xyz;");
    e.line("(void)fld_celltype;");
    store_lines(e, p);
    e.indent(-1);
    e.line("}");
}

void emit_write_in(Emitter& e, const SetPlan& p) {
    inplace::emit_head(e, "static inline void " + p.s + "_write_in(const index_t n, const uint4 xyz, const uint k, const uint parity, const float value, GLOBAL pop_" + p.s +
                              "_t* restrict pop_" + p.s + ", const GLOBAL fld_celltype_t* restrict fld_celltype) {");
    e.indent(1);
    load_copy_line(e, p);
    if (!p.one_step) store_copy_line(e, p);
    inplace::emit_nb_prologue(e, p, true);
    e.line("switch (k) {");
    for (int k = 0; k < p.q; ++k) e.line("case " + num(k) + "u: pop_" + p.s + "_st(pop_" + p.s + ", " + load_address(p, k) + ", value); break;");
    e.line("default: break;");
    e.line("}");
    e.indent(-1);
    e.line("}");
}

void emit_refile(Emitter& e, const SetPlan& p) {
    inplace::emit_head(e, "static inline void " + p.s + "_refile(const index_t m, const uint4 xyz, const uint k, const uint parity, const uint change, GLOBAL pop_" + p.s +
                              "_t* restrict pop_" + p.s + ") {");
    e.indent(1);
    for (const char* v : {"m", "xyz", "k", "parity", "change"}) e.line(std::string("(void)") + v + ";");
    e.line("(void)pop_" + p.s + ";");
    e.indent(-1);
    e.line("}");
}

}

void emit_two_array_init(Emitter& e, const SetContext& c, InitFault fault) {
    const SetPlan p(c);
    inplace::refuse_scalar_init(c);
    const std::string q = num(p.q);
    const std::string pop = "pop_" + p.s;
    e.section("streaming.two_array", "streaming.two_array");
    inplace::emit_head(e, "static inline void " + p.s + "_feq_from_moments(const float rho, const float u[3], float feq[" + q + "]);");
    inplace::emit_head(e, "static inline void " + p.s + "_init(const index_t n, const uint4 xyz, GLOBAL " + pop + "_t* restrict " + pop +
                              ", const GLOBAL fld_celltype_t* restrict fld_celltype, const GLOBAL fld_" + inplace::moment_field(p) + "_t* restrict fld_" + inplace::moment_field(p) + ", const GLOBAL fld_u_t* restrict fld_u) {");
    e.indent(1);
    inplace::emit_init_value_store(e, p);
    if (!p.one_step && fault != InitFault::no_second_generation) {
        for (int k = 1; k < p.q; ++k) {
            e.line("if (" + inplace::wall_test(p, k) + ") {");
            e.indent(1);
            e.line(pop + "_st(" + pop + ", (ulong)n + " + ul(static_cast<std::uint64_t>(p.q + k) * p.np) + ", e0[" + num(k) + "]);");
            e.indent(-1);
            e.line("}");
        }
    }
    e.indent(-1);
    e.line("}");
}

KernelInfo emit_two_array_init_kernel(Emitter& e, const SetContext& c) { return inplace::emit_init_kernel_text(e, c, "streaming.two_array"); }

}
