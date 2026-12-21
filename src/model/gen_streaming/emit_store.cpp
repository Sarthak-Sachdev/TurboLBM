#include "model/gen_streaming/emit_common.hpp"

namespace turbolbm::model::inplace {

namespace {
void store_lines(Emitter& e, const SetPlan& p, bool select) {
    for (int k = 0; k < p.q; ++k)
        e.line("pop_" + p.s + "_st(pop_" + p.s + ", " + store_address_text(p, 1, k, select) + ", pop[" + std::to_string(k) + "]);");
}
}

void emit_store_function(Emitter& e, const SetPlan& p) {
    emit_head(e, "static inline void " + p.s + "_store(const index_t n, const uint4 xyz, const uint parity, const celltype_t celltype, GLOBAL pop_" + p.s +
           "_t* restrict pop_" + p.s + ", const GLOBAL fld_celltype_t* restrict fld_celltype, const float pop[" + std::to_string(p.q) + "]) {");
    e.indent(1);
    emit_ab_prologue(e, p);
    emit_nb_prologue(e, p, p.one_step);
    if (p.one_step) {
        e.line("if (CELL_HAS(celltype, wall_adjacent)) {");
        e.indent(1);
        store_lines(e, p, true);
        e.indent(-1);
        e.line("} else {");
        e.indent(1);
        store_lines(e, p, false);
        e.indent(-1);
        e.line("}");
    } else {
        e.line("(void)celltype;");
        e.line("(void)fld_celltype;");
        store_lines(e, p, false);
    }
    e.indent(-1);
    e.line("}");
}

void emit_store_out_function(Emitter& e, const SetPlan& p) {
    emit_head(e, "static inline void " + p.s + "_store_out(const index_t n, const uint4 xyz, const uint parity, GLOBAL pop_" + p.s + "_t* restrict pop_" + p.s +
           ", const GLOBAL fld_celltype_t* restrict fld_celltype, const float pop[" + std::to_string(p.q) + "]) {");
    e.indent(1);
    emit_ab_prologue(e, p);
    emit_nb_prologue(e, p, p.one_step);
    if (!p.one_step) e.line("(void)fld_celltype;");
    store_lines(e, p, p.one_step);
    e.indent(-1);
    e.line("}");
}

}
