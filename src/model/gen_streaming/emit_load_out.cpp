#include "model/gen_streaming/emit_common.hpp"

namespace turbolbm::model::inplace {

void emit_load_out_function(Emitter& e, const SetPlan& p) {
    emit_head(e, "static inline void " + p.s + "_load_out(const index_t n, const uint4 xyz, const uint parity, const GLOBAL pop_" + p.s + "_t* restrict pop_" + p.s +
           ", const GLOBAL fld_celltype_t* restrict fld_celltype, float pop[" + std::to_string(p.q) + "]) {");
    e.indent(1);
    emit_ab_prologue(e, p);
    emit_nb_prologue(e, p, p.one_step);
    if (!p.one_step) e.line("(void)fld_celltype;");
    for (int k = 0; k < p.q; ++k)
        e.line("pop[" + std::to_string(k) + "] = pop_" + p.s + "_ld(pop_" + p.s + ", " + store_address_text(p, 0, k, p.one_step) + ");");
    e.indent(-1);
    e.line("}");
}

}
