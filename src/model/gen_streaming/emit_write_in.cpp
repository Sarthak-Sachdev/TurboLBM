#include "model/gen_streaming/emit_common.hpp"

namespace turbolbm::model::inplace {

void emit_write_in_function(Emitter& e, const SetPlan& p) {
    emit_head(e, "static inline void " + p.s + "_write_in(const index_t n, const uint4 xyz, const uint k, const uint parity, const float value, GLOBAL pop_" + p.s +
           "_t* restrict pop_" + p.s + ") {");
    e.indent(1);
    emit_ab_prologue(e, p);
    emit_nb_prologue(e, p, false);
    e.line("switch (k) {");
    for (int k = 0; k < p.q; ++k)
        e.line("case " + std::to_string(k) + "u: pop_" + p.s + "_st(pop_" + p.s + ", " + load_address_text(p, k) + ", value); break;");
    e.line("default: break;");
    e.line("}");
    e.indent(-1);
    e.line("}");
}

}
