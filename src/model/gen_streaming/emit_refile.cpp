#include "model/gen_streaming/emit_common.hpp"

namespace turbolbm::model::inplace {

void emit_refile_function(Emitter& e, const SetPlan& p) {
    const std::string buf = "pop_" + p.s;
    emit_head(e, "static inline void " + p.s + "_refile(const index_t m, const uint4 xyz, const uint k, const uint parity, const uint change, GLOBAL " + buf + "_t* restrict " + buf +
           ") {");
    e.indent(1);
    emit_ab_prologue(e, p);
    if (p.one_step) {
        e.line("(void)xyz;");
        e.line("const bool from_b = (change == 0u || change == 3u);");
        e.line("switch (k) {");
        for (int i = 1; i < p.q; i += 2) {
            const std::string si = std::to_string(i);
            e.line("case " + si + "u: " + buf + "[(ulong)m + (from_b ? a" + si + " : b" + si + ")] = " + buf + "[(ulong)m + (from_b ? b" + si + " : a" + si + ")]; break;");
        }
        e.line("default: break;");
        e.line("}");
    } else {
        for (const char* v : {"m", "xyz", "k", "parity", "change"}) e.line(std::string("(void)") + v + ";");
        e.line("(void)" + buf + ";");
    }
    e.indent(-1);
    e.line("}");
}

}
