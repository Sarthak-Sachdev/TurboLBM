#include <cstdio>

#include "base/error.hpp"
#include "model/registry/celltype.hpp"

namespace turbolbm::model {

namespace {

struct Term { std::uint32_t mask = 0, value = 0; };

bool resolve(const CellCondition& c, const CelltypeLayout& lay, Term& t) {
    const BitGroup* g = lay.find(c.group);
    if (g == nullptr) return false;
    t.mask = g->mask();
    if (c.value.empty()) {
        if (g->width != 1) throw Error(ErrorKind::InvalidArgument, "tag condition on group '" + c.group + "' of width " + std::to_string(g->width));
        t.value = t.mask;
        return true;
    }
    for (const std::string& v : g->values)
        if (v == c.value) { t.value = g->code(v); return true; }
    return false;
}

bool any_match(const std::vector<CellCondition>& cs, const CelltypeLayout& lay, std::uint32_t word) {
    for (const CellCondition& c : cs) {
        Term t;
        if (resolve(c, lay, t) && (word & t.mask) == t.value) return true;
    }
    return false;
}

std::string expression(const std::vector<CellCondition>& cs, const CelltypeLayout& lay) {
    const int digits = lay.elem() == Elem::u8 ? 2 : lay.elem() == Elem::u16 ? 4 : 8;
    std::string out;
    for (const CellCondition& c : cs) {
        Term t;
        if (!resolve(c, lay, t)) continue;
        char buf[96];
        std::snprintf(buf, sizeof buf, "(((uint)(c) & 0x%0*xu) == 0x%0*xu)", digits, t.mask, digits, t.value);
        if (!out.empty()) out += " || ";
        out += buf;
    }
    return out.empty() ? "(false)" : "(" + out + ")";
}

}

bool is_wall_like(const SetKinds& k, const CelltypeLayout& lay, std::uint32_t word) { return any_match(k.wall_like, lay, word); }

bool is_updated(const SetKinds& k, const CelltypeLayout& lay, std::uint32_t word) { return !any_match(k.skipped, lay, word); }

std::string predicate_source(const SetKinds& k, const CelltypeLayout& lay) {
    return "static inline bool " + k.set + "_is_wall_like(const celltype_t c) { return " + expression(k.wall_like, lay) + "; }\n" +
           "static inline bool " + k.set + "_is_updated(const celltype_t c) { return !" + expression(k.skipped, lay) + "; }\n";
}

}
