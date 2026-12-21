#pragma once

#include <string>

#include "model/modules/manifest.hpp"

namespace turbolbm::model {

inline std::string strip_when(const std::string& id) {
    const auto p = id.find('[');
    return p == std::string::npos ? id : id.substr(0, p);
}

inline bool part_compat(const std::string& a, const std::string& b) { return a.empty() || b.empty() || a == b; }

inline bool names_field(const Access& a, const std::string& field) {
    if (a.kind == Access::Kind::celltype) return field == "celltype";
    if (a.kind != Access::Kind::field) return false;
    return a.name == field || (!a.part.empty() && a.name + ":" + a.part == field);
}

inline bool entry_covers(const Access& a, const UseDecl& u) { return names_field(a, u.field) && part_compat(a.part, u.part); }

inline bool by_names_fragment(const std::string& b, const FragmentDecl& d) {
    return b == d.id || (b.find('[') == std::string::npos && b == strip_when(d.id));
}

inline bool use_names_fragment(const Module& m, const UseDecl& u, const FragmentDecl& d) {
    if (u.by.empty()) return true;
    (void)m;
    for (const std::string& b : u.by)
        if (by_names_fragment(b, d)) return true;
    return false;
}

inline bool use_names_pass(const Module& m, const UseDecl& u, const PassDecl& p) {
    if (u.by.empty()) return true;
    for (const std::string& b : u.by)
        if (b == p.name || b == m.name + "/" + p.name) return true;
    return false;
}

}
