#include "model/assembler/classes.hpp"

#include <algorithm>
#include <cctype>
#include <set>

#include "base/error.hpp"

namespace turbolbm::model {

namespace {

constexpr const char* kReq = "ARCH-32";

[[noreturn]] void fail(const std::string& module, const SrcPos& pos, const std::string& detail) {
    throw AssemblyError(ErrorCode::E_CLASS, kReq, module, pos, detail);
}

CellClass make(CellClass::Op op) {
    CellClass c;
    c.op = op;
    return c;
}

CellClass atom(const std::string& group, const std::string& value) {
    CellClass c = make(CellClass::Op::atom);
    c.group = group;
    c.value = value;
    return c;
}

CellClass negate(CellClass a) {
    CellClass c = make(CellClass::Op::not_);
    c.args.push_back(std::move(a));
    return c;
}

CellClass any_of(const std::vector<CellCondition>& cs) {
    if (cs.empty()) return make(CellClass::Op::none);
    CellClass c = make(CellClass::Op::or_);
    for (const CellCondition& k : cs) c.args.push_back(atom(k.group, k.value));
    return c;
}

struct GroupInfo {
    bool enabled = false;
    std::uint32_t width = 0;
    std::vector<std::string> values;
};

std::optional<GroupInfo> group_info(const ClassScope& s, const std::string& name) {
    if (const BitGroup* g = s.layout.find(name)) return GroupInfo{true, g->width, g->values};
    for (const std::string& mn : s.modules.names()) {
        const Module* m = s.modules.find(mn);
        if (m == nullptr) continue;
        for (const BitGroupDecl& d : m->celltypes)
            if (d.name == name) return GroupInfo{false, d.width, d.values};
    }
    return std::nullopt;
}

std::vector<std::string> spellings_of(const ClassScope& s, const std::string& value) {
    std::vector<std::string> out;
    std::set<std::string> seen;
    const auto add = [&](const std::string& group, const std::vector<std::string>& values) {
        if (std::find(values.begin(), values.end(), value) != values.end() && seen.insert(group).second) out.push_back(group + ":" + value);
    };
    for (const BitGroup& g : s.layout.groups()) add(g.name, g.values);
    for (const std::string& mn : s.modules.names())
        if (const Module* m = s.modules.find(mn))
            for (const BitGroupDecl& d : m->celltypes) add(d.name, d.values);
    return out;
}

class ClassParser {
public:
    ClassParser(std::string_view text, const ClassScope& scope, const std::string& module, const SrcPos& pos)
        : text_(text), scope_(scope), module_(module), pos_(pos) {}

    CellClass run() {
        CellClass c = parse_or();
        skip();
        if (i_ != text_.size()) err("unexpected '" + std::string(1, text_[i_]) + "'");
        return c;
    }

private:
    std::string_view text_;
    const ClassScope& scope_;
    const std::string& module_;
    const SrcPos& pos_;
    std::size_t i_ = 0;

    [[noreturn]] void err(const std::string& what) const {
        fail(module_, pos_, "cell class '" + std::string(text_) + "': " + what);
    }
    void skip() {
        while (i_ < text_.size() && std::isspace(static_cast<unsigned char>(text_[i_])) != 0) ++i_;
    }
    bool eat(char c) {
        skip();
        if (i_ < text_.size() && text_[i_] == c) {
            ++i_;
            return true;
        }
        return false;
    }
    char peek() {
        skip();
        return i_ < text_.size() ? text_[i_] : '\0';
    }
    std::string ident() {
        skip();
        const std::size_t b = i_;
        if (i_ < text_.size() && (std::isalpha(static_cast<unsigned char>(text_[i_])) != 0 || text_[i_] == '_')) {
            while (i_ < text_.size() && (std::isalnum(static_cast<unsigned char>(text_[i_])) != 0 || text_[i_] == '_')) ++i_;
        }
        return std::string(text_.substr(b, i_ - b));
    }

    CellClass parse_or() {
        CellClass first = parse_and();
        if (peek() != '|') return first;
        CellClass c = make(CellClass::Op::or_);
        c.args.push_back(std::move(first));
        while (eat('|')) c.args.push_back(parse_and());
        return c;
    }
    CellClass parse_and() {
        CellClass first = parse_unary();
        if (peek() != '&') return first;
        CellClass c = make(CellClass::Op::and_);
        c.args.push_back(std::move(first));
        while (eat('&')) c.args.push_back(parse_unary());
        return c;
    }
    CellClass parse_unary() {
        if (eat('!')) return negate(parse_unary());
        if (eat('(')) {
            CellClass c = parse_or();
            if (!eat(')')) err("missing ')'");
            return c;
        }
        return parse_atom();
    }

    CellClass parse_atom() {
        const char c = peek();
        if (c == '\0') err("a class is missing");
        const std::string name = ident();
        if (name.empty()) err("unexpected '" + std::string(1, c) + "'");
        if (name == "all" && peek() != ':' && peek() != '(') return make(CellClass::Op::all);
        if (peek() == '(') {
            if (name != "updated" && name != "wall_like") err("'" + name + "' is not a predicate (updated or wall_like)");
            eat('(');
            const std::string set = ident();
            if (set.empty() || !eat(')')) err("'" + name + "(' needs a population set name and ')'");
            const SetKinds* k = nullptr;
            for (const SetKinds& sk : scope_.kinds)
                if (sk.set == set) k = &sk;
            if (k == nullptr) err("'" + name + "(" + set + ")': no population set '" + set + "' in the program");
            return name == "updated" ? negate(any_of(k->skipped)) : any_of(k->wall_like);
        }
        if (eat(':')) {
            const std::string value = ident();
            if (value.empty()) err("'" + name + ":' is missing the value name");
            const auto info = group_info(scope_, name);
            if (!info) err("unknown bit group '" + name + "'");
            if (std::find(info->values.begin(), info->values.end(), value) == info->values.end())
                err("group '" + name + "' has no value '" + value + "'");
            return atom(name, value);
        }
        const auto info = group_info(scope_, name);
        if (info) {
            if (info->width != 1)
                err("group '" + name + "' is " + std::to_string(info->width) + " bits wide; write '" + name + ":<value>' (values: " +
                    [&] {
                        std::string v;
                        for (const std::string& x : info->values) v += (v.empty() ? "" : ", ") + x;
                        return v;
                    }() + ")");
            return atom(name, "");
        }
        const std::vector<std::string> sp = spellings_of(scope_, name);
        if (!sp.empty()) {
            std::string list;
            for (const std::string& s : sp) list += (list.empty() ? "" : ", ") + s;
            err("'" + name + "' is a value name without its group; write " + list);
        }
        err("unknown name '" + name + "'");
    }
};

void collect_groups(const CellClass& c, std::set<std::string>& out) {
    if (c.op == CellClass::Op::atom) out.insert(c.group);
    for (const CellClass& a : c.args) collect_groups(a, out);
}

std::string join(const std::vector<CellClass>& args, const char* sep) {
    std::string s;
    for (const CellClass& a : args) s += (s.empty() ? "" : sep) + to_text(a);
    return s;
}

}

CellClass parse_class(std::string_view text, const ClassScope& scope, const std::string& module, const SrcPos& pos) {
    return ClassParser(text, scope, module, pos).run();
}

CellClass parse_domain(std::string_view domain, const ClassScope& scope, const std::string& module, const SrcPos& pos) {
    std::string d;
    for (const char c : domain)
        if (std::isspace(static_cast<unsigned char>(c)) == 0) d += c;
    if (d == "cells") return make(CellClass::Op::all);
    if (d.rfind("cells(", 0) == 0 && d.back() == ')') {
        const std::string inner = d.substr(6, d.size() - 7);
        if (inner.empty()) fail(module, pos, "domain '" + std::string(domain) + "': cells() names no class (write cells or cells(<class>))");
        return parse_class(inner, scope, module, pos);
    }
    if (d.rfind("entries(", 0) == 0 && d.back() == ')') {
        const std::string field = d.substr(8, d.size() - 9);
        for (const std::string& name : scope.modules.names())
            for (const FieldDecl& f : scope.modules.find(name)->fields)
                if (f.name == field && f.kind == FieldKind::sparse && f.entries) return parse_class(f.entries->cls, scope, module, pos);
        throw AssemblyError(ErrorCode::E_UNKNOWN_NAME, "ARCH-47", module, pos, "domain '" + std::string(domain) + "': no module declares a sparse field '" + field + "' with `entries`");
    }
    if (d.rfind("particles(", 0) == 0 && d.back() == ')') {
        const std::string set = d.substr(10, d.size() - 11);
        for (const std::string& name : scope.modules.names())
            for (const LagrangianDecl& l : scope.modules.find(name)->lagrangian)
                if (l.name == set) return CellClass{};
    }
    for (const char* deferred : {"particles", "links", "reduce"})
        if (d.rfind(deferred, 0) == 0)
            throw turbolbm::Error(turbolbm::ErrorKind::Configuration,
                              "[ARCH-32] " + module + ": domain '" + std::string(domain) + "' is not supported (only cells and cells(<class>))");
    fail(module, pos, "domain '" + std::string(domain) + "' is not cells, cells(<class>), particles(...), links(...) or reduce(...)");
}

bool matches(const CellClass& c, const CelltypeLayout& layout, std::uint32_t word) {
    switch (c.op) {
        case CellClass::Op::all: return true;
        case CellClass::Op::none: return false;
        case CellClass::Op::atom: {
            const BitGroup* g = layout.find(c.group);
            if (g == nullptr) return false;
            if (c.value.empty()) return (word & g->mask()) == g->mask();
            if (std::find(g->values.begin(), g->values.end(), c.value) == g->values.end()) return false;
            return (word & g->mask()) == g->code(c.value);
        }
        case CellClass::Op::not_: return !matches(c.args.at(0), layout, word);
        case CellClass::Op::and_:
            for (const CellClass& a : c.args)
                if (!matches(a, layout, word)) return false;
            return true;
        case CellClass::Op::or_:
            for (const CellClass& a : c.args)
                if (matches(a, layout, word)) return true;
            return false;
    }
    return false;
}

std::optional<std::string> overlap(const CellClass& a, const CellClass& b, const CelltypeLayout& layout) {
    std::set<std::string> named;
    collect_groups(a, named);
    collect_groups(b, named);
    std::vector<const BitGroup*> groups;
    for (const BitGroup& g : layout.groups())
        if (named.count(g.name) != 0) groups.push_back(&g);

    struct Choice { std::string label; std::uint32_t code; };
    std::vector<std::vector<Choice>> choices;
    std::uint64_t combos = 1;
    for (const BitGroup* g : groups) {
        std::vector<Choice> v;
        if (!g->values.empty())
            for (const std::string& val : g->values) v.push_back({g->name + ":" + val, g->code(val)});
        else
            for (std::uint32_t k = 0; k < (1u << g->width); ++k) v.push_back({g->name + ":" + std::to_string(k), k << g->offset});
        combos *= v.size();
        if (combos > 65536u) return std::string("undecided");
        choices.push_back(std::move(v));
    }
    if (groups.empty()) {
        if (matches(a, layout, 0) && matches(b, layout, 0)) return std::string("every cell");
        return std::nullopt;
    }
    std::vector<std::size_t> idx(groups.size(), 0);
    for (std::uint64_t n = 0; n < combos; ++n) {
        std::uint32_t word = 0;
        for (std::size_t g = 0; g < groups.size(); ++g) word |= choices[g][idx[g]].code;
        if (matches(a, layout, word) && matches(b, layout, word)) {
            std::string w;
            for (std::size_t g = 0; g < groups.size(); ++g) w += (w.empty() ? "" : ", ") + choices[g][idx[g]].label;
            return w;
        }
        for (std::size_t g = 0; g < groups.size(); ++g) {
            if (++idx[g] < choices[g].size()) break;
            idx[g] = 0;
        }
    }
    return std::nullopt;
}

std::string to_text(const CellClass& c) {
    switch (c.op) {
        case CellClass::Op::all: return "all";
        case CellClass::Op::none: return "none";
        case CellClass::Op::atom: return c.value.empty() ? c.group : c.group + ":" + c.value;
        case CellClass::Op::not_: return "!" + to_text(c.args.at(0));
        case CellClass::Op::and_: return "(" + join(c.args, " & ") + ")";
        case CellClass::Op::or_: return "(" + join(c.args, " | ") + ")";
    }
    return "";
}

Stencil parse_stencil(const UseDecl& u, const ProgramPlan& plan, const std::string& module) {
    Stencil s;
    const auto ring = [&](bool faces_only) {
        for (int dx = -1; dx <= 1; ++dx)
            for (int dy = -1; dy <= 1; ++dy)
                for (int dz = -1; dz <= 1; ++dz) {
                    const int nz = (dx != 0) + (dy != 0) + (dz != 0);
                    if (nz == 0 || (faces_only && nz != 1)) continue;
                    s.offsets.push_back({dx, dy, dz});
                }
        s.neighbours = true;
    };
    const std::string& w = u.where;
    if (w == "own") {
        s.text = "own";
    } else if (w == "faces") {
        ring(true);
        s.text = "faces";
    } else if (w == "full") {
        ring(false);
        s.text = "full";
    } else if (w == "offsets") {
        s.offsets = u.offsets;
        s.text = "offsets";
        for (const auto& o : u.offsets) {
            for (const std::int32_t k : o)
                if (k < -2 || k > 2)
                    fail(module, u.pos, "[[uses]] where: offset component " + std::to_string(k) + " lies outside -2 to 2");
            if (o[0] != 0 || o[1] != 0 || o[2] != 0) s.neighbours = true;
        }
    } else if (w == "box") {
        if (u.box[0] < -2 || u.box[1] > 2 || u.box[0] > u.box[1])
            fail(module, u.pos, "[[uses]] where box(" + std::to_string(u.box[0]) + "," + std::to_string(u.box[1]) + ") needs -2 <= lo <= hi <= 2");
        const bool flat = !plan.sets.empty() && std::all_of(plan.sets.begin(), plan.sets.end(), [](const auto& kv) { return kv.second.lat->dim == 2; });
        for (int dx = u.box[0]; dx <= u.box[1]; ++dx)
            for (int dy = u.box[0]; dy <= u.box[1]; ++dy)
                for (int dz = flat ? 0 : u.box[0]; dz <= (flat ? 0 : u.box[1]); ++dz) {
                    s.offsets.push_back({dx, dy, dz});
                    if (dx != 0 || dy != 0 || dz != 0) s.neighbours = true;
                }
        s.text = "box(" + std::to_string(u.box[0]) + "," + std::to_string(u.box[1]) + ")";
    } else if (w.rfind("lattice(", 0) == 0 && w.back() == ')') {
        std::string set = w.substr(8, w.size() - 9);
        set.erase(std::remove_if(set.begin(), set.end(), [](char c) { return std::isspace(static_cast<unsigned char>(c)) != 0; }), set.end());
        if (set.empty()) fail(module, u.pos, "[[uses]] where '" + w + "' names no population set");
        const auto it = plan.sets.find(set);
        if (it == plan.sets.end())
            throw AssemblyError(ErrorCode::E_UNKNOWN_NAME, "ARCH-4", module, u.pos,
                                "[[uses]] where '" + w + "': no enabled module declares a population set '" + set + "'");
        for (const auto& c : it->second.lat->c)
            if (c[0] != 0 || c[1] != 0 || c[2] != 0) s.offsets.push_back({static_cast<std::int32_t>(c[0]), static_cast<std::int32_t>(c[1]), static_cast<std::int32_t>(c[2])});
        s.neighbours = true;
        s.text = w;
    } else {
        fail(module, u.pos, "[[uses]] where '" + w + "' is not own, faces, full, lattice(<set>) or an array of offsets");
    }
    return s;
}

}
