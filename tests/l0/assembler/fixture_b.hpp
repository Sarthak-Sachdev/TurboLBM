#pragma once

#include <cstdint>
#include <string>
#include <string_view>
#include <vector>

#include "fixture_a.hpp"
#include "model/assembler/field_write.hpp"
#include "model/assembler/flavour.hpp"
#include "model/assembler/front_end.hpp"
#include "model/assembler/launch.hpp"
#include "model/assembler/params.hpp"

namespace turbolbm_test_b {

using namespace turbolbm_test_a;

inline Modules a1_modules_b(const std::vector<std::string>& outputs = {"rho", "u"}) {
    Modules m = a1_modules();
    ModelConfig c;
    c.derived_outputs = outputs;
    m.output = output_fields_module(c, "f");
    return m;
}

inline void enable_output(World& w, const std::vector<std::string>& outputs) {
    w.cfg.derived_outputs = outputs;
    w.enable("output.fields");
}

inline AssemblerHooks real_hooks(const World& w, const KernelFrontEnd& fe) {
    AssemblerHooks h = w.hooks();
    h.front = &fe;
    h.fragments = [](std::string_view n) -> const FragmentGenerator* {
        if (n == "field_write") return &field_write_generator();
        return nullptr;
    };
    return h;
}

inline ProgramSource run_real(const World& w) {
    const auto fe = make_front_end(w.cfg);
    return assemble_with(w.reg, w.cfg, real_hooks(w, *fe));
}

inline const KernelInfo& kernel_info(const ProgramSource& ps, const std::string& name) {
    for (const KernelInfo& k : ps.kernels)
        if (k.name == name) return k;
    FAIL("no kernel " << name);
    return ps.kernels.front();
}

inline std::string flat(const std::string& s) {
    std::string out;
    bool blank = false;
    for (char c : s) {
        if (c == ' ' || c == '\t' || c == '\n' || c == '\r') {
            if (!blank) out += ' ';
            blank = true;
        } else {
            out += c;
            blank = false;
        }
    }
    return out;
}

inline std::string params_struct(const std::string& program, const std::string& kernel) {
    const std::string f = flat(program);
    const std::string key = "struct params_" + kernel + " {";
    const auto b = f.find(key);
    if (b == std::string::npos) return "";
    const auto e = f.find("};", b);
    return e == std::string::npos ? f.substr(b) : f.substr(b, e + 2 - b);
}

inline std::string params_init(const std::string& program, const std::string& kernel) {
    const std::string f = flat(kernel_text(program, kernel));
    const std::string key = "const struct params_" + kernel + " P =";
    const auto b = f.find(key);
    if (b == std::string::npos) return "";
    const auto e = f.find(" };", b);
    return e == std::string::npos ? f.substr(b) : f.substr(b, e + 3 - b);
}

struct ArgRow {
    std::string name;
    turbolbm::ArgType type;
    bool operator==(const ArgRow& o) const { return name == o.name && type == o.type; }
};

inline std::vector<ArgRow> arg_rows(const KernelInfo& k) {
    std::vector<ArgRow> v;
    for (const KernelArg& a : k.args) v.push_back({a.name, a.type});
    return v;
}

struct KernelLine {
    std::string text;
    LineInfo origin;
    bool mapped = false;
};

inline std::vector<KernelLine> kernel_lines(const ProgramSource& ps, const std::string& name) {
    const auto lines = split_lines(ps.text);
    const auto org = origins(ps);
    std::vector<KernelLine> out;
    const std::string key = "KERNEL void " + name + "(";
    std::size_t i = 0;
    while (i < lines.size() && lines[i].rfind(key, 0) != 0) ++i;
    for (; i < lines.size(); ++i) {
        KernelLine l;
        l.text = lines[i];
        if (org[i]) {
            l.origin = *org[i];
            l.mapped = true;
        }
        out.push_back(l);
        if (lines[i] == "}") break;
    }
    return out;
}

inline std::string strip_comments(const std::string& s) {
    std::string out;
    for (std::size_t i = 0; i < s.size(); ++i) {
        if (s.compare(i, 2, "/*") == 0) {
            const auto e = s.find("*/", i + 2);
            if (e == std::string::npos) break;
            i = e + 1;
        } else if (s.compare(i, 2, "//") == 0) {
            while (i < s.size() && s[i] != '\n') ++i;
            out += '\n';
        } else {
            out += s[i];
        }
    }
    return out;
}

}
