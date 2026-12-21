#pragma once

#include <cstdint>
#include <string>
#include <string_view>
#include <vector>

#include "model/assembler/interfaces.hpp"

namespace turbolbm_test_b {

using namespace turbolbm::model;

class StubPull : public StreamingGenerator {
public:
    std::string_view name() const override { return "streaming.stub_pull"; }

    std::vector<KernelArg> buffer_args(const SetContext& c) const override {
        std::vector<KernelArg> v;
        for (std::uint32_t b = 0; b < 2; ++b) {
            KernelArg a;
            a.name = "pop_" + c.set.name + (b == 0 ? "_a" : "_b");
            a.type = turbolbm::ArgType::buffer;
            a.elem = c.storage;
            a.src.kind = ArgSource::Kind::population;
            a.src.name = c.set.name;
            a.src.component = b;
            v.push_back(a);
        }
        return v;
    }

    void emit_functions(Emitter& e, const SetContext& c) const override {
        const std::string s = c.set.name;
        const std::string P = "pop_" + s;
        const std::string pt = P + "_t";
        e.line("static inline void " + s + "_load_in(const index_t n, const uint4 xyz, const uint parity, const GLOBAL " + pt +
               "* a, const GLOBAL " + pt + "* b, const GLOBAL celltype_t* ct, float pop[" + std::to_string(c.lat.q) + "])");
        e.line("{");
        e.indent(1);
        e.line("const GLOBAL " + pt + "* src = parity ? b : a;");
        for (int k = 0; k < c.lat.q; ++k) {
            const auto& d = c.lat.c[static_cast<std::size_t>(k)];
            const std::string slot = std::to_string(k) + " * (ulong)N_PAD";
            if (k == 0) {
                e.line("pop[0] = " + P + "_ld(src, (ulong)n);");
                continue;
            }
            const std::string opp = std::to_string(c.lat.opp[static_cast<std::size_t>(k)]) + " * (ulong)N_PAD";
            e.line("{");
            e.indent(1);
            e.line("const index_t m = " + c.index.neighbour(-d[0], -d[1], -d[2]) + ";");
            e.line("pop[" + std::to_string(k) + "] = " + s + "_is_wall_like(ct[m]) ? " + P + "_ld(src, " + opp + " + (ulong)n) : " +
                   P + "_ld(src, " + slot + " + (ulong)m);");
            e.indent(-1);
            e.line("}");
        }
        e.indent(-1);
        e.line("}");
        e.line("static inline void " + s + "_store(const index_t n, const uint4 xyz, const uint parity, GLOBAL " + pt + "* a, GLOBAL " + pt +
               "* b, const float pop[" + std::to_string(c.lat.q) + "])");
        e.line("{");
        e.indent(1);
        e.line("GLOBAL " + pt + "* dst = parity ? a : b;");
        for (int k = 0; k < c.lat.q; ++k)
            e.line(P + "_st(dst, " + std::to_string(k) + " * (ulong)N_PAD + (ulong)n, pop[" + std::to_string(k) + "]);");
        e.indent(-1);
        e.line("}");
    }

    void emit_load(Emitter& e, const SetContext& c) const override {
        const std::string s = c.set.name;
        e.line(s + "_load_in(n, xyz, parity_" + s + ", pop_" + s + "_a, pop_" + s + "_b, fld_celltype, " + s + ".pop);");
    }
    void emit_store(Emitter& e, const SetContext& c) const override {
        const std::string s = c.set.name;
        e.line(s + "_store(n, xyz, parity_" + s + ", pop_" + s + "_a, pop_" + s + "_b, " + s + ".pop);");
    }
    std::vector<PassDecl> passes(const SetContext&) const override { return {}; }
};

}
