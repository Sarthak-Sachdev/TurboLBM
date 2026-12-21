#include "model/gen_streaming/init.hpp"

#include <algorithm>
#include <string>

#include "base/error.hpp"
#include "model/gen_streaming/emit_common.hpp"

namespace turbolbm::model {

namespace {

using inplace::moment_field;
using inplace::SetPlan;
using inplace::ul;

void moment_lines(Emitter& e, const SetPlan& p, const std::string& cell, const std::string& rho_name, const std::string& u_name) {
    e.line("const float " + rho_name + " = fld_" + moment_field(p) + "_ld(fld_" + moment_field(p) + ", " + cell + ");");
    std::string comps;
    for (int a = 0; a < 3; ++a) {
        if (a > 0) comps += ", ";
        comps += a < p.ctx.lat.dim ? "fld_u_ld(fld_u, (ulong)" + std::to_string(a) + " * " + ul(p.np) + " + " + cell + ")" : "0.0f";
    }
    e.line("const float " + u_name + "[3] = {" + comps + "};");
}

bool block_ghost_init(const SetPlan& p) {
    const BlockGeometry& b = p.ctx.block;
    return (b.split[0] || b.split[1] || b.split[2]) && !p.one_step;
}

void second_generation(Emitter& e, const SetPlan& p) {
    const std::string pop = "pop_" + p.s;
    for (int k = 1; k < p.q; ++k) {
        const std::string sk = std::to_string(k);
        const int s1 = p.tables.store[1][static_cast<std::size_t>(k)].slot, s0 = p.tables.store[0][static_cast<std::size_t>(k)].slot;
        const std::uint64_t slot_lo = static_cast<std::uint64_t>(std::min(s0, s1)) * p.np;
        const std::uint64_t slot_hi = static_cast<std::uint64_t>(std::max(s0, s1)) * p.np;
        const std::string cell = inplace::cell_expr(p.tables.store[1][static_cast<std::size_t>(k)].dir);
        e.line("if (" + inplace::wall_test(p, k) + ") {");
        e.indent(1);
        e.line(pop + "_st(" + pop + ", " + cell + " + " + ul(slot_lo) + ", e0[" + sk + "]);");
        e.line(pop + "_st(" + pop + ", " + cell + " + " + ul(slot_hi) + ", e0[" + sk + "]);");
        e.indent(-1);
        e.line("}");
    }
}

}

namespace inplace {

std::string moment_field(const SetPlan& p) { return p.ctx.scalar_field.empty() ? "rho" : p.ctx.scalar_field; }

void emit_init_value_store(Emitter& e, const SetPlan& p) {
    const std::string q = std::to_string(p.q);
    const std::string pop = "pop_" + p.s;
    e.line("const celltype_t c = fld_celltype_ld(fld_celltype, (ulong)n);");
    e.line("if (!" + p.s + "_is_updated(c)) return;");
    inplace::emit_nb_prologue(e, p, true);
    e.line("float v[" + q + "];");
    e.line("float e0[" + q + "];");
    e.line("{");
    e.indent(1);
    moment_lines(e, p, "(ulong)n", "rho", "u");
    e.line(p.s + "_feq_from_moments(rho, u, e0);");
    e.indent(-1);
    e.line("}");
    e.line("v[0] = e0[0];");
    for (int k = 1; k < p.q; ++k) {
        const std::string sk = std::to_string(k);
        e.line("const index_t m" + sk + " = " + p.s + "_is_updated(fld_celltype_ld(fld_celltype, (ulong)nb" + sk + ")) ? nb" + sk + " : n;");
        e.line("{");
        e.indent(1);
        e.line("float e" + sk + "[" + q + "];");
        moment_lines(e, p, "(ulong)m" + sk, "rho", "u");
        e.line(p.s + "_feq_from_moments(rho, u, e" + sk + ");");
        e.line("v[" + sk + "] = e" + sk + "[" + sk + "];");
        e.indent(-1);
        e.line("}");
    }
    e.line(p.s + "_store_out(n, xyz, 1u, " + pop + ", fld_celltype, v);");
}

void refuse_scalar_init(const SetContext& c) {
    if (lattice_kind(c.lat) == LatticeKind::scalar && c.scalar_field.empty())
        throw Error(ErrorKind::Configuration, "MEM-4: set " + c.set.name + ": lattice " + std::string(c.lat.name) +
                                                  " is a scalar lattice; its initialisation is not built");
}

KernelInfo emit_init_kernel_text(Emitter& e, const SetContext& c, const std::string& module) {
    const SetPlan p(c);
    refuse_scalar_init(c);
    const std::string& s = c.set.name;
    const std::string pop = "pop_" + s;
    e.section(module, module);
    e.line("KERNEL void init_" + s + "(GLOBAL " + pop + "_t* restrict " + pop + ",");
    e.indent(1);
    e.line("const GLOBAL fld_celltype_t* restrict fld_celltype,");
    e.line("const GLOBAL fld_" + moment_field(p) + "_t* restrict fld_" + moment_field(p) + ",");
    e.line("const GLOBAL fld_u_t* restrict fld_u) {");
    c.index.emit_cell(e);
    e.line(s + "_init(n, xyz, " + pop + ", fld_celltype, fld_" + moment_field(p) + ", fld_u);");
    if (block_ghost_init(p)) e.line(s + "_init_halo(n, xyz, " + pop + ", fld_celltype, fld_" + moment_field(p) + ", fld_u);");
    e.indent(-1);
    e.line("}");

    KernelInfo info;
    info.name = "init_" + s;
    info.domain = c.block.owned;
    info.args.push_back(KernelArg{pop, ArgType::buffer, c.storage, {ArgSource::Kind::population, s, 0}});
    info.args.push_back(KernelArg{"fld_celltype", ArgType::buffer_const, c.ct.elem(), {ArgSource::Kind::field, "celltype", 0}});
    info.args.push_back(KernelArg{"fld_" + moment_field(p), ArgType::buffer_const, Elem::f32, {ArgSource::Kind::field, moment_field(p), 0}});
    info.args.push_back(KernelArg{"fld_u", ArgType::buffer_const, Elem::f32, {ArgSource::Kind::field, "u", 0}});
    return info;
}

}

void emit_init(Emitter& e, const SetContext& c, InitFault fault) {
    const SetPlan p(c);
    inplace::refuse_scalar_init(c);
    const std::string q = std::to_string(p.q);
    const std::string pop = "pop_" + p.s;
    e.section("streaming.inplace", "streaming.inplace");
    inplace::emit_head(e, "static inline void " + p.s + "_feq_from_moments(const float rho, const float u[3], float feq[" + q + "]);");
    inplace::emit_head(e, "static inline void " + p.s + "_init(const index_t n, const uint4 xyz, GLOBAL " + pop + "_t* restrict " + pop +
                              ", const GLOBAL fld_celltype_t* restrict fld_celltype, const GLOBAL fld_" + moment_field(p) + "_t* restrict fld_" + moment_field(p) + ", const GLOBAL fld_u_t* restrict fld_u) {");
    e.indent(1);
    inplace::emit_init_value_store(e, p);
    if (!p.one_step && fault != InitFault::no_second_generation) second_generation(e, p);
    e.indent(-1);
    e.line("}");
    if (block_ghost_init(p) && fault == InitFault::no_second_generation) {
        inplace::emit_head(e, "static inline void " + p.s + "_init_halo(const index_t n, const uint4 xyz, GLOBAL " + pop + "_t* restrict " + pop +
                                  ", const GLOBAL fld_celltype_t* restrict fld_celltype, const GLOBAL fld_" + moment_field(p) + "_t* restrict fld_" + moment_field(p) + ", const GLOBAL fld_u_t* restrict fld_u) {");
        e.line("}");
    } else if (block_ghost_init(p)) {
        const BlockGeometry& b = p.ctx.block;
        const std::array<std::uint32_t, 3> pad = b.pad();
        inplace::emit_head(e, "static inline void " + p.s + "_init_halo(const index_t n, const uint4 xyz, GLOBAL " + pop + "_t* restrict " + pop +
                                  ", const GLOBAL fld_celltype_t* restrict fld_celltype, const GLOBAL fld_" + moment_field(p) + "_t* restrict fld_" + moment_field(p) + ", const GLOBAL fld_u_t* restrict fld_u) {");
        e.indent(1);
        e.line("if (!" + p.s + "_is_wall_like(fld_celltype_ld(fld_celltype, (ulong)n))) return;");
        inplace::emit_nb_prologue(e, p, true);
        for (int j = 1; j < p.q; ++j) {
            const auto& v = p.ctx.lat.c[static_cast<std::size_t>(j)];
            const int i = (j % 2 == 1) ? j + 1 : j - 1;
            std::string ghost;
            const char axis[3] = {'x', 'y', 'z'};
            for (std::size_t a = 0; a < 3; ++a) {
                if (!b.split[a] || v[a] == 0) continue;
                const std::string at = "(int)xyz." + std::string(1, axis[a]) + (v[a] > 0 ? " + 1" : " - 1");
                ghost += std::string(ghost.empty() ? "" : " || ") + at + " < " + std::to_string(pad[a]) + " || " + at + " >= " + std::to_string(pad[a] + b.owned[a]);
            }
            if (ghost.empty()) continue;
            const SlotRef ref = p.tables.store[1][static_cast<std::size_t>(i)];
            if (ref.dir != 0 && ref.dir != i)
                throw Error(ErrorKind::Internal, "init_" + p.s + ": direction " + std::to_string(i) + " stores at the neighbour of direction " + std::to_string(ref.dir));
            const int s1 = ref.slot, s0 = p.tables.store[0][static_cast<std::size_t>(i)].slot;
            const std::uint64_t slot_lo = static_cast<std::uint64_t>(std::min(s0, s1)) * p.np, slot_hi = static_cast<std::uint64_t>(std::max(s0, s1)) * p.np;
            const std::string cell = ref.dir == 0 ? "(ulong)nb" + std::to_string(j) : "(ulong)n";
            const std::string nbj = "(ulong)nb" + std::to_string(j);
            e.line("if (" + p.s + "_is_updated(fld_celltype_ld(fld_celltype, " + nbj + "))) {");
            e.indent(1);
            e.line("float e0[" + std::to_string(p.q) + "];");
            e.line("{");
            e.indent(1);
            moment_lines(e, p, nbj, "rho", "u");
            e.line(p.s + "_feq_from_moments(rho, u, e0);");
            e.indent(-1);
            e.line("}");
            e.line(pop + "_st(" + pop + ", " + cell + " + " + ul(slot_lo) + ", e0[" + std::to_string(i) + "]);");
            e.line(pop + "_st(" + pop + ", " + cell + " + " + ul(slot_hi) + ", e0[" + std::to_string(i) + "]);");
            e.indent(-1);
            e.line("}");
        }
        e.indent(-1);
        e.line("}");
    }
}

KernelInfo emit_init_kernel(Emitter& e, const SetContext& c) { return inplace::emit_init_kernel_text(e, c, "streaming.inplace"); }

}
