#include "model/gen_streaming/service_kernels.hpp"

#include <array>
#include <string>

#include "model/assembler/launch.hpp"
#include "model/gen_streaming/calls.hpp"

namespace turbolbm::model {

KernelInfo emit_view_kernel(Emitter& e, const SetContext& c, std::string_view generator, Primitive primitive, const std::string& name) {
    const std::string& s = c.set.name;
    const std::string q = std::to_string(c.lat.q);
    const std::string pop = "pop_" + s;
    const std::string out = "out_" + s;
    const std::string parity = "parity_" + s;
    CallArgs a;
    a.parity = parity;
    const std::string call = primitive_call(generator, c, primitive, a);
    e.section("framework", "views");
    e.line("KERNEL void " + name + s + "(GLOBAL float* restrict " + out + ", const GLOBAL " + pop + "_t* restrict " + pop +
           ", const GLOBAL fld_celltype_t* restrict fld_celltype, const uint " + parity + ")");
    e.line("{");
    e.indent(1);
    c.index.emit_cell(e);
    e.line("const celltype_t c = fld_celltype_ld(fld_celltype, (ulong)n);");
    e.line("float pop[" + q + "];");
    e.line("for (int k = 0; k < " + q + "; k++) pop[k] = 0.0f;");
    e.line("if (" + s + "_is_updated(c)) " + call);
    e.line("for (int k = 0; k < " + q + "; k++) " + out + "[(ulong)k * N_PAD + (ulong)n] = pop[k];");
    e.indent(-1);
    e.line("}");

    KernelInfo info;
    info.name = name + s;
    info.domain = c.block.owned;
    info.args.push_back(KernelArg{out, ArgType::buffer, Elem::f32, {ArgSource::Kind::output, out, 0}});
    info.args.push_back(KernelArg{pop, ArgType::buffer_const, c.storage, {ArgSource::Kind::population, s, 0}});
    info.args.push_back(KernelArg{"fld_celltype", ArgType::buffer_const, c.ct.elem(), {ArgSource::Kind::field, "celltype", 0}});
    info.args.push_back(KernelArg{parity, ArgType::u32, Elem::u32, {ArgSource::Kind::parity, s, 0}});
    return info;
}

KernelInfo emit_view_outgoing_kernel(Emitter& e, const SetContext& c, std::string_view generator) {
    KernelInfo info = emit_view_kernel(e, c, generator, Primitive::load_out, "view_outgoing_");
    info.role = KernelRole::view;
    info.instance = "view";
    return info;
}

KernelInfo emit_write_incoming_kernel(Emitter& e, const SetContext& c, std::string_view generator) {
    const std::string& s = c.set.name;
    const std::string q = std::to_string(c.lat.q);
    const std::string pop = "pop_" + s;
    const std::string out = "out_" + s;
    const std::string parity = "parity_" + s;
    CallArgs a;
    a.parity = parity;
    a.value = out + "[(ulong)k * N_PAD + (ulong)n]";
    const std::string call = primitive_call(generator, c, Primitive::write_in, a);
    e.section("framework", "views");
    e.line("KERNEL void write_incoming_" + s + "(const GLOBAL float* restrict " + out + ", GLOBAL " + pop + "_t* restrict " + pop +
           ", const GLOBAL fld_celltype_t* restrict fld_celltype, const uint " + parity + ")");
    e.line("{");
    e.indent(1);
    c.index.emit_cell(e);
    e.line("const celltype_t c = fld_celltype_ld(fld_celltype, (ulong)n);");
    e.line("if (!" + s + "_is_updated(c)) return;");
    e.line("for (uint k = 0u; k < " + q + "u; k++) " + call);
    e.indent(-1);
    e.line("}");

    KernelInfo info;
    info.name = "write_incoming_" + s;
    info.domain = c.block.owned;
    info.role = KernelRole::view;
    info.instance = "view";
    info.args.push_back(KernelArg{out, ArgType::buffer_const, Elem::f32, {ArgSource::Kind::output, out, 0}});
    info.args.push_back(KernelArg{pop, ArgType::buffer, c.storage, {ArgSource::Kind::population, s, 0}});
    info.args.push_back(KernelArg{"fld_celltype", ArgType::buffer_const, c.ct.elem(), {ArgSource::Kind::field, "celltype", 0}});
    info.args.push_back(KernelArg{parity, ArgType::u32, Elem::u32, {ArgSource::Kind::parity, s, 0}});
    return info;
}

KernelInfo emit_refile_kernel(Emitter& e, const SetContext& c, std::string_view generator) {
    const std::string& s = c.set.name;
    const std::string pop = "pop_" + s;
    const std::string parity = "parity_" + s;
    const auto wall_like = [&](const std::string& buf, const std::string& cell) { return s + "_is_wall_like(fld_celltype_ld(" + buf + ", (ulong)" + cell + "))"; };
    const bool blocks = c.block.split[0] || c.block.split[1] || c.block.split[2];
    const std::array<std::uint32_t, 3> padded = c.block.padded(), pad = c.block.pad();
    const char axis[3] = {'x', 'y', 'z'};
    e.section("framework", "geometry");
    e.line("KERNEL void refile_" + s + "(GLOBAL " + pop + "_t* restrict " + pop + ", const GLOBAL fld_celltype_t* restrict fld_celltype, const GLOBAL fld_celltype_t* restrict celltype_next, const uint " +
           parity + (blocks ? ", const uint owned_only)" : ")"));
    e.line("{");
    e.indent(1);
    if (blocks) {
        BlockGeometry whole;
        whole.owned = padded;
        const LaunchShape shape = c.index.shape();
        make_index_emitter(whole, shape)->emit_cell(e);
        std::string ghost;
        for (std::size_t a = 0; a < 3; ++a)
            if (c.block.split[a])
                ghost += std::string(ghost.empty() ? "" : " || ") + "xyz." + axis[a] + " < " + std::to_string(pad[a]) + "u || xyz." + axis[a] + " >= " + std::to_string(pad[a] + c.block.owned[a]) + "u";
        e.line("if (owned_only != 0u && (" + ghost + ")) return;");
    } else {
        c.index.emit_cell(e);
    }
    e.line("const bool w0 = " + wall_like("fld_celltype", "n") + ";");
    e.line("const bool w1 = " + wall_like("celltype_next", "n") + ";");
    for (int k = 1; k < c.lat.q; k += 2) {
        const auto& v = c.lat.c[static_cast<std::size_t>(k)];
        CallArgs a;
        a.k = std::to_string(k) + "u";
        a.parity = "1u - " + parity;
        a.change = "(w1 ? TURBOLBM_PLUS_END_TO_WALL : TURBOLBM_PLUS_END_FROM_WALL)";
        const std::string plus = primitive_call(generator, c, Primitive::refile, a);
        a.change = "(v1 ? TURBOLBM_MINUS_END_TO_WALL : TURBOLBM_MINUS_END_FROM_WALL)";
        const std::string minus = primitive_call(generator, c, Primitive::refile, a);
        std::string inside;
        for (std::size_t ax = 0; ax < 3; ++ax) {
            if (!blocks || !c.block.split[ax] || v[ax] == 0) continue;
            inside += std::string(inside.empty() ? "" : " && ") + (v[ax] > 0 ? std::string("xyz.") + axis[ax] + " >= 1u" : std::string("xyz.") + axis[ax] + " < " + std::to_string(padded[ax] - 1) + "u");
        }
        e.line(inside.empty() ? "{" : "if (" + inside + ") {");
        e.indent(1);
        e.line("const index_t um = " + c.index.neighbour(-v[0], -v[1], -v[2]) + ";");
        e.line("const bool v0 = " + wall_like("fld_celltype", "um") + ";");
        e.line("const bool v1 = " + wall_like("celltype_next", "um") + ";");
        e.line("if (w0 != w1 && !v0 && !v1) " + plus);
        e.line("else if (v0 != v1 && !w0 && !w1) " + minus);
        e.indent(-1);
        e.line("}");
    }
    e.indent(-1);
    e.line("}");

    KernelInfo info;
    info.name = "refile_" + s;
    info.domain = blocks ? padded : c.block.owned;
    info.role = KernelRole::view;
    info.instance = "view";
    info.args.push_back(KernelArg{pop, ArgType::buffer, c.storage, {ArgSource::Kind::population, s, 0}});
    info.args.push_back(KernelArg{"fld_celltype", ArgType::buffer_const, c.ct.elem(), {ArgSource::Kind::field, "celltype", 0}});
    info.args.push_back(KernelArg{"celltype_next", ArgType::buffer_const, c.ct.elem(), {ArgSource::Kind::output, "celltype_next", 0}});
    info.args.push_back(KernelArg{parity, ArgType::u32, Elem::u32, {ArgSource::Kind::parity, s, 0}});
    if (blocks) info.args.push_back(KernelArg{"owned_only", ArgType::u32, Elem::u32, {ArgSource::Kind::output, "owned_only", 0}});
    return info;
}

KernelInfo emit_activate_kernel(Emitter& e, const SetContext& c, std::string_view generator) {
    const std::string& s = c.set.name;
    const std::string q = std::to_string(c.lat.q);
    const std::string pop = "pop_" + s;
    const std::string cell = "act_cell_" + s, val = "act_val_" + s, count = "act_count_" + s;
    const std::string parity = "parity_" + s;
    const std::string p0 = c.index.literal(c.block.padded()[0]), p1 = c.index.literal(c.block.padded()[1]);
    const std::string p01 = c.index.literal(static_cast<std::uint64_t>(c.block.padded()[0]) * c.block.padded()[1]);
    CallArgs a;
    a.parity = "1u - " + parity;
    const std::string call = primitive_call(generator, c, Primitive::store_out, a);
    e.section("framework", "geometry");
    e.line("KERNEL void activate_" + s + "(const GLOBAL index_t* restrict " + cell + ", const GLOBAL float* restrict " + val + ", const uint " + count + ", GLOBAL " + pop +
           "_t* restrict " + pop + ", const GLOBAL fld_celltype_t* restrict fld_celltype, const uint " + parity + ")");
    e.line("{");
    e.indent(1);
    e.line("if (get_global_id(0) >= (size_t)" + count + ") return;");
    e.line("const uint i = (uint)get_global_id(0);");
    e.line("const index_t n = " + cell + "[i];");
    e.line("const uint4 xyz = (uint4)((uint)(n % " + p0 + "), (uint)((n / " + p0 + ") % " + p1 + "), (uint)(n / " + p01 + "), 0u);");
    e.line("float pop[" + q + "];");
    e.line("for (int k = 0; k < " + q + "; k++) pop[k] = " + val + "[(ulong)i * " + q + "ul + (ulong)k];");
    e.line(call);
    e.indent(-1);
    e.line("}");

    KernelInfo info;
    info.name = "activate_" + s;
    info.domain = c.block.owned;
    info.role = KernelRole::view;
    info.instance = "view";
    info.args.push_back(KernelArg{cell, ArgType::buffer_const, c.block.index64() ? Elem::i64 : Elem::u32, {ArgSource::Kind::output, cell, 0}});
    info.args.push_back(KernelArg{val, ArgType::buffer_const, Elem::f32, {ArgSource::Kind::output, val, 0}});
    info.args.push_back(KernelArg{count, ArgType::u32, Elem::u32, {ArgSource::Kind::output, count, 0}});
    info.args.push_back(KernelArg{pop, ArgType::buffer, c.storage, {ArgSource::Kind::population, s, 0}});
    info.args.push_back(KernelArg{"fld_celltype", ArgType::buffer_const, c.ct.elem(), {ArgSource::Kind::field, "celltype", 0}});
    info.args.push_back(KernelArg{parity, ArgType::u32, Elem::u32, {ArgSource::Kind::parity, s, 0}});
    return info;
}

}
