#include <optional>
#include <set>
#include <string>
#include <vector>

#include "base/error.hpp"
#include "model/gen_exchange/exchange_plan.hpp"

namespace turbolbm::model {

namespace {

std::string ul(std::uint64_t v) { return std::to_string(v) + "ul"; }
std::string il(std::int64_t v) { return std::to_string(v); }

const char* raw_type(std::uint32_t bytes) {
    switch (bytes) {
        case 1: return "uchar";
        case 2: return "ushort";
        case 4: return "uint";
        default: break;
    }
    throw Error(ErrorKind::InvalidArgument, "exchange kernels: element of " + std::to_string(bytes) + " bytes");
}

std::string join(const std::vector<std::string>& v) {
    std::string s;
    for (std::size_t i = 0; i < v.size(); ++i) s += (i ? ", " : "") + v[i];
    return s;
}

void emit_box_decode(Emitter& e, const Box& b, const std::string& p, const std::string& t) {
    const std::string x = b.ext[0] == 1 ? il(b.lo[0]) : il(b.lo[0]) + " + (int)(" + t + " % " + ul(b.ext[0]) + ")";
    std::string y;
    if (b.ext[1] == 1) y = il(b.lo[1]);
    else if (b.ext[0] == 1) y = il(b.lo[1]) + " + (int)(" + t + " % " + ul(b.ext[1]) + ")";
    else y = il(b.lo[1]) + " + (int)((" + t + " / " + ul(b.ext[0]) + ") % " + ul(b.ext[1]) + ")";
    const std::uint64_t xy = static_cast<std::uint64_t>(b.ext[0]) * b.ext[1];
    const std::string z = b.ext[2] == 1 ? il(b.lo[2]) : il(b.lo[2]) + " + (int)(" + t + " / " + ul(xy) + ")";
    e.line("const int " + p + "x = " + x + ";");
    e.line("const int " + p + "y = " + y + ";");
    e.line("const int " + p + "z = " + z + ";");
}

std::string linear_index(const BlockGeometry& g, const std::string& p) {
    const std::array<std::uint32_t, 3> d = g.padded();
    return "(ulong)" + p + "x + " + ul(d[0]) + " * ((ulong)" + p + "y + " + ul(d[1]) + " * (ulong)" + p + "z)";
}

void emit_head(Emitter& e, const std::string& name, const std::vector<std::string>& args) {
    for (std::size_t i = 0; i < args.size(); ++i) {
        const std::string head = i == 0 ? "KERNEL void " + name + "(" : "";
        e.line(head + args[i] + (i + 1 < args.size() ? "," : ")"));
    }
}

KernelArg msg_arg(bool pack) { return KernelArg{"msg", pack ? ArgType::buffer : ArgType::buffer_const, Elem::u8, {ArgSource::Kind::output, "msg", 0}}; }

void push_msg_args(KernelInfo& k, bool pack) {
    k.args.push_back(msg_arg(pack));
    k.args.push_back(KernelArg{"msg_off", ArgType::u64, Elem::i64, {ArgSource::Kind::output, "msg_off", 0}});
    k.args.push_back(KernelArg{"code", ArgType::u32, Elem::u32, {ArgSource::Kind::output, "code", 0}});
}

KernelInfo kernel_info(const std::string& name) {
    KernelInfo k;
    k.name = name;
    k.instance = "exchange";
    k.role = KernelRole::view;
    k.shape = LaunchShape::linear;
    k.domain = {0, 0, 0};
    return k;
}

const char* msg_arg_text(bool pack) { return pack ? "GLOBAL uchar* restrict msg" : "const GLOBAL uchar* restrict msg"; }

struct List {
    std::vector<int> dirs;
    Box box;
    std::uint64_t first = 0;
    char part = 'A';
    std::uint64_t count() const { return dirs.size() * box.cells(); }
};

struct SetCtx {
    const turbolbm::Lattice& lat;
    std::string s;
    bool one_step = false;
    BlockGeometry g;
    std::uint64_t np = 0;
    std::string raw;
};

std::string wall_at(const SetCtx& c, const std::string& cell) { return c.s + "_is_wall_like(fld_celltype_ld(fld_celltype, " + cell + "))"; }

void emit_store(Emitter& e, const std::string& cond, const std::string& at, bool read_first) {
    if (!read_first) {
        e.line("if (" + cond + ") pdst[" + at + "] = v;");
        return;
    }
    e.line("if (" + cond + ") {");
    e.indent(1);
    e.line("const ulong at = " + at + ";");
    e.line("if (pdst[at] != v) pdst[at] = v;");
    e.indent(-1);
    e.line("}");
}

void emit_list(Emitter& e, const SetCtx& c, const Offset& o, const List& l, bool pack, bool read_first) {
    const std::array<std::uint32_t, 3> pad = c.g.pad();
    const std::string np = ul(c.np);
    e.line("{");
    e.indent(1);
    e.line(l.first == 0 ? "const ulong ue = e;" : "const ulong ue = e - " + ul(l.first) + ";");
    e.line("const ulong j = ue / " + ul(l.box.cells()) + ";");
    e.line("const ulong t = ue % " + ul(l.box.cells()) + ";");
    emit_box_decode(e, l.box, "g", "t");
    std::vector<std::string> cx, cy, cz, di;
    for (const int i : l.dirs) {
        cx.push_back(il(c.lat.c[static_cast<std::size_t>(i)][0]));
        cy.push_back(il(c.lat.c[static_cast<std::size_t>(i)][1]));
        cz.push_back(il(c.lat.c[static_cast<std::size_t>(i)][2]));
        di.push_back(std::to_string(i) + "u");
    }
    const std::string n = std::to_string(l.dirs.size());
    e.line("const int dcx[" + n + "] = {" + join(cx) + "};");
    e.line("const int dcy[" + n + "] = {" + join(cy) + "};");
    e.line("const int dcz[" + n + "] = {" + join(cz) + "};");
    e.line("const uint di[" + n + "] = {" + join(di) + "};");
    e.line("const ulong sa = (ulong)(di[j] + (parity_" + c.s + " & 1u));");
    e.line("const ulong sb = (ulong)(di[j] + 1u - (parity_" + c.s + " & 1u));");
    e.line("int nx = gx - dcx[j];");
    e.line("int ny = gy - dcy[j];");
    e.line("int nz = gz - dcz[j];");
    const char* ax = "xyz";
    std::string valid;
    for (std::size_t a = 0; a < 3; ++a) {
        const std::string v = std::string("n") + ax[a];
        if (!c.g.split[a]) {
            e.line("if (" + v + " < 0) " + v + " += " + il(c.g.owned[a]) + "; else if (" + v + " >= " + il(c.g.owned[a]) + ") " + v + " -= " + il(c.g.owned[a]) + ";");
        } else if (o[a] == 0) {
            valid += (valid.empty() ? "" : " && ") + std::string("(") + v + " >= " + il(pad[a]) + " && " + v + " < " + il(pad[a] + c.g.owned[a]) + ")";
        }
    }
    e.line("const bool ok = " + (valid.empty() ? std::string("true") : valid) + ";");
    const std::string gi = "(" + linear_index(c.g, "g") + ")";
    if (!pack) e.line("const " + c.raw + " v = msg_in[e];");
    if (pack) {
        e.line(c.raw + " v = (" + c.raw + ")0;");
    }
    e.line("const ulong gi = " + gi + ";");
    const bool a_part = l.part == 'A';
    std::string value_slot;
    if (pack && a_part) {
        if (!c.one_step) {
            e.line("if (ok) v = psrc[sb * " + np + " + gi];");
        } else {
            e.line("if (ok) {");
            e.indent(1);
            e.line("const ulong ni = (ulong)nx + " + ul(c.g.padded()[0]) + " * ((ulong)ny + " + ul(c.g.padded()[1]) + " * (ulong)nz);");
            e.line("if (!" + wall_at(c, "ni") + ") v = psrc[(" + wall_at(c, "gi") + " ? sa : sb) * " + np + " + gi];");
            e.indent(-1);
            e.line("}");
        }
        e.line("msg_out[e] = v;");
    } else if (pack) {
        if (!c.one_step) e.line("if (ok) v = psrc[sa * " + np + " + gi];");
        else e.line("if (ok && !" + wall_at(c, "gi") + ") v = psrc[sa * " + np + " + gi];");
        e.line("msg_out[e] = v;");
    } else if (a_part) {
        if (!c.one_step) {
            emit_store(e, "ok", "sb * " + np + " + gi", read_first);
        } else {
            e.line("if (ok) {");
            e.indent(1);
            e.line("const ulong ni = (ulong)nx + " + ul(c.g.padded()[0]) + " * ((ulong)ny + " + ul(c.g.padded()[1]) + " * (ulong)nz);");
            emit_store(e, "!" + wall_at(c, "ni"), "(" + wall_at(c, "gi") + " ? sa : sb) * " + np + " + gi", read_first);
            e.indent(-1);
            e.line("}");
        }
    } else {
        if (!c.one_step) emit_store(e, "ok", "sa * " + np + " + gi", read_first);
        else emit_store(e, "ok && !" + wall_at(c, "gi"), "sa * " + np + " + gi", read_first);
    }
    e.indent(-1);
    e.line("}");
}

SetCtx set_ctx(const ProgramPlan& plan, const std::string& s) {
    const SetPlan& sp = plan.sets.at(s);
    const BlockGeometry& g = plan.config.block;
    return SetCtx{*sp.lat, s, plan.config.wall == WallMode::one_step, g, g.cells_padded(), raw_type(elem_bytes(sp.storage))};
}

bool emit_set_case(Emitter& e, const SetCtx& c, const Offset& o, bool pack, const std::string& pre, bool read_first) {
    const Offset mo{-o[0], -o[1], -o[2]};
    const Box r = receive_box(c.g, o, 1), l = send_box(c.g, o, 1);
    List la, lb;
    if (pack) {
        la = List{plus_pairs(c.lat, o), r, 0, 'A'};
        lb = List{plus_pairs(c.lat, mo), l, 0, 'B'};
    } else {
        la = List{plus_pairs(c.lat, mo), l, 0, 'A'};
        lb = List{plus_pairs(c.lat, o), r, 0, 'B'};
    }
    lb.first = la.count();
    const std::uint64_t total = la.count() + lb.count();
    if (total == 0) return false;
    e.line("case " + std::to_string(exchange_offset_code(o)) + ": {");
    e.indent(1);
    if (!pre.empty()) e.line(pre);
    e.line("if (e >= " + ul(total) + ") return;");
    if (la.count() > 0 && lb.count() > 0) {
        e.line("if (e < " + ul(la.count()) + ") {");
        e.indent(1);
        emit_list(e, c, o, la, pack, read_first);
        e.indent(-1);
        e.line("} else {");
        e.indent(1);
        emit_list(e, c, o, lb, pack, read_first);
        e.indent(-1);
        e.line("}");
    } else {
        emit_list(e, c, o, la.count() > 0 ? la : lb, pack, read_first);
    }
    e.line("break;");
    e.indent(-1);
    e.line("}");
    return true;
}

void emit_cast_prologue(Emitter& e, const std::string& raw, const std::string& buf, bool pack) {
    e.line("{");
    e.indent(1);
    e.line("const ulong e = (ulong)get_global_id(0);");
    if (pack) {
        e.line("GLOBAL " + raw + "* msg_out = (GLOBAL " + raw + "*)(msg + msg_off);");
        e.line("const GLOBAL " + raw + "* psrc = (const GLOBAL " + raw + "*)" + buf + ";");
    } else {
        e.line("const GLOBAL " + raw + "* msg_in = (const GLOBAL " + raw + "*)(msg + msg_off);");
        e.line("GLOBAL " + raw + "* pdst = (GLOBAL " + raw + "*)" + buf + ";");
    }
}

KernelInfo emit_set_kernel(Emitter& e, const ProgramPlan& plan, const std::string& s, bool pack) {
    const SetPlan& sp = plan.sets.at(s);
    const BlockGeometry& g = plan.config.block;
    const SetCtx c = set_ctx(plan, s);
    const std::string name = std::string(pack ? "xpack_" : "xunpack_") + s;
    const std::string pop = "pop_" + s, parity = "parity_" + s;
    e.section("framework", "exchange");
    emit_head(e, name,
              {msg_arg_text(pack), "const ulong msg_off", "const uint code", std::string(pack ? "const " : "") + "GLOBAL pop_" + s + "_t* restrict " + pop,
               "const GLOBAL fld_celltype_t* restrict fld_celltype", "const uint " + parity});
    emit_cast_prologue(e, c.raw, pop, pack);
    e.line("switch (code) {");
    for (const Offset& o : block_offsets(g)) (void)emit_set_case(e, c, o, pack, "", false);
    e.line("default: return;");
    e.line("}");
    e.indent(-1);
    e.line("}");

    KernelInfo k = kernel_info(name);
    push_msg_args(k, pack);
    k.args.push_back(KernelArg{pop, pack ? ArgType::buffer_const : ArgType::buffer, sp.storage, {ArgSource::Kind::population, s, 0}});
    k.args.push_back(KernelArg{"fld_celltype", ArgType::buffer_const, plan.registry.celltypes.elem(), {ArgSource::Kind::field, "celltype", 0}});
    k.args.push_back(KernelArg{parity, ArgType::u32, Elem::u32, {ArgSource::Kind::parity, s, 0}});
    return k;
}

bool emit_field_case(Emitter& e, const BlockGeometry& g, const FieldSpec& f, const Offset& o, bool pack, const std::string& pre, bool read_first) {
    if (!shape_includes(f.halo_shape, o)) return false;
    const Box box = pack ? send_box(g, o, f.halo_width) : receive_box(g, o, f.halo_width);
    const std::uint64_t total = static_cast<std::uint64_t>(f.components) * box.cells();
    if (total == 0) return false;
    const std::string np = ul(g.cells_padded());
    e.line("case " + std::to_string(exchange_offset_code(o)) + ": {");
    e.indent(1);
    if (!pre.empty()) e.line(pre);
    e.line("if (e >= " + ul(total) + ") return;");
    e.line("const ulong c = e / " + ul(box.cells()) + ";");
    e.line("const ulong t = e % " + ul(box.cells()) + ";");
    emit_box_decode(e, box, "g", "t");
    e.line("const ulong at = c * " + np + " + " + linear_index(g, "g") + ";");
    if (pack) e.line("msg_out[e] = psrc[at];");
    else e.line(read_first ? "if (pdst[at] != msg_in[e]) pdst[at] = msg_in[e];" : "pdst[at] = msg_in[e];");
    e.line("break;");
    e.indent(-1);
    e.line("}");
    return true;
}

KernelInfo emit_field_kernel(Emitter& e, const ProgramPlan& plan, const FieldSpec& f, bool pack) {
    const BlockGeometry& g = plan.config.block;
    const std::string raw = raw_type(elem_bytes(f.elem));
    const std::string name = std::string(pack ? "xpack_" : "xunpack_") + f.name;
    const std::string buf = "fld_" + f.name;
    e.section("framework", "exchange");
    emit_head(e, name, {msg_arg_text(pack), "const ulong msg_off", "const uint code", std::string(pack ? "const " : "") + "GLOBAL " + buf + "_t* restrict " + buf});
    emit_cast_prologue(e, raw, buf, pack);
    e.line("switch (code) {");
    for (const Offset& o : block_offsets(g)) (void)emit_field_case(e, g, f, o, pack, "", false);
    e.line("default: return;");
    e.line("}");
    e.indent(-1);
    e.line("}");

    KernelInfo k = kernel_info(name);
    push_msg_args(k, pack);
    const Elem elem = f.name == "celltype" ? plan.registry.celltypes.elem() : f.elem;
    k.args.push_back(KernelArg{buf, pack ? ArgType::buffer_const : ArgType::buffer, elem, {ArgSource::Kind::field, f.name, 0}});
    return k;
}

KernelInfo emit_sum_field_kernel(Emitter& e, const ProgramPlan& plan, const FieldSpec& f, bool pack) {
    const BlockGeometry& g = plan.config.block;
    if (f.elem != Elem::f32) throw Error(ErrorKind::Configuration, "DEV-5: the sum halo of field '" + f.name + "' needs the element f32");
    const std::string name = std::string(pack ? "xpack_" : "xunpack_") + f.name;
    const std::string buf = "fld_" + f.name;
    e.section("framework", "exchange");
    emit_head(e, name, {msg_arg_text(pack), "const ulong msg_off", "const uint code", "GLOBAL " + buf + "_t* restrict " + buf});
    e.line("{");
    e.indent(1);
    e.line("const ulong e = (ulong)get_global_id(0);");
    e.line(pack ? "GLOBAL float* msg_out = (GLOBAL float*)(msg + msg_off);" : "const GLOBAL float* msg_in = (const GLOBAL float*)(msg + msg_off);");
    e.line("GLOBAL float* pf = (GLOBAL float*)" + buf + ";");
    e.line("switch (code) {");
    const std::string np = ul(g.cells_padded());
    for (const Offset& o : block_offsets(g)) {
        if (!shape_includes(f.halo_shape, o)) continue;
        const Box box = pack ? receive_box(g, o, f.halo_width) : send_box(g, o, f.halo_width);
        const std::uint64_t total = static_cast<std::uint64_t>(f.components) * box.cells();
        if (total == 0) continue;
        e.line("case " + std::to_string(exchange_offset_code(o)) + ": {");
        e.indent(1);
        e.line("if (e >= " + ul(total) + ") return;");
        e.line("const ulong c = e / " + ul(box.cells()) + ";");
        e.line("const ulong t = e % " + ul(box.cells()) + ";");
        emit_box_decode(e, box, "g", "t");
        e.line("const ulong at = c * " + np + " + " + linear_index(g, "g") + ";");
        if (pack) {
            e.line("msg_out[e] = pf[at];");
            e.line("pf[at] = 0.0f;");
        } else {
            e.line("pf[at] = pf[at] + msg_in[e];");
        }
        e.line("break;");
        e.indent(-1);
        e.line("}");
    }
    e.line("default: return;");
    e.line("}");
    e.indent(-1);
    e.line("}");

    KernelInfo k = kernel_info(name);
    push_msg_args(k, pack);
    k.args.push_back(KernelArg{buf, ArgType::buffer, f.elem, {ArgSource::Kind::field, f.name, 0}});
    return k;
}

struct MergedKind {
    const FieldSpec* f = nullptr;
    bool is_set = false;
};

KernelArg output_arg(const std::string& name, ArgType t, Elem el) { return KernelArg{name, t, el, {ArgSource::Kind::output, name, 0}}; }

KernelInfo emit_merged_kernel(Emitter& e, const ProgramPlan& plan, const std::vector<MergedKind>& kinds, bool pack) {
    const BlockGeometry& g = plan.config.block;
    const std::vector<Offset> offs = block_offsets(g);
    const std::string name = pack ? "xgpack" : "xgunpack";
    KernelInfo k = kernel_info(name);
    std::vector<std::string> head, parity_text;
    std::vector<KernelArg> parity_args;
    if (pack) {
        head.push_back("GLOBAL uchar* restrict msg");
        k.args.push_back(output_arg("msg", ArgType::buffer, Elem::u8));
    }
    head.push_back("const GLOBAL ulong* restrict xtab");
    head.push_back("const uint row_lo");
    head.push_back("const uint row_hi");
    k.args.push_back(output_arg("xtab", ArgType::buffer_const, Elem::u8));
    k.args.push_back(output_arg("row_lo", ArgType::u32, Elem::u32));
    k.args.push_back(output_arg("row_hi", ArgType::u32, Elem::u32));
    if (!pack)
        for (const Offset& o : offs) {
            const std::string n = "msg_" + std::to_string(exchange_offset_code(o));
            head.push_back("const GLOBAL uchar* " + n);
            k.args.push_back(output_arg(n, ArgType::buffer_const, Elem::u8));
        }
    std::set<std::string> seen;
    const ArgType buffer_type = pack ? ArgType::buffer_const : ArgType::buffer;
    const auto add_celltype = [&] {
        if (!seen.insert("fld_celltype").second) return;
        head.push_back(pack ? "const GLOBAL fld_celltype_t* restrict fld_celltype" : "GLOBAL fld_celltype_t* fld_celltype");
        k.args.push_back(KernelArg{"fld_celltype", buffer_type, plan.registry.celltypes.elem(), {ArgSource::Kind::field, "celltype", 0}});
    };
    for (const MergedKind& kd : kinds) {
        if (kd.is_set) {
            const std::string& s = kd.f->name;
            const std::string pop = "pop_" + s;
            if (seen.insert(pop).second) {
                head.push_back(std::string(pack ? "const " : "") + "GLOBAL " + pop + "_t* restrict " + pop);
                k.args.push_back(KernelArg{pop, buffer_type, plan.sets.at(s).storage, {ArgSource::Kind::population, s, 0}});
            }
            add_celltype();
            parity_text.push_back("const uint parity_" + s);
            parity_args.push_back(KernelArg{"parity_" + s, ArgType::u32, Elem::u32, {ArgSource::Kind::parity, s, 0}});
        } else if (kd.f->name == "celltype") {
            add_celltype();
        } else {
            const std::string buf = "fld_" + kd.f->name;
            if (seen.insert(buf).second) {
                head.push_back(std::string(pack ? "const " : "") + "GLOBAL " + buf + "_t* restrict " + buf);
                k.args.push_back(KernelArg{buf, buffer_type, kd.f->elem, {ArgSource::Kind::field, kd.f->name, 0}});
            }
        }
    }
    for (std::size_t i = 0; i < parity_text.size(); ++i) {
        head.push_back(parity_text[i]);
        k.args.push_back(parity_args[i]);
    }

    e.section("framework", "exchange");
    emit_head(e, name, head);
    e.line("{");
    e.indent(1);
    e.line("const ulong gid = (ulong)get_global_id(0);");
    e.line("const ulong g0 = gid - (ulong)get_local_id(0);");
    e.line("uint lo = row_lo;");
    e.line("uint hi = row_hi;");
    e.line("while (hi - lo > 1u) {");
    e.indent(1);
    e.line("const uint mid = (lo + hi) >> 1;");
    e.line("if (xtab[4u * mid] <= g0) lo = mid; else hi = mid;");
    e.indent(-1);
    e.line("}");
    e.line("const ulong e = gid - xtab[4u * lo];");
    e.line("const ulong msg_off = xtab[4u * lo + 1u];");
    e.line("const uint code = (uint)xtab[4u * lo + 3u];");
    e.line("switch ((uint)xtab[4u * lo + 2u]) {");
    for (std::size_t ki = 0; ki < kinds.size(); ++ki) {
        const MergedKind& kd = kinds[ki];
        e.line("case " + std::to_string(ki) + ": {");
        e.indent(1);
        std::string raw, src;
        std::optional<SetCtx> sc;
        if (kd.is_set) {
            sc.emplace(set_ctx(plan, kd.f->name));
            raw = sc->raw;
            src = "pop_" + kd.f->name;
        } else {
            raw = raw_type(elem_bytes(kd.f->elem));
            src = "fld_" + kd.f->name;
        }
        if (pack) e.line("const GLOBAL " + raw + "* psrc = (const GLOBAL " + raw + "*)" + src + ";");
        else e.line("GLOBAL " + raw + "* pdst = (GLOBAL " + raw + "*)" + src + ";");
        e.line("switch (code) {");
        for (const Offset& o : offs) {
            const std::string code = std::to_string(exchange_offset_code(o));
            const std::string pre = pack ? "GLOBAL " + raw + "* msg_out = (GLOBAL " + raw + "*)(msg + msg_off);"
                                         : "const GLOBAL " + raw + "* msg_in = (const GLOBAL " + raw + "*)(msg_" + code + " + msg_off);";
            if (kd.is_set) (void)emit_set_case(e, *sc, o, pack, pre, !pack);
            else (void)emit_field_case(e, g, *kd.f, o, pack, pre, !pack);
        }
        e.line("default: return;");
        e.line("}");
        e.line("return;");
        e.indent(-1);
        e.line("}");
    }
    e.line("default: return;");
    e.line("}");
    e.indent(-1);
    e.line("}");
    return k;
}

std::vector<MergedKind> plan_kinds(const ProgramPlan& plan) {
    std::vector<MergedKind> kinds;
    for (const FieldSpec& f : plan.registry.fields.fields()) {
        if (f.halo != HaloMode::ddf || f.kind != FieldKind::ddf) continue;
        const auto it = plan.sets.find(f.name);
        if (it != plan.sets.end() && it->second.generator == "streaming.two_array")
            throw Error(ErrorKind::Configuration, "DEV-5: population set '" + f.name + "' uses streaming.two_array, which has no exchange on a block with a split axis");
        if (it == plan.sets.end() || it->second.generator != "streaming.inplace") continue;
        kinds.push_back(MergedKind{&f, true});
    }
    for (const FieldSpec& f : plan.registry.fields.fields()) {
        if (f.halo != HaloMode::read) continue;
        check_read_width(plan.config.block, f);
        kinds.push_back(MergedKind{&f, false});
    }
    return kinds;
}

}

void emit_exchange_kernels(Emitter& e, const ProgramPlan& plan, std::vector<KernelInfo>& infos) {
    if (!block_has_split(plan.config.block)) return;
    for (const MergedKind& kd : plan_kinds(plan)) {
        infos.push_back(kd.is_set ? emit_set_kernel(e, plan, kd.f->name, true) : emit_field_kernel(e, plan, *kd.f, true));
        infos.push_back(kd.is_set ? emit_set_kernel(e, plan, kd.f->name, false) : emit_field_kernel(e, plan, *kd.f, false));
    }
    for (const FieldSpec& f : plan.registry.fields.fields()) {
        if (f.halo != HaloMode::sum) continue;
        check_read_width(plan.config.block, f);
        infos.push_back(emit_sum_field_kernel(e, plan, f, true));
        infos.push_back(emit_sum_field_kernel(e, plan, f, false));
    }
}

void emit_merged_exchange_kernels(Emitter& e, const ProgramPlan& plan, std::vector<KernelInfo>& infos) {
    if (!block_has_split(plan.config.block)) return;
    const std::vector<MergedKind> kinds = plan_kinds(plan);
    if (kinds.empty()) return;
    infos.push_back(emit_merged_kernel(e, plan, kinds, true));
    infos.push_back(emit_merged_kernel(e, plan, kinds, false));
}

}
