#include <string>

#include "base/error.hpp"
#include "model/gen_streaming/emit_common.hpp"
#include "model/gen_streaming/inplace.hpp"
#include "model/gen_streaming/lattice_pairs.hpp"

namespace turbolbm::model {

KernelInfo emit_tag_kernel(Emitter& e, std::span<const SetContext* const> sets) {
    if (sets.empty()) throw Error(ErrorKind::InvalidArgument, "emit_tag_kernel: no population set");
    for (const SetContext* ctx : sets) {
        check_pairing(ctx->lat);
        check_block(ctx->lat, ctx->block);
    }
    const SetContext& first = *sets.front();
    e.section("streaming.inplace", "streaming.inplace");
    e.line("KERNEL void tag_wall_adjacent(GLOBAL fld_celltype_t* restrict fld_celltype) {");
    e.indent(1);
    first.index.emit_cell(e);
    e.line("const celltype_t c = fld_celltype_ld(fld_celltype, (ulong)n);");
    std::string any;
    const bool phase = first.ct.find("phase") != nullptr;
    for (const SetContext* ctx : sets) {
        const std::string& s = ctx->set.name;
        std::string tests;
        for (int k = 1; k < ctx->lat.q; ++k) {
            const auto& d = ctx->lat.c[static_cast<std::size_t>(k)];
            tests += std::string(k == 1 ? "" : " || ") + s + "_is_wall_like(fld_celltype_ld(fld_celltype, (ulong)" + ctx->index.neighbour(d[0], d[1], d[2]) + "))";
        }
        e.line("const bool t_" + s + " = " + (phase ? "!" + s + "_is_wall_like(c)" : s + "_is_updated(c)") + " && (" + tests + ");");
        any += (any.empty() ? "" : " || ") + std::string("t_") + s;
    }
    e.line("fld_celltype_st(fld_celltype, (ulong)n, (celltype_t)((" + any + ") ? (c | CT_MASK_wall_adjacent) : (c & ~CT_MASK_wall_adjacent)));");
    e.indent(-1);
    e.line("}");

    KernelInfo info;
    info.name = "tag_wall_adjacent";
    info.domain = first.block.owned;
    info.args.push_back(KernelArg{"fld_celltype", ArgType::buffer, first.ct.elem(), {ArgSource::Kind::field, "celltype", 0}});
    return info;
}

}
