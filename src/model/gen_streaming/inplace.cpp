#include "model/gen_streaming/inplace.hpp"

#include <string>

#include "model/gen_streaming/emit_common.hpp"
#include "model/gen_streaming/lattice_pairs.hpp"

namespace turbolbm::model {

namespace {

class InplaceStreaming final : public StreamingGenerator {
public:
    std::string_view name() const override { return "streaming.inplace"; }

    std::vector<KernelArg> buffer_args(const SetContext& c) const override {
        return {KernelArg{"pop_" + c.set.name, ArgType::buffer, c.storage, {ArgSource::Kind::population, c.set.name, 0}}};
    }

    void emit_functions(Emitter& e, const SetContext& c) const override {
        const inplace::SetPlan p(c);
        e.section("streaming.inplace", "streaming.inplace");
        e.line("#define TURBOLBM_PLUS_END_TO_WALL 0u");
        e.line("#define TURBOLBM_PLUS_END_FROM_WALL 1u");
        e.line("#define TURBOLBM_MINUS_END_TO_WALL 2u");
        e.line("#define TURBOLBM_MINUS_END_FROM_WALL 3u");
        inplace::emit_load_in_function(e, p);
        inplace::emit_load_out_function(e, p);
        inplace::emit_store_function(e, p);
        inplace::emit_store_out_function(e, p);
        inplace::emit_write_in_function(e, p);
        inplace::emit_refile_function(e, p);
    }

    void emit_load(Emitter& e, const SetContext& c) const override {
        check_pairing(c.lat);
        check_block(c.lat, c.block);
        e.line(c.set.name + "_load_in(n, xyz, parity_" + c.set.name + ", pop_" + c.set.name + ", " + c.set.name + ".pop);");
    }

    void emit_store(Emitter& e, const SetContext& c) const override {
        check_pairing(c.lat);
        check_block(c.lat, c.block);
        const std::string& s = c.set.name;
        e.line(s + "_store(n, xyz, parity_" + s + ", celltype, pop_" + s + ", fld_celltype, " + s + ".pop);");
    }

    std::vector<PassDecl> passes(const SetContext&) const override {
        PassDecl d;
        d.name = "wall_adjacent_tag";
        d.domain = "cells";
        Access r;
        r.kind = Access::Kind::celltype;
        r.text = "celltype";
        Access w;
        w.kind = Access::Kind::celltype;
        w.part = "wall_adjacent";
        w.text = "celltype:wall_adjacent";
        d.reads.push_back(r);
        d.writes.push_back(w);
        return {d};
    }
};

}

const StreamingGenerator& inplace_streaming() {
    static const InplaceStreaming gen;
    return gen;
}

}
