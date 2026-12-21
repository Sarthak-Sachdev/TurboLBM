#include "model/gen_streaming/two_array.hpp"

#include <string>

#include "model/gen_streaming/emit_common.hpp"
#include "model/gen_streaming/lattice_pairs.hpp"

namespace turbolbm::model {

namespace twoarray {
void emit_load_in(Emitter&, const inplace::SetPlan&);
void emit_load_out(Emitter&, const inplace::SetPlan&);
void emit_store(Emitter&, const inplace::SetPlan&);
void emit_store_out(Emitter&, const inplace::SetPlan&);
void emit_write_in(Emitter&, const inplace::SetPlan&);
void emit_refile(Emitter&, const inplace::SetPlan&);
}

namespace {

class TwoArrayStreaming final : public StreamingGenerator {
public:
    std::string_view name() const override { return "streaming.two_array"; }

    std::vector<KernelArg> buffer_args(const SetContext& c) const override {
        return {KernelArg{"pop_" + c.set.name, ArgType::buffer, c.storage, {ArgSource::Kind::population, c.set.name, 0}}};
    }

    void emit_functions(Emitter& e, const SetContext& c) const override {
        const inplace::SetPlan p(c);
        e.section("streaming.two_array", "streaming.two_array");
        e.line("#define TURBOLBM_PLUS_END_TO_WALL 0u");
        e.line("#define TURBOLBM_PLUS_END_FROM_WALL 1u");
        e.line("#define TURBOLBM_MINUS_END_TO_WALL 2u");
        e.line("#define TURBOLBM_MINUS_END_FROM_WALL 3u");
        twoarray::emit_load_in(e, p);
        twoarray::emit_load_out(e, p);
        twoarray::emit_store(e, p);
        twoarray::emit_store_out(e, p);
        twoarray::emit_write_in(e, p);
        twoarray::emit_refile(e, p);
    }

    void emit_load(Emitter& e, const SetContext& c) const override {
        check_pairing(c.lat);
        check_block(c.lat, c.block);
        const std::string& s = c.set.name;
        e.line(s + "_load_in(n, xyz, parity_" + s + ", pop_" + s + ", fld_celltype, " + s + ".pop);");
    }

    void emit_store(Emitter& e, const SetContext& c) const override {
        check_pairing(c.lat);
        check_block(c.lat, c.block);
        const std::string& s = c.set.name;
        e.line(s + "_store(n, xyz, parity_" + s + ", celltype, pop_" + s + ", fld_celltype, " + s + ".pop);");
    }

    std::vector<PassDecl> passes(const SetContext&) const override { return {}; }
};

}

const StreamingGenerator& two_array_streaming() {
    static const TwoArrayStreaming gen;
    return gen;
}

}
