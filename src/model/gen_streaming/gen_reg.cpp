#include <array>
#include <memory>
#include <string>
#include <vector>

#include "base/error.hpp"
#include "model/assembler/front_end.hpp"
#include "model/assembler/internal.hpp"
#include "model/assembler/launch.hpp"
#include "model/assembler/params.hpp"
#include "model/assembler/plan.hpp"
#include "model/gen_streaming/gen_gradient.hpp"
#include "model/gen_streaming/pass_generators.hpp"

namespace turbolbm::model {

namespace {

const char kAxis[3] = {'x', 'y', 'z'};

class RegStrainPass final : public PassGenerator {
public:
    std::string_view name() const override { return "collision.hrr.strain"; }
    KernelInfo emit(Emitter&, const ProgramPlan&, const std::string&) const override { throw Error(ErrorKind::Internal, "collision.hrr.strain: the assembler calls emit_pass"); }

    KernelInfo emit_pass(Emitter& e, const ProgramPlan& plan, const std::string& set, const PassDecl& pass) const override {
        const auto sp = plan.sets.find(set);
        if (sp == plan.sets.end() || !sp->second.hydro) throw Error(ErrorKind::Configuration, "REG-13: the module collision.hrr needs a hydrodynamic population set; '" + set + "' is not one");
        const int dim = sp->second.lat->dim;
        const BlockGeometry& blk = plan.config.block;
        for (std::size_t a = 0; a < 3; ++a)
            if (blk.split[a]) throw Error(ErrorKind::Configuration, "REG-13: the hybrid regularised collision (module collision.hrr) cannot be used with more than one block (axis " + std::string(1, kAxis[a]) + " is split)");
        const FieldSpec* u = plan.registry.fields.find("u");
        if (u == nullptr) throw Error(ErrorKind::Configuration, "REG-13: the module collision.hrr needs the velocity field u (capability velocity:f)");
        const std::array<std::uint32_t, 3> pad = blk.padded();
        const std::unique_ptr<IndexEmitter> index = make_index_emitter(blk, plan.config.shape);
        const std::string sfx = blk.index64() ? "ul" : "u";

        emit_wale_class_function(e, plan, true);

        std::vector<KernelArg> args;
        args.push_back(KernelArg{"fld_celltype", ArgType::buffer_const, plan.registry.celltypes.elem(), {ArgSource::Kind::field, "celltype", 0}});
        args.push_back(KernelArg{"fld_u", ArgType::buffer_const, u->elem, {ArgSource::Kind::field, "u", 0}});
        args.push_back(KernelArg{"fld_reg_s", ArgType::buffer, Elem::f32, {ArgSource::Kind::field, "reg_s", 0}});

        KernelInfo info = emit_gen_pass_head(e, plan, "collision.hrr", pass, std::move(args));
        index->emit_cell(e);
        emit_velocity_gradient(e, GradientEmission{*index, dim, pad, sfx, gen_pass_open_bounded(plan), "turbolbm_reg_ddx"});
        e.line("fld_reg_s_st(fld_reg_s, (ulong)n, g[0]);");
        e.line("fld_reg_s_st(fld_reg_s, 1ul * (ulong)N_PAD + (ulong)n, g[4]);");
        e.line("fld_reg_s_st(fld_reg_s, 2ul * (ulong)N_PAD + (ulong)n, g[8]);");
        e.line("fld_reg_s_st(fld_reg_s, 3ul * (ulong)N_PAD + (ulong)n, 0.5f * (g[1] + g[3]));");
        e.line("fld_reg_s_st(fld_reg_s, 4ul * (ulong)N_PAD + (ulong)n, 0.5f * (g[2] + g[6]));");
        e.line("fld_reg_s_st(fld_reg_s, 5ul * (ulong)N_PAD + (ulong)n, 0.5f * (g[5] + g[7]));");
        e.indent(-1);
        e.line("}");
        e.line("");
        return info;
    }
};

}

const PassGenerator& reg_strain_pass_generator() {
    static const RegStrainPass g;
    return g;
}

}
