#include <algorithm>

#include "model/gen_storage/selftest.hpp"
#include "model/lattice/lattice.hpp"
#include "model/program/program.hpp"
#include "sim/bench/m114_internal.hpp"
#include "sim/scheduler/graph.hpp"

namespace turbolbm::sim::bench::detail {

BuiltModel build_ext(backend::Device& dev, const model::ModuleRegistry& reg, const model::ModelConfig& given, const RunExtras& e, bool unmemoised) {
    if (e.variant == "production" && !unmemoised) return build_model(dev, reg, given);
    model::ModelConfig cfg = given;
    for (const model::Flavour f : {model::Flavour::lean, model::Flavour::writing, model::Flavour::moments_only})
        if (std::find(cfg.flavours.begin(), cfg.flavours.end(), f) == cfg.flavours.end()) cfg.flavours.push_back(f);
    model::ActiveSet active = model::resolve(reg, cfg);
    model::ModelRegistry registry = model::build_registry(active, cfg);
    StorageCheck storage;
    for (const model::FieldSpec& f : registry.fields.fields()) {
        storage.f16s_used = storage.f16s_used || f.elem == model::Elem::f16s;
        storage.f16c_used = storage.f16c_used || f.elem == model::Elem::f16c;
    }
    storage.requested = cfg.f16s;
    if (storage.f16s_used) {
        storage.f16s = model::select_f16s_variant(dev, model::F16sFault::none, cfg.f16s);
        cfg.f16s = storage.f16s.variant;
    }
    if (storage.f16c_used) model::check_f16c(dev);

    model::ProgramSource source = model::assemble(reg, cfg);
    registry.fields.check_fits(dev.info().mem_bytes, dev.info().max_alloc);
    const bool transformed = e.variant != "production";
    if (transformed) {
        VariantInput in;
        in.q = static_cast<std::uint32_t>(turbolbm::lattice(e.lattice).q);
        if (const auto it = cfg.params.find("mrt_q"); it != cfg.params.end())
            for (const double v : it->second.v) in.mrt_q.push_back(static_cast<float>(v));
        source.text = apply_variant(e.variant, source.text, in).text;
    }

    std::vector<backend::KernelSignature> sigs;
    sigs.reserve(source.kernels.size());
    for (const model::KernelInfo& k : source.kernels) {
        backend::KernelSignature s;
        s.name = k.name;
        for (const model::KernelArg& a : k.args) s.args.emplace_back(a.name, a.type);
        sigs.push_back(std::move(s));
    }
    backend::BuildOptions opt;
    opt.deterministic = cfg.deterministic;
    opt.f16s_variant = cfg.f16s == model::F16sVariant::hardware ? "hardware" : "software";
    std::unique_ptr<backend::Program> program = dev.build(source.text, sigs, opt, transformed ? nullptr : &source.lines);
    return BuiltModel{std::move(cfg), std::move(active), std::move(registry), std::move(source), std::move(program), &reg, std::move(storage), model::InitFault::none};
}

Schedule schedule_ext(const BuiltModel& built, const model::ModuleRegistry& reg, const RunExtras& e) {
    if (e.schedule != "make") return prototype_schedule(built.source, built.active, built.config);
    Schedule s = make_schedule(program_graph(reg, built.config));
    bind_kernels(s, built.source);
    return s;
}

}
