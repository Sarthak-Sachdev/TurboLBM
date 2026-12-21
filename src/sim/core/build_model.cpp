#include <algorithm>
#include <map>
#include <mutex>
#include <tuple>
#include <utility>

#include "base/error.hpp"
#include "model/assembler/front_end.hpp"
#include "model/program/program.hpp"
#include "sim/core/driver.hpp"

namespace turbolbm::sim {

namespace {

using DeviceKey = std::tuple<std::uint32_t, std::uint32_t, std::string, std::string>;
std::mutex memo_mutex;
std::map<std::pair<DeviceKey, model::F16sVariant>, model::F16sSelfTest> f16s_memo;
std::map<DeviceKey, bool> f16c_memo;

DeviceKey device_key(const backend::Device& dev) {
    const backend::DeviceInfo& i = dev.info();
    return {i.platform_index, i.device_index, i.name, i.driver};
}

}

std::string StorageCheck::line() const {
    std::vector<std::string> parts;
    if (f16s_used) {
        if (f16s.variant == model::F16sVariant::hardware) parts.push_back("f16s hardware (vectors and round trip passed)");
        else if (requested == model::F16sVariant::software) parts.push_back("f16s software (requested; vectors and round trip passed)");
        else if (!f16s.hardware_tried) parts.push_back("f16s software (no half-float support)");
        else {
            std::string failures;
            for (std::size_t i = 0; i < f16s.hardware_failures.size(); ++i) failures += (i ? ", " : "") + f16s.hardware_failures[i];
            parts.push_back("f16s software (hardware failed: " + failures + ")");
        }
    }
    if (f16c_used) parts.push_back("f16c integer accessor (vectors and round trip passed)");
    std::string out;
    for (std::size_t i = 0; i < parts.size(); ++i) out += (i ? "; " : "storage self-test: ") + parts[i];
    return out;
}

static std::unique_ptr<backend::Program> build_program(backend::Device& dev, const model::ProgramSource& source, const model::ModelConfig& cfg) {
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
    return dev.build(source.text, sigs, opt, &source.lines);
}

static model::ProgramSource assemble_source(const model::ModuleRegistry& reg, const model::ModelConfig& cfg, model::InitFault init) {
    if (init == model::InitFault::none) return model::assemble(reg, cfg);
    const auto fe = model::make_front_end(cfg);
    return model::assemble_with(reg, cfg, model::production_hooks(*fe, init));
}

Reassembly prepare_reassembly(backend::Device& dev, const BuiltModel& built, model::ModelConfig cfg) {
    Reassembly r;
    r.source = assemble_source(*built.modules, cfg, built.init_fault);
    r.program = build_program(dev, r.source, cfg);
    r.config = std::move(cfg);
    return r;
}

void commit_reassembly(BuiltModel& built, Reassembly&& r) {
    built.program->replace(std::move(r.program));
    built.source = std::move(r.source);
    built.config = std::move(r.config);
}

BuiltModel build_model(backend::Device& dev, const model::ModuleRegistry& reg, model::ModelConfig cfg, StorageFaults faults) {
    for (const model::Flavour f : {model::Flavour::lean, model::Flavour::writing, model::Flavour::moments_only})
        if (std::find(cfg.flavours.begin(), cfg.flavours.end(), f) == cfg.flavours.end()) cfg.flavours.push_back(f);
    model::ActiveSet active = model::resolve(reg, cfg);
    for (const model::Module* mod : active.modules)
        if (mod->name == "body.moving" && cfg.wall == model::WallMode::implicit)
            throw Error(ErrorKind::Configuration, "IO-6: a moving body (module body.moving) needs the wall mode one_step; the wall mode implicit loads the populations of a covered cell once more");
    {
        const bool body = std::any_of(active.modules.begin(), active.modules.end(), [](const model::Module* mod) { return mod->name == "body.moving"; });
        for (int id = 1; id <= 3 && !body; ++id) {
            const std::string name = "body" + std::to_string(id) + "_T_w";
            if (cfg.params.count(name) != 0) throw Error(ErrorKind::Configuration, "EXT-50: the parameter " + name + " (the wall temperature of a moving body) is configured, but the model has no module body.moving");
        }
    }
    model::ModelRegistry registry = model::build_registry(active, cfg);

    StorageCheck storage;
    for (const model::FieldSpec& f : registry.fields.fields()) {
        storage.f16s_used = storage.f16s_used || f.elem == model::Elem::f16s;
        storage.f16c_used = storage.f16c_used || f.elem == model::Elem::f16c;
    }
    storage.requested = cfg.f16s;
    const bool clean = faults.f16s == model::F16sFault::none && faults.f16c == model::F16cFault::none;
    const DeviceKey key = device_key(dev);
    if (storage.f16s_used) {
        if (clean) {
            const std::lock_guard<std::mutex> lock(memo_mutex);
            const auto it = f16s_memo.find({key, cfg.f16s});
            if (it != f16s_memo.end()) storage.f16s = it->second;
            else storage.f16s = f16s_memo.emplace(std::make_pair(key, cfg.f16s), model::select_f16s_variant(dev, faults.f16s, cfg.f16s)).first->second;
        } else {
            storage.f16s = model::select_f16s_variant(dev, faults.f16s, cfg.f16s);
        }
        cfg.f16s = storage.f16s.variant;
    }
    if (storage.f16c_used) {
        const std::lock_guard<std::mutex> lock(memo_mutex);
        if (!clean || f16c_memo.find(key) == f16c_memo.end()) {
            model::check_f16c(dev, faults.f16c);
            if (clean) f16c_memo.emplace(key, true);
        }
    }

    model::ProgramSource source = assemble_source(reg, cfg, faults.init);
    registry.fields.check_fits(dev.info().mem_bytes, dev.info().max_alloc);

    std::unique_ptr<backend::Program> program = build_program(dev, source, cfg);

    return BuiltModel{std::move(cfg), std::move(active), std::move(registry), std::move(source), std::move(program), &reg, std::move(storage), faults.init};
}

}
