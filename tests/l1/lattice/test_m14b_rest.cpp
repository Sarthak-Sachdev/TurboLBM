#include <doctest/doctest.h>

#include <cstdint>
#include <cstring>
#include <map>
#include <memory>
#include <span>
#include <string>
#include <vector>

#include "backend/backend.hpp"
#include "l1_device.hpp"
#include "model/assembler/assembler.hpp"
#include "model/assembler/emitter.hpp"
#include "model/assembler/field_write.hpp"
#include "model/assembler/front_end.hpp"
#include "model/assembler/interfaces.hpp"
#include "model/assembler/launch.hpp"
#include "model/gen_storage/selftest.hpp"
#include "model/gen_streaming/init.hpp"
#include "model/gen_streaming/inplace.hpp"
#include "model/lattice/lattice.hpp"
#include "model/model.hpp"
#include "model/modules/registry.hpp"
#include "model/registry/registry.hpp"
#include "modules_core/modules_root.hpp"

namespace be = turbolbm::backend;
using namespace turbolbm::model;

namespace {

constexpr std::uint32_t kUnset = 0xDEADBEEFu;

struct Shape {
    const char* lattice;
    int dim;
    std::uint32_t nx, ny, nz;
    int wall_axis;
    std::uint32_t cells() const { return nx * ny * nz; }
};

constexpr Shape kShapes[] = {{"d2q9", 2, 8, 6, 1, 1}, {"d3q15", 3, 8, 6, 4, 2}, {"d3q27", 3, 8, 6, 4, 2}};

struct Options {
    Shape shape;
    WallMode wall = WallMode::one_step;
    Elem storage = Elem::f32;
    F16sVariant variant = F16sVariant::software;
    bool force = true;
};

struct Program {
    ModuleRegistry reg;
    ModelConfig cfg;
    std::unique_ptr<KernelFrontEnd> fe;
    ProgramSource ps;
    std::unique_ptr<ModelRegistry> mreg;
    std::map<std::string, KernelInfo> info;
    std::unique_ptr<be::Program> prog;

    explicit Program(const Options& o) {
        const std::string lattice_module = std::string("lattice.") + o.shape.lattice;
        reg.load_tree(turbolbm_m08::modules_root());
        cfg.modules = {lattice_module, "streaming.inplace", "boundary.wall", "collision.srt"};
        if (o.force) cfg.modules.push_back("force.uniform");
        cfg.modules.push_back("output.fields");
        cfg.storage["f"] = o.storage;
        cfg.wall = o.wall;
        cfg.f16s = o.variant;
        cfg.flavours = {Flavour::lean, Flavour::writing};
        cfg.block = BlockGeometry{{o.shape.nx, o.shape.ny, o.shape.nz}, {false, false, false}, 0};
        cfg.derived_outputs = {"rho", "u"};
        cfg.params["omega"] = ParamValue{{1.7}, false};

        fe = make_front_end(cfg);
        AssemblerHooks hooks;
        hooks.streaming = [](std::string_view n) -> const StreamingGenerator* { return n == "streaming.inplace" ? &inplace_streaming() : nullptr; };
        hooks.fragments = [](std::string_view n) -> const FragmentGenerator* { return n == "field_write" ? &field_write_generator() : nullptr; };
        hooks.front = fe.get();
        ps = assemble_with(reg, cfg, hooks);
        mreg = std::make_unique<ModelRegistry>(build_registry(resolve(reg, cfg.modules), cfg));

        const Module* lat = reg.find(lattice_module);
        REQUIRE(lat != nullptr);
        REQUIRE(lat->sets.size() == 1);
        const SetContext ctx{lat->sets[0], turbolbm::lattice(o.shape.lattice), o.storage, o.wall, fe->index(), mreg->celltypes, cfg.block};
        const SetContext* ptrs[1] = {&ctx};

        Emitter e;
        emit_init(e, ctx);
        const KernelInfo tag = emit_tag_kernel(e, std::span<const SetContext* const>(ptrs, 1));
        const KernelInfo init = emit_init_kernel(e, ctx);

        std::vector<KernelInfo> all = ps.kernels;
        all.push_back(tag);
        all.push_back(init);
        std::vector<be::KernelSignature> sigs;
        for (const KernelInfo& k : all) {
            info[k.name] = k;
            be::KernelSignature s;
            s.name = k.name;
            for (const KernelArg& a : k.args) s.args.emplace_back(a.name, a.type);
            sigs.push_back(std::move(s));
        }
        const std::string text = ps.text + "\n" + e.text();
        be::BuildOptions bo;
        bo.f16s_variant = o.variant == F16sVariant::hardware ? "hardware" : "software";
        prog = be::test_device().build(text, sigs, bo);
    }
};

class Run {
public:
    Run(Program& p, std::uint32_t cells, int q, const std::vector<std::uint32_t>& celltype_words, const std::vector<float>& rho, const std::vector<float>& u)
        : p_(p), dev_(be::test_device()), q_(dev_.queue()) {
        const std::size_t ctb = elem_bytes(p.mreg->celltypes.elem());
        std::vector<std::uint8_t> ct(cells * ctb);
        for (std::uint32_t n = 0; n < cells; ++n) std::memcpy(&ct[n * ctb], &celltype_words[n], ctb);
        pop_bytes_ = static_cast<std::size_t>(q) * cells * elem_bytes(p.cfg.storage.at("f"));
        add("pop", std::vector<std::uint8_t>(pop_bytes_, 0));
        add("celltype", ct);
        add("rho", bytes_of(rho));
        add("u", bytes_of(u));
    }

    void launch(const std::string& kernel, std::uint32_t parity) {
        const KernelInfo& info = p_.info.at(kernel);
        be::Kernel& k = p_.prog->kernel(kernel);
        for (const KernelArg& a : info.args) {
            using Kind = ArgSource::Kind;
            switch (a.src.kind) {
                case Kind::population: k.set(a.name, *buf_.at("pop")); break;
                case Kind::field: k.set(a.name, *buf_.at(a.src.name)); break;
                case Kind::parity: k.set(a.name, parity); break;
                case Kind::param: {
                    const double v = param(a.src.name, a.src.component);
                    if (a.type == turbolbm::ArgType::f32) k.set(a.name, static_cast<float>(v));
                    else k.set(a.name, static_cast<std::int32_t>(v));
                    break;
                }
                default: FAIL("argument source not supported: " << a.name);
            }
        }
        q_->launch(k, launch_for(info, 8)).wait();
    }

    std::vector<std::uint8_t> raw(const std::string& name) {
        std::vector<std::uint8_t> r(sizes_.at(name));
        q_->read(*buf_.at(name), 0, r.size(), r.data()).wait();
        return r;
    }
    std::vector<float> floats(const std::string& name) {
        const std::vector<std::uint8_t> r = raw(name);
        std::vector<float> f(r.size() / 4);
        std::memcpy(f.data(), r.data(), r.size());
        return f;
    }
    void fill_bits(const std::string& name, std::uint32_t bits) {
        std::vector<std::uint32_t> w(sizes_.at(name) / 4, bits);
        q_->write(*buf_.at(name), 0, sizes_.at(name), w.data()).wait();
    }

private:
    static std::vector<std::uint8_t> bytes_of(const std::vector<float>& v) {
        std::vector<std::uint8_t> b(v.size() * 4);
        std::memcpy(b.data(), v.data(), b.size());
        return b;
    }
    void add(const std::string& name, const std::vector<std::uint8_t>& data) {
        sizes_[name] = data.size();
        buf_[name] = dev_.allocate(be::BufferDesc{data.size(), false, false});
        q_->write(*buf_[name], 0, data.size(), data.data()).wait();
    }
    double param(const std::string& name, std::uint32_t component) const {
        const auto it = p_.cfg.params.find(name);
        if (it != p_.cfg.params.end() && component < it->second.v.size()) return it->second.v[component];
        for (const std::string& m : p_.cfg.modules)
            for (const auto& d : p_.reg.find(m)->params)
                if (d.name == name && component < d.def.size()) return d.def[component];
        FAIL("no value for parameter " << name);
        return 0.0;
    }

    Program& p_;
    be::Device& dev_;
    std::unique_ptr<be::Queue> q_;
    std::map<std::string, std::unique_ptr<be::Buffer>> buf_;
    std::map<std::string, std::size_t> sizes_;
    std::size_t pop_bytes_ = 0;
};

std::vector<F16sVariant> f16s_variants() {
    std::vector<F16sVariant> v = {F16sVariant::software};
    if (select_f16s_variant(be::test_device()).variant == F16sVariant::hardware) v.push_back(F16sVariant::hardware);
    return v;
}

std::uint32_t bits_of(float f) {
    std::uint32_t u;
    std::memcpy(&u, &f, 4);
    return u;
}

}

TEST_CASE("rest state, every hydrodynamic lattice: tag pass, init, 10 lean steps and one writing step leave signed zeros, rho 1, u 0") {
    for (const Shape& shape : kShapes) {
        struct Case { Elem storage; WallMode wall; bool force; F16sVariant variant; };
        std::vector<Case> cases;
        for (const bool force : {true, false})
            for (const WallMode wall : {WallMode::one_step, WallMode::implicit}) {
                if (wall == WallMode::implicit && (!force)) continue;
                cases.push_back({Elem::f32, wall, force, F16sVariant::software});
                for (const F16sVariant v : f16s_variants()) {
                    if (wall == WallMode::implicit && v == F16sVariant::hardware) continue;
                    cases.push_back({Elem::f16s, wall, force, v});
                }
            }

        const std::uint32_t kN = shape.cells();
        for (const Case& c : cases) {
            INFO("lattice " << std::string(shape.lattice) << ", storage " << (c.storage == Elem::f32 ? "f32" : "f16s")
                            << (c.storage == Elem::f16s ? (c.variant == F16sVariant::hardware ? " hardware" : " software") : "")
                            << ", wall mode " << (c.wall == WallMode::one_step ? "one_step" : "implicit") << ", force.uniform " << c.force);
            Options o;
            o.shape = shape;
            o.storage = c.storage;
            o.wall = c.wall;
            o.force = c.force;
            o.variant = c.variant;
            Program p(o);

            const std::uint32_t wall_code = p.mreg->celltypes.find("kind")->code("wall");
            std::vector<std::uint32_t> ct(kN, 0u);
            for (std::uint32_t z = 0; z < shape.nz; ++z)
                for (std::uint32_t y = 0; y < shape.ny; ++y)
                    for (std::uint32_t x = 0; x < shape.nx; ++x) {
                        const std::uint32_t on_wall = shape.wall_axis == 1 ? y : z;
                        if (on_wall == 0) ct[x + shape.nx * (y + shape.ny * z)] = wall_code;
                    }
            const std::uint32_t wall_cells = shape.wall_axis == 1 ? shape.nx : shape.nx * shape.ny;
            const turbolbm::Lattice& lat = turbolbm::lattice(shape.lattice);
            Run run(p, kN, lat.q, ct, std::vector<float>(kN, 1.0f), std::vector<float>(3 * kN, 0.0f));

            run.launch("tag_wall_adjacent", 0);
            run.launch("init_f", 0);
            for (std::uint32_t t = 0; t < 10; ++t) run.launch("fused_main_lean", t % 2);
            run.fill_bits("rho", kUnset);
            run.fill_bits("u", kUnset);
            run.launch("fused_main_writing", 10 % 2);

            const std::vector<std::uint8_t> raw = run.raw("pop");
            const std::size_t eb = c.storage == Elem::f32 ? 4 : 2;
            REQUIRE(raw.size() == static_cast<std::size_t>(lat.q) * kN * eb);
            std::size_t nonzero = 0;
            for (std::size_t i = 0; i < raw.size() / eb; ++i) {
                std::uint32_t w = 0;
                std::memcpy(&w, &raw[i * eb], eb);
                const std::uint32_t mag = eb == 4 ? (w & 0x7fffffffu) : (w & 0x7fffu);
                nonzero += mag != 0 ? 1u : 0u;
            }
            CHECK(nonzero == 0);

            const std::vector<float> rho = run.floats("rho"), u = run.floats("u");
            std::size_t bad = 0, fluid = 0;
            for (std::uint32_t n = 0; n < kN; ++n) {
                if (ct[n] != 0u) {
                    bad += bits_of(rho[n]) == kUnset ? 0u : 1u;
                    continue;
                }
                ++fluid;
                bad += rho[n] == 1.0f ? 0u : 1u;
                for (int a = 0; a < shape.dim; ++a) bad += u[static_cast<std::size_t>(a) * kN + n] == 0.0f ? 0u : 1u;
            }
            CHECK(fluid == kN - wall_cells);
            CHECK(bad == 0);
        }
    }
}
