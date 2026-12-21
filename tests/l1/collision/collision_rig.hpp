#pragma once

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <format>
#include <limits>
#include <map>
#include <memory>
#include <random>
#include <span>
#include <string>
#include <vector>

#include <doctest/doctest.h>

#include "../../common/npz.hpp"
#include "../modules_core/m08_output.hpp"
#include "../modules_core/modules_root.hpp"
#include "backend/backend.hpp"
#include "backend/probe.hpp"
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

namespace turbolbm_m15a {

namespace be = turbolbm::backend;
using namespace turbolbm::model;

constexpr std::uint32_t kUnset = 0xDEADBEEFu;
constexpr std::uint32_t kNaNBits = 0x7fc00000u;

inline std::uint32_t bits_of(float f) { return std::bit_cast<std::uint32_t>(f); }

struct RigOptions {
    std::string lattice = "d3q19";
    std::vector<std::string> modules;
    std::array<std::uint32_t, 3> block{8, 6, 4};
    WallMode wall = WallMode::one_step;
    Elem storage = Elem::f32;
    F16sVariant variant = F16sVariant::software;
    std::vector<Flavour> flavours = {Flavour::lean, Flavour::writing};
    std::vector<std::string> derived = {"rho", "u"};
    std::map<std::string, ParamValue> params;
};

struct Program {
    RigOptions opt;
    const turbolbm::Lattice* lat = nullptr;
    std::uint32_t n_cells = 0;
    ModuleRegistry reg;
    ModelConfig cfg;
    std::unique_ptr<KernelFrontEnd> fe;
    ProgramSource ps;
    std::unique_ptr<ModelRegistry> mreg;
    std::map<std::string, KernelInfo> info;
    std::unique_ptr<be::Program> prog;

    explicit Program(const RigOptions& o) : opt(o) {
        lat = &turbolbm::lattice(o.lattice);
        n_cells = o.block[0] * o.block[1] * o.block[2];
        reg.load_tree(turbolbm_m08::modules_root());
        cfg.modules = {"lattice." + o.lattice, "streaming.inplace", "boundary.wall"};
        for (const std::string& m : o.modules) cfg.modules.push_back(m);
        cfg.modules.push_back("output.fields");
        cfg.storage["f"] = o.storage;
        cfg.wall = o.wall;
        cfg.f16s = o.variant;
        cfg.flavours = o.flavours;
        cfg.block = BlockGeometry{{o.block[0], o.block[1], o.block[2]}, {false, false, false}, 0};
        cfg.derived_outputs = o.derived;
        cfg.params = o.params;

        fe = make_front_end(cfg);
        AssemblerHooks hooks;
        hooks.streaming = [](std::string_view n) -> const StreamingGenerator* { return n == "streaming.inplace" ? &inplace_streaming() : nullptr; };
        hooks.fragments = [](std::string_view n) -> const FragmentGenerator* { return n == "field_write" ? &field_write_generator() : nullptr; };
        hooks.front = fe.get();
        ps = assemble_with(reg, cfg, hooks);
        mreg = std::make_unique<ModelRegistry>(build_registry(resolve(reg, cfg.modules), cfg));

        const Module* lm = reg.find("lattice." + o.lattice);
        REQUIRE(lm != nullptr);
        REQUIRE(lm->sets.size() == 1);
        const SetContext ctx{lm->sets[0], *lat, o.storage, o.wall, fe->index(), mreg->celltypes, cfg.block};
        const SetContext* ptrs[1] = {&ctx};

        Emitter e;
        emit_init(e, ctx);
        const KernelInfo tag = emit_tag_kernel(e, std::span<const SetContext* const>(ptrs, 1));
        const KernelInfo init = emit_init_kernel(e, ctx);

        const std::string q = std::to_string(lat->q);
        e.section("test", "gather");
        e.line("KERNEL void t_gather_in(GLOBAL float* restrict out, const GLOBAL pop_f_t* restrict pop_f, const GLOBAL fld_celltype_t* restrict fld_celltype, const uint parity_f)");
        e.line("{");
        e.indent(1);
        fe->index().emit_cell(e);
        e.line("const celltype_t c = fld_celltype_ld(fld_celltype, (ulong)n);");
        e.line("float pop[" + q + "];");
        e.line("for (int k = 0; k < " + q + "; k++) pop[k] = 0.0f;");
        e.line("if (f_is_updated(c)) f_load_in(n, xyz, parity_f, pop_f, pop);");
        e.line("for (int k = 0; k < " + q + "; k++) out[(ulong)k * N_PAD + (ulong)n] = pop[k];");
        e.indent(-1);
        e.line("}");
        KernelInfo gather;
        gather.name = "t_gather_in";
        gather.instance = "test";
        gather.shape = cfg.shape;
        gather.domain = {o.block[0], o.block[1], o.block[2]};
        const auto arg = [](const char* name, turbolbm::ArgType t, ArgSource::Kind k, const char* src, std::uint32_t comp = 0) {
            KernelArg a;
            a.name = name;
            a.type = t;
            a.src.kind = k;
            a.src.name = src;
            a.src.component = comp;
            return a;
        };
        gather.args = {arg("out", turbolbm::ArgType::buffer, ArgSource::Kind::field, "out"),
                       arg("pop_f", turbolbm::ArgType::buffer_const, ArgSource::Kind::population, "f"),
                       arg("fld_celltype", turbolbm::ArgType::buffer_const, ArgSource::Kind::field, "celltype"),
                       arg("parity_f", turbolbm::ArgType::u32, ArgSource::Kind::parity, "f")};

        std::vector<KernelInfo> all = ps.kernels;
        all.push_back(tag);
        all.push_back(init);
        all.push_back(gather);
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

    std::uint32_t wall_code() const { return mreg->celltypes.find("kind")->code("wall"); }
    std::uint32_t cell(std::uint32_t x, std::uint32_t y, std::uint32_t z) const { return x + opt.block[0] * (y + opt.block[1] * z); }
};

class Run {
public:
    Run(Program& p, const std::vector<std::uint32_t>& celltype_words, const std::vector<float>& rho, const std::vector<float>& u)
        : p_(p), n_(p.n_cells), dev_(be::test_device()), q_(dev_.queue()) {
        const std::size_t ctb = elem_bytes(p.mreg->celltypes.elem());
        std::vector<std::uint8_t> ct(n_ * ctb);
        for (std::uint32_t n = 0; n < n_; ++n) std::memcpy(&ct[n * ctb], &celltype_words[n], ctb);
        pop_bytes_ = static_cast<std::size_t>(p.lat->q) * n_ * elem_bytes(p.cfg.storage.at("f"));
        add("pop", std::vector<std::uint8_t>(pop_bytes_, 0));
        add("celltype", ct);
        add("rho", bytes_of(rho));
        add("u", bytes_of(u));
        add("out", std::vector<std::uint8_t>(static_cast<std::size_t>(p.lat->q) * n_ * 4, 0));
        for (const auto& [name, ki] : p.info)
            for (const KernelArg& a : ki.args)
                if (a.src.kind == ArgSource::Kind::field && buf_.find(a.src.name) == buf_.end())
                    add(a.src.name, std::vector<std::uint8_t>(static_cast<std::size_t>(n_) * 4, 0));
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
                case Kind::param_array: k.set(a.name, array_buffer(a.src.name)); break;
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
    std::vector<float> gather(std::uint32_t parity) {
        launch("t_gather_in", parity);
        return floats("out");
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
    be::Buffer& array_buffer(const std::string& name) {
        const std::string key = "param:" + name;
        const auto it = p_.cfg.params.find(name);
        REQUIRE_MESSAGE(it != p_.cfg.params.end(), "no values for array parameter " << name);
        std::vector<float> v;
        for (const double d : it->second.v) v.push_back(static_cast<float>(d));
        std::vector<std::uint8_t> b(v.size() * 4);
        std::memcpy(b.data(), v.data(), b.size());
        add(key, b);
        return *buf_.at(key);
    }

    Program& p_;
    std::uint32_t n_;
    be::Device& dev_;
    std::unique_ptr<be::Queue> q_;
    std::map<std::string, std::unique_ptr<be::Buffer>> buf_;
    std::map<std::string, std::size_t> sizes_;
    std::size_t pop_bytes_ = 0;
};

inline std::vector<F16sVariant> f16s_variants() {
    std::vector<F16sVariant> v = {F16sVariant::software};
    if (select_f16s_variant(be::test_device()).variant == F16sVariant::hardware) v.push_back(F16sVariant::hardware);
    return v;
}

struct RestResult {
    std::vector<std::uint8_t> pop;
    std::vector<float> rho, u, nu_t;
    std::vector<std::uint32_t> celltype;
    std::size_t elem_bytes = 4;
};

template <class IsWall>
RestResult rest_state(Program& p, IsWall is_wall, std::uint32_t lean_steps) {
    const std::uint32_t n_cells = p.n_cells;
    const std::uint32_t wall_code = p.wall_code();
    RestResult r;
    r.celltype.assign(n_cells, 0u);
    for (std::uint32_t z = 0; z < p.opt.block[2]; ++z)
        for (std::uint32_t y = 0; y < p.opt.block[1]; ++y)
            for (std::uint32_t x = 0; x < p.opt.block[0]; ++x)
                if (is_wall(x, y, z)) r.celltype[p.cell(x, y, z)] = wall_code;
    Run run(p, r.celltype, std::vector<float>(n_cells, 1.0f), std::vector<float>(3 * static_cast<std::size_t>(n_cells), 0.0f));
    run.launch("tag_wall_adjacent", 0);
    run.launch("init_f", 0);
    for (std::uint32_t t = 0; t < lean_steps; ++t) run.launch("fused_main_lean", t % 2);
    run.fill_bits("rho", kUnset);
    run.fill_bits("u", kUnset);
    const bool has_nu_t = p.info.at("fused_main_writing").args.end() !=
                          std::find_if(p.info.at("fused_main_writing").args.begin(), p.info.at("fused_main_writing").args.end(),
                                       [](const KernelArg& a) { return a.src.kind == ArgSource::Kind::field && a.src.name == "nu_t"; });
    if (has_nu_t) run.fill_bits("nu_t", kNaNBits);
    run.launch("fused_main_writing", lean_steps % 2);
    r.pop = run.raw("pop");
    r.elem_bytes = p.opt.storage == Elem::f32 ? 4 : 2;
    r.rho = run.floats("rho");
    r.u = run.floats("u");
    if (has_nu_t) r.nu_t = run.floats("nu_t");
    return r;
}

inline std::size_t nonzero_populations(const RestResult& r) {
    const std::size_t eb = r.elem_bytes;
    std::size_t nonzero = 0;
    for (std::size_t i = 0; i < r.pop.size() / eb; ++i) {
        std::uint32_t w = 0;
        std::memcpy(&w, &r.pop[i * eb], eb);
        const std::uint32_t mag = eb == 4 ? (w & 0x7fffffffu) : (w & 0x7fffu);
        nonzero += mag != 0 ? 1u : 0u;
    }
    return nonzero;
}

inline std::string hex_float(double v) { return "0x" + std::format("{:a}", static_cast<float>(v)) + "f"; }

inline std::string lattice_tables(const turbolbm::Lattice& lat) {
    const std::string q = std::to_string(lat.q);
    std::string t = "#define Q " + q + "\n";
    const char* names[3] = {"CX", "CY", "CZ"};
    for (std::size_t a = 0; a < 3; ++a) {
        t += std::string("CONSTANT int ") + names[a] + "[" + q + "] = {";
        for (int k = 0; k < lat.q; ++k) t += (k ? ", " : " ") + std::to_string(lat.c[static_cast<std::size_t>(k)][a]);
        t += " };\n";
    }
    t += "CONSTANT float W[" + q + "] = {";
    for (int k = 0; k < lat.q; ++k) t += (k ? ", " : " ") + hex_float(lat.w[static_cast<std::size_t>(k)]);
    t += " };\n";
    return t;
}

inline std::string fragment_text(const ModuleRegistry& reg, const char* module, const char* file) {
    const Module* m = reg.find(module);
    REQUIRE_MESSAGE(m != nullptr, "module " << std::string(module) << " is not in modules/ yet");
    const auto it = m->fragment_text.find(file);
    REQUIRE_MESSAGE(it != m->fragment_text.end(), std::string(module) << ": no fragment " << std::string(file));
    return it->second;
}

struct FragSample {
    float pop[27] = {}, feq[27] = {}, u[3] = {}, F[3] = {}, rho = 1.0f, f_omega = 0.0f, p_omega = 0.0f, p_lambda = 0.1875f, p_cs = 0.0f;
};

struct FragOut {
    std::vector<float> pop;
    float f_omega = 0.0f;
    float nu_t = 0.0f;
};

class FragRig {
public:
    FragRig(const turbolbm::Lattice& lat, const std::vector<std::pair<std::string, std::string>>& kernels, bool with_mrt_q = false)
        : q_(static_cast<std::size_t>(lat.q)), mrt_q_(with_mrt_q) {
        k_in_ = static_cast<std::uint32_t>(2 * q_ + 11);
        k_out_ = static_cast<std::uint32_t>(q_ + 2);
        const std::string q = std::to_string(lat.q);
        std::string text(be::portability_prologue());
        text += lattice_tables(lat);
        text += "struct locals_f { bool update; float pop[" + q + "]; float rho_w; float rho; float j[3]; float u[3]; bool prescribed; float feq[" + q + "]; float omega; };\n";
        text += mrt_q_ ? "struct params_t { float omega; float trt_lambda; float les_cs; const GLOBAL float* mrt_q; };\n" : "struct params_t { float omega; float trt_lambda; float les_cs; };\n";
        text += "#define FIELD_WRITE(name, cell, v) FW_##name(cell, v)\n";
        text += "#define FW_nu_t(cell, v) do { (void)(cell); nu_val = (v); } while (0)\n";
        std::vector<be::KernelSignature> sigs;
        for (const auto& [name, fragment] : kernels) {
            text += kernel(name, fragment);
            be::KernelSignature sig{name, {{"in", turbolbm::ArgType::buffer_const}, {"out", turbolbm::ArgType::buffer}, {"count", turbolbm::ArgType::u32}}};
            if (mrt_q_) sig.args.emplace_back("mrt_q", turbolbm::ArgType::buffer_const);
            sigs.push_back(std::move(sig));
        }
        be::Device& dev = be::test_device();
        cr_ = dev.info().cr_div_sqrt;
        prog_ = dev.build(text, sigs, be::BuildOptions{});
    }

    bool correctly_rounded() const { return cr_; }

    std::vector<FragOut> run(const std::string& kernel_name, const std::vector<FragSample>& samples, const std::vector<float>& mrt_q = {}) {
        be::Device& dev = be::test_device();
        REQUIRE_MESSAGE((mrt_q_ ? mrt_q.size() == q_ * q_ : mrt_q.empty()), "mrt_q needs q * q values with a rig built with_mrt_q, and none without");
        const std::uint32_t n = static_cast<std::uint32_t>(samples.size());
        std::vector<float> in(static_cast<std::size_t>(n) * k_in_), out(static_cast<std::size_t>(n) * k_out_, -1.0f);
        for (std::uint32_t i = 0; i < n; ++i) {
            const FragSample& s = samples[i];
            float* p = &in[static_cast<std::size_t>(i) * k_in_];
            std::memcpy(p, s.pop, q_ * sizeof(float));
            std::memcpy(p + q_, s.feq, q_ * sizeof(float));
            p += 2 * q_;
            std::memcpy(p, s.u, 3 * sizeof(float));
            std::memcpy(p + 3, s.F, 3 * sizeof(float));
            p[6] = s.rho;
            p[7] = s.f_omega;
            p[8] = s.p_omega;
            p[9] = s.p_lambda;
            p[10] = s.p_cs;
        }
        auto bin = dev.allocate(be::BufferDesc{in.size() * sizeof(float), false, false});
        auto bout = dev.allocate(be::BufferDesc{out.size() * sizeof(float), false, false});
        auto queue = dev.queue();
        queue->write(*bin, 0, in.size() * sizeof(float), in.data()).wait();
        queue->write(*bout, 0, out.size() * sizeof(float), out.data()).wait();
        be::Kernel& k = prog_->kernel(kernel_name);
        k.set("in", *bin);
        k.set("out", *bout);
        k.set("count", n);
        std::unique_ptr<be::Buffer> bq;
        if (mrt_q_) {
            bq = dev.allocate(be::BufferDesc{mrt_q.size() * sizeof(float), false, false});
            queue->write(*bq, 0, mrt_q.size() * sizeof(float), mrt_q.data()).wait();
            k.set("mrt_q", *bq);
        }
        be::Launch l;
        l.dims = 1;
        l.global = {(static_cast<std::uint64_t>(n) + 63) / 64 * 64, 1, 1};
        l.local = {64, 1, 1};
        queue->launch(k, l).wait();
        queue->finish();
        queue->read(*bout, 0, out.size() * sizeof(float), out.data()).wait();
        std::vector<FragOut> r(n);
        for (std::uint32_t i = 0; i < n; ++i) {
            const float* o = &out[static_cast<std::size_t>(i) * k_out_];
            r[i].pop.assign(o, o + q_);
            r[i].f_omega = o[q_];
            r[i].nu_t = o[q_ + 1];
        }
        return r;
    }

private:
    std::string kernel(const std::string& name, const std::string& fragment) const {
        const std::string in = std::to_string(k_in_), out = std::to_string(k_out_), q = std::to_string(q_), two_q = std::to_string(2 * q_);
        const auto at = [&](const std::string& off) { return "in[i * " + in + "u + " + off + "u + (uint)a]"; };
        std::string s;
        s += "KERNEL void " + name + "(const GLOBAL float* restrict in, GLOBAL float* restrict out, const uint count" + (mrt_q_ ? ", const GLOBAL float* restrict mrt_q" : "") + ")\n{\n";
        s += "    const uint i = (uint)get_global_id(0);\n    if (i >= count) return;\n    const uint n = i;\n    (void)n;\n";
        s += "    struct locals_f f;\n    f.update = true;\n    f.prescribed = false;\n    f.rho_w = 0.0f;\n";
        s += "    for (int a = 0; a < 3; a++) { f.j[a] = 0.0f; }\n";
        s += "    float F[3];\n";
        s += "    for (int k = 0; k < Q; k++) { f.pop[k] = in[i * " + in + "u + (uint)k]; f.feq[k] = in[i * " + in + "u + " + q + "u + (uint)k]; }\n";
        s += "    for (int a = 0; a < 3; a++) { f.u[a] = " + at(two_q) + "; F[a] = in[i * " + in + "u + " + two_q + "u + 3u + (uint)a]; }\n";
        s += "    f.rho = in[i * " + in + "u + " + two_q + "u + 6u];\n";
        s += "    f.omega = in[i * " + in + "u + " + two_q + "u + 7u];\n";
        s += "    const struct params_t P = { in[i * " + in + "u + " + two_q + "u + 8u], in[i * " + in + "u + " + two_q + "u + 9u], in[i * " + in + "u + " + two_q + "u + 10u]" + (mrt_q_ ? ", mrt_q" : "") + " };\n";
        s += "    float nu_val = as_float(0x7fc00000);\n";
        s += "    {\n" + fragment + "\n    }\n";
        s += "    for (int k = 0; k < Q; k++) out[i * " + out + "u + (uint)k] = f.pop[k];\n";
        s += "    out[i * " + out + "u + " + q + "u] = f.omega;\n";
        s += "    out[i * " + out + "u + " + q + "u + 1u] = nu_val;\n}\n";
        return s;
    }

    std::size_t q_;
    bool mrt_q_ = false;
    std::uint32_t k_in_ = 0, k_out_ = 0;
    bool cr_ = false;
    std::unique_ptr<be::Program> prog_;
};

inline float uniform(std::mt19937& g, float lo, float hi) {
    const float x = static_cast<float>(g() >> 8) * (1.0f / 16777216.0f);
    return lo + (hi - lo) * x;
}

}
