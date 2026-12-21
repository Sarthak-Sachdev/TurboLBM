#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <functional>
#include <map>
#include <memory>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include <doctest/doctest.h>

#include "backend/backend.hpp"
#include "backend/errors.hpp"
#include "l1_device.hpp"
#include "model/assembler/assembler.hpp"
#include "model/assembler/field_write.hpp"
#include "model/assembler/front_end.hpp"
#include "model/assembler/launch.hpp"
#include "model/model.hpp"
#include "model/modules/registry.hpp"
#include "model/registry/registry.hpp"
#include "stub_pull.hpp"

namespace turbolbm_test_b {

namespace be = turbolbm::backend;

inline std::filesystem::path a1_root() { return std::filesystem::path(TURBOLBM_SOURCE_DIR) / "tests" / "data" / "assembler" / "a1"; }

constexpr std::uint32_t kUnset = 0xDEADBEEFu;
constexpr std::size_t kSentinelBytes = 4096;

inline std::uint32_t hash32(std::uint32_t x) {
    x ^= x >> 16;
    x *= 0x7feb352dU;
    x ^= x >> 15;
    x *= 0x846ca68bU;
    x ^= x >> 16;
    return x;
}

inline float init_pop(std::uint32_t n, std::uint32_t k) {
    return (static_cast<float>(hash32(n * 31u + k * 7919u + 12345u) % 2001u) - 1000.0f) * 2e-6f;
}

struct Setup {
    turbolbm::model::ModuleRegistry reg;
    turbolbm::model::ModelConfig cfg;
    StubPull pull;
};

struct Options {
    std::array<std::uint32_t, 3> owned{16, 8, 8};
    std::array<bool, 3> split{false, false, false};
    std::uint32_t halo = 0;
    turbolbm::model::LaunchShape shape = turbolbm::model::LaunchShape::linear;
    bool force = true;
    std::vector<std::string> outputs{"rho", "u"};
    std::function<void(turbolbm::model::Module&)> patch;
};

inline std::unique_ptr<Setup> make_setup(const Options& o = {}) {
    using namespace turbolbm::model;
    auto s = std::make_unique<Setup>();
    if (o.patch) {
        for (const auto& e : std::filesystem::directory_iterator(a1_root())) {
            if (!e.is_directory()) continue;
            Module m = parse_manifest(e.path() / "module.toml");
            o.patch(m);
            s->reg.add(std::move(m));
        }
    } else {
        s->reg.load_tree(a1_root());
    }
    s->cfg.modules = {"lattice.d3q19", "streaming.stub_pull", "boundary.wall", "collision.srt"};
    if (o.force) s->cfg.modules.push_back("force.uniform");
    s->cfg.storage["f"] = Elem::f32;
    s->cfg.flavours = {Flavour::lean, Flavour::writing};
    s->cfg.block = BlockGeometry{o.owned, o.split, o.halo};
    s->cfg.shape = o.shape;
    s->cfg.derived_outputs = o.outputs;
    if (!o.outputs.empty()) {
        s->reg.add(output_fields_module(s->cfg, "f"));
        s->cfg.modules.push_back("output.fields");
    }
    return s;
}

struct Built {
    turbolbm::model::ProgramSource src;
    std::unique_ptr<be::Program> prog;
    std::unique_ptr<turbolbm::model::ModelRegistry> mreg;
};

inline turbolbm::model::ProgramSource assemble_setup(Setup& s) {
    using namespace turbolbm::model;
    const auto fe = make_front_end(s.cfg);
    AssemblerHooks h;
    h.streaming = [&s](std::string_view n) -> const StreamingGenerator* { return n == "streaming.stub_pull" ? &s.pull : nullptr; };
    h.fragments = [](std::string_view n) -> const FragmentGenerator* { return n == "field_write" ? &field_write_generator() : nullptr; };
    h.front = fe.get();
    return assemble_with(s.reg, s.cfg, h);
}

inline std::vector<be::KernelSignature> signatures(const turbolbm::model::ProgramSource& ps) {
    std::vector<be::KernelSignature> sigs;
    for (const auto& k : ps.kernels) {
        be::KernelSignature sig;
        sig.name = k.name;
        for (const auto& a : k.args) sig.args.emplace_back(a.name, a.type);
        sigs.push_back(std::move(sig));
    }
    return sigs;
}

inline Built build_setup(Setup& s) {
    using namespace turbolbm::model;
    Built b;
    b.src = assemble_setup(s);
    b.prog = be::test_device().build(b.src.text, signatures(b.src), be::BuildOptions{}, &b.src.lines);
    b.mreg = std::make_unique<ModelRegistry>(build_registry(resolve(s.reg, s.cfg.modules), s.cfg));
    return b;
}

inline const turbolbm::model::KernelInfo& info_of(const Built& b, const std::string& name) {
    for (const auto& k : b.src.kernels)
        if (k.name == name) return k;
    FAIL("no kernel " << name);
    return b.src.kernels.front();
}

using WallFn = std::function<bool(std::uint32_t x, std::uint32_t y, std::uint32_t z)>;

class Sim {
public:
    Sim(Setup& s, Built& b, const WallFn& wall) : s_(s), b_(b), dev_(be::test_device()), q_(dev_.queue()) {
        using namespace turbolbm::model;
        const auto pad = s.cfg.block.padded();
        npad_ = s.cfg.block.cells_padded();
        const std::size_t np = static_cast<std::size_t>(npad_);
        const std::size_t ctb = elem_bytes(b.mreg->celltypes.elem());
        const std::uint32_t wall_code = b.mreg->celltypes.find("kind")->code("wall");
        std::vector<std::uint32_t> ctw(np, 0u);
        walls_.assign(np, false);
        for (std::uint32_t z = 0; z < pad[2]; ++z)
            for (std::uint32_t y = 0; y < pad[1]; ++y)
                for (std::uint32_t x = 0; x < pad[0]; ++x) {
                    const std::size_t n = static_cast<std::size_t>(s.cfg.block.index(x, y, z));
                    walls_[n] = wall(x, y, z);
                    ctw[n] = walls_[n] ? wall_code : 0u;
                }
        std::vector<std::uint8_t> ctraw(np * ctb);
        for (std::size_t n = 0; n < np; ++n) std::memcpy(&ctraw[n * ctb], &ctw[n], ctb);
        std::vector<std::uint32_t> pop(19 * np);
        for (std::uint32_t k = 0; k < 19; ++k)
            for (std::size_t n = 0; n < np; ++n) pop[k * np + n] = bits_of(init_pop(static_cast<std::uint32_t>(n), k));
        add("pop_a", pop.data(), pop.size() * 4);
        add("pop_b", pop.data(), pop.size() * 4);
        add("celltype", ctraw.data(), ctraw.size());
        std::vector<std::uint32_t> rho(np, kUnset), u(3 * np, kUnset);
        add("rho", rho.data(), rho.size() * 4);
        add("u", u.data(), u.size() * 4);
    }

    void step(const std::string& name, std::uint32_t work_group) {
        const turbolbm::model::KernelInfo& info = info_of(b_, name);
        be::Kernel& k = b_.prog->kernel(name);
        for (const turbolbm::model::KernelArg& a : info.args) {
            using Kind = turbolbm::model::ArgSource::Kind;
            switch (a.src.kind) {
                case Kind::population: k.set(a.name, *buf_.at(a.src.component == 0 ? "pop_a" : "pop_b").buffer); break;
                case Kind::field: k.set(a.name, *buf_.at(a.src.name).buffer); break;
                case Kind::parity: k.set(a.name, static_cast<std::uint32_t>(steps_ & 1u)); break;
                case Kind::param: {
                    const double v = param(a.src.name, a.src.component);
                    if (a.type == turbolbm::ArgType::f32) k.set(a.name, static_cast<float>(v));
                    else k.set(a.name, static_cast<std::int32_t>(v));
                    break;
                }
                default: FAIL("argument source not supported by the harness: " << a.name);
            }
        }
        q_->launch(k, turbolbm::model::launch_for(info, work_group)).wait();
        ++steps_;
    }

    void run(const std::string& kernel, std::uint32_t steps, std::uint32_t work_group) {
        for (std::uint32_t i = 0; i < steps; ++i) step(kernel, work_group);
        q_->finish();
    }

    std::vector<std::uint32_t> words(const std::string& name) {
        const Buf& b = buf_.at(name);
        std::vector<std::uint8_t> raw(b.bytes + kSentinelBytes);
        q_->read(*b.buffer, 0, raw.size(), raw.data()).wait();
        std::vector<std::uint32_t> w(b.bytes / 4);
        std::memcpy(w.data(), raw.data(), w.size() * 4);
        return w;
    }

    bool sentinels_intact() {
        bool ok = true;
        for (auto& [name, b] : buf_) {
            std::vector<std::uint8_t> raw(b.bytes + kSentinelBytes);
            q_->read(*b.buffer, 0, raw.size(), raw.data()).wait();
            for (std::size_t i = b.bytes; i < raw.size(); ++i) ok = ok && raw[i] == 0xA5u;
        }
        return ok;
    }

    bool is_wall(std::size_t n) const { return walls_[n]; }
    std::size_t cells() const { return static_cast<std::size_t>(npad_); }
    std::uint32_t steps() const { return steps_; }

private:
    struct Buf {
        std::unique_ptr<be::Buffer> buffer;
        std::size_t bytes = 0;
    };

    static std::uint32_t bits_of(float f) {
        std::uint32_t u;
        std::memcpy(&u, &f, 4);
        return u;
    }

    void add(const std::string& name, const void* data, std::size_t bytes) {
        Buf b;
        b.bytes = bytes;
        b.buffer = dev_.allocate(be::BufferDesc{bytes + kSentinelBytes, false, false});
        std::vector<std::uint8_t> raw(bytes + kSentinelBytes, 0xA5);
        std::memcpy(raw.data(), data, bytes);
        q_->write(*b.buffer, 0, raw.size(), raw.data()).wait();
        buf_.emplace(name, std::move(b));
    }

    double param(const std::string& name, std::uint32_t component) const {
        const auto it = s_.cfg.params.find(name);
        if (it != s_.cfg.params.end() && component < it->second.v.size()) return it->second.v[component];
        for (const std::string& m : s_.cfg.modules) {
            const turbolbm::model::Module* mod = s_.reg.find(m);
            for (const auto& p : mod->params)
                if (p.name == name && component < p.def.size()) return p.def[component];
        }
        FAIL("no value for parameter " << name);
        return 0.0;
    }

    Setup& s_;
    Built& b_;
    be::Device& dev_;
    std::unique_ptr<be::Queue> q_;
    std::map<std::string, Buf> buf_;
    std::vector<bool> walls_;
    std::uint64_t npad_ = 0;
    std::uint32_t steps_ = 0;
};

inline WallFn walls_y(std::uint32_t y0, std::uint32_t y1) {
    return [=](std::uint32_t, std::uint32_t y, std::uint32_t) { return y == y0 || y == y1; };
}
inline WallFn walls_x(std::uint32_t x0, std::uint32_t x1) {
    return [=](std::uint32_t x, std::uint32_t, std::uint32_t) { return x == x0 || x == x1; };
}
inline WallFn walls_scattered() {
    return [](std::uint32_t x, std::uint32_t y, std::uint32_t z) { return hash32(x + 977u * y + 7919u * z) % 13u == 0u; };
}

}
