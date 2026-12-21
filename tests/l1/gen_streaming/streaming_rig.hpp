#pragma once

#include <algorithm>
#include <array>
#include <bit>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <map>
#include <memory>
#include <span>
#include <string>
#include <vector>

#include <doctest/doctest.h>

#include "../../common/npz.hpp"
#include "../../l0/gen_streaming/test_b_support.hpp"
#include "backend/backend.hpp"
#include "backend/probe.hpp"
#include "l1_device.hpp"
#include "model/assembler/emitter.hpp"
#include "model/gen_storage/f16s_soft.hpp"
#include "model/gen_storage/gen_storage.hpp"
#include "model/gen_storage/selftest.hpp"
#include "model/gen_streaming/addressing.hpp"
#include "model/gen_streaming/inplace.hpp"
#include "model/registry/registry.hpp"

namespace turbolbm_test_7b {

namespace be = turbolbm::backend;
namespace md = turbolbm::model;

inline std::uint32_t bits_of(float f) { return std::bit_cast<std::uint32_t>(f); }
inline float float_of(std::uint32_t b) { return std::bit_cast<float>(b); }

inline const std::vector<std::uint16_t>& finite_f16_patterns() {
    static const std::vector<std::uint16_t> fin = [] {
        std::vector<std::uint16_t> v;
        for (std::uint32_t h = 0; h < 65536u; ++h)
            if ((h & 0x7C00u) != 0x7C00u) v.push_back(static_cast<std::uint16_t>(h));
        return v;
    }();
    return fin;
}

inline std::uint16_t tag_P(std::uint32_t a) {
    if (a >= 2280u) throw turbolbm::Error(turbolbm::ErrorKind::InvalidArgument, "tag_P: a must be below 2280");
    return finite_f16_patterns()[27u * a + 5u];
}

inline std::uint16_t tag_M(float v) {
    const std::uint32_t i = static_cast<std::uint32_t>(v);
    if (static_cast<float>(i) != v || i > 2280u) throw turbolbm::Error(turbolbm::ErrorKind::InvalidArgument, "tag_M: value is not an integer in 0 .. 2280");
    return i == 0u ? std::uint16_t{0} : tag_P(i - 1u);
}

struct Storage {
    md::Elem elem = md::Elem::f32;
    md::F16sVariant variant = md::F16sVariant::software;
    std::string label;
    bool is16() const { return elem == md::Elem::f16s; }
    std::size_t bytes() const { return is16() ? 2u : 4u; }
    std::uint32_t raw(float v) const { return is16() ? tag_M(v) : bits_of(v); }
    float decoded(float v) const { return is16() ? float_of(md::f16s_soft_decode(tag_M(v))) : v; }
};

inline const std::vector<Storage>& storage_variants() {
    static const std::vector<Storage> all = [] {
        std::vector<Storage> v;
        v.push_back(Storage{md::Elem::f32, md::F16sVariant::software, "f32"});
        v.push_back(Storage{md::Elem::f16s, md::F16sVariant::software, "f16s software"});
        if (md::select_f16s_variant(be::test_device()).variant == md::F16sVariant::hardware)
            v.push_back(Storage{md::Elem::f16s, md::F16sVariant::hardware, "f16s hardware"});
        return v;
    }();
    return all;
}

inline std::vector<std::uint32_t> raw_array(const Storage& s, const std::vector<float>& oracle) {
    std::vector<std::uint32_t> r(oracle.size());
    for (std::size_t i = 0; i < r.size(); ++i) r[i] = s.raw(oracle[i]);
    return r;
}

inline std::vector<float> decoded_array(const Storage& s, const std::vector<float>& oracle) {
    std::vector<float> r(oracle.size());
    for (std::size_t i = 0; i < r.size(); ++i) r[i] = s.decoded(oracle[i]);
    return r;
}

template <class T>
std::size_t differing(const std::vector<T>& a, const std::vector<T>& b) {
    if (a.size() != b.size()) return a.size() + b.size() + 1;
    std::size_t d = 0;
    for (std::size_t i = 0; i < a.size(); ++i)
        if (std::memcmp(&a[i], &b[i], sizeof(T)) != 0) ++d;
    return d;
}

struct OracleCase {
    std::string name;
    md::WallMode mode = md::WallMode::one_step;
    bool walls = false;
    std::vector<std::uint8_t> kind;
    std::vector<std::uint8_t> wall_adjacent;
    std::unique_ptr<turbolbm::test::Npz> npz;

    std::vector<float> f(const std::string& array) const { return npz->at(array).as<float>(); }
    bool has(const std::string& array) const { return npz->has(array); }
};

constexpr int kQ = 19;
constexpr std::uint64_t kOracleCells = 120;

inline md::BlockGeometry oracle_block() {
    md::BlockGeometry g;
    g.owned = {6, 5, 4};
    g.split = {false, false, false};
    g.halo = 0;
    return g;
}

inline const std::vector<std::string>& case_names() {
    static const std::vector<std::string> n{"periodic_nowall_one_step", "periodic_nowall_implicit", "periodic_walls_one_step", "periodic_walls_implicit"};
    return n;
}

inline std::unique_ptr<OracleCase> load_case(const std::string& name) {
    auto c = std::make_unique<OracleCase>();
    c->name = name;
    c->npz = std::make_unique<turbolbm::test::Npz>(std::string(TURBOLBM_SOURCE_DIR) + "/tests/oracles/streaming_d3q19_" + name + ".npz");
    const std::string mode = c->npz->at("mode").str();
    REQUIRE((mode == "one_step" || mode == "implicit"));
    c->mode = mode == "one_step" ? md::WallMode::one_step : md::WallMode::implicit;
    c->walls = name.find("_walls_") != std::string::npos;
    c->kind = c->npz->at("kind").as<std::uint8_t>();
    c->wall_adjacent = c->npz->at("wall_adjacent").as<std::uint8_t>();
    REQUIRE(c->kind.size() == kOracleCells);
    REQUIRE(c->wall_adjacent.size() == kOracleCells);
    return c;
}

class HostFlow {
public:
    HostFlow(const md::BlockGeometry& g, md::WallMode mode, std::vector<std::uint8_t> kind)
        : g_(g), lat_(turbolbm::lattice("d3q19")), tables_(md::slot_tables(lat_)), mode_(mode), kind_(std::move(kind)) {
        n_ = g.cells_padded();
        REQUIRE(kind_.size() == n_);
        for (std::uint64_t n = 0; n < n_; ++n) {
            const auto c = g.coords(n);
            bool inside = true;
            for (int a = 0; a < 3; ++a) inside = inside && c[a] >= g.pad()[a] && c[a] < g.pad()[a] + g.owned[a];
            if (inside) owned_.push_back(n);
        }
        tag_.assign(n_, 0);
        for (std::uint64_t n : owned_) {
            if (kind_[n] != 0) continue;
            for (int k = 1; k < kQ; ++k)
                if (kind_[md::neighbour_index(g_, lat_, n, k)] != 0) tag_[n] = 1;
        }
    }

    const std::vector<std::uint8_t>& tag() const { return tag_; }
    const std::vector<std::uint64_t>& owned_cells() const { return owned_; }
    bool wall(std::uint64_t n) const { return kind_[n] != 0; }

    template <class T>
    void step(std::vector<T>& A, unsigned parity, bool use_tag = true) const {
        for (std::uint64_t n : owned_) {
            if (kind_[n] != 0) continue;
            std::array<T, kQ> pop{};
            for (int k = 0; k < kQ; ++k) pop[k] = A[md::load_address(g_, lat_, tables_, n, k, parity)];
            for (int k = 0; k < kQ; ++k) {
                const bool target_wall = k > 0 && use_tag && tag_[n] != 0 && wall(md::neighbour_index(g_, lat_, n, k));
                A[md::store_address(g_, lat_, tables_, mode_, n, k, parity, target_wall)] = pop[k];
            }
        }
    }

    template <class T>
    void store_out(std::vector<T>& A, unsigned parity) const {
        const std::vector<T> in = A;
        for (std::uint64_t n : owned_) {
            if (kind_[n] != 0) continue;
            for (int k = 0; k < kQ; ++k) {
                const bool target_wall = k > 0 && wall(md::neighbour_index(g_, lat_, n, k));
                A[md::store_address(g_, lat_, tables_, mode_, n, k, parity, target_wall)] = in[md::load_address(g_, lat_, tables_, n, k, parity)];
            }
        }
    }

private:
    md::BlockGeometry g_;
    const turbolbm::Lattice& lat_;
    md::SlotTables tables_;
    md::WallMode mode_;
    std::vector<std::uint8_t> kind_;
    std::vector<std::uint64_t> owned_;
    std::vector<std::uint8_t> tag_;
    std::uint64_t n_ = 0;
};

struct RigConfig {
    md::BlockGeometry block = oracle_block();
    md::WallMode wall = md::WallMode::one_step;
    Storage storage;
    std::string extra_functions;
    std::string extra_kernels;
    std::vector<be::KernelSignature> extra_signatures;
};

class StreamingRig {
public:
    explicit StreamingRig(RigConfig cfg)
        : cfg_(std::move(cfg)),
          dev_(be::test_device()),
          ctx_(std::make_unique<Ctx>(cfg_.block, cfg_.storage.elem, cfg_.wall)),
          q_(dev_.queue()) {
        n_pad_ = cfg_.block.cells_padded();
        const md::CelltypeLayout& lay = ctx_->layout;
        ct_bytes_ = md::elem_bytes(lay.elem());

        md::Emitter e;
        auto text_piece = [&e](const std::string& file, std::string text) {
            while (!text.empty() && text.back() == '\n') text.pop_back();
            e.fragment(turbolbm::Origin{"rig", "rig:" + file, 1}, text);
        };
        text_piece("prologue", std::string(be::portability_prologue()));
        text_piece("types", prologue_text());
        text_piece("predicates", md::predicate_source(make_kinds(), lay));
        const std::vector<md::StorageBuffer> bufs{{"pop_f", cfg_.storage.elem}, {"fld_celltype", lay.elem()}, {"fld_rho", md::Elem::f32}, {"fld_u", md::Elem::f32}};
        text_piece("accessors", md::accessor_section(bufs, cfg_.storage.variant));
        md::inplace_streaming().emit_functions(e, ctx_->sc);
        if (!cfg_.extra_functions.empty()) text_piece("caller", cfg_.extra_functions);
        const md::SetContext* sets[] = {&ctx_->sc};
        const md::KernelInfo tag = md::emit_tag_kernel(e, std::span<const md::SetContext* const>(sets));
        std::vector<be::KernelSignature> sigs;
        {
            be::KernelSignature s;
            s.name = tag.name;
            for (const md::KernelArg& a : tag.args) s.args.emplace_back(a.name, a.type);
            sigs.push_back(std::move(s));
        }
        text_piece("kernels", test_kernels());
        if (!cfg_.extra_kernels.empty()) text_piece("extra", cfg_.extra_kernels);

        const std::vector<std::pair<std::string, turbolbm::ArgType>> pf = {{"pop_f", turbolbm::ArgType::buffer}, {"fld_celltype", turbolbm::ArgType::buffer}, {"parity_f", turbolbm::ArgType::u32}};
        auto with = [&pf](std::vector<std::pair<std::string, turbolbm::ArgType>> more) {
            auto v = pf;
            for (auto& m : more) v.push_back(std::move(m));
            return v;
        };
        sigs.push_back({"t_step", pf});
        sigs.push_back({"t_store_out", pf});
        sigs.push_back({"t_gather_in", with({{"out", turbolbm::ArgType::buffer}})});
        sigs.push_back({"t_gather_out", with({{"out", turbolbm::ArgType::buffer}})});
        sigs.push_back({"t_write_in", with({{"val", turbolbm::ArgType::buffer}})});
        sigs.push_back({"t_refile", with({{"list", turbolbm::ArgType::buffer}, {"count", turbolbm::ArgType::u32}})});
        for (const be::KernelSignature& s : cfg_.extra_signatures) sigs.push_back(s);

        source_ = e.text();
        be::BuildOptions opt;
        opt.f16s_variant = std::string(md::variant_name(cfg_.storage.variant));
        const turbolbm::LineMap lines = e.lines();
        prog_ = dev_.build(source_, sigs, opt, &lines);

        pop_ = alloc_guarded("pop_f", kQ * n_pad_ * cfg_.storage.bytes());
        ct_ = alloc_guarded("fld_celltype", n_pad_ * ct_bytes_);
        io_ = alloc_guarded("out/val", kQ * n_pad_ * 4u);
    }

    std::string guard_violation() {
        for (const Guard& g : guards_) {
            std::vector<std::uint8_t> tail(kGuardBytes);
            q_->read(*g.buf, g.size, kGuardBytes, tail.data()).wait();
            for (std::size_t i = 0; i < tail.size(); ++i)
                if (tail[i] != kGuardByte) return g.name + " at tail offset " + std::to_string(i) + " (byte offset " + std::to_string(g.size + i) + ")";
        }
        return {};
    }

    const md::CelltypeLayout& layout() const { return ctx_->layout; }
    const md::SetContext& context() const { return ctx_->sc; }
    const std::string& source() const { return source_; }
    be::Device& device() { return dev_; }
    be::Queue& queue() { return *q_; }
    be::Program& program() { return *prog_; }
    std::uint64_t cells() const { return n_pad_; }
    std::uint64_t owned_cells() const { return static_cast<std::uint64_t>(cfg_.block.owned[0]) * cfg_.block.owned[1] * cfg_.block.owned[2]; }
    const RigConfig& config() const { return cfg_; }
    std::uint32_t kind_code(const char* value) const { return layout().find("kind")->code(value); }
    std::uint32_t tag_mask() const { return layout().find("wall_adjacent")->mask(); }
    std::uint32_t user_code(const char* value) const { return layout().find("user")->code(value); }

    void upload_pop(const std::vector<std::uint32_t>& raw) {
        REQUIRE(raw.size() == kQ * n_pad_);
        const std::size_t eb = cfg_.storage.bytes();
        std::vector<std::uint8_t> bytes(raw.size() * eb);
        for (std::size_t i = 0; i < raw.size(); ++i) std::memcpy(&bytes[i * eb], &raw[i], eb);
        q_->write(*pop_, 0, bytes.size(), bytes.data()).wait();
    }
    std::vector<std::uint32_t> download_pop() {
        const std::size_t eb = cfg_.storage.bytes();
        std::vector<std::uint8_t> bytes(kQ * n_pad_ * eb);
        q_->read(*pop_, 0, bytes.size(), bytes.data()).wait();
        std::vector<std::uint32_t> raw(kQ * n_pad_, 0u);
        for (std::size_t i = 0; i < raw.size(); ++i) std::memcpy(&raw[i], &bytes[i * eb], eb);
        return raw;
    }
    void upload_celltype(const std::vector<std::uint32_t>& words) {
        REQUIRE(words.size() == n_pad_);
        std::vector<std::uint8_t> bytes(words.size() * ct_bytes_);
        for (std::size_t i = 0; i < words.size(); ++i) std::memcpy(&bytes[i * ct_bytes_], &words[i], ct_bytes_);
        q_->write(*ct_, 0, bytes.size(), bytes.data()).wait();
    }
    std::vector<std::uint32_t> download_celltype() {
        std::vector<std::uint8_t> bytes(n_pad_ * ct_bytes_);
        q_->read(*ct_, 0, bytes.size(), bytes.data()).wait();
        std::vector<std::uint32_t> words(n_pad_, 0u);
        for (std::size_t i = 0; i < words.size(); ++i) std::memcpy(&words[i], &bytes[i * ct_bytes_], ct_bytes_);
        return words;
    }

    void run_tag() {
        be::Kernel& k = prog_->kernel("tag_wall_adjacent");
        k.set("fld_celltype", *ct_);
        launch(k, owned_cells());
    }
    void run_step(unsigned parity) { run_pf("t_step", parity); }
    void run_store_out(unsigned parity) { run_pf("t_store_out", parity); }

    std::vector<float> gather_in(unsigned parity) { return gather("t_gather_in", parity); }
    std::vector<float> gather_out(unsigned parity) { return gather("t_gather_out", parity); }

    void write_in(unsigned parity, const std::vector<float>& val) {
        REQUIRE(val.size() == kQ * n_pad_);
        q_->write(*io_, 0, val.size() * 4, val.data()).wait();
        be::Kernel& k = prog_->kernel("t_write_in");
        bind_pf(k, parity);
        k.set("val", *io_);
        launch(k, owned_cells());
    }

    void refile(unsigned parity, const std::vector<std::uint32_t>& list) {
        REQUIRE(list.size() % 3 == 0);
        const std::uint32_t count = static_cast<std::uint32_t>(list.size() / 3);
        std::erase_if(guards_, [](const Guard& g) { return g.name == "list"; });
        list_ = alloc_guarded("list", std::max<std::size_t>(list.size() * 4, 4));
        if (!list.empty()) q_->write(*list_, 0, list.size() * 4, list.data()).wait();
        be::Kernel& k = prog_->kernel("t_refile");
        bind_pf(k, parity);
        k.set("list", *list_);
        k.set("count", count);
        launch(k, count);
    }

    void launch(be::Kernel& k, std::uint64_t items, bool check_guards = true) {
        be::Launch l;
        l.dims = 1;
        l.local = {64, 1, 1};
        l.global = {(items + 63u) / 64u * 64u, 1, 1};
        q_->launch(k, l).wait();
        q_->finish();
        if (check_guards) {
            const std::string v = guard_violation();
            if (!v.empty()) FAIL("out-of-range store: guard region of buffer " << v << " changed by a kernel launch");
        }
    }
    std::unique_ptr<be::Buffer> alloc_guarded(const std::string& name, std::uint64_t bytes) {
        auto b = dev_.allocate(be::BufferDesc{bytes + kGuardBytes});
        const std::vector<std::uint8_t> pat(kGuardBytes, kGuardByte);
        q_->write(*b, bytes, kGuardBytes, pat.data()).wait();
        guards_.push_back(Guard{name, b.get(), bytes});
        return b;
    }
    be::Buffer& pop_buffer() { return *pop_; }
    be::Buffer& celltype_buffer() { return *ct_; }

private:
    std::string prologue_text() const {
        const md::IndexEmitter& ix = *ctx_->index;
        std::string t;
        t += "typedef " + std::string(cfg_.block.index64() ? "ulong" : "uint") + " index_t;\n";
        const md::Elem ce = ctx_->layout.elem();
        t += std::string("typedef ") + (ce == md::Elem::u8 ? "uchar" : ce == md::Elem::u16 ? "ushort" : "uint") + " celltype_t;\n";
        t += "#define Q 19\n";
        t += "#define N_PAD " + ix.literal(n_pad_) + "\n";
        for (const md::BitGroup& g : ctx_->layout.groups()) {
            char buf[32];
            std::snprintf(buf, sizeof buf, "0x%02xu", g.mask());
            t += "#define CT_MASK_" + g.name + " " + buf + "\n";
        }
        t += "#define CELL_KIND(ct) ((uint)(ct) & CT_MASK_kind)\n";
        t += "#define CELL_HAS(ct, g) (((uint)(ct) & CT_MASK_##g) != 0u)\n";
        return t;
    }

    std::string cell_head(const std::string& name, const std::string& extra_args) const {
        md::Emitter e;
        e.section("rig", "kernels");
        e.line("KERNEL void " + name + "(GLOBAL pop_f_t* restrict pop_f, GLOBAL fld_celltype_t* restrict fld_celltype, const uint parity_f" + extra_args + ") {");
        e.indent(1);
        ctx_->index->emit_cell(e);
        e.line("const celltype_t celltype = fld_celltype_ld(fld_celltype, (ulong)n);");
        return e.text();
    }

    std::string test_kernels() const {
        const md::StreamingGenerator& gen = md::inplace_streaming();
        auto gen_lines = [&](void (md::StreamingGenerator::*fn)(md::Emitter&, const md::SetContext&) const) {
            md::Emitter e;
            e.indent(1);
            (gen.*fn)(e, ctx_->sc);
            return e.text();
        };
        const std::string load = gen_lines(&md::StreamingGenerator::emit_load);
        const std::string store = gen_lines(&md::StreamingGenerator::emit_store);
        const std::string copy_out = "    for (uint k = 0u; k < 19u; ++k) out[(ulong)k * N_PAD + n] = f.pop[k];\n";
        const std::string zero_out = "    if (!f_is_updated(celltype)) {\n        for (uint k = 0u; k < 19u; ++k) out[(ulong)k * N_PAD + n] = 0.0f;\n        return;\n    }\n";
        std::string t;
        t += cell_head("t_step", "") + "    if (!f_is_updated(celltype)) return;\n    struct { float pop[19]; } f;\n" + load + store + "}\n";
        t += cell_head("t_store_out", "") + "    if (!f_is_updated(celltype)) return;\n    struct { float pop[19]; } f;\n" + load +
             "    f_store_out(n, xyz, parity_f, pop_f, fld_celltype, f.pop);\n}\n";
        t += cell_head("t_gather_in", ", GLOBAL float* restrict out") + "    struct { float pop[19]; } f;\n" + zero_out + load + copy_out + "}\n";
        t += cell_head("t_gather_out", ", GLOBAL float* restrict out") + "    struct { float pop[19]; } f;\n" + zero_out +
             "    f_load_out(n, xyz, parity_f, pop_f, fld_celltype, f.pop);\n" + copy_out + "}\n";
        t += cell_head("t_write_in", ", GLOBAL float* restrict val") +
             "    for (uint k = 0u; k < 19u; ++k) f_write_in(n, xyz, k, parity_f, val[(ulong)k * N_PAD + n], pop_f);\n}\n";
        const auto padded = cfg_.block.padded();
        const md::IndexEmitter& ix = *ctx_->index;
        t += "KERNEL void t_refile(GLOBAL pop_f_t* restrict pop_f, GLOBAL fld_celltype_t* restrict fld_celltype, const uint parity_f, "
             "GLOBAL const uint* restrict list, const uint count) {\n"
             "    const uint i = (uint)get_global_id(0);\n"
             "    if (i >= count) return;\n"
             "    const index_t m = (index_t)list[3u * i];\n"
             "    const uint k = list[3u * i + 1u];\n"
             "    const uint change = list[3u * i + 2u];\n"
             "    const uint4 xyz = (uint4)((uint)(m % " + ix.literal(padded[0]) + "), (uint)((m / " + ix.literal(padded[0]) + ") % " + ix.literal(padded[1]) +
             "), (uint)(m / " + ix.literal(static_cast<std::uint64_t>(padded[0]) * padded[1]) + "), 0u);\n"
             "    f_refile(m, xyz, k, parity_f, change, pop_f);\n}\n";
        return t;
    }

    void bind_pf(be::Kernel& k, unsigned parity) {
        k.set("pop_f", *pop_);
        k.set("fld_celltype", *ct_);
        k.set("parity_f", static_cast<std::uint32_t>(parity));
    }
    void run_pf(const char* name, unsigned parity) {
        be::Kernel& k = prog_->kernel(name);
        bind_pf(k, parity);
        launch(k, owned_cells());
    }
    std::vector<float> gather(const char* name, unsigned parity) {
        be::Kernel& k = prog_->kernel(name);
        bind_pf(k, parity);
        std::vector<float> zeros(kQ * n_pad_, 0.0f);
        q_->write(*io_, 0, zeros.size() * 4, zeros.data()).wait();
        k.set("out", *io_);
        launch(k, owned_cells());
        std::vector<float> out(kQ * n_pad_);
        q_->read(*io_, 0, out.size() * 4, out.data()).wait();
        return out;
    }

    RigConfig cfg_;
    be::Device& dev_;
    std::unique_ptr<Ctx> ctx_;
    std::unique_ptr<be::Queue> q_;
    std::unique_ptr<be::Program> prog_;
    struct Guard {
        std::string name;
        be::Buffer* buf;
        std::uint64_t size;
    };
    static constexpr std::uint64_t kGuardBytes = 4096;
    static constexpr std::uint8_t kGuardByte = 0xA5;
    std::vector<Guard> guards_;
    std::unique_ptr<be::Buffer> pop_, ct_, io_, list_;
    std::uint64_t n_pad_ = 0, ct_bytes_ = 0;
    std::string source_;
};

inline StreamingRig& rig_for(const std::string& key, const RigConfig& cfg) {
    static std::map<std::string, std::unique_ptr<StreamingRig>> cache;
    auto& slot = cache[key];
    if (!slot) slot = std::make_unique<StreamingRig>(cfg);
    return *slot;
}

inline StreamingRig& oracle_rig(md::WallMode mode, const Storage& s) {
    RigConfig cfg;
    cfg.wall = mode;
    cfg.storage = s;
    return rig_for(std::string("oracle|") + (mode == md::WallMode::one_step ? "one_step|" : "implicit|") + s.label, cfg);
}

inline std::uint32_t word_of(const StreamingRig& r, bool wall, bool tag, const char* user = nullptr) {
    return (wall ? r.kind_code("wall") : r.kind_code("fluid")) | (tag ? r.tag_mask() : 0u) | (user != nullptr ? r.user_code(user) : 0u);
}

}
