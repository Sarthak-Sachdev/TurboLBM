#pragma once

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <map>
#include <memory>
#include <span>
#include <string>
#include <utility>
#include <vector>

#include <doctest/doctest.h>

#include "../../l0/gen_streaming/test_m14b_support.hpp"
#include "gen_streaming/streaming_rig.hpp"
#include "model/gen_streaming/init.hpp"

namespace turbolbm_test_lat {

namespace be = turbolbm::backend;
namespace md = turbolbm::model;
using turbolbm_test_7b::bits_of;
using turbolbm_test_7b::decoded_array;
using turbolbm_test_7b::raw_array;
using turbolbm_test_7b::Storage;
using turbolbm_test_7b::storage_variants;
using turbolbm_test_m14b::LatInfo;

template <class T>
std::size_t differing(const std::vector<T>& a, const std::vector<T>& b) {
    if (a.size() != b.size()) {
        MESSAGE("size mismatch: " << a.size() << " against " << b.size());
        return a.size() + b.size() + 1;
    }
    std::size_t d = 0, first = 0;
    for (std::size_t i = 0; i < a.size(); ++i)
        if (std::memcmp(&a[i], &b[i], sizeof(T)) != 0) {
            if (d++ == 0) first = i;
        }
    if (d != 0) {
        std::uint64_t x = 0, y = 0;
        std::memcpy(&x, &a[first], sizeof(T));
        std::memcpy(&y, &b[first], sizeof(T));
        char buf[96];
        std::snprintf(buf, sizeof buf, "got 0x%llx expected 0x%llx", static_cast<unsigned long long>(x), static_cast<unsigned long long>(y));
        MESSAGE(d << " of " << a.size() << " elements differ; first at index " << first << ": " << buf);
    }
    return d;
}

inline std::shared_ptr<turbolbm::test::Npz> oracle_file(const LatInfo& l) {
    static std::map<std::string, std::shared_ptr<turbolbm::test::Npz>> cache;
    auto& slot = cache[l.name];
    if (!slot) slot = std::make_shared<turbolbm::test::Npz>(turbolbm_test_m14b::oracle_path(l));
    return slot;
}

struct LatCase {
    const LatInfo* lat = nullptr;
    std::string group;
    md::WallMode mode = md::WallMode::one_step;
    bool walls = false;
    md::BlockGeometry block;
    std::uint64_t n = 0;
    std::vector<std::uint8_t> kind;
    std::vector<std::uint8_t> wall_adjacent;
    std::shared_ptr<turbolbm::test::Npz> npz;

    std::vector<float> f(const std::string& array) const { return npz->at(group + "__" + array).as<float>(); }
    bool has(const std::string& array) const { return npz->has(group + "__" + array); }
    std::int64_t number(const std::string& array) const {
        const auto v = npz->at(group + "__" + array).as<std::int64_t>();
        REQUIRE(v.size() == 1);
        return v[0];
    }
    int q() const { return lat->q; }
};

inline LatCase load_case(const LatInfo& l, const std::string& group) {
    LatCase c;
    c.lat = &l;
    c.group = group;
    c.npz = oracle_file(l);
    const std::string mode = c.npz->at(group + "__mode").str();
    REQUIRE((mode == "one_step" || mode == "implicit"));
    c.mode = mode == "one_step" ? md::WallMode::one_step : md::WallMode::implicit;
    c.walls = turbolbm_test_m14b::has_walls(group);
    c.block = turbolbm_test_m14b::block_of_case(*c.npz, group);
    c.n = c.block.cells_padded();
    c.kind = c.npz->at(group + "__kind").as<std::uint8_t>();
    c.wall_adjacent = c.npz->at(group + "__wall_adjacent").as<std::uint8_t>();
    REQUIRE(c.kind.size() == c.n);
    REQUIRE(c.wall_adjacent.size() == c.n);
    REQUIRE(static_cast<std::uint64_t>(l.q) * c.n <= 2280u);
    return c;
}

struct RigConfig {
    const LatInfo* lat = nullptr;
    md::BlockGeometry block;
    md::WallMode wall = md::WallMode::one_step;
    Storage storage;
    bool with_init = false;
    md::InitFault fault = md::InitFault::none;
};

inline std::string hex_float(float v) {
    char buf[64];
    std::snprintf(buf, sizeof buf, "%a", static_cast<double>(v));
    return std::string(buf) + "f";
}

class LatticeRig {
public:
    explicit LatticeRig(RigConfig cfg)
        : cfg_(std::move(cfg)),
          q_n_(static_cast<std::uint32_t>(cfg_.lat->q)),
          dev_(be::test_device()),
          ctx_(std::make_unique<turbolbm_test_7b::Ctx>(cfg_.block, cfg_.storage.elem, cfg_.wall, cfg_.lat->name)),
          queue_(dev_.queue()) {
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
        text_piece("predicates", md::predicate_source(turbolbm_test_7b::make_kinds(), lay));
        const std::vector<md::StorageBuffer> bufs{{"pop_f", cfg_.storage.elem}, {"fld_celltype", lay.elem()}, {"fld_rho", md::Elem::f32}, {"fld_u", md::Elem::f32}};
        text_piece("accessors", md::accessor_section(bufs, cfg_.storage.variant));
        md::inplace_streaming().emit_functions(e, ctx_->sc);

        std::string init_kernel_text;
        std::vector<be::KernelSignature> sigs;
        if (cfg_.with_init) {
            md::Emitter ei;
            md::emit_init(ei, ctx_->sc, cfg_.fault);
            text_piece("caller", ei.text() + equilibrium_table() + equilibrium_stand_in());
            md::Emitter ek;
            const md::KernelInfo ki = md::emit_init_kernel(ek, ctx_->sc);
            init_kernel_text = ek.text();
            be::KernelSignature s;
            s.name = ki.name;
            for (const md::KernelArg& a : ki.args) s.args.emplace_back(a.name, a.type);
            sigs.push_back(std::move(s));
        }
        const md::SetContext* sets[] = {&ctx_->sc};
        const md::KernelInfo tag = md::emit_tag_kernel(e, std::span<const md::SetContext* const>(sets));
        {
            be::KernelSignature s;
            s.name = tag.name;
            for (const md::KernelArg& a : tag.args) s.args.emplace_back(a.name, a.type);
            sigs.push_back(std::move(s));
        }
        text_piece("kernels", test_kernels());
        if (!init_kernel_text.empty()) text_piece("init", init_kernel_text);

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

        source_ = e.text();
        be::BuildOptions opt;
        opt.f16s_variant = std::string(md::variant_name(cfg_.storage.variant));
        const turbolbm::LineMap lines = e.lines();
        prog_ = dev_.build(source_, sigs, opt, &lines);

        pop_ = alloc_guarded("pop_f", q_n_ * n_pad_ * cfg_.storage.bytes());
        ct_ = alloc_guarded("fld_celltype", n_pad_ * ct_bytes_);
        io_ = alloc_guarded("out/val", q_n_ * n_pad_ * 4u);
        if (cfg_.with_init) {
            rho_ = alloc_guarded("fld_rho", n_pad_ * 4u);
            u_ = alloc_guarded("fld_u", 3u * n_pad_ * 4u);
            std::vector<float> rho(n_pad_);
            for (std::uint64_t m = 0; m < n_pad_; ++m) rho[m] = static_cast<float>(m);
            const std::vector<float> u(3u * n_pad_, 0.0f);
            queue_->write(*rho_, 0, rho.size() * 4u, rho.data()).wait();
            queue_->write(*u_, 0, u.size() * 4u, u.data()).wait();
        }
    }

    std::string guard_violation() {
        for (const Guard& g : guards_) {
            std::vector<std::uint8_t> tail(kGuardBytes);
            queue_->read(*g.buf, g.size, kGuardBytes, tail.data()).wait();
            for (std::size_t i = 0; i < tail.size(); ++i)
                if (tail[i] != kGuardByte) return g.name + " at tail offset " + std::to_string(i) + " (byte offset " + std::to_string(g.size + i) + ")";
        }
        return {};
    }

    const md::CelltypeLayout& layout() const { return ctx_->layout; }
    const md::SetContext& context() const { return ctx_->sc; }
    const std::string& source() const { return source_; }
    std::uint64_t cells() const { return n_pad_; }
    std::uint64_t owned_cells() const { return static_cast<std::uint64_t>(cfg_.block.owned[0]) * cfg_.block.owned[1] * cfg_.block.owned[2]; }
    const RigConfig& config() const { return cfg_; }
    std::uint32_t kind_code(const char* value) const { return layout().find("kind")->code(value); }
    std::uint32_t tag_mask() const { return layout().find("wall_adjacent")->mask(); }
    std::uint32_t user_code(const char* value) const { return layout().find("user")->code(value); }

    std::uint32_t word_of(bool wall, bool tag, const char* user = nullptr) const {
        return (wall ? kind_code("wall") : kind_code("fluid")) | (tag ? tag_mask() : 0u) | (user != nullptr ? user_code(user) : 0u);
    }
    std::vector<std::uint32_t> words_for(const LatCase& oc, bool with_tag) const {
        std::vector<std::uint32_t> w(n_pad_);
        for (std::size_t n = 0; n < w.size(); ++n) w[n] = word_of(oc.kind[n] != 0, with_tag && oc.wall_adjacent[n] != 0);
        return w;
    }

    void upload_pop(const std::vector<std::uint32_t>& raw) {
        REQUIRE(raw.size() == q_n_ * n_pad_);
        const std::size_t eb = cfg_.storage.bytes();
        std::vector<std::uint8_t> bytes(raw.size() * eb);
        for (std::size_t i = 0; i < raw.size(); ++i) std::memcpy(&bytes[i * eb], &raw[i], eb);
        queue_->write(*pop_, 0, bytes.size(), bytes.data()).wait();
    }
    std::vector<std::uint32_t> download_pop() {
        const std::size_t eb = cfg_.storage.bytes();
        std::vector<std::uint8_t> bytes(q_n_ * n_pad_ * eb);
        queue_->read(*pop_, 0, bytes.size(), bytes.data()).wait();
        std::vector<std::uint32_t> raw(q_n_ * n_pad_, 0u);
        for (std::size_t i = 0; i < raw.size(); ++i) std::memcpy(&raw[i], &bytes[i * eb], eb);
        return raw;
    }
    std::vector<std::uint32_t> zeros() const { return std::vector<std::uint32_t>(q_n_ * n_pad_, 0u); }
    void upload_celltype(const std::vector<std::uint32_t>& words) {
        REQUIRE(words.size() == n_pad_);
        std::vector<std::uint8_t> bytes(words.size() * ct_bytes_);
        for (std::size_t i = 0; i < words.size(); ++i) std::memcpy(&bytes[i * ct_bytes_], &words[i], ct_bytes_);
        queue_->write(*ct_, 0, bytes.size(), bytes.data()).wait();
    }
    std::vector<std::uint32_t> download_celltype() {
        std::vector<std::uint8_t> bytes(n_pad_ * ct_bytes_);
        queue_->read(*ct_, 0, bytes.size(), bytes.data()).wait();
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
    void run_init() {
        REQUIRE(cfg_.with_init);
        be::Kernel& k = prog_->kernel("init_f");
        k.set("pop_f", *pop_);
        k.set("fld_celltype", *ct_);
        k.set("fld_rho", *rho_);
        k.set("fld_u", *u_);
        launch(k, owned_cells());
    }

    std::vector<float> gather_in(unsigned parity) { return gather("t_gather_in", parity); }
    std::vector<float> gather_out(unsigned parity) { return gather("t_gather_out", parity); }

    void write_in(unsigned parity, const std::vector<float>& val) {
        REQUIRE(val.size() == q_n_ * n_pad_);
        queue_->write(*io_, 0, val.size() * 4, val.data()).wait();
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
        if (!list.empty()) queue_->write(*list_, 0, list.size() * 4, list.data()).wait();
        be::Kernel& k = prog_->kernel("t_refile");
        bind_pf(k, parity);
        k.set("list", *list_);
        k.set("count", count);
        launch(k, count);
    }

    void launch(be::Kernel& k, std::uint64_t items) {
        be::Launch l;
        l.dims = 1;
        l.local = {64, 1, 1};
        l.global = {(items + 63u) / 64u * 64u, 1, 1};
        queue_->launch(k, l).wait();
        queue_->finish();
        const std::string v = guard_violation();
        if (!v.empty()) FAIL("out-of-range store: guard region of buffer " << v << " changed by a kernel launch");
    }

private:
    std::unique_ptr<be::Buffer> alloc_guarded(const std::string& name, std::uint64_t bytes) {
        auto b = dev_.allocate(be::BufferDesc{bytes + kGuardBytes});
        const std::vector<std::uint8_t> pat(kGuardBytes, kGuardByte);
        queue_->write(*b, bytes, kGuardBytes, pat.data()).wait();
        guards_.push_back(Guard{name, b.get(), bytes});
        return b;
    }

    std::string prologue_text() const {
        const md::IndexEmitter& ix = *ctx_->index;
        std::string t;
        t += "typedef " + std::string(cfg_.block.index64() ? "ulong" : "uint") + " index_t;\n";
        const md::Elem ce = ctx_->layout.elem();
        t += std::string("typedef ") + (ce == md::Elem::u8 ? "uchar" : ce == md::Elem::u16 ? "ushort" : "uint") + " celltype_t;\n";
        t += "#define Q " + std::to_string(q_n_) + "\n";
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

    std::string equilibrium_table() const {
        const std::uint64_t entries = static_cast<std::uint64_t>(q_n_) * n_pad_;
        std::string t = "CONSTANT float TURBOLBM_TEST_E[" + std::to_string(entries) + "] = {";
        for (std::uint64_t i = 0; i < entries; ++i) {
            if (i % 6u == 0u) t += "\n    ";
            t += hex_float(cfg_.storage.decoded(static_cast<float>(1u + i))) + (i + 1u < entries ? ", " : "");
        }
        t += "\n};\n";
        return t;
    }

    std::string equilibrium_stand_in() const {
        const std::string q = std::to_string(q_n_);
        return "static inline void f_feq_from_moments(const float rho, const float u[3], float feq[" + q + "]) {\n"
               "    for (int k = 0; k < " + q + "; k++) feq[k] = TURBOLBM_TEST_E[(uint)rho * " + q + "u + (uint)k];\n}\n";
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
        const std::string q = std::to_string(q_n_);
        const std::string load = gen_lines(&md::StreamingGenerator::emit_load);
        const std::string store = gen_lines(&md::StreamingGenerator::emit_store);
        const std::string fdecl = "    struct { float pop[" + q + "]; } f;\n";
        const std::string copy_out = "    for (uint k = 0u; k < " + q + "u; ++k) out[(ulong)k * N_PAD + n] = f.pop[k];\n";
        const std::string zero_out = "    if (!f_is_updated(celltype)) {\n        for (uint k = 0u; k < " + q + "u; ++k) out[(ulong)k * N_PAD + n] = 0.0f;\n        return;\n    }\n";
        std::string t;
        t += cell_head("t_step", "") + "    if (!f_is_updated(celltype)) return;\n" + fdecl + load + store + "}\n";
        t += cell_head("t_store_out", "") + "    if (!f_is_updated(celltype)) return;\n" + fdecl + load +
             "    f_store_out(n, xyz, parity_f, pop_f, fld_celltype, f.pop);\n}\n";
        t += cell_head("t_gather_in", ", GLOBAL float* restrict out") + fdecl + zero_out + load + copy_out + "}\n";
        t += cell_head("t_gather_out", ", GLOBAL float* restrict out") + fdecl + zero_out +
             "    f_load_out(n, xyz, parity_f, pop_f, fld_celltype, f.pop);\n" + copy_out + "}\n";
        t += cell_head("t_write_in", ", GLOBAL float* restrict val") +
             "    for (uint k = 0u; k < " + q + "u; ++k) f_write_in(n, xyz, k, parity_f, val[(ulong)k * N_PAD + n], pop_f);\n}\n";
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
        std::vector<float> zeros(q_n_ * n_pad_, 0.0f);
        queue_->write(*io_, 0, zeros.size() * 4, zeros.data()).wait();
        k.set("out", *io_);
        launch(k, owned_cells());
        std::vector<float> out(q_n_ * n_pad_);
        queue_->read(*io_, 0, out.size() * 4, out.data()).wait();
        return out;
    }

    RigConfig cfg_;
    std::uint32_t q_n_;
    be::Device& dev_;
    std::unique_ptr<turbolbm_test_7b::Ctx> ctx_;
    std::unique_ptr<be::Queue> queue_;
    std::unique_ptr<be::Program> prog_;
    struct Guard {
        std::string name;
        be::Buffer* buf;
        std::uint64_t size;
    };
    static constexpr std::uint64_t kGuardBytes = 4096;
    static constexpr std::uint8_t kGuardByte = 0xA5;
    std::vector<Guard> guards_;
    std::unique_ptr<be::Buffer> pop_, ct_, io_, list_, rho_, u_;
    std::uint64_t n_pad_ = 0, ct_bytes_ = 0;
    std::string source_;
};

inline LatticeRig& rig_for(const LatCase& oc, const Storage& s, bool with_init = false, md::InitFault fault = md::InitFault::none) {
    static std::map<std::string, std::unique_ptr<LatticeRig>> cache;
    if (!oc.lat->scalar && fault == md::InitFault::none) with_init = true;
    const auto& o = oc.block.owned;
    const std::string key = std::string(oc.lat->name) + "|" + std::to_string(o[0]) + "x" + std::to_string(o[1]) + "x" + std::to_string(o[2]) + "|" +
                            (oc.mode == md::WallMode::one_step ? "one_step|" : "implicit|") + s.label + (with_init ? "|init" : "|plain") +
                            (fault == md::InitFault::none ? "" : "|no_second_generation");
    auto& slot = cache[key];
    if (!slot) {
        RigConfig cfg;
        cfg.lat = oc.lat;
        cfg.block = oc.block;
        cfg.wall = oc.mode;
        cfg.storage = s;
        cfg.with_init = with_init;
        cfg.fault = fault;
        slot = std::make_unique<LatticeRig>(cfg);
    }
    return *slot;
}

inline std::string ts(unsigned t) { return std::to_string(t); }

template <class F>
void for_every_case(F&& body) {
    for (const LatInfo& l : turbolbm_test_m14b::kLattices)
        for (const std::string& group : turbolbm_test_m14b::case_names(l)) body(l, load_case(l, group));
}

}
