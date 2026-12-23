#pragma once

#include <doctest/doctest.h>

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstring>
#include <list>
#include <map>
#include <memory>
#include <random>
#include <string>
#include <utility>
#include <vector>

#include "backend/backend.hpp"
#include "l1_device.hpp"
#include "model/registry/celltype.hpp"
#include "pack_ref.hpp"
#include "reference/pair_rig.hpp"
#include "sim/core/driver.hpp"

namespace turbolbm_m22a {

namespace be = turbolbm::backend;
namespace sm = turbolbm::sim;

inline std::uint64_t round_up(std::uint64_t v, std::uint64_t m) { return (v + m - 1) / m * m; }

inline std::uint32_t elem_size(md::Elem e) { return md::elem_bytes(e); }

inline std::vector<std::uint8_t> to_bytes(const std::vector<std::uint32_t>& v, std::uint32_t eb) {
    std::vector<std::uint8_t> b(v.size() * eb);
    for (std::size_t i = 0; i < v.size(); ++i) std::memcpy(&b[i * eb], &v[i], eb);
    return b;
}
inline std::vector<std::uint32_t> from_bytes(const std::uint8_t* p, std::size_t n, std::uint32_t eb) {
    std::vector<std::uint32_t> v(n, 0u);
    for (std::size_t i = 0; i < n; ++i) std::memcpy(&v[i], p + i * eb, eb);
    return v;
}

inline std::array<std::vector<int>, 3> extents_for(int dim) {
    if (dim == 2) return {std::vector<int>{5, 3}, std::vector<int>{4, 3}, std::vector<int>{1}};
    return {std::vector<int>{4, 3}, std::vector<int>{3, 4}, std::vector<int>{3, 2}};
}

struct Fixture {
    std::string name;
    md::WallMode mode;
    md::Elem elem;
    Layout lay;
    std::vector<std::unique_ptr<sm::BuiltModel>> model;
    Fixture(const std::string& lattice, md::WallMode m, md::Elem e)
        : name(lattice), mode(m), elem(e), lay(turbolbm::lattice(lattice), extents_for(turbolbm::lattice(lattice).dim), 1) {
        for (int b = 0; b < lay.count(); ++b) {
            md::ModelConfig cfg = turbolbm_m13b::config_of(turbolbm_m13b::Row{turbolbm_m13b::lat_spec(lattice), turbolbm_m13b::Coll::srt, e, m}, "streaming.inplace");
            cfg.block = lay.geometry(b);
            model.push_back(std::make_unique<sm::BuiltModel>(sm::build_model(be::test_device(), turbolbm_m13b::modules(), cfg)));
        }
    }
    bool one_step() const { return mode == md::WallMode::one_step; }
    std::uint32_t ct_bytes() const { return md::elem_bytes(model[0]->registry.celltypes.elem()); }
    std::string label() const { return name + (one_step() ? " one_step " : " implicit ") + (elem == md::Elem::f32 ? "f32" : "f16s"); }
};

inline Fixture& fixture(const std::string& lattice, md::WallMode m, md::Elem e) {
    static std::list<std::pair<std::string, std::unique_ptr<Fixture>>> cache;
    const std::string key = lattice + (m == md::WallMode::one_step ? "|one_step|" : "|implicit|") + (e == md::Elem::f32 ? "f32" : "f16s");
    for (auto it = cache.begin(); it != cache.end(); ++it)
        if (it->first == key) {
            cache.splice(cache.begin(), cache, it);
            return *cache.front().second;
        }
    while (cache.size() >= 2) cache.pop_back();
    cache.emplace_front(key, std::make_unique<Fixture>(lattice, m, e));
    return *cache.front().second;
}

struct Setup {
    State st;
    std::vector<std::vector<std::uint32_t>> word;
};

inline Setup make_setup(const Fixture& f, std::uint64_t seed, unsigned wall_percent = 30) {
    const Layout& L = f.lay;
    const md::ModelRegistry& reg = f.model[0]->registry;
    const md::BitGroup* kind = reg.celltypes.find("kind");
    REQUIRE(kind != nullptr);
    const std::uint32_t bits = reg.celltypes.bits_used();
    const std::uint32_t all = bits >= 32 ? 0xFFFFFFFFu : ((1u << bits) - 1u);
    const std::uint32_t wall_codes[3] = {kind->code("wall"), kind->code("moving_wall"), kind->code("pressure")};
    std::mt19937_64 rng(seed);
    std::vector<std::uint32_t> g(static_cast<std::size_t>(L.G[0]) * static_cast<std::size_t>(L.G[1]) * static_cast<std::size_t>(L.G[2]));
    for (auto& w : g) {
        const bool wall = rng() % 100u < wall_percent;
        w = (static_cast<std::uint32_t>(rng()) & all & ~kind->mask()) | (wall ? wall_codes[rng() % 3u] : kind->code("fluid"));
    }
    Setup s;
    for (int b = 0; b < L.count(); ++b) {
        const Layout::Blk& k = L.blk[static_cast<std::size_t>(b)];
        std::vector<std::uint32_t> w(k.cells);
        std::vector<std::uint8_t> wall(k.cells);
        L.each_padded(k, [&](const std::array<int, 3>& p) {
            const std::array<int, 3> q = L.global_of(k, p);
            const std::uint32_t word = g[static_cast<std::size_t>(q[0]) + static_cast<std::size_t>(L.G[0]) * (static_cast<std::size_t>(q[1]) + static_cast<std::size_t>(L.G[1]) * static_cast<std::size_t>(q[2]))];
            const std::uint64_t n = L.pidx(k, p);
            w[n] = word;
            wall[n] = md::is_wall_like(reg.kinds.at(0), reg.celltypes, word) ? 1 : 0;
        });
        std::vector<std::uint32_t> slot(static_cast<std::size_t>(L.lat->q) * k.cells);
        for (auto& v : slot) v = random_element(rng, f.elem == md::Elem::f16s);
        s.word.push_back(std::move(w));
        s.st.wall.push_back(std::move(wall));
        s.st.slot.push_back(std::move(slot));
    }
    return s;
}

inline std::unique_ptr<be::Buffer> upload(be::Queue& q, const std::vector<std::uint8_t>& bytes) {
    std::unique_ptr<be::Buffer> b = be::test_device().allocate(be::BufferDesc{static_cast<std::uint64_t>(bytes.size())});
    q.write(*b, 0, bytes.size(), bytes.data()).wait();
    return b;
}
inline std::vector<std::uint8_t> download(be::Queue& q, be::Buffer& b) {
    std::vector<std::uint8_t> bytes(b.size());
    q.read(b, 0, bytes.size(), bytes.data()).wait();
    return bytes;
}
inline void launch_n(be::Queue& q, be::Kernel& k, std::uint64_t n) {
    be::Launch l;
    l.dims = 1;
    l.local = {64, 1, 1};
    l.global = {round_up(n == 0 ? 1 : n, 64), 1, 1};
    q.launch(k, l).wait();
    q.finish();
}

constexpr std::uint64_t kMsgOffset = 32;
constexpr std::uint64_t kMsgTail = 32;
constexpr std::uint8_t kSentinel = 0xA5;

struct Message {
    int from = 0, to = 0;
    Off o{};
    std::uint64_t entries = 0;
    std::vector<std::uint8_t> bytes;
};

struct Outcome {
    std::size_t messages = 0;
    std::size_t entry_total = 0;
    std::size_t message_mismatch = 0;
    std::size_t sentinel_damage = 0;
    std::size_t slot_mismatch = 0;
    std::size_t changed_by_reference = 0;
    std::size_t skipped_entries = 0;
    std::size_t first_bad_block = 0, first_bad_slot = 0;
};

inline Outcome run_ddf_exchange(Fixture& f, const Setup& s, unsigned Pn, unsigned pack_parity, unsigned unpack_parity, std::uint64_t shuffle_seed) {
    const Layout& L = f.lay;
    const std::uint32_t eb = elem_size(f.elem);
    const bool one_step = f.one_step();
    std::unique_ptr<be::Queue> q = be::test_device().queue();
    std::vector<std::unique_ptr<be::Buffer>> pop, ct;
    for (int b = 0; b < L.count(); ++b) {
        pop.push_back(upload(*q, to_bytes(s.st.slot[static_cast<std::size_t>(b)], eb)));
        ct.push_back(upload(*q, to_bytes(s.word[static_cast<std::size_t>(b)], f.ct_bytes())));
    }
    Outcome out;
    std::vector<Message> msgs;
    for (int b = 0; b < L.count(); ++b)
        for (const Off& o : L.offsets()) {
            const std::vector<std::uint32_t> ref = ref_message(L, b, o, s.st, one_step, Pn);
            if (ref.empty()) continue;
            Message m;
            m.from = b;
            m.o = o;
            m.to = L.neighbour(b, o);
            m.entries = ref.size();
            for (std::uint32_t v : ref) out.skipped_entries += v == 0u ? 1u : 0u;
            const std::uint64_t total = kMsgOffset + m.entries * eb + kMsgTail;
            std::unique_ptr<be::Buffer> msg = upload(*q, std::vector<std::uint8_t>(total, kSentinel));
            be::Kernel& kern = f.model[static_cast<std::size_t>(b)]->program->kernel("xpack_f");
            kern.set("msg", *msg);
            kern.set("msg_off", static_cast<std::uint64_t>(kMsgOffset));
            kern.set("code", static_cast<std::uint32_t>(code_of(o)));
            kern.set("pop_f", *pop[static_cast<std::size_t>(b)]);
            kern.set("fld_celltype", *ct[static_cast<std::size_t>(b)]);
            kern.set("parity_f", static_cast<std::uint32_t>(pack_parity));
            launch_n(*q, kern, m.entries);
            m.bytes = download(*q, *msg);
            const std::vector<std::uint32_t> got = from_bytes(m.bytes.data() + kMsgOffset, m.entries, eb);
            for (std::size_t i = 0; i < ref.size(); ++i) out.message_mismatch += got[i] != ref[i] ? 1u : 0u;
            for (std::size_t i = 0; i < kMsgOffset; ++i) out.sentinel_damage += m.bytes[i] != kSentinel ? 1u : 0u;
            for (std::size_t i = kMsgOffset + m.entries * eb; i < total; ++i) out.sentinel_damage += m.bytes[i] != kSentinel ? 1u : 0u;
            out.entry_total += m.entries;
            msgs.push_back(std::move(m));
        }
    out.messages = msgs.size();
    std::mt19937_64 rng(shuffle_seed);
    std::shuffle(msgs.begin(), msgs.end(), rng);
    for (const Message& m : msgs) {
        std::unique_ptr<be::Buffer> msg = upload(*q, m.bytes);
        be::Kernel& kern = f.model[static_cast<std::size_t>(m.to)]->program->kernel("xunpack_f");
        kern.set("msg", *msg);
        kern.set("msg_off", static_cast<std::uint64_t>(kMsgOffset));
        kern.set("code", static_cast<std::uint32_t>(code_of(neg(m.o))));
        kern.set("pop_f", *pop[static_cast<std::size_t>(m.to)]);
        kern.set("fld_celltype", *ct[static_cast<std::size_t>(m.to)]);
        kern.set("parity_f", static_cast<std::uint32_t>(unpack_parity));
        launch_n(*q, kern, m.entries);
    }
    const State expect = apply_transfers(L, s.st, cut_links(L), one_step, Pn);
    bool first = true;
    for (int b = 0; b < L.count(); ++b) {
        const std::vector<std::uint8_t> bytes = download(*q, *pop[static_cast<std::size_t>(b)]);
        const std::vector<std::uint32_t> dev = from_bytes(bytes.data(), expect.slot[static_cast<std::size_t>(b)].size(), eb);
        const auto& want = expect.slot[static_cast<std::size_t>(b)];
        const auto& init = s.st.slot[static_cast<std::size_t>(b)];
        REQUIRE(dev.size() == want.size());
        for (std::size_t i = 0; i < dev.size(); ++i) {
            if (dev[i] != want[i]) {
                if (first) {
                    out.first_bad_block = static_cast<std::size_t>(b);
                    out.first_bad_slot = i;
                    first = false;
                }
                ++out.slot_mismatch;
            }
            if (want[i] != init[i]) ++out.changed_by_reference;
        }
    }
    return out;
}

struct FieldOutcome {
    std::size_t messages = 0;
    std::size_t message_mismatch = 0, sentinel_damage = 0, cell_mismatch = 0, changed_by_reference = 0, ghost_cells = 0;
};

inline FieldOutcome run_read_exchange(Fixture& f, const std::string& name, std::uint64_t seed) {
    const Layout& L = f.lay;
    const md::FieldSpec* spec = f.model[0]->registry.fields.find(name);
    REQUIRE(spec != nullptr);
    REQUIRE(spec->halo == md::HaloMode::read);
    const int shape = shape_index(spec->halo_shape);
    const std::uint32_t comps = spec->components;
    const std::uint32_t eb = md::elem_bytes(spec->elem);
    const bool is_ct = name == "celltype";
    std::mt19937_64 rng(seed);
    std::vector<std::vector<std::uint32_t>> data;
    for (int b = 0; b < L.count(); ++b) {
        std::vector<std::uint32_t> v(static_cast<std::size_t>(comps) * L.blk[static_cast<std::size_t>(b)].cells);
        for (auto& x : v) x = is_ct ? static_cast<std::uint32_t>(rng()) & (eb >= 4 ? 0xFFFFFFFFu : ((1u << (8u * eb)) - 1u)) : random_element(rng, false);
        data.push_back(std::move(v));
    }
    std::unique_ptr<be::Queue> q = be::test_device().queue();
    std::vector<std::unique_ptr<be::Buffer>> buf;
    for (int b = 0; b < L.count(); ++b) buf.push_back(upload(*q, to_bytes(data[static_cast<std::size_t>(b)], eb)));
    FieldOutcome out;
    struct Msg {
        int to;
        Off o;
        std::uint64_t entries;
        std::vector<std::uint8_t> bytes;
    };
    std::vector<Msg> msgs;
    for (int b = 0; b < L.count(); ++b)
        for (const Off& o : L.offsets()) {
            if (!in_shape(shape, o)) continue;
            const Layout::Blk& k = L.blk[static_cast<std::size_t>(b)];
            const std::vector<std::array<int, 3>> cells = L.send_cells(k, o);
            std::vector<std::uint32_t> ref;
            for (std::uint32_t c = 0; c < comps; ++c)
                for (const auto& p : cells) ref.push_back(data[static_cast<std::size_t>(b)][static_cast<std::size_t>(c) * k.cells + L.pidx(k, p)]);
            const std::uint64_t total = kMsgOffset + ref.size() * eb + kMsgTail;
            std::unique_ptr<be::Buffer> msg = upload(*q, std::vector<std::uint8_t>(total, kSentinel));
            be::Kernel& kern = f.model[static_cast<std::size_t>(b)]->program->kernel("xpack_" + name);
            kern.set("msg", *msg);
            kern.set("msg_off", static_cast<std::uint64_t>(kMsgOffset));
            kern.set("code", static_cast<std::uint32_t>(code_of(o)));
            kern.set("fld_" + name, *buf[static_cast<std::size_t>(b)]);
            launch_n(*q, kern, ref.size());
            Msg m{L.neighbour(b, o), o, ref.size(), download(*q, *msg)};
            const std::vector<std::uint32_t> got = from_bytes(m.bytes.data() + kMsgOffset, ref.size(), eb);
            for (std::size_t i = 0; i < ref.size(); ++i) out.message_mismatch += got[i] != ref[i] ? 1u : 0u;
            for (std::size_t i = 0; i < kMsgOffset; ++i) out.sentinel_damage += m.bytes[i] != kSentinel ? 1u : 0u;
            for (std::size_t i = kMsgOffset + ref.size() * eb; i < total; ++i) out.sentinel_damage += m.bytes[i] != kSentinel ? 1u : 0u;
            msgs.push_back(std::move(m));
        }
    out.messages = msgs.size();
    std::mt19937_64 shuffle_rng(seed ^ 0x9E3779B97F4A7C15ull);
    std::shuffle(msgs.begin(), msgs.end(), shuffle_rng);
    for (const Msg& m : msgs) {
        std::unique_ptr<be::Buffer> msg = upload(*q, m.bytes);
        be::Kernel& kern = f.model[static_cast<std::size_t>(m.to)]->program->kernel("xunpack_" + name);
        kern.set("msg", *msg);
        kern.set("msg_off", static_cast<std::uint64_t>(kMsgOffset));
        kern.set("code", static_cast<std::uint32_t>(code_of(neg(m.o))));
        kern.set("fld_" + name, *buf[static_cast<std::size_t>(m.to)]);
        launch_n(*q, kern, m.entries);
    }
    for (int b = 0; b < L.count(); ++b) {
        const Layout::Blk& k = L.blk[static_cast<std::size_t>(b)];
        std::vector<std::uint32_t> want = data[static_cast<std::size_t>(b)];
        L.each_padded(k, [&](const std::array<int, 3>& p) {
            const Off cat = L.category(k, p);
            if (order_of(cat) == 0 || !in_shape(shape, cat)) return;
            const std::array<int, 3> g = L.global_of(k, p);
            const int z = L.owner_of(g);
            const Layout::Blk& kz = L.blk[static_cast<std::size_t>(z)];
            const std::uint64_t src = L.pidx(kz, L.owned_pos(kz, g)), dst = L.pidx(k, p);
            for (std::uint32_t c = 0; c < comps; ++c) want[static_cast<std::size_t>(c) * k.cells + dst] = data[static_cast<std::size_t>(z)][static_cast<std::size_t>(c) * kz.cells + src];
            ++out.ghost_cells;
        });
        const std::vector<std::uint8_t> bytes = download(*q, *buf[static_cast<std::size_t>(b)]);
        const std::vector<std::uint32_t> dev = from_bytes(bytes.data(), want.size(), eb);
        for (std::size_t i = 0; i < want.size(); ++i) {
            out.cell_mismatch += dev[i] != want[i] ? 1u : 0u;
            out.changed_by_reference += want[i] != data[static_cast<std::size_t>(b)][i] ? 1u : 0u;
        }
    }
    return out;
}

}
