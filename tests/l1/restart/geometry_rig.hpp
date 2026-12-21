#pragma once

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <random>
#include <string>
#include <utility>
#include <vector>

#include "model/gen_streaming/addressing.hpp"
#include "restart/restart_rig.hpp"

namespace turbolbm_m18 {

inline std::vector<Row> geometry_rows(md::WallMode mode) {
    std::vector<Row> rows;
    const auto add = [&](const char* lat, md::Elem storage) { rows.push_back(Row{lat_spec(lat), Coll::srt, storage, mode}); };
    if (mode == md::WallMode::one_step) {
        add("d2q9", md::Elem::f16c);
        add("d3q15", md::Elem::f32);
        add("d3q19", md::Elem::f32);
        add("d3q27", md::Elem::f32);
    } else {
        add("d2q9", md::Elem::f16c);
        add("d3q15", md::Elem::f32);
        add("d3q19", md::Elem::f16s);
        add("d3q27", md::Elem::f32);
    }
    return rows;
}

using Kinds = std::vector<Kind>;

inline HostState with_kinds(const HostState& hs, const Kinds& kinds) {
    HostState h = hs;
    REQUIRE(kinds.size() == h.kind.size());
    h.kind = kinds;
    return h;
}

inline bool wall_adjacent_tag(const HostState& hs, std::uint64_t n) {
    if (!hs.updated(n)) return false;
    for (int k = 1; k < hs.L->q; ++k)
        if (hs.wall_link(n, k)) return true;
    return false;
}

inline std::size_t celltype_width(const Side& s) { return md::elem_bytes(s.built->registry.celltypes.elem()); }

inline std::vector<std::byte> words_of(const Side& s, const Kinds& kinds, const HostState* tag_state = nullptr) {
    const md::CelltypeLayout& layout = s.built->registry.celltypes;
    const md::BitGroup* kind = layout.find("kind");
    REQUIRE(kind != nullptr);
    const md::BitGroup* tag = layout.find("wall_adjacent");
    const std::size_t w = celltype_width(s);
    std::vector<std::byte> out(kinds.size() * w);
    for (std::size_t n = 0; n < kinds.size(); ++n) {
        std::uint32_t word = kind->code(kind_name(kinds[n]));
        if (tag != nullptr && tag_state != nullptr && wall_adjacent_tag(*tag_state, n)) word |= tag->mask();
        std::memcpy(&out[n * w], &word, w);
    }
    return out;
}

inline std::vector<std::uint64_t> newly_updated(const HostState& before, const HostState& after) {
    std::vector<std::uint64_t> cells;
    for (std::uint64_t n = 0; n < before.n_cells; ++n)
        if (!before.updated(n) && after.updated(n)) cells.push_back(n);
    return cells;
}

inline std::vector<float> weight_values(const turbolbm::Lattice& lat, std::size_t cells) {
    std::vector<float> v;
    v.reserve(cells * static_cast<std::size_t>(lat.q));
    for (std::size_t i = 0; i < cells; ++i)
        for (int k = 0; k < lat.q; ++k) v.push_back(static_cast<float>(lat.w[static_cast<std::size_t>(k)] * (0.01 + 0.001 * static_cast<double>(k))));
    return v;
}

inline bool near_kind(const HostState& hs, std::uint64_t n, bool want_wall_like) {
    for (int k = 1; k < hs.L->q; ++k)
        if (hs.wall_link(n, k) == want_wall_like) return true;
    return false;
}

inline Kinds one_fluid_to_wall(const HostState& hs) {
    for (std::uint64_t n = 0; n < hs.n_cells; ++n)
        if (hs.updated(n) && near_kind(hs, n, true)) {
            Kinds k = hs.kind;
            k[n] = Kind::wall;
            return k;
        }
    FAIL("no fluid cell with a wall-like neighbour");
    return hs.kind;
}

inline Kinds one_wall_to_fluid(const HostState& hs) {
    for (std::uint64_t n = 0; n < hs.n_cells; ++n)
        if (hs.kind[n] == Kind::wall && near_kind(hs, n, false)) {
            Kinds k = hs.kind;
            k[n] = Kind::fluid;
            return k;
        }
    FAIL("no wall cell with a fluid neighbour");
    return hs.kind;
}

inline Kinds random_flips(const HostState& hs, double fraction, std::uint32_t seed, bool walls_only) {
    std::mt19937 g(seed);
    Kinds k = hs.kind;
    for (std::uint64_t n = 0; n < hs.n_cells; ++n) {
        if (hs.kind[n] != Kind::fluid && hs.kind[n] != Kind::wall) continue;
        if (walls_only && hs.kind[n] != Kind::wall) continue;
        if (turbolbm_m09b::uniform(g) < fraction) k[n] = hs.kind[n] == Kind::fluid ? Kind::wall : Kind::fluid;
    }
    return k;
}

inline Kinds only_to_wall(const HostState& hs, std::size_t fluid_cells) {
    Kinds k = hs.kind;
    std::size_t done = 0;
    for (std::uint64_t n = 0; n < hs.n_cells && done < fluid_cells; ++n)
        if (hs.updated(n) && near_kind(hs, n, true)) {
            k[n] = Kind::wall;
            ++done;
        }
    REQUIRE(done == fluid_cells);
    return k;
}

inline Kinds flips_and_isolated(const HostState& hs, std::uint32_t seed) {
    Kinds k = random_flips(hs, 0.12, seed, false);
    std::vector<char> touched(hs.n_cells, 0);
    for (std::uint64_t n = 0; n < hs.n_cells; ++n) touched[n] = k[n] != hs.kind[n] ? 1 : 0;
    const auto stencil_free = [&](std::uint64_t n) {
        if (touched[n] != 0) return false;
        for (int j = 1; j < hs.L->q; ++j)
            if (touched[md::neighbour_index(hs.block, *hs.L, n, j)] != 0) return false;
        return true;
    };
    bool fluid_done = false, wall_done = false;
    for (std::uint64_t n = 0; n < hs.n_cells && !(fluid_done && wall_done); ++n) {
        if (!fluid_done && hs.updated(n) && near_kind(hs, n, true) && stencil_free(n)) {
            k[n] = Kind::wall;
            touched[n] = 1;
            fluid_done = true;
        } else if (!wall_done && hs.kind[n] == Kind::wall && near_kind(hs, n, false) && stencil_free(n)) {
            k[n] = Kind::fluid;
            touched[n] = 1;
            wall_done = true;
        }
    }
    REQUIRE(fluid_done);
    REQUIRE(wall_done);
    return k;
}

inline std::uint32_t pool_pattern(md::Elem storage, std::size_t i) {
    if (storage == md::Elem::f32) {
        REQUIRE(i + 1 < (1u << 24));
        return bits_of(static_cast<float>(i + 1));
    }
    const std::vector<std::uint16_t>& u = unique_patterns(storage);
    REQUIRE(i < u.size());
    return u[i];
}

inline std::vector<std::uint32_t> patterns_of(const std::vector<std::byte>& raw, std::size_t eb) {
    std::vector<std::uint32_t> p(raw.size() / eb);
    for (std::size_t i = 0; i < p.size(); ++i) p[i] = turbolbm_m13b::pattern_at(raw, i, eb);
    return p;
}

inline std::vector<std::byte> bytes_of_patterns(const std::vector<std::uint32_t>& p, std::size_t eb) {
    std::vector<std::byte> raw(p.size() * eb);
    for (std::size_t i = 0; i < p.size(); ++i) std::memcpy(&raw[i * eb], &p[i], eb);
    return raw;
}

inline std::size_t silent_diff(const std::vector<std::uint32_t>& a, const std::vector<std::uint32_t>& b) {
    if (a.size() != b.size()) return a.size() + b.size() + 1;
    std::size_t d = 0;
    for (std::size_t i = 0; i < a.size(); ++i) d += a[i] != b[i] ? 1u : 0u;
    return d;
}
inline std::size_t silent_diff(const std::vector<float>& a, const std::vector<float>& b) { return trace_diff_count(Trace{a}, Trace{b}); }

struct SlotExpectation {
    std::vector<std::uint32_t> raw;
    std::size_t refile_links = 0;
};

inline SlotExpectation expected_slots(md::WallMode mode, bool two_array, const HostState& h0, const HostState& h1, std::uint64_t t, const std::vector<std::uint32_t>& start,
                                      const std::vector<std::uint64_t>& cells, const std::function<std::uint32_t(std::size_t, int)>& act, bool wide = false) {
    const turbolbm::Lattice& L = *h0.L;
    const md::BlockGeometry& g = h0.block;
    const std::uint64_t N = h0.n_cells;
    const int q = L.q;
    const unsigned P = static_cast<unsigned>(t & 1u), p = 1u - P;
    SlotExpectation e;
    e.raw = start;
    if (two_array) {
        REQUIRE(start.size() == 2u * static_cast<std::size_t>(q) * N);
        for (std::size_t a = 0; a < cells.size(); ++a)
            for (int k = 0; k < q; ++k) e.raw[P * static_cast<std::uint64_t>(q) * N + static_cast<std::uint64_t>(k) * N + cells[a]] = act(a, k);
        return e;
    }
    REQUIRE(start.size() == static_cast<std::size_t>(q) * N);
    if (mode == md::WallMode::one_step) {
        for (std::uint64_t m = 0; m < N; ++m)
            for (int k = 1; k < q; k += 2) {
                REQUIRE(L.opp[static_cast<std::size_t>(k)] == k + 1);
                const std::uint64_t u = md::neighbour_index(g, L, m, k + 1);
                const bool w0 = h0.wall_like(m), w1 = h1.wall_like(m), v0 = h0.wall_like(u), v1 = h1.wall_like(u);
                int code = -1;
                if (w0 != w1 && !v0 && (wide || !v1)) code = w1 ? 0 : 1;
                else if (v0 != v1 && !w0 && (wide || !w1)) code = v1 ? 2 : 3;
                if (code < 0) continue;
                const md::SlotCopy c = md::refile_addresses(g, m, k, p, static_cast<md::RefileChange>(code));
                e.raw[c.dst] = start[c.src];
                ++e.refile_links;
            }
    }
    for (std::size_t a = 0; a < cells.size(); ++a)
        for (int k = 0; k < q; ++k) e.raw[md::store_address(g, L, mode, cells[a], k, p, k > 0 && h1.wall_link(cells[a], k))] = act(a, k);
    return e;
}

inline std::unique_ptr<Side> make_side_fault(const Case& c, sm::GeometryFault fault) {
    std::unique_ptr<Side> s = make_side(c);
    if (fault == sm::GeometryFault::none) return s;
    s->drv.reset();
    sm::DriverOptions o;
    o.geometry_fault = fault;
    s->drv = std::make_unique<sm::Driver>(be::test_device(), *s->built, sm::prototype_schedule(s->built->source, s->built->active, s->built->config), o);
    return s;
}

inline void change(Side& s, const HostState& to, const std::vector<std::uint64_t>& cells, const std::vector<float>& values) {
    std::vector<sm::Activation> acts;
    if (!cells.empty()) acts.push_back(sm::Activation{"f", cells, values});
    s.drv->change_cells(words_of(s, to.kind), acts);
}

struct Event {
    std::uint64_t t = 0;
    Kinds to;
    std::string what;
};

inline std::vector<Event> events_one_step(const HostState& hs0) {
    std::vector<Event> ev;
    HostState cur = hs0;
    ev.push_back({4, one_fluid_to_wall(cur), "one fluid cell to wall"});
    cur = with_kinds(cur, ev.back().to);
    ev.push_back({7, one_wall_to_fluid(cur), "one wall cell to fluid"});
    cur = with_kinds(cur, ev.back().to);
    ev.push_back({8, random_flips(cur, 0.12, 20261119, false), "12 % of the fluid and wall cells flip"});
    return ev;
}

inline std::vector<Event> events_implicit(const HostState& hs0) {
    std::vector<Event> ev;
    HostState cur = hs0;
    ev.push_back({7, one_wall_to_fluid(cur), "one wall cell to fluid"});
    cur = with_kinds(cur, ev.back().to);
    ev.push_back({8, random_flips(cur, 0.12, 20261119, true), "12 % of the wall cells become fluid"});
    return ev;
}

class GeoRun {
public:
    GeoRun(const Row& row, const HostState& hs0, sm::GeometryFault fault = sm::GeometryFault::none) : cur_(hs0) {
        Case cp;
        cp.row = row;
        cp.module = kInplace;
        prod_ = make_side_fault(cp, fault);
        Case cr = cp;
        cr.module = kTwoArray;
        ref_ = make_side(cr);
        prod_->load(hs0);
        ref_->load(hs0);
        prod_->drv->setup();
        ref_->drv->setup();
    }
    std::uint64_t time() const { return t_; }
    void step() {
        prod_->drv->run(1, "lean");
        ref_->drv->run(1, "lean");
        ++t_;
    }
    std::size_t views_diff(bool quiet) {
        INFO("time " << t_);
        std::size_t d = 0;
        const std::vector<float> ia = prod_->drv->incoming("f"), ib = ref_->drv->incoming("f");
        const std::vector<float> oa = prod_->drv->outgoing("f"), ob = ref_->drv->outgoing("f");
        if (quiet) return silent_diff(ia, ib) + silent_diff(oa, ob);
        {
            INFO("incoming view");
            d += differing(ia, ib);
        }
        {
            INFO("outgoing view");
            d += differing(oa, ob);
        }
        return d;
    }
    void apply(const Event& e) {
        const HostState next = with_kinds(cur_, e.to);
        const std::vector<std::uint64_t> cells = newly_updated(cur_, next);
        const std::vector<float> values = weight_values(*cur_.L, cells.size());
        change(*prod_, next, cells, values);
        change(*ref_, next, cells, values);
        cur_ = next;
    }
    std::size_t writing_diff(bool quiet) {
        prod_->drv->run(1, "writing");
        ref_->drv->run(1, "writing");
        ++t_;
        const std::vector<float> ra = turbolbm_m09b::floats_of(prod_->drv->read_field("rho")), rb = turbolbm_m09b::floats_of(ref_->drv->read_field("rho"));
        const std::vector<float> ua = turbolbm_m09b::floats_of(prod_->drv->read_field("u")), ub = turbolbm_m09b::floats_of(ref_->drv->read_field("u"));
        if (quiet) return silent_diff(ra, rb) + silent_diff(ua, ub);
        INFO("rho after the writing step");
        std::size_t d = differing(ra, rb);
        INFO("u after the writing step");
        d += differing(ua, ub);
        return d;
    }

private:
    std::unique_ptr<Side> prod_, ref_;
    HostState cur_;
    std::uint64_t t_ = 0;
};

inline std::size_t run_geometry_script(GeoRun& g, const std::vector<Event>& events, std::uint64_t t_end, bool quiet) {
    std::size_t d = g.views_diff(quiet);
    std::size_t next = 0;
    while (g.time() < t_end) {
        while (next < events.size() && events[next].t == g.time()) {
            INFO("change at t = " << g.time() << ": " << events[next].what);
            g.apply(events[next++]);
            d += g.views_diff(quiet);
        }
        g.step();
        d += g.views_diff(quiet);
    }
    d += g.writing_diff(quiet);
    return d;
}

}
