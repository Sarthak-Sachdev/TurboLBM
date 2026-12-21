#include <doctest/doctest.h>

#include <array>
#include <cstdint>
#include <cmath>
#include <cstring>
#include <limits>
#include <memory>
#include <string>
#include <vector>

#include "matrix/row_rig.hpp"
#include "sparse/m17a_rig.hpp"

using namespace turbolbm_l2;

namespace {

class SparseSide {
public:
    explicit SparseSide(const char* streaming)
        : tmp_("m112c"),
          reg_(make_registry(tmp_)),
          built_(sm::build_model(be::test_device(), reg_, make_config(streaming))),
          drv_(be::test_device(), built_, turbolbm_m12b::computed_schedule(reg_, built_), sm::DriverOptions{}) {
        note_program(built_);
    }
    sm::Driver& driver() { return drv_; }
    std::size_t cells() const { return 12u * 10u * 8u; }

    void load(const turbolbm_m17a_l1::Geo& g, const turbolbm_m17a_l1::Initial& s) {
        const md::CelltypeLayout& layout = built_.registry.celltypes;
        const std::size_t w = md::elem_bytes(layout.elem());
        const std::uint32_t wall = layout.find("kind")->code("wall");
        std::vector<std::byte> ct(cells() * w);
        for (std::size_t n = 0; n < cells(); ++n) {
            const std::uint32_t word = g.wall[n] != 0 ? wall : 0u;
            std::memcpy(&ct[n * w], &word, w);
        }
        drv_.write_field("celltype", ct);
        drv_.write_field("rho", turbolbm_m17a_l1::bytes_of(s.rho));
        drv_.write_field("u", turbolbm_m17a_l1::bytes_of(s.u));
        if (built_.registry.fields.find("found") != nullptr) drv_.write_field("found", turbolbm_m17a_l1::bytes_of(std::vector<float>(cells(), -1.0f)));
    }

private:
    static md::ModuleRegistry make_registry(const turbolbm_m17a::TempTree& t) {
        md::ModuleRegistry reg;
        reg.load_tree(turbolbm_m08::modules_root());
        turbolbm_m17a::add_test_modules(reg, t, true, true, false);
        return reg;
    }
    static md::ModelConfig make_config(const char* streaming) {
        md::ModelConfig cfg = turbolbm_m17a::config("d3q19", {12, 10, 8}, {"test.sparse", "test.sparse_copy"}, md::WallMode::implicit, md::Elem::f32);
        cfg.modules[1] = streaming;
        return cfg;
    }
    turbolbm_m17a::TempTree tmp_;
    md::ModuleRegistry reg_;
    sm::BuiltModel built_;
    sm::Driver drv_;
};

turbolbm_m17d::Expected mirror_7c(const m13::HostState& hs, const std::vector<float>& incoming, bool local, bool with_c, const std::array<float, 3>& F) {
    namespace c = turbolbm_m17c;
    const turbolbm::Lattice& lat = *hs.L;
    const std::size_t N = static_cast<std::size_t>(hs.n_cells);
    const std::vector<std::uint8_t> adjacent = c::moving_adjacent_brute(hs);
    turbolbm_m17d::Expected e;
    e.rho.assign(N, 0.0f);
    e.u.assign(3 * N, 0.0f);
    e.d_term.assign(3 * N, 0.0f);
    e.e_term.assign(3 * N, 0.0f);
    e.linked.assign(N, 0u);
    for (std::uint64_t n = 0; n < hs.n_cells; ++n) {
        if (hs.kind[n] != m13::Kind::fluid) continue;
        float pop[27];
        for (int k = 0; k < lat.q; ++k) pop[k] = incoming[static_cast<std::size_t>(k) * N + static_cast<std::size_t>(n)];
        if (adjacent[n] != 0 && with_c) {
            const float rho_w = local ? c::wall_density(lat, pop) : 1.0f;
            bool moving[27] = {};
            float uw[27][3] = {};
            for (int k = 1; k < lat.q; ++k) {
                const std::uint64_t y = md::neighbour_index(hs.block, lat, n, c::opp(lat, k));
                moving[k] = hs.kind[y] == m13::Kind::moving_wall;
                for (int a = 0; a < 3; ++a) uw[k][a] = hs.u[static_cast<std::size_t>(a) * N + static_cast<std::size_t>(y)];
            }
            c::moving_wall(lat, local, rho_w, moving, uw, pop);
        }
        float rho, j[3], u[3], dt[3], et[3];
        c::moments(lat, pop, rho, j);
        c::velocity(j, rho, F.data(), u, dt, et);
        e.rho[static_cast<std::size_t>(n)] = rho;
        for (int a = 0; a < 3; ++a) {
            const std::size_t at = static_cast<std::size_t>(a) * N + static_cast<std::size_t>(n);
            e.u[at] = u[a];
            e.d_term[at] = dt[a];
            e.e_term[at] = et[a];
        }
    }
    return e;
}

std::size_t mirrors_differ(const m13::HostState& hs, const turbolbm_m17d::Expected& a, const turbolbm_m17d::Expected& b) {
    const std::size_t N = static_cast<std::size_t>(hs.n_cells);
    std::size_t bad = 0;
    for (std::size_t n = 0; n < N; ++n) {
        if (hs.kind[n] != m13::Kind::fluid) continue;
        bool d = turbolbm_m17c::bits(a.rho[n]) != turbolbm_m17c::bits(b.rho[n]);
        for (int k = 0; k < hs.L->dim; ++k) {
            const std::size_t at = static_cast<std::size_t>(k) * N + n;
            d = d || turbolbm_m17c::bits(a.u[at]) != turbolbm_m17c::bits(b.u[at]) || turbolbm_m17c::bits(a.d_term[at]) != turbolbm_m17c::bits(b.d_term[at]) || turbolbm_m17c::bits(a.e_term[at]) != turbolbm_m17c::bits(b.e_term[at]);
        }
        bad += d ? 1u : 0u;
    }
    return bad;
}

}

TEST_CASE("payload in implicit mode: raw restart of a checkpointed sparse field, D3Q19 f32, both generators, rewind, parity control") {
    const std::array<std::uint32_t, 3> owned{12, 10, 8};
    const std::vector<turbolbm_m17a_l1::Geo> geos = turbolbm_m17a_l1::geometries("d3q19", owned);
    const turbolbm_m17a_l1::Geo& geo = geos.back();
    const turbolbm_m17a_l1::Initial init = turbolbm_m17a_l1::random_initial(12u * 10u * 8u, 3, 20261118);
    std::size_t gi = 0;
    for (const char* streaming : {"streaming.inplace", "streaming.two_array"}) {
        const std::uint64_t t0 = 5u + static_cast<std::uint64_t>(gi % 2u);
        ++gi;
        INFO("implicit " << std::string(streaming) << " with the checkpointed payload probe, t0 = " << t0);
        SparseSide s(streaming);
        s.load(geo, init);
        s.driver().setup();
        s.driver().run(t0, "lean");
        const sm::RawState state = s.driver().raw_state();
        REQUIRE(state.step == t0);
        const std::vector<std::byte>* stored = turbolbm_m18::field_of(state, "probe");
        REQUIRE(stored != nullptr);
        CHECK(stored->size() > 0);
        const Continuation ca = continue_run(s.driver(), 50, false, "probe");
        CHECK(m13::differing(ca.payload.front(), turbolbm_m09b::floats_of(*stored)) == 0);
        CHECK(turbolbm_m18::trace_diff_count(turbolbm_m18::Trace{ca.payload.front()}, turbolbm_m18::Trace{ca.payload.back()}) > 0);
        s.driver().restore(state);
        CHECK(s.driver().step() == state.step);
        CHECK(turbolbm_m18::raw_state_diff(state, s.driver().raw_state()) == 0);
        const Continuation cb = continue_run(s.driver(), 50, false, "probe");
        CHECK(continuation_differs(ca, cb) == 0);
        {
            sm::RawState flipped = state;
            bool found = false;
            for (auto& p : flipped.parity)
                if (p.first == "f") {
                    p.second = static_cast<std::uint8_t>(p.second ^ 1u);
                    found = true;
                }
            REQUIRE(found);
            s.driver().restore(flipped);
            const std::size_t diff = turbolbm_m18::trace_diff_count(turbolbm_m18::Trace{ca.trace.front()}, turbolbm_m18::Trace{s.driver().incoming("f")});
            MESSAGE(std::string(streaming) << ", t0 = " << t0 << ": flipped parity, " << diff << " incoming values differ at t0");
            CHECK(diff > 0);
        }
    }
}

TEST_CASE("an empty list: the program of P04 with a state without pressure cells, 0 entries, raw_state and restore round trip, 10 equal steps") {
    const MatrixRow row = covering_rows()[3];
    REQUIRE(row.id == "P04");
    REQUIRE(has_pressure(row));
    INFO(label(row) << " without pressure cells");
    const m13::HostState hs = row_state(row, m13::Fractions{0.15, 0.03, 0.0, 0.03, true});
    for (const m13::Kind k : hs.kind) REQUIRE(k != m13::Kind::pressure);
    m13::Side s(row_config(row, "streaming.inplace"));
    note_program(*s.built);
    load_row(s, row, hs);
    s.drv->setup();
    CHECK(s.drv->read_field("outlet_u_prev").size() == 0);
    s.drv->run(5, "lean");
    const sm::RawState state = s.drv->raw_state();
    const std::vector<std::byte>* stored = turbolbm_m18::field_of(state, "outlet_u_prev");
    REQUIRE(stored != nullptr);
    CHECK(stored->size() == 0);
    const Continuation ca = continue_run(*s.drv, 10, true, "outlet_u_prev");
    s.drv->restore(state);
    CHECK(s.drv->step() == state.step);
    CHECK(s.drv->read_field("outlet_u_prev").size() == 0);
    CHECK(turbolbm_m18::raw_state_diff(state, s.drv->raw_state()) == 0);
    const Continuation cb = continue_run(*s.drv, 10, true, "outlet_u_prev");
    CHECK(continuation_differs(ca, cb) == 0);
}

TEST_CASE("moving-wall rule, rows cut by the change: D2Q9 and D3Q19 one_step local and implicit reference, D3Q15 and D3Q27 one_step reference and implicit local" * doctest::test_suite("matrix")) {
    struct R {
        const char* lat;
        md::WallMode mode;
        bool local;
    };
    std::vector<R> list;
    for (const char* n : {"d2q9", "d3q19"}) list.insert(list.end(), {{n, md::WallMode::one_step, true}, {n, md::WallMode::implicit, false}});
    for (const char* n : {"d3q15", "d3q27"}) list.insert(list.end(), {{n, md::WallMode::one_step, false}, {n, md::WallMode::implicit, true}});
    REQUIRE(list.size() == 8u);
    for (const R& r : list) {
        const m13::LatSpec& lat = m13::lat_spec(r.lat);
        const m13::Row row = turbolbm_m17c::boundary_row(lat, r.mode, r.local, false);
        INFO("row: " << m13::label(row));
        const m13::HostState hs = m13::make_state(lat, m13::Fractions{0.15, 0.05, 0.0, 0.0, true});
        const std::size_t N = static_cast<std::size_t>(hs.n_cells);

        m13::Side side(m13::config_of(row, "streaming.inplace"));
        note_program(*side.built);
        side.load(hs);
        side.drv->setup();

        const std::vector<std::uint32_t> words = turbolbm_m17c::read_words(side);
        REQUIRE(words.size() == N);
        const md::BitGroup* tag = side.built->registry.celltypes.find("moving_adjacent");
        const md::BitGroup* kind = side.built->registry.celltypes.find("kind");
        REQUIRE(tag != nullptr);
        REQUIRE(kind != nullptr);
        const std::vector<std::uint8_t> brute = turbolbm_m17c::moving_adjacent_brute(hs);
        std::size_t tag_bad = 0, kind_bad = 0, tagged = 0;
        for (std::size_t n = 0; n < N; ++n) {
            const bool bit = (words[n] & tag->mask()) != 0u;
            tag_bad += bit != (brute[n] != 0u) ? 1u : 0u;
            tagged += brute[n] != 0u ? 1u : 0u;
            kind_bad += (words[n] & kind->mask()) != kind->code(m13::kind_name(hs.kind[n])) ? 1u : 0u;
        }
        CHECK(tag_bad == 0);
        CHECK(kind_bad == 0);
        CHECK(tagged > 0);

        const std::vector<float> incoming = side.drv->incoming("f");
        REQUIRE(incoming.size() == static_cast<std::size_t>(hs.L->q) * N);
        side.drv->run(1, "writing");
        const std::vector<float> rho = turbolbm_m09b::floats_of(side.drv->read_field("rho")), u = turbolbm_m09b::floats_of(side.drv->read_field("u"));
        REQUIRE(rho.size() == N);
        REQUIRE(u.size() == static_cast<std::size_t>(hs.L->dim) * N);
        const std::array<float, 3> F = turbolbm_m17c::force_floats(*hs.L);
        const std::vector<std::uint64_t> no_list;
        const std::vector<float> no_payload;
        const turbolbm_m17d::Expected with_c = mirror_7c(hs, incoming, r.local, true, F);
        CHECK(mirrors_differ(hs, with_c, turbolbm_m17d::mirror_step(hs, no_list, no_payload, incoming, true, r.local, F, false)) == 0);
        CHECK(turbolbm_m17d::differing_cells(hs, rho, u, with_c) == 0);
        const turbolbm_m17d::Expected without_c = mirror_7c(hs, incoming, r.local, false, F);
        CHECK(mirrors_differ(hs, without_c, turbolbm_m17d::mirror_step(hs, no_list, no_payload, incoming, false, r.local, F, false)) == 0);
        const std::size_t control = turbolbm_m17d::differing_cells(hs, rho, u, without_c);
        MESSAGE(m13::label(row) << ": " << tagged << " cells carry moving_adjacent; negative control (mirror without (c)): " << control << " cells differ");
        CHECK(control >= 1);
    }
}

TEST_CASE("rule and outlet state, rows cut by the change: D3Q15 without and D3Q27 with boundary.moving_wall; payload and two steps; the mirror with +g differs" * doctest::test_suite("matrix")) {
    struct Shape {
        const char* lat;
        bool moving;
    };
    for (const Shape& sh : {Shape{"d3q15", false}, Shape{"d3q27", true}}) {
        const m13::LatSpec& lat = m13::lat_spec(sh.lat);
        const m13::Row row = turbolbm_m17d::pressure_row(lat, sh.moving, sh.moving, false);
        INFO("row: " << m13::label(row));
        m13::HostState hs = m13::make_state(lat, sh.moving ? m13::Fractions{0.15, 0.05, 0.05, 0.0, true} : m13::Fractions{0.15, 0.0, 0.05, 0.0, false});
        turbolbm_m17d::pressure_densities(hs);
        const std::size_t N = static_cast<std::size_t>(hs.n_cells);
        const std::vector<std::uint64_t> list = turbolbm_m17d::outlet_list(hs);
        const std::size_t E = list.size();
        REQUIRE(E > 0);

        m13::Side side(m13::config_of(row, "streaming.inplace"));
        note_program(*side.built);
        side.load(hs);
        side.drv->setup();
        CHECK(side.drv->warnings() == turbolbm_m17d::inert_warnings(hs));

        const std::vector<float> start = turbolbm_m09b::floats_of(side.drv->read_field("outlet_u_prev"));
        REQUIRE(start.size() == 3 * E);
        const std::vector<float> u0 = turbolbm_m17d::initial_payload(hs, list);
        CHECK(m13::differing(start, u0) == 0);
        const std::array<float, 3> F = turbolbm_m17c::force_floats(*hs.L);

        const std::vector<float> incoming0 = side.drv->incoming("f");
        REQUIRE(incoming0.size() == static_cast<std::size_t>(hs.L->q) * N);
        side.drv->run(1, "writing");
        const std::vector<float> rho1 = turbolbm_m09b::floats_of(side.drv->read_field("rho")), u1 = turbolbm_m09b::floats_of(side.drv->read_field("u"));
        const turbolbm_m17d::Expected step0 = turbolbm_m17d::mirror_step(hs, list, u0, incoming0, sh.moving, sh.moving, F, false);
        std::size_t linked = 0;
        for (const std::uint8_t l : step0.linked) linked += l;
        CHECK(linked > 0);
        CHECK(turbolbm_m17d::differing_cells(hs, rho1, u1, step0) == 0);
        const std::vector<float> payload1 = turbolbm_m09b::floats_of(side.drv->read_field("outlet_u_prev"));
        REQUIRE(payload1.size() == 3 * E);
        CHECK(turbolbm_m17d::payload_vs_u(hs, list, payload1, u1) == 0);

        const turbolbm_m17d::Expected flipped = turbolbm_m17d::mirror_step(hs, list, u0, incoming0, sh.moving, sh.moving, F, true);
        const std::size_t control = turbolbm_m17d::differing_cells(hs, rho1, u1, flipped);
        const std::size_t control_linked = turbolbm_m17d::differing_cells(hs, rho1, u1, flipped, true);
        MESSAGE(m13::label(row) << ": " << E << " listed cells, " << linked << " with a pressure link; negative control (+g): " << control << " cells differ, " << control_linked << " of them with a link");
        CHECK(control >= 1);
        CHECK(control_linked >= 1);

        const std::vector<float> incoming1 = side.drv->incoming("f");
        side.drv->run(1, "writing");
        const std::vector<float> rho2 = turbolbm_m09b::floats_of(side.drv->read_field("rho")), u2 = turbolbm_m09b::floats_of(side.drv->read_field("u"));
        const turbolbm_m17d::Expected step1 = turbolbm_m17d::mirror_step(hs, list, payload1, incoming1, sh.moving, sh.moving, F, false);
        CHECK(turbolbm_m17d::differing_cells(hs, rho2, u2, step1) == 0);
        const std::vector<float> payload2 = turbolbm_m09b::floats_of(side.drv->read_field("outlet_u_prev"));
        REQUIRE(payload2.size() == 3 * E);
        CHECK(turbolbm_m17d::payload_vs_u(hs, list, payload2, u2) == 0);
        std::size_t moved = 0;
        for (std::size_t i = 0; i < payload2.size(); ++i) moved += turbolbm_m17c::bits(payload2[i]) != turbolbm_m17c::bits(payload1[i]) ? 1u : 0u;
        CHECK(moved > 0);
    }
}

TEST_CASE("read of nu_t alone after lean steps returns fresh values, as a writing step writes them (LES row P12)") {
    const MatrixRow row = covering_rows()[11];
    REQUIRE(row.id == "P12");
    REQUIRE(has_les(row));
    const m13::HostState hs = row_state(row);
    m13::Side s(row_config(row, "streaming.inplace"));
    note_program(*s.built);
    rebuild_driver(s, sm::DriverOptions{});
    load_row(s, row, hs);
    s.drv->setup();
    s.drv->run(5, "lean");
    s.drv->run(1, "writing");
    const std::vector<float> ref = turbolbm_m09b::floats_of(s.drv->read_field("nu_t"));
    load_row(s, row, hs);
    s.drv->setup();
    s.drv->run(5, "lean");
    s.drv->write_field("nu_t", turbolbm_m09b::bytes_of(std::vector<float>(ref.size(), std::numeric_limits<float>::quiet_NaN())));
    std::string error;
    std::vector<float> got;
    try {
        got = turbolbm_m09b::floats_of(s.drv->read("nu_t"));
    } catch (const turbolbm::Error& e) {
        error = e.what();
    }
    std::size_t nans = 0, diff = 0, updated = 0, nan_elsewhere = 0;
    if (error.empty()) {
        REQUIRE(got.size() == ref.size());
        for (std::size_t n = 0; n < got.size(); ++n) {
            if (!hs.updated(n)) {
                nan_elsewhere += std::isnan(got[n]) ? 1u : 0u;
                continue;
            }
            ++updated;
            nans += std::isnan(got[n]) ? 1u : 0u;
            diff += turbolbm_m18::bits_of(got[n]) != turbolbm_m18::bits_of(ref[n]) ? 1u : 0u;
        }
    }
    std::printf("[m112c] read(nu_t) alone after lean steps, LES row P12: error '%s', at %zu updated cells %zu NaN and %zu differ from the writing step; %zu not-updated cells still NaN\n", error.c_str(), updated, nans, diff, nan_elsewhere);
    CHECK(error.empty());
    CHECK(nans == 0);
    CHECK(diff == 0);
}
