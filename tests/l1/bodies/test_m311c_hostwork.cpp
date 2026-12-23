#include <doctest/doctest.h>

#include <algorithm>
#include <optional>
#include <set>
#include <string>

#include "bodies/bodies_world_rig.hpp"
#include "model/registry/sparse.hpp"

namespace {

using namespace turbolbm_m311a;

constexpr std::uint64_t kMaxDeviceCalls = 8, kMaxHostCalls = 1;
constexpr std::uint64_t kGroupDeviceCalls = 20, kGroupHostCalls = 10;

struct Snapshot {
    std::uint64_t dev_calls = 0, host_calls = 0, dev_bytes = 0, maps = 0, copy_bytes = 0;
    bool counters = false;
};
template <class S>
Snapshot snapshot_of(const S& s) {
    Snapshot r;
    r.dev_bytes = s.to_device_bytes;
    r.maps = s.maps;
    r.copy_bytes = s.copies_bytes;
    if constexpr (requires { s.to_device_calls; s.to_host_calls; }) {
        r.dev_calls = s.to_device_calls;
        r.host_calls = s.to_host_calls;
        r.counters = true;
    }
    return r;
}
Snapshot snapshot() { return snapshot_of(be::test_device().transfer_stats()); }

struct Measure {
    Snapshot before, after;
    std::size_t changed = 0, list_delta = 0, need = 0, runs = 0, field_bytes = 0, list_bytes = 0;
    std::uint64_t dev_calls() const { return after.dev_calls - before.dev_calls; }
    std::uint64_t host_calls() const { return after.host_calls - before.host_calls; }
    std::uint64_t dev_bytes() const { return after.dev_bytes - before.dev_bytes; }
    double bound_bytes() const { return 1.25 * (24.0 * static_cast<double>(changed) + 8.0 * static_cast<double>(need) + static_cast<double>(list_bytes) + 4096.0); }
};

void facts(Measure& m, const World& a, const World& b, const Conversion& cv) {
    m.changed = cv.cells.size();
    m.need = density_cells(cv).size();
    for (std::size_t i = 1; i < cv.cells.size(); ++i) m.runs += cv.cells[i] != cv.cells[i - 1] + 1 ? 1u : 0u;
    m.runs += cv.cells.empty() ? 0u : 1u;
    const List la = body_cells_of(a), lb = body_cells_of(b);
    const std::set<std::uint64_t> sa(la.cells.begin(), la.cells.end()), sb(lb.cells.begin(), lb.cells.end());
    for (const std::uint64_t n : sa) m.list_delta += sb.count(n) == 0 ? 1u : 0u;
    for (const std::uint64_t n : sb) m.list_delta += sa.count(n) == 0 ? 1u : 0u;
    m.field_bytes = a.kind.size() * 4;
    if (m.list_delta > 0) {
        const std::uint64_t e = lb.cells.size();
        m.list_bytes = e == 0 ? 0 : static_cast<std::size_t>(8 * e + 8 * (std::uint64_t{1} << turbolbm::model::sparse_table_bits(e, false)));
    }
}

Measure measure_single(const char* lattice, const U3& global, double D) {
    World w(lattice, global);
    const double cx = static_cast<double>(global[0] / 2), cy = static_cast<double>(global[1] / 2), cz = global[2] > 1 ? static_cast<double>(global[2] / 2) : 0.0;
    w.ball(1, cx, cy, cz, D / 2.0);
    World w2 = w;
    w2.retarget(1, cx + 1.0, cy, cz, D / 2.0);
    m24::Single s(world_config(w, "streaming.inplace", false, false));
    const Codes4 codes = codes4_of(s.built.registry);
    load_world(s.drv, w, codes, false);
    s.drv.setup();
    s.drv.run(2, "lean");
    const Conversion cv = convert_world(w, w2, codes);
    REQUIRE(cv.unc.size() >= 3);
    Measure m;
    facts(m, w, w2, cv);
    s.drv.finish();
    m.before = snapshot();
    move_single(s.drv, cv);
    s.drv.finish();
    m.after = snapshot();
    return m;
}

void report(const char* what, const Measure& m) {
    MESSAGE(what << ": " << m.changed << " changed cells in " << m.runs << " runs; to-device calls " << m.dev_calls() << ", to-host calls " << m.host_calls() << ", bytes to the device " << m.dev_bytes() << " (bound "
                 << m.bound_bytes() << ", field " << m.field_bytes << ")");
}

void check_calls(const Measure& m, std::uint64_t blocks) {
    CHECK_MESSAGE(m.after.counters, "TransferStats::to_device_calls / to_host_calls are not declared (interface assumed)");
    if (!m.after.counters) return;
    CHECK(m.dev_calls() <= kMaxDeviceCalls * blocks);
    CHECK(m.host_calls() <= kMaxHostCalls * blocks);
    if (blocks == 1) {
        CHECK(m.after.maps == m.before.maps);
        CHECK(m.after.copy_bytes == m.before.copy_bytes);
    }
}

}

TEST_CASE("host work: transfers of one move do not grow with the body (bare driver, disc and sphere of two sizes)") {
    SUBCASE("D2Q9 disc, D = 8 and D = 24 in 96 x 64") {
        const Measure small = measure_single("d2q9", {96, 64, 1}, 8.0), large = measure_single("d2q9", {96, 64, 1}, 24.0);
        report("disc D = 8", small);
        report("disc D = 24", large);
        check_calls(small, 1);
        check_calls(large, 1);
    }
    SUBCASE("D3Q19 sphere, D = 8 and D = 24 in 48^3") {
        const Measure small = measure_single("d3q19", {48, 48, 48}, 8.0), large = measure_single("d3q19", {48, 48, 48}, 24.0);
        report("sphere D = 8", small);
        report("sphere D = 24", large);
        check_calls(small, 1);
        check_calls(large, 1);
        CHECK(large.runs > small.runs);
    }
}

TEST_CASE("host work: bytes sent to the device per move scale with the changed cells, no whole-field upload") {
    SUBCASE("D3Q19 sphere D = 8 and D = 24 in 64^3") {
        for (const double D : {8.0, 24.0}) {
            const Measure m = measure_single("d3q19", {64, 64, 64}, D);
            report(D < 10.0 ? "sphere D = 8" : "sphere D = 24", m);
            CHECK(static_cast<double>(m.dev_bytes()) <= m.bound_bytes());
            if (D < 10.0) CHECK(m.dev_bytes() * 16 < m.field_bytes);
        }
    }
    SUBCASE("D2Q9 disc D = 24 in 96 x 64") {
        const Measure m = measure_single("d2q9", {96, 64, 1}, 24.0);
        report("disc D = 24", m);
        CHECK(static_cast<double>(m.dev_bytes()) <= m.bound_bytes());
    }
}

TEST_CASE("host work on a 2-block group: the same count rule per block (the statistics are those of the one device, so the bound is per block times the blocks)") {
    std::uint64_t small_dev = 0, large_dev = 0, small_host = 0, large_host = 0;
    for (const double D : {8.0, 24.0}) {
        World w("d2q9", {96, 64, 1});
        w.ball(1, 48.0, 32.0, 0.0, D / 2.0);
        World w2 = w;
        w2.retarget(1, 49.0, 32.0, 0.0, D / 2.0);
        const md::ModelConfig cfg = world_config(w, "streaming.inplace", false, false);
        m24::Single probe(cfg);
        const Codes4 codes = codes4_of(probe.built.registry);
        std::unique_ptr<sm::BlockGroup> g = make_world_group(w, cfg, {{{48}, {}, {}}});
        REQUIRE(g->size() == 2);
        load_world(*g, w, codes, false);
        g->setup();
        g->run(2, "lean");
        const Conversion cv = convert_world(w, w2, codes);
        Measure m;
        facts(m, w, w2, cv);
        m.before = snapshot();
        move_group(*g, cv);
        m.after = snapshot();
        report(D < 10.0 ? "group disc D = 8" : "group disc D = 24", m);
        CHECK_MESSAGE(m.after.counters, "TransferStats call counters are not declared");
        CHECK(m.dev_calls() <= kGroupDeviceCalls);
        CHECK(m.host_calls() <= kGroupHostCalls);
        (D < 10.0 ? small_dev : large_dev) = m.dev_calls();
        (D < 10.0 ? small_host : large_host) = m.host_calls();
    }
    CHECK(small_dev == large_dev);
    CHECK(small_host == large_host);
}

namespace {

template <class D>
constexpr bool kHasPrepare = requires(D& d, std::span<const std::uint64_t> c, std::span<const std::uint32_t> w, std::span<const float> r) { d.move_body(d.prepare_move(std::uint32_t{1}, c, w), r); };

struct PrepCase {
    std::unique_ptr<m24::Single> s;
    World w, w2;
    Conversion cv;
    Codes4 codes;
    std::vector<std::uint64_t> need;
    PrepCase(const char* lattice, const U3& global, double D) : w(lattice, global), w2(lattice, global) {
        const double cx = static_cast<double>(global[0] / 2), cy = static_cast<double>(global[1] / 2), cz = global[2] > 1 ? static_cast<double>(global[2] / 2) : 0.0;
        w.ball(1, cx, cy, cz, D / 2.0);
        w2 = w;
        w2.retarget(1, cx + 1.0, cy, cz, D / 2.0);
        s = std::make_unique<m24::Single>(world_config(w, "streaming.inplace", false, false));
        codes = codes4_of(s->built.registry);
        load_world(s->drv, w, codes, false);
        s->drv.setup();
        cv = convert_world(w, w2, codes);
        need = density_cells(cv);
        REQUIRE(cv.unc.size() >= 3);
    }
    std::vector<float> rho_a(const std::vector<float>& rho) const { return mean_densities(cv, need, rho); }
};

std::size_t state_and_views_diff(m24::Single& a, m24::Single& b) {
    return state_diff(a.drv.raw_state(), b.drv.raw_state()) + m24::count_diff(a.drv.incoming("f"), b.drv.incoming("f")) + m24::count_diff(a.drv.outgoing("f"), b.drv.outgoing("f")) +
           m24::count_diff(a.drv.read_field("celltype"), b.drv.read_field("celltype")) + m24::count_diff(a.drv.read_field("body_cells"), b.drv.read_field("body_cells"));
}

template <class D>
void case_host_only() {
    if constexpr (kHasPrepare<D>) {
        for (const bool three_d : {false, true}) {
            PrepCase c(three_d ? "d3q19" : "d2q9", three_d ? U3{32, 32, 32} : U3{64, 48, 1}, three_d ? 10.0 : 14.0);
            D& drv = c.s->drv;
            drv.run(3, "lean");
            const be::TransferStats t0 = be::test_device().transfer_stats();
            auto prepared = drv.prepare_move(kBody, c.cv.cells, c.cv.words);
            const be::TransferStats t1 = be::test_device().transfer_stats();
            INFO((three_d ? "sphere" : "disc"));
            CHECK(t1.to_device_bytes == t0.to_device_bytes);
            CHECK(t1.to_host_bytes == t0.to_host_bytes);
            CHECK(t1.copies_bytes == t0.copies_bytes);
            CHECK(t1.to_device_calls == t0.to_device_calls);
            CHECK(t1.to_host_calls == t0.to_host_calls);
            const std::vector<float> rho = drv.body_densities("f", c.need);
            drv.move_body(std::move(prepared), c.rho_a(rho));
        }
    } else {
        FAIL("Driver::prepare_move / Driver::move_body(PreparedMove&&, rho_a) are not declared (interface assumed)");
    }
}

template <class D>
void case_equals_one_call() {
    if constexpr (kHasPrepare<D>) {
        for (const bool prepare_first : {false, true}) {
            PrepCase ref("d2q9", {64, 48, 1}, 14.0), got("d2q9", {64, 48, 1}, 14.0);
            ref.s->drv.run(3, "lean");
            got.s->drv.run(3, "lean");
            move_single(ref.s->drv, ref.cv);
            D& drv = got.s->drv;
            std::vector<float> rho;
            if (prepare_first) {
                auto prepared = drv.prepare_move(kBody, got.cv.cells, got.cv.words);
                rho = drv.body_densities("f", got.need);
                drv.move_body(std::move(prepared), got.rho_a(rho));
            } else {
                rho = drv.body_densities("f", got.need);
                auto prepared = drv.prepare_move(kBody, got.cv.cells, got.cv.words);
                drv.move_body(std::move(prepared), got.rho_a(rho));
            }
            INFO((prepare_first ? "prepare before body_densities" : "prepare after body_densities"));
            CHECK(state_and_views_diff(*ref.s, *got.s) == 0);
            ref.s->drv.run(3, "lean");
            got.s->drv.run(3, "lean");
            CHECK(state_and_views_diff(*ref.s, *got.s) == 0);
        }
    } else {
        FAIL("Driver::prepare_move / Driver::move_body(PreparedMove&&, rho_a) are not declared (interface assumed)");
    }
}

template <class D>
void case_stale() {
    if constexpr (kHasPrepare<D>) {
        for (const bool by_restore : {false, true}) {
            PrepCase c("d2q9", {64, 48, 1}, 14.0);
            D& drv = c.s->drv;
            drv.run(3, "lean");
            const sm::RawState saved = drv.raw_state();
            auto prepared = drv.prepare_move(kBody, c.cv.cells, c.cv.words);
            const std::vector<float> rho_a(c.cv.cells.size(), 1.0f);
            if (by_restore) {
                drv.restore(saved);
            } else {
                move_single(drv, c.cv);
            }
            const sm::RawState before = drv.raw_state();
            std::string what = "no exception";
            bool ok = false;
            try {
                drv.move_body(std::move(prepared), rho_a);
            } catch (const turbolbm::Error& e) {
                what = e.what();
                ok = e.kind() == turbolbm::ErrorKind::InvalidArgument && what.find("IO-6") != std::string::npos;
            }
            INFO((by_restore ? "after restore: " : "after another move: ") << what);
            CHECK(ok);
            CHECK(state_diff(before, drv.raw_state()) == 0);
        }
    } else {
        FAIL("Driver::prepare_move / Driver::move_body(PreparedMove&&, rho_a) are not declared (interface assumed)");
    }
}

template <class D>
void case_commit_calls() {
    if constexpr (kHasPrepare<D>) {
        for (const bool three_d : {false, true}) {
            PrepCase c(three_d ? "d3q19" : "d2q9", three_d ? U3{32, 32, 32} : U3{64, 48, 1}, three_d ? 10.0 : 14.0);
            D& drv = c.s->drv;
            drv.run(3, "lean");
            auto prepared = drv.prepare_move(kBody, c.cv.cells, c.cv.words);
            const std::vector<float> rho = drv.body_densities("f", c.need);
            const std::vector<float> ra = c.rho_a(rho);
            const Snapshot s0 = snapshot();
            drv.move_body(std::move(prepared), ra);
            const Snapshot s1 = snapshot();
            INFO((three_d ? "sphere" : "disc"));
            REQUIRE_MESSAGE(s1.counters, "TransferStats call counters are not declared");
            CHECK(s1.dev_calls - s0.dev_calls <= kMaxDeviceCalls);
            CHECK(s1.host_calls - s0.host_calls == 0);
            CHECK(s1.maps == s0.maps);
            CHECK(s1.copy_bytes == s0.copy_bytes);
        }
    } else {
        FAIL("Driver::prepare_move / Driver::move_body(PreparedMove&&, rho_a) are not declared (interface assumed)");
    }
}

}

TEST_CASE("host work: prepare_move is host-only (no transfer of any kind), disc and sphere") { case_host_only<sm::Driver>(); }
TEST_CASE("prepare then commit equals move_body, with prepare before or after body_densities and three steps queued") { case_equals_one_call<sm::Driver>(); }
TEST_CASE("a stale prepared move is refused with InvalidArgument naming its requirement code and the state is unchanged") { case_stale<sm::Driver>(); }
TEST_CASE("host work: the commit of a prepared move issues at most 8 host-to-device calls and no read") { case_commit_calls<sm::Driver>(); }

namespace {

struct IdCase {
    std::unique_ptr<m24::Single> s;
    World w, w2;
    Conversion cv;
    Codes4 codes;
    std::vector<std::uint64_t> need;
    IdCase(const char* lattice, const U3& global, double D) : w(lattice, global), w2(lattice, global) {
        const double cx = static_cast<double>(global[0] / 2), cy = static_cast<double>(global[1] / 2);
        w.ball(1, cx, cy, 0.0, D / 2.0);
        w2 = w;
        w2.retarget(1, cx + 1.0, cy, 0.0, D / 2.0);
        s = std::make_unique<m24::Single>(world_config(w, "streaming.inplace", false, true));
        codes = codes4_of(s->built.registry);
        load_world(s->drv, w, codes, true);
        s->drv.setup();
        cv = convert_world(w, w2, codes);
        need = density_cells(cv);
        REQUIRE(cv.unc.size() >= 3);
    }
};

template <class F>
bool commit_refused(F&& f, std::string& what) {
    what = "no exception";
    try {
        f();
    } catch (const turbolbm::Error& e) {
        what = e.what();
        return e.kind() == turbolbm::ErrorKind::InvalidArgument && what.find("IO-6") != std::string::npos;
    }
    return false;
}

}

TEST_CASE("stale prepared moves: set_sparse_list, write_field(celltype), change_cells and a second setup(); a refused call does not make it stale") {
    const char* names[5] = {"set_sparse_list(body_cells)", "set_sparse_list(body_id)", "write_field(celltype)", "change_cells", "second setup()"};
    for (int act = 0; act < 5; ++act) {
        IdCase c("d2q9", {64, 48, 1}, 14.0);
        sm::Driver& drv = c.s->drv;
        drv.run(3, "lean");
        sm::PreparedMove prepared = drv.prepare_move(kBody, c.cv.cells, c.cv.words);
        bool applied = true;
        try {
            if (act == 0) {
                const List l = body_cells_of(c.w);
                drv.set_sparse_list("body_cells", l.cells, l.payload());
            } else if (act == 1) {
                const List l = body_id_of(c.w);
                drv.set_sparse_list("body_id", l.cells, l.payload());
            } else if (act == 2) {
                drv.write_field("celltype", world_words(c.w, c.codes));
            } else if (act == 3) {
                drv.change_cells(world_words(c.w, c.codes), std::span<const sm::Activation>());
            } else {
                drv.setup();
            }
        } catch (const turbolbm::Error&) {
            applied = false;
        }
        std::optional<sm::RawState> before;
        try {
            before = drv.raw_state();
        } catch (const turbolbm::Error&) {
        }
        const std::vector<float> rho_a(c.cv.cells.size(), 1.0f);
        std::string what;
        const bool refused = commit_refused([&] { drv.move_body(std::move(prepared), rho_a); }, what);
        const std::string msg = std::string(names[act]) + (applied ? " (accepted by the driver)" : " (refused by the driver)") + ": commit -> " + what;
        INFO(msg);
        if (applied) {
            CHECK(refused);
            if (before) CHECK(state_diff(*before, drv.raw_state()) == 0);
        } else {
            CHECK((what == "no exception" || refused));
        }
    }
}

TEST_CASE("stale prepared group move: a member driver changed directly through group.driver(b) makes the commit InvalidArgument naming its requirement code, no block changes") {
    World w("d2q9", {96, 64, 1});
    w.ball(1, 48.0, 32.0, 0.0, 7.0);
    World w2 = w;
    w2.retarget(1, 49.0, 32.0, 0.0, 7.0);
    const md::ModelConfig cfg = world_config(w, "streaming.inplace", false, false);
    m24::Single probe(cfg);
    const Codes4 codes = codes4_of(probe.built.registry);
    std::unique_ptr<sm::BlockGroup> g = make_world_group(w, cfg, {{{48}, {}, {}}});
    load_world(*g, w, codes, false);
    g->setup();
    g->run(3, "lean");
    const Conversion cv = convert_world(w, w2, codes);
    sm::PreparedGroupMove prepared = g->prepare_move(kBody, cv.cells, cv.words);
    bool applied = true;
    try {
        sm::Driver& d0 = g->driver(0);
        const std::vector<std::uint64_t> cells = user_cells(d0, "body_cells");
        d0.set_sparse_list("body_cells", cells, d0.read_field("body_cells"));
    } catch (const turbolbm::Error&) {
        applied = false;
    }
    std::vector<sm::RawState> before;
    for (std::size_t b = 0; b < g->size(); ++b) before.push_back(g->driver(b).raw_state());
    std::string what;
    const bool refused = commit_refused([&] { g->move_body(std::move(prepared)); }, what);
    INFO((applied ? "member list rewritten: " : "member list write refused: ") << what);
    if (applied) {
        CHECK(refused);
        for (std::size_t b = 0; b < g->size(); ++b) CHECK(state_diff(before[b], g->driver(b).raw_state()) == 0);
    } else {
        CHECK(what == "no exception");
    }
}

TEST_CASE("validation cache: a body_cells rewrite after check_move_body must not let the same conversion pass") {
    for (const bool with_setup : {false, true}) {
        IdCase c("d2q9", {64, 48, 1}, 14.0);
        sm::Driver& drv = c.s->drv;
        drv.run(3, "lean");
        CHECK_NOTHROW(drv.check_move_body(kBody, c.cv.cells, c.cv.words));
        List l = body_cells_of(c.w);
        const std::uint64_t cell = c.cv.cells[c.cv.unc[0]];
        const auto at = std::lower_bound(l.cells.begin(), l.cells.end(), cell);
        REQUIRE((at != l.cells.end() && *at == cell));
        l.ids[static_cast<std::size_t>(at - l.cells.begin())] = 2;
        bool applied = true;
        try {
            drv.set_sparse_list("body_cells", l.cells, l.payload());
            if (with_setup) drv.setup();
        } catch (const turbolbm::Error& e) {
            applied = false;
            MESSAGE("the list write was refused: " << e.what());
        }
        if (!applied) continue;
        std::string what;
        const bool refused = commit_refused([&] { (void)drv.prepare_move(kBody, c.cv.cells, c.cv.words); }, what);
        const std::string msg = std::string(with_setup ? "set_sparse_list then setup(): " : "set_sparse_list only: ") + "prepare_move -> " + what;
        INFO(msg);
        CHECK(refused);
    }
}

namespace {

struct Commit {
    Snapshot s0, s1;
    be::TransferStats t0, t1;
};

Commit commit_measure(const World& w, const World& w2, bool pressure, bool ids, bool series) {
    m24::Single s(world_config(w, "streaming.inplace", pressure, ids));
    const Codes4 codes = codes4_of(s.built.registry);
    load_world(s.drv, w, codes, ids);
    s.drv.setup();
    if (series) {
        sm::ForceSeries fs;
        fs.set = "f";
        sm::ForceBody fb;
        fb.id = 1;
        fs.bodies = {fb};
        fs.every = 10;
        fs.flush = 1000;
        (void)s.drv.add_force_series(fs);
    }
    s.drv.run(3, "lean");
    const Conversion cv = convert_world(w, w2, codes);
    const std::vector<std::uint64_t> need = density_cells(cv);
    sm::PreparedMove p = s.drv.prepare_move(kBody, cv.cells, cv.words);
    const std::vector<float> rho = s.drv.body_densities("f", need);
    const std::vector<float> ra = mean_densities(cv, need, rho);
    Commit c;
    c.t0 = be::test_device().transfer_stats();
    c.s0 = snapshot();
    s.drv.move_body(std::move(p), ra);
    c.s1 = snapshot();
    c.t1 = be::test_device().transfer_stats();
    return c;
}

}

TEST_CASE("host work: the commit with observe.body_ids and a force series makes at most 11 host-to-device calls and no read, small and large body") {
    for (const double D : {8.0, 24.0}) {
        World w("d2q9", {96, 64, 1});
        w.ball(1, 48.0, 32.0, 0.0, D / 2.0);
        World w2 = w;
        w2.retarget(1, 49.0, 32.0, 0.0, D / 2.0);
        const Commit c = commit_measure(w, w2, false, true, true);
        INFO("D = " << D);
        REQUIRE(c.s1.counters);
        MESSAGE("D = " << D << ": " << (c.s1.dev_calls - c.s0.dev_calls) << " to-device calls, " << (c.s1.host_calls - c.s0.host_calls) << " reads");
        CHECK(c.s1.dev_calls - c.s0.dev_calls <= 11);
        CHECK(c.s1.host_calls - c.s0.host_calls == 0);
        CHECK(c.t1.maps == c.t0.maps);
        CHECK(c.t1.copies_bytes == c.t0.copies_bytes);
    }
}

TEST_CASE("host work: the commit with a rule list that changes (outlet_u_prev next to the body) has counts that do not depend on the body size") {
    std::uint64_t dev[2] = {0, 0}, host[2] = {0, 0};
    int i = 0;
    for (const double r : {3.0, 8.0}) {
        World w("d2q9", {48, 32, 1});
        for (std::uint32_t y = 0; y < 32; ++y) w.kind[w.at(47, y)] = kPressure;
        const double cx = 46.0 - r;
        w.ball(1, cx, 16.0, 0.0, r);
        World w2 = w;
        w2.retarget(1, cx - 1.0, 16.0, 0.0, r);
        const Commit c = commit_measure(w, w2, true, false, false);
        REQUIRE(c.s1.counters);
        dev[i] = c.s1.dev_calls - c.s0.dev_calls;
        host[i] = c.s1.host_calls - c.s0.host_calls;
        MESSAGE("r = " << r << ": " << dev[i] << " to-device calls, " << host[i] << " reads");
        CHECK(dev[i] <= 8 + 4);
        CHECK(host[i] <= 2);
        CHECK(c.t1.maps == c.t0.maps);
        CHECK(c.t1.copies_bytes == c.t0.copies_bytes);
        ++i;
    }
    CHECK(dev[0] == dev[1]);
    CHECK(host[0] == host[1]);
}

TEST_CASE("centroid: the default torque point after five moves equals a fresh setup of the final geometry, bit for bit") {
    World w("d2q9", {64, 48, 1});
    w.ball(1, 30.0, 24.0, 0.0, 7.0);
    const md::ModelConfig cfg = world_config(w, "streaming.inplace", false, true);
    m24::Single s(cfg);
    const Codes4 codes = codes4_of(s.built.registry);
    load_world(s.drv, w, codes, true);
    s.drv.setup();
    World cur = w;
    for (int move = 1; move <= 5; ++move) {
        s.drv.run(2, "lean");
        World next = cur;
        next.retarget(1, 30.0 + move, 24.0 + 0.5 * move, 0.0, 7.0);
        move_single(s.drv, convert_world(cur, next, codes));
        cur = next;
    }
    m24::Single fresh(cfg);
    load_world(fresh.drv, cur, codes, true);
    fresh.drv.setup();
    sm::ForceBody fb;
    fb.id = 1;
    const std::vector<sm::ForceResult> a = s.drv.forces("f", std::span<const sm::ForceBody>(&fb, 1)), b = fresh.drv.forces("f", std::span<const sm::ForceBody>(&fb, 1));
    REQUIRE((a.size() == 1 && b.size() == 1));
    CHECK(std::memcmp(a[0].R.data(), b[0].R.data(), sizeof(a[0].R)) == 0);
    CHECK(a[0].links > 0);
}
