#include <doctest/doctest.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <limits>
#include <string>
#include <vector>

#include "val_rig.hpp"

using namespace turbolbm_l2;

namespace {

struct Tier {
    std::string name;
    std::string suffix;
    std::vector<int> seeds;
    std::uint64_t t_end, dt;
    std::vector<std::uint64_t> balance_times;
    std::vector<PropRow> rows;
};

constexpr double kBalanceBound = 2.0e-10;
constexpr double kBalanceRatio = 5.0;

struct Counters {
    std::size_t sums = 0, incoming_reads = 0, writes = 0;
    std::size_t bytes_read(std::size_t incoming_bytes) const { return sums * 96 + (incoming_reads + writes) * incoming_bytes; }
};

struct RowOut {
    double mass_worst = 0.0, momentum_worst = 0.0, balance_worst = 0.0, balance_ratio_max = 0.0, dS_max = 0.0;
};

const turbolbm::Fixed128 kTwo59 = [] {
    turbolbm::Fixed128 f;
    f.add(std::int64_t{1} << 59);
    return f;
}();

std::pair<sm::IncomingSums, sm::IncomingSums> add_one_eighth(sm::Driver& drv, std::size_t cell, int k, std::size_t N, Counters& cnt, std::size_t count = 1) {
    std::vector<float> v = drv.incoming("f");
    ++cnt.incoming_reads;
    for (std::size_t i = 0; i < count; ++i) {
        float& y = v[static_cast<std::size_t>(k) * N + cell + i];
        y = std::floor(y * 1048576.0f) / 1048576.0f;
    }
    drv.write_incoming("f", v);
    ++cnt.writes;
    const sm::IncomingSums before = drv.sum_incoming("f");
    ++cnt.sums;
    for (std::size_t i = 0; i < count; ++i) v[static_cast<std::size_t>(k) * N + cell + i] += 0.125f;
    drv.write_incoming("f", v);
    ++cnt.writes;
    const sm::IncomingSums after = drv.sum_incoming("f");
    ++cnt.sums;
    return {before, after};
}

void run_row(const PropRow& r, const Tier& tier, TextCsv& mass_csv, TextCsv& mom_csv, TextCsv& bal_csv) {
    const std::string label = row_name(r);
    const turbolbm::Lattice& lat = lattice_of(r.lat);
    const turbolbm_geom::Box box = box_of(r.lat);
    const std::size_t N = box.cells();
    const bool f32 = r.store == Store::f32;
    const double bm = val7_mass_bound(r.store), bp = val7_momentum_bound(r.lat, r.op, r.store);
    Counters cnt;
    RowOut out;

    sm::BuiltModel built = build_row(r, false);

    std::vector<std::uint64_t> times;
    if (f32) times = tier.balance_times;
    for (std::uint64_t t = tier.dt; t <= tier.t_end; t += tier.dt) times.push_back(t);
    std::sort(times.begin(), times.end());
    times.erase(std::unique(times.begin(), times.end()), times.end());

    for (const int seed : tier.seeds) {
        INFO(label << ", mass, seed " << seed);
        const Setup su = mass_setup(lat, box, seed);
        if (seed == 0) CHECK(su.fluid == (r.lat == Lat::d2q9 ? 3770u : 27360u));
        auto drv = make_driver(built);
        turbolbm_m09b::load_state(*drv, built, make_state(built, su.wall, su.rho, su.u));
        drv->setup();
        const sm::IncomingSums s0 = drv->sum_incoming("f");
        ++cnt.sums;
        REQUIRE(s0.cells == su.fluid);
        const double m0 = static_cast<double>(s0.cells) + s0.mass_raw.to_double(62);
        CHECK(m0 > 0.99 * static_cast<double>(su.fluid));
        CHECK(m0 < 1.01 * static_cast<double>(su.fluid));
        if (seed == tier.seeds.front()) {
            const HostSums h = host_sums(lat, drv->incoming("f"));
            ++cnt.incoming_reads;
            CHECK(h.mass == s0.mass_raw);
            for (std::size_t a = 0; a < 3; ++a) CHECK(h.momentum[a] == s0.momentum_raw[a]);
        }
        mass_csv.row(label + "," + std::to_string(seed) + "," + "0", {0.0, bm});

        sm::IncomingSums last = s0;
        for (const std::uint64_t t : times) {
            if (drv->step() < t) drv->run(t - drv->step(), "lean");
            REQUIRE(drv->step() == t);
            if (t > 0 && t % tier.dt == 0) {
                const sm::IncomingSums st = drv->sum_incoming("f");
                ++cnt.sums;
                last = st;
                const double drift = minus(st.mass_raw, s0.mass_raw) / m0;
                mass_csv.row(label + "," + std::to_string(seed) + "," + std::to_string(t), {drift, bm});
                out.mass_worst = std::max(out.mass_worst, std::fabs(drift));
                INFO("t " << t << ", mass drift " << drift << ", bound " << bm);
                CHECK(std::isfinite(drift));
                CHECK(std::fabs(drift) < bm);
            }
            if (f32 && std::find(tier.balance_times.begin(), tier.balance_times.end(), t) != tier.balance_times.end()) {
                const std::vector<float> before = drv->incoming("f");
                ++cnt.incoming_reads;
                const sm::IncomingSums sb = drv->sum_incoming("f");
                drv->run(1, "lean");
                const sm::IncomingSums sa = drv->sum_incoming("f");
                cnt.sums += 2;
                const double dS = minus(sa.mass_raw, sb.mass_raw);
                const double residual = std::fabs(dS - kOmega * rounding_term(before, su.wall, lat.q)) / m0;
                const double ds_rel = std::fabs(dS) / m0;
                bal_csv.row(label + "," + std::to_string(seed) + "," + std::to_string(t), {residual, kBalanceBound, ds_rel});
                out.balance_worst = std::max(out.balance_worst, residual);
                out.dS_max = std::max(out.dS_max, ds_rel);
                out.balance_ratio_max = std::max(out.balance_ratio_max, residual > 0.0 ? ds_rel / residual : std::numeric_limits<double>::infinity());
                INFO("balance at t " << t << ": residual " << residual << ", |dS|/M0 " << ds_rel << ", bound " << kBalanceBound);
                if (r.op != Op::mrt) CHECK(residual <= kBalanceBound);
            }
        }
        if (f32) {
            const auto [b, a] = add_one_eighth(*drv, su.first_fluid, 0, N, cnt);
            turbolbm::Fixed128 want = b.mass_raw;
            want += kTwo59;
            CHECK(a.mass_raw == want);
            const double drift = minus(a.mass_raw, s0.mass_raw) / m0;
            INFO("control drift " << drift);
            CHECK(drift > bm);
        }
        (void)last;
    }

    for (const int seed : tier.seeds) {
        INFO(label << ", momentum, seed " << seed);
        const Setup su = momentum_setup(lat, box, seed);
        auto drv = make_driver(built);
        turbolbm_m09b::load_state(*drv, built, make_state(built, su.wall, su.rho, su.u));
        drv->setup();
        const sm::IncomingSums s0 = drv->sum_incoming("f");
        ++cnt.sums;
        REQUIRE(s0.cells == su.fluid);
        const double m0 = static_cast<double>(s0.cells) + s0.mass_raw.to_double(62);
        const auto drift_of = [&](const sm::IncomingSums& s) {
            double norm2 = 0.0;
            for (int a = 0; a < lat.dim; ++a) {
                const double d = minus(s.momentum_raw[static_cast<std::size_t>(a)], s0.momentum_raw[static_cast<std::size_t>(a)]);
                norm2 += d * d;
            }
            return std::sqrt(norm2) / (m0 * 0.05);
        };
        mom_csv.row(label + "," + std::to_string(seed) + "," + "0", {0.0, bp});
        for (std::uint64_t t = tier.dt; t <= tier.t_end; t += tier.dt) {
            drv->run(t - drv->step(), "lean");
            REQUIRE(drv->step() == t);
            const sm::IncomingSums st = drv->sum_incoming("f");
            ++cnt.sums;
            const double drift = drift_of(st);
            mom_csv.row(label + "," + std::to_string(seed) + "," + std::to_string(t), {drift, bp});
            out.momentum_worst = std::max(out.momentum_worst, drift);
            INFO("t " << t << ", momentum drift " << drift << ", bound " << bp);
            CHECK(std::isfinite(drift));
            CHECK(drift < bp);
        }
        if (f32) {
            REQUIRE(lat.c[1][0] == 1);
            REQUIRE(lat.c[1][1] == 0);
            REQUIRE(lat.c[1][2] == 0);
            const auto [b1, a1] = add_one_eighth(*drv, su.first_fluid, 1, N, cnt);
            turbolbm::Fixed128 want = b1.momentum_raw[0];
            want += kTwo59;
            CHECK(a1.momentum_raw[0] == want);
            for (std::size_t c = 1; c < 3; ++c) CHECK(a1.momentum_raw[c] == b1.momentum_raw[c]);
            const auto [b2, a2] = add_one_eighth(*drv, su.first_fluid + 1, 1, N, cnt, 16);
            turbolbm::Fixed128 want16 = b2.momentum_raw[0];
            for (int i = 0; i < 16; ++i) want16 += kTwo59;
            CHECK(a2.momentum_raw[0] == want16);
            const double kicked = drift_of(a2);
            INFO("control momentum drift " << kicked << ", bound " << bp);
            CHECK(kicked > bp);
        }
    }

    MESSAGE("[VAL-7 " << tier.name << "] " << label << ": mass drift max " << out.mass_worst << " (bound " << bm << ", margin x" << (out.mass_worst > 0 ? bm / out.mass_worst : 0.0) << "); momentum drift max " << out.momentum_worst
                      << " (bound " << bp << ", margin x" << (out.momentum_worst > 0 ? bp / out.momentum_worst : 0.0) << ")");
    if (f32) {
        MESSAGE("[VAL-7 " << tier.name << " balance] " << label << ": largest residual / M(0) " << out.balance_worst << " (bound " << kBalanceBound << std::string(r.op == Op::mrt ? ", MRT reported only: the balance term does not model MRT" : ", asserted")
                          << "), largest |dS| / M(0) " << out.dS_max << ", largest |dS| / residual " << out.balance_ratio_max << " (control: at least " << kBalanceRatio << ")");
        if (r.op != Op::mrt) CHECK_MESSAGE(out.balance_ratio_max >= kBalanceRatio, label << ": the balance term does not dominate the residual at any sampled step");
        if (r.op == Op::mrt)
            MESSAGE("[VAL-7 " << tier.name << " MRT drift] " << label << ": mass drift " << out.mass_worst << " against the f32 bound " << bm << " (margin x" << (out.mass_worst > 0 ? bm / out.mass_worst : 0.0) << ")");
    }
    MESSAGE("[VAL-7 " << tier.name << " cost] " << label << ": " << cnt.sums << " sum_incoming calls (96 bytes each), " << cnt.incoming_reads << " incoming() readbacks and " << cnt.writes << " write_incoming calls of "
                      << N * static_cast<std::size_t>(lat.q) * 4 << " bytes");
}

void run_tier(const Tier& tier) {
    TextCsv mass_csv("row,seed,t,value,bound"), mom_csv("row,seed,t,value,bound"), bal_csv("row,seed,t,value,bound,dS_rel");
    for (const PropRow& r : tier.rows) {
        INFO("row " << row_name(r) << " (" << tier.name << ")");
        run_row(r, tier, mass_csv, mom_csv, bal_csv);
    }
    const std::filesystem::path dir = turbolbm_m08::output_dir("m112_val7");
    mass_csv.write(dir / ("mass" + tier.suffix + ".csv"));
    mom_csv.write(dir / ("momentum" + tier.suffix + ".csv"));
    bal_csv.write(dir / ("balance" + tier.suffix + ".csv"));
}

}

TEST_CASE("mass and momentum conservation on the device sums, short form") {
    Tier tier{"l2", "", {0}, 2000, 500, {0, 100, 500, 1000, 1999}, {}};
    for (const auto& [l, c] : lattice_operator_pairs()) tier.rows.push_back({l, c, Store::f32});
    tier.rows.push_back({Lat::d2q9, Op::srt, Store::f16s});
    tier.rows.push_back({Lat::d2q9, Op::trt, Store::f16c});
    tier.rows.push_back({Lat::d3q19, Op::trt, Store::f16s});
    tier.rows.push_back({Lat::d3q19, Op::srt, Store::f16c});
    REQUIRE(tier.rows.size() == 15);
    run_tier(tier);
}

TEST_CASE("mass and momentum conservation on the device sums, stated form" * doctest::test_suite("long")) {
    Tier tier{"long", "_long", {0, 1, 2, 3}, 10000, 1000, {0, 100, 500, 1000, 1999, 5000, 9999}, {}};
    for (const auto& [l, c] : lattice_operator_pairs())
        for (const Store s : {Store::f32, Store::f16s, Store::f16c}) tier.rows.push_back({l, c, s});
    REQUIRE(tier.rows.size() == 33);
    run_tier(tier);
}
