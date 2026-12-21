#include <ostream>

#include <doctest/doctest.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <memory>
#include <optional>
#include <random>
#include <string>
#include <vector>

#include "base/error.hpp"
#include "base/exact_sum.hpp"
#include "reference/pair_rig.hpp"

using namespace turbolbm_m13b;

namespace {

struct ScaleCase {
    const char* label;
    std::optional<double> bound;
    std::optional<int> s;
    int expect_s;
};

const std::vector<ScaleCase>& scale_cases() {
    static const std::vector<ScaleCase> v = {{"bound 2^-80", std::ldexp(1.0, -80), std::nullopt, 142}, {"bound 1e-6", 1e-6, std::nullopt, 81},  {"bound 1", 1.0, std::nullopt, 62},
                                             {"bound 3", 3.0, std::nullopt, 60},                       {"bound 2^40", std::ldexp(1.0, 40), std::nullopt, 22}, {"s = -10", std::nullopt, -10, -10},
                                             {"s = 100", std::nullopt, 100, 100}};
    return v;
}

sm::ExactScale scale_of(const ScaleCase& c) {
    sm::ExactScale e;
    e.bound = c.bound;
    e.s = c.s;
    return e;
}

std::vector<float> random_view(const HostState& hs, int s, std::uint32_t seed) {
    const std::size_t q = static_cast<std::size_t>(hs.L->q), n_cells = static_cast<std::size_t>(hs.n_cells);
    std::mt19937 g(seed);
    std::vector<float> v(q * n_cells, 0.0f);
    std::vector<std::size_t> updated;
    for (std::size_t n = 0; n < n_cells; ++n)
        if (hs.updated(n)) updated.push_back(n);
    REQUIRE(updated.size() >= 2);
    for (const std::size_t n : updated)
        for (std::size_t k = 0; k < q; ++k) {
            const int b = static_cast<int>(g() % 40u);
            const double mant = 0.5 + 0.5 * turbolbm_m09b::uniform(g);
            const double x = std::ldexp(mant, 62 - s - b);
            v[k * n_cells + n] = static_cast<float>((g() & 1u) ? -x : x);
        }
    const float limit = std::ldexp(1.0f, 62 - s);
    v[1 * n_cells + updated.front()] = limit;
    v[(q - 1) * n_cells + updated.back()] = -limit;
    return v;
}

struct Expect {
    turbolbm::Fixed128 mass;
    std::array<turbolbm::Fixed128, 3> momentum;
    std::uint64_t cells = 0;
};

Expect integer_reference(const HostState& hs, const std::vector<float>& v, int s) {
    const std::size_t q = static_cast<std::size_t>(hs.L->q), n_cells = static_cast<std::size_t>(hs.n_cells);
    REQUIRE(v.size() == q * n_cells);
    Expect e;
    for (std::size_t n = n_cells; n-- > 0;) {
        if (!hs.updated(n)) continue;
        ++e.cells;
        for (std::size_t k = 0; k < q; ++k) {
            const std::optional<std::int64_t> iv = turbolbm::to_fixed(static_cast<double>(v[k * n_cells + n]), s);
            REQUIRE(iv.has_value());
            e.mass.add(*iv);
            for (std::size_t a = 0; a < 3; ++a) {
                const int c = hs.L->c[k][a];
                if (c > 0) e.momentum[a].add(*iv);
                else if (c < 0) e.momentum[a].add(-*iv);
            }
        }
    }
    return e;
}

Expect integer_reference_all(const HostState& hs, const std::vector<float>& v, int s) {
    const std::size_t q = static_cast<std::size_t>(hs.L->q), n_cells = static_cast<std::size_t>(hs.n_cells);
    Expect e = integer_reference(hs, v, s);
    for (std::size_t n = 0; n < n_cells; ++n)
        if (!hs.updated(n))
            for (std::size_t k = 0; k < q; ++k) REQUIRE(v[k * n_cells + n] == 0.0f);
    return e;
}

std::unique_ptr<sm::Driver> make_driver(sm::BuiltModel& built, std::uint32_t work_group, const HostState& hs, bool load = true) {
    sm::DriverOptions opt;
    opt.reduce_work_group = work_group;
    auto d = std::make_unique<sm::Driver>(be::test_device(), built, sm::prototype_schedule(built.source, built.active, built.config), opt);
    const md::BitGroup* kind = built.registry.celltypes.find("kind");
    REQUIRE(kind != nullptr);
    if (!load) return d;
    turbolbm_m09b::State st(static_cast<std::size_t>(hs.n_cells));
    for (std::size_t n = 0; n < st.celltype.size(); ++n) st.celltype[n] = kind->code(kind_name(hs.kind[n]));
    st.rho = hs.rho;
    st.u.assign(hs.u.begin(), hs.u.begin() + static_cast<std::ptrdiff_t>(static_cast<std::size_t>(hs.L->dim) * st.celltype.size()));
    turbolbm_m09b::load_state(*d, built, st);
    return d;
}

template <class F>
bool throws_arch33(F&& f, const std::string& prefix = "ARCH-33") {
    try {
        f();
    } catch (const turbolbm::Error& e) {
        INFO("message: " << e.what());
        return e.kind() == turbolbm::ErrorKind::InvalidArgument && std::string(e.what()).rfind(prefix, 0) == 0;
    }
    return false;
}

template <class F>
bool throws_invalid(F&& f) {
    try {
        f();
    } catch (const turbolbm::Error& e) {
        INFO("message: " << e.what());
        return e.kind() == turbolbm::ErrorKind::InvalidArgument;
    }
    return false;
}

struct FractionalCounts {
    std::size_t integers = 0, quarters = 0, eighths = 0, ties = 0, small_to_zero = 0, small_to_one = 0;
};
std::vector<float> fractional_view(const HostState& hs, int s, std::uint32_t seed, FractionalCounts& c) {
    const std::size_t q = static_cast<std::size_t>(hs.L->q), n_cells = static_cast<std::size_t>(hs.n_cells);
    std::mt19937 g(seed);
    std::vector<float> v(q * n_cells, 0.0f);
    for (std::size_t n = 0; n < n_cells; ++n) {
        if (!hs.updated(n)) continue;
        for (std::size_t k = 0; k < q; ++k) {
            double scaled = 0.0;
            switch (g() % 3u) {
                case 0: {
                    const std::uint32_t j = g() % 8u;
                    scaled = static_cast<double>(g() % (1u << 20)) + static_cast<double>(j) / 8.0;
                    if (j == 0) ++c.integers;
                    else if (j == 4) ++c.ties;
                    else if (j % 2 == 0) ++c.quarters;
                    else ++c.eighths;
                    break;
                }
                case 1: {
                    const std::uint32_t m = 1u + g() % ((1u << 24) - 1u);
                    scaled = static_cast<double>(m) / 16777216.0;
                    if (m <= (1u << 23)) ++c.small_to_zero;
                    else ++c.small_to_one;
                    break;
                }
                default:
                    scaled = static_cast<double>(g() % (1u << 20)) + 0.5;
                    ++c.ties;
                    break;
            }
            if (g() & 1u) scaled = -scaled;
            v[k * n_cells + n] = static_cast<float>(std::ldexp(scaled, -s));
        }
    }
    return v;
}

enum class Rule { truncate, half_away, floor_, drop_small };
turbolbm::Fixed128 mass_by_rule(const HostState& hs, const std::vector<float>& v, int s, Rule rule) {
    const std::size_t q = static_cast<std::size_t>(hs.L->q), n_cells = static_cast<std::size_t>(hs.n_cells);
    turbolbm::Fixed128 m;
    for (std::size_t n = 0; n < n_cells; ++n) {
        if (!hs.updated(n)) continue;
        for (std::size_t k = 0; k < q; ++k) {
            const double x = std::ldexp(static_cast<double>(v[k * n_cells + n]), s);
            double r = 0.0;
            switch (rule) {
                case Rule::truncate: r = std::trunc(x); break;
                case Rule::half_away: r = std::round(x); break;
                case Rule::floor_: r = std::floor(x); break;
                case Rule::drop_small: r = std::fabs(x) < 1.0 ? 0.0 : std::nearbyint(x); break;
            }
            m.add(static_cast<std::int64_t>(r));
        }
    }
    return m;
}

void check_sums(const sm::IncomingSums& got, const Expect& want, int s, std::uint64_t step) {
    CHECK(got.s == s);
    CHECK(got.step == step);
    CHECK(got.cells == want.cells);
    CHECK(got.mass_raw == want.mass);
    for (std::size_t a = 0; a < 3; ++a) {
        INFO("momentum axis " << a);
        CHECK(got.momentum_raw[a] == want.momentum[a]);
    }
}

}

TEST_CASE("device sum equals the integer reference for every work-group size") {
    const std::uint32_t sizes[4] = {1, 2, 64, 256};
    for (const char* lat : {"d2q9", "d3q19"}) {
        const Row row{lat_spec(lat), Coll::srt, md::Elem::f32, md::WallMode::one_step};
        md::ModelConfig cfg = config_of(row, "streaming.inplace");
        cfg.modules.push_back("observe.sums");
        be::Device& dev = be::test_device();
        sm::BuiltModel built = sm::build_model(dev, modules(), cfg);
        const HostState hs = make_state(row.lat, Fractions{0.15, 0.0, 0.0});
        const std::size_t n_cells = static_cast<std::size_t>(hs.n_cells);
        std::size_t n_walls = 0;
        for (std::size_t n = 0; n < n_cells; ++n) n_walls += hs.updated(n) ? 0u : 1u;
        REQUIRE(n_walls > 0);

        std::vector<std::vector<float>> views;
        std::vector<Expect> expected;
        for (std::size_t i = 0; i < scale_cases().size(); ++i) {
            const ScaleCase& sc = scale_cases()[i];
            if (sc.bound) CHECK(turbolbm::exact_scale(*sc.bound) == sc.expect_s);
            views.push_back(random_view(hs, sc.expect_s, 20261118u + static_cast<std::uint32_t>(i)));
            expected.push_back(integer_reference(hs, views.back(), sc.expect_s));
        }

        for (const std::uint32_t L : sizes) {
            INFO("lattice " << lat << ", reduce_work_group " << L);
            std::unique_ptr<sm::Driver> drv = make_driver(built, L, hs);
            drv->setup();
            for (std::size_t i = 0; i < scale_cases().size(); ++i) {
                const ScaleCase& sc = scale_cases()[i];
                INFO("scale " << sc.label);
                std::vector<float> written = views[i];
                for (std::size_t n = 0; n < n_cells; ++n)
                    if (!hs.updated(n))
                        for (std::size_t k = 0; k < static_cast<std::size_t>(hs.L->q); ++k) written[k * n_cells + n] = 3.0f;
                drv->write_incoming("f", written);
                const sm::IncomingSums got = drv->sum_incoming("f", scale_of(sc));
                check_sums(got, expected[i], sc.expect_s, 0);
            }

            {
                const be::TransferStats t0 = dev.transfer_stats();
                (void)drv->sum_incoming("f");
                const be::TransferStats t1 = dev.transfer_stats();
                CHECK(t1.to_host_bytes - t0.to_host_bytes == 96u);
            }

            for (const int fs : {62, 100, -10}) {
                INFO("fractional contributions at s = " << fs);
                FractionalCounts counts;
                const std::vector<float> fv = fractional_view(hs, fs, 4242u + static_cast<std::uint32_t>(fs + 10), counts);
                const Expect fwant = integer_reference(hs, fv, fs);
                if (L == 1u)
                    MESSAGE("s = " << fs << ": integers " << counts.integers << ", quarters and three quarters " << counts.quarters << ", eighths " << counts.eighths << ", ties " << counts.ties
                                   << ", below one unit rounding to 0: " << counts.small_to_zero << ", to 1: " << counts.small_to_one);
                CHECK(counts.quarters > 0);
                CHECK(counts.eighths > 0);
                CHECK(counts.ties > 0);
                CHECK(counts.small_to_zero > 0);
                CHECK(counts.small_to_one > 0);
                for (const Rule rule : {Rule::truncate, Rule::half_away, Rule::floor_, Rule::drop_small}) CHECK_FALSE(mass_by_rule(hs, fv, fs, rule) == fwant.mass);
                sm::ExactScale es;
                es.s = fs;
                drv->write_incoming("f", fv);
                check_sums(drv->sum_incoming("f", es), fwant, fs, 0);
            }

            {
                const float sentinel = 0.75f;
                std::vector<std::byte> fill(drv->read_field("f").size());
                for (std::size_t i = 0; i + sizeof(float) <= fill.size(); i += sizeof(float)) std::memcpy(&fill[i], &sentinel, sizeof(float));
                drv->write_field("f", fill);
                const std::vector<float> good = random_view(hs, 62, 555u);
                drv->write_incoming("f", good);
                const std::vector<std::byte> raw = drv->read_field("f");
                std::size_t at_sentinel = 0;
                for (std::size_t i = 0; i + sizeof(float) <= raw.size(); i += sizeof(float)) {
                    float f = 0.0f;
                    std::memcpy(&f, &raw[i], sizeof(float));
                    at_sentinel += f == sentinel ? 1u : 0u;
                }
                CHECK(at_sentinel == static_cast<std::size_t>(hs.L->q) * n_walls);
                const Expect want = integer_reference(hs, good, 62);
                check_sums(drv->sum_incoming("f"), want, 62, 0);
                turbolbm::Fixed128 all = want.mass;
                for (std::size_t w = 0; w < n_walls * static_cast<std::size_t>(hs.L->q); ++w) all.add(*turbolbm::to_fixed(static_cast<double>(sentinel), 62));
                CHECK_FALSE(all == want.mass);
            }

            if (L == 64u) {
                const std::string d = drv->describe();
                const std::size_t at = d.find("reductions: ");
                REQUIRE(at != std::string::npos);
                const std::string line = d.substr(at, d.find('\n', at) - at);
                CHECK(line.find("sum_incoming_f") != std::string::npos);
                CHECK(line.find("exact_combine") != std::string::npos);
                CHECK(line.find("sum_incoming_f") < line.find("exact_combine"));
                CHECK(line.find("work group 64") != std::string::npos);
                const std::uint64_t groups = (hs.n_cells + 63u) / 64u;
                CHECK(line.find("partial sums " + std::to_string(groups * 6u * 16u) + " bytes") != std::string::npos);
            }

            {
                const std::vector<float> good = random_view(hs, 62, 777u);
                const Expect want = integer_reference(hs, good, 62);
                std::size_t first_updated = 0;
                while (!hs.updated(first_updated)) ++first_updated;
                for (const float bad : {2.0f, 1.5f, -1.5f, std::nextafter(1.0f, 2.0f), std::nextafter(-1.0f, -2.0f), std::numeric_limits<float>::quiet_NaN(), std::numeric_limits<float>::infinity(),
                                        -std::numeric_limits<float>::infinity(), -2.0f}) {
                    INFO("bad contribution " << bad);
                    std::vector<float> v = good;
                    v[2 * n_cells + first_updated] = bad;
                    drv->write_incoming("f", v);
                    CHECK(throws_arch33([&] { (void)drv->sum_incoming("f"); }));
                    drv->write_incoming("f", good);
                    check_sums(drv->sum_incoming("f"), want, 62, 0);
                }
                sm::ExactScale both;
                both.bound = 1.0;
                both.s = 62;
                CHECK(throws_arch33([&] { (void)drv->sum_incoming("f", both); }));
                check_sums(drv->sum_incoming("f"), want, 62, 0);
            }
        }

        {
            std::unique_ptr<sm::Driver> drv = make_driver(built, 64, hs);
            CHECK(throws_invalid([&] { (void)drv->sum_incoming("f"); }));
            drv->setup();
            CHECK_NOTHROW((void)drv->sum_incoming("f"));
        }

        for (const std::uint32_t L : {0u, 3u, 512u}) {
            INFO("lattice " << lat << ", reduce_work_group " << L);
            std::unique_ptr<sm::Driver> drv = make_driver(built, L, hs);
            drv->setup();
            CHECK(throws_arch33([&] { (void)drv->sum_incoming("f"); }, "ARCH-33: reduce_work_group " + std::to_string(L)));
            CHECK_NOTHROW((void)drv->incoming("f"));
        }

        for (const std::uint32_t L : sizes) {
            INFO("lattice " << lat << ", reduce_work_group " << L << ", restored with phase 1");
            sm::RawState s6;
            {
                std::unique_ptr<sm::Driver> a = make_driver(built, L, hs);
                a->setup();
                a->run(5, "lean");
                s6 = a->raw_state();
                REQUIRE(s6.step == 5);
            }
            s6.step = 6;
            std::unique_ptr<sm::Driver> drv = make_driver(built, L, hs, false);
            drv->restore(s6);
            REQUIRE(drv->step() == 6);
            for (const std::uint64_t t : {6u, 7u}) {
                INFO("T = " << t);
                if (t == 7u) drv->run(1, "lean");
                REQUIRE(drv->step() == t);
                const std::vector<float> inc = drv->incoming("f");
                check_sums(drv->sum_incoming("f"), integer_reference_all(hs, inc, 62), 62, t);
            }
        }

        for (const std::uint32_t L : sizes) {
            INFO("lattice " << lat << ", reduce_work_group " << L << ", after run(20)");
            std::unique_ptr<sm::Driver> drv = make_driver(built, L, hs);
            drv->setup();
            drv->run(20, "lean");
            REQUIRE(drv->step() == 20);
            for (const std::uint64_t t : {20u, 21u}) {
                INFO("T = " << t);
                if (t == 21u) {
                    drv->run(1, "lean");
                    REQUIRE(drv->step() == 21);
                }
                const std::vector<float> inc = drv->incoming("f");
                const Expect want = integer_reference_all(hs, inc, 62);
                check_sums(drv->sum_incoming("f"), want, 62, t);
                check_sums(drv->sum_incoming("f", scale_of(scale_cases()[2])), want, 62, t);
                sm::ExactScale four;
                four.bound = 4.0;
                const sm::IncomingSums coarse = drv->sum_incoming("f", four);
                CHECK(coarse.s == 60);
                CHECK(coarse.cells == want.cells);
                const Expect want4 = integer_reference_all(hs, inc, 60);
                CHECK(coarse.mass_raw == want4.mass);
            }
        }
    }
}

TEST_CASE("device sum of a two-array program with software f16s equals the integer reference of the values the device holds") {
    const Row row{lat_spec("d3q19"), Coll::srt, md::Elem::f16s, md::WallMode::one_step};
    md::ModelConfig cfg = config_of(row, "streaming.two_array");
    cfg.modules.push_back("observe.sums");
    sm::BuiltModel built = sm::build_model(be::test_device(), modules(), cfg);
    const HostState hs = make_state(row.lat, Fractions{0.15, 0.0, 0.0});
    const std::size_t q = static_cast<std::size_t>(hs.L->q), n_cells = static_cast<std::size_t>(hs.n_cells);
    std::mt19937 g(20261118u);
    std::vector<float> written(q * n_cells, 0.0f);
    for (std::size_t n = 0; n < n_cells; ++n)
        if (hs.updated(n))
            for (std::size_t k = 0; k < q; ++k) {
                const double x = std::ldexp(0.5 + 0.5 * turbolbm_m09b::uniform(g), -2 - static_cast<int>(g() % 8u));
                written[k * n_cells + n] = static_cast<float>((g() & 1u) ? -x : x);
            }
    std::optional<sm::IncomingSums> first;
    for (const std::uint32_t L : {1u, 256u}) {
        INFO("reduce_work_group " << L);
        std::unique_ptr<sm::Driver> drv = make_driver(built, L, hs);
        drv->setup();
        drv->write_incoming("f", written);
        for (const std::uint64_t t : {0u}) {
            INFO("T = " << t);
            REQUIRE(drv->step() == t);
            const std::vector<float> held = drv->incoming("f");
            if (t == 0u) {
                std::size_t rounded = 0;
                for (std::size_t i = 0; i < held.size(); ++i) rounded += held[i] != written[i] ? 1u : 0u;
                MESSAGE("f16s: " << rounded << " of " << held.size() << " written values were rounded by the store");
            }
            {
                double biggest = 0.0;
                std::size_t not_finite = 0;
                for (const float f : held) {
                    if (!std::isfinite(f)) ++not_finite;
                    else biggest = std::max(biggest, std::fabs(static_cast<double>(f)));
                }
                MESSAGE("held values at T = " << t << ": largest magnitude " << biggest << ", not finite " << not_finite);
            }
            const Expect want = integer_reference_all(hs, held, 62);
            const sm::IncomingSums got = drv->sum_incoming("f");
            check_sums(got, want, 62, t);
            if (t == 0u && L == 1u) first = got;
            if (t == 0u && L == 256u) {
                REQUIRE(first.has_value());
                CHECK(got.mass_raw == first->mass_raw);
            }
        }
    }
}
