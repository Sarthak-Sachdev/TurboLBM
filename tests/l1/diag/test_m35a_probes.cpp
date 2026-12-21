#include <doctest/doctest.h>

#include <cstdint>
#include <cstring>
#include <string>
#include <vector>

#include "diag_rig.hpp"

using namespace turbolbm_m35a;

namespace {

bool throws_invalid(auto&& fn) {
    try {
        fn();
    } catch (const turbolbm::Error& e) {
        return e.kind() == turbolbm::ErrorKind::InvalidArgument;
    }
    return false;
}

const std::vector<std::array<std::uint32_t, 3>>& points() {
    static const std::vector<std::array<std::uint32_t, 3>> p{{5, 4, 3}, {1, 1, 1}, {0, 0, 0}, {11, 9, 7}, {6, 9, 2}, {3, 5, 4}, {8, 2, 6}};
    return p;
}
std::vector<std::uint64_t> point_cells() {
    std::vector<std::uint64_t> c;
    for (const auto& p : points()) c.push_back(cell(p[0], p[1], p[2]));
    return c;
}

sm::ProbeSeries series(const std::string& field, std::uint64_t start, std::uint64_t every, std::uint32_t flush) {
    sm::ProbeSeries s;
    s.field = field;
    s.cells = point_cells();
    s.start = start;
    s.every = every;
    s.flush = flush;
    return s;
}

std::vector<float> host_values(const std::vector<float>& f, std::uint32_t components) {
    std::vector<float> v;
    for (const auto& p : points())
        for (std::uint32_t c = 0; c < components; ++c) v.push_back(at(f, c, p[0], p[1], p[2]));
    return v;
}

bool same_bits(const std::vector<float>& a, const std::vector<float>& b) { return a.size() == b.size() && (a.empty() || std::memcmp(a.data(), b.data(), a.size() * sizeof(float)) == 0); }

std::uint64_t to_host() { return be::test_device().transfer_stats().to_host_bytes; }

}

TEST_CASE("probes: 7 points every 3 steps with flush 4 over 30 steps equal the values of read at those times") {
    Rig r;
    r.drv.setup();
    const std::size_t id_u = r.drv.add_probe_series(series("u", 3, 3, 4));
    const std::size_t id_rho = r.drv.add_probe_series(series("rho", 5, 5, 3));
    CHECK(id_u != id_rho);
    r.drv.run(30);

    CHECK(r.drv.valid_time("u").value_or(999) == 30);

    Rig q;
    q.drv.setup();
    std::vector<std::pair<std::uint64_t, std::vector<float>>> ref_u, ref_rho;
    for (std::uint64_t t = 1; t <= 30; ++t) {
        q.drv.run(1);
        if (t % 3 == 0) ref_u.emplace_back(t, host_values(floats(q.drv.read("u")), 3));
        if (t % 5 == 0) ref_rho.emplace_back(t, host_values(floats(q.drv.read("rho")), 1));
    }
    REQUIRE(ref_u.size() == 10);
    REQUIRE(ref_rho.size() == 6);

    const std::vector<sm::ProbeSample> got_u = r.drv.take_probe_series(id_u);
    const std::vector<sm::ProbeSample> got_rho = r.drv.take_probe_series(id_rho);
    REQUIRE(got_u.size() == ref_u.size());
    REQUIRE(got_rho.size() == ref_rho.size());
    for (std::size_t k = 0; k < got_u.size(); ++k) {
        INFO("u sample " << k);
        CHECK(got_u[k].step == ref_u[k].first);
        CHECK(got_u[k].values.size() == 7u * 3u);
        CHECK(same_bits(got_u[k].values, ref_u[k].second));
    }
    for (std::size_t k = 0; k < got_rho.size(); ++k) {
        INFO("rho sample " << k);
        CHECK(got_rho[k].step == ref_rho[k].first);
        CHECK(got_rho[k].values.size() == 7u);
        CHECK(same_bits(got_rho[k].values, ref_rho[k].second));
    }
    CHECK(!same_bits(got_u.front().values, got_u.back().values));

    CHECK(r.drv.take_probe_series(id_u).empty());

    r.drv.run(6);
    for (std::uint64_t t = 31; t <= 36; ++t) {
        q.drv.run(1);
        if (t % 3 == 0) ref_u.emplace_back(t, host_values(floats(q.drv.read("u")), 3));
    }
    const std::vector<sm::ProbeSample> more = r.drv.take_probe_series(id_u);
    REQUIRE(more.size() == 2);
    CHECK(more[0].step == 33);
    CHECK(more[1].step == 36);
    CHECK(same_bits(more[0].values, ref_u[10].second));
    CHECK(same_bits(more[1].values, ref_u[11].second));
}

TEST_CASE("probes: the number of device-to-host transfers is ceil(samples / flush), none per sample") {
    struct Case { std::uint64_t steps; std::uint32_t samples, transfers; };
    const std::uint32_t flush = 4, comps = 3;
    const std::uint64_t ring = static_cast<std::uint64_t>(flush) * 7u * comps * sizeof(float);
    for (const Case c : {Case{30, 10, 3}, Case{36, 12, 3}, Case{12, 4, 1}, Case{9, 3, 1}, Case{39, 13, 4}}) {
        INFO("steps " << c.steps << " samples " << c.samples);
        Rig r;
        r.drv.setup();
        const std::size_t id = r.drv.add_probe_series(series("u", 3, 3, flush));
        const std::uint64_t before = to_host();
        r.drv.run(c.steps);
        const std::vector<sm::ProbeSample> got = r.drv.take_probe_series(id);
        const std::uint64_t bytes = to_host() - before;
        REQUIRE(got.size() == c.samples);
        CHECK(bytes > (c.transfers - 1) * ring);
        CHECK(bytes <= c.transfers * ring);
    }
    {
        Rig r;
        r.drv.setup();
        const std::size_t id = r.drv.add_probe_series(series("u", 1, 1, 1000));
        const std::uint64_t before = to_host();
        r.drv.run(20);
        CHECK(to_host() == before);
        const std::vector<sm::ProbeSample> got = r.drv.take_probe_series(id);
        CHECK(got.size() == 20);
        const std::uint64_t bytes = to_host() - before;
        CHECK(bytes > 0);
        CHECK(bytes <= 1000ull * 7u * comps * sizeof(float));
    }
}

TEST_CASE("probes: samples taken before a raw_state() are returned after it, in order, and raw_state flushes (nothing is left to read at the take)") {
    Rig r;
    r.drv.setup();
    const std::size_t id = r.drv.add_probe_series(series("u", 3, 3, 4));
    r.drv.run(30);
    const sm::RawState state = r.drv.raw_state();
    CHECK(state.step == 30);
    const std::uint64_t before_take = to_host();
    const std::vector<sm::ProbeSample> got = r.drv.take_probe_series(id);
    CHECK(to_host() == before_take);
    REQUIRE(got.size() == 10);
    for (std::size_t k = 0; k < got.size(); ++k) CHECK(got[k].step == 3 * (k + 1));

    Rig q;
    q.drv.setup();
    const std::size_t idq = q.drv.add_probe_series(series("u", 3, 3, 4));
    q.drv.run(30);
    const std::vector<sm::ProbeSample> ref = q.drv.take_probe_series(idq);
    REQUIRE(ref.size() == 10);
    for (std::size_t k = 0; k < got.size(); ++k) CHECK(same_bits(got[k].values, ref[k].values));
}

TEST_CASE("probes: remove_probe_series drops the series; refusals leave the driver usable") {
    Rig r;
    r.drv.setup();
    const std::size_t id = r.drv.add_probe_series(series("u", 3, 3, 4));
    const std::size_t other = r.drv.add_probe_series(series("rho", 3, 3, 4));
    r.drv.run(9);
    r.drv.remove_probe_series(id);
    CHECK(throws_invalid([&] { (void)r.drv.take_probe_series(id); }));
    CHECK(throws_invalid([&] { r.drv.remove_probe_series(id); }));
    r.drv.run(3);
    const std::vector<sm::ProbeSample> rest = r.drv.take_probe_series(other);
    REQUIRE(rest.size() == 4);
    CHECK(rest[3].step == 12);

    sm::ProbeSeries bad = series("f", 0, 1, 4);
    CHECK(throws_invalid([&] { (void)r.drv.add_probe_series(bad); }));
    bad = series("no_such_field", 0, 1, 4);
    CHECK(throws_invalid([&] { (void)r.drv.add_probe_series(bad); }));
    bad = series("u", 0, 1, 4);
    bad.cells.push_back(kCells);
    CHECK(throws_invalid([&] { (void)r.drv.add_probe_series(bad); }));
    bad = series("u", 0, 1, 4);
    bad.cells.clear();
    CHECK(throws_invalid([&] { (void)r.drv.add_probe_series(bad); }));
    bad = series("u", 0, 1, 4);
    bad.cells.assign(4097, 0);
    CHECK(throws_invalid([&] { (void)r.drv.add_probe_series(bad); }));
    bad = series("u", 0, 0, 4);
    CHECK(throws_invalid([&] { (void)r.drv.add_probe_series(bad); }));
    bad = series("u", 0, 1, 0);
    CHECK(throws_invalid([&] { (void)r.drv.add_probe_series(bad); }));
    sm::ProbeSeries big = series("rho", 13, 1, 2);
    big.cells.assign(4096, 7);
    const std::size_t idb = r.drv.add_probe_series(big);
    r.drv.run(2);
    const std::vector<sm::ProbeSample> bigs = r.drv.take_probe_series(idb);
    REQUIRE(bigs.size() == 2);
    CHECK(bigs[0].values.size() == 4096);
}
