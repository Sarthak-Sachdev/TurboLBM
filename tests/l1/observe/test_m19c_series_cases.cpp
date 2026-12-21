#include <doctest/doctest.h>

#include <algorithm>
#include <array>
#include <cstdint>
#include <limits>
#include <cstring>
#include <string>
#include <vector>

#include "series_rig.hpp"

using namespace turbolbm_m19b;

namespace {

const std::vector<sm::ForceBody> two_bodies = {ser_id(1), ser_id(2)};
constexpr std::uint64_t kSample = 224u * 2u;

}

TEST_CASE("force series: refusals of add, take and remove leave the driver usable") {
    SerFix& f = ser_fix();
    const std::array<double, 3> centre = f.centre();
    const std::vector<sm::ForceBody> one = {ser_id(1)};

    {
        f.side.new_driver();
        f.side.load(f.g);
        CHECK(ser_catch([&] { (void)f.side.drv->add_force_series(ser_series("f", one, 0, 5, 4)); }).invalid());
        f.side.drv->setup();
        const std::size_t id = f.side.drv->add_force_series(ser_series("f", one, 0, 5, 4));
        f.side.drv->run(5);
        CHECK(f.side.drv->take_force_series(id).size() == 1u);
    }
    {
        f.fresh();
        f.side.drv->run(2, "lean");
        const sm::RawState st = f.side.drv->raw_state();
        f.side.new_driver();
        f.side.drv->restore(st);
        CHECK(ser_catch([&] { (void)f.side.drv->take_force_series(0); }).invalid());
        const std::size_t id = f.side.drv->add_force_series(ser_series("f", two_bodies, 0, 5, 4));
        f.side.drv->run(5);
        CHECK(f.side.drv->step() == 7);
        const ForceResults got = f.side.drv->take_force_series(id);
        REQUIRE(got.size() == 2u);
        CHECK(got[0].step == 5u);
        CHECK(got[1].step == 5u);
    }

    f.fresh();
    struct Case {
        const char* what;
        sm::ForceSeries series;
    };
    const std::vector<Case> cases = {
        {"every = 0", ser_series("f", one, 0, 0, 4)},
        {"flush = 0", ser_series("f", one, 0, 5, 0)},
        {"empty body list", ser_series("f", {}, 0, 5, 4)},
        {"a set without a force pass", ser_series("no_such_set", one, 0, 5, 4)},
        {"a body selected by neither id nor user", ser_series("f", std::vector<sm::ForceBody>{sm::ForceBody{}}, 0, 5, 4)},
        {"a body selected by both", ser_series("f", std::vector<sm::ForceBody>{[] { sm::ForceBody b = ser_id(1); b.user = 1; return b; }()}, 0, 5, 4)},
        {"a user value outside 1 to 3", ser_series("f", std::vector<sm::ForceBody>{ser_user(4, centre)}, 0, 5, 4)},
        {"a user body without R", ser_series("f", std::vector<sm::ForceBody>{ser_user(1)}, 0, 5, 4)},
        {"an id without a listed cell and without R", ser_series("f", std::vector<sm::ForceBody>{ser_id(7)}, 0, 5, 4)},
        {"R not finite", ser_series("f", std::vector<sm::ForceBody>{ser_id(1, std::array<double, 3>{std::numeric_limits<double>::quiet_NaN(), 1.0, 0.0})}, 0, 5, 4)},
        {"R_z != 0 on a 2D set", ser_series("f", std::vector<sm::ForceBody>{ser_user(1, std::array<double, 3>{1.0, 1.0, 0.5})}, 0, 5, 4)},
        {"a good body then a bad one (first offence)", ser_series("f", std::vector<sm::ForceBody>{ser_id(1), ser_user(1)}, 0, 5, 4)},
    };
    for (const Case& c : cases) {
        INFO("refusal: " << c.what);
        const Thrown s = ser_catch([&] { (void)f.side.drv->add_force_series(c.series); });
        CHECK(s.invalid());
        if (c.series.every != 0 && c.series.flush != 0 && !c.series.bodies.empty()) {
            const Thrown fo = ser_catch([&] { (void)f.side.drv->forces(c.series.set, c.series.bodies); });
            CHECK(fo.invalid());
            if (fo.starts("CORE-")) CHECK(s.has(fo.what.substr(0, 7)));
            MESSAGE(c.what << ": forces: " << fo.what << " | add_force_series: " << s.what);
        }
        CHECK(f.side.drv->step() == 0);
    }
    CHECK(ser_catch([&] { (void)f.side.drv->take_force_series(12345); }).invalid());
    CHECK(ser_catch([&] { f.side.drv->remove_force_series(12345); }).invalid());
    const std::size_t good = f.side.drv->add_force_series(ser_series("f", two_bodies, 0, 5, 4));
    f.side.drv->remove_force_series(good);
    CHECK(ser_catch([&] { (void)f.side.drv->take_force_series(good); }).invalid());
    CHECK(ser_catch([&] { f.side.drv->remove_force_series(good); }).invalid());
    const std::size_t id = f.side.drv->add_force_series(ser_series("f", two_bodies, 0, 5, 4));
    f.side.drv->run(10);
    const ForceResults got = f.side.drv->take_force_series(id);
    const std::vector<std::uint64_t> times = {5, 10};
    const SerReference ref = ser_reference(f, {two_bodies}, times);
    CHECK(ser_matches(got, times, ref, 0));
}

TEST_CASE("force series: add, take and remove inside a consumer callback are refused") {
    SerFix& f = ser_fix();
    f.computed();
    const std::size_t id = f.side.drv->add_force_series(ser_series("f", two_bodies, 0, 1, 100));
    std::vector<Thrown> adds, takes, removes;
    sm::Consumer cons;
    cons.name = "series_refuser";
    cons.fields = {"rho"};
    cons.start = 0;
    cons.every = 1;
    cons.on_sample = [&](sm::Driver& d, std::uint64_t) {
        adds.push_back(ser_catch([&] { (void)d.add_force_series(ser_series("f", two_bodies, 0, 5, 4)); }));
        takes.push_back(ser_catch([&] { (void)d.take_force_series(id); }));
        removes.push_back(ser_catch([&] { d.remove_force_series(id); }));
    };
    (void)f.side.drv->add_consumer(cons);
    f.side.drv->run(3);
    REQUIRE(!adds.empty());
    for (std::size_t i = 0; i < adds.size(); ++i) {
        INFO("sample " << i);
        CHECK(adds[i].invalid());
        CHECK(adds[i].has("IO-14"));
        CHECK(takes[i].invalid());
        CHECK(takes[i].has("IO-14"));
        CHECK(removes[i].invalid());
        CHECK(removes[i].has("IO-14"));
    }
    CHECK(f.side.drv->step() == 3);
    const ForceResults got = f.side.drv->take_force_series(id);
    CHECK(got.size() == 3u * 2u);
    CHECK_NOTHROW(f.side.drv->remove_force_series(id));
}

TEST_CASE("force series: run with stale cell types is refused at entry; after the refresh the samples equal forces()") {
    SerFix& f = ser_fix();
    const std::vector<std::uint64_t> times = {5, 10};

    {
        const auto other = ser_other_list(f.g);
        REQUIRE(other.first != f.g.body_cells());
        f.fresh();
        const std::size_t id = f.side.drv->add_force_series(ser_series("f", two_bodies, 0, 5, 100));
        const std::size_t spare = f.side.drv->add_force_series(ser_series("f", two_bodies, 0, 7, 100));
        f.side.drv->set_sparse_list("body_id", other.first, other.second);
        const std::uint64_t h0 = ser_host_bytes(), d0 = ser_device_bytes();
        const Thrown t = ser_catch([&] { f.side.drv->run(7); });
        CHECK(t.invalid());
        CHECK(t.has("ARCH-47"));
        CHECK(f.side.drv->step() == 0);
        CHECK(ser_host_bytes() - h0 == 0u);
        CHECK(ser_device_bytes() - d0 == 0u);
        {
            const Thrown fo = ser_catch([&] { (void)f.side.drv->forces("f", two_bodies); });
            const Thrown ad = ser_catch([&] { (void)f.side.drv->add_force_series(ser_series("f", two_bodies, 0, 5, 100)); });
            CHECK(fo.has("ARCH-47"));
            CHECK(ad.invalid());
            CHECK(ad.has("ARCH-47"));
            CHECK_NOTHROW((void)f.side.drv->take_force_series(id));
            CHECK_NOTHROW(f.side.drv->remove_force_series(spare));
        }
        f.side.drv->setup();
        f.side.drv->run(10);
        const ForceResults got = f.side.drv->take_force_series(id);
        f.fresh();
        f.side.drv->set_sparse_list("body_id", other.first, other.second);
        f.side.drv->setup();
        SerReference ref;
        for (const std::uint64_t T : times) {
            f.side.drv->run(T - f.side.drv->step(), "lean");
            ref[T] = {f.side.drv->forces("f", two_bodies)};
        }
        CHECK(ser_matches(got, times, ref, 0));
        const SerReference orig = ser_reference(f, {two_bodies}, times);
        CHECK_FALSE(ser_matches(got, times, orig, 0));
    }

    {
        f.fresh();
        std::vector<std::byte> celltype = f.side.drv->read_field("celltype");
        const std::size_t N = f.g.cells();
        REQUIRE(celltype.size() % N == 0);
        const std::size_t esz = celltype.size() / N;
        REQUIRE(esz <= sizeof(std::uint32_t));
        std::size_t cell = 0;
        while (f.g.hs.kind[cell] != m13::Kind::fluid) ++cell;
        const md::BitGroup* kind = f.side.built->registry.celltypes.find("kind");
        REQUIRE(kind != nullptr);
        const std::uint32_t word = kind->code(m13::kind_name(m13::Kind::wall));
        std::memcpy(&celltype[cell * esz], &word, esz);
        const auto change = [&] { f.side.drv->write_field("celltype", celltype); };

        const std::size_t id = f.side.drv->add_force_series(ser_series("f", two_bodies, 0, 5, 100));
        change();
        CHECK(ser_catch([&] { (void)f.side.drv->add_force_series(ser_series("f", two_bodies, 0, 5, 100)); }).has("ARCH-47"));
        const std::uint64_t h0 = ser_host_bytes();
        const Thrown t = ser_catch([&] { f.side.drv->run(7); });
        CHECK(t.invalid());
        CHECK(t.has("ARCH-47"));
        CHECK(f.side.drv->step() == 0);
        CHECK(ser_host_bytes() - h0 == 0u);
        f.side.drv->setup();
        f.side.drv->run(10);
        const ForceResults got = f.side.drv->take_force_series(id);
        f.fresh();
        change();
        f.side.drv->setup();
        SerReference ref;
        for (const std::uint64_t T : times) {
            f.side.drv->run(T - f.side.drv->step(), "lean");
            ref[T] = {f.side.drv->forces("f", two_bodies)};
        }
        CHECK(ser_matches(got, times, ref, 0));
    }
}

TEST_CASE("force series: start 3, every 4 (the interval does not divide the start)") {
    SerFix& f = ser_fix();
    f.fresh();
    const std::size_t id = f.side.drv->add_force_series(ser_series("f", two_bodies, 3, 4, 2));
    const std::uint64_t h0 = ser_host_bytes();
    f.side.drv->run(20);
    CHECK(ser_host_bytes() - h0 == 2u * 2u * kSample);
    const std::uint64_t h1 = ser_host_bytes();
    const ForceResults got = f.side.drv->take_force_series(id);
    const std::uint64_t grew = ser_host_bytes() - h1;
    CHECK(grew >= 1u * kSample);
    CHECK(grew <= 2u * kSample);
    const std::vector<std::uint64_t> times = {3, 7, 11, 15, 19};
    const SerReference ref = ser_reference(f, {two_bodies}, times);
    CHECK(ser_matches(got, times, ref, 0));
}

TEST_CASE("force series: two series on one driver with different intervals, bodies and flush each equal their own reference") {
    SerFix& f = ser_fix();
    const std::array<double, 3> centre = f.centre();
    const std::vector<sm::ForceBody> list1 = two_bodies;
    const std::vector<sm::ForceBody> list2 = {ser_id(2), ser_user(1, centre), ser_id(1)};
    f.fresh();
    const std::size_t a = f.side.drv->add_force_series(ser_series("f", list1, 0, 5, 3));
    const std::size_t b = f.side.drv->add_force_series(ser_series("f", list2, 2, 3, 4));
    CHECK(a != b);
    f.side.drv->run(30);
    const ForceResults got_a = f.side.drv->take_force_series(a);
    const ForceResults got_b = f.side.drv->take_force_series(b);
    const std::vector<std::uint64_t> ta = ser_times(5, 5, 30), tb = ser_times(2, 3, 30);
    REQUIRE(tb.size() == 10u);
    std::vector<std::uint64_t> all = ta;
    all.insert(all.end(), tb.begin(), tb.end());
    std::sort(all.begin(), all.end());
    all.erase(std::unique(all.begin(), all.end()), all.end());
    const SerReference ref = ser_reference(f, {list1, list2}, all);
    CHECK(ser_matches(got_a, ta, ref, 0));
    CHECK(ser_matches(got_b, tb, ref, 1));
}

TEST_CASE("force series: a lean run equals a run with a consumer that needs the writing flavour") {
    SerFix& f = ser_fix();
    const std::vector<std::uint64_t> times = ser_times(5, 5, 25);
    const auto run_with = [&](bool consumer, std::uint64_t& writing_steps) {
        f.computed();
        if (consumer) {
            sm::Consumer c;
            c.name = "needs_rho";
            c.fields = {"rho"};
            c.start = 0;
            c.every = 1;
            (void)f.side.drv->add_consumer(c);
        }
        const std::size_t id = f.side.drv->add_force_series(ser_series("f", two_bodies, 0, 5, 3));
        f.side.drv->run(25);
        writing_steps = f.side.drv->finish().writing_steps;
        return f.side.drv->take_force_series(id);
    };
    std::uint64_t w_lean = 0, w_writing = 0;
    const ForceResults lean = run_with(false, w_lean);
    const ForceResults writing = run_with(true, w_writing);
    CHECK(w_lean == 0u);
    CHECK(w_writing > 0u);
    CHECK(ser_same(lean, writing));
    const SerReference ref = ser_reference(f, {two_bodies}, times);
    CHECK(ser_matches(lean, times, ref, 0));
    CHECK(ser_matches(writing, times, ref, 0));
}

TEST_CASE("force series: a removed series is not sampled any more and its ring is released") {
    SerFix& f = ser_fix();
    f.fresh();
    const std::size_t every_step = f.side.drv->add_force_series(ser_series("f", two_bodies, 0, 1, 2));
    const std::size_t sparse = f.side.drv->add_force_series(ser_series("f", two_bodies, 0, 5, 100));
    const std::string described_before = f.side.drv->describe();
    const std::uint64_t h0 = ser_host_bytes();
    f.side.drv->run(4);
    CHECK(ser_host_bytes() - h0 == 2u * 2u * kSample);
    f.side.drv->remove_force_series(every_step);
    const std::string described_after = f.side.drv->describe();
    if (described_before.find("series") != std::string::npos || described_before.find("ring") != std::string::npos) CHECK(described_before != described_after);
    MESSAGE("describe() before and after the remove " << (described_before == described_after ? "are equal (the ring is not listed)" : "differ"));
    const std::uint64_t h1 = ser_host_bytes();
    f.side.drv->run(10);
    CHECK(ser_host_bytes() - h1 == 0u);
    CHECK(ser_catch([&] { (void)f.side.drv->take_force_series(every_step); }).invalid());
    const ForceResults got = f.side.drv->take_force_series(sparse);
    const std::vector<std::uint64_t> times = {5, 10};
    const SerReference ref = ser_reference(f, {two_bodies}, times);
    CHECK(ser_matches(got, times, ref, 0));
}

TEST_CASE("force series: a series that no longer validates after setup() or restore refuses run until it is removed") {
    SerFix& f = ser_fix();
    std::vector<std::uint64_t> cells2;
    std::vector<std::uint32_t> ids2;
    for (const std::uint64_t n : f.g.body_cells())
        if (f.g.body[static_cast<std::size_t>(n)] == 2u) {
            cells2.push_back(n);
            ids2.push_back(2u);
        }
    std::vector<std::byte> payload2(ids2.size() * 4);
    std::memcpy(payload2.data(), ids2.data(), payload2.size());
    REQUIRE(!cells2.empty());

    f.side.new_driver();
    f.side.load(f.g, false);
    f.side.drv->set_sparse_list("body_id", cells2, payload2);
    f.side.drv->setup();
    const sm::RawState only2 = f.side.drv->raw_state();

    for (const bool by_restore : {false, true}) {
        INFO("variant by_restore = " << by_restore);
        f.fresh();
        for (int i = 0; i < 6; ++i) f.side.drv->remove_force_series(f.side.drv->add_force_series(ser_series("f", two_bodies, 0, 5, 100)));
        const std::size_t id = f.side.drv->add_force_series(ser_series("f", two_bodies, 0, 5, 100));
        f.side.drv->run(7);
        if (by_restore) {
            f.side.drv->restore(only2);
        } else {
            f.side.drv->set_sparse_list("body_id", cells2, payload2);
            f.side.drv->setup();
        }
        CHECK(f.side.drv->step() == (by_restore ? only2.step : 0u));
        const std::uint64_t t_now = f.side.drv->step();
        const Thrown why = ser_catch([&] { (void)f.side.drv->forces("f", two_bodies); });
        REQUIRE(why.invalid());
        CHECK(why.has("CORE-24: body 1 has no listed cell"));
        const std::uint64_t h0 = ser_host_bytes();
        const Thrown t = ser_catch([&] { f.side.drv->run(5); });
        CHECK(t.invalid());
        CHECK(t.has("IO-13"));
        CHECK(t.has(std::to_string(id)));
        CHECK(t.has(why.what));
        CHECK(f.side.drv->step() == t_now);
        CHECK(ser_host_bytes() - h0 == 0u);
        CHECK_NOTHROW((void)f.side.drv->forces("f", std::vector<sm::ForceBody>{ser_id(2)}));
        const ForceResults got = f.side.drv->take_force_series(id);
        REQUIRE(got.size() == 2u);
        CHECK(got[0].step == 5u);
        CHECK(got[1].step == 5u);
        CHECK_NOTHROW(f.side.drv->remove_force_series(id));
        CHECK_NOTHROW(f.side.drv->run(5));
        CHECK(f.side.drv->step() == t_now + 5u);
    }
}
