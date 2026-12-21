#include <doctest/doctest.h>

#include <array>
#include <cstdint>
#include <limits>
#include <string>
#include <vector>

#include "series_rig.hpp"

using namespace turbolbm_m19b;

namespace {

const std::vector<sm::ForceBody> two_bodies = {ser_id(1), ser_id(2)};
constexpr std::uint64_t kSample = 224u * 2u;

ForceResults concat(ForceResults a, const ForceResults& b) {
    a.insert(a.end(), b.begin(), b.end());
    return a;
}

}

TEST_CASE("force series: D2Q9 every 5 from 0, flush 4, bodies 1 and 2 equal forces() at T = 5 .. 40; the host is read only at the flushes") {
    SerFix& f = ser_fix();
    const std::vector<std::uint64_t> times = ser_times(5, 5, 40);
    ForceResults got_single, got_pieces;
    {
        f.fresh();
        const std::size_t id = f.side.drv->add_force_series(ser_series("f", two_bodies, 0, 5, 4));
        const std::uint64_t h0 = ser_host_bytes(), d0 = ser_device_bytes();
        f.side.drv->run(42);
        const std::uint64_t grew = ser_host_bytes() - h0;
        CHECK(f.side.drv->step() == 42);
        CHECK(grew == 2u * 4u * kSample);
        CHECK(ser_device_bytes() - d0 == 0u);
        const std::uint64_t h1 = ser_host_bytes();
        got_single = f.side.drv->take_force_series(id);
        CHECK(ser_host_bytes() - h1 == 0u);
        REQUIRE(got_single.size() == times.size() * two_bodies.size());
        for (std::size_t i = 0; i < times.size(); ++i)
            for (std::size_t j = 0; j < 2; ++j) CHECK(got_single[i * 2 + j].step == times[i]);
        CHECK(f.side.drv->take_force_series(id).empty());
    }
    {
        f.fresh();
        const std::size_t id = f.side.drv->add_force_series(ser_series("f", two_bodies, 0, 5, 4));
        const auto grew_in = [&](std::uint64_t n) {
            const std::uint64_t h0 = ser_host_bytes();
            f.side.drv->run(n);
            return ser_host_bytes() - h0;
        };
        CHECK(grew_in(19) == 0u);
        CHECK(grew_in(1) == 4u * kSample);
        CHECK(grew_in(19) == 0u);
        CHECK(grew_in(1) == 4u * kSample);
        CHECK(grew_in(2) == 0u);
        CHECK(f.side.drv->step() == 42);
        const std::uint64_t h1 = ser_host_bytes();
        got_pieces = f.side.drv->take_force_series(id);
        CHECK(ser_host_bytes() - h1 == 0u);
    }
    const SerReference ref = ser_reference(f, {two_bodies}, times);
    CHECK(ser_matches(got_single, times, ref, 0));
    CHECK(ser_matches(got_pieces, times, ref, 0));
    CHECK(ser_same(got_single, got_pieces));
    std::size_t with_links = 0;
    for (const sm::ForceResult& r : got_single) with_links += r.links > 0 ? 1u : 0u;
    CHECK(with_links == got_single.size());
}

TEST_CASE("force series: flush above the number of samples, no read of the device inside run; the take reads the pending slots only") {
    SerFix& f = ser_fix();
    constexpr std::uint32_t flush = 1000;
    f.fresh();
    const std::size_t id = f.side.drv->add_force_series(ser_series("f", two_bodies, 0, 5, flush));
    const std::uint64_t h0 = ser_host_bytes(), d0 = ser_device_bytes();
    for (int piece = 0; piece < 4; ++piece) {
        f.side.drv->run(10);
        CHECK(ser_host_bytes() - h0 == 0u);
    }
    f.side.drv->run(2);
    CHECK(f.side.drv->step() == 42);
    CHECK(ser_host_bytes() - h0 == 0u);
    CHECK(ser_device_bytes() - d0 == 0u);
    const std::uint64_t h1 = ser_host_bytes();
    const ForceResults first = f.side.drv->take_force_series(id);
    const std::uint64_t grew = ser_host_bytes() - h1;
    CHECK(grew >= 8u * kSample);
    CHECK(grew <= static_cast<std::uint64_t>(flush) * kSample);
    MESSAGE("take of 8 pending samples read " << grew << " bytes (pending " << 8u * kSample << ", ring " << static_cast<std::uint64_t>(flush) * kSample << ")");
    const std::uint64_t h2 = ser_host_bytes();
    CHECK(f.side.drv->take_force_series(id).empty());
    CHECK(ser_host_bytes() - h2 == 0u);
    f.side.drv->run(10);
    CHECK(ser_host_bytes() - h2 == 0u);
    const ForceResults second = f.side.drv->take_force_series(id);
    const std::vector<std::uint64_t> t1 = ser_times(5, 5, 40), t2 = {45, 50};
    std::vector<std::uint64_t> all = t1;
    all.insert(all.end(), t2.begin(), t2.end());
    const SerReference ref = ser_reference(f, {two_bodies}, all);
    CHECK(ser_matches(first, t1, ref, 0));
    CHECK(ser_matches(second, t2, ref, 0));
}

TEST_CASE("force series: takes in the middle of a run sequence give together the samples of one take at the end (flush 3)") {
    SerFix& f = ser_fix();
    const std::vector<std::uint64_t> times = ser_times(5, 5, 40);
    ForceResults middle_a, middle_b, once;
    {
        f.fresh();
        const std::size_t id = f.side.drv->add_force_series(ser_series("f", two_bodies, 0, 5, 3));
        f.side.drv->run(12);
        const std::uint64_t h0 = ser_host_bytes();
        middle_a = f.side.drv->take_force_series(id);
        const std::uint64_t grew = ser_host_bytes() - h0;
        CHECK(grew >= 2u * kSample);
        CHECK(grew <= 3u * kSample);
        f.side.drv->run(30);
        CHECK(f.side.drv->step() == 42);
        middle_b = f.side.drv->take_force_series(id);
    }
    {
        f.fresh();
        const std::size_t id = f.side.drv->add_force_series(ser_series("f", two_bodies, 0, 5, 3));
        f.side.drv->run(42);
        once = f.side.drv->take_force_series(id);
    }
    CHECK(middle_a.size() == 2u * 2u);
    CHECK(middle_b.size() == 6u * 2u);
    CHECK(ser_same(concat(middle_a, middle_b), once));
    const SerReference ref = ser_reference(f, {two_bodies}, times);
    CHECK(ser_matches(once, times, ref, 0));
}

TEST_CASE("force series: a flagged sample makes run throw at the flush and leaves the driver unusable") {
    SerFix& f = ser_fix();
    f.fresh();
    f.side.drv->run(1, "lean");
    REQUIRE(f.side.drv->step() == 1);
    const std::size_t id = f.side.drv->add_force_series(ser_series("f", std::vector<sm::ForceBody>{ser_id(1)}, 0, 1, 1));
    (void)id;
    ser_plant(f, std::numeric_limits<float>::quiet_NaN());
    const Thrown t = ser_catch([&] { f.side.drv->run(3); });
    REQUIRE(t.thrown);
    CHECK(t.starts("ARCH-33"));
    CHECK(t.numerical());
    const std::size_t at = t.what.find("at step ");
    REQUIRE(at != std::string::npos);
    const unsigned long long step_in_message = std::stoull(t.what.substr(at + 8));
    CHECK(step_in_message == 2u);
    MESSAGE("message: " << t.what);
    CHECK(ser_unusable(f));
}

TEST_CASE("force series: a flagged sample still pending at take, at setup() and at restore raises the same error there") {
    SerFix& f = ser_fix();
    const auto flagged_driver = [&](sm::RawState* state, std::uint32_t flush = 100) {
        f.fresh();
        f.side.drv->run(1, "lean");
        if (state != nullptr) *state = f.side.drv->raw_state();
        (void)f.side.drv->add_force_series(ser_series("f", std::vector<sm::ForceBody>{ser_id(1)}, 0, 1, flush));
        ser_plant(f, std::numeric_limits<float>::quiet_NaN());
        if (flush > 3) {
            CHECK_NOTHROW(f.side.drv->run(3));
            CHECK(f.side.drv->step() == 4);
        }
    };
    std::vector<std::string> texts;
    {
        flagged_driver(nullptr, 1);
        const Thrown t = ser_catch([&] { f.side.drv->run(3); });
        REQUIRE(t.thrown);
        CHECK(t.numerical());
        CHECK(t.has("at step 2"));
        texts.push_back(t.what);
    }
    {
        flagged_driver(nullptr);
        const Thrown t = ser_catch([&] { (void)f.side.drv->take_force_series(0); });
        REQUIRE(t.thrown);
        CHECK(t.starts("ARCH-33"));
        CHECK(t.numerical());
        CHECK(t.has("at step 2"));
        texts.push_back(t.what);
        CHECK(ser_unusable(f));
    }
    {
        flagged_driver(nullptr);
        const Thrown t = ser_catch([&] { f.side.drv->setup(); });
        REQUIRE(t.thrown);
        CHECK(t.starts("ARCH-33"));
        CHECK(t.numerical());
        CHECK(t.has("at step 2"));
        texts.push_back(t.what);
        CHECK(ser_unusable(f));
    }
    {
        sm::RawState st;
        flagged_driver(&st);
        const Thrown t = ser_catch([&] { f.side.drv->restore(st); });
        REQUIRE(t.thrown);
        CHECK(t.starts("ARCH-33"));
        CHECK(t.numerical());
        CHECK(t.has("at step 2"));
        texts.push_back(t.what);
        CHECK(ser_unusable(f));
    }
    REQUIRE(texts.size() == 4u);
    CHECK(texts[0] == texts[1]);
    CHECK(texts[0] == texts[2]);
    CHECK(texts[0] == texts[3]);
}

TEST_CASE("force series: restore keeps the series, reads the pending samples first and samples on at the restored time (start 3, every 4)") {
    SerFix& f = ser_fix();
    f.fresh();
    f.side.drv->run(10, "lean");
    const sm::RawState st = f.side.drv->raw_state();
    REQUIRE(st.step == 10);
    const std::size_t id = f.side.drv->add_force_series(ser_series("f", two_bodies, 3, 4, 100));
    f.side.drv->run(13);
    CHECK(f.side.drv->step() == 23);
    const std::uint64_t h0 = ser_host_bytes();
    f.side.drv->restore(st);
    const std::uint64_t grew = ser_host_bytes() - h0;
    CHECK(f.side.drv->step() == 10);
    CHECK(grew >= 4u * kSample);
    f.side.drv->run(10);
    CHECK(f.side.drv->step() == 20);
    const ForceResults got = f.side.drv->take_force_series(id);
    const std::vector<std::uint64_t> before = {11, 15, 19, 23}, after = {11, 15, 19};
    const SerReference ref = ser_reference(f, {two_bodies}, before);
    REQUIRE(got.size() == (before.size() + after.size()) * 2u);
    const ForceResults old_part(got.begin(), got.begin() + static_cast<std::ptrdiff_t>(before.size() * 2u));
    const ForceResults new_part(got.begin() + static_cast<std::ptrdiff_t>(before.size() * 2u), got.end());
    CHECK(ser_matches(old_part, before, ref, 0));
    CHECK(ser_matches(new_part, after, ref, 0));
}
