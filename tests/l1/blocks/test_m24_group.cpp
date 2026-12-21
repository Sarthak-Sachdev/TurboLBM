#include <ostream>

#include <doctest/doctest.h>

#include <string>
#include <vector>

#include "base/error.hpp"
#include "blocks/blocks_rig.hpp"
#include "sim/scheduler/graph.hpp"

using namespace turbolbm_m24;

namespace {

Case two_by_two(md::WallMode mode = md::WallMode::one_step, std::uint32_t seed = 21) {
    Case c;
    c.lattice = "d2q9";
    c.global = {9, 7, 1};
    c.cuts = {std::vector<std::uint32_t>{5}, std::vector<std::uint32_t>{3}, {}};
    c.mode = mode;
    c.seed = seed;
    return c;
}

Case two_by_one() {
    Case c;
    c.lattice = "d2q9";
    c.global = {12, 8, 1};
    c.cuts = {std::vector<std::uint32_t>{7}, {}, {}};
    c.seed = 22;
    return c;
}

std::size_t messages_per_point(const Case& c, std::uint32_t block) {
    const dm::Partition part(c.partition());
    std::size_t n = 0;
    for (const dm::Offset& o : part.offsets(block)) n += part.neighbour(block, o).has_value() ? 1u : 0u;
    return n;
}

std::size_t exchange_records(const std::vector<sm::ScheduledPass>& passes) {
    std::size_t n = 0;
    for (const sm::ScheduledPass& p : passes) n += p.role == sm::PassRole::exchange ? 1u : 0u;
    return n;
}

}

TEST_CASE("finalisation on blocks: a static force field, 2 x 2 blocks, equals the single block; without the prepared moments it differs") {
    for (const md::WallMode mode : {md::WallMode::one_step, md::WallMode::implicit}) {
        Case c = two_by_two(mode);
        c.force_static = true;
        INFO(c.label());
        {
            Pair p(c);
            p.start();
            check_equal(p, {0, 2});
        }
        Options o;
        o.fault = sm::ExchangeFault::no_prepared_moments;
        Pair p(c, o);
        p.start();
        const Diffs d = p.diff();
        CHECK(d.in + d.out + d.raw > 0);
    }
}

TEST_CASE("exchange points executed: three at finalisation, one per step, messages per point as the offsets with an owner") {
    const Case cases[2] = {two_by_one(), two_by_two()};
    for (const Case& c : cases) {
        INFO(c.label());
        Pair p(c);
        const sm::BlockGroup& g = *p.group;
        const sm::Schedule s = sm::make_schedule(sm::program_graph(turbolbm_m13b::modules(), g.model(0).config));
        REQUIRE(exchange_records(s.setup) == 3);
        REQUIRE(exchange_records(s.step_class("lean").passes) == 1);
        p.start();
        const std::vector<sm::ExchangeCounters> a = g.counters();
        REQUIRE(a.size() == g.size());
        const std::size_t blocks = g.size();
        REQUIRE(blocks == (c.cuts[1].empty() ? 2u : 4u));
        for (std::uint32_t b = 0; b < blocks; ++b) {
            const std::size_t m = messages_per_point(c, b);
            CHECK(m == (c.cuts[1].empty() ? 2u : 8u));
            CHECK(a[b].points == 3);
            CHECK(a[b].messages == 3 * m);
            CHECK(a[b].bytes > 0);
        }
        p.group->run(10, "lean");
        const std::vector<sm::ExchangeCounters> b10 = g.counters();
        for (std::uint32_t b = 0; b < blocks; ++b) {
            const std::size_t m = messages_per_point(c, b);
            CHECK(b10[b].points == 13);
            CHECK(b10[b].messages == 13 * m);
            CHECK(b10[b].bytes > a[b].bytes);
        }
        p.group->run(1, "writing");
        for (std::uint32_t b = 0; b < blocks; ++b) CHECK(g.counters()[b].points == 14);
    }
}

TEST_CASE("one program per block: unequal blocks have their own source, an equal-size block is served from the program cache") {
    be::fresh_cache_dir("m24_dev2");
    SUBCASE("two blocks 5 + 4 along x: two different sources") {
        Case c;
        c.lattice = "d2q9";
        c.global = {9, 6, 1};
        c.cuts = {std::vector<std::uint32_t>{5}, {}, {}};
        const std::unique_ptr<sm::BlockGroup> g = make_group(c);
        REQUIRE(g->size() == 2);
        CHECK(g->model(0).source.text != g->model(1).source.text);
        CHECK(g->model(0).program.get() != g->model(1).program.get());
        CHECK_FALSE(g->model(0).program->from_cache());
        CHECK_FALSE(g->model(1).program->from_cache());
    }
    SUBCASE("three blocks 5 + 4 + 4 along x: blocks 1 and 2 share the source and the second is a cache hit") {
        Case c;
        c.lattice = "d2q9";
        c.global = {13, 6, 1};
        c.cuts = {std::vector<std::uint32_t>{5, 9}, {}, {}};
        const std::unique_ptr<sm::BlockGroup> g = make_group(c);
        REQUIRE(g->size() == 3);
        CHECK(g->model(0).source.text != g->model(1).source.text);
        CHECK(g->model(1).source.text == g->model(2).source.text);
        CHECK(g->model(2).program->from_cache());
    }
}

TEST_CASE("describe: the blocks, block and transport lines and the exchange points of a 2 x 2 group, exactly") {
    const Case c = two_by_two();
    const std::unique_ptr<sm::BlockGroup> g = make_group(c);
    const std::string expected =
        "blocks: 4 (2 x 2 x 1), periodic x true y true z true\n"
        "block 0: origin (0, 0, 0), owned (5, 3, 1), padded (7, 5, 1), halo 1, device 0, neighbours 9:3 10:2 11:3 12:1 14:1 15:3 16:2 17:3\n"
        "block 1: origin (5, 0, 0), owned (4, 3, 1), padded (6, 5, 1), halo 1, device 0, neighbours 9:2 10:3 11:2 12:0 14:0 15:2 16:3 17:2\n"
        "block 2: origin (0, 3, 0), owned (5, 4, 1), padded (7, 6, 1), halo 1, device 0, neighbours 9:1 10:0 11:1 12:3 14:3 15:1 16:0 17:1\n"
        "block 3: origin (5, 3, 0), owned (4, 4, 1), padded (6, 6, 1), halo 1, device 0, neighbours 9:0 10:1 11:0 12:2 14:2 15:0 16:1 17:0\n"
        "transport: T2 same context\n"
        "exchange points per step: lean 1\n"
        "exchange points per step: writing 1\n";
    const std::string text = g->describe();
    REQUIRE(text.size() >= expected.size());
    CHECK(text.substr(0, expected.size()) == expected);
    CHECK(text.substr(expected.size()) == g->driver(0).describe());
}

TEST_CASE("describe: under the test paths merged_host_staged and per_message the transport line is T1 host-staged, under merged on one device T2 same context") {
    const Case c = two_by_two();
    for (const sm::ExchangePath path : {sm::ExchangePath::merged, sm::ExchangePath::merged_host_staged, sm::ExchangePath::per_message}) {
        sm::BlockGroupConfig bc;
        bc.model = model_config(c);
        bc.partition = c.partition(1);
        bc.exchange_path = path;
        std::vector<be::Device*> devs{&be::test_device()};
        const sm::BlockGroup g(std::span<be::Device* const>(devs.data(), devs.size()), turbolbm_m13b::modules(), bc);
        const std::string text = g.describe();
        INFO("path " << static_cast<int>(path));
        if (path == sm::ExchangePath::merged) {
            CHECK(text.find("transport: T2 same context\n") != std::string::npos);
            CHECK(text.find("T1") == std::string::npos);
        } else {
            CHECK(text.find("transport: T1 host-staged\n") != std::string::npos);
            CHECK(text.find("T2") == std::string::npos);
        }
    }
}

TEST_CASE("block group failure state: a block that fails stops the group, every later call throws InvalidArgument") {
    const Case c = two_by_one();
    Pair p(c);
    p.start();
    p.advance(2);
    sm::BlockGroup& g = *p.group;
    const sm::Segment open = g.driver(1).next_segment("writing");
    REQUIRE(open.exchange != nullptr);
    CHECK_THROWS_AS(g.run(1, "lean"), turbolbm::Error);
    const auto invalid = [&](auto&& call) {
        try {
            call();
        } catch (const turbolbm::Error& e) {
            return e.kind() == turbolbm::ErrorKind::InvalidArgument;
        } catch (...) {
            return false;
        }
        return false;
    };
    CHECK(invalid([&] { g.run(1, "lean"); }));
    CHECK(invalid([&] { g.setup(); }));
    CHECK(invalid([&] { (void)g.step(); }));
    CHECK(invalid([&] { (void)g.read_field("rho"); }));
    CHECK(invalid([&] { (void)g.incoming("f"); }));
}

TEST_CASE("block group failure state: an unknown step class") {
    const Case c = two_by_one();
    Pair p(c);
    p.start();
    sm::BlockGroup& g = *p.group;
    CHECK_THROWS_AS(g.run(1, "no_such_class"), turbolbm::Error);
    bool refused = false;
    try {
        g.run(1, "lean");
    } catch (const turbolbm::Error& e) {
        refused = e.kind() == turbolbm::ErrorKind::InvalidArgument;
    }
    CHECK(refused);
}

namespace {

struct SplitBlock {
    sm::BuiltModel built;
    std::unique_ptr<sm::Driver> drv;
    std::size_t cells = 0;
    explicit SplitBlock(bool segments)
        : built(sm::build_model(be::test_device(), turbolbm_m13b::modules(), [] {
              Case c;
              c.lattice = "d2q9";
              c.global = {6, 5, 1};
              md::ModelConfig cfg = model_config(c);
              cfg.block = md::BlockGeometry{{6, 5, 1}, {true, false, false}, 1};
              return cfg;
          }())) {
        sm::DriverOptions o;
        o.segments = segments;
        drv = std::make_unique<sm::Driver>(be::test_device(), built, turbolbm_m12b::computed_schedule(turbolbm_m13b::modules(), built), o);
        cells = static_cast<std::size_t>(built.config.block.cells_padded());
        const std::size_t w = md::elem_bytes(built.registry.celltypes.elem());
        drv->write_field("celltype", std::vector<std::byte>(cells * w, std::byte{0}));
        drv->write_field("rho", turbolbm_m09b::bytes_of(std::vector<float>(cells, 1.0f)));
        drv->write_field("u", turbolbm_m09b::bytes_of(std::vector<float>(2 * cells, 0.0f)));
    }
};

std::string text_of(const sm::ScheduledPass& p) {
    std::string s;
    for (std::size_t i = 0; i < p.exchange.size(); ++i) {
        s += (i != 0 ? "," : "") + p.exchange[i].field;
        if (!p.exchange[i].part.empty()) s += ":" + p.exchange[i].part;
        if (p.exchange[i].mode == md::HaloMode::ddf) s += "/ddf";
    }
    return s;
}

}

TEST_CASE("segments: setup returns the three exchange records of the finalisation, a step class returns X{f} and advances step()") {
    SplitBlock b(true);
    sm::Driver& d = *b.drv;
    REQUIRE(b.built.config.block.cells_padded() == 8u * 5u);
    CHECK(d.next_parity("f") == 0);
    CHECK(d.buffer("f").size() == 9u * 40u * 4u);
    CHECK(d.buffer("rho").size() == 40u * 4u);
    CHECK_NOTHROW((void)d.kernel("xpack_f"));
    CHECK_NOTHROW((void)d.kernel("xunpack_f"));
    CHECK_THROWS_AS((void)d.kernel("no_such_kernel"), turbolbm::Error);
    (void)d.queue();

    const std::vector<std::string> setup_records = {"celltype:kind", "rho,u", "f/ddf"};
    for (std::size_t i = 0; i < setup_records.size(); ++i) {
        INFO("record " << i);
        const sm::Segment s = d.next_segment("setup");
        REQUIRE(s.exchange != nullptr);
        CHECK((s.exchange->role == sm::PassRole::exchange));
        CHECK(text_of(*s.exchange) == setup_records[i]);
        CHECK(s.t == 0);
        if (i == 2) {
            REQUIRE(s.parity.size() == 1);
            CHECK(s.parity[0].first == "f");
            REQUIRE(s.exchange->parity.size() == 1);
            CHECK(s.parity[0].second == (0u + s.exchange->parity[0].shift) % 2u);
        } else {
            CHECK(s.parity.empty());
        }
    }
    CHECK((d.next_segment("setup").exchange == nullptr));
    CHECK(d.step() == 0);

    for (std::uint64_t t = 0; t < 3; ++t) {
        INFO("step " << t);
        const sm::Segment s = d.next_segment("lean");
        REQUIRE(s.exchange != nullptr);
        CHECK(text_of(*s.exchange) == "f/ddf");
        CHECK(s.t == t);
        REQUIRE(s.parity.size() == 1);
        CHECK(s.parity[0].first == "f");
        CHECK(s.parity[0].second == (t + 1u) % 2u);
        CHECK(d.step() == t);
        CHECK_THROWS_AS((void)d.next_segment("writing"), turbolbm::Error);
        CHECK((d.next_segment("lean").exchange == nullptr));
        CHECK(d.step() == t + 1);
        CHECK(d.next_parity("f") == (t + 1u) % 2u);
    }
}

TEST_CASE("segments: setup() and run() on a split block stay refused, with and without the segment mode") {
    for (const bool segments : {false, true}) {
        INFO("segments " << segments);
        bool refused = false;
        try {
            SplitBlock b(segments);
            b.drv->setup();
        } catch (const turbolbm::Error&) {
            refused = true;
        }
        CHECK(refused);
    }
    SplitBlock b(true);
    CHECK_THROWS_AS(b.drv->run(1, "lean"), turbolbm::Error);
}
