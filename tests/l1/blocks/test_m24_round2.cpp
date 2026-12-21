#include <ostream>

#include <doctest/doctest.h>

#include <string>
#include <vector>

#include "base/error.hpp"
#include "blocks/blocks_rig.hpp"

using namespace turbolbm_m24;

TEST_CASE("write_field of a population set on a split group is refused, an unsplit group accepts it") {
    Case c;
    c.lattice = "d2q9";
    c.global = {9, 6, 1};
    c.cuts = {std::vector<std::uint32_t>{5}, {}, {}};
    const std::unique_ptr<sm::BlockGroup> split = make_group(c);
    const std::vector<std::byte> raw(static_cast<std::size_t>(9) * c.cells() * sizeof(float), std::byte{0});
    bool refused = false;
    try {
        split->write_field("f", raw);
    } catch (const turbolbm::Error& e) {
        refused = e.kind() == turbolbm::ErrorKind::InvalidArgument && std::string(e.what()).find("raw populations on a split group are refused") != std::string::npos;
    }
    CHECK(refused);
    CHECK_NOTHROW(split->write_field("rho", turbolbm_m09b::bytes_of(std::vector<float>(c.cells(), 1.0f))));
    Case one = c;
    one.cuts = {};
    const std::unique_ptr<sm::BlockGroup> single = make_group(one);
    CHECK_NOTHROW(single->write_field("f", raw));
}

TEST_CASE("second generation on blocks: without it the implicit mode differs from the single block at t = 0, with it it is equal") {
    Case c;
    c.lattice = "d2q9";
    c.global = {9, 7, 1};
    c.cuts = {std::vector<std::uint32_t>{5}, std::vector<std::uint32_t>{3}, {}};
    c.mode = md::WallMode::implicit;
    c.seed = 41;
    c.layer_pct = 40;
    {
        Pair p(c);
        p.start();
        const Diffs d = p.diff();
        CHECK(d.total() == 0);
    }
    Options o;
    o.fault = sm::ExchangeFault::no_second_generation;
    Pair p(c, o);
    p.start();
    const Diffs d = p.diff();
    CHECK(d.total() > 0);
}

TEST_CASE("describe: a one-block group prints the halo of its program (0) and the configured width") {
    Case c;
    c.lattice = "d2q9";
    c.global = {6, 5, 1};
    const std::unique_ptr<sm::BlockGroup> g = make_group(c);
    REQUIRE(g->size() == 1);
    CHECK(g->model(0).config.block.halo == 0);
    const std::string text = g->describe();
    CHECK(text.find("halo 0 (configured width 1)") != std::string::npos);
    CHECK(text.find(", halo 1,") == std::string::npos);
}
