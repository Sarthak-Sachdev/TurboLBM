#include <doctest/doctest.h>

#include <array>
#include <cstdint>
#include <span>
#include <string>
#include <vector>

#include "model/gen_streaming/addressing.hpp"
#include "model/gen_streaming/init.hpp"
#include "model/gen_streaming/inplace.hpp"
#include "model/gen_streaming/lattice_pairs.hpp"
#include "test_a_support.hpp"
#include "test_m14b_support.hpp"

using namespace turbolbm::model;
using namespace turbolbm_test_m14b;
using turbolbm::ErrorKind;

namespace {

constexpr const char* kMem22 = "MEM-22";

std::string mem22_message(const char* lat) {
    return std::string("MEM-22: lattice ") + lat + ": a two-dimensional lattice needs one cell and no split along z";
}

const StreamingGenerator& gen() { return inplace_streaming(); }

void expect_refused(const turbolbm::Lattice& lat, const BlockGeometry& g, ErrorKind kind, const std::string& needle, bool with_init) {
    for (const WallMode wall : {WallMode::one_step, WallMode::implicit}) {
        const LCtx c(lat, g, turbolbm::model::Elem::f32, wall);
        {
            Emitter e;
            CHECK(throws_with([&] { gen().emit_functions(e, c.sc); }, kind, needle));
            CHECK(e.text().empty());
        }
        {
            Emitter e;
            const SetContext* sets[1] = {&c.sc};
            CHECK(throws_with([&] { (void)emit_tag_kernel(e, std::span<const SetContext* const>(sets, 1)); }, kind, needle));
            CHECK(e.text().empty());
        }
        if (with_init) {
            Emitter e;
            CHECK(throws_with([&] { emit_init(e, c.sc); }, kind, needle));
            CHECK(e.text().empty());
        }
    }
}

}

TEST_CASE("two-dimensional blocks: more than one cell in z or a split z is a configuration error in every emitter and address function") {
    for (const char* name : {"d2q9", "d2q5"}) {
        INFO("lattice " << std::string(name));
        const turbolbm::Lattice& lat = turbolbm::lattice(name);
        REQUIRE(lat.dim == 2);
        const BlockGeometry thin_split = block({7, 5, 1}, {false, false, true}, 1);
        CHECK_NOTHROW((void)thin_split.padded());
        expect_refused(lat, thin_split, ErrorKind::Configuration, kMem22, std::string(name) == "d2q9");
        const std::array<BlockGeometry, 2> bad = {block({7, 5, 2}),
                                                  block({7, 5, 2}, {false, false, true}, 1)};
        for (const BlockGeometry& g : bad) {
            INFO("owned z " << g.owned[2] << " split z " << g.split[2]);
            expect_refused(lat, g, ErrorKind::Configuration, kMem22, std::string(name) == "d2q9");
            const LCtx c(lat, g, turbolbm::model::Elem::f32, WallMode::one_step);
            Emitter e;
            CHECK(error_message([&] { gen().emit_functions(e, c.sc); }) == mem22_message(name));

            const std::uint64_t n = g.index(0, 0, 0);
            CHECK(throws_with([&] { (void)neighbour_index(g, lat, n, 1); }, ErrorKind::Configuration, kMem22));
            CHECK(throws_with([&] { (void)load_address(g, lat, n, 1, 0); }, ErrorKind::Configuration, kMem22));
            CHECK(throws_with([&] { (void)store_address(g, lat, WallMode::one_step, n, 1, 0, false); }, ErrorKind::Configuration, kMem22));
            CHECK(throws_with([&] { (void)outgoing_address(g, lat, WallMode::one_step, n, 1, 0, false); }, ErrorKind::Configuration, kMem22));
        }
        const BlockGeometry ok = block({7, 5, 1});
        const LCtx c(lat, ok, turbolbm::model::Elem::f32, WallMode::one_step);
        Emitter e;
        CHECK_NOTHROW(gen().emit_functions(e, c.sc));
        CHECK_FALSE(e.text().empty());
        CHECK_NOTHROW((void)neighbour_index(ok, lat, ok.index(0, 0, 0), 1));
    }
    {
        const turbolbm::Lattice& lat = turbolbm::lattice("d2q9");
        const BlockGeometry g = block({7, 5, 1}, {true, true, false}, 1);
        CHECK_NOTHROW((void)neighbour_index(g, lat, g.owned_index(0, 0, 0), 5));
    }
    for (const char* name : {"d3q19", "d3q27"}) {
        INFO("lattice " << std::string(name));
        const turbolbm::Lattice& lat = turbolbm::lattice(name);
        const BlockGeometry g = block({5, 4, 1});
        for (const WallMode wall : {WallMode::one_step, WallMode::implicit}) {
            const LCtx c(lat, g, turbolbm::model::Elem::f32, wall);
            Emitter e;
            CHECK_NOTHROW(gen().emit_functions(e, c.sc));
            CHECK_FALSE(e.text().empty());
            Emitter et;
            const SetContext* sets[1] = {&c.sc};
            CHECK_NOTHROW((void)emit_tag_kernel(et, std::span<const SetContext* const>(sets, 1)));
            CHECK_FALSE(et.text().empty());
        }
        CHECK_NOTHROW((void)neighbour_index(g, lat, g.index(0, 0, 0), 5));
        CHECK(neighbour_index(g, lat, g.index(2, 1, 0), 5) == g.index(2, 1, 0));
    }
}

TEST_CASE("every emitter checks the pairing: D2Q9 with directions 2 and 3 exchanged") {
    std::array<turbolbm::test_a::V3, 9> c = turbolbm::test_a::kD2Q9;
    std::swap(c[2], c[3]);
    const turbolbm::Lattice bad = turbolbm::test_a::make_lattice("d2q9", 2, c);
    const BlockGeometry g = block({7, 5, 1});
    for (const WallMode wall : {WallMode::one_step, WallMode::implicit}) {
        const LCtx ctx(bad, g, turbolbm::model::Elem::f32, wall);
        {
            Emitter e;
            CHECK(throws_with([&] { gen().emit_functions(e, ctx.sc); }, ErrorKind::Configuration, "MEM-2"));
            CHECK(e.text().empty());
        }
        {
            Emitter e;
            const SetContext* sets[1] = {&ctx.sc};
            CHECK(throws_with([&] { (void)emit_tag_kernel(e, std::span<const SetContext* const>(sets, 1)); }, ErrorKind::Configuration, "MEM-2"));
            CHECK(e.text().empty());
        }
        {
            Emitter e;
            CHECK(throws_with([&] { emit_init(e, ctx.sc); }, ErrorKind::Configuration, "MEM-2"));
            CHECK(e.text().empty());
        }
        {
            Emitter e;
            CHECK(throws_with([&] { (void)emit_init_kernel(e, ctx.sc); }, ErrorKind::Configuration, "MEM-2"));
            CHECK(e.text().empty());
        }
    }
    const LCtx ctx(bad, g, turbolbm::model::Elem::f32, WallMode::one_step);
    Emitter e;
    const std::string msg = error_message([&] { gen().emit_functions(e, ctx.sc); });
    CHECK(msg.find("MEM-2: lattice d2q9: direction 1") == 0);
}

TEST_CASE("scalar sets have no initialisation yet: emit_init and emit_init_kernel refuse D2Q5 and D3Q7, the other emitters accept them") {
    for (const LatInfo& L : kLattices) {
        if (!L.scalar) continue;
        INFO("lattice " << std::string(L.name));
        const turbolbm::Lattice& lat = turbolbm::lattice(L.name);
        const BlockGeometry g = block(L.owned);
        const std::string message = std::string("MEM-4: set f: lattice ") + L.name + " is a scalar lattice; its initialisation is not built";
        for (const turbolbm::model::Elem storage : {turbolbm::model::Elem::f32, turbolbm::model::Elem::f16s})
            for (const WallMode wall : {WallMode::one_step, WallMode::implicit}) {
                const LCtx c(lat, g, storage, wall);
                for (const InitFault fault : {InitFault::none, InitFault::no_second_generation}) {
                    Emitter e;
                    CHECK(throws_with([&] { emit_init(e, c.sc, fault); }, ErrorKind::Configuration, "MEM-4"));
                    CHECK(error_message([&] { emit_init(e, c.sc, fault); }) == message);
                    CHECK(e.text().empty());
                }
                {
                    Emitter e;
                    CHECK(throws_with([&] { (void)emit_init_kernel(e, c.sc); }, ErrorKind::Configuration, "MEM-4"));
                    CHECK(error_message([&] { (void)emit_init_kernel(e, c.sc); }) == message);
                    CHECK(e.text().empty());
                }
                {
                    Emitter e;
                    CHECK_NOTHROW(gen().emit_functions(e, c.sc));
                    CHECK_FALSE(e.text().empty());
                }
                {
                    Emitter e;
                    const SetContext* sets[1] = {&c.sc};
                    CHECK_NOTHROW((void)emit_tag_kernel(e, std::span<const SetContext* const>(sets, 1)));
                    CHECK_FALSE(e.text().empty());
                }
                {
                    Emitter e;
                    CHECK_NOTHROW(gen().emit_load(e, c.sc));
                    CHECK_NOTHROW(gen().emit_store(e, c.sc));
                }
            }
    }
}

TEST_CASE("load and store refuse a bad lattice or block") {
    std::array<turbolbm::test_a::V3, 9> c = turbolbm::test_a::kD2Q9;
    std::swap(c[2], c[3]);
    const turbolbm::Lattice bad = turbolbm::test_a::make_lattice("d2q9", 2, c);
    const BlockGeometry g = block({7, 5, 1});
    for (const WallMode wall : {WallMode::one_step, WallMode::implicit}) {
        const LCtx ctx(bad, g, turbolbm::model::Elem::f32, wall);
        Emitter el, es;
        CHECK(throws_with([&] { gen().emit_load(el, ctx.sc); }, ErrorKind::Configuration, "MEM-2"));
        CHECK(el.text().empty());
        CHECK(throws_with([&] { gen().emit_store(es, ctx.sc); }, ErrorKind::Configuration, "MEM-2"));
        CHECK(es.text().empty());
    }
    const turbolbm::Lattice& lat = turbolbm::lattice("d2q9");
    const BlockGeometry two = block({7, 5, 2});
    for (const WallMode wall : {WallMode::one_step, WallMode::implicit}) {
        const LCtx ctx(lat, two, turbolbm::model::Elem::f32, wall);
        Emitter el, es;
        CHECK(throws_with([&] { gen().emit_load(el, ctx.sc); }, ErrorKind::Configuration, kMem22));
        CHECK(el.text().empty());
        CHECK(throws_with([&] { gen().emit_store(es, ctx.sc); }, ErrorKind::Configuration, kMem22));
        CHECK(es.text().empty());
    }
}

TEST_CASE("one owned z cell with z split: the block check answers before the geometry check") {
    const turbolbm::Lattice& lat = turbolbm::lattice("d2q9");
    const BlockGeometry g = block({7, 5, 1}, {false, false, true}, 1);
    CHECK(throws_with([&] { (void)neighbour_index(g, lat, 0, 1); }, ErrorKind::Configuration, kMem22));
    LCtx ctx(lat, block({7, 5, 1}), turbolbm::model::Elem::f32, WallMode::one_step);
    ctx.geom = g;
    Emitter e;
    CHECK(throws_with([&] { (void)emit_init_kernel(e, ctx.sc); }, ErrorKind::Configuration, kMem22));
    CHECK(e.text().empty());
}
