#include <doctest/doctest.h>

#include <algorithm>
#include <array>
#include <cstdint>
#include <optional>
#include <string>
#include <vector>

#include "domain/partition.hpp"
#include "domain/scatter.hpp"
#include "support_m21.hpp"

using namespace turbolbm::domain;
using turbolbm::ErrorKind;
using m21::U3;

TEST_CASE("padded block") {
    for (std::uint32_t h : {1u, 2u}) {
        CAPTURE(h);
        const Partition p(m21::make_spec({13, 9, 5}, {std::vector<std::uint32_t>{4, 9}, std::vector<std::uint32_t>{5}, {}}, {true, true, true}, h));
        CHECK(p.blocks_per_axis() == U3{3, 2, 1});
        REQUIRE(p.blocks().size() == 6);
        const std::uint32_t ox[3] = {0, 4, 9}, nx[3] = {4, 5, 4}, oy[2] = {0, 5}, ny[2] = {5, 4};
        for (std::uint32_t by = 0; by < 2; ++by) {
            for (std::uint32_t bx = 0; bx < 3; ++bx) {
                const std::uint32_t i = bx + 3 * by;
                CAPTURE(i);
                const Block& b = p.blocks()[i];
                CHECK(b.index == i);
                CHECK(b.coord == U3{bx, by, 0});
                CHECK(b.origin == U3{ox[bx], oy[by], 0});
                CHECK(b.owned == U3{nx[bx], ny[by], 5});
                CHECK(b.split == std::array<bool, 3>{true, true, false});
                CHECK(b.halo == h);
                CHECK(b.pad() == U3{h, h, 0});
                CHECK(b.padded() == U3{nx[bx] + 2 * h, ny[by] + 2 * h, 5});
                CHECK(b.cells_padded() == std::uint64_t(nx[bx] + 2 * h) * (ny[by] + 2 * h) * 5);
            }
        }
    }
    SUBCASE("a non-periodic split axis is padded on both sides, also at the outer faces") {
        const Partition p(m21::make_spec({13, 9, 5}, {std::vector<std::uint32_t>{4, 9}, std::vector<std::uint32_t>{5}, {}}, {false, false, false}, 2));
        REQUIRE(p.blocks().size() == 6);
        const Block& b0 = p.blocks()[0];
        CHECK(b0.pad() == U3{2, 2, 0});
        CHECK(b0.padded() == U3{8, 9, 5});
        CHECK(b0.cells_padded() == 8u * 9u * 5u);
        const Block& b5 = p.blocks()[5];
        CHECK(b5.pad() == U3{2, 2, 0});
        CHECK(b5.padded() == U3{8, 8, 5});
        CHECK(b5.cells_padded() == 8u * 8u * 5u);
    }
    SUBCASE("a single block has no split axis and no padding (last sentence)") {
        const Partition p(m21::make_spec({7, 6, 5}, {}));
        REQUIRE(p.blocks().size() == 1);
        const Block& b = p.blocks()[0];
        CHECK(b.split == std::array<bool, 3>{false, false, false});
        CHECK(b.pad() == U3{0, 0, 0});
        CHECK(b.padded() == U3{7, 6, 5});
        CHECK(b.cells_padded() == 210);
        CHECK(b.origin == U3{0, 0, 0});
        CHECK(p.offsets(0).empty());
    }
    SUBCASE("the spec comes back unchanged") {
        const auto s = m21::make_spec({13, 9, 5}, {std::vector<std::uint32_t>{4, 9}, std::vector<std::uint32_t>{5}, {}}, {false, true, true}, 2, 1);
        const Partition p(s);
        CHECK(p.spec().global == s.global);
        CHECK(p.spec().cuts == s.cuts);
        CHECK(p.spec().periodic == s.periodic);
        CHECK(p.spec().halo == 2);
    }
}

TEST_CASE("neighbours") {
    SUBCASE("2 x 2 x 2 periodic: 26 offsets with an owner each, offsets +1 and -1 name the same block") {
        const Partition p(m21::make_spec({8, 8, 8}, {std::vector<std::uint32_t>{4}, std::vector<std::uint32_t>{4}, std::vector<std::uint32_t>{4}}));
        REQUIRE(p.blocks().size() == 8);
        for (std::uint32_t b = 0; b < 8; ++b) {
            CAPTURE(b);
            const auto offs = p.offsets(b);
            REQUIRE(offs.size() == 26);
            int last = -1;
            for (const auto& o : offs) {
                const int code = offset_code(o);
                CHECK(code > last);
                CHECK(code != 13);
                last = code;
                const auto nb = p.neighbour(b, o);
                REQUIRE(nb.has_value());
                const U3 c = {b % 2, (b / 2) % 2, b / 4};
                const std::uint32_t want = ((c[0] + 2 + o[0]) % 2) + 2 * (((c[1] + 2 + o[1]) % 2) + 2 * ((c[2] + 2 + o[2]) % 2));
                CHECK(*nb == want);
                for (int a = 0; a < 3; ++a) {
                    if (o[a] == 0) continue;
                    Offset o2 = o;
                    o2[a] = -o[a];
                    CHECK(p.neighbour(b, o2) == nb);
                    CHECK(offset_code(o2) != code);
                }
            }
        }
    }
    SUBCASE("offset code") {
        CHECK(offset_code({0, 0, 0}) == 13);
        CHECK(offset_code({-1, -1, -1}) == 0);
        CHECK(offset_code({1, 1, 1}) == 26);
        CHECK(offset_code({1, 0, 0}) == 14);
        CHECK(offset_code({0, 1, 0}) == 16);
        CHECK(offset_code({0, 0, 1}) == 22);
        CHECK(offset_code({-1, 1, -1}) == 6);
    }
    SUBCASE("x non-periodic: no owner beyond the outer faces, the other axes unchanged") {
        const Partition p(m21::make_spec({8, 8, 8}, {std::vector<std::uint32_t>{4}, std::vector<std::uint32_t>{4}, std::vector<std::uint32_t>{4}}, {false, true, true}));
        for (std::uint32_t b = 0; b < 8; ++b) {
            CAPTURE(b);
            const std::uint32_t bx = b % 2;
            CHECK(p.offsets(b).size() == 26);
            std::size_t with_owner = 0;
            for (const auto& o : p.offsets(b)) {
                const auto nb = p.neighbour(b, o);
                const bool outside = (bx == 0 && o[0] == -1) || (bx == 1 && o[0] == 1);
                CHECK(nb.has_value() == !outside);
                with_owner += nb.has_value();
                if (nb && o[0] == 0) CHECK(((*nb) % 2) == bx);
            }
            CHECK(with_owner == 17);
        }
        CHECK_FALSE(p.neighbour(0, {-1, 0, 0}).has_value());
        CHECK_FALSE(p.neighbour(0, {-1, 1, 1}).has_value());
        CHECK_FALSE(p.neighbour(1, {1, 0, 0}).has_value());
        CHECK(p.neighbour(0, {1, 0, 0}) == std::optional<std::uint32_t>(1));
        CHECK(p.neighbour(1, {-1, 0, 0}) == std::optional<std::uint32_t>(0));
        CHECK(p.neighbour(0, {0, -1, 0}) == std::optional<std::uint32_t>(2));
    }
    SUBCASE("3 x 2 x 1: offsets exist only on split axes, z offsets and o = 0 give nullopt") {
        const Partition p(m21::make_spec({13, 9, 5}, {std::vector<std::uint32_t>{4, 9}, std::vector<std::uint32_t>{5}, {}}));
        for (std::uint32_t b = 0; b < 6; ++b) {
            CAPTURE(b);
            const auto offs = p.offsets(b);
            CHECK(offs.size() == 8);
            for (const auto& o : offs) CHECK(o[2] == 0);
            CHECK_FALSE(p.neighbour(b, {0, 0, 0}).has_value());
            CHECK_FALSE(p.neighbour(b, {0, 0, 1}).has_value());
            CHECK_FALSE(p.neighbour(b, {1, 0, -1}).has_value());
            CHECK_FALSE(p.neighbour(b, {-1, -1, 1}).has_value());
            const std::uint32_t bx = b % 3, by = b / 3;
            CHECK(p.neighbour(b, {1, 0, 0}) == std::optional<std::uint32_t>(((bx + 1) % 3) + 3 * by));
            CHECK(p.neighbour(b, {-1, 0, 0}) == std::optional<std::uint32_t>(((bx + 2) % 3) + 3 * by));
            CHECK(p.neighbour(b, {-1, 1, 0}) == std::optional<std::uint32_t>(((bx + 2) % 3) + 3 * ((by + 1) % 2)));
        }
        std::vector<int> codes;
        for (const auto& o : p.offsets(0)) codes.push_back(offset_code(o));
        CHECK(codes == std::vector<int>{9, 10, 11, 12, 14, 15, 16, 17});
    }
    SUBCASE("an unsplit axis has no offsets even when periodic") {
        const Partition p(m21::make_spec({8, 8, 1}, {std::vector<std::uint32_t>{4}, {}, {}}));
        CHECK(p.offsets(0).size() == 2);
        CHECK_FALSE(p.neighbour(0, {0, 1, 0}).has_value());
        CHECK_FALSE(p.neighbour(0, {1, 1, 0}).has_value());
    }
}

TEST_CASE("global_of round trip") {
    struct Case {
        const char* name;
        turbolbm::domain::PartitionSpec spec;
    };
    std::vector<Case> cases;
    cases.push_back({"3x2x1 periodic h1", m21::make_spec({13, 9, 5}, {std::vector<std::uint32_t>{4, 9}, std::vector<std::uint32_t>{5}, {}})});
    cases.push_back({"3x2x1 x non-periodic h2", m21::make_spec({13, 9, 5}, {std::vector<std::uint32_t>{4, 9}, std::vector<std::uint32_t>{5}, {}}, {false, true, true}, 2)});
    cases.push_back({"2x2x2 all non-periodic h1", m21::make_spec({6, 5, 4}, {std::vector<std::uint32_t>{3}, std::vector<std::uint32_t>{2}, std::vector<std::uint32_t>{2}}, {false, false, false})});
    cases.push_back({"2x2x2 y,z non-periodic h2", m21::make_spec({6, 6, 4}, {std::vector<std::uint32_t>{3}, std::vector<std::uint32_t>{3}, std::vector<std::uint32_t>{2}}, {true, false, false}, 2)});
    cases.push_back({"2D 4x1x1 periodic", m21::make_spec({11, 6, 1}, {std::vector<std::uint32_t>{2, 5, 9}, {}, {}})});
    cases.push_back({"2x1x1 periodic h2, owned extent exactly 2", m21::make_spec({4, 3, 1}, {std::vector<std::uint32_t>{2}, {}, {}}, {true, true, true}, 2)});
    cases.push_back({"single block", m21::make_spec({5, 4, 3}, {})});
    for (const auto& c : cases) {
        CAPTURE(c.name);
        const Partition p(c.spec);
        const m21::Oracle orc(c.spec);
        const auto& g = c.spec.global;
        const std::uint64_t N = std::uint64_t(g[0]) * g[1] * g[2];
        std::vector<int> owned_count(N, 0);
        std::uint64_t owned_total = 0;
        REQUIRE(p.blocks().size() == orc.count());
        for (const Block& b : p.blocks()) {
            CAPTURE(b.index);
            const U3 pad = orc.pad(), pd = orc.padded(b.index), own = orc.owned(b.index);
            REQUIRE(b.cells_padded() == orc.cells(b.index));
            for (std::uint64_t n = 0; n < orc.cells(b.index); ++n) {
                const U3 lc = m21::local_coords(n, pd);
                bool owned = true;
                for (int a = 0; a < 3; ++a) owned = owned && lc[a] >= pad[a] && lc[a] < pad[a] + own[a];
                REQUIRE(p.is_owned(b.index, n) == owned);
                const auto want = orc.global_cell(b.index, n);
                const bool beyond = !want.has_value();
                const U3 gc = want ? *want : U3{};
                const auto got = p.global_of(b.index, n);
                REQUIRE(got.has_value() == !beyond);
                Offset o{0, 0, 0};
                for (int a = 0; a < 3; ++a) o[a] = lc[a] < pad[a] ? -1 : (lc[a] >= pad[a] + own[a] ? 1 : 0);
                if (beyond) {
                    CHECK_FALSE(owned);
                    CHECK_FALSE(p.neighbour(b.index, o).has_value());
                    continue;
                }
                REQUIRE(*got == gc);
                const std::uint32_t own_block = p.owner(*got);
                REQUIRE(own_block == orc.owner_of(gc));
                if (owned) {
                    CHECK(own_block == b.index);
                    ++owned_total;
                    ++owned_count[gc[0] + std::uint64_t(g[0]) * (gc[1] + std::uint64_t(g[1]) * gc[2])];
                } else {
                    CHECK(own_block != b.index);
                    const auto nb = p.neighbour(b.index, o);
                    REQUIRE(nb.has_value());
                    CHECK(*nb == own_block);
                }
            }
        }
        CHECK(owned_total == N);
        CHECK(std::all_of(owned_count.begin(), owned_count.end(), [](int k) { return k == 1; }));
    }
    SUBCASE("literal corner ghosts") {
        const Partition p(m21::make_spec({6, 5, 4}, {std::vector<std::uint32_t>{3}, std::vector<std::uint32_t>{2}, std::vector<std::uint32_t>{2}}));
        const Block& b0 = p.blocks()[0];
        REQUIRE(b0.padded() == U3{5, 4, 4});
        CHECK(p.global_of(0, 0) == std::optional<U3>(U3{5, 4, 3}));
        CHECK(p.global_of(0, 1 + 5 * (1 + 4 * 1)) == std::optional<U3>(U3{0, 0, 0}));
        CHECK(p.global_of(0, 4 + 5 * (3 + 4 * 3)) == std::optional<U3>(U3{3, 2, 2}));
        CHECK(p.owner({3, 2, 2}) == 7);
        const Block& b7 = p.blocks()[7];
        CHECK(b7.origin == U3{3, 2, 2});
        CHECK(b7.owned == U3{3, 3, 2});
        CHECK(p.global_of(7, 0) == std::optional<U3>(U3{2, 1, 1}));
        CHECK(p.global_of(7, std::uint64_t(b7.cells_padded()) - 1) == std::optional<U3>(U3{0, 0, 0}));
    }
}

TEST_CASE("default partition") {
    auto cuts_of = [](const PartitionSpec& s) { return s.cuts; };
    using V = std::vector<std::uint32_t>;
    SUBCASE("longest axis x, 3 devices: sizes 34, 33, 33") {
        const auto s = default_partition({100, 40, 40}, 3, 1);
        CHECK(cuts_of(s) == std::array<V, 3>{V{34, 67}, V{}, V{}});
        CHECK(s.devices == 3);
        CHECK(s.halo == 1);
        CHECK(s.global == U3{100, 40, 40});
        CHECK(s.periodic == std::array<bool, 3>{true, true, true});
    }
    SUBCASE("longest axis y") {
        CHECK(cuts_of(default_partition({40, 100, 40}, 3, 1)) == std::array<V, 3>{V{}, V{34, 67}, V{}});
    }
    SUBCASE("longest axis z") {
        CHECK(cuts_of(default_partition({20, 20, 90}, 2, 1)) == std::array<V, 3>{V{}, V{}, V{45}});
    }
    SUBCASE("ties: x before y before z") {
        CHECK(cuts_of(default_partition({60, 60, 60}, 2, 1)) == std::array<V, 3>{V{30}, V{}, V{}});
        CHECK(cuts_of(default_partition({50, 50, 10}, 2, 1)) == std::array<V, 3>{V{25}, V{}, V{}});
        CHECK(cuts_of(default_partition({10, 50, 50}, 2, 1)) == std::array<V, 3>{V{}, V{25}, V{}});
    }
    SUBCASE("the larger blocks come first") {
        CHECK(cuts_of(default_partition({10, 4, 4}, 3, 1)) == std::array<V, 3>{V{4, 7}, V{}, V{}});
        CHECK(cuts_of(default_partition({11, 4, 4}, 4, 1)) == std::array<V, 3>{V{3, 6, 9}, V{}, V{}});
        CHECK(cuts_of(default_partition({64, 64, 1}, 4, 1)) == std::array<V, 3>{V{16, 32, 48}, V{}, V{}});
    }
    SUBCASE("1 device: no cut, one block, halo passed through") {
        const auto s = default_partition({100, 40, 40}, 1, 2);
        CHECK(cuts_of(s) == std::array<V, 3>{V{}, V{}, V{}});
        CHECK(s.halo == 2);
        const Partition p(s);
        CHECK(p.blocks().size() == 1);
        CHECK(p.blocks()[0].split == std::array<bool, 3>{false, false, false});
        CHECK(p.blocks()[0].owned == U3{100, 40, 40});
    }
    SUBCASE("each device owns one block, in order, and the partition is accepted") {
        const Partition p(default_partition({100, 40, 40}, 3, 1));
        REQUIRE(p.blocks().size() == 3);
        for (std::uint32_t i = 0; i < 3; ++i) CHECK(p.blocks()[i].device == i);
        CHECK(p.blocks()[0].owned == U3{34, 40, 40});
        CHECK(p.blocks()[1].owned == U3{33, 40, 40});
        CHECK(p.blocks()[2].origin == U3{67, 0, 0});
    }
}

TEST_CASE("extent below halo") {
    std::string msg;
    const std::vector<std::uint32_t> none;
    SUBCASE("x: a cut that leaves 1 cell, halo 2") {
        CHECK(m21::throws_kind([&] { Partition p(m21::make_spec({12, 8, 1}, {std::vector<std::uint32_t>{11}, none, none}, {true, true, true}, 2)); }, ErrorKind::Configuration, msg));
        CHECK(m21::names_requirement(msg));
        CHECK(msg.find("along x") != std::string::npos);
        CHECK(msg.find("block 1") != std::string::npos);
        CHECK(msg.find("halo") != std::string::npos);
    }
    SUBCASE("x: the first block owns 1 cell") {
        CHECK(m21::throws_kind([&] { Partition p(m21::make_spec({12, 8, 1}, {std::vector<std::uint32_t>{1}, none, none}, {true, true, true}, 2)); }, ErrorKind::Configuration, msg));
        CHECK(msg.find("along x") != std::string::npos);
        CHECK(msg.find("block 0") != std::string::npos);
        CHECK(msg.find("halo") != std::string::npos);
    }
    SUBCASE("y: a cut that leaves 1 cell, halo 2") {
        CHECK(m21::throws_kind([&] { Partition p(m21::make_spec({12, 8, 1}, {none, std::vector<std::uint32_t>{7}, none}, {true, true, true}, 2)); }, ErrorKind::Configuration, msg));
        CHECK(msg.find("along y") != std::string::npos);
        CHECK(msg.find("block 1") != std::string::npos);
    }
    SUBCASE("z: a cut that leaves 1 cell, halo 2") {
        CHECK(m21::throws_kind([&] { Partition p(m21::make_spec({12, 8, 8}, {none, none, std::vector<std::uint32_t>{7}}, {true, true, true}, 2)); }, ErrorKind::Configuration, msg));
        CHECK(msg.find("along z") != std::string::npos);
        CHECK(msg.find("block 1") != std::string::npos);
    }
    SUBCASE("an extent equal to the halo is valid, and so is 1 cell with halo 1 and an unsplit axis of 1 cell") {
        CHECK_NOTHROW(Partition(m21::make_spec({12, 8, 1}, {std::vector<std::uint32_t>{10}, none, none}, {true, true, true}, 2)));
        CHECK_NOTHROW(Partition(m21::make_spec({12, 8, 1}, {std::vector<std::uint32_t>{11}, none, none}, {true, true, true}, 1)));
        CHECK_NOTHROW(Partition(m21::make_spec({12, 8, 1}, {std::vector<std::uint32_t>{6}, none, none}, {true, true, true}, 2)));
    }
}

TEST_CASE("level") {
    const Partition p(m21::make_spec({13, 9, 5}, {std::vector<std::uint32_t>{4, 9}, std::vector<std::uint32_t>{5}, {}}));
    REQUIRE(p.blocks().size() == 6);
    for (const Block& b : p.blocks()) CHECK(b.level == 0);
    const Partition q(default_partition({16, 16, 16}, 1, 1));
    CHECK(q.blocks()[0].level == 0);
    CHECK(Block{}.level == 0);
}

TEST_CASE("configuration errors") {
    using V = std::vector<std::uint32_t>;
    const V none;
    std::string msg;
    auto bad = [&](const PartitionSpec& s) { return m21::throws_kind([&] { Partition p(s); }, ErrorKind::Configuration, msg) && m21::names_requirement(msg); };
    SUBCASE("a zero global extent") {
        CHECK(bad(m21::make_spec({0, 4, 4}, {})));
        CHECK(bad(m21::make_spec({4, 4, 0}, {})));
    }
    SUBCASE("cuts not strictly increasing or outside (0, global)") {
        CHECK(bad(m21::make_spec({12, 8, 8}, {V{6, 6}, none, none})));
        CHECK(bad(m21::make_spec({12, 8, 8}, {V{8, 4}, none, none})));
        CHECK(bad(m21::make_spec({12, 8, 8}, {V{0, 6}, none, none})));
        CHECK(bad(m21::make_spec({12, 8, 8}, {none, V{8}, none})));
        CHECK(bad(m21::make_spec({12, 8, 8}, {none, V{9}, none})));
        CHECK(bad(m21::make_spec({12, 8, 8}, {none, none, V{20}})));
    }
    SUBCASE("a cut along z when global z is 1 (2D)") {
        CHECK(bad(m21::make_spec({12, 8, 1}, {none, none, V{1}})));
        CHECK(bad(m21::make_spec({12, 8, 1}, {none, none, V{2}})));
    }
    SUBCASE("halo not 1 or 2") {
        CHECK(bad(m21::make_spec({12, 8, 8}, {V{6}, none, none}, {true, true, true}, 0)));
        CHECK(bad(m21::make_spec({12, 8, 8}, {V{6}, none, none}, {true, true, true}, 3)));
        CHECK_NOTHROW(Partition(m21::make_spec({12, 8, 8}, {V{6}, none, none}, {true, true, true}, 1)));
        CHECK_NOTHROW(Partition(m21::make_spec({12, 8, 8}, {V{6}, none, none}, {true, true, true}, 2)));
    }
    SUBCASE("device_of_block of another length than the block count, or an entry >= devices") {
        CHECK(bad(m21::make_spec({12, 8, 8}, {V{6}, none, none}, {true, true, true}, 1, 2, {0})));
        CHECK(bad(m21::make_spec({12, 8, 8}, {V{6}, none, none}, {true, true, true}, 1, 2, {0, 1, 0})));
        CHECK(bad(m21::make_spec({12, 8, 8}, {V{6}, none, none}, {true, true, true}, 1, 2, {0, 2})));
        CHECK(bad(m21::make_spec({12, 8, 8}, {V{6}, none, none}, {true, true, true}, 1, 1, {0, 1})));
    }
    SUBCASE("several blocks on one device") {
        const Partition p(m21::make_spec({12, 8, 8}, {V{3, 6, 9}, none, none}, {true, true, true}, 1, 2, {0, 1, 0, 1}));
        REQUIRE(p.blocks().size() == 4);
        CHECK(p.blocks()[0].device == 0);
        CHECK(p.blocks()[1].device == 1);
        CHECK(p.blocks()[2].device == 0);
        CHECK(p.blocks()[3].device == 1);
        const Partition q(m21::make_spec({12, 8, 8}, {V{3, 6, 9}, none, none}, {true, true, true}, 1, 2, {1, 1, 1, 1}));
        for (const Block& b : q.blocks()) CHECK(b.device == 1);
        const Partition r(m21::make_spec({12, 8, 8}, {V{3, 6, 9}, none, none}, {true, true, true}, 1, 2));
        REQUIRE(r.blocks().size() == 4);
        for (const Block& b : r.blocks()) CHECK(b.device == 0);
    }
}

TEST_CASE("refusals of bad indices") {
    using V = std::vector<std::uint32_t>;
    const V none;
    const Partition p(m21::make_spec({13, 9, 5}, {V{4, 9}, V{5}, none}));
    std::string msg;
    auto refused = [&](auto&& f) {
        const bool ok = m21::throws_kind(f, ErrorKind::InvalidArgument, msg);
        return ok && msg.rfind("DEV-3:", 0) == 0;
    };
    const std::uint64_t np0 = p.blocks()[0].cells_padded();
    const std::vector<std::byte> glob(13 * 9 * 5 * 4);
    std::vector<std::byte> glob_w(glob.size());
    const std::vector<std::byte> beyond(4);
    SUBCASE("block index >= the block count") {
        CHECK(refused([&] { (void)p.global_of(6, 0); }));
        CHECK(refused([&] { (void)p.is_owned(6, 0); }));
        CHECK(refused([&] { (void)p.offsets(6); }));
        CHECK(refused([&] { (void)p.neighbour(6, {1, 0, 0}); }));
        CHECK(refused([&] { (void)scatter(p, 6, glob, 4, 1, beyond); }));
        CHECK(refused([&] { gather(p, 6, std::vector<std::byte>(16), glob_w, 4, 1); }));
        CHECK(refused([&] { (void)p.local_owned(6, {0, 0, 0}); }));
        CHECK_NOTHROW((void)p.offsets(5));
    }
    SUBCASE("local index >= cells_padded") {
        CHECK(refused([&] { (void)p.global_of(0, np0); }));
        CHECK(refused([&] { (void)p.is_owned(0, np0); }));
        CHECK_NOTHROW((void)p.global_of(0, np0 - 1));
        CHECK_NOTHROW((void)p.is_owned(0, np0 - 1));
    }
    SUBCASE("a global cell outside the grid") {
        CHECK(refused([&] { (void)p.owner({13, 0, 0}); }));
        CHECK(refused([&] { (void)p.owner({0, 9, 0}); }));
        CHECK(refused([&] { (void)p.owner({0, 0, 5}); }));
        CHECK(refused([&] { (void)p.local_owned(0, {13, 0, 0}); }));
        CHECK(p.owner({12, 8, 4}) == 5);
    }
    SUBCASE("an offset component outside -1..1") {
        CHECK(refused([&] { (void)p.neighbour(0, {2, 0, 0}); }));
        CHECK(refused([&] { (void)p.neighbour(0, {0, -2, 0}); }));
        CHECK(refused([&] { (void)p.neighbour(0, {0, 0, 2}); }));
        CHECK(refused([&] { (void)p.neighbour(0, {1, 0, -3}); }));
    }
}

TEST_CASE("default partition refuses more devices than cells on the longest axis") {
    std::string msg;
    CHECK(m21::throws_kind([&] { (void)default_partition({4, 3, 2}, 5, 1); }, ErrorKind::Configuration, msg));
    CHECK(msg.find("DEV-1") != std::string::npos);
    CHECK(msg.find('5') != std::string::npos);
    CHECK(m21::throws_kind([&] { (void)default_partition({64, 64, 1}, 65, 1); }, ErrorKind::Configuration, msg));
    CHECK(msg.find("65") != std::string::npos);
    CHECK_NOTHROW((void)default_partition({4, 3, 2}, 4, 1));
    CHECK(m21::throws_kind([&] { (void)default_partition({4, 3, 2}, 0, 1); }, ErrorKind::Configuration, msg));
    CHECK(msg.find("DEV-1") != std::string::npos);
}

TEST_CASE("Partition refuses devices == 0") {
    std::string msg;
    CHECK(m21::throws_kind([&] { Partition p(m21::make_spec({8, 8, 8}, {}, {true, true, true}, 1, 0)); }, ErrorKind::Configuration, msg));
    CHECK(m21::names_requirement(msg));
    CHECK(msg.find("devices") != std::string::npos);
}

TEST_CASE("local_owned") {
    using V = std::vector<std::uint32_t>;
    const V none;
    struct Case { const char* name; turbolbm::domain::PartitionSpec spec; };
    std::vector<Case> cases;
    cases.push_back({"3x2x1 h1 periodic", m21::make_spec({13, 9, 5}, {V{4, 9}, V{5}, none})});
    cases.push_back({"2x2x2 h2 x non-periodic", m21::make_spec({8, 6, 6}, {V{4}, V{3}, V{3}}, {false, true, true}, 2)});
    for (const auto& c : cases) {
        CAPTURE(c.name);
        const Partition p(c.spec);
        const m21::Oracle orc(c.spec);
        const auto& g = c.spec.global;
        for (const Block& b : p.blocks()) {
            CAPTURE(b.index);
            const U3 pad = orc.pad(), pd = orc.padded(b.index);
            for (std::uint32_t z = 0; z < g[2]; ++z)
                for (std::uint32_t y = 0; y < g[1]; ++y)
                    for (std::uint32_t x = 0; x < g[0]; ++x) {
                        const U3 cell{x, y, z};
                        const auto n = p.local_owned(b.index, cell);
                        if (orc.owner_of(cell) != b.index) {
                            REQUIRE_FALSE(n.has_value());
                            continue;
                        }
                        REQUIRE(n.has_value());
                        REQUIRE(p.is_owned(b.index, *n));
                        REQUIRE(p.global_of(b.index, *n) == std::optional<U3>(cell));
                        const U3 o = orc.origin(b.index);
                        const std::uint64_t want = (x - o[0] + pad[0]) + std::uint64_t(pd[0]) * ((y - o[1] + pad[1]) + std::uint64_t(pd[1]) * (z - o[2] + pad[2]));
                        REQUIRE(*n == want);
                    }
        }
    }
}
