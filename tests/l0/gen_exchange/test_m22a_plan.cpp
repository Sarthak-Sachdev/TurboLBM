#include <ostream>

#include <doctest/doctest.h>

#include <array>
#include <cstdint>
#include <functional>
#include <map>
#include <span>
#include <string>
#include <vector>

#include "../modules_core/modules_root.hpp"
#include "model/gen_exchange/exchange_plan.hpp"
#include "model/lattice/lattice.hpp"
#include "model/model.hpp"
#include "model/modules/registry.hpp"
#include "model/registry/registry.hpp"

using namespace turbolbm::model;

namespace {

using Off3 = std::array<int, 3>;

struct AxisBox {
    int o;
    std::uint32_t w;
    std::uint32_t r_lo, r_ext, s_lo, s_ext;
};

using AxisTable = std::vector<AxisBox>;

AxisBox find_axis(const AxisTable& t, int o, std::uint32_t w) {
    for (const AxisBox& a : t)
        if (a.o == o && (a.o == 0 || a.w == w)) return a;
    FAIL("no axis entry for o = " << o << ", w = " << w);
    return {};
}

const AxisTable kX7h1 = {{-1, 1, 0, 1, 1, 1}, {0, 1, 1, 7, 1, 7}, {1, 1, 8, 1, 7, 1}};
const AxisTable kY5h1 = {{-1, 1, 0, 1, 1, 1}, {0, 1, 1, 5, 1, 5}, {1, 1, 6, 1, 5, 1}};
const AxisTable kX6h2 = {{-1, 1, 1, 1, 2, 1}, {-1, 2, 0, 2, 2, 2}, {0, 1, 2, 6, 2, 6}, {1, 1, 8, 1, 7, 1}, {1, 2, 8, 2, 6, 2}};
const AxisTable kZ4h2 = {{-1, 1, 1, 1, 2, 1}, {-1, 2, 0, 2, 2, 2}, {0, 1, 2, 4, 2, 4}, {1, 1, 6, 1, 5, 1}, {1, 2, 6, 2, 4, 2}};
AxisTable unsplit(std::uint32_t n) { return {{0, 1, 0, n, 0, n}, {0, 2, 0, n, 0, n}}; }

void check_boxes(const BlockGeometry& g, const std::array<AxisTable, 3>& axes, std::uint32_t w, const std::vector<Off3>& offsets) {
    for (const Off3& o : offsets) {
        INFO("offset (" << o[0] << "," << o[1] << "," << o[2] << ") w = " << w);
        const Box r = receive_box(g, Offset{o[0], o[1], o[2]}, w);
        const Box s = send_box(g, Offset{o[0], o[1], o[2]}, w);
        std::uint64_t rc = 1, sc = 1;
        for (std::size_t a = 0; a < 3; ++a) {
            const AxisBox e = find_axis(axes[a], o[a], w);
            CHECK_MESSAGE(r.lo[a] == e.r_lo, "receive lo, axis " << a);
            CHECK_MESSAGE(r.ext[a] == e.r_ext, "receive ext, axis " << a);
            CHECK_MESSAGE(s.lo[a] == e.s_lo, "send lo, axis " << a);
            CHECK_MESSAGE(s.ext[a] == e.s_ext, "send ext, axis " << a);
            rc *= e.r_ext;
            sc *= e.s_ext;
        }
        CHECK(r.cells() == rc);
        CHECK(s.cells() == sc);
        CHECK(r.cells() == s.cells());
    }
}

}

TEST_CASE("boxes: the offset code") {
    CHECK(exchange_offset_code(Offset{-1, -1, -1}) == 0);
    CHECK(exchange_offset_code(Offset{0, -1, -1}) == 1);
    CHECK(exchange_offset_code(Offset{1, 0, 0}) == 14);
    CHECK(exchange_offset_code(Offset{-1, 0, 0}) == 12);
    CHECK(exchange_offset_code(Offset{0, 1, 0}) == 16);
    CHECK(exchange_offset_code(Offset{0, -1, 0}) == 10);
    CHECK(exchange_offset_code(Offset{0, 0, 1}) == 22);
    CHECK(exchange_offset_code(Offset{0, 0, -1}) == 4);
    CHECK(exchange_offset_code(Offset{0, 0, 0}) == 13);
    CHECK(exchange_offset_code(Offset{1, 1, 1}) == 26);
    int expect = 0;
    for (int z = -1; z <= 1; ++z)
        for (int y = -1; y <= 1; ++y)
            for (int x = -1; x <= 1; ++x) CHECK(exchange_offset_code(Offset{x, y, z}) == expect++);
}

TEST_CASE("boxes: 2D block 7 x 5 split in x and y, halo 1") {
    BlockGeometry g;
    g.owned = {7, 5, 1};
    g.split = {true, true, false};
    g.halo = 1;
    CHECK(block_has_split(g));
    const std::vector<Off3> expect = {{-1, -1, 0}, {0, -1, 0}, {1, -1, 0}, {-1, 0, 0}, {1, 0, 0}, {-1, 1, 0}, {0, 1, 0}, {1, 1, 0}};
    const std::vector<Offset> got = block_offsets(g);
    REQUIRE(got.size() == expect.size());
    for (std::size_t i = 0; i < expect.size(); ++i) CHECK((got[i] == Offset{expect[i][0], expect[i][1], expect[i][2]}));
    check_boxes(g, {kX7h1, kY5h1, unsplit(1)}, 1, expect);
    const Box r = receive_box(g, Offset{1, 1, 0}, 1);
    CHECK((r.lo == std::array<std::uint32_t, 3>{8, 6, 0}));
    CHECK((r.ext == std::array<std::uint32_t, 3>{1, 1, 1}));
    CHECK(r.cells() == 1);
    const Box s = send_box(g, Offset{1, 0, 0}, 1);
    CHECK((s.lo == std::array<std::uint32_t, 3>{7, 1, 0}));
    CHECK((s.ext == std::array<std::uint32_t, 3>{1, 5, 1}));
    CHECK(s.cells() == 5);
}

TEST_CASE("boxes: 3D block 6 x 5 x 4 split in x and z, halo 2, widths 1 and 2") {
    BlockGeometry g;
    g.owned = {6, 5, 4};
    g.split = {true, false, true};
    g.halo = 2;
    CHECK(block_has_split(g));
    const std::vector<Off3> expect = {{-1, 0, -1}, {0, 0, -1}, {1, 0, -1}, {-1, 0, 0}, {1, 0, 0}, {-1, 0, 1}, {0, 0, 1}, {1, 0, 1}};
    const std::vector<Offset> got = block_offsets(g);
    REQUIRE(got.size() == 8);
    for (std::size_t i = 0; i < expect.size(); ++i) {
        CHECK((got[i] == Offset{expect[i][0], expect[i][1], expect[i][2]}));
        CHECK(exchange_offset_code(got[i]) == std::vector<int>{3, 4, 5, 12, 14, 21, 22, 23}[i]);
    }
    for (const std::uint32_t w : {1u, 2u}) check_boxes(g, {kX6h2, unsplit(5), kZ4h2}, w, expect);
    const Box r = receive_box(g, Offset{1, 0, 1}, 2);
    CHECK((r.lo == std::array<std::uint32_t, 3>{8, 0, 6}));
    CHECK((r.ext == std::array<std::uint32_t, 3>{2, 5, 2}));
    CHECK(r.cells() == 20);
    const Box s = send_box(g, Offset{1, 0, 1}, 2);
    CHECK((s.lo == std::array<std::uint32_t, 3>{6, 0, 4}));
    CHECK((s.ext == std::array<std::uint32_t, 3>{2, 5, 2}));
}

TEST_CASE("boxes: offsets of blocks with other split axes, and the unsplit block") {
    BlockGeometry none;
    none.owned = {8, 6, 4};
    none.split = {false, false, false};
    none.halo = 1;
    CHECK(!block_has_split(none));
    CHECK(block_offsets(none).empty());

    BlockGeometry one;
    one.owned = {8, 6, 4};
    one.split = {false, true, false};
    one.halo = 1;
    CHECK(block_has_split(one));
    const std::vector<Offset> o1 = block_offsets(one);
    REQUIRE(o1.size() == 2);
    CHECK((o1[0] == Offset{0, -1, 0}));
    CHECK((o1[1] == Offset{0, 1, 0}));

    BlockGeometry all;
    all.owned = {4, 4, 4};
    all.split = {true, true, true};
    all.halo = 1;
    const std::vector<Offset> o3 = block_offsets(all);
    REQUIRE(o3.size() == 26);
    int previous = -1;
    for (const Offset& o : o3) {
        const int code = exchange_offset_code(o);
        CHECK(code > previous);
        CHECK(code != 13);
        previous = code;
    }
}

TEST_CASE("boxes: shape filter") {
    for (int z = -1; z <= 1; ++z)
        for (int y = -1; y <= 1; ++y)
            for (int x = -1; x <= 1; ++x) {
                const int nz = (x != 0) + (y != 0) + (z != 0);
                INFO("offset (" << x << "," << y << "," << z << ")");
                if (nz == 0) continue;
                CHECK(shape_includes(HaloShape::faces, Offset{x, y, z}) == (nz == 1));
                CHECK(shape_includes(HaloShape::faces_edges, Offset{x, y, z}) == (nz <= 2));
                CHECK(shape_includes(HaloShape::full, Offset{x, y, z}) == true);
            }
}

namespace {

struct PairRow {
    Off3 o;
    std::vector<int> pairs;
};

const std::map<std::string, std::vector<PairRow>>& pair_table() {
    static const std::map<std::string, std::vector<PairRow>> t = {
        {"d2q5", {{{1, 0, 0}, {1}}, {{0, 1, 0}, {3}}}},
        {"d3q7", {{{1, 0, 0}, {1}}, {{0, 1, 0}, {3}}, {{0, 0, 1}, {5}}}},
        {"d2q9", {{{1, 0, 0}, {1, 5, 7}}, {{0, 1, 0}, {3, 5}}, {{0, -1, 0}, {7}}, {{1, 1, 0}, {5}}, {{1, -1, 0}, {7}}}},
        {"d3q15",
         {{{1, 0, 0}, {1, 7, 9, 11}},
          {{-1, 0, 0}, {13}},
          {{0, 1, 0}, {3, 7, 9, 13}},
          {{0, -1, 0}, {11}},
          {{0, 0, 1}, {5, 7, 11, 13}},
          {{0, 0, -1}, {9}},
          {{1, 1, 0}, {7, 9}},
          {{1, 0, 1}, {7, 11}},
          {{0, 1, 1}, {7, 13}},
          {{1, -1, 0}, {11}},
          {{1, 0, -1}, {9}},
          {{0, 1, -1}, {9}},
          {{-1, 1, 0}, {13}},
          {{-1, 0, 1}, {13}},
          {{0, -1, 1}, {11}},
          {{1, 1, 1}, {7}},
          {{1, 1, -1}, {9}},
          {{1, -1, 1}, {11}},
          {{-1, 1, 1}, {13}}}},
        {"d3q19",
         {{{1, 0, 0}, {1, 7, 9, 13, 15}},
          {{0, 1, 0}, {3, 7, 11, 17}},
          {{0, -1, 0}, {13}},
          {{0, 0, 1}, {5, 9, 11}},
          {{0, 0, -1}, {15, 17}},
          {{1, 1, 0}, {7}},
          {{1, 0, 1}, {9}},
          {{0, 1, 1}, {11}},
          {{1, -1, 0}, {13}},
          {{1, 0, -1}, {15}},
          {{0, 1, -1}, {17}}}},
        {"d3q27",
         {{{1, 0, 0}, {1, 7, 9, 13, 15, 19, 21, 23}},
          {{-1, 0, 0}, {25}},
          {{0, 1, 0}, {3, 7, 11, 17, 19, 21, 25}},
          {{0, -1, 0}, {13, 23}},
          {{0, 0, 1}, {5, 9, 11, 19, 23, 25}},
          {{0, 0, -1}, {15, 17, 21}},
          {{1, 1, 0}, {7, 19, 21}},
          {{1, 0, 1}, {9, 19, 23}},
          {{0, 1, 1}, {11, 19, 25}},
          {{1, -1, 0}, {13, 23}},
          {{1, 0, -1}, {15, 21}},
          {{0, 1, -1}, {17, 21}},
          {{-1, 1, 0}, {25}},
          {{-1, 0, 1}, {25}},
          {{0, -1, 1}, {23}},
          {{1, 1, 1}, {19}},
          {{1, 1, -1}, {21}},
          {{1, -1, 1}, {23}},
          {{-1, 1, 1}, {25}}}},
    };
    return t;
}

std::vector<int> expected_pairs(const std::string& lattice, const Off3& o) {
    for (const PairRow& r : pair_table().at(lattice))
        if (r.o == o) return r.pairs;
    return {};
}

ModelConfig config(const char* lattice, Elem storage, std::array<std::uint32_t, 3> owned, std::array<bool, 3> split) {
    ModelConfig c;
    c.modules = {std::string("lattice.") + lattice, "streaming.inplace", "boundary.wall", "collision.srt", "force.uniform", "output.fields"};
    c.storage["f"] = storage;
    c.wall = WallMode::one_step;
    c.flavours = {Flavour::lean, Flavour::writing};
    c.block = BlockGeometry{owned, split, 1};
    c.derived_outputs = {"rho", "u"};
    c.params["omega"] = ParamValue{{1.7}, false};
    c.f16s = F16sVariant::software;
    return c;
}

ModuleRegistry load() {
    ModuleRegistry r;
    r.load_tree(turbolbm_m08::modules_root());
    return r;
}

std::uint64_t round16(std::uint64_t v) { return (v + 15) / 16 * 16; }

struct Built {
    ModuleRegistry modules;
    ModelConfig cfg;
    ModelRegistry reg;
    Built(const char* lattice, Elem storage, std::array<std::uint32_t, 3> owned, std::array<bool, 3> split)
        : modules(load()), cfg(config(lattice, storage, owned, split)), reg(build_registry(resolve(modules, cfg), cfg)) {}
};

const Section* find_section(const MessageLayout& m, const std::string& name) {
    for (const Section& s : m.sections)
        if (s.name == name) return &s;
    return nullptr;
}

void check_layout_rules(const MessageLayout& m, std::span<const std::string> names) {
    std::uint64_t end = 0;
    std::size_t at = 0;
    for (const Section& s : m.sections) {
        while (at < names.size() && names[at] != s.name) ++at;
        CHECK_MESSAGE(at < names.size(), "section " << s.name << " out of the record order");
        CHECK_MESSAGE(s.offset % 16 == 0, "section " << s.name << " at offset " << s.offset);
        CHECK(s.offset >= end);
        CHECK(s.entries > 0);
        end = s.offset + s.bytes;
    }
    CHECK(m.bytes >= end);
    CHECK(m.bytes <= round16(end));
}

}

TEST_CASE("pair sets: plus_pairs equals the table for every lattice and offset") {
    for (const char* name : {"d2q5", "d2q9", "d3q7", "d3q15", "d3q19", "d3q27"}) {
        const turbolbm::Lattice& lat = turbolbm::lattice(name);
        std::size_t with_pairs = 0;
        for (int z = -1; z <= 1; ++z)
            for (int y = -1; y <= 1; ++y)
                for (int x = -1; x <= 1; ++x) {
                    if (x == 0 && y == 0 && z == 0) continue;
                    INFO(name << " offset (" << x << "," << y << "," << z << ")");
                    const std::vector<int> got = plus_pairs(lat, Offset{x, y, z});
                    const std::vector<int> want = expected_pairs(name, Off3{x, y, z});
                    CHECK(got == want);
                    with_pairs += want.empty() ? 0u : 1u;
                }
        const std::map<std::string, std::size_t> count = {{"d2q5", 2}, {"d2q9", 5}, {"d3q7", 3}, {"d3q15", 19}, {"d3q19", 11}, {"d3q27", 19}};
        CHECK_MESSAGE(with_pairs == count.at(name), name);
    }
}

TEST_CASE("pair sets: message layout of D3Q19 f32, block 6 x 5 x 4 split in x, y and z") {
    Built b("d3q19", Elem::f32, {6, 5, 4}, {true, true, true});
    REQUIRE(b.reg.fields.find("rho") != nullptr);
    CHECK(b.reg.fields.find("rho")->halo_shape == HaloShape::faces_edges);
    const std::vector<std::string> names = {"f", "rho"};

    {
        const MessageLayout m = message_layout(b.reg, b.cfg, names, Offset{1, 0, 0});
        REQUIRE(m.sections.size() == 2);
        CHECK(m.sections[0].name == "f");
        CHECK(m.sections[0].mode == HaloMode::ddf);
        CHECK(m.sections[0].entries == 100);
        CHECK(m.sections[0].bytes == 400);
        CHECK(m.sections[0].offset == 0);
        CHECK(m.sections[1].name == "rho");
        CHECK(m.sections[1].mode == HaloMode::read);
        CHECK(m.sections[1].entries == 20);
        CHECK(m.sections[1].bytes == 80);
        CHECK(m.sections[1].offset == 400);
        CHECK(m.bytes == 480);
        check_layout_rules(m, names);
    }
    {
        const MessageLayout m = message_layout(b.reg, b.cfg, names, Offset{-1, 0, 0});
        const Section* f = find_section(m, "f");
        REQUIRE(f != nullptr);
        CHECK(f->entries == 100);
        const Section* rho = find_section(m, "rho");
        REQUIRE(rho != nullptr);
        CHECK(rho->entries == 20);
    }
    CHECK(find_section(message_layout(b.reg, b.cfg, names, Offset{0, 1, 0}), "f")->entries == 120);
    CHECK(find_section(message_layout(b.reg, b.cfg, names, Offset{0, 1, 0}), "rho")->entries == 24);
    CHECK(find_section(message_layout(b.reg, b.cfg, names, Offset{0, 0, 1}), "f")->entries == 150);
    CHECK(find_section(message_layout(b.reg, b.cfg, names, Offset{0, 0, 1}), "rho")->entries == 30);
    {
        const MessageLayout m = message_layout(b.reg, b.cfg, names, Offset{1, 1, 0});
        REQUIRE(m.sections.size() == 2);
        CHECK(m.sections[0].entries == 4);
        CHECK(m.sections[0].bytes == 16);
        CHECK(m.sections[0].offset == 0);
        CHECK(m.sections[1].entries == 4);
        CHECK(m.sections[1].offset == 16);
        CHECK(m.bytes == 32);
        check_layout_rules(m, names);
    }
    CHECK(find_section(message_layout(b.reg, b.cfg, names, Offset{-1, -1, 0}), "f")->entries == 4);
    CHECK(find_section(message_layout(b.reg, b.cfg, names, Offset{1, -1, 0}), "f")->entries == 4);
    CHECK(find_section(message_layout(b.reg, b.cfg, names, Offset{-1, 1, 0}), "f")->entries == 4);
    {
        const MessageLayout m = message_layout(b.reg, b.cfg, names, Offset{1, 1, 1});
        CHECK(m.sections.empty());
        CHECK(m.bytes == 0);
    }
}

TEST_CASE("pair sets: alignment, 16-bit storage, celltype and a vector field") {
    {
        Built b("d3q19", Elem::f16s, {6, 5, 4}, {true, true, true});
        const std::vector<std::string> names = {"f", "rho"};
        const MessageLayout m = message_layout(b.reg, b.cfg, names, Offset{1, 0, 0});
        REQUIRE(m.sections.size() == 2);
        CHECK(m.sections[0].entries == 100);
        CHECK(m.sections[0].bytes == 200);
        CHECK(m.sections[1].offset == 208);
        CHECK(m.sections[1].bytes == 80);
        check_layout_rules(m, names);
    }
    {
        Built b("d3q19", Elem::f32, {6, 5, 4}, {true, true, true});
        const std::uint64_t cb = elem_bytes(b.reg.celltypes.elem());
        const std::vector<std::string> names = {"celltype", "f", "u"};
        const MessageLayout m = message_layout(b.reg, b.cfg, names, Offset{1, 0, 0});
        REQUIRE(m.sections.size() == 3);
        CHECK(m.sections[0].name == "celltype");
        CHECK(m.sections[0].mode == HaloMode::read);
        CHECK(m.sections[0].entries == 20);
        CHECK(m.sections[0].bytes == 20 * cb);
        CHECK(m.sections[0].offset == 0);
        CHECK(m.sections[1].name == "f");
        CHECK(m.sections[1].entries == 100);
        CHECK(m.sections[1].offset == round16(20 * cb));
        CHECK(m.sections[2].name == "u");
        CHECK(m.sections[2].entries == 60);
        CHECK(m.sections[2].bytes == 240);
        CHECK(m.sections[2].offset == round16(m.sections[1].offset + 400));
        check_layout_rules(m, names);
    }
    {
        Built b("d3q19", Elem::f32, {7, 5, 3}, {true, true, false});
        const std::vector<std::string> names = {"f", "rho"};
        CHECK(find_section(message_layout(b.reg, b.cfg, names, Offset{1, 0, 0}), "f")->entries == 75);
        CHECK(find_section(message_layout(b.reg, b.cfg, names, Offset{1, 0, 0}), "rho")->entries == 15);
        CHECK(find_section(message_layout(b.reg, b.cfg, names, Offset{1, 1, 0}), "f")->entries == 3);
        CHECK(find_section(message_layout(b.reg, b.cfg, names, Offset{1, 1, 0}), "rho")->entries == 3);
        CHECK(find_section(message_layout(b.reg, b.cfg, names, Offset{0, 1, 0}), "f")->entries == 105);
        CHECK(find_section(message_layout(b.reg, b.cfg, names, Offset{0, 1, 0}), "rho")->entries == 21);
    }
    {
        Built b("d2q9", Elem::f32, {7, 5, 1}, {true, true, false});
        REQUIRE(b.reg.fields.find("u") != nullptr);
        CHECK(b.reg.fields.find("u")->halo_shape == HaloShape::full);
        const std::vector<std::string> names = {"f", "rho", "u"};
        const MessageLayout face = message_layout(b.reg, b.cfg, names, Offset{1, 0, 0});
        CHECK(find_section(face, "f")->entries == 15);
        CHECK(find_section(face, "rho")->entries == 5);
        CHECK(find_section(face, "u")->entries == 10);
        check_layout_rules(face, names);
        CHECK(find_section(message_layout(b.reg, b.cfg, names, Offset{0, 1, 0}), "f")->entries == 21);
        const MessageLayout corner = message_layout(b.reg, b.cfg, names, Offset{1, 1, 0});
        CHECK(find_section(corner, "f")->entries == 1);
        CHECK(find_section(corner, "rho")->entries == 1);
        CHECK(find_section(corner, "u")->entries == 2);
        CHECK(find_section(message_layout(b.reg, b.cfg, names, Offset{1, -1, 0}), "f")->entries == 1);
        CHECK(find_section(message_layout(b.reg, b.cfg, names, Offset{-1, 1, 0}), "f")->entries == 1);
        check_layout_rules(corner, names);
    }
}

#include "base/error.hpp"
#include "model/assembler/assembler.hpp"
#include "model/assembler/emitter.hpp"
#include "model/assembler/plan.hpp"

namespace {

FieldSpec wide_field(std::uint32_t w) {
    FieldSpec f{"wide", Elem::f32, FieldKind::scalar, 1, 1, "test"};
    f.halo = HaloMode::read;
    f.halo_width = w;
    return f;
}

bool throws_kind(const std::function<void()>& fn, turbolbm::ErrorKind kind, const std::string& needle1, const std::string& needle2) {
    try {
        fn();
    } catch (const turbolbm::Error& e) {
        const std::string m = e.what();
        return e.kind() == kind && m.find(needle1) != std::string::npos && m.find(needle2) != std::string::npos;
    }
    return false;
}

}

TEST_CASE("read width above the block halo: message_layout refuses") {
    Built b("d3q19", Elem::f32, {6, 5, 4}, {true, true, true});
    b.reg.fields.add(wide_field(2));
    const std::vector<std::string> names = {"wide"};
    CHECK(throws_kind([&] { (void)message_layout(b.reg, b.cfg, names, Offset{1, 0, 0}); }, turbolbm::ErrorKind::InvalidArgument, "DEV-15", "wide"));
}

TEST_CASE("read width above the block halo: emit_exchange_kernels refuses") {
    Built b("d3q19", Elem::f32, {6, 5, 4}, {true, true, true});
    b.reg.fields.add(wide_field(2));
    const ActiveSet active;
    const ProgramPlan plan{b.cfg, active, b.reg, {}, {}};
    Emitter e;
    std::vector<KernelInfo> infos;
    CHECK(throws_kind([&] { emit_exchange_kernels(e, plan, infos); }, turbolbm::ErrorKind::InvalidArgument, "DEV-15", "wide"));
}

TEST_CASE("read width above the owned extent of a split axis: refuses") {
    ModelConfig cfg = config("d3q19", Elem::f32, {2, 5, 4}, {true, false, false});
    cfg.block.halo = 2;
    ModuleRegistry modules = load();
    ModelRegistry reg = build_registry(resolve(modules, cfg), cfg);
    reg.fields.add(wide_field(2));
    const std::vector<std::string> names = {"wide"};
    CHECK_NOTHROW((void)message_layout(reg, cfg, names, Offset{1, 0, 0}));
    cfg.block.owned = {1, 5, 4};
    CHECK(throws_kind([&] { (void)message_layout(reg, cfg, names, Offset{1, 0, 0}); }, turbolbm::ErrorKind::InvalidArgument, "DEV-15", "wide"));
}

TEST_CASE("two_array set on a split block: both functions refuse, an unsplit block does not") {
    Built b("d3q19", Elem::f32, {6, 5, 4}, {true, true, true});
    ModelConfig cfg = b.cfg;
    cfg.streaming["f"] = "streaming.two_array";
    ModelRegistry reg = build_registry(resolve(b.modules, cfg), cfg);
    const std::vector<std::string> names = {"f"};
    CHECK(throws_kind([&] { (void)message_layout(reg, cfg, names, Offset{1, 0, 0}); }, turbolbm::ErrorKind::Configuration, "DEV-5", "f"));
    const ActiveSet active;
    SetPlan sp;
    sp.generator = "streaming.two_array";
    const ProgramPlan plan{cfg, active, reg, {{"f", sp}}, {}};
    Emitter e;
    std::vector<KernelInfo> infos;
    CHECK(throws_kind([&] { emit_exchange_kernels(e, plan, infos); }, turbolbm::ErrorKind::Configuration, "DEV-5", "f"));
    ModelConfig one = cfg;
    one.block.split = {false, false, false};
    ModelRegistry reg1 = build_registry(resolve(b.modules, one), one);
    const ProgramPlan plan1{one, active, reg1, {{"f", sp}}, {}};
    CHECK_NOTHROW(emit_exchange_kernels(e, plan1, infos));
    CHECK(infos.empty());
    CHECK_NOTHROW((void)message_layout(reg1, one, names, Offset{1, 0, 0}));
}
