#include <doctest/doctest.h>

#include <algorithm>
#include <regex>

#include "m312_rig.hpp"

using namespace m312;

namespace {

constexpr std::array<std::uint32_t, 3> kCav{8, 8, 8};
constexpr double kLid = 0.05, kLid2 = 0.08;

void declare_cavity(ol::Simulation& sim) {
    for (const char* f : {"x-", "x+", "y-", "y+", "z-"}) sim.boundary(f, fc_wall());
    sim.boundary("z+", fc_vel("MovingWall", {kLid, 0.0, 0.0}));
}

ol::FieldArray edited_lid(const ol::FieldArray& base, std::uint32_t i_below) {
    ol::FieldArray e = base;
    for (std::uint32_t j = 1; j <= 6; ++j)
        for (std::uint32_t i = 1; i <= 6 && i < i_below; ++i) {
            const float v = static_cast<float>(kLid2);
            std::memcpy(&e.bytes[lin(kCav, i, j, 7) * sizeof(float)], &v, sizeof v);
        }
    return e;
}

}

TEST_CASE("edit on blocks") {
    out_dir("arch25_edit_on_blocks");
    const auto run_edit = [&](const Part& p, int edit_at, std::uint32_t i_below) {
        ol::Simulation sim(opts_b(kCav, p, "D3Q19", 0.1));
        declare_cavity(sim);
        sim.finalize();
        if (edit_at == 0) {
            const ol::FieldArray base = sim.field_host("u");
            sim.field_upload("u", base, edited_lid(base, i_below));
            sim.run(15);
        } else if (edit_at == 5) {
            sim.run(5);
            const ol::FieldArray base = sim.field_host("u");
            REQUIRE(base.valid_time.has_value());
            CHECK(*base.valid_time == 5);
            if (i_below > 0) sim.field_upload("u", base, edited_lid(base, i_below));
            sim.run(10);
        } else {
            sim.run(15);
        }
        CHECK(sim.time() == 15);
        return snapshot(sim);
    };
    const Fields ref5 = run_edit({1, 1, 1}, 5, 7);
    const Fields ref0 = run_edit({1, 1, 1}, 0, 7);
    const Fields none = run_edit({1, 1, 1}, 5, 0);
    const Fields half = run_edit({1, 1, 1}, 5, 4);
    CHECK(compare_fields(ref5, none, "no edit", false) > 0);
    CHECK(compare_fields(ref5, half, "half edit", false) > 0);
    CHECK(compare_fields(ref5, ref0, "edit at 0", false) > 0);
    for (const Part& p : std::vector<Part>{{2, 1, 1}, {2, 2, 1}, {2, 2, 2}}) {
        INFO("blocks " << label(p));
        compare_fields(ref5, run_edit(p, 5, 7), "edit at 5, blocks " + label(p));
        compare_fields(ref0, run_edit(p, 0, 7), "edit at 0, blocks " + label(p));
        CHECK(compare_fields(ref5, run_edit(p, 5, 4), "half edit", false) > 0);
    }

    for (const Part& p : std::vector<Part>{{2, 1, 1}, {2, 2, 1}, {2, 2, 2}}) {
        INFO("blocks " << label(p));
        ol::Simulation sim(opts_b(kCav, p, "D3Q19", 0.1));
        declare_cavity(sim);
        sim.run(5);
        const ol::FieldArray base = sim.field_host("u");
        ol::FieldArray bad = base;
        float v;
        const std::size_t at = lin(kCav, 5, 5, 5) * sizeof(float);
        std::memcpy(&v, &bad.bytes[at], sizeof v);
        v += 0.001f;
        std::memcpy(&bad.bytes[at], &v, sizeof v);
        const Thrown t = catch_error([&] { sim.field_upload("u", base, bad); });
        CHECK(t.thrown);
        CHECK(t.kind == turbolbm::ErrorKind::InvalidArgument);
        CHECK_MESSAGE(has(t.message, "ARCH-25"), t.message);
        CHECK_MESSAGE(has(t.message, "(5, 5, 5)"), t.message);
        const ol::FieldArray after = sim.field_host("u");
        CHECK(same_bytes(after.bytes, base.bytes));
        CHECK(after.valid_time == base.valid_time);
    }
    {
        ol::Simulation sim(opts_b(kCav, {2, 1, 1}, "D3Q19", 0.1));
        declare_cavity(sim);
        sim.run(5);
        const ol::FieldArray b5 = sim.field_host("u");
        sim.run(1);
        const Thrown t = catch_error([&] { sim.field_upload("u", b5, b5); });
        CHECK(t.thrown);
        CHECK(t.kind == turbolbm::ErrorKind::InvalidArgument);
    }
}

TEST_CASE("refusals on blocks") {
    out_dir("arch25_refusals_on_blocks");
    for (const Part& p : std::vector<Part>{{1, 1, 1}, {2, 1, 1}, {2, 2, 2}}) {
        INFO("blocks " << label(p));
        ol::Simulation sim(opts_b(kCav, p, "D3Q19", 0.1));
        declare_cavity(sim);
        sim.finalize();
        {
            const Thrown t = catch_error([&] { (void)sim.field_host("f"); });
            CHECK(t.thrown);
            CHECK(t.kind == turbolbm::ErrorKind::InvalidArgument);
            CHECK_MESSAGE(has(t.message, "ARCH-25"), t.message);
        }
        {
            const Thrown t = catch_error([&] { (void)sim.field_host("no_such_field"); });
            CHECK(t.thrown);
            CHECK(t.kind == turbolbm::ErrorKind::InvalidArgument);
        }
        {
            const ol::FieldArray ct = sim.field_host("celltype");
            ol::FieldArray edited = ct;
            edited.bytes[lin(kCav, 5, 5, 5) * (ct.bytes.size() / cells_of(kCav))] = std::byte{1};
            const Thrown t = catch_error([&] { sim.field_upload("celltype", ct, edited); });
            CHECK(t.thrown);
            CHECK(t.kind == turbolbm::ErrorKind::InvalidArgument);
            CHECK_MESSAGE(has(t.message, "IO-6"), t.message);
            CHECK(same_bytes(sim.field_host("celltype").bytes, ct.bytes));
        }
    }
}

TEST_CASE("partitions that do not exist") {
    out_dir("dev1_partitions_that_do_not_exist");
    const std::regex id("[A-Z]+-[0-9]+");
    struct Bad { std::array<std::uint32_t, 3> shape; Part blocks; const char* why; };
    const std::vector<Bad> bad = {
        {{4, 4, 4}, {5, 1, 1}, "5 blocks for 4 cells"},
        {{12, 12, 1}, {1, 1, 2}, "a cut along z of a two-dimensional grid"},
        {{8, 8, 8}, {0, 1, 1}, "zero blocks"},
    };
    for (const Bad& b : bad) {
        const Thrown t = catch_error([&] {
            ol::Simulation sim(opts_b(b.shape, b.blocks, b.shape[2] == 1 ? "D2Q9" : "D3Q19", 0.1));
            sim.finalize();
        });
        CHECK_MESSAGE(t.thrown, b.why << " was accepted");
        CHECK_MESSAGE(std::regex_search(t.message, id), b.why << ": the message names no requirement: " << t.message);
        if (std::string(b.why) == "zero blocks") CHECK_MESSAGE(has(t.message, "DEV-1"), t.message);
    }
    for (const Part& p : std::vector<Part>{{2, 1, 1}, {1, 2, 1}, {2, 2, 2}}) {
        ol::Simulation sim(opts_b({8, 8, 8}, p, "D3Q19", 0.1));
        CHECK_NOTHROW(sim.finalize());
    }
}

TEST_CASE("describe on blocks") {
    out_dir("dev7_describe_on_blocks");
    ol::Simulation single(opts_b(kCase1, {1, 1, 1}, "D3Q19", kCase1Nu));
    (void)declare_case1(single);
    const std::vector<std::string> single_lines = lines_of(single.describe());
    std::vector<std::string> faces;
    for (const std::string& l : single_lines)
        if (has(l, "corner ") || has(l, "edge ")) faces.push_back(l);
    REQUIRE(faces.size() >= 8);

    struct Want { Part blocks; std::string blocks_line; std::vector<std::pair<std::string, std::string>> block_lines; };
    const std::vector<Want> wants = {
        {{2, 2, 1}, "blocks: 4 (2 x 2 x 1), periodic x false y false z false",
         {{"block 0: origin (0, 0, 0), owned (8, 6, 10),", ", halo 1, device 0, neighbours 14:1 16:2 17:3"},
          {"block 1: origin (8, 0, 0), owned (8, 6, 10),", ", halo 1, device 0, neighbours 12:0 15:2 16:3"},
          {"block 2: origin (0, 6, 0), owned (8, 6, 10),", ", halo 1, device 0, neighbours 10:0 11:1 14:3"},
          {"block 3: origin (8, 6, 0), owned (8, 6, 10),", ", halo 1, device 0, neighbours 9:0 10:1 12:2"}}},
        {{3, 1, 1}, "blocks: 3 (3 x 1 x 1), periodic x false y false z false",
         {{"block 0: origin (0, 0, 0), owned (6, 12, 10),", ", halo 1, device 0, neighbours 14:1"},
          {"block 1: origin (6, 0, 0), owned (5, 12, 10),", ", halo 1, device 0, neighbours 12:0 14:2"},
          {"block 2: origin (11, 0, 0), owned (5, 12, 10),", ", halo 1, device 0, neighbours 12:1"}}},
    };
    for (const Want& w : wants) {
        INFO("blocks " << label(w.blocks));
        ol::Simulation g(opts_b(kCase1, w.blocks, "D3Q19", kCase1Nu));
        (void)declare_case1(g);
        const std::string text = g.describe();
        const std::vector<std::string> ls = lines_of(text);
        CHECK_MESSAGE(std::count(ls.begin(), ls.end(), w.blocks_line) == 1, "no line '" << w.blocks_line << "' in:\n" << text);
        for (const auto& [head, tail] : w.block_lines) {
            const auto it = std::find_if(ls.begin(), ls.end(), [&](const std::string& l) { return starts_with(l, head); });
            REQUIRE_MESSAGE(it != ls.end(), "no line starting '" << head << "' in:\n" << text);
            CHECK_MESSAGE(ends_with(*it, tail), *it << " does not end with '" << tail << "'");
        }
        CHECK_MESSAGE(std::count(ls.begin(), ls.end(), "transport: T2 same context") == 1, text);
        CHECK(std::any_of(ls.begin(), ls.end(), [](const std::string& l) { return starts_with(l, "exchange points per step: lean "); }));
        CHECK(std::any_of(ls.begin(), ls.end(), [](const std::string& l) { return starts_with(l, "exchange points per step: writing "); }));
        for (const std::string& f : faces) CHECK_MESSAGE(std::count(ls.begin(), ls.end(), f) == 1, "the face line '" << f << "' of the single block is missing");
        CHECK(g.describe() == text);
    }
}
