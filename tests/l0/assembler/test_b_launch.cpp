#include <doctest/doctest.h>

#include <algorithm>
#include <cctype>

#include "fixture_b.hpp"

using namespace turbolbm_test_b;

namespace {

BlockGeometry block(std::array<std::uint32_t, 3> owned, std::array<bool, 3> split, std::uint32_t halo) {
    BlockGeometry b;
    b.owned = owned;
    b.split = split;
    b.halo = halo;
    return b;
}

std::vector<std::string> cell_lines(const BlockGeometry& b, LaunchShape s) {
    const auto idx = make_index_emitter(b, s);
    Emitter e;
    e.section("framework", "kernel_head");
    idx->emit_cell(e);
    std::vector<std::string> v;
    for (const std::string& l : split_lines(e.text())) v.push_back(trim(l));
    return v;
}

bool has_line(const std::vector<std::string>& v, const std::string& line) {
    return std::find(v.begin(), v.end(), line) != v.end();
}

std::size_t check_divisions(const std::string& text) {
    const std::string t = strip_comments(text);
    std::size_t n = 0;
    for (std::size_t i = 0; i < t.size(); ++i) {
        if (t[i] != '/' && t[i] != '%') continue;
        ++n;
        std::size_t j = i + 1;
        while (j < t.size() && (t[j] == ' ' || t[j] == '\t')) ++j;
        INFO("operator at " << i << " of: " << t.substr(i > 20 ? i - 20 : 0, 50));
        CHECK((j < t.size() && std::isdigit(static_cast<unsigned char>(t[j])) != 0));
    }
    return n;
}

struct Case {
    const char* name;
    BlockGeometry geom;
};

}

TEST_CASE("index width: 2^32 padded cells give 64-bit index text") {
    const BlockGeometry big = block({65536, 65536, 1}, {false, false, false}, 0);
    REQUIRE(big.index64());
    const auto lin = cell_lines(big, LaunchShape::linear);
    CHECK(has_line(lin, "const index_t id = (index_t)get_global_id(0);"));
    CHECK(has_line(lin, "if (id >= 4294967296ul) return;"));
    std::string all;
    for (const auto& l : lin) all += l + "\n";
    CHECK(contains(all, "65536ul"));
    CHECK(count_of(all, "65536ul") >= 3u);

    const auto grid = cell_lines(big, LaunchShape::grid3d);
    std::string g;
    for (const auto& l : grid) g += l + "\n";
    CHECK(contains(g, "if (ox >= 65536u) return;"));
    CHECK(contains(g, "65536ul"));
}

TEST_CASE("index width: just below 2^32 cells stays 32-bit") {
    const BlockGeometry b = block({65535, 65536, 1}, {false, false, false}, 0);
    REQUIRE_FALSE(b.index64());
    for (const LaunchShape s : {LaunchShape::linear, LaunchShape::grid3d}) {
        std::string all;
        for (const auto& l : cell_lines(b, s)) all += l + "\n";
        if (s == LaunchShape::linear) CHECK(contains(all, "4294901760u"));
        CHECK_FALSE(contains(all, "ul"));
    }
    const auto idx = make_index_emitter(b, LaunchShape::linear);
    CHECK(idx->literal(7) == "7u");
    CHECK(make_index_emitter(block({65536, 65536, 1}, {false, false, false}, 0), LaunchShape::linear)->literal(7) == "7ul");
}

TEST_CASE("index text: linear shape, x split, halo 1") {
    const BlockGeometry b = block({6, 5, 4}, {true, false, false}, 1);
    const auto v = cell_lines(b, LaunchShape::linear);
    CHECK(has_line(v, "const index_t id = (index_t)get_global_id(0);"));
    CHECK(has_line(v, "if (id >= 120u) return;"));
    CHECK(has_line(v, "const uint4 xyz = (uint4)((uint)(id % 6u) + 1u, (uint)((id / 6u) % 5u), (uint)(id / 30u), 0u);"));
    CHECK(has_line(v, "const index_t n = (index_t)xyz.x + 8u * ((index_t)xyz.y + 5u * (index_t)xyz.z);"));

    const auto idx = make_index_emitter(b, LaunchShape::linear);
    CHECK(idx->neighbour(0, 0, 0) == "n");
    CHECK(idx->neighbour(1, 0, 0) == "(n + 1u)");
    CHECK(idx->neighbour(-1, 0, 0) == "(n - 1u)");
    CHECK(idx->neighbour(0, -1, 0) == "(n - ((xyz.y == 0u) ? 0u - 32u : 8u))");
    CHECK(idx->neighbour(0, 1, 0) == "(n + ((xyz.y == 4u) ? 0u - 32u : 8u))");
    CHECK(idx->neighbour(0, 0, 1) == "(n + ((xyz.z == 3u) ? 0u - 120u : 40u))");
    CHECK(idx->neighbour(0, 0, -1) == "(n - ((xyz.z == 0u) ? 0u - 120u : 40u))");
    CHECK(idx->neighbour(1, 1, 0) == "(n + 1u + ((xyz.y == 4u) ? 0u - 32u : 8u))");
    CHECK(idx->neighbour(-1, 0, 1) == "(n - 1u + ((xyz.z == 3u) ? 0u - 120u : 40u))");
    CHECK(idx->literal(41) == "41u");
}

TEST_CASE("index text: grid3d shape") {
    const BlockGeometry b = block({6, 5, 4}, {true, false, false}, 1);
    const auto v = cell_lines(b, LaunchShape::grid3d);
    CHECK(has_line(v, "const uint ox = (uint)get_global_id(0);"));
    CHECK(has_line(v, "if (ox >= 6u) return;"));
    CHECK(has_line(v, "const uint4 xyz = (uint4)(ox + 1u, (uint)get_global_id(1), (uint)get_global_id(2), 0u);"));
    CHECK(has_line(v, "const index_t n = (index_t)xyz.x + 8u * ((index_t)xyz.y + 5u * (index_t)xyz.z);"));
    const auto idx = make_index_emitter(b, LaunchShape::grid3d);
    CHECK(idx->neighbour(0, -1, 0) == "(n - ((xyz.y == 0u) ? 0u - 32u : 8u))");
}

TEST_CASE("index text: unsplit x axis wraps by arithmetic, padding on two axes") {
    const BlockGeometry h0 = block({6, 5, 4}, {false, false, false}, 0);
    const auto idx = make_index_emitter(h0, LaunchShape::linear);
    CHECK(idx->neighbour(1, 0, 0) == "(n + ((xyz.x == 5u) ? 0u - 5u : 1u))");
    CHECK(idx->neighbour(-1, 0, 0) == "(n - ((xyz.x == 0u) ? 0u - 5u : 1u))");
    const auto v = cell_lines(h0, LaunchShape::linear);
    CHECK(has_line(v, "const uint4 xyz = (uint4)((uint)(id % 6u), (uint)((id / 6u) % 5u), (uint)(id / 30u), 0u);"));
    CHECK(has_line(v, "const index_t n = (index_t)xyz.x + 6u * ((index_t)xyz.y + 5u * (index_t)xyz.z);"));

    const BlockGeometry xy = block({6, 5, 4}, {true, true, false}, 2);
    const auto w = cell_lines(xy, LaunchShape::linear);
    CHECK(has_line(w, "const uint4 xyz = (uint4)((uint)(id % 6u) + 2u, (uint)((id / 6u) % 5u) + 2u, (uint)(id / 30u), 0u);"));
    CHECK(has_line(w, "const index_t n = (index_t)xyz.x + 10u * ((index_t)xyz.y + 9u * (index_t)xyz.z);"));
    const auto idx2 = make_index_emitter(xy, LaunchShape::linear);
    CHECK(idx2->neighbour(1, -1, 0) == "(n + 1u - 10u)");
    CHECK(idx2->neighbour(0, 0, 1) == "(n + ((xyz.z == 3u) ? 0u - 270u : 90u))");
}

TEST_CASE("launch_for: round up the x extent to the work-group size") {
    KernelInfo k;
    k.domain = {13, 7, 5};
    k.shape = LaunchShape::linear;
    const auto a = launch_for(k, 32);
    CHECK(a.dims == 1u);
    CHECK(a.global[0] == 480u);
    CHECK(a.local[0] == 32u);
    k.shape = LaunchShape::grid3d;
    const auto b = launch_for(k, 8);
    CHECK(b.dims == 3u);
    CHECK((b.global == std::array<std::uint64_t, 3>{16, 7, 5}));
    CHECK((b.local == std::array<std::uint32_t, 3>{8, 1, 1}));
    const auto c = launch_for(k, 32);
    CHECK((c.global == std::array<std::uint64_t, 3>{32, 7, 5}));
    k.domain = {64, 2, 1};
    const auto d = launch_for(k, 32);
    CHECK(d.global[0] == 64u);
    k.shape = LaunchShape::linear;
    CHECK(launch_for(k, 32).global[0] == 128u);
}

TEST_CASE("no runtime division: every divisor of the kernel head is a literal") {
    const std::vector<Case> cases{
        {"h0", block({6, 5, 4}, {false, false, false}, 0)},
        {"x_h1", block({6, 5, 4}, {true, false, false}, 1)},
        {"xy_h2", block({6, 5, 4}, {true, true, false}, 2)},
        {"2d", block({8, 8, 1}, {false, false, false}, 0)},
    };
    for (const Case& c : cases) {
        for (const LaunchShape s : {LaunchShape::linear, LaunchShape::grid3d}) {
            INFO(c.name << (s == LaunchShape::linear ? " linear" : " grid3d"));
            World w;
            w.cfg.block = c.geom;
            w.cfg.shape = s;
            const auto ps = run_real(w);
            CHECK_FALSE(contains(ps.text, "get_global_size"));
            CHECK_FALSE(contains(ps.text, "get_num_groups"));
            CHECK_FALSE(contains(ps.text, "get_local_size"));
            std::size_t operators = 0, head_lines = 0;
            for (const auto& k : ps.kernels) {
                for (const KernelLine& l : kernel_lines(ps, k.name)) {
                    if (!l.mapped || l.origin.file != "gen:kernel_head") continue;
                    ++head_lines;
                    operators += check_divisions(l.text);
                }
            }
            CHECK(head_lines > 0u);
            if (s == LaunchShape::linear) CHECK(operators >= 2u * 3u);
            else CHECK(operators == 0u);
        }
    }
}

TEST_CASE("the guard returns before any read: the bound is the owned extent") {
    World w;
    const auto ps = run_real(w);
    const std::string k = kernel_text(ps.text, "fused_main_lean");
    CHECK(contains(k, "if (id >= 192u) return;"));
    CHECK(pos_of(k, "if (id >= 192u) return;") < pos_of(k, "f_load_in("));
    World g;
    g.cfg.shape = LaunchShape::grid3d;
    const std::string kg = kernel_text(run_real(g).text, "fused_main_lean");
    CHECK(contains(kg, "if (ox >= 8u) return;"));
    CHECK(pos_of(kg, "if (ox >= 8u) return;") < pos_of(kg, "f_load_in("));
}

TEST_CASE("index text agrees with the host index of the block") {
    for (const BlockGeometry& b : {block({6, 5, 4}, {true, false, false}, 1), block({6, 5, 4}, {true, true, false}, 2),
                                   block({7, 3, 2}, {false, false, false}, 0)}) {
        const auto v = cell_lines(b, LaunchShape::linear);
        const auto p = b.padded();
        const auto o = b.owned;
        const auto pad = b.pad();
        CHECK(has_line(v, "if (id >= " + std::to_string(o[0] * o[1] * o[2]) + "u) return;"));
        std::string nline = "const index_t n = (index_t)xyz.x + " + std::to_string(p[0]) + "u * ((index_t)xyz.y + " +
                            std::to_string(p[1]) + "u * (index_t)xyz.z);";
        CHECK(has_line(v, nline));
        for (int a = 0; a < 3; ++a) CHECK(pad[a] == (b.split[a] ? b.halo : 0u));
    }
}

TEST_CASE("neighbour across a split axis without a halo is refused") {
    const auto idx = make_index_emitter(block({6, 5, 4}, {true, false, false}, 0), LaunchShape::linear);
    CHECK_THROWS_AS(idx->neighbour(1, 0, 0), turbolbm::Error);
    CHECK_THROWS_AS(idx->neighbour(-1, 1, 0), turbolbm::Error);
    CHECK_NOTHROW(idx->neighbour(0, 1, 0));
    CHECK(idx->neighbour(0, 0, 0) == "n");
}

TEST_CASE("guard compares the global id before the cast to index_t") {
    for (const BlockGeometry& b : {block({6, 5, 4}, {false, false, false}, 0), block({65536, 65536, 1}, {false, false, false}, 0)}) {
        const auto v = cell_lines(b, LaunchShape::linear);
        const std::string n = std::to_string(static_cast<std::uint64_t>(b.owned[0]) * b.owned[1] * b.owned[2]) + (b.index64() ? "ul" : "u");
        const std::string pre = "if (get_global_id(0) >= " + n + ") return;";
        std::size_t pre_at = v.size(), cast_at = v.size();
        for (std::size_t i = 0; i < v.size(); ++i) {
            if (v[i] == pre) pre_at = i;
            if (v[i] == "const index_t id = (index_t)get_global_id(0);") cast_at = i;
        }
        CHECK(pre_at < cast_at);
        CHECK(cast_at < v.size());
    }
}
