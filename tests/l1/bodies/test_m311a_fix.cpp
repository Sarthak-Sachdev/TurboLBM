#include <doctest/doctest.h>

#include <algorithm>
#include <random>
#include <string>

#include "bodies/bodies_world_rig.hpp"

namespace {

using namespace turbolbm_m311a;

std::vector<float> floats_of(sm::Driver& d, const char* field) { return turbolbm_m09b::floats_of(d.read_field(field)); }

template <class F>
bool refused_io6(F&& f, std::string* what = nullptr) {
    try {
        f();
    } catch (const turbolbm::Error& e) {
        if (what != nullptr) *what = e.what();
        return e.kind() == turbolbm::ErrorKind::InvalidArgument && std::string(e.what()).find("IO-6") != std::string::npos;
    }
    if (what != nullptr) *what = "no exception";
    return false;
}

World lid_world() {
    World w("d2q9", {24, 20, 1});
    for (std::uint32_t x = 0; x < 24; ++x) {
        w.kind[w.at(x, 0)] = kWall;
        w.kind[w.at(x, 19)] = kMoving;
        w.id[w.at(x, 19)] = 3;
    }
    for (std::uint32_t y = 3; y <= 16; ++y) w.kind[w.at(23, y)] = kPressure;
    w.ball(1, 8, 10, 0, 3);
    w.ball(2, 15, 10, 0, 3);
    REQUIRE((w.kind[w.at(11, 10)] == kMoving && w.id[w.at(11, 10)] == 1 && w.kind[w.at(12, 10)] == kMoving && w.id[w.at(12, 10)] == 2));
    return w;
}
md::ModelConfig lid_config(const World& w, const char* streaming = "streaming.inplace") {
    md::ModelConfig cfg = world_config(w, streaming, true, true);
    set_vec3(cfg, "body1_U", {-0.02, 0.0, 0.0});
    set_vec3(cfg, "body2_U", {0.01, 0.005, 0.0});
    set_vec3(cfg, "body3_U", {0.03, 0.0, 0.0});
    return cfg;
}
const F3 kLidU[4] = {{0, 0, 0}, {-0.02f, 0.0f, 0.0f}, {0.01f, 0.005f, 0.0f}, {0.03f, 0.0f, 0.0f}};

}

static void lists_case(bool ids) {
    World w("d2q9", {28, 20, 1});
    for (std::uint32_t y = 0; y < 20; ++y) w.kind[w.at(27, y)] = kPressure;
    w.ball(1, 23, 10, 0, 3);
    md::ModelConfig ca = world_config(w, "streaming.inplace", true, ids), cb = world_config(w, "streaming.two_array", true, ids);
    set_vec3(ca, "body1_U", {-0.02, 0.0, 0.0});
    set_vec3(cb, "body1_U", {-0.02, 0.0, 0.0});
    m24::Single ia(ca), ib(cb);
    const Codes4 codes = codes4_of(ia.built.registry);
    load_world(ia.drv, w, codes, ids);
    load_world(ib.drv, w, codes, ids);
    ia.drv.setup();
    ib.drv.setup();
    ia.drv.run(12, "lean");
    ib.drv.run(12, "lean");

    const std::vector<std::uint64_t> before_list = outlet_of(w);
    const std::vector<float> before = floats_of(ia.drv, "outlet_u_prev");
    REQUIRE(before.size() == 3 * before_list.size());
    std::size_t nonzero = 0;
    for (const float v : before) nonzero += v != 0.0f ? 1u : 0u;
    REQUIRE(nonzero > 10);

    World w2 = w;
    w2.retarget(1, 22, 10, 0, 3);
    const Conversion cv = convert_world(w, w2, codes);
    REQUIRE(cv.unc.size() >= 3);
    move_single(ia.drv, cv);
    move_single(ib.drv, cv);

    const std::vector<std::uint64_t> after_list = outlet_of(w2);
    const std::vector<float> after = floats_of(ia.drv, "outlet_u_prev");
    REQUIRE(after.size() == 3 * after_list.size());
    std::size_t kept = 0, added = 0, bad_kept = 0, bad_new = 0;
    const F3 ua{-0.02f, 0.0f, 0.0f};
    for (std::size_t e = 0; e < after_list.size(); ++e) {
        const auto at = std::lower_bound(before_list.begin(), before_list.end(), after_list[e]);
        const bool was = at != before_list.end() && *at == after_list[e];
        for (std::size_t c = 0; c < 3; ++c) {
            const float got = after[c * after_list.size() + e];
            const float want = was ? before[c * before_list.size() + static_cast<std::size_t>(at - before_list.begin())] : ua[c];
            const bool same = std::memcmp(&got, &want, sizeof(float)) == 0;
            if (was) bad_kept += same ? 0u : 1u;
            else bad_new += same ? 0u : 1u;
        }
        (was ? kept : added) += 1;
    }
    INFO(kept << " kept entries, " << added << " new entries");
    CHECK(kept >= 20);
    CHECK(added >= 1);
    CHECK(bad_kept == 0);
    CHECK(bad_new == 0);

    if (ids) {
    const List bi = body_id_of(w2);
    CHECK(user_cells(ia.drv, "body_id") == bi.cells);
    CHECK(u32s_of(ia.drv.read_field("body_id")) == bi.ids);
    }
    const List bc = body_cells_of(w2);
    CHECK(user_cells(ia.drv, "body_cells") == bc.cells);
    CHECK(u32s_of(ia.drv.read_field("body_cells")) == bc.ids);

    for (int s = 1; s <= 5; ++s) {
        ia.drv.run(1, "lean");
        ib.drv.run(1, "lean");
        INFO("step " << s << " after the move");
        CHECK(m24::count_diff(ia.drv.incoming("f"), ib.drv.incoming("f")) == 0);
        CHECK(m24::count_diff(floats_of(ia.drv, "outlet_u_prev"), floats_of(ib.drv, "outlet_u_prev")) == 0);
    }
}

TEST_CASE("lists: a move keeps the stored outlet velocity of kept entries, starts new ones at u_a, rebuilds body_id; five more steps equal the two-array reference") {
    SUBCASE("outlet_u_prev and body_cells (no observe.body_ids)") { lists_case(false); }
    SUBCASE("with observe.body_ids") { lists_case(true); }
}

TEST_CASE("seam: the wall velocity of a rotating disc on a periodic face uses the minimum image; a translation across the seam equals the two-array reference") {
    SUBCASE("rotation, disc centred on x = 0, moved by one cell across the seam") {
        World w("d2q9", {24, 20, 1});
        w.ball(1, 0, 10, 0, 4);
        md::ModelConfig cfg = world_config(w, "streaming.inplace", false, false);
        set_vec3(cfg, "body1_Omega", {0.0, 0.0, 0.01});
        set_vec3(cfg, "body1_R", {0.0, 10.0, 0.0});
        m24::Single s(cfg);
        const Codes4 codes = codes4_of(s.built.registry);
        load_world(s.drv, w, codes, false);
        s.drv.setup();
        const F3 U{0, 0, 0}, Om{0.0f, 0.0f, 0.01f};
        const auto check = [&](const World& world, const F3& R, const char* when) {
            const List l = body_cells_of(world);
            const std::vector<float> u = floats_of(s.drv, "u");
            const std::size_t N = world.c.cells();
            std::size_t bad = 0, wrong_sign = 0;
            for (const std::uint64_t n : l.cells) {
                const std::array<std::int64_t, 3> p = coords_of(world.c, n);
                const std::array<float, 3> want = wall_velocity_periodic(U, Om, R, p[0], p[1], 24, 20);
                for (std::size_t a = 0; a < 2; ++a) {
                    const float got = u[a * N + n];
                    bad += std::memcmp(&got, &want[a], sizeof(float)) != 0 ? 1u : 0u;
                }
                wrong_sign += std::fabs(u[N + n] - want[1]) > 0.1f ? 1u : 0u;
            }
            INFO(when << ": " << l.cells.size() << " listed cells");
            CHECK(bad == 0);
            CHECK(wrong_sign == 0);
        };
        s.drv.run(3, "lean");
        check(w, {0.0f, 10.0f, 0.0f}, "centre x = 0");
        World w2 = w;
        w2.retarget(1, -1, 10, 0, 4);
        move_single(s.drv, convert_world(w, w2, codes));
        s.drv.set_parameter("body1_R", std::vector<double>{-1.0, 10.0, 0.0});
        s.drv.run(3, "lean");
        check(w2, {-1.0f, 10.0f, 0.0f}, "centre x = -1");
    }
    SUBCASE("translation across the seam: in-place equals two-array bit for bit") {
        World w("d2q9", {24, 20, 1});
        w.ball(1, 1, 10, 0, 4);
        md::ModelConfig ca = world_config(w, "streaming.inplace", false, false), cb = world_config(w, "streaming.two_array", false, false);
        set_vec3(ca, "body1_U", {-0.02, 0.0, 0.0});
        set_vec3(cb, "body1_U", {-0.02, 0.0, 0.0});
        m24::Single a(ca), b(cb);
        const Codes4 codes = codes4_of(a.built.registry);
        load_world(a.drv, w, codes, false);
        load_world(b.drv, w, codes, false);
        a.drv.setup();
        b.drv.setup();
        World cur = w;
        for (int move = 0; move < 3; ++move) {
            a.drv.run(2, "lean");
            b.drv.run(2, "lean");
            World next = cur;
            next.retarget(1, 0.0 - move, 10, 0, 4);
            const Conversion cv = convert_world(cur, next, codes);
            move_single(a.drv, cv);
            move_single(b.drv, cv);
            cur = next;
            a.drv.run(2, "lean");
            b.drv.run(2, "lean");
            INFO("after move " << move);
            CHECK(m24::count_diff(a.drv.incoming("f"), b.drv.incoming("f")) == 0);
            CHECK(m24::count_diff(a.drv.outgoing("f"), b.drv.outgoing("f")) == 0);
        }
    }
}

TEST_CASE("two bodies and a lid: a move of body 1 next to body 2 leaves body 2 and the lid with their ids and velocities; listing a cell of body 2 is refused") {
    const World w = lid_world();
    m24::Single s(lid_config(w));
    const Codes4 codes = codes4_of(s.built.registry);
    load_world(s.drv, w, codes, true);
    s.drv.setup();
    s.drv.run(6, "lean");
    World w2 = w;
    w2.retarget(1, 7, 10, 0, 3);
    const Conversion cv = convert_world(w, w2, codes);
    REQUIRE(cv.unc.size() >= 3);
    REQUIRE(std::binary_search(cv.cells.begin(), cv.cells.end(), static_cast<std::uint64_t>(w.at(11, 10))));
    move_single(s.drv, cv);
    const List bc = body_cells_of(w2), bi = body_id_of(w2);
    CHECK(user_cells(s.drv, "body_cells") == bc.cells);
    CHECK(u32s_of(s.drv.read_field("body_cells")) == bc.ids);
    CHECK(user_cells(s.drv, "body_id") == bi.cells);
    CHECK(u32s_of(s.drv.read_field("body_id")) == bi.ids);
    std::size_t of2 = 0, of3 = 0;
    for (std::size_t e = 0; e < bc.cells.size(); ++e) {
        of2 += bc.ids[e] == 2 ? 1u : 0u;
        of3 += bc.ids[e] == 3 ? 1u : 0u;
    }
    CHECK(of2 >= 10);
    CHECK(of3 == 24);
    s.drv.run(1, "lean");
    const std::vector<float> u = floats_of(s.drv, "u");
    const std::size_t N = w.c.cells();
    std::size_t bad = 0;
    for (std::size_t e = 0; e < bc.cells.size(); ++e) {
        const std::array<std::int64_t, 3> p = coords_of(w.c, bc.cells[e]);
        const std::array<float, 3> want = wall_velocity_periodic(kLidU[bc.ids[e]], F3{0, 0, 0}, F3{0, 0, 0}, p[0], p[1], 24, 20);
        for (std::size_t a = 0; a < 2; ++a) bad += std::memcmp(&u[a * N + bc.cells[e]], &want[a], sizeof(float)) != 0 ? 1u : 0u;
    }
    CHECK(bad == 0);

    const sm::RawState before = s.drv.raw_state();
    const std::uint64_t cell = w.at(12, 10);
    const std::uint64_t cells[1] = {cell};
    const std::uint32_t words[1] = {codes.code[kFluid]};
    const float rho[1] = {1.0f};
    std::string what;
    CHECK(refused_io6([&] { s.drv.move_body(1, cells, words, rho); }, &what));
    INFO("message: " << what);
    CHECK(state_diff(before, s.drv.raw_state()) == 0);
}

TEST_CASE("refusals: an illegal conversion is refused with InvalidArgument naming its requirement code and nothing changes") {
    struct Bad {
        const char* name;
        std::uint32_t x, y;
        int word;
    };
    const Bad bad[] = {{"fluid to fluid", 4, 5, kFluid},       {"a pressure cell", 23, 8, kFluid},       {"a cell of body 2", 12, 10, kFluid},
                       {"a cell of the lid (body 3)", 5, 19, kFluid}, {"a stationary wall", 5, 0, kFluid}, {"moving wall to moving wall", 8, 10, kMoving},
                       {"another bit group changed (user = u1)", 4, 5, -1}};
    for (const Bad& b : bad) {
        SUBCASE(b.name) {
            const World w = lid_world();
            m24::Single s(lid_config(w));
            const Codes4 codes = codes4_of(s.built.registry);
            load_world(s.drv, w, codes, true);
            s.drv.setup();
            s.drv.run(3, "lean");
            const sm::RawState before = s.drv.raw_state();
            const std::uint64_t cells[1] = {w.at(b.x, b.y)};
            const std::uint32_t words[1] = {b.word >= 0 ? codes.code[static_cast<std::size_t>(b.word)] : (codes.code[kMoving] | codes.user_u1)};
            const float rho[1] = {1.0f};
            std::string what;
            CHECK(refused_io6([&] { s.drv.move_body(1, cells, words, rho); }, &what));
            INFO("message: " << what);
            CHECK(state_diff(before, s.drv.raw_state()) == 0);
        }
    }
}

TEST_CASE("refusals: a body id outside 1 to 3 in the body_cells payload is refused at setup") {
    for (const std::uint32_t bad_id : {0u, 4u, 9u}) {
        SUBCASE(("id " + std::to_string(bad_id)).c_str()) {
            const World w = lid_world();
            m24::Single s(lid_config(w));
            const Codes4 codes = codes4_of(s.built.registry);
            List bc = body_cells_of(w);
            bc.ids[bc.ids.size() / 2] = bad_id;
            s.drv.write_field("celltype", world_words(w, codes));
            std::string what;
            const bool ok = refused_io6(
                [&] {
                    s.drv.set_sparse_list("body_cells", bc.cells, bc.payload());
                    s.drv.setup();
                },
                &what);
            INFO("message: " << what);
            CHECK(ok);
        }
    }
}

TEST_CASE("refusals on a 2-block group: nothing changes in any block, the group still runs and equals the single block") {
    const World w = lid_world();
    const md::ModelConfig cfg = lid_config(w);
    m24::Single s(cfg);
    const Codes4 codes = codes4_of(s.built.registry);
    std::unique_ptr<sm::BlockGroup> g = make_world_group(w, cfg, {{{10}, {}, {}}});
    REQUIRE(g->size() == 2);
    load_world(s.drv, w, codes, true);
    load_world(*g, w, codes, true);
    s.drv.setup();
    g->setup();
    s.drv.run(3, "lean");
    g->run(3, "lean");
    CHECK(views_diff_quiet(s, *g) == 0);
    std::vector<sm::RawState> before;
    for (std::size_t b = 0; b < g->size(); ++b) before.push_back(g->driver(b).raw_state());
    const std::uint64_t cells[1] = {w.at(12, 10)};
    const std::uint32_t words[1] = {codes.code[kFluid]};
    const float rho[1] = {1.0f};
    std::string what;
    CHECK(refused_io6([&] { g->move_body(1, cells, words); }, &what));
    INFO("group message: " << what);
    CHECK(refused_io6([&] { s.drv.move_body(1, cells, words, rho); }));
    for (std::size_t b = 0; b < g->size(); ++b) CHECK(state_diff(before[b], g->driver(b).raw_state()) == 0);
    s.drv.run(5, "lean");
    g->run(5, "lean");
    CHECK(views_diff_quiet(s, *g) == 0);
}

TEST_CASE("mass balance of a move: the change of the total mass equals the sum of rho_a of the uncovered cells minus the densities of the covered cells") {
    World w("d2q9", {32, 24, 1});
    w.ball(1, 10, 12, 0, 4);
    md::ModelConfig cfg = world_config(w, "streaming.inplace", false, false);
    set_vec3(cfg, "body1_U", {0.05, 0.0, 0.0});
    m24::Single s(cfg);
    const Codes4 codes = codes4_of(s.built.registry);
    load_world(s.drv, w, codes, false);
    s.drv.setup();
    const std::size_t N = w.c.cells();
    std::size_t moves = 0, uncovered = 0;
    for (int move = 0; move < 8; ++move) {
        s.drv.run(4, "lean");
        World next = w;
        next.retarget(1, 10.0 + move + 1, 12, 0, 4);
        const Conversion cv = convert_world(w, next, codes);
        const std::vector<float> out = s.drv.outgoing("f");
        const double m0 = exact_mass(out, w, 9);
        std::vector<float> rho_host;
        const std::vector<std::uint64_t> need = density_cells(cv);
        for (const std::uint64_t n : need) rho_host.push_back(density_of(out, N, 9, n));
        const std::vector<float> rho_a = mean_densities(cv, need, rho_host);
        turbolbm::Fixed128 delta;
        for (std::size_t i = 0; i < cv.cells.size(); ++i) {
            const bool unc = next.kind[cv.cells[i]] == kFluid;
            const double v = unc ? static_cast<double>(rho_a[i]) : -static_cast<double>(density_of(out, N, 9, cv.cells[i]));
            delta.add(*turbolbm::to_fixed(v, 40));
        }
        s.drv.move_body(kBody, cv.cells, cv.words, rho_a);
        const double m1 = exact_mass(s.drv.outgoing("f"), next, 9);
        const double tol = 4e-6 * static_cast<double>(cv.unc.size()) + 1e-9;
        INFO("move " << move << ": " << cv.unc.size() << " uncovered, " << cv.covered << " covered; change " << (m1 - m0) << ", expected " << delta.to_double(40) << ", tolerance " << tol);
        CHECK(std::fabs((m1 - m0) - delta.to_double(40)) <= tol);
        uncovered += cv.unc.size();
        ++moves;
        w = next;
    }
    CHECK(moves == 8);
    CHECK(uncovered >= 16);
}

TEST_CASE("rho_a is formed in FP32 on a block group: the sequential f32 mean, bit for bit; an empty Q(c) gives 1 and is counted") {
    SUBCASE("FP32 mean over neighbours on both sides of a cut") {
        World w("d2q9", {16, 12, 1});
        w.kind[w.at(8, 6)] = kMoving;
        w.id[w.at(8, 6)] = 1;
        World w2 = w;
        w2.kind[w.at(8, 6)] = kFluid;
        w2.id[w.at(8, 6)] = 0;
        const md::ModelConfig cfg = world_config(w, "streaming.inplace", false, false);
        std::unique_ptr<m24::Single> s;
        std::vector<float> rho;
        Conversion cv;
        bool found = false;
        for (std::uint32_t seed = 1; seed <= 80 && !found; ++seed) {
            std::mt19937 g(seed);
            rho.assign(w.c.cells(), 1.0f);
            for (float& r : rho) r = 1.0f + 4e-3f * (static_cast<float>(g() >> 8) / 8388608.0f - 1.0f);
            s = std::make_unique<m24::Single>(cfg);
            const Codes4 codes = codes4_of(s->built.registry);
            load_world(s->drv, w, codes, false, &rho);
            s->drv.setup();
            cv = convert_world(w, w2, codes);
            REQUIRE(cv.unc.size() == 1);
            REQUIRE(cv.q[0].size() == 8);
            const std::vector<float> out = s->drv.outgoing("f");
            float s32 = 0.0f;
            double s64 = 0.0;
            for (const std::uint64_t n : cv.q[0]) {
                const float r = density_of(out, w.c.cells(), 9, n);
                s32 += r;
                s64 += static_cast<double>(r);
            }
            const float m32 = s32 / 8.0f, m64 = static_cast<float>(s64 / 8.0);
            found = std::memcmp(&m32, &m64, sizeof(float)) != 0;
        }
        REQUIRE(found);
        const Codes4 codes = codes4_of(s->built.registry);
        std::unique_ptr<sm::BlockGroup> g = make_world_group(w, cfg, {{{8}, {}, {}}});
        load_world(*g, w, codes, false, &rho);
        g->setup();
        const std::size_t N = w.c.cells();
        const std::vector<std::uint64_t> need = density_cells(cv);
        const std::vector<float> out0 = s->drv.outgoing("f");
        std::vector<float> rho_h;
        for (const std::uint64_t n : need) rho_h.push_back(density_of(out0, N, 9, n));
        const float ra = mean_densities(cv, need, rho_h)[cv.unc[0]];
        const float fa[3] = {3e-6f, -2e-6f, 0.0f};
        FeqKernel feq(s->built, 9);
        const std::vector<float> want = feq({ra, 0.0f - fa[0] / (2.0f * ra), 0.0f - fa[1] / (2.0f * ra), 0.0f - fa[2] / (2.0f * ra)});
        move_single(s->drv, cv);
        move_group(*g, cv);
        CHECK(views_diff_quiet(*s, *g) == 0);
        const std::vector<float> got = g->outgoing("f");
        std::size_t bad = 0;
        for (std::size_t k = 0; k < 9; ++k) bad += std::memcmp(&got[k * N + cv.cells[0]], &want[k], sizeof(float)) != 0 ? 1u : 0u;
        CHECK(bad == 0);
    }
    SUBCASE("empty Q(c): a cell uncovered inside a wall blob gives rho_a = 1 and the count 1") {
        World w("d2q9", {16, 12, 1});
        for (std::uint32_t y = 5; y <= 7; ++y)
            for (std::uint32_t x = 7; x <= 9; ++x) {
                w.kind[w.at(x, y)] = kMoving;
                w.id[w.at(x, y)] = 1;
            }
        World w2 = w;
        w2.kind[w.at(8, 6)] = kFluid;
        w2.id[w.at(8, 6)] = 0;
        const md::ModelConfig cfg = world_config(w, "streaming.inplace", false, false);
        m24::Single s(cfg);
        const Codes4 codes = codes4_of(s.built.registry);
        std::unique_ptr<sm::BlockGroup> g = make_world_group(w, cfg, {{{8}, {}, {}}});
        load_world(s.drv, w, codes, false);
        load_world(*g, w, codes, false);
        s.drv.setup();
        g->setup();
        s.drv.run(3, "lean");
        g->run(3, "lean");
        const Conversion cv = convert_world(w, w2, codes);
        REQUIRE(cv.unc.size() == 1);
        REQUIRE(cv.q[0].empty());
        CHECK(empty_count(*g) == 0);
        move_single(s.drv, cv);
        move_group(*g, cv);
        CHECK(views_diff_quiet(s, *g) == 0);
        CHECK(empty_count(*g) == 1);
    }
}

TEST_CASE("moving sphere on a 2 x 2 x 2 block group (D3Q19, 16^3) equals the single block bit for bit") {
    World w("d3q19", {16, 16, 16});
    w.ball(1, 8, 8, 8, 4);
    md::ModelConfig cfg = world_config(w, "streaming.inplace", false, false);
    set_vec3(cfg, "body1_U", {0.01, 0.0, 0.0});
    set_vec3(cfg, "body1_Omega", {0.0, 0.0, 0.004});
    set_vec3(cfg, "body1_R", {8.0, 8.0, 8.0});
    m24::Single s(cfg);
    const Codes4 codes = codes4_of(s.built.registry);
    std::unique_ptr<sm::BlockGroup> g = make_world_group(w, cfg, {{{7}, {9}, {6}}});
    REQUIRE(g->size() == 8);
    load_world(s.drv, w, codes, false);
    load_world(*g, w, codes, false);
    s.drv.setup();
    g->setup();
    std::array<double, 3> last{8.0, 8.0, 8.0};
    std::size_t moves = 0, uncovered = 0, differing = 0;
    for (std::uint64_t t = 1; t <= 40; ++t) {
        s.drv.run(1, "lean");
        g->run(1, "lean");
        const double ph = 2.0 * kPi * static_cast<double>(t) / 60.0;
        const std::array<double, 3> ctr{8.0 + 1.5 * std::sin(ph), 8.0 + 1.0 * std::sin(ph + 1.0), 8.0 + 0.8 * std::sin(ph + 2.0)};
        if (std::max({std::fabs(ctr[0] - last[0]), std::fabs(ctr[1] - last[1]), std::fabs(ctr[2] - last[2])}) > 0.25) {
            World next = w;
            next.retarget(1, ctr[0], ctr[1], ctr[2], 4.0);
            const Conversion cv = convert_world(w, next, codes);
            if (!cv.cells.empty()) {
                move_single(s.drv, cv);
                move_group(*g, cv);
                ++moves;
                uncovered += cv.unc.size();
            }
            w = next;
            last = ctr;
        }
        if (t % 10 == 0) {
            const GroupDiff d = diff_group(s, *g);
            INFO("t = " << t << ": incoming " << d.in << ", outgoing " << d.out << ", raw " << d.raw << ", cell types " << d.celltype << ", u " << d.u);
            CHECK(d.total() == 0);
            differing += d.total();
        }
    }
    CHECK(differing == 0);
    CHECK(moves >= 8);
    CHECK(uncovered >= 50);
}
