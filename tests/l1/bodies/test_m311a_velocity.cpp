#include <doctest/doctest.h>

#include <functional>
#include <string>

#include "bodies/bodies_rig.hpp"

namespace {

using namespace turbolbm_m311a;

using Row3 = std::vector<double>;

sm::ParamTable table_of(std::uint64_t steps, const std::function<Row3(double)>& fn) {
    sm::ParamTable t;
    for (std::uint64_t s = 0; s <= steps; ++s) {
        t.times.push_back(static_cast<double>(s));
        t.values.push_back(fn(static_cast<double>(s)));
    }
    return t;
}

void check_velocity(const char* lattice, const U3& global, double cx, double cy, double cz, double radius, std::uint64_t steps, const sm::ParamTable& U, const sm::ParamTable& Om, const sm::ParamTable& R) {
    m24::Case c;
    c.lattice = lattice;
    c.global = global;
    c.periodic = {true, true, true};
    const turbolbm::Lattice& lat = turbolbm::lattice(lattice);
    const bool two_d = lat.dim == 2;
    const std::size_t N = c.cells();

    m24::Single s(body_config(lattice, global));
    const Codes codes = codes_of(s.built.registry);
    const std::vector<std::uint8_t> mask = ball_mask(c, cx, cy, cz, radius);
    s.drv.write_field("celltype", celltype_bytes(codes, mask));
    s.drv.write_field("rho", turbolbm_m09b::bytes_of(std::vector<float>(N, 1.0f)));
    s.drv.write_field("u", turbolbm_m09b::bytes_of(std::vector<float>(static_cast<std::size_t>(lat.dim) * N, 0.0f)));
    const std::vector<std::uint64_t> list = body_cell_list(c, mask);
    REQUIRE(list.size() >= 20);
    s.drv.set_sparse_list("body_cells", list, id_payload(list.size()));
    s.drv.set_parameter("body1_U", U);
    s.drv.set_parameter("body1_Omega", Om);
    s.drv.set_parameter("body1_R", R);
    s.drv.setup();

    std::size_t bad = 0, compared = 0;
    float previous = 0.0f;
    bool changes = false;
    for (std::uint64_t i = 0; i < steps; ++i) {
        s.drv.run(1, "lean");
        const std::uint64_t t = s.drv.step() - 1;
        REQUIRE(t == i);
        const std::vector<float> u = turbolbm_m09b::floats_of(s.drv.read_field("u"));
        REQUIRE(u.size() == static_cast<std::size_t>(lat.dim) * N);
        const F3 Uf = f32_of(sm::evaluate(U, t)), Of = f32_of(sm::evaluate(Om, t)), Rf = f32_of(sm::evaluate(R, t));
        for (const std::uint64_t n : list) {
            const std::array<std::int64_t, 3> p = coords_of(c, n);
            const std::array<float, 3> want = wall_velocity(two_d, Uf, Of, Rf, p[0], p[1], p[2]);
            for (int a = 0; a < lat.dim; ++a) {
                const float got = u[static_cast<std::size_t>(a) * N + n];
                bad += std::memcmp(&got, &want[static_cast<std::size_t>(a)], sizeof(float)) != 0 ? 1u : 0u;
                ++compared;
            }
        }
        const float first = u[list.front()];
        changes = changes || (i > 0 && first != previous);
        previous = first;
    }
    INFO(lattice << ": " << list.size() << " listed cells, " << steps << " steps");
    CHECK(bad == 0);
    CHECK(compared == list.size() * static_cast<std::size_t>(lat.dim) * steps);
    CHECK(changes);
}

}

TEST_CASE("wall velocity of a rotating, translating disc: u at the listed cells equals U + Omega x (x - R) in f32") {
    const std::uint64_t steps = 12;
    const sm::ParamTable U = table_of(steps, [](double t) { return Row3{0.0123 + 0.0011 * t, -0.0071 + 0.0009 * t, 0.0}; });
    const sm::ParamTable Om = table_of(steps, [](double t) { return Row3{0.0, 0.0, 0.0021 + 0.00037 * t}; });
    const sm::ParamTable R = table_of(steps, [](double t) { return Row3{20.0 + 0.173 * t, 16.0 - 0.091 * t, 0.0}; });
    check_velocity("d2q9", {40, 32, 1}, 20.0, 16.0, 0.0, 6.0, steps, U, Om, R);
}

TEST_CASE("wall velocity of a rotating, translating sphere in 3D: u at the listed cells equals U + Omega x (x - R) in f32") {
    const std::uint64_t steps = 8;
    const sm::ParamTable U = table_of(steps, [](double t) { return Row3{0.03125 + t / 1024.0, -0.015625 + t / 512.0, 0.0078125 - t / 1024.0}; });
    const sm::ParamTable Om = table_of(steps, [](double t) { return Row3{1.0 / 512.0, -2.0 / 512.0, (3.0 + t) / 512.0}; });
    const sm::ParamTable R = table_of(steps, [](double t) { return Row3{10.0 + t / 8.0, 8.0 - t / 16.0, 8.0 + t / 32.0}; });
    check_velocity("d3q19", {20, 16, 16}, 10.0, 8.0, 8.0, 4.0, steps, U, Om, R);
}

TEST_CASE("a model with body.moving and wall = implicit is refused, naming its requirement code") {
    CHECK_NOTHROW((void)sm::build_model(be::test_device(), turbolbm_m13b::modules(), body_config("d2q9", {32, 24, 1})));
    md::ModelConfig cfg = body_config("d2q9", {32, 24, 1}, "streaming.inplace", md::WallMode::implicit);
    bool refused = false, named = false, kind = false;
    try {
        (void)sm::build_model(be::test_device(), turbolbm_m13b::modules(), cfg);
    } catch (const turbolbm::Error& e) {
        refused = true;
        kind = e.kind() == turbolbm::ErrorKind::Configuration;
        named = std::string(e.what()).find("IO-6") != std::string::npos;
    }
    CHECK(refused);
    CHECK(kind);
    CHECK(named);
}
