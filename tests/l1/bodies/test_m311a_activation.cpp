#include <doctest/doctest.h>

#include "bodies/bodies_rig.hpp"

namespace {

using namespace turbolbm_m311a;

std::size_t bit_diff(const std::vector<float>& a, const std::vector<float>& b) { return m24::count_diff(a, b); }

void check_activation(const char* lattice, const U3& global, double cx, double cy, double cz, const std::array<double, 3>& U, const std::array<double, 3>& Om, const std::array<double, 3>& R) {
    m24::Case c;
    c.lattice = lattice;
    c.global = global;
    c.periodic = {true, true, true};
    const turbolbm::Lattice& lat = turbolbm::lattice(lattice);
    const bool two_d = lat.dim == 2;
    const std::size_t N = c.cells();

    md::ModelConfig cfg = body_config(lattice, global);
    set_vec3(cfg, "body1_U", U);
    set_vec3(cfg, "body1_Omega", Om);
    set_vec3(cfg, "body1_R", R);
    const std::vector<double> body_force = cfg.params.at("body_force").v;

    m24::Single s(cfg);
    const Codes codes = codes_of(s.built.registry);
    const std::vector<std::uint8_t> old_m = ball_mask(c, cx, cy, cz, 4.0), new_m = ball_mask(c, cx + 1.0, cy, cz, 4.0);
    s.drv.write_field("celltype", celltype_bytes(codes, old_m));
    s.drv.write_field("rho", turbolbm_m09b::bytes_of(std::vector<float>(N, 1.0f)));
    s.drv.write_field("u", turbolbm_m09b::bytes_of(std::vector<float>(static_cast<std::size_t>(lat.dim) * N, 0.0f)));
    const std::vector<std::uint64_t> list = body_cell_list(c, old_m);
    s.drv.set_sparse_list("body_cells", list, id_payload(list.size()));
    s.drv.setup();
    s.drv.run(8, "lean");
    REQUIRE(s.drv.step() == 8);

    const Conversion cv = convert(c, codes, old_m, new_m);
    REQUIRE(cv.unc.size() >= 3);
    REQUIRE(cv.covered >= 3);
    REQUIRE(cv.empty_q == 0);

    const std::vector<float> out = s.drv.outgoing("f");
    REQUIRE(out.size() == static_cast<std::size_t>(lat.q) * N);
    const auto rho_of = [&](std::uint64_t n) {
        float sum = out[n];
        for (int k = 1; k < lat.q; ++k) sum += out[static_cast<std::size_t>(k) * N + n];
        return sum + 1.0f;
    };
    const std::vector<std::uint64_t> need = density_cells(cv);
    std::vector<float> rho_host;
    for (const std::uint64_t n : need) rho_host.push_back(rho_of(n));

    const std::vector<float> rho_dev = s.drv.body_densities("f", need);
    REQUIRE(rho_dev.size() == need.size());
    CHECK(bit_diff(rho_dev, rho_host) == 0);
    float spread = 0.0f;
    for (const float r : rho_host) spread = std::max(spread, std::fabs(r - 1.0f));
    CHECK(spread > 1e-7f);

    const std::vector<float> rho_a = mean_densities(cv, need, rho_host);
    const F3 Uf = f32_of({U[0], U[1], U[2]}), Of = f32_of({Om[0], Om[1], Om[2]}), Rf = f32_of({R[0], R[1], R[2]});
    const F3 fa{static_cast<float>(body_force[0]), static_cast<float>(body_force[1]), static_cast<float>(body_force[2])};
    std::vector<float> in4;
    bool averaged = false;
    for (std::size_t j = 0; j < cv.unc.size(); ++j) {
        const std::uint64_t cell = cv.cells[cv.unc[j]];
        const std::array<std::int64_t, 3> p = coords_of(c, cell);
        const std::array<float, 3> ua = wall_velocity(two_d, Uf, Of, Rf, p[0], p[1], p[2]);
        const float ra = rho_a[cv.unc[j]];
        in4.push_back(ra);
        for (int a = 0; a < 3; ++a) in4.push_back(ua[static_cast<std::size_t>(a)] - fa[static_cast<std::size_t>(a)] / (2.0f * ra));
        averaged = averaged || cv.q[j].size() > 1;
    }
    CHECK(averaged);
    FeqKernel feq(s.built, lat.q);
    const std::vector<float> expected = feq(in4);
    REQUIRE(expected.size() == cv.unc.size() * static_cast<std::size_t>(lat.q));

    move_single(s.drv, cv);
    const std::vector<float> after = s.drv.outgoing("f");
    std::size_t bad = 0;
    for (std::size_t j = 0; j < cv.unc.size(); ++j)
        for (int k = 0; k < lat.q; ++k) {
            const float got = after[static_cast<std::size_t>(k) * N + cv.cells[cv.unc[j]]];
            const float want = expected[j * static_cast<std::size_t>(lat.q) + static_cast<std::size_t>(k)];
            bad += std::memcmp(&got, &want, sizeof(float)) != 0 ? 1u : 0u;
        }
    INFO(lattice << ": " << cv.unc.size() << " uncovered cells, " << cv.covered << " covered cells");
    CHECK(bad == 0);
}

}

TEST_CASE("activation equals the reference: D2Q9 disc of radius 4 moved by one cell in x") {
    check_activation("d2q9", {32, 24, 1}, 12.0, 12.0, 0.0, {0.0431, -0.0217, 0.0}, {0.0, 0.0, 0.0123}, {12.3, 11.8, 0.0});
}

TEST_CASE("activation equals the reference: D3Q19 sphere of radius 4 moved by one cell in x") {
    check_activation("d3q19", {20, 16, 16}, 8.0, 8.0, 8.0, {0.0625, 0.03125, -0.015625}, {0.001953125, -0.00390625, 0.005859375}, {8.25, 7.75, 8.0});
}
