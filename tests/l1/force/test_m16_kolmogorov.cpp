#include <doctest/doctest.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <numbers>
#include <string>
#include <vector>

#include "force/m16_rig.hpp"

using namespace turbolbm_m16;

namespace {

constexpr double kA = 1e-5;
constexpr double kNu = 0.1;
constexpr std::uint32_t kLength = 32;
constexpr std::uint64_t kSteps = 4000;

struct Row {
    const char* lattice;
    std::array<std::uint32_t, 3> box;
    const char* op;
    int axis;
    int force_comp;
};

}

TEST_CASE("Kolmogorov flow driven by force_static: the steady profile against A / (nu k^2) sin(k s) after 4000 steps, D2Q9 SRT, TRT, MRT and D3Q19 SRT") {
    const std::vector<Row> rows = {{"d2q9", {4, 32, 1}, "srt", 1, 0}, {"d2q9", {4, 32, 1}, "trt", 1, 0}, {"d2q9", {4, 32, 1}, "mrt", 1, 0}, {"d3q19", {32, 4, 4}, "srt", 0, 2}};
    const double omega = 1.0 / 0.8;
    const double k = 2.0 * std::numbers::pi / static_cast<double>(kLength);
    const double amp = kA / (kNu * k * k);
    const std::filesystem::path dir = turbolbm_m08::output_dir("m16_kolmogorov");

    for (const Row& row : rows) {
        const turbolbm::Lattice& lat = turbolbm::lattice(row.lattice);
        INFO("row " << row.lattice << " " << row.op);
        Spec spec;
        spec.lattice = row.lattice;
        spec.box = row.box;
        spec.omega = omega;
        spec.body_force = {0.0, 0.0, 0.0};
        if (std::string(row.op) == "trt") {
            spec.collision = "collision.trt";
            spec.trt_lambda = 0.1875;
        } else if (std::string(row.op) == "mrt") {
            spec.collision = std::string("collision.mrt.") + row.lattice;
            turbolbm::model::MrtRates rates;
            rates.omega = omega;
            spec.mrt_q = turbolbm::model::mrt_collision_matrix(lat, rates);
        }
        Rig r(spec);
        const std::size_t N = r.cells();

        State s;
        s.lattice = row.lattice;
        s.box = row.box;
        s.dim = lat.dim;
        s.N = N;
        s.kind.assign(N, K::fluid);
        s.rho.assign(N, 1.0f);
        s.u.assign(static_cast<std::size_t>(lat.dim) * N, 0.0f);
        s.field.assign(3 * N, 0.0f);
        const auto coord = [&](std::size_t n, int axis) { return axis == 0 ? n % row.box[0] : (n / row.box[0]) % row.box[1]; };
        for (std::size_t n = 0; n < N; ++n)
            s.field[static_cast<std::size_t>(row.force_comp) * N + n] = static_cast<float>(kA * std::sin(k * static_cast<double>(coord(n, row.axis))));
        load(r, s);
        r.drv.setup();
        r.drv.run(kSteps, "lean");
        const std::vector<float> u = floats(r.drv.read("u"));
        REQUIRE(u.size() == static_cast<std::size_t>(lat.dim) * N);

        double worst = 0.0, worst_other = 0.0, worst_homog = 0.0;
        turbolbm_m09b::Csv17 csv({"s", "u", "u_exact"});
        const std::uint32_t len = row.box[static_cast<std::size_t>(row.axis)];
        REQUIRE(len == kLength);
        for (std::uint32_t sidx = 0; sidx < len; ++sidx) {
            std::size_t at = 0;
            if (row.axis == 0) at = sidx;
            else at = static_cast<std::size_t>(row.box[0]) * sidx;
            const double exact = amp * std::sin(k * static_cast<double>(sidx));
            const double got = static_cast<double>(u[static_cast<std::size_t>(row.force_comp) * N + at]);
            worst = std::max(worst, std::fabs(got - exact));
            for (int a = 0; a < lat.dim; ++a)
                if (a != row.force_comp) worst_other = std::max(worst_other, std::fabs(static_cast<double>(u[static_cast<std::size_t>(a) * N + at])));
            csv.row({static_cast<double>(sidx), got, exact});
        }
        for (std::size_t n = 0; n < N; ++n) {
            const std::size_t s_ = coord(n, row.axis);
            const std::size_t ref = row.axis == 0 ? s_ : static_cast<std::size_t>(row.box[0]) * s_;
            worst_homog = std::max(worst_homog, std::fabs(static_cast<double>(u[static_cast<std::size_t>(row.force_comp) * N + n]) - static_cast<double>(u[static_cast<std::size_t>(row.force_comp) * N + ref])));
        }
        csv.write(dir / (std::string(row.lattice) + "_" + row.op + ".csv"));

        const double rel = worst / amp, rel_other = worst_other / amp;
        MESSAGE(row.lattice << " " << row.op << ": amplitude " << amp << ", largest error " << rel << " of the amplitude, other components " << rel_other << ", inhomogeneity " << worst_homog / amp);
        CHECK(rel <= 1e-2);
        CHECK(rel_other <= 1e-3);
        CHECK(worst_homog / amp <= 1e-3);
    }
}
