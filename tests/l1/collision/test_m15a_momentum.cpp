#include <doctest/doctest.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <string>
#include <vector>

#include "collision_rig.hpp"

using namespace turbolbm_m15a;

namespace {

struct OpSet {
    const char* name;
    std::vector<std::string> ops;
};

}

TEST_CASE("uniform force momentum: rho u = t F and rho = 1 on a periodic box at rest, TRT and TRT with the subgrid model, D2Q9 and D3Q19") {
    const std::vector<OpSet> op_sets = {{"trt", {"collision.trt"}}, {"trt+smagorinsky", {"collision.trt", "subgrid.smagorinsky"}}};
    const double force[3] = {1e-4, 3e-5, 2e-5};
    turbolbm_m08::Csv csv({"lattice", "op", "t", "component", "rho_u_mean", "rho_u_reference", "rho_u_max_error", "tolerance", "rho_max_error"});
    int lattice_index = 0;

    for (const char* lattice : {"d2q9", "d3q19"}) {
        const bool two_d = turbolbm::lattice(lattice).dim == 2;
        const double fz = two_d ? 0.0 : force[2];
        const double fvec[3] = {force[0], force[1], fz};
        const double fmax = std::max({std::fabs(fvec[0]), std::fabs(fvec[1]), std::fabs(fvec[2])});
        int op_index = 0;
        for (const OpSet& op : op_sets) {
            INFO("lattice " << std::string(lattice) << ", operator " << op.name);
            RigOptions o;
            o.lattice = lattice;
            o.modules = op.ops;
            o.modules.push_back("force.uniform");
            o.block = two_d ? std::array<std::uint32_t, 3>{8, 6, 1} : std::array<std::uint32_t, 3>{8, 6, 4};
            o.params["omega"] = ParamValue{{1.0 / 0.9}, false};
            o.params["body_force"] = ParamValue{{fvec[0], fvec[1], fvec[2]}, false};
            Program p(o);
            const std::uint32_t n_cells = p.n_cells;

            std::vector<float> rho(n_cells, 1.0f), u(3 * static_cast<std::size_t>(n_cells), 0.0f);
            for (std::uint32_t a = 0; a < 3; ++a)
                for (std::uint32_t n = 0; n < n_cells; ++n) u[a * n_cells + n] = static_cast<float>(-0.5 * fvec[a]);
            Run run(p, std::vector<std::uint32_t>(n_cells, 0u), rho, u);
            run.launch("tag_wall_adjacent", 0);
            run.launch("init_f", 0);

            for (std::uint32_t t = 0; t <= 50; ++t) {
                if (t % 10 != 0 || t == 0) {
                    run.launch("fused_main_lean", t % 2);
                    continue;
                }
                run.fill_bits("rho", kUnset);
                run.fill_bits("u", kUnset);
                run.launch("fused_main_writing", t % 2);
                const std::vector<float> rho_d = run.floats("rho"), u_d = run.floats("u");
                double rho_err = 0.0;
                for (std::uint32_t n = 0; n < n_cells; ++n) rho_err = std::max(rho_err, std::fabs(static_cast<double>(rho_d[n]) - 1.0));
                CHECK(rho_err <= 1e-6);
                for (std::uint32_t a = 0; a < static_cast<std::uint32_t>(two_d ? 2 : 3); ++a) {
                    const double ref = static_cast<double>(t) * fvec[a];
                    const double tol = 1e-5 * static_cast<double>(t) * fmax;
                    double worst = 0.0, mean = 0.0;
                    for (std::uint32_t n = 0; n < n_cells; ++n) {
                        const double ru = static_cast<double>(rho_d[n]) * static_cast<double>(u_d[a * n_cells + n]);
                        worst = std::max(worst, std::fabs(ru - ref));
                        mean += ru / n_cells;
                    }
                    INFO("t = " << t << ", component " << a << ": worst |rho u - t F| " << worst << " (tolerance " << tol << ")");
                    CHECK(worst <= tol);
                    csv.row({static_cast<double>(lattice_index), static_cast<double>(op_index), static_cast<double>(t), static_cast<double>(a), mean, ref, worst, tol, rho_err});
                }
            }
            ++op_index;
        }
        ++lattice_index;
    }
    csv.write(turbolbm_m08::output_dir("trt_momentum") / "trt_momentum.csv");
}
