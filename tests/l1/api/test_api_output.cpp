#include <doctest/doctest.h>

#include <algorithm>

#include "api_cases.hpp"

using namespace turbolbm_api;

namespace {

constexpr std::array<std::uint32_t, 3> kBox{8, 6, 4};
void init_wave(ol::Simulation& sim) { sim.init("u", "0.02*sin(2*pi*y/Ny), 0.01*sin(2*pi*x/Nx), 0"); }

bool same_floats(const std::vector<float>& a, const std::vector<float>& b) { return a.size() == b.size() && std::memcmp(a.data(), b.data(), a.size() * sizeof(float)) == 0; }

std::vector<float> u_file_to_host_order(const std::vector<float>& file, std::uint64_t N) {
    std::vector<float> v(file.size());
    for (std::uint64_t n = 0; n < N; ++n)
        for (std::uint64_t c = 0; c < 3; ++c) v[c * N + n] = file[n * 3 + c];
    return v;
}

std::vector<fs::path> files_with_suffix(const fs::path& dir, const std::string& suffix) {
    std::vector<fs::path> v;
    for (const auto& e : fs::directory_iterator(dir))
        if (e.path().filename().string().ends_with(suffix)) v.push_back(e.path());
    std::sort(v.begin(), v.end());
    return v;
}

}

TEST_CASE("output from the API") {
    const fs::path d = out_dir("io16_output_from_the_api");
    const std::uint64_t N = cells_of(kBox);

    ol::Simulation sim(opts(kBox, "D3Q19", 0.1));
    init_wave(sim);
    sim.output_fields((d / "all").string(), {"rho", "u"}, 10, {}, 1, {"vtkhdf", "vtk"});
    sim.output_fields((d / "sub").string(), {"rho"}, 20, std::array<std::array<std::uint32_t, 3>, 2>{{{1, 0, 1}, {5, 4, 3}}}, 2);
    sim.run(30);
    REQUIRE(sim.time() == 30);

    ol::Simulation ref(opts(kBox, "D3Q19", 0.1));
    init_wave(ref);
    ref.run(20);
    const std::vector<float> rho20 = floats(ref.field_host("rho").bytes), u20 = floats(ref.field_host("u").bytes);
    ref.run(10);
    const std::vector<float> rho30 = floats(ref.field_host("rho").bytes), u30 = floats(ref.field_host("u").bytes);
    CHECK_MESSAGE(same_bytes(sim.field_host("u").bytes, ref.field_host("u").bytes), "a run with outputs differs from the run without");
    CHECK(same_bytes(sim.field_host("rho").bytes, ref.field_host("rho").bytes));
    CHECK_FALSE(same_floats(u20, u30));

    const std::map<std::uint64_t, fs::path> files = vtkhdf_files(d / "all");
    std::vector<std::uint64_t> steps;
    for (const auto& kv : files) steps.push_back(kv.first);
    CHECK(steps == std::vector<std::uint64_t>{10, 20, 30});
    REQUIRE(files.count(20) == 1);
    {
        const H5 h(files.at(20));
        CHECK(h.dims("/VTKHDF/PointData/rho") == std::vector<hsize_t>{4, 6, 8});
        CHECK(h.dims("/VTKHDF/PointData/u") == std::vector<hsize_t>{4, 6, 8, 3});
        CHECK(same_floats(h.floats("/VTKHDF/PointData/rho"), rho20));
        CHECK(same_floats(u_file_to_host_order(h.floats("/VTKHDF/PointData/u"), N), u20));
        CHECK(h.attr_u("VTKHDF", "turbolbm_step")[0] == 20);
        CHECK(h.attr_i("VTKHDF", "turbolbm_valid_time")[0] == 20);
        CHECK(h.attr_d("VTKHDF", "turbolbm_units") == std::vector<double>{1.0, 1.0, 1.0});
        CHECK(h.attr_u("VTKHDF", "turbolbm_si")[0] == 0);
        CHECK(h.attr_i("VTKHDF", "WholeExtent") == std::vector<std::int64_t>{0, 7, 0, 5, 0, 3});
        CHECK(h.attr_d("VTKHDF", "Origin") == std::vector<double>{0.0, 0.0, 0.0});
        CHECK(h.attr_d("VTKHDF", "Spacing") == std::vector<double>{1.0, 1.0, 1.0});
    }
    {
        const H5 h(files.at(30));
        CHECK(same_floats(h.floats("/VTKHDF/PointData/rho"), rho30));
        CHECK(same_floats(u_file_to_host_order(h.floats("/VTKHDF/PointData/u"), N), u30));
    }

    {
        const std::vector<fs::path> legacy = files_with_suffix(d / "all", ".vtk");
        REQUIRE(legacy.size() == 3);
        CHECK(legacy[0].filename().string().ends_with("_0000000010.vtk"));
        CHECK(legacy[2].filename().string().ends_with("_0000000030.vtk"));
        std::ifstream in(legacy[1], std::ios::binary);
        std::string first;
        std::getline(in, first);
        CHECK_MESSAGE(has(first, "vtk DataFile"), first);
    }

    {
        const std::vector<fs::path> series = series_files(d / "all");
        REQUIRE(series.size() == 1);
        CHECK(series_times(series[0]) == std::vector<double>{10.0, 20.0, 30.0});
    }

    {
        const std::map<std::uint64_t, fs::path> sub = vtkhdf_files(d / "sub");
        REQUIRE(sub.size() == 1);
        REQUIRE(sub.count(20) == 1);
        const H5 h(sub.at(20));
        CHECK(h.dims("/VTKHDF/PointData/rho") == std::vector<hsize_t>{2, 2});
        const std::vector<float> v = h.floats("/VTKHDF/PointData/rho");
        REQUIRE(v.size() == 4);
        for (std::uint32_t jj = 0; jj < 2; ++jj)
            for (std::uint32_t ii = 0; ii < 2; ++ii) CHECK(bits(v[jj * 2 + ii]) == bits(rho20[lin(kBox, 1 + 2 * ii, 2 * jj, 1)]));
        CHECK(h.attr_i("VTKHDF", "WholeExtent") == std::vector<std::int64_t>{0, 1, 0, 1, 0, 0});
        CHECK(h.attr_d("VTKHDF", "Origin") == std::vector<double>{1.0, 0.0, 1.0});
        CHECK(h.attr_d("VTKHDF", "Spacing") == std::vector<double>{2.0, 2.0, 2.0});
        CHECK(H5Lexists(h.file, "/VTKHDF/PointData/u", H5P_DEFAULT) == 0);
        CHECK(H5Lexists(h.file, "/VTKHDF/PointData/rho", H5P_DEFAULT) > 0);
    }
}

TEST_CASE("output in SI from the API") {
    const fs::path d = out_dir("io16_output_in_si");
    const std::uint64_t N = cells_of(kBox);
    ol::Options o = opts(kBox, "D3Q19", 0.1);
    o.units = std::array<std::pair<double, double>, 3>{std::pair<double, double>{8.0, 16.0}, std::pair<double, double>{2.0, 0.0625}, std::pair<double, double>{4.0, 1.0}};
    ol::Simulation sim(o);
    init_wave(sim);
    sim.output_fields(d.string(), {"rho", "u"}, 10);
    sim.run(20);
    const std::vector<float> rho20 = floats(sim.field_host("rho").bytes), u20 = floats(sim.field_host("u").bytes);

    const std::map<std::uint64_t, fs::path> files = vtkhdf_files(d);
    REQUIRE(files.size() == 2);
    const H5 h(files.at(20));
    const std::vector<float> rho = h.floats("/VTKHDF/PointData/rho");
    const std::vector<float> u = u_file_to_host_order(h.floats("/VTKHDF/PointData/u"), N);
    REQUIRE(rho.size() == N);
    REQUIRE(u.size() == 3 * N);
    for (std::uint64_t n = 0; n < N; ++n) {
        CHECK(bits(rho[n]) == bits(static_cast<float>(static_cast<double>(rho20[n]) * 4.0)));
        for (std::uint64_t c = 0; c < 3; ++c) CHECK(bits(u[c * N + n]) == bits(static_cast<float>(static_cast<double>(u20[c * N + n]) * 32.0)));
    }
    CHECK(h.attr_u("VTKHDF", "turbolbm_si")[0] == 1);
    CHECK(h.attr_d("VTKHDF", "turbolbm_units") == std::vector<double>{0.5, 0.5, 0.015625});
    CHECK(h.attr_d("VTKHDF", "Spacing") == std::vector<double>{0.5, 0.5, 0.5});
    CHECK(h.attr_d("VTKHDF", "Origin") == std::vector<double>{0.0, 0.0, 0.0});
    CHECK(h.attr<std::int32_t>("/VTKHDF/PointData/u", "turbolbm_si_dim", H5T_NATIVE_INT32) == std::vector<std::int32_t>{1, 0, -1});
    CHECK(h.attr<std::int32_t>("/VTKHDF/PointData/rho", "turbolbm_si_dim", H5T_NATIVE_INT32) == std::vector<std::int32_t>{-3, 1, 0});
    const std::vector<fs::path> series = series_files(d);
    REQUIRE(series.size() == 1);
    CHECK(series_times(series[0]) == std::vector<double>{0.15625, 0.3125});
}
