#pragma once

#include "api_cases.hpp"
#include "../../common/text_util.hpp"

namespace m312 {

using namespace turbolbm_api;

using Part = std::array<std::uint32_t, 3>;

inline std::string label(const Part& p) { return std::to_string(p[0]) + "x" + std::to_string(p[1]) + "x" + std::to_string(p[2]); }

inline const std::vector<Part>& partitions() {
    static const std::vector<Part> v = {{2, 1, 1}, {2, 2, 1}, {2, 2, 2}, {3, 1, 1}};
    return v;
}

inline ol::Options opts_b(std::array<std::uint32_t, 3> shape, const Part& blocks, std::string lattice = "D3Q19", double nu = 0.1) {
    ol::Options o = opts(shape, std::move(lattice), nu);
    o.blocks = blocks;
    return o;
}

inline ol::Body declare_case1_mode(ol::Simulation& sim, const std::string& wall_mode, std::uint64_t every = 0, std::uint32_t flush = 1000, std::uint64_t start = 0, const char* diag_name = "drag") {
    if (wall_mode != "implicit") return declare_case1(sim, every, flush, start, diag_name);
    sim.add_body_force(kCase1Force);
    sim.boundary("y-", fc_wall());
    sim.boundary("y+", fc_wall());
    sim.boundary("z-", fc_wall());
    const ol::Body b = sim.geometry_add(sphere(kCase1Centre, kCase1Radius), "wall", {}, true);
    sim.boundary("x-", fc_vel("VelocityInlet", kCase1Inlet));
    sim.boundary("z+", fc_vel("MovingWall", kCase1Lid));
    sim.boundary("x+", fc_wall());
    if (every > 0) sim.diagnostic_force(diag_name, b, every, flush, start);
    return b;
}

inline std::vector<std::uint32_t> split_sizes(std::uint32_t n, std::uint32_t b) {
    std::vector<std::uint32_t> s(b, n / b);
    for (std::uint32_t i = 0; i < n % b; ++i) ++s[i];
    return s;
}
inline std::vector<std::uint32_t> split_origins(std::uint32_t n, std::uint32_t b) {
    const std::vector<std::uint32_t> s = split_sizes(n, b);
    std::vector<std::uint32_t> o(b, 0);
    for (std::uint32_t i = 1; i < b; ++i) o[i] = o[i - 1] + s[i - 1];
    return o;
}
inline std::uint32_t owner_of(const std::array<std::uint32_t, 3>& shape, const Part& blocks, const std::array<std::uint32_t, 3>& cell) {
    std::uint32_t at[3] = {0, 0, 0};
    for (std::size_t a = 0; a < 3; ++a) {
        const std::vector<std::uint32_t> o = split_origins(shape[a], blocks[a]);
        for (std::uint32_t i = 0; i < blocks[a]; ++i)
            if (cell[a] >= o[i]) at[a] = i;
    }
    return at[0] + blocks[0] * (at[1] + blocks[1] * at[2]);
}

struct Fields {
    std::vector<std::string> names;
    std::map<std::string, ol::FieldArray> by_name;
};
inline Fields snapshot(ol::Simulation& sim) {
    Fields f;
    f.names = sim.field_names();
    for (const std::string& n : f.names) f.by_name[n] = sim.field_host(n);
    return f;
}
inline std::size_t compare_fields(const Fields& ref, const Fields& got, const std::string& what, bool check = true) {
    std::size_t diff = 0;
    if (check) CHECK_MESSAGE(ref.names == got.names, what << ": field_names differ");
    for (const std::string& n : ref.names) {
        const auto it = got.by_name.find(n);
        if (it == got.by_name.end()) {
            if (check) CHECK_MESSAGE(false, what << ": field " << n << " is missing");
            ++diff;
            continue;
        }
        const ol::FieldArray& a = ref.by_name.at(n);
        const ol::FieldArray& b = it->second;
        const std::size_t d = count_diff(a.bytes, b.bytes);
        diff += d + (a.valid_time != b.valid_time ? 1 : 0);
        if (!check) continue;
        CHECK_MESSAGE(d == 0, what << ": field " << n << " differs in " << d << " bytes, first " << first_diff(a.bytes, b.bytes));
        CHECK_MESSAGE(a.valid_time == b.valid_time, what << ": valid_time of " << n);
        CHECK_MESSAGE(a.shape == b.shape, what << ": shape of " << n);
        CHECK_MESSAGE(a.components == b.components, what << ": components of " << n);
        CHECK_MESSAGE(a.element == b.element, what << ": element of " << n);
    }
    return diff;
}

struct Read {
    bool thrown = false;
    turbolbm::ErrorKind kind = turbolbm::ErrorKind::Internal;
    ol::FieldArray array;
};
inline Read read_or_error(ol::Simulation& sim, const std::string& name) {
    Read r;
    const Thrown t = catch_error([&] { r.array = sim.field_host(name); });
    r.thrown = t.thrown;
    r.kind = t.kind;
    return r;
}

inline bool same_rows(const std::vector<std::array<double, 7>>& a, const std::vector<std::array<double, 7>>& b) {
    if (a.size() != b.size()) return false;
    for (std::size_t r = 0; r < a.size(); ++r)
        for (std::size_t i = 0; i < 7; ++i)
            if (bits(a[r][i]) != bits(b[r][i])) return false;
    return true;
}
inline bool same_force(const ol::Simulation::ForceValue& a, const ol::Simulation::ForceValue& b) {
    for (std::size_t i = 0; i < 3; ++i)
        if (bits(a.force[i]) != bits(b.force[i]) || bits(a.torque[i]) != bits(b.torque[i])) return false;
    return a.links == b.links && a.step == b.step;
}

inline void compare_outputs(const fs::path& ref, const fs::path& got, const std::vector<std::string>& fields, const std::string& what) {
    const std::map<std::uint64_t, fs::path> fr = vtkhdf_files(ref), fg = vtkhdf_files(got);
    CHECK_MESSAGE(!fr.empty(), what << ": the reference wrote no file");
    std::vector<std::uint64_t> sr, sg;
    for (const auto& kv : fr) sr.push_back(kv.first);
    for (const auto& kv : fg) sg.push_back(kv.first);
    CHECK_MESSAGE(sr == sg, what << ": the steps of the output files differ");
    for (const auto& [step, pr] : fr) {
        if (fg.count(step) == 0) continue;
        const H5 hr(pr), hg(fg.at(step));
        for (const std::string& f : fields) {
            const std::string ds = "/VTKHDF/PointData/" + f;
            CHECK_MESSAGE(hr.dims(ds) == hg.dims(ds), what << ": dims of " << f << " at step " << step);
            const std::vector<float> a = hr.floats(ds), b = hg.floats(ds);
            CHECK_MESSAGE((a.size() == b.size() && !a.empty() && std::memcmp(a.data(), b.data(), a.size() * sizeof(float)) == 0), what << ": dataset " << f << " of step " << step << " differs");
        }
        CHECK_MESSAGE(hr.attr_i("VTKHDF", "WholeExtent") == hg.attr_i("VTKHDF", "WholeExtent"), what << ": WholeExtent at step " << step);
        CHECK_MESSAGE(hr.attr_d("VTKHDF", "Origin") == hg.attr_d("VTKHDF", "Origin"), what << ": Origin at step " << step);
        CHECK_MESSAGE(hr.attr_d("VTKHDF", "Spacing") == hg.attr_d("VTKHDF", "Spacing"), what << ": Spacing at step " << step);
        CHECK_MESSAGE(hr.attr_u("VTKHDF", "turbolbm_step") == hg.attr_u("VTKHDF", "turbolbm_step"), what << ": turbolbm_step at step " << step);
        CHECK_MESSAGE(hr.attr_i("VTKHDF", "turbolbm_valid_time") == hg.attr_i("VTKHDF", "turbolbm_valid_time"), what << ": turbolbm_valid_time at step " << step);
    }
    const std::vector<fs::path> serr = series_files(ref), serg = series_files(got);
    REQUIRE_MESSAGE(serr.size() == 1, what << ": the reference has " << serr.size() << " series files");
    REQUIRE_MESSAGE(serg.size() == 1, what << ": the group run has " << serg.size() << " series files");
    CHECK_MESSAGE(series_times(serr[0]) == series_times(serg[0]), what << ": the times of the series file differ");
}

inline std::size_t manifest_blocks(const fs::path& dir) {
    const toml::table m = read_toml(dir / "run_manifest.toml");
    const toml::array* a = m["block"].as_array();
    return a == nullptr ? 0 : a->size();
}

using turbolbm::test::lines_of;

inline bool starts_with(const std::string& s, std::string_view p) { return s.compare(0, p.size(), p) == 0; }
inline bool ends_with(const std::string& s, std::string_view p) { return s.size() >= p.size() && s.compare(s.size() - p.size(), p.size(), p) == 0; }

inline void shear_wave(ol::Simulation& sim) { sim.init("u", "0.02*sin(2*pi*y/Ny), 0"); }

}
