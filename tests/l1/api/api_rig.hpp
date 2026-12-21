#pragma once

#include <doctest/doctest.h>
#include <hdf5.h>
#include <toml++/toml.hpp>

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <map>
#include <memory>
#include <optional>
#include <regex>
#include <set>
#include <sstream>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "base/error.hpp"
#include "../../common/test_devices.hpp"
#include "l1_device.hpp"
#include "modules_core/modules_root.hpp"
#include "turbolbm/turbolbm.hpp"
#include "sim/core/driver.hpp"
#include "sim/core/schedule.hpp"
#include "sim/scheduler/graph.hpp"

namespace turbolbm_api {

namespace fs = std::filesystem;
namespace ol = turbolbm;
namespace md = turbolbm::model;
namespace sm = turbolbm::sim;
namespace be = turbolbm::backend;

inline fs::path out_dir(std::string_view test) {
    be::test_cache_root();
    fs::path p = fs::current_path() / "test-output" / "api" / std::string(test);
    std::error_code ec;
    fs::remove_all(p, ec);
    fs::create_directories(p);
    return p;
}

inline ol::Options opts(std::array<std::uint32_t, 3> shape, std::string lattice = "D3Q19", double nu = 0.1) {
    ol::Options o;
    o.shape = shape;
    o.lattice = std::move(lattice);
    o.collision.kind = "TRT";
    o.collision.viscosity = nu;
    o.devices = turbolbm_test::test_devices();
    return o;
}

inline std::uint64_t cells_of(std::array<std::uint32_t, 3> s) { return static_cast<std::uint64_t>(s[0]) * s[1] * s[2]; }
inline std::size_t lin(std::array<std::uint32_t, 3> s, std::uint32_t i, std::uint32_t j, std::uint32_t k) { return i + static_cast<std::size_t>(s[0]) * (j + static_cast<std::size_t>(s[1]) * k); }

inline std::vector<float> floats(const std::vector<std::byte>& b) {
    std::vector<float> v(b.size() / sizeof(float));
    std::memcpy(v.data(), b.data(), v.size() * sizeof(float));
    return v;
}
inline std::vector<std::byte> bytes(const std::vector<float>& v) {
    std::vector<std::byte> b(v.size() * sizeof(float));
    std::memcpy(b.data(), v.data(), b.size());
    return b;
}
inline std::uint32_t bits(float f) { return std::bit_cast<std::uint32_t>(f); }
inline std::uint64_t bits(double d) { return std::bit_cast<std::uint64_t>(d); }

inline std::int64_t first_diff(const std::vector<std::byte>& a, const std::vector<std::byte>& b) {
    if (a.size() != b.size()) return 0;
    for (std::size_t i = 0; i < a.size(); ++i)
        if (a[i] != b[i]) return static_cast<std::int64_t>(i);
    return -1;
}
inline std::size_t count_diff(const std::vector<std::byte>& a, const std::vector<std::byte>& b) {
    if (a.size() != b.size()) return std::max(a.size(), b.size());
    std::size_t n = 0;
    for (std::size_t i = 0; i < a.size(); ++i) n += a[i] != b[i];
    return n;
}
inline bool same_bytes(const std::vector<std::byte>& a, const std::vector<std::byte>& b) { return a.size() == b.size() && std::memcmp(a.data(), b.data(), a.size()) == 0; }

struct Thrown {
    bool thrown = false;
    turbolbm::ErrorKind kind = turbolbm::ErrorKind::Internal;
    std::string message;
};
template <class F>
Thrown catch_error(F&& f) {
    Thrown t;
    try {
        f();
    } catch (const turbolbm::Error& e) {
        t.thrown = true;
        t.kind = e.kind();
        t.message = e.what();
    }
    return t;
}
inline bool has(const std::string& s, std::string_view needle) { return s.find(needle) != std::string::npos; }

struct H5 {
    hid_t file = -1;
    explicit H5(const fs::path& p) {
        file = H5Fopen(p.string().c_str(), H5F_ACC_RDONLY, H5P_DEFAULT);
        REQUIRE_MESSAGE(file >= 0, "cannot open " << p.string());
    }
    ~H5() {
        if (file >= 0) H5Fclose(file);
    }
    H5(const H5&) = delete;
    H5& operator=(const H5&) = delete;

    template <class T>
    std::vector<T> attr(const std::string& obj, const char* name, hid_t mem) const {
        const hid_t a = H5Aopen_by_name(file, obj.c_str(), name, H5P_DEFAULT, H5P_DEFAULT);
        REQUIRE_MESSAGE(a >= 0, "no attribute " << name << " on " << obj);
        const hid_t sp = H5Aget_space(a);
        const hssize_t n = H5Sget_simple_extent_npoints(sp);
        std::vector<T> v(static_cast<std::size_t>(n > 0 ? n : 1));
        REQUIRE(H5Aread(a, mem, v.data()) >= 0);
        H5Sclose(sp);
        H5Aclose(a);
        return v;
    }
    std::vector<double> attr_d(const std::string& obj, const char* name) const { return attr<double>(obj, name, H5T_NATIVE_DOUBLE); }
    std::vector<std::int64_t> attr_i(const std::string& obj, const char* name) const { return attr<std::int64_t>(obj, name, H5T_NATIVE_INT64); }
    std::vector<std::uint64_t> attr_u(const std::string& obj, const char* name) const { return attr<std::uint64_t>(obj, name, H5T_NATIVE_UINT64); }

    std::vector<hsize_t> dims(const std::string& ds) const {
        const hid_t d = H5Dopen2(file, ds.c_str(), H5P_DEFAULT);
        REQUIRE_MESSAGE(d >= 0, "no dataset " << ds);
        const hid_t sp = H5Dget_space(d);
        const int rank = H5Sget_simple_extent_ndims(sp);
        std::vector<hsize_t> dm(static_cast<std::size_t>(rank));
        H5Sget_simple_extent_dims(sp, dm.data(), nullptr);
        H5Sclose(sp);
        H5Dclose(d);
        return dm;
    }
    std::vector<float> floats(const std::string& ds) const {
        const std::vector<hsize_t> dm = dims(ds);
        std::size_t n = 1;
        for (const hsize_t x : dm) n *= static_cast<std::size_t>(x);
        std::vector<float> v(n);
        const hid_t d = H5Dopen2(file, ds.c_str(), H5P_DEFAULT);
        REQUIRE(H5Dread(d, H5T_NATIVE_FLOAT, H5S_ALL, H5S_ALL, H5P_DEFAULT, v.data()) >= 0);
        H5Dclose(d);
        return v;
    }
};

inline std::map<std::uint64_t, fs::path> vtkhdf_files(const fs::path& dir) {
    std::map<std::uint64_t, fs::path> m;
    if (!fs::exists(dir)) return m;
    static const std::regex re(R"(.*_([0-9]{10})\.vtkhdf)");
    for (const auto& e : fs::directory_iterator(dir)) {
        const std::string n = e.path().filename().string();
        std::smatch sm_;
        if (std::regex_match(n, sm_, re)) m[std::stoull(sm_[1].str())] = e.path();
    }
    return m;
}
inline std::vector<fs::path> series_files(const fs::path& dir) {
    std::vector<fs::path> v;
    for (const auto& e : fs::directory_iterator(dir))
        if (e.path().filename().string().ends_with(".vtkhdf.series")) v.push_back(e.path());
    return v;
}
inline std::vector<double> series_times(const fs::path& p) {
    std::ifstream in(p, std::ios::binary);
    const std::string text((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
    static const std::regex re(R"("time"\s*:\s*([-+0-9.eE]+))");
    std::vector<double> t;
    for (std::sregex_iterator it(text.begin(), text.end(), re), end; it != end; ++it) t.push_back(std::stod((*it)[1].str()));
    return t;
}

inline std::vector<std::uint64_t> ckpt_steps(const fs::path& root) {
    std::vector<std::uint64_t> v;
    if (!fs::exists(root)) return v;
    static const std::regex re(R"(ckpt_([0-9]{12}))");
    for (const auto& e : fs::directory_iterator(root)) {
        const std::string n = e.path().filename().string();
        std::smatch m;
        if (std::regex_match(n, m, re) && fs::is_directory(e.path())) v.push_back(std::stoull(m[1].str()));
    }
    std::sort(v.begin(), v.end());
    return v;
}
inline std::size_t tmp_dirs(const fs::path& root) {
    std::size_t n = 0;
    if (!fs::exists(root)) return 0;
    for (const auto& e : fs::directory_iterator(root))
        if (e.path().filename().string().starts_with(".tmp")) ++n;
    return n;
}
inline fs::path ckpt_dir(const fs::path& root, std::uint64_t step) {
    char name[32];
    std::snprintf(name, sizeof name, "ckpt_%012llu", static_cast<unsigned long long>(step));
    return root / name;
}

inline toml::table read_toml(const fs::path& p) {
    REQUIRE_MESSAGE(fs::exists(p), "missing " << p.string());
    return toml::parse_file(p.string());
}
inline std::string str_of(const toml::table& t, std::string_view path) { return t.at_path(path).value_or(std::string()); }
inline std::int64_t int_of(const toml::table& t, std::string_view path, std::int64_t dflt = -1) { return t.at_path(path).value_or(dflt); }
inline std::set<std::string> string_set(const toml::node_view<const toml::node>& n) {
    std::set<std::string> s;
    if (const toml::array* a = n.as_array())
        for (const toml::node& e : *a) s.insert(e.value_or(std::string()));
    return s;
}

enum Kind : std::uint8_t { fluid = 0, wall = 1, moving = 2, pressure = 3, equilibrium = 4 };

inline const md::ModuleRegistry& modules() {
    struct Holder {
        md::ModuleRegistry reg;
        Holder() { reg.load_tree(turbolbm_m08::modules_root()); }
    };
    static Holder h;
    return h.reg;
}

struct HandSpec {
    std::array<std::uint32_t, 3> shape{};
    std::vector<std::string> modules;
    double omega = 1.25;
    std::optional<double> trt_lambda;
    std::optional<std::array<double, 3>> body_force;
    std::vector<std::uint8_t> kind;
    std::vector<std::uint8_t> user;
    std::vector<float> rho, u;
    int dim = 3;
    HandSpec(std::array<std::uint32_t, 3> s, int d) : shape(s), kind(cells_of(s), 0), user(cells_of(s), 0), rho(cells_of(s), 1.0f), u(static_cast<std::size_t>(d) * cells_of(s), 0.0f), dim(d) {}
};

struct HandDriver {
    sm::BuiltModel built;
    std::unique_ptr<sm::Driver> drv;
    explicit HandDriver(sm::BuiltModel b) : built(std::move(b)) {}
};
inline std::unique_ptr<HandDriver> hand_driver(const HandSpec& s) {
    md::ModelConfig cfg;
    cfg.modules = s.modules;
    cfg.storage["f"] = md::Elem::f32;
    cfg.wall = md::WallMode::one_step;
    cfg.f16s = md::F16sVariant::software;
    cfg.flavours = {md::Flavour::lean, md::Flavour::writing, md::Flavour::moments_only};
    cfg.block = md::BlockGeometry{s.shape, {false, false, false}, 0};
    cfg.derived_outputs = {"rho", "u"};
    cfg.params["omega"] = md::ParamValue{{s.omega}, false};
    if (s.trt_lambda) cfg.params["trt_lambda"] = md::ParamValue{{*s.trt_lambda}, false};
    if (s.body_force) cfg.params["body_force"] = md::ParamValue{{(*s.body_force)[0], (*s.body_force)[1], (*s.body_force)[2]}, false};

    auto h = std::make_unique<HandDriver>(sm::build_model(be::test_device(), modules(), cfg));
    sm::Schedule sched = sm::make_schedule(sm::program_graph(modules(), h->built.config), sm::ScheduleOptions{});
    sm::bind_kernels(sched, h->built.source);
    sm::DriverOptions opt;
    h->drv = std::make_unique<sm::Driver>(be::test_device(), h->built, std::move(sched), opt);

    const md::BitGroup* kg = h->built.registry.celltypes.find("kind");
    REQUIRE(kg != nullptr);
    const md::BitGroup* ug = h->built.registry.celltypes.find("user");
    const std::uint32_t code[5] = {0u, kg->code("wall"), kg->code("moving_wall"),
                                   std::find(s.modules.begin(), s.modules.end(), "boundary.pressure") != s.modules.end() ? kg->code("pressure") : 0u,
                                   std::find(s.modules.begin(), s.modules.end(), "boundary.equilibrium") != s.modules.end() ? kg->code("equilibrium") : 0u};
    const std::size_t w = md::elem_bytes(h->built.registry.celltypes.elem());
    std::vector<std::byte> ct(s.kind.size() * w);
    for (std::size_t n = 0; n < s.kind.size(); ++n) {
        std::uint32_t word = code[s.kind[n]];
        if (s.user[n] != 0) {
            REQUIRE(ug != nullptr);
            word |= ug->code("u" + std::to_string(s.user[n]));
        }
        std::memcpy(&ct[n * w], &word, w);
    }
    h->drv->write_field("celltype", ct);
    h->drv->write_field("rho", bytes(s.rho));
    h->drv->write_field("u", bytes(s.u));
    h->drv->setup();
    return h;
}

struct HandState {
    std::vector<std::byte> celltype, rho, u;
};
inline HandState hand_state(const HandSpec& s, std::uint64_t steps) {
    std::unique_ptr<HandDriver> h = hand_driver(s);
    if (steps > 0) h->drv->run(steps);
    REQUIRE(h->drv->step() == steps);
    HandState r;
    r.celltype = h->drv->read_field("celltype");
    r.rho = h->drv->read("rho");
    r.u = h->drv->read("u");
    return r;
}

struct ApiState {
    std::vector<std::byte> celltype, rho, u;
};
inline ApiState api_state(ol::Simulation& sim) {
    ApiState r;
    r.celltype = sim.field_host("celltype").bytes;
    r.rho = sim.field_host("rho").bytes;
    r.u = sim.field_host("u").bytes;
    return r;
}

struct ModuleFlags {
    std::string lattice = "d3q19";
    std::string collision = "collision.trt";
    bool body_force = false, force_static = false, moving = false, pressure = false, equilibrium = false, force_body = false, health = true, smagorinsky = false;
};
inline std::vector<std::string> module_list(const ModuleFlags& f) {
    std::vector<std::string> m = {"lattice." + f.lattice, "streaming.inplace", "boundary.wall", f.collision};
    if (f.body_force) m.push_back("force.uniform");
    if (f.force_static) m.push_back("force.static");
    if (f.moving) m.push_back("boundary.moving_wall");
    if (f.pressure) m.push_back("boundary.pressure");
    if (f.equilibrium) m.push_back("boundary.equilibrium");
    if (f.force_body) m.push_back("observe.force");
    if (f.health) m.push_back("observe.health");
    if (f.smagorinsky) m.push_back("subgrid.smagorinsky");
    m.push_back("output.fields");
    return m;
}

inline double omega_of(double nu) { return 1.0 / (3.0 * nu + 0.5); }

}
