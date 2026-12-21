#pragma once

#include <doctest/doctest.h>

#include <toml++/toml.hpp>

#include <algorithm>
#include <array>
#include <chrono>
#include <cctype>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <memory>
#include <optional>
#include <set>
#include <string>
#include <string_view>
#include <vector>

#include "common/geometry.hpp"
#include "model/collision/mrt.hpp"
#include "model/lattice/lattice.hpp"
#include "modules_core/m08_output.hpp"
#include "property/val_rig.hpp"
#include "sim_core/sim_rig.hpp"

namespace turbolbm_l3 {

namespace be = turbolbm::backend;
namespace md = turbolbm::model;
namespace sm = turbolbm::sim;

enum class Lat : std::uint8_t { d2q9, d3q15, d3q19, d3q27 };
enum class Op : std::uint8_t { srt, trt, mrt_trt, mrt_unity };
enum class Variant : std::uint8_t { inplace, two_array };

inline std::string name(Lat v) {
    constexpr const char* n[] = {"d2q9", "d3q15", "d3q19", "d3q27"};
    return n[static_cast<unsigned>(v)];
}
inline std::string name(Op v) {
    constexpr const char* n[] = {"srt", "trt", "mrt_trt", "mrt_unity"};
    return n[static_cast<unsigned>(v)];
}
inline std::string name(Variant v) { return v == Variant::inplace ? "inplace" : "two_array"; }
inline std::string name(md::Elem e) { return e == md::Elem::f32 ? "f32" : (e == md::Elem::f16s ? "f16s" : "f16c"); }
inline int dim_of(Lat l) { return l == Lat::d2q9 ? 2 : 3; }

struct CaseConfig {
    Lat lat;
    Op op;
    md::Elem store = md::Elem::f32;
    Variant variant = Variant::inplace;
    std::array<std::uint32_t, 3> box{1, 1, 1};
    bool force = false, moving = false, local = false, observe_force = false;
    double tau = 1.0;
    std::optional<double> nu_bulk;
    bool force_field = false;
    bool health = false;
    std::array<double, 3> body_force{0.0, 0.0, 0.0};
};

inline const md::ModuleRegistry& modules() { return turbolbm_l2::modules(); }

inline std::vector<double> mrt_q_for(Lat lat, Op op, double tau, std::optional<double> nu_bulk) {
    md::MrtRates rates;
    rates.omega = 1.0 / tau;
    rates.preset = op == Op::mrt_unity ? md::MrtPreset::unity : md::MrtPreset::trt;
    rates.nu_bulk = nu_bulk;
    return md::mrt_collision_matrix(turbolbm::lattice(name(lat)), rates);
}

inline md::ModelConfig l3_config(const CaseConfig& c) {
    const std::string l = name(c.lat);
    md::ModelConfig cfg;
    const std::string coll = c.op == Op::srt ? "collision.srt" : (c.op == Op::trt ? "collision.trt" : "collision.mrt." + l);
    cfg.modules = {"lattice." + l, c.variant == Variant::inplace ? "streaming.inplace" : "streaming.two_array", "boundary.wall", coll};
    if (c.force) cfg.modules.push_back(c.force_field ? "force.static" : "force.uniform");
    if (c.moving) cfg.modules.push_back("boundary.moving_wall");
    if (c.local) cfg.modules.push_back("boundary.wall_density_local");
    if (c.observe_force) cfg.modules.push_back("observe.force");
    if (c.health) cfg.modules.push_back("observe.health");
    cfg.modules.push_back("output.fields");
    cfg.storage["f"] = c.store;
    cfg.wall = md::WallMode::one_step;
    cfg.f16s = md::F16sVariant::software;
    cfg.flavours = {md::Flavour::lean, md::Flavour::writing, md::Flavour::moments_only};
    cfg.block = md::BlockGeometry{c.box, {false, false, false}, 0};
    cfg.derived_outputs = {"rho", "u"};
    if (c.op == Op::mrt_trt || c.op == Op::mrt_unity) {
        cfg.params["mrt_q"] = md::ParamValue{mrt_q_for(c.lat, c.op, c.tau, c.nu_bulk), false};
    } else {
        cfg.params["omega"] = md::ParamValue{{1.0 / c.tau}, false};
    }
    if (c.force && !c.force_field) cfg.params["body_force"] = md::ParamValue{{c.body_force[0], c.body_force[1], c.body_force[2]}, false};
    return cfg;
}

inline std::string& tier_ref() {
    static std::string t = "l3";
    return t;
}

inline std::optional<Variant>& variant_override() {
    static std::optional<Variant> v;
    return v;
}
inline CaseConfig with_override(CaseConfig c) {
    if (variant_override() && c.box[0] < 256 && c.box[1] < 256 && c.box[2] < 256) c.variant = *variant_override();
    return c;
}

class Program {
public:
    explicit Program(const CaseConfig& c) : cfg_(with_override(c)), built_(sm::build_model(be::test_device(), modules(), l3_config(cfg_))) { announce(); }
    std::unique_ptr<sm::Driver> driver() {
        sm::DriverOptions opt;
        opt.health_interval = cfg_.health ? 10000u : 0u;
        sm::Schedule s = sm::make_schedule(sm::program_graph(modules(), built_.config), sm::ScheduleOptions{});
        sm::bind_kernels(s, built_.source);
        return std::make_unique<sm::Driver>(be::test_device(), built_, std::move(s), opt);
    }
    sm::BuiltModel& built() { return built_; }
    static void announce() {
        static const bool done = [] {
            const be::DeviceInfo& i = be::test_device().info();
            std::printf("[l3] device: %s | driver %s | platform %s | is_cpu %d\n", i.name.c_str(), i.driver.c_str(), i.platform.c_str(), i.is_cpu ? 1 : 0);
            return true;
        }();
        (void)done;
    }
    const CaseConfig& config() const { return cfg_; }

private:
    CaseConfig cfg_;
    sm::BuiltModel built_;
};

struct Init {
    std::vector<std::uint8_t> kind;
    std::vector<std::uint8_t> user;
    std::vector<float> rho, u;
    int dim = 2;
    std::size_t cells() const { return kind.size(); }
};
inline Init make_init(Lat lat, std::size_t cells, float rho0 = 1.0f) {
    Init s;
    s.dim = dim_of(lat);
    s.kind.assign(cells, 0);
    s.user.assign(cells, 0);
    s.rho.assign(cells, rho0);
    s.u.assign(static_cast<std::size_t>(s.dim) * cells, 0.0f);
    return s;
}
inline void load(sm::Driver& d, const sm::BuiltModel& built, const Init& s) {
    turbolbm_m09b::State st(s.cells());
    const md::BitGroup* kind = built.registry.celltypes.find("kind");
    const std::uint32_t wall = kind->code("wall");
    const std::uint32_t moving = s.kind.empty() ? 0u : (std::find(s.kind.begin(), s.kind.end(), std::uint8_t{2}) != s.kind.end() ? kind->code("moving_wall") : 0u);
    for (std::size_t n = 0; n < s.cells(); ++n) st.celltype[n] = s.kind[n] == 0 ? 0u : (s.kind[n] == 1 ? wall : moving);
    if (std::any_of(s.user.begin(), s.user.end(), [](std::uint8_t g) { return g != 0; })) {
        const md::BitGroup* user = built.registry.celltypes.find("user");
        REQUIRE(user != nullptr);
        for (std::size_t n = 0; n < s.cells(); ++n)
            if (s.user[n] != 0) st.celltype[n] |= user->code("u" + std::to_string(s.user[n]));
    }
    st.rho = s.rho;
    st.u = s.u;
    turbolbm_m09b::load_state(d, built, st);
}

inline void load_consuming(sm::Driver& d, const sm::BuiltModel& built, Init&& s) {
    turbolbm_m09b::State st(0);
    const md::BitGroup* kind = built.registry.celltypes.find("kind");
    const std::uint32_t wall = kind->code("wall");
    const std::uint32_t moving = std::find(s.kind.begin(), s.kind.end(), std::uint8_t{2}) != s.kind.end() ? kind->code("moving_wall") : 0u;
    const md::BitGroup* user = built.registry.celltypes.find("user");
    std::uint32_t ucode[4] = {0, 0, 0, 0};
    if (user != nullptr)
        for (std::uint32_t g = 1; g <= 3; ++g) ucode[g] = user->code("u" + std::to_string(g));
    if (std::any_of(s.user.begin(), s.user.end(), [](std::uint8_t g) { return g != 0; })) REQUIRE(user != nullptr);
    st.celltype.assign(s.cells(), 0u);
    for (std::size_t n = 0; n < s.cells(); ++n) {
        std::uint32_t w = s.kind[n] == 0 ? 0u : (s.kind[n] == 1 ? wall : moving);
        if (s.user[n] != 0) w |= ucode[s.user[n]];
        st.celltype[n] = w;
    }
    std::vector<std::uint8_t>().swap(s.kind);
    std::vector<std::uint8_t>().swap(s.user);
    st.rho = std::move(s.rho);
    st.u = std::move(s.u);
    turbolbm_m09b::load_state(d, built, st);
}

inline double ceil2(double x) {
    if (!(x > 0.0)) return x;
    int e = static_cast<int>(std::floor(std::log10(x)));
    double scale = std::pow(10.0, 1 - e);
    double v = x * scale;
    if (v >= 100.0) {
        ++e;
        scale = std::pow(10.0, 1 - e);
        v = x * scale;
    }
    return std::ceil(v * (1.0 - 1e-12)) / scale;
}

struct Frozen {
    double threshold = 0.0;
    std::optional<double> baseline, low;
    std::string source, kind;
    std::optional<double> reference_spec, published, designer;
    double factor = 0.0;
    std::string variant, device, reason;
};
struct Provenance {
    std::string device, driver, platform, date, commit, preset, variant;
};

inline toml::table parse_frozen_text(const std::string& text) {
    try {
        return toml::parse(text);
    } catch (const toml::parse_error& e) {
        throw turbolbm::Error(turbolbm::ErrorKind::InvalidArgument, std::string("frozen.toml: ") + std::string(e.description()));
    }
}
inline std::string frozen_path_for(const std::optional<std::string>& env) {
    if (env && !env->empty()) return *env;
    return (std::filesystem::path(TURBOLBM_SOURCE_DIR) / "tests" / "l3" / "data" / "frozen.toml").string();
}
inline std::optional<std::string> env_frozen() {
    std::string v;
#ifdef _MSC_VER
    char* env = nullptr;
    std::size_t len = 0;
    if (_dupenv_s(&env, &len, "TURBOLBM_L3_FROZEN") == 0 && env != nullptr) {
        v = env;
        std::free(env);
    }
#else
    if (const char* env = std::getenv("TURBOLBM_L3_FROZEN")) v = env;
#endif
    if (v.empty()) return std::nullopt;
    return v;
}
inline std::string frozen_path() { return frozen_path_for(env_frozen()); }
inline const toml::table& frozen_table() {
    static const toml::table t = [] {
        std::ifstream in(frozen_path(), std::ios::binary);
        if (!in) throw turbolbm::Error(turbolbm::ErrorKind::InvalidArgument, "frozen.toml: cannot open " + frozen_path());
        const std::string text((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
        return parse_frozen_text(text);
    }();
    return t;
}
inline Frozen frozen_from(const toml::table& root, std::string_view key) {
    const toml::table* t = root.get_as<toml::table>(key);
    if (t == nullptr) throw turbolbm::Error(turbolbm::ErrorKind::InvalidArgument, "frozen.toml: the key \"" + std::string(key) + "\" is missing");
    const auto num = [&](std::string_view f) -> std::optional<double> {
        const toml::node* n = t->get(f);
        return n == nullptr ? std::nullopt : n->value<double>();
    };
    const auto str = [&](std::string_view f) -> std::string {
        const toml::node* n = t->get(f);
        const std::optional<std::string> v = n == nullptr ? std::nullopt : n->value<std::string>();
        if (!v) throw turbolbm::Error(turbolbm::ErrorKind::InvalidArgument, "frozen.toml: the key \"" + std::string(key) + "\" has no string field " + std::string(f));
        return *v;
    };
    Frozen f;
    const std::optional<double> thr = num("threshold");
    if (!thr) throw turbolbm::Error(turbolbm::ErrorKind::InvalidArgument, "frozen.toml: the key \"" + std::string(key) + "\" has no number field threshold");
    f.threshold = *thr;
    f.baseline = num("baseline");
    f.low = num("low");
    f.reference_spec = num("reference_spec");
    f.published = num("published");
    f.designer = num("designer");
    f.factor = num("factor").value_or(0.0);
    const auto opt_str = [&](std::string_view fld) -> std::string {
        const toml::node* n = t->get(fld);
        return n == nullptr ? std::string() : n->value<std::string>().value_or(std::string());
    };
    f.variant = opt_str("variant");
    f.device = opt_str("device");
    f.reason = opt_str("reason");
    f.source = str("source");
    f.kind = str("kind");
    return f;
}
inline Frozen frozen(std::string_view key) { return frozen_from(frozen_table(), key); }
inline std::optional<double> run_baseline(std::string_view rk) {
    const toml::table* t = frozen_table().get_as<toml::table>("baseline");
    if (t == nullptr) return std::nullopt;
    const toml::node* n = t->get(rk);
    return n == nullptr ? std::nullopt : n->value<double>();
}
inline Provenance frozen_provenance() {
    const toml::table* t = frozen_table().get_as<toml::table>("provenance");
    if (t == nullptr) throw turbolbm::Error(turbolbm::ErrorKind::InvalidArgument, "frozen.toml: the table [provenance] is missing");
    const auto s = [&](std::string_view f) {
        const toml::node* n = t->get(f);
        const std::optional<std::string> v = n == nullptr ? std::nullopt : n->value<std::string>();
        if (!v) throw turbolbm::Error(turbolbm::ErrorKind::InvalidArgument, "frozen.toml: [provenance] has no string field " + std::string(f));
        return *v;
    };
    return Provenance{s("device"), s("driver"), s("platform"), s("date"), s("commit"), s("preset"), s("variant")};
}
inline Provenance provenance_of(std::string_view key) {
    Provenance p = frozen_provenance();
    const Frozen f = frozen(key);
    if (!f.variant.empty()) p.variant = f.variant;
    if (!f.device.empty()) p.device = f.device;
    return p;
}
inline bool same_device_as_frozen(be::Device& d, std::string_view key = {}) {
    const Provenance p = key.empty() ? frozen_provenance() : provenance_of(key);
    return !p.device.empty() && d.info().name == p.device && d.info().driver == p.driver;
}
inline std::string run_key(const std::string& case_name, const std::string& lattice, const std::string& op, double tau, const std::string& extra = {}) {
    char buf[40];
    std::snprintf(buf, sizeof buf, "tau%.6g", tau);
    return case_name + "/" + lattice + "/" + op + "/" + buf + (extra.empty() ? "" : "/" + extra);
}
inline void require_gpu(be::Device& d) {
    if (d.info().is_cpu) FAIL("L3 full and freeze tiers run on a GPU");
}

inline std::string join(const std::set<std::string>& s) {
    std::string r;
    for (const std::string& x : s) r += (r.empty() ? "" : " ") + x;
    return r.empty() ? "(none)" : r;
}
inline void check_warnings(const sm::Driver& d, const std::set<std::string>& expected) {
    std::set<std::string> got;
    std::string texts;
    for (const sm::Warning& w : d.warning_records()) {
        got.insert(w.requirement);
        texts += "\n  " + w.text;
    }
    INFO("expected warnings " << join(expected) << ", got " << join(got) << texts);
    CHECK(got == expected);
}

struct Rec {
    std::string key, run_key, store;
    double value;
};
struct Recorder {
    std::vector<Rec> rows;
};
inline Recorder*& recorder() {
    static Recorder* r = nullptr;
    return r;
}
inline void report_value(const std::string& key, const std::string& rk, const std::string& store, double v) {
    if (recorder() != nullptr) recorder()->rows.push_back({key, rk, store, v});
}

inline void judge(const std::string& label, const std::string& rk, double measured, const Frozen& f, bool gate, const std::string& frozen_key = {}) {
    const std::optional<double> base = run_baseline(rk).has_value() ? run_baseline(rk) : f.baseline;
    char buf[160];
    std::snprintf(buf, sizeof buf, "] E = %.5g (threshold %.5g, source ", measured, f.threshold);
    std::string line = "[" + label + buf + f.source;
    if (f.designer) {
        std::snprintf(buf, sizeof buf, ", designer %.5g", *f.designer);
        line += buf;
    }
    std::snprintf(buf, sizeof buf, "; margin %.3g", f.threshold / measured);
    line += buf;
    if (base) {
        std::snprintf(buf, sizeof buf, "; ratio to baseline %.4g", measured / *base);
        line += buf;
    }
    MESSAGE(line << ")");
    if (recorder() != nullptr) {
        recorder()->rows.push_back({frozen_key, rk, "f32", measured});
        return;
    }
    if (!gate) return;
    CHECK(std::isfinite(measured));
    CHECK(measured <= f.threshold);
    if (base && same_device_as_frozen(be::test_device(), frozen_key)) CHECK(measured <= 1.2 * *base);
}

inline double vector_error(const std::vector<float>& u, std::size_t N, int dim, const std::vector<std::size_t>& cells, const std::vector<std::array<double, 3>>& ua) {
    double num = 0.0, den = 0.0;
    for (std::size_t i = 0; i < cells.size(); ++i)
        for (int a = 0; a < dim; ++a) {
            const double d = static_cast<double>(u[static_cast<std::size_t>(a) * N + cells[i]]) - ua[i][static_cast<std::size_t>(a)];
            num += d * d;
            den += ua[i][static_cast<std::size_t>(a)] * ua[i][static_cast<std::size_t>(a)];
        }
    return std::sqrt(num / den);
}
inline double magnitude_error(const std::vector<float>& u, std::size_t N, int dim, const std::vector<std::size_t>& cells, const std::vector<double>& ua) {
    double num = 0.0, den = 0.0;
    for (std::size_t i = 0; i < cells.size(); ++i) {
        double m2 = 0.0;
        for (int a = 0; a < dim; ++a) {
            const double c = static_cast<double>(u[static_cast<std::size_t>(a) * N + cells[i]]);
            m2 += c * c;
        }
        const double d = std::sqrt(m2) - ua[i];
        num += d * d;
        den += ua[i] * ua[i];
    }
    return std::sqrt(num / den);
}

struct PoisCase {
    std::vector<std::size_t> cells;
    std::vector<double> ua;
    std::uint64_t limit = 0;
};
struct PoisRun {
    double E = 1.0;
    std::uint64_t steps = 0;
    bool criterion = false;
    std::vector<std::array<double, 2>> history;
    std::vector<float> u;
    double seconds = 0.0;
};
inline PoisRun run_protocol(sm::Driver& d, const PoisCase& p, int dim, std::size_t N) {
    PoisRun r;
    r.history.push_back({0.0, 1.0});
    const auto t0 = std::chrono::steady_clock::now();
    double prev = 1.0;
    while (r.steps < p.limit) {
        const std::uint64_t n = std::min<std::uint64_t>(1000, p.limit - r.steps);
        d.run(n, "lean");
        r.steps += n;
        r.u = turbolbm_m09b::floats_of(d.read("u"));
        r.E = magnitude_error(r.u, N, dim, p.cells, p.ua);
        r.history.push_back({static_cast<double>(r.steps), r.E});
        if (!std::isfinite(r.E)) break;
        if (std::fabs(r.E - prev) <= 1e-6 * r.E) {
            r.criterion = true;
            break;
        }
        prev = r.E;
    }
    r.seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    return r;
}
inline std::uint64_t step_limit(double R, double nu) { return static_cast<std::uint64_t>(std::llround(20.0 * (2.0 * R) * (2.0 * R) / nu)); }

inline PoisCase channel_case(std::uint32_t R, double f, double nu, double axis_shift = 0.0) {
    PoisCase p;
    for (std::uint32_t j = 1; j <= 2 * R; ++j) {
        const double y = static_cast<double>(j) - static_cast<double>(R) - 0.5 + axis_shift;
        p.cells.push_back(j);
        p.ua.push_back(f / (2.0 * nu) * (static_cast<double>(R) * R - y * y));
    }
    p.limit = step_limit(R, nu);
    return p;
}
inline PoisCase pipe_case(std::uint32_t R, double f, double nu) {
    PoisCase p;
    const std::uint32_t n = 2 * R + 2;
    const std::vector<std::uint8_t> mask = turbolbm_geom::pipe_3d(R, 1);
    for (std::uint32_t k = 0; k < n; ++k)
        for (std::uint32_t j = 0; j < n; ++j) {
            const std::size_t c = static_cast<std::size_t>(j) + static_cast<std::size_t>(n) * k;
            if (mask[c]) continue;
            const double dy = static_cast<double>(j) - R - 0.5, dz = static_cast<double>(k) - R - 0.5;
            p.cells.push_back(c);
            p.ua.push_back(f / (4.0 * nu) * (static_cast<double>(R) * R - dy * dy - dz * dz));
        }
    p.limit = step_limit(R, nu);
    return p;
}

inline std::string device_slug() {
    std::string s;
    for (const char c : be::test_device().info().name) {
        if (std::isalnum(static_cast<unsigned char>(c))) s += static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
        else if (!s.empty() && s.back() != '_') s += '_';
    }
    while (!s.empty() && s.back() == '_') s.pop_back();
    return s;
}
inline std::filesystem::path output_dir(const std::string& case_name, const std::string& tier) {
    const std::filesystem::path d = turbolbm_m08::output_dir("m113_" + case_name) / (tier + "_" + device_slug());
    std::filesystem::create_directories(d);
    return d;
}

constexpr std::size_t kPerStepReadMaxCells = 4096;
inline std::vector<std::vector<float>> run_reading_each_step(sm::Driver& d, const sm::BuiltModel& built, std::uint64_t steps, std::string_view set = "f") {
    const std::array<std::uint32_t, 3>& o = built.config.block.owned;
    const std::size_t cells = static_cast<std::size_t>(o[0]) * o[1] * o[2];
    if (cells > kPerStepReadMaxCells)
        throw turbolbm::Error(turbolbm::ErrorKind::InvalidArgument, "run_reading_each_step: a read of a view after every step is allowed only on grids of at most 4096 cells ; this grid has " + std::to_string(cells));
    std::vector<std::vector<float>> out;
    out.reserve(steps);
    for (std::uint64_t i = 0; i < steps; ++i) {
        d.run(1, "lean");
        out.push_back(d.incoming(set));
    }
    return out;
}
using turbolbm_l2::TextCsv;
using turbolbm_m09b::Csv17;

}
