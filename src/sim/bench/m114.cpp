#include <algorithm>
#include <bit>
#include <chrono>
#include <cmath>
#include <cstring>
#include <iostream>
#include <limits>
#include <random>

#include "backend/cache.hpp"
#include "base/error.hpp"
#include "model/collision/mrt.hpp"
#include "model/lattice/lattice.hpp"
#include "model/registry/sparse.hpp"
#include "sim/bench/m114_internal.hpp"

namespace turbolbm::sim::bench {

namespace detail {

namespace {

namespace be = turbolbm::backend;
namespace md = turbolbm::model;
using Clock = std::chrono::steady_clock;

constexpr std::uint64_t kMiB = 1048576ull;

struct Usage : std::runtime_error {
    using std::runtime_error::runtime_error;
};

struct Args {
    Options o;
    RunExtras ex;
    std::array<std::uint32_t, 3> box{32, 32, 32};
    std::string sub, device, case_name = "parity_f32", modules;
    fs::path out;
    std::uint64_t calls = 0, steps = 0, warmup = 0, reps = 0, seed = 20261119ull;
    std::uint64_t max_ahead = 256, event_stride = 64, inject_step = 20;
    std::vector<std::uint32_t> groups{256};
    bool view = false;
    const CaseSpec* spec = nullptr;
};

std::uint64_t whole(const std::string& key, const std::string& t, std::uint64_t lo) {
    std::uint64_t v = 0;
    if (t.empty() || t.size() > 12) throw Usage("--" + key + ": '" + t + "' is not a whole number");
    for (const char c : t) {
        if (c < '0' || c > '9') throw Usage("--" + key + ": '" + t + "' is not a whole number");
        v = v * 10 + static_cast<std::uint64_t>(c - '0');
    }
    if (v < lo) throw Usage("--" + key + ": must be at least " + std::to_string(lo));
    return v;
}

std::uint64_t whole_opt(const Options& o, const std::string& key, std::uint64_t def, std::uint64_t lo = 1) { return o.has(key) ? whole(key, o.get(key), lo) : def; }

Args parse_device_args(std::span<const std::string> args, const std::vector<const char*>& own) {
    Args a;
    std::vector<const char*> allowed = {"device", "out", "case", "lattice", "operator", "tau", "box", "variant", "geometry", "body-select", "modules-extra", "modules", "nvidia-smi", "cache-dir", "busy-looks", "force-pass"};
    allowed.insert(allowed.end(), own.begin(), own.end());
    Options& o = a.o;
    for (std::size_t i = 1; i < args.size(); i += 2) {
        const std::string& s = args[i];
        if (s.size() < 3 || s[0] != '-' || s[1] != '-') throw Usage("unexpected argument '" + s + "'");
        const std::string name = s.substr(2);
        if (std::find_if(allowed.begin(), allowed.end(), [&](const char* k) { return name == k; }) == allowed.end()) throw Usage("unknown option '" + s + "'");
        if (i + 1 >= args.size()) throw Usage("option '" + s + "' needs a value");
        o.kv[name] = args[i + 1];
    }
    a.sub = args[0];
    if (!o.has("device") || !o.has("out")) throw Usage("--device and --out are required");
    a.device = o.get("device");
    a.out = o.get("out");
    a.modules = o.get("modules");
    const std::string case_name = o.get("case", a.case_name);
    a.spec = find_case_spec(case_name);
    if (a.spec == nullptr) throw Usage("--case: '" + case_name + "' is not a case of the harness");
    a.case_name = case_name;
    std::map<std::string, std::string> kv = extras_kv(o);
    std::string test_variant;
    if (a.sub == "guard" && kv.count("variant")) {
        const std::vector<std::string> tv = test_variant_names();
        if (std::find(tv.begin(), tv.end(), kv["variant"]) != tv.end()) {
            test_variant = kv["variant"];
            kv.erase("variant");
        }
    }
    if (a.sub == "health-delay") {
        std::string& m = kv["modules-extra"];
        if (m.find("observe.health") == std::string::npos) m += (m.empty() ? "" : ",") + std::string("observe.health");
        if (!kv.count("health-interval")) kv["health-interval"] = "10";
    }
    try {
        a.ex = parse_run_extras(kv);
    } catch (const Error& e) {
        throw Usage(e.what());
    }
    if (!test_variant.empty()) a.ex.variant = test_variant;
    if (a.ex.force_pass.empty()) a.ex.force_pass = a.sub == "forces" ? "wall" : "full";
    if (a.sub == "guard") a.ex.schedule = "make";
    if (a.sub == "forces") {
        if (!o.has("geometry")) a.ex.geometry = Geometry{"ball", 1, 4};
        else if (a.ex.geometry.kind != "ball" && a.ex.geometry.kind != "balls") throw Usage("--geometry: a force call needs bodies (ball:R or balls:K:R)");
    }
    if (a.sub == "sums" && std::find(a.ex.modules_extra.begin(), a.ex.modules_extra.end(), "observe.sums") == a.ex.modules_extra.end()) a.ex.modules_extra.push_back("observe.sums");
    a.box = resolve_box(a.ex, 32);
    a.calls = whole_opt(o, "calls", a.sub == "lookup" ? 1000000 : 20, a.sub == "memo" ? 2 : 1);
    a.steps = whole_opt(o, "steps", a.sub == "guard" ? 200 : (a.sub == "health-delay" ? 400 : 100));
    a.warmup = whole_opt(o, "warmup", 10, 0);
    a.reps = whole_opt(o, "reps", 5);
    a.seed = whole_opt(o, "seed", 20261119ull, 0);
    a.max_ahead = whole_opt(o, "max-ahead", 256);
    a.event_stride = whole_opt(o, "event-stride", 64);
    a.inject_step = whole_opt(o, "inject-step", 20);
    if (a.sub == "health-delay") {
        if (*a.ex.health_interval == 0) throw Usage("--health-interval: an interval of 0 never checks inside run");
        if (a.steps <= a.inject_step) throw Usage("--steps must be above --inject-step");
    }
    if (o.has("view")) {
        if (o.get("view") != "0" && o.get("view") != "1") throw Usage("--view: '" + o.get("view") + "' is not 0 or 1");
        a.view = o.get("view") == "1";
    }
    if (o.has("reduce-work-group")) {
        a.groups.clear();
        for (const std::string& t : split(o.get("reduce-work-group"), ',')) {
            const std::uint64_t v = whole("reduce-work-group", t, 1);
            if (v > 256 || (v & (v - 1)) != 0) throw Usage("--reduce-work-group: '" + t + "' is not a power of two from 1 to 256 (ARCH-33)");
            a.groups.push_back(static_cast<std::uint32_t>(v));
        }
    }
    return a;
}

struct Session {
    std::unique_ptr<be::Device> dev;
    be::DeviceInfo info;
    std::string smi, invocation, commit, version;
    fs::path out;
    std::unique_ptr<md::ModuleRegistry> reg;
    std::optional<std::uint64_t> free_bytes;
    std::string free_source = "unavailable";
    fs::path file() const { return out / "m114.jsonl"; }
};

Session open_session(const Args& a, const Defaults& defs) {
    Session s;
    const std::string want = lower(a.device);
    const std::vector<be::DeviceInfo> all = be::enumerate();
    const be::DeviceInfo* pick = nullptr;
    for (const be::DeviceInfo& d : all)
        if (pick == nullptr && lower(d.name).find(want) != std::string::npos) pick = &d;
    if (pick == nullptr) throw Error(ErrorKind::InvalidArgument, "no device name contains '" + a.device + "'; try turbolbm_bench list-devices");
    s.info = *pick;
    s.dev = be::Device::open(*pick);
    s.out = a.out;
    s.smi = find_nvidia_smi(a.o.get("nvidia-smi"));
    s.invocation = new_invocation_id();
    s.commit = git_commit(defs.repo_dir, s.out);
    s.version = turbolbm_version(defs.repo_dir);
    fs::create_directories(s.out);
    s.reg = std::make_unique<md::ModuleRegistry>();
    s.reg->load_tree(a.modules.empty() ? defs.modules_dir : fs::path(a.modules));
    if (!a.ex.cache_dir.empty()) be::set_cache_dir(a.ex.cache_dir);
    return s;
}

Json record(const Session& s, const Args& a, const std::string& status) {
    Json r = Json::object();
    r["schema"] = "turbolbm-m114/1";
    r["sub"] = a.sub;
    r["status"] = status;
    r["utc"] = utc_now();
    r["invocation_id"] = s.invocation;
    r["device"] = device_json(s.info);
    Json b = Json::object();
    b["turbolbm_version"] = s.version;
    b["git_commit"] = s.commit;
    b["compiler"] = compiler_text();
    b["from_cache"] = false;
    b["cache_state"] = "cold";
    b["cuda_cache_disable"] = env_value("CUDA_CACHE_DISABLE");
    r["build"] = b;
    Json c = Json::object();
    c["lattice"] = a.ex.lattice;
    c["operator"] = a.ex.op;
    Json box = Json::array();
    for (const std::uint32_t v : a.box) box.push_back(v);
    c["box"] = box;
    c["variant"] = a.ex.variant;
    c["geometry"] = geometry_text(a.ex.geometry);
    c["body_select"] = a.ex.body_select;
    c["force_pass"] = a.ex.force_pass;
    c["schedule"] = a.ex.schedule;
    c["case"] = a.case_name;
    c["omega"] = omega_of(a.ex);
    r["config"] = c;
    r["result"] = Json::object();
    return r;
}

void set_build(Json& r, const BuiltModel& built) {
    r["build"]["from_cache"] = built.program->from_cache();
    r["build"]["cache_state"] = built.program->from_cache() ? "warm" : "cold";
}

void write_record(const Session& s, const Json& r) { append_text_file(s.file(), r.dump() + "\n"); }

bool check_busy(Session& s, const Args& a, std::uint64_t need) {
    const std::string reason = busy_reason(s.info, s.smi, need, a.ex.busy_looks, s.free_bytes, s.free_source);
    if (reason.empty()) return true;
    std::cerr << "turbolbm_m114: refused (device busy or short of memory): " << reason << "\n";
    Json r = record(s, a, "refused");
    r["refused_kind"] = refused_kind_of(reason);
    r["reason"] = reason;
    write_record(s, r);
    return false;
}

md::ModelConfig config_of(const Args& a) { return make_config_ext(*a.spec, a.ex, a.box, md::LaunchShape::linear); }

std::unique_ptr<Driver> new_driver(Session& s, BuiltModel& built, const Args& a, const GeometryState& geo, DriverOptions dopt = {}) {
    auto drv = std::make_unique<Driver>(*s.dev, built, schedule_ext(built, *s.reg, a.ex), dopt);
    load_geometry(*drv, built, geo);
    return drv;
}

double seconds_since(Clock::time_point t0) { return std::chrono::duration<double>(Clock::now() - t0).count(); }

std::uint64_t moved(const be::TransferStats& before, const be::TransferStats& after) {
    return (after.to_device_bytes - before.to_device_bytes) + (after.to_host_bytes - before.to_host_bytes) + (after.copies_bytes - before.copies_bytes) + (after.map_bytes - before.map_bytes);
}

void check_bytes(const std::string& what, std::uint64_t expected, std::uint64_t measured) {
    if (expected != measured) throw Error(ErrorKind::Device, what + ": the bytes moved are " + std::to_string(measured) + ", the design value is " + std::to_string(expected) + " bytes (Method 5)");
}

double step_seconds(Session& s, Driver& d, const std::string& cls, std::uint64_t warm, std::uint64_t steps) {
    const be::TransferStats before = s.dev->transfer_stats();
    d.run(warm, cls);
    d.finish();
    d.run(steps, cls);
    const double wall = d.finish().wall_seconds;
    check_bytes("the timed steps", 0, moved(before, s.dev->transfer_stats()));
    return wall / static_cast<double>(steps);
}

double median_of(const std::vector<double>& v) { return stats(v).median; }

std::string hex8(std::uint32_t v) {
    static const char* d = "0123456789abcdef";
    std::string s(8, '0');
    for (int i = 0; i < 8; ++i) s[static_cast<std::size_t>(7 - i)] = d[(v >> (4 * i)) & 0xFu];
    return s;
}

int run_lookup(Session& s, const Args& a) {
    BuiltModel built = build_ext(*s.dev, *s.reg, config_of(a), a.ex);
    if (!check_busy(s, a, built.registry.fields.footprint_bytes() + 256 * kMiB)) return 3;
    const GeometryState geo = make_geometry_state(built, a.ex, a.box, a.spec->walls);
    std::unique_ptr<Driver> drv = new_driver(s, built, a, geo);
    drv->setup();
    drv->finish();
    const Schedule sched = schedule_ext(built, *s.reg, a.ex);
    std::string kernel_name;
    for (const ScheduledPass& p : sched.step_class(a.spec->flavour).passes)
        for (const md::KernelInfo& k : built.source.kernels)
            if (k.name == p.kernel && k.role == md::KernelRole::fused) kernel_name = p.kernel;
    if (kernel_name.empty()) throw Error(ErrorKind::Internal, "the step class has no fused pass");
    std::vector<std::pair<std::string, bool>> per_step;
    for (const md::KernelInfo& k : built.source.kernels)
        if (k.name == kernel_name)
            for (const md::KernelArg& arg : k.args) {
                if (arg.src.kind == md::ArgSource::Kind::parity) per_step.emplace_back(arg.name, false);
                if (arg.src.kind == md::ArgSource::Kind::step) per_step.emplace_back(arg.name, true);
            }
    if (per_step.empty()) throw Error(ErrorKind::Internal, "the fused kernel has no argument that the driver sets per step");
    be::Kernel& k = built.program->kernel(kernel_name);
    const Clock::time_point t0 = Clock::now();
    for (std::uint64_t i = 0; i < a.calls; ++i) {
        const auto& [name, is_step] = per_step[static_cast<std::size_t>(i % per_step.size())];
        if (is_step) k.set(name, static_cast<std::uint64_t>(i));
        else k.set(name, static_cast<std::uint32_t>(i & 1u));
    }
    const double lookup_s = seconds_since(t0);
    drv->run(a.warmup, a.spec->flavour);
    drv->finish();
    drv->run(a.steps, a.spec->flavour);
    const RunStats rs = drv->finish();
    Json r = record(s, a, "ok");
    set_build(r, built);
    Json& x = r["result"];
    const double ns = lookup_s / static_cast<double>(a.calls) * 1e9;
    const double host_step = rs.host_seconds / static_cast<double>(a.steps);
    const double lookup_step = static_cast<double>(per_step.size()) * ns * 1e-9;
    x["calls"] = a.calls;
    x["steps"] = a.steps;
    x["ns_per_call"] = ns;
    x["args_set_per_step"] = static_cast<std::uint64_t>(per_step.size());
    Json counted = Json::array();
    for (const auto& n : per_step) counted.push_back(n.first);
    x["args_counted"] = counted;
    x["lookup_s_per_step"] = lookup_step;
    x["host_s_per_step"] = host_step;
    x["lookup_fraction"] = lookup_step / host_step;
    write_record(s, r);
    return 0;
}

int run_sums(Session& s, const Args& a) {
    BuiltModel built = build_ext(*s.dev, *s.reg, config_of(a), a.ex);
    if (!check_busy(s, a, built.registry.fields.footprint_bytes() + 256 * kMiB)) return 3;
    const GeometryState geo = make_geometry_state(built, a.ex, a.box, a.spec->walls);
    const std::string cls = a.spec->flavour;
    const std::uint64_t expected = a.ex.expect_bytes ? *a.ex.expect_bytes : 96;
    Json groups = Json::array();
    double step_s = 0.0, view_s = 0.0;
    std::uint64_t bytes_per_sum = 0;
    for (std::size_t g = 0; g < a.groups.size(); ++g) {
        DriverOptions dopt;
        dopt.reduce_work_group = a.groups[g];
        std::unique_ptr<Driver> drv = new_driver(s, built, a, geo, dopt);
        drv->setup();
        drv->finish();
        const double step = step_seconds(s, *drv, cls, 10, 100);
        if (g == 0) step_s = step;
        std::vector<double> t;
        for (std::uint64_t i = 0; i < a.calls; ++i) {
            drv->finish();
            const be::TransferStats before = s.dev->transfer_stats();
            const Clock::time_point t0 = Clock::now();
            (void)drv->sum_incoming("f");
            t.push_back(seconds_since(t0));
            const be::TransferStats after = s.dev->transfer_stats();
            check_bytes("sum_incoming call " + std::to_string(i), expected, moved(before, after));
            if (g == 0 && i == 0) bytes_per_sum = after.to_host_bytes - before.to_host_bytes;
        }
        Json e = Json::object();
        e["work_group"] = a.groups[g];
        e["median_s"] = median_of(t);
        e["calls"] = a.calls;
        groups.push_back(e);
        if (g == 0 && a.view) {
            std::vector<double> v;
            for (std::uint64_t i = 0; i < a.calls; ++i) {
                drv->finish();
                const Clock::time_point t0 = Clock::now();
                (void)drv->incoming("f");
                v.push_back(seconds_since(t0));
            }
            view_s = median_of(v);
        }
    }
    Json r = record(s, a, "ok");
    set_build(r, built);
    Json& x = r["result"];
    x["calls"] = a.calls;
    x["step_s"] = step_s;
    x["by_work_group"] = groups;
    x["view_median_s"] = a.view ? Json(view_s) : Json();
    x["to_host_bytes_per_sum"] = bytes_per_sum;
    x["expected_to_host_bytes_per_sum"] = expected;
    x["bytes_match"] = true;
    write_record(s, r);
    return 0;
}

int run_forces(Session& s, const Args& a) {
    BuiltModel built = build_ext(*s.dev, *s.reg, config_of(a), a.ex);
    if (!check_busy(s, a, built.registry.fields.footprint_bytes() + 256 * kMiB)) return 3;
    const GeometryState geo = make_geometry_state(built, a.ex, a.box, a.spec->walls);
    std::unique_ptr<Driver> drv = new_driver(s, built, a, geo);
    drv->setup();
    drv->finish();
    const double step = step_seconds(s, *drv, a.spec->flavour, 10, 100);
    const std::vector<ForceBody> bodies = geometry_bodies(a.ex.geometry, a.ex.body_select, a.box);
    const std::uint64_t expected = a.ex.expect_bytes ? *a.ex.expect_bytes : 224 * bodies.size();
    std::vector<double> t;
    std::uint64_t bytes = 0;
    if (a.ex.force_pass == "wall") (void)drv->forces("f", bodies);
    for (std::uint64_t i = 0; i < a.calls; ++i) {
        drv->finish();
        const be::TransferStats before = s.dev->transfer_stats();
        const Clock::time_point t0 = Clock::now();
        (void)drv->forces("f", bodies);
        t.push_back(seconds_since(t0));
        const be::TransferStats after = s.dev->transfer_stats();
        check_bytes("forces call " + std::to_string(i), expected, moved(before, after));
        if (i == 0) bytes = after.to_host_bytes - before.to_host_bytes;
    }
    const double med = median_of(t), per_body = med / static_cast<double>(bodies.size());
    Json r = record(s, a, "ok");
    set_build(r, built);
    Json& x = r["result"];
    x["bodies"] = static_cast<std::uint64_t>(bodies.size());
    x["calls"] = a.calls;
    x["median_s"] = med;
    x["per_body_s"] = per_body;
    x["step_s"] = step;
    x["fraction_of_step_per_body"] = per_body / step;
    x["to_host_bytes_per_call"] = bytes;
    x["expected_to_host_bytes_per_call"] = expected;
    x["bytes_match"] = true;
    write_record(s, r);
    return 0;
}

int run_change_cells(Session& s, const Args& a) {
    BuiltModel built = build_ext(*s.dev, *s.reg, config_of(a), a.ex);
    if (!check_busy(s, a, built.registry.fields.footprint_bytes() + 256 * kMiB)) return 3;
    const GeometryState geo = make_geometry_state(built, a.ex, a.box, a.spec->walls);
    std::unique_ptr<Driver> drv = new_driver(s, built, a, geo);
    drv->setup();
    drv->finish();
    const std::size_t w = md::elem_bytes(built.registry.celltypes.elem());
    std::vector<std::byte> ct(static_cast<std::size_t>(geo.cells()) * w, std::byte{0});
    for (std::size_t n = 0; n < geo.words.size(); ++n)
        if (geo.words[n] != 0) std::memcpy(&ct[n * w], &geo.words[n], w);
    std::vector<double> t;
    const be::TransferStats before = s.dev->transfer_stats();
    for (std::uint64_t i = 0; i < a.calls; ++i) {
        drv->finish();
        const Clock::time_point t0 = Clock::now();
        drv->change_cells(ct, {});
        drv->finish();
        t.push_back(seconds_since(t0));
    }
    const be::TransferStats after = s.dev->transfer_stats();
    const double n = static_cast<double>(a.calls);
    Json r = record(s, a, "ok");
    set_build(r, built);
    Json& x = r["result"];
    x["calls"] = a.calls;
    x["cells"] = geo.cells();
    x["median_s"] = median_of(t);
    Json tr = Json::object();
    tr["to_device_bytes"] = static_cast<double>(after.to_device_bytes - before.to_device_bytes) / n;
    tr["to_host_bytes"] = static_cast<double>(after.to_host_bytes - before.to_host_bytes) / n;
    tr["copies_bytes"] = static_cast<double>(after.copies_bytes - before.copies_bytes) / n;
    tr["maps"] = static_cast<double>(after.maps - before.maps) / n;
    tr["map_bytes"] = static_cast<double>(after.map_bytes - before.map_bytes) / n;
    x["transfers_per_call"] = tr;
    write_record(s, r);
    return 0;
}

int run_setup(Session& s, const Args& a) {
    BuiltModel built = build_ext(*s.dev, *s.reg, config_of(a), a.ex);
    if (!check_busy(s, a, built.registry.fields.footprint_bytes() + 256 * kMiB)) return 3;
    for (std::uint64_t rep = 0; rep < a.reps; ++rep) {
        const GeometryState geo = make_geometry_state(built, a.ex, a.box, a.spec->walls);
        std::unique_ptr<Driver> drv = new_driver(s, built, a, geo);
        drv->finish();
        const be::TransferStats before = s.dev->transfer_stats();
        const Clock::time_point t0 = Clock::now();
        drv->setup();
        const RunStats rs = drv->finish();
        const double setup_s = seconds_since(t0);
        const be::TransferStats after = s.dev->transfer_stats();
        Json r = record(s, a, "ok");
        set_build(r, built);
        Json& x = r["result"];
        x["rep"] = rep;
        x["cells"] = geo.cells();
        x["setup_s"] = setup_s;
        x["host_step_s"] = rs.host_seconds;
        x["to_device_bytes"] = after.to_device_bytes - before.to_device_bytes;
        x["to_host_bytes"] = after.to_host_bytes - before.to_host_bytes;
        write_record(s, r);
    }
    return 0;
}

int run_build(Session& s, const Args& a) {
    const md::ModelConfig cfg = config_of(a);
    const Clock::time_point t0 = Clock::now();
    BuiltModel built = build_ext(*s.dev, *s.reg, cfg, a.ex);
    const double seconds = seconds_since(t0);
    Json r = record(s, a, "ok");
    set_build(r, built);
    r["result"]["build_model_s"] = seconds;
    r["result"]["cache_key"] = built.program->cache_key();
    r["result"]["source_size"] = static_cast<std::uint64_t>(built.source.text.size());
    write_record(s, r);
    return 0;
}

struct Difference {
    bool equal = true;
    std::uint64_t index = 0;
    std::string field;
    std::uint32_t a = 0, b = 0;
};

Difference compare_words(const std::byte* x, std::size_t nx, const std::byte* y, std::size_t ny, std::uint64_t base) {
    Difference d;
    const std::size_t n = std::max(nx, ny);
    for (std::size_t w = 0; w * 4 < n; ++w) {
        std::uint32_t u = 0, v = 0;
        if (w * 4 < nx) std::memcpy(&u, x + w * 4, std::min<std::size_t>(4, nx - w * 4));
        if (w * 4 < ny) std::memcpy(&v, y + w * 4, std::min<std::size_t>(4, ny - w * 4));
        if (u != v) {
            d.equal = false;
            d.index = base + w;
            d.a = u;
            d.b = v;
            return d;
        }
    }
    return d;
}

Difference compare_floats(const std::vector<float>& x, const std::vector<float>& y) {
    return compare_words(reinterpret_cast<const std::byte*>(x.data()), x.size() * 4, reinterpret_cast<const std::byte*>(y.data()), y.size() * 4, 0);
}

Difference compare_bytes(const std::vector<std::byte>& x, const std::vector<std::byte>& y) { return compare_words(x.data(), x.size(), y.data(), y.size(), 0); }

Difference compare_states(const RawState& x, const RawState& y, const std::vector<std::string>& skip = {}) {
    Difference d;
    std::uint64_t base = 0;
    if (x.fields.size() != y.fields.size()) {
        d.equal = false;
        return d;
    }
    for (std::size_t i = 0; i < x.fields.size(); ++i) {
        if (std::find(skip.begin(), skip.end(), x.fields[i].first) != skip.end()) {
            base += (x.fields[i].second.size() + 3) / 4;
            continue;
        }
        const auto& fx = x.fields[i].second;
        const auto& fy = y.fields[i].second;
        d = compare_words(fx.data(), fx.size(), fy.data(), fy.size(), base);
        if (!d.equal) {
            d.field = x.fields[i].first;
            return d;
        }
        base += (std::max(fx.size(), fy.size()) + 3) / 4;
    }
    return d;
}

Difference compare_forces(const std::vector<ForceResult>& x, const std::vector<ForceResult>& y) {
    Difference d;
    if (x.size() != y.size()) {
        d.equal = false;
        return d;
    }
    for (std::size_t b = 0; b < x.size(); ++b) {
        for (std::size_t c = 0; c < 12; ++c)
            if (!(x[b].raw[c] == y[b].raw[c])) {
                d.equal = false;
                d.index = b * 13 + c;
                d.a = static_cast<std::uint32_t>(x[b].raw[c].lo());
                d.b = static_cast<std::uint32_t>(y[b].raw[c].lo());
                return d;
            }
        if (x[b].links != y[b].links) {
            d.equal = false;
            d.index = b * 13 + 12;
            d.a = static_cast<std::uint32_t>(x[b].links);
            d.b = static_cast<std::uint32_t>(y[b].links);
            return d;
        }
    }
    return d;
}

int run_guard(Session& s, const Args& a) {
    const md::ModelConfig cfg = config_of(a);
    RunExtras prod_ex = a.ex;
    prod_ex.variant = "production";
    BuiltModel prod = build_ext(*s.dev, *s.reg, cfg, prod_ex);
    BuiltModel var = build_ext(*s.dev, *s.reg, cfg, a.ex);
    if (!check_busy(s, a, 2 * prod.registry.fields.footprint_bytes() + 256 * kMiB)) return 3;

    GeometryState geo = make_geometry_state(prod, a.ex, a.box, a.spec->walls);
    const std::uint64_t cells = geo.cells();
    const int dim = turbolbm::lattice(a.ex.lattice).dim;
    if (geo.words.empty()) geo.words.assign(static_cast<std::size_t>(cells), 0u);
    if (geo.u.empty()) geo.u.assign(static_cast<std::size_t>(dim * cells), 0.0f);
    const std::uint32_t wall = kind_code(prod, "wall");
    std::mt19937 gen(static_cast<std::uint32_t>(a.seed));
    auto uniform = [&] { return (static_cast<double>(gen()) + 0.5) * (1.0 / 4294967296.0); };
    const double umax = 0.05 / std::sqrt(static_cast<double>(dim));
    for (std::uint64_t n = 0; n < cells; ++n) {
        const std::uint32_t y = static_cast<std::uint32_t>((n / a.box[0]) % a.box[1]);
        if (geo.words[static_cast<std::size_t>(n)] == 0u && y == 0) geo.words[static_cast<std::size_t>(n)] = wall;
        if (geo.words[static_cast<std::size_t>(n)] != 0u) continue;
        geo.rho[static_cast<std::size_t>(n)] = static_cast<float>(1.0 + 0.01 * (2.0 * uniform() - 1.0));
        for (int c = 0; c < dim; ++c) geo.u[static_cast<std::size_t>(c) * static_cast<std::size_t>(cells) + static_cast<std::size_t>(n)] = static_cast<float>(umax * (2.0 * uniform() - 1.0));
    }
    std::unique_ptr<Driver> da = new_driver(s, prod, a, geo);
    std::unique_ptr<Driver> db = new_driver(s, var, a, geo);
    const bool has_bodies = a.ex.geometry.kind == "ball" || a.ex.geometry.kind == "balls";
    const std::vector<ForceBody> bodies = has_bodies ? geometry_bodies(a.ex.geometry, a.ex.body_select, a.box) : std::vector<ForceBody>{};
    const std::string cls = a.spec->flavour;
    Json links = Json::array();
    Difference d_forces[3];
    auto forces_at = [&](int t) {
        const std::vector<ForceResult> fa = da->forces("f", bodies), fb = db->forces("f", bodies);
        d_forces[t] = compare_forces(fa, fb);
        Json l = Json::array();
        for (const ForceResult& f : fa) l.push_back(f.links);
        links.push_back(l);
    };
    da->setup();
    db->setup();
    if (has_bodies) forces_at(0);
    da->run(1, cls);
    db->run(1, cls);
    const Difference after_1 = compare_floats(da->incoming("f"), db->incoming("f"));
    const Difference rho_early = compare_bytes(da->read("rho"), db->read("rho"));
    if (has_bodies) forces_at(1);
    if (a.steps > 1) {
        da->run(a.steps - 1, cls);
        db->run(a.steps - 1, cls);
    }
    const Difference after_n = compare_floats(da->incoming("f"), db->incoming("f"));
    if (has_bodies) forces_at(2);
    const Difference state = compare_states(da->raw_state(), db->raw_state(), cfg.derived_outputs);
    Difference d_series;
    if (has_bodies) {
        ForceSeries fs;
        fs.set = "f";
        fs.bodies = bodies;
        fs.every = 1;
        fs.flush = 1;
        const std::size_t ia = da->add_force_series(fs), ib = db->add_force_series(fs);
        da->run(1, cls);
        db->run(1, cls);
        d_series = compare_forces(da->take_force_series(ia), db->take_force_series(ib));
        da->remove_force_series(ia);
        db->remove_force_series(ib);
    }
    da->run(1, cls);
    db->run(1, cls);
    Difference rho = compare_bytes(da->read("rho"), db->read("rho"));
    if (!rho_early.equal) rho = rho_early;
    da->run(1, "writing");
    db->run(1, "writing");
    const Difference writing = compare_states(da->raw_state(), db->raw_state());

    std::vector<std::pair<std::string, const Difference*>> checks = {{"incoming_after_1", &after_1}, {"incoming_after_steps", &after_n}, {"raw_state_after_steps", &state}, {"rho_read_after_lean", &rho}, {"writing_state_after_step", &writing}};
    if (has_bodies) checks.insert(checks.end(), {{"forces_T0", &d_forces[0]}, {"forces_T1", &d_forces[1]}, {"forces_Tlast", &d_forces[2]}, {"series_sample", &d_series}});
    bool equal = true;
    for (const auto& c : checks) equal = equal && c.second->equal;
    Json r = record(s, a, equal ? "ok" : "differs");
    set_build(r, var);
    Json& x = r["result"];
    x["equal"] = equal;
    x["steps"] = a.steps;
    x["seed"] = a.seed;
    Json flavours = Json::array();
    for (const char* f : {"lean", "writing", "moments"}) flavours.push_back(f);
    x["flavours"] = flavours;
    Json cj = Json::array();
    Json first = Json();
    for (const auto& c : checks) {
        Json e = Json::object();
        e["name"] = c.first;
        e["equal"] = c.second->equal;
        cj.push_back(e);
        if (!c.second->equal && first.type() == Json::Type::null) {
            first = Json::object();
            first["check"] = c.first;
            first["index"] = c.second->index;
            first["production_bits"] = hex8(c.second->a);
            first["variant_bits"] = hex8(c.second->b);
            if (!c.second->field.empty()) first["field"] = c.second->field;
        }
    }
    x["checks"] = cj;
    x["first_difference"] = first;
    if (has_bodies) {
        Json f = Json::object();
        f["bodies"] = static_cast<std::uint64_t>(bodies.size());
        f["components_per_body"] = 12;
        f["links"] = links;
        x["forces"] = f;
    } else {
        x["forces"] = Json();
    }
    write_record(s, r);
    return equal ? 0 : 4;
}

int run_health_delay(Session& s, const Args& a) {
    BuiltModel built = build_ext(*s.dev, *s.reg, config_of(a), a.ex);
    if (!check_busy(s, a, built.registry.fields.footprint_bytes() + 256 * kMiB)) return 3;
    const GeometryState geo = make_geometry_state(built, a.ex, a.box, a.spec->walls);
    DriverOptions dopt;
    dopt.health_interval = static_cast<std::uint32_t>(*a.ex.health_interval);
    dopt.max_ahead = static_cast<std::uint32_t>(a.max_ahead);
    dopt.event_stride = static_cast<std::uint32_t>(a.event_stride);
    std::unique_ptr<Driver> drv = new_driver(s, built, a, geo, dopt);
    drv->setup();
    drv->finish();
    const std::string cls = a.spec->flavour;
    drv->run(a.inject_step, cls);
    drv->finish();
    std::vector<float> view = drv->incoming("f");
    const std::size_t cells = static_cast<std::size_t>(geo.cells());
    const std::size_t centre = static_cast<std::size_t>(a.box[0] / 2) + a.box[0] * (static_cast<std::size_t>(a.box[1] / 2) + static_cast<std::size_t>(a.box[1]) * (a.box[2] / 2));
    view[1 * cells + centre] = std::numeric_limits<float>::quiet_NaN();
    drv->write_incoming("f", view);
    bool failed = false;
    try {
        drv->run(a.steps - a.inject_step, cls);
        drv->finish();
    } catch (const Error& e) {
        if (e.kind() != ErrorKind::Numerical) throw;
        failed = true;
    }
    std::optional<std::uint64_t> failure_step;
    if (const std::optional<HealthReport> h = drv->health_failure()) {
        failed = true;
        failure_step = h->step;
    }
    const std::uint64_t reached = drv->step();
    Json r = record(s, a, "ok");
    set_build(r, built);
    Json& x = r["result"];
    x["health_interval"] = *a.ex.health_interval;
    x["max_ahead"] = a.max_ahead;
    x["event_stride"] = a.event_stride;
    x["inject_step"] = a.inject_step;
    x["failed"] = failed;
    x["failure_step"] = failure_step ? Json(*failure_step) : Json();
    x["reached_step"] = reached;
    x["delay_steps"] = failure_step ? Json(*failure_step - a.inject_step) : Json();
    x["report_delay_steps"] = failure_step ? Json(reached - *failure_step) : Json();
    write_record(s, r);
    return 0;
}

int run_memo(Session& s, const Args& a) {
    const md::ModelConfig cfg = config_of(a);
    Json builds = Json::array();
    std::vector<double> hit, miss;
    auto one = [&](bool memo_hit) {
        const Clock::time_point t0 = Clock::now();
        BuiltModel built = build_ext(*s.dev, *s.reg, cfg, a.ex, !memo_hit);
        const double seconds = seconds_since(t0);
        Json e = Json::object();
        e["memo_hit"] = memo_hit;
        e["build_model_s"] = seconds;
        e["cache_key"] = built.program->cache_key();
        e["source_size"] = static_cast<std::uint64_t>(built.source.text.size());
        builds.push_back(e);
        (memo_hit ? hit : miss).push_back(seconds);
    };
    one(false);
    (void)build_ext(*s.dev, *s.reg, cfg, a.ex);
    for (std::uint64_t i = 1; i < a.calls; ++i) one(true);
    Json r = record(s, a, "ok");
    Json& x = r["result"];
    x["calls"] = a.calls;
    x["builds"] = builds;
    x["hit_median_s"] = hit.empty() ? Json() : Json(median_of(hit));
    x["miss_median_s"] = miss.empty() ? Json() : Json(median_of(miss));
    write_record(s, r);
    return 0;
}

int run_geometry(Session& s, const Args& a) {
    BuiltModel built = build_ext(*s.dev, *s.reg, config_of(a), a.ex);
    const GeometryState geo = make_geometry_state(built, a.ex, a.box, a.spec->walls);
    std::vector<std::uint64_t> entries;
    if (a.ex.geometry.kind == "pressure2") {
        const turbolbm::Lattice& lat = turbolbm::lattice(a.ex.lattice);
        const std::uint32_t pressure = kind_code(built, "pressure");
        for (std::uint64_t n = 0; n < geo.cells(); ++n) {
            if (geo.words[static_cast<std::size_t>(n)] != 0) continue;
            const std::int64_t x = static_cast<std::int64_t>(n % a.box[0]), y = static_cast<std::int64_t>((n / a.box[0]) % a.box[1]), z = static_cast<std::int64_t>(n / (static_cast<std::uint64_t>(a.box[0]) * a.box[1]));
            for (int k = 1; k < lat.q; ++k) {
                const std::int64_t nx = (x + lat.c[static_cast<std::size_t>(k)][0] + a.box[0]) % a.box[0], ny = (y + lat.c[static_cast<std::size_t>(k)][1] + a.box[1]) % a.box[1], nz = (z + lat.c[static_cast<std::size_t>(k)][2] + a.box[2]) % a.box[2];
                if (geo.words[static_cast<std::size_t>(nx + a.box[0] * (ny + static_cast<std::int64_t>(a.box[1]) * nz))] == pressure) {
                    entries.push_back(n);
                    break;
                }
            }
        }
    } else if (!geo.body_cells.empty()) {
        entries = geo.body_cells;
    }
    double sum = 0.0;
    std::uint32_t top = 0;
    if (!entries.empty()) {
        const md::SparseTable table = md::build_sparse_table(entries, false);
        for (const std::uint64_t c : entries) {
            std::uint32_t probes = 0;
            (void)md::sparse_lookup(table, c, false, &probes);
            sum += probes;
            top = std::max(top, probes);
        }
    }
    Json r = record(s, a, "ok");
    set_build(r, built);
    Json& x = r["result"];
    x["kind"] = a.ex.geometry.kind;
    x["cells"] = geo.cells();
    x["sparse_entries"] = static_cast<std::uint64_t>(entries.size());
    x["probe_mean"] = entries.empty() ? 0.0 : sum / static_cast<double>(entries.size());
    x["probe_max"] = top;
    write_record(s, r);
    return 0;
}

int run_dump_mrt(std::span<const std::string> args) {
    Options o;
    if (!parse_options(args, 1, {"out", "lattice", "preset", "tau", "lambda"}, o)) return 2;
    if (!o.has("out")) {
        std::cerr << "turbolbm_m114: --out is required\n";
        return 2;
    }
    const std::string lat = o.get("lattice", "d3q19"), preset = o.get("preset", "trt");
    if (lat != "d2q9" && lat != "d3q15" && lat != "d3q19") {
        std::cerr << "turbolbm_m114: --lattice: '" << lat << "' is not d2q9, d3q15 or d3q19 (CORE-9)\n";
        return 2;
    }
    md::MrtRates rates;
    try {
        rates.preset = md::mrt_preset(preset);
        rates.omega = o.has("tau") ? 1.0 / o.get_d("tau", 0.0) : 2.0 / 7.0;
        rates.lambda = o.get_d("lambda", 3.0 / 16.0);
    } catch (const Error& e) {
        std::cerr << "turbolbm_m114: " << e.what() << "\n";
        return 2;
    }
    if (!(rates.omega > 0.0 && rates.omega < 2.0) || !(rates.lambda > 0.0) || !std::isfinite(rates.lambda)) {
        std::cerr << "turbolbm_m114: --tau must give omega in (0, 2) and --lambda must be positive\n";
        return 2;
    }
    try {
        const std::vector<double> q = md::mrt_collision_matrix(turbolbm::lattice(lat), rates);
        Json r = Json::object();
        r["schema"] = "turbolbm-m114/1";
        r["sub"] = "dump-mrt";
        r["status"] = "ok";
        r["utc"] = utc_now();
        Json c = Json::object();
        c["lattice"] = lat;
        c["preset"] = preset;
        c["tau"] = 1.0 / rates.omega;
        c["lambda"] = rates.lambda;
        c["omega"] = rates.omega;
        r["config"] = c;
        Json x = Json::object();
        x["q"] = static_cast<std::uint64_t>(turbolbm::lattice(lat).q);
        Json hex = Json::array();
        for (const double v : q) hex.push_back(hex8(std::bit_cast<std::uint32_t>(static_cast<float>(v))));
        x["hex"] = hex;
        r["result"] = x;
        append_text_file(fs::path(o.get("out")) / "m114.jsonl", r.dump() + "\n");
        return 0;
    } catch (const std::exception& e) {
        std::cerr << "turbolbm_m114: " << e.what() << "\n";
        return 1;
    }
}

}
}

int m114_main(std::span<const std::string> args, const Defaults& defs) {
    using namespace detail;
    if (args.empty()) {
        std::cerr << "usage: turbolbm_m114 <lookup|sums|forces|change-cells|setup|build|guard|health-delay|memo|geometry|dump-mrt> [options]\n";
        return 2;
    }
    const std::string& sub = args[0];
    if (sub == "dump-mrt") return run_dump_mrt(args);
    using Fn = int (*)(Session&, const Args&);
    Fn fn = nullptr;
    std::vector<const char*> own;
    if (sub == "lookup") { fn = run_lookup; own = {"calls", "steps", "warmup"}; }
    else if (sub == "sums") { fn = run_sums; own = {"calls", "reduce-work-group", "view", "expect-bytes"}; }
    else if (sub == "forces") { fn = run_forces; own = {"calls", "expect-bytes"}; }
    else if (sub == "change-cells") { fn = run_change_cells; own = {"calls"}; }
    else if (sub == "setup") { fn = run_setup; own = {"reps"}; }
    else if (sub == "build") { fn = run_build; }
    else if (sub == "guard") { fn = run_guard; own = {"steps", "seed"}; }
    else if (sub == "health-delay") { fn = run_health_delay; own = {"health-interval", "max-ahead", "event-stride", "inject-step", "steps"}; }
    else if (sub == "memo") { fn = run_memo; own = {"calls"}; }
    else if (sub == "geometry") { fn = run_geometry; }
    if (fn == nullptr) {
        std::cerr << "turbolbm_m114: unknown subcommand '" << sub << "'\n";
        return 2;
    }
    Args a;
    try {
        a = parse_device_args(args, own);
    } catch (const Usage& e) {
        std::cerr << "turbolbm_m114: " << e.what() << "\n";
        return 2;
    }
    try {
        Session s = open_session(a, defs);
        try {
            return fn(s, a);
        } catch (const std::exception& e) {
            Json r = record(s, a, "error");
            r["error"] = e.what();
            write_record(s, r);
            throw;
        }
    } catch (const std::exception& e) {
        std::cerr << "turbolbm_m114: " << e.what() << "\n";
        return 1;
    }
}

}
