#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstring>
#include <iostream>
#include <memory>
#include <thread>

#include "backend/cache.hpp"
#include "backend/probe.hpp"
#include "base/error.hpp"
#include "model/program/program.hpp"
#include "sim/bench/m114_internal.hpp"
#include "sim/core/driver.hpp"
#include "sim/core/schedule.hpp"

namespace turbolbm::sim::bench::detail {

namespace be = turbolbm::backend;

namespace {

namespace md = turbolbm::model;
using Clock = std::chrono::steady_clock;

constexpr std::uint64_t kMiB = 1048576ull;
constexpr std::uint64_t kHostLimit = 1000000000ull;

struct RunParams {
    std::uint32_t size = 256, reps = 5, warmup = 100, steps = 1000, work_group = 64;
    std::array<std::uint32_t, 3> box{256, 256, 256};
    RunExtras ex;
    md::LaunchShape shape = md::LaunchShape::linear;
    std::string label;
    bool sweep = false;
    std::uint32_t max_ahead = DriverOptions{}.max_ahead, event_stride = DriverOptions{}.event_stride;
};

struct Recorded : std::runtime_error {
    using std::runtime_error::runtime_error;
};

struct Session {
    std::unique_ptr<be::Device> dev;
    be::DeviceInfo info;
    std::string smi, invocation, label, commit, version;
    fs::path out, modules;
    Defaults defs;
    std::unique_ptr<md::ModuleRegistry> reg;
    bool checked = false, ok = true;
    std::optional<std::uint64_t> free_bytes;
    std::string free_source = "unavailable";
    Json quiet = [] {
        Json q = Json::object();
        q["verdict"] = "unchecked";
        q["reasons"] = Json::array();
        q["samples"] = Json::object();
        return q;
    }();

    fs::path reps_file() const { return out / "reps.jsonl"; }
};

const char* shape_name(md::LaunchShape s) { return s == md::LaunchShape::linear ? "linear" : "grid3d"; }

bool parse_shape(const std::string& t, md::LaunchShape& s) {
    if (t == "linear") s = md::LaunchShape::linear;
    else if (t == "grid3d") s = md::LaunchShape::grid3d;
    else return false;
    return true;
}

}

std::string refused_kind_of(const std::string& reason) {
    if (reason.find("utilisation") != std::string::npos || reason.find("process ") != std::string::npos) return "busy";
    return reason.find("memory") != std::string::npos ? "memory" : "busy";
}

Json device_json(const be::DeviceInfo& i) {
    Json d = Json::object();
    d["name"] = i.name;
    d["driver"] = i.driver;
    d["platform"] = i.platform;
    d["mem_bytes"] = i.mem_bytes;
    d["max_alloc"] = i.max_alloc;
    d["half_storage"] = i.half_storage;
    return d;
}

Json transfers_json(const be::TransferStats& t) {
    Json j = Json::object();
    j["to_device_bytes"] = t.to_device_bytes;
    j["to_host_bytes"] = t.to_host_bytes;
    j["copies_bytes"] = t.copies_bytes;
    j["maps"] = t.maps;
    j["map_bytes"] = t.map_bytes;
    return j;
}

bool same(const be::TransferStats& a, const be::TransferStats& b) {
    return a.to_device_bytes == b.to_device_bytes && a.to_host_bytes == b.to_host_bytes && a.copies_bytes == b.copies_bytes && a.maps == b.maps && a.map_bytes == b.map_bytes;
}

bool is_nvidia(const be::DeviceInfo& i) { return i.name.find("NVIDIA") != std::string::npos; }

namespace {

bool open_session(const Options& o, const Defaults& defs, bool need_modules, Session& s, int& code) {
    if (!o.has("device") || !o.has("out")) {
        std::cerr << "turbolbm_bench: --device and --out are required\n";
        code = 2;
        return false;
    }
    const std::string want = lower(o.get("device"));
    const std::vector<be::DeviceInfo> all = be::enumerate();
    const be::DeviceInfo* pick = nullptr;
    for (const be::DeviceInfo& d : all)
        if (pick == nullptr && lower(d.name).find(want) != std::string::npos) pick = &d;
    if (pick == nullptr) {
        std::cerr << "turbolbm_bench: no device name contains '" << o.get("device") << "'; try list-devices\n";
        code = 1;
        return false;
    }
    s.info = *pick;
    s.dev = be::Device::open(*pick);
    s.out = o.get("out");
    s.defs = defs;
    s.modules = o.has("modules") ? fs::path(o.get("modules")) : defs.modules_dir;
    s.smi = find_nvidia_smi(o.get("nvidia-smi"));
    s.invocation = new_invocation_id();
    s.label = o.get("label");
    s.commit = git_commit(defs.repo_dir, s.out);
    s.version = turbolbm_version(defs.repo_dir);
    fs::create_directories(s.out);
    if (need_modules) {
        s.reg = std::make_unique<md::ModuleRegistry>();
        s.reg->load_tree(s.modules);
    }
    return true;
}

Json base_record(const Session& s, const std::string& status, const std::string& case_name, const RunParams& p, const std::string& storage) {
    Json r = rep_record_template();
    r["status"] = status;
    r["case"] = case_name;
    r["sweep"] = p.sweep;
    r["label"] = p.label;
    r["invocation_id"] = s.invocation;
    r["utc"] = utc_now();
    r["device"] = device_json(s.info);
    r["build"]["turbolbm_version"] = s.version;
    r["build"]["git_commit"] = s.commit;
    r["build"]["compiler"] = compiler_text();
    r["config"]["size"] = Json::array();
    r["config"]["box"] = Json::array();
    for (int i = 0; i < 3; ++i) {
        r["config"]["size"].push_back(p.box[static_cast<std::size_t>(i)]);
        r["config"]["box"].push_back(p.box[static_cast<std::size_t>(i)]);
    }
    r["config"]["lattice"] = p.ex.lattice;
    r["config"]["operator"] = p.ex.op;
    r["config"]["schedule"] = p.ex.schedule;
    r["config"]["variant"] = p.ex.variant;
    r["config"]["geometry"] = geometry_text(p.ex.geometry);
    r["config"]["modules_extra"] = Json::array();
    for (const std::string& m : p.ex.modules_extra) r["config"]["modules_extra"].push_back(m);
    r["config"]["body_select"] = p.ex.body_select;
    r["config"]["force_pass"] = p.ex.force_pass;
    r["config"]["series"] = p.ex.series ? std::to_string(p.ex.series->first) + ":" + std::to_string(p.ex.series->second) : "";
    r["config"]["health_interval"] = p.ex.health_interval ? Json(*p.ex.health_interval) : Json();
    r["quiet"] = s.quiet;
    r["config"]["storage"] = storage;
    r["config"]["shape"] = shape_name(p.shape);
    r["config"]["work_group"] = p.work_group;
    r["config"]["max_ahead"] = p.max_ahead;
    r["config"]["event_stride"] = p.event_stride;
    r["run"]["warmup"] = p.warmup;
    r["run"]["steps"] = p.steps;
    r["memory"]["free_source"] = s.free_source;
    if (s.free_bytes) r["memory"]["free_before_bytes"] = *s.free_bytes;
    return r;
}

void note(Session& s, const std::string& status, const std::string& case_name, const RunParams& p, const std::string& storage, const std::string& why, std::uint32_t rep = 0, const std::string& kind = "") {
    Json r = base_record(s, status, case_name, p, storage);
    r["rep_index"] = rep;
    if (!kind.empty()) r["refused_kind"] = kind;
    r[status == "error" ? "error" : "reason"] = why;
    append_text_file(s.reps_file(), r.dump() + "\n");
}

}

namespace {

BusyVerdict look_at_gpu(const std::string& smi, std::uint64_t need, double& total_mib, double& used_mib) {
    std::string gpu;
    for (int i = 0; i < 3; ++i) {
        if (i > 0) std::this_thread::sleep_for(std::chrono::milliseconds(500));
        gpu += smi_query_gpu(smi, "memory.total,memory.used,utilization.gpu");
    }
    const std::string apps = smi_query_apps(smi);
    total_mib = used_mib = 0.0;
    for (const auto& row : parse_csv_numbers(gpu))
        if (row.size() >= 3 && !std::isnan(row[0]) && !std::isnan(row[1])) {
            total_mib = row[0];
            used_mib = std::max(used_mib, row[1]);
        }
    return busy_verdict(gpu, apps, need);
}

}

std::string busy_reason(const be::DeviceInfo& info, const std::string& smi, std::uint64_t need, std::uint32_t looks, std::optional<std::uint64_t>& free_bytes, std::string& free_source) {
    if (is_nvidia(info)) {
        if (smi.empty()) {
            free_source = "gpu check: not available";
        } else {
            std::vector<BusyVerdict> verdicts;
            double total = 0.0, used = 0.0;
            for (std::uint32_t i = 0; i < looks; ++i) {
                if (i > 0) std::this_thread::sleep_for(std::chrono::seconds(2));
                verdicts.push_back(look_at_gpu(smi, need, total, used));
                if (!verdicts.back().refuse) break;
            }
            free_source = "nvidia-smi";
            if (total > 0.0) free_bytes = static_cast<std::uint64_t>(std::llround(std::max(total - used, 0.0))) * kMiB;
            return busy_after_retries(verdicts).reason;
        }
    } else if (need > info.mem_bytes) {
        return "not enough memory: the device reports " + std::to_string(info.mem_bytes / kMiB) + " MiB, " + std::to_string((need + kMiB - 1) / kMiB) + " MiB needed";
    }
    return "";
}

namespace {

bool check_device(Session& s, std::uint64_t need, const std::string& case_name, const RunParams& p, const std::string& storage) {
    if (s.checked) return s.ok;
    s.checked = true;
    if (p.ex.quiet_check) {
        QuietInput in;
        if (p.ex.quiet_samples.empty()) in = observe_quiet(s.smi, is_nvidia(s.info));
        else in = quiet_input_from_json(Json::parse(read_text_file(p.ex.quiet_samples)));
        s.quiet = quiet_json(in);
        const QuietVerdict v = quiet_verdict(in);
        if (!v.quiet) {
            s.ok = false;
            std::cerr << "turbolbm_bench: refused: " << v.text << "\n";
            note(s, "refused", case_name, p, storage, v.text, 0, v.kind);
            return false;
        }
    }
    const std::string reason = busy_reason(s.info, s.smi, need, p.ex.busy_looks, s.free_bytes, s.free_source);
    if (reason.empty()) return true;
    s.ok = false;
    std::cerr << "turbolbm_bench: refused (device busy or short of memory): " << reason << "\n";
    note(s, "refused", case_name, p, storage, reason, 0, refused_kind_of(reason));
    return false;
}

md::ModelConfig config_for(const CaseSpec& c, const RunParams& p) { return make_config_ext(c, p.ex, p.box, p.shape); }

void refuse_failed_selftest(const BuiltModel& built) {
    if (built.storage.f16s_used && !built.storage.f16s.hardware_failures.empty()) {
        std::string why;
        for (const std::string& f : built.storage.f16s.hardware_failures) why += (why.empty() ? "" : ", ") + f;
        throw Error(ErrorKind::Device, "16-bit storage self-test failed: " + why);
    }
}

void measure(Session& s, const CaseSpec& c, const RunParams& p, BuiltModel& built) {
    const std::string cls = c.flavour;
    const Schedule sched = schedule_ext(built, *s.reg, p.ex);
    const std::size_t passes = std::max<std::size_t>(sched.step_class(cls).passes.size(), 1);
    const std::uint64_t cells = static_cast<std::uint64_t>(p.box[0]) * p.box[1] * p.box[2];

    DriverOptions dopt;
    dopt.work_group = p.work_group;
    dopt.max_ahead = p.max_ahead;
    dopt.event_stride = p.event_stride;
    if (p.ex.health_interval) dopt.health_interval = *p.ex.health_interval;
    auto drv = std::make_unique<Driver>(*s.dev, built, sched, dopt);

    const GeometryState geo = make_geometry_state(built, p.ex, p.box, c.walls);
    const std::uint64_t wall_cells = geo.wall_cells;
    load_geometry(*drv, built, geo);
    drv->setup();
    drv->finish();
    std::optional<std::size_t> series;
    std::uint64_t pending = 0;
    if (p.ex.series) series = add_series(*drv, p.ex, p.box);
    const std::uint64_t bodies = p.ex.series ? geometry_bodies(p.ex.geometry, p.ex.body_select, p.box).size() : 0;
    const bool health = std::find(p.ex.modules_extra.begin(), p.ex.modules_extra.end(), "observe.health") != p.ex.modules_extra.end();
    const std::uint64_t health_every = health ? (p.ex.health_interval ? *p.ex.health_interval : DriverOptions{}.health_interval) : 0;

    Json proto = base_record(s, "ok", c.name, p, c.storage);
    proto["build"]["deterministic"] = built.config.deterministic;
    proto["build"]["f16s_variant"] = c.storage == "f16s" ? (built.config.f16s == md::F16sVariant::hardware ? "hardware" : "software") : "none";
    proto["build"]["cache_key"] = built.program->cache_key();
    proto["build"]["from_cache"] = built.program->from_cache();
    proto["build"]["cache_state"] = built.program->from_cache() ? "warm" : "cold";
    proto["build"]["f16s_selected"] = c.storage == "f16s" ? (built.config.f16s == md::F16sVariant::hardware ? "hardware" : "software") : "none";
    proto["build"]["selftest"] = built.storage.line().empty() ? std::string("none") : built.storage.line();
    proto["config"]["wall"] = c.wall;
    proto["config"]["flavour"] = c.flavour;
    proto["config"]["walls"] = c.walls;
    proto["config"]["wall_cells"] = wall_cells;
    proto["config"]["omega"] = omega_of(p.ex);
    proto["config"]["fold"] = c.fold;
    proto["run"]["cells"] = cells;
    proto["memory"]["bytes_per_cell"] = built.registry.fields.bytes_per_cell();
    proto["memory"]["footprint_bytes"] = built.registry.fields.footprint_bytes();

    for (std::uint32_t rep = 0; rep < p.reps; ++rep) try {
        const be::TransferStats before = s.dev->transfer_stats();
        const std::uint64_t t_before = drv->step();
        Sampler sampler(is_nvidia(s.info) ? s.smi : std::string());
        sampler.start();
        drv->run(p.warmup, cls);
        drv->finish();
        drv->run(p.steps, cls);
        const RunStats rs = drv->finish();
        const be::TransferStats after = s.dev->transfer_stats();
        const std::uint64_t t_after = drv->step();
        Json samples = sampler.stop();

        std::uint64_t expected = 0;
        if (health_every > 0) expected += 40 * (t_after / health_every - t_before / health_every);
        if (p.ex.series) {
            const std::uint64_t every = p.ex.series->first, flush = p.ex.series->second;
            const std::uint64_t total = pending + t_after / every - t_before / every;
            expected += (total / flush) * flush * bodies * 224;
            pending = total % flush;
            pending = (pending + (t_after + 50) / every - t_after / every) % flush;
        }
        if (p.ex.expect_bytes) expected = *p.ex.expect_bytes;
        const std::uint64_t measured = (after.to_device_bytes - before.to_device_bytes) + (after.to_host_bytes - before.to_host_bytes) + (after.copies_bytes - before.copies_bytes) + (after.map_bytes - before.map_bytes);
        if (measured != expected) throw Error(ErrorKind::Device, "transfer bytes of the timed loop: expected " + std::to_string(expected) + ", measured " + std::to_string(measured) + " (Method 5)");

        const Clock::time_point t0 = Clock::now();
        drv->run(50, cls);
        const double enqueue_s = std::chrono::duration<double>(Clock::now() - t0).count();
        drv->finish();
        if (series) {
            (void)drv->take_force_series(*series);
            pending = 0;
        }

        Json r = proto;
        r["rep_index"] = rep;
        r["utc"] = utc_now();
        r["run"]["wall_seconds"] = rs.wall_seconds;
        r["run"]["host_seconds"] = rs.host_seconds;
        r["run"]["wait_seconds"] = rs.wait_seconds;
        r["run"]["mlups"] = rs.mlups();
        r["run"]["host_fraction"] = rs.host_fraction();
        r["run"]["host_s_per_launch"] = enqueue_s / (50.0 * static_cast<double>(passes));
        r["transfers"]["before"] = transfers_json(before);
        r["transfers"]["after"] = transfers_json(after);
        r["transfers"]["unchanged"] = same(before, after);
        r["transfers"]["expected_bytes"] = expected;
        r["transfers"]["measured_bytes"] = measured;
        r["transfers"]["matches"] = true;
        r["gpu_samples"] = std::move(samples);
        const std::uint64_t peak = host_peak_bytes();
        r["memory"]["host_peak_bytes"] = peak;
        if (peak > kHostLimit) throw Error(ErrorKind::Device, "host peak working set " + std::to_string(peak) + " bytes exceeds 1 GB");
        append_text_file(s.reps_file(), r.dump() + "\n");
        std::cout << c.name << " rep " << rep << ": " << fmt(std::round(rs.mlups() * 100.0) / 100.0) << " MLUPs, host fraction " << fmt(std::round(rs.host_fraction() * 1e5) / 1e5)
                  << (p.sweep ? "  (" + std::string(shape_name(p.shape)) + ", work group " + std::to_string(p.work_group) + ")" : "") << "\n";
    } catch (const std::exception& e) {
        note(s, "error", c.name, p, c.storage, e.what(), rep);
        throw Recorded(e.what());
    }
}

bool read_busy_looks(const Options& o, RunParams& p) {
    if (!o.has("busy-looks")) return true;
    try {
        p.ex.busy_looks = parse_run_extras({{"busy-looks", o.get("busy-looks")}}).busy_looks;
    } catch (const Error& e) {
        std::cerr << "turbolbm_bench: " << e.what() << "\n";
        return false;
    }
    return true;
}

bool read_params(const Options& o, RunParams& p, bool sweep) {
    p.size = static_cast<std::uint32_t>(o.get_u("size", 256));
    p.box = resolve_box(p.ex, p.size);
    p.reps = static_cast<std::uint32_t>(o.get_u("reps", sweep ? 3 : 5));
    p.warmup = static_cast<std::uint32_t>(o.get_u("warmup", 100));
    p.steps = static_cast<std::uint32_t>(o.get_u("steps", sweep ? 500 : 1000));
    p.work_group = static_cast<std::uint32_t>(o.get_u("work-group", 64));
    p.label = o.get("label");
    p.max_ahead = static_cast<std::uint32_t>(o.get_u("max-ahead", p.max_ahead));
    p.event_stride = static_cast<std::uint32_t>(o.get_u("event-stride", p.event_stride));
    if (!parse_shape(o.get("shape", "linear"), p.shape)) {
        std::cerr << "turbolbm_bench: --shape must be linear or grid3d\n";
        return false;
    }
    if (p.size < 2 || p.reps == 0 || p.steps == 0 || p.work_group == 0) {
        std::cerr << "turbolbm_bench: --size, --reps, --steps and --work-group must be positive\n";
        return false;
    }
    return true;
}

}

int cmd_run(std::span<const std::string> args, const Defaults& defs) {
    Options o;
    if (!parse_options(args, 1, {"case", "device", "out", "size", "reps", "warmup", "steps", "shape", "work-group", "modules", "nvidia-smi", "label", "max-ahead", "event-stride", "lattice", "operator", "tau", "box", "schedule",
                                 "modules-extra", "health-interval", "geometry", "series", "variant", "cache-dir", "quiet-check", "busy-looks", "body-select", "expect-bytes", "quiet-samples", "force-pass"}, o)) return 2;
    const CaseSpec* spec = find_case_spec(o.get("case"));
    if (spec == nullptr) {
        std::cerr << "turbolbm_bench: --case must name one of:";
        for (const CaseSpec& c : case_list()) std::cerr << " " << c.name;
        for (const CaseSpec& c : f16c_cases()) std::cerr << " " << c.name;
        std::cerr << "\n";
        return 2;
    }
    RunParams p;
    try {
        try {
            p.ex = parse_run_extras(extras_kv(o));
        } catch (const Error& e) {
            std::cerr << "turbolbm_bench: " << e.what() << "\n";
            return 2;
        }
        if (p.ex.force_pass.empty()) p.ex.force_pass = "wall";
        if (!read_params(o, p, false)) return 2;
        Session s;
        int code = 0;
        if (!open_session(o, defs, true, s, code)) return code;
        p.sweep = false;
        if (spec->f16s_software && !s.info.half_storage) {
            std::cout << "f16s_software skipped: the device has no 16-bit storage, parity_f16s already runs the software variant\n";
            note(s, "skipped", spec->name, p, spec->storage, "device has no half_storage; the hardware variant is lowered to software, so parity_f16s is this case");
            return 0;
        }
        if (!p.ex.cache_dir.empty()) be::set_cache_dir(p.ex.cache_dir);
        const md::ModelConfig cfg = config_for(*spec, p);
        BuiltModel built = build_ext(*s.dev, *s.reg, cfg, p.ex);
        if (!check_device(s, built.registry.fields.footprint_bytes() + 256 * kMiB, spec->name, p, spec->storage)) return 3;
        try {
            refuse_failed_selftest(built);
            measure(s, *spec, p, built);
        } catch (const Recorded&) {
            throw;
        } catch (const std::exception& e) {
            note(s, "error", spec->name, p, spec->storage, e.what());
            throw;
        }
        return 0;
    } catch (const std::exception& e) {
        std::cerr << "turbolbm_bench: " << e.what() << "\n";
        return 1;
    }
}

int cmd_sweep(std::span<const std::string> args, const Defaults& defs) {
    Options o;
    if (!parse_options(args, 1, {"device", "out", "size", "storage", "work-groups", "shapes", "reps", "warmup", "steps", "modules", "nvidia-smi", "label", "busy-looks"}, o)) return 2;
    RunParams p;
    p.sweep = true;
    if (!read_busy_looks(o, p)) return 2;
    std::vector<std::string> storages = split(o.get("storage", "f32,f16s"), ',');
    std::vector<md::LaunchShape> shapes;
    std::vector<std::uint32_t> groups;
    try {
        if (!read_params(o, p, true)) return 2;
        for (const std::string& t : split(o.get("shapes", "linear,grid3d"), ',')) {
            md::LaunchShape sh;
            if (!parse_shape(t, sh)) {
                std::cerr << "turbolbm_bench: --shapes entries must be linear or grid3d\n";
                return 2;
            }
            shapes.push_back(sh);
        }
        for (const std::string& t : split(o.get("work-groups", "32,64,128,256,512"), ',')) {
            const unsigned long v = std::strtoul(t.c_str(), nullptr, 10);
            if (v == 0) {
                std::cerr << "turbolbm_bench: bad work group '" << t << "'\n";
                return 2;
            }
            groups.push_back(static_cast<std::uint32_t>(v));
        }
        for (const std::string& t : storages)
            if (t != "f32" && t != "f16s") {
                std::cerr << "turbolbm_bench: --storage entries must be f32 or f16s\n";
                return 2;
            }
        Session s;
        int code = 0;
        if (!open_session(o, defs, true, s, code)) return code;
        for (const std::string& st : storages) {
            const CaseSpec* spec = nullptr;
            for (const CaseSpec& c : case_list())
                if (c.name == "parity_" + st) spec = &c;
            for (const md::LaunchShape shape : shapes) {
                p.shape = shape;
                const md::ModelConfig cfg = config_for(*spec, p);
                BuiltModel built = build_model(*s.dev, *s.reg, cfg);
                if (!check_device(s, built.registry.fields.footprint_bytes() + 256 * kMiB, spec->name, p, st)) return 3;
                for (const std::uint32_t wg : groups) {
                    p.work_group = wg;
                    try {
                        measure(s, *spec, p, built);
                    } catch (const std::exception& e) {
                        std::cerr << "turbolbm_bench: sweep point " << st << " " << shape_name(shape) << " " << wg << " failed: " << e.what() << "\n";
                        if (dynamic_cast<const Recorded*>(&e) == nullptr) note(s, "error", spec->name, p, st, e.what());
                    }
                }
            }
        }
        write_sweep_csv(s.out, read_jsonl(s.reps_file()), {});
        return 0;
    } catch (const std::exception& e) {
        std::cerr << "turbolbm_bench: " << e.what() << "\n";
        return 1;
    }
}

int cmd_bandwidth(std::span<const std::string> args, const Defaults& defs) {
    Options o;
    if (!parse_options(args, 1, {"device", "out", "bytes", "reps", "modules", "nvidia-smi", "label", "busy-looks"}, o)) return 2;
    RunParams p;
    if (!read_busy_looks(o, p)) return 2;
    try {
        const std::uint64_t bytes = o.get_u("bytes", 536870912ull);
        const std::uint32_t reps = static_cast<std::uint32_t>(o.get_u("reps", 10));
        if (bytes < 4096 || bytes % 4096 != 0 || reps == 0) {
            std::cerr << "turbolbm_bench: --bytes must be a positive multiple of 4096 and --reps positive\n";
            return 2;
        }
        Session s;
        int code = 0;
        if (!open_session(o, defs, false, s, code)) return code;
        p.size = 0;
        p.box = {0, 0, 0};
        if (!check_device(s, 2 * bytes + 256 * kMiB, "bandwidth", p, "none")) return 3;

        std::unique_ptr<be::Buffer> a = s.dev->allocate(be::BufferDesc{bytes, false, false});
        std::unique_ptr<be::Buffer> b = s.dev->allocate(be::BufferDesc{bytes, false, false});
        std::unique_ptr<be::Queue> q = s.dev->queue();
        {
            const std::uint64_t chunk = std::min<std::uint64_t>(bytes, 64 * kMiB);
            std::vector<std::uint64_t> block(static_cast<std::size_t>(chunk / 8));
            std::uint64_t x = 88172645463325252ull;
            for (be::Buffer* buf : {a.get(), b.get()})
                for (std::uint64_t off = 0; off < bytes; off += chunk) {
                    const std::uint64_t n = std::min(chunk, bytes - off);
                    for (std::uint64_t i = 0; i < n / 8; ++i) {
                        x ^= x << 13;
                        x ^= x >> 7;
                        x ^= x << 17;
                        block[static_cast<std::size_t>(i)] = x;
                    }
                    (void)q->write(*buf, off, n, block.data());
                }
        }
        q->finish();

        const std::string src = std::string(be::portability_prologue()) +
                                "\nKERNEL void bench_copy(const GLOBAL float4* a, GLOBAL float4* b) {\n  size_t i = get_global_id(0);\n  b[i] = a[i];\n}\n";
        const std::vector<be::KernelSignature> sigs{{"bench_copy", {{"a", ArgType::buffer_const}, {"b", ArgType::buffer}}}};
        std::unique_ptr<be::Program> prog = s.dev->build(src, sigs, be::BuildOptions{});
        be::Kernel& k = prog->kernel("bench_copy");
        k.set("a", *a);
        k.set("b", *b);
        be::Launch l;
        l.dims = 1;
        l.global = {bytes / 16, 1, 1};
        l.local = {256, 1, 1};

        std::vector<double> copy_gbs, kernel_gbs;
        auto gbs = [&](double ms) { return 2.0 * static_cast<double>(bytes) / (ms * 1e-3) / 1e9; };
        for (std::uint32_t i = 0; i < 2 + reps; ++i) {
            be::Event e = q->copy(*a, 0, *b, 0, bytes);
            e.wait();
            if (i >= 2) copy_gbs.push_back(gbs(e.elapsed_ms()));
        }
        for (std::uint32_t i = 0; i < 2 + reps; ++i) {
            be::Event e = q->launch(k, l);
            e.wait();
            if (i >= 2) kernel_gbs.push_back(gbs(e.elapsed_ms()));
        }
        const double mc = stats(copy_gbs).median, mk = stats(kernel_gbs).median;
        const std::vector<double>& timed = mc >= mk ? copy_gbs : kernel_gbs;
        const double spread = stats(timed).spread_pct;

        std::string after_reason;
        if (is_nvidia(s.info) && !s.smi.empty()) {
            const auto tot = parse_csv_numbers(smi_query_gpu(s.smi, "memory.total"));
            if (!tot.empty() && !tot[0].empty() && !std::isnan(tot[0][0])) {
                const BusyVerdict only_apps = busy_verdict(fmt(tot[0][0]) + ", 0, 0\n", smi_query_apps(s.smi), 0);
                if (only_apps.refuse) after_reason = only_apps.reason;
            }
        }
        const bool disturbed = spread > kBandwidthSpreadLimitPct || !after_reason.empty();

        Json j = Json::object();
        j["schema"] = "turbolbm-bench-bw/1";
        j["device"] = s.info.name;
        j["driver"] = s.info.driver;
        j["platform"] = s.info.platform;
        j["bytes"] = bytes;
        j["copy_gbs"] = Json::array();
        for (double v : copy_gbs) j["copy_gbs"].push_back(v);
        j["kernel_gbs"] = Json::array();
        for (double v : kernel_gbs) j["kernel_gbs"].push_back(v);
        j["samples"] = Json::array();
        for (double v : timed) j["samples"].push_back(v);
        j["spread_pct"] = spread;
        j["disturbed"] = disturbed;
        if (!after_reason.empty()) j["disturbed_reason"] = after_reason;
        j["copy_median_gbs"] = mc;
        j["kernel_median_gbs"] = mk;
        j["measured_gbs"] = std::max(mc, mk);
        j["method"] = "larger of the medians of Queue::copy and the bench_copy float4 kernel; device event time; 2 x bytes per launch; xorshift64 data";
        j["utc"] = utc_now();
        write_text_file(s.out / "bandwidth.json", j.dump() + "\n");
        std::cout << "bandwidth: copy " << fmt(std::round(mc * 100.0) / 100.0) << " GB/s, kernel " << fmt(std::round(mk * 100.0) / 100.0) << " GB/s, measured " << fmt(std::round(std::max(mc, mk) * 100.0) / 100.0)
                  << " GB/s\n";
        return 0;
    } catch (const std::exception& e) {
        std::cerr << "turbolbm_bench: " << e.what() << "\n";
        return 1;
    }
}

}
