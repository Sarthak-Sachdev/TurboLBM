#include <chrono>
#include <iostream>
#include <thread>

#include "backend/backend.hpp"
#include "backend/probe.hpp"
#include "sim/bench/internal.hpp"

namespace turbolbm::sim::bench {

Json rep_record_template() {
    Json r = Json::object();
    r["schema"] = "turbolbm-bench-rep/1";
    r["status"] = "";
    r["case"] = "";
    r["sweep"] = false;
    r["label"] = "";
    r["rep_index"] = 0;
    r["invocation_id"] = "";
    r["utc"] = "";

    Json d = Json::object();
    d["name"] = ""; d["driver"] = ""; d["platform"] = ""; d["mem_bytes"] = 0; d["max_alloc"] = 0; d["half_storage"] = false;
    r["device"] = d;

    Json b = Json::object();
    b["turbolbm_version"] = ""; b["git_commit"] = ""; b["compiler"] = ""; b["deterministic"] = false; b["f16s_variant"] = ""; b["cache_key"] = ""; b["from_cache"] = false;
    b["cache_state"] = ""; b["f16s_selected"] = ""; b["selftest"] = "";
    r["build"] = b;

    Json c = Json::object();
    Json size = Json::array();
    for (int i = 0; i < 3; ++i) size.push_back(0);
    c["size"] = size;
    c["storage"] = ""; c["wall"] = ""; c["flavour"] = ""; c["walls"] = ""; c["wall_cells"] = 0; c["omega"] = 0; c["fold"] = false; c["shape"] = ""; c["work_group"] = 0; c["max_ahead"] = 0; c["event_stride"] = 0;
    c["body_select"] = "";
    c["force_pass"] = "";
    c["lattice"] = ""; c["operator"] = ""; c["schedule"] = ""; c["variant"] = ""; c["geometry"] = ""; c["series"] = "";
    Json box = Json::array();
    for (int i = 0; i < 3; ++i) box.push_back(0);
    c["box"] = box;
    c["modules_extra"] = Json::array();
    c["health_interval"] = Json();
    r["config"] = c;

    Json u = Json::object();
    for (const char* k : {"warmup", "steps", "cells", "wall_seconds", "host_seconds", "wait_seconds", "mlups", "host_fraction", "host_s_per_launch"}) u[k] = 0;
    r["run"] = u;

    Json counters = Json::object();
    for (const char* k : {"to_device_bytes", "to_host_bytes", "copies_bytes", "maps", "map_bytes"}) counters[k] = 0;
    Json t = Json::object();
    t["before"] = counters;
    t["after"] = counters;
    t["unchanged"] = false;
    t["expected_bytes"] = 0;
    t["measured_bytes"] = 0;
    t["matches"] = false;
    r["transfers"] = t;

    Json m = Json::object();
    m["bytes_per_cell"] = 0; m["footprint_bytes"] = 0; m["free_before_bytes"] = Json(); m["free_source"] = ""; m["host_peak_bytes"] = 0;
    r["memory"] = m;

    r["gpu_samples"] = Json::array();

    Json q = Json::object();
    q["verdict"] = "unchecked";
    q["reasons"] = Json::array();
    q["samples"] = Json::object();
    r["quiet"] = q;
    return r;
}

namespace detail {

int cmd_list_devices(std::span<const std::string> args) {
    Options o;
    if (!parse_options(args, 1, {}, o)) return 2;
    try {
        const std::vector<backend::DeviceInfo> all = backend::enumerate();
        std::cout << "index, name, driver, platform, mem_bytes, max_alloc, half_storage, compiler\n";
        for (std::size_t i = 0; i < all.size(); ++i) {
            const backend::DeviceInfo& d = all[i];
            std::string compiler = "ok";
            try {
                const std::vector<std::string> failed = backend::failed_compiler_probes(d);
                if (!failed.empty()) {
                    compiler = "refused (ARCH-49: ";
                    for (std::size_t k = 0; k < failed.size(); ++k) compiler += (k ? "; " : "") + failed[k];
                    compiler += ")";
                }
            } catch (const std::exception& e) {
                compiler = std::string("unusable (") + e.what() + ")";
            }
            std::cout << i << ", " << d.name << ", " << d.driver << ", " << d.platform << ", " << d.mem_bytes << ", " << d.max_alloc << ", " << (d.half_storage ? "true" : "false") << ", " << compiler << "\n";
        }
        return 0;
    } catch (const std::exception& e) {
        std::cerr << "turbolbm_bench: " << e.what() << "\n";
        return 1;
    }
}

int cmd_gate(std::span<const std::string> args, const Defaults& defs) {
    Options o;
    if (!parse_options(args, 1, {"device", "out", "nominal-gbs", "modules", "nvidia-smi", "size", "reps", "steps", "warmup", "busy-looks"}, o)) return 2;
    if (!o.has("device") || !o.has("out")) {
        std::cerr << "turbolbm_bench: gate needs --device and --out\n";
        return 2;
    }
    try {
        const fs::path out = o.get("out");
        if (fs::exists(out / "reps.jsonl")) {
            std::cerr << "turbolbm_bench: " << (out / "reps.jsonl").string() << " already exists; use an empty output folder\n";
            return 2;
        }
        auto common = [&](std::vector<std::string> v, std::initializer_list<const char*> forward) {
            v.insert(v.end(), {"--device", o.get("device"), "--out", o.get("out")});
            for (const char* k : {"modules", "nvidia-smi", "busy-looks"})
                if (o.has(k)) v.insert(v.end(), {std::string("--") + k, o.get(k)});
            for (const char* k : forward)
                if (o.has(k)) v.insert(v.end(), {std::string("--") + k, o.get(k)});
            return v;
        };
        bool first = true;
        auto go = [&](const std::vector<std::string>& v) {
            if (!first) std::this_thread::sleep_for(std::chrono::seconds(2));
            first = false;
            return bench_main(v, defs);
        };

        if (int c = go(common({"bandwidth"}, {})); c != 0) return c;
        if (int c = go(common({"sweep"}, {"size", "reps", "steps", "warmup"})); c != 0) return c;
        const std::vector<SweepPoint> pts = sweep_points(read_jsonl(out / "reps.jsonl"));
        for (const CaseSpec& cs : case_list()) {
            std::vector<std::string> v = common({"run", "--case", cs.name}, {"size", "reps", "steps", "warmup"});
            const SweepPoint* b = best_point(pts, cs.storage);
            if (b != nullptr) v.insert(v.end(), {"--shape", b->shape, "--work-group", std::to_string(b->work_group)});
            if (int c = go(v); c != 0) return c;
        }
        const fs::path ref = defs.repo_dir / "bench" / "reference" / "rtx5050-2026-11-17.json";
        return go({"summarize", "--out", o.get("out"), "--reference", ref.string(), "--nominal-gbs", o.get("nominal-gbs", "320")});
    } catch (const std::exception& e) {
        std::cerr << "turbolbm_bench: " << e.what() << "\n";
        return 1;
    }
}

}

int bench_main(std::span<const std::string> args, const Defaults& defs) {
    using namespace detail;
    if (args.empty()) {
        std::cerr << "usage: turbolbm_bench <list-devices|bandwidth|run|sweep|summarize|history|gate> [options]\n";
        return 2;
    }
    try {
        const std::string& c = args[0];
        if (c == "list-devices") return cmd_list_devices(args);
        if (c == "bandwidth") return cmd_bandwidth(args, defs);
        if (c == "run") return cmd_run(args, defs);
        if (c == "sweep") return cmd_sweep(args, defs);
        if (c == "summarize") return cmd_summarize(args, defs);
        if (c == "history") return cmd_history(args, defs);
        if (c == "gate") return cmd_gate(args, defs);
        std::cerr << "turbolbm_bench: unknown subcommand '" << c << "'\n";
        return 2;
    } catch (const std::exception& e) {
        std::cerr << "turbolbm_bench: " << e.what() << "\n";
        return 1;
    }
}

}
