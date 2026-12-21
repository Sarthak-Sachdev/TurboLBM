#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <map>
#include <numeric>
#include <set>
#include <sstream>
#include <thread>

#include "sim/bench/m114_internal.hpp"

#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#endif

namespace turbolbm::sim::bench {

namespace {

double mean(const std::vector<double>& v) { return std::accumulate(v.begin(), v.end(), 0.0) / static_cast<double>(v.size()); }

Json numbers(const std::vector<double>& v) {
    Json a = Json::array();
    for (const double x : v) a.push_back(x);
    return a;
}

Json processes_json(const std::vector<ProcessSample>& v) {
    Json a = Json::array();
    for (const ProcessSample& p : v) {
        Json e = Json::object();
        e["name"] = p.name;
        e["cpu_pct"] = p.cpu_pct;
        a.push_back(e);
    }
    return a;
}

std::string base_name(const std::string& path) {
    const std::size_t p = path.find_last_of("/\\");
    return p == std::string::npos ? path : path.substr(p + 1);
}

bool starts_with_nocase(std::string_view s, std::string_view p) { return s.size() >= p.size() && detail::lower(s.substr(0, p.size())) == detail::lower(p); }

}

bool is_listed_process(std::string_view image_name) {
    std::string n = detail::lower(image_name);
    if (n.size() > 4 && n.compare(n.size() - 4, 4, ".exe") == 0) n.resize(n.size() - 4);
    if (n.rfind("turbolbm_", 0) == 0 && n.size() > 9) return true;
    for (const char* name : {"cl", "clang-cl", "link", "lld-link", "cmake", "ctest", "ninja", "msbuild", "python"})
        if (n == name) return true;
    return false;
}

bool process_counts(const ProcessSample& p) {
    if (!is_listed_process(p.name)) return false;
    std::string n = detail::lower(p.name);
    if (n.size() > 4 && n.compare(n.size() - 4, 4, ".exe") == 0) n.resize(n.size() - 4);
    return n == "python" ? p.cpu_pct > 1.0 : true;
}

bool repetition_disturbed(std::span<const double> other_cpu_pct, std::span<const ProcessSample> seen) {
    for (const ProcessSample& p : seen)
        if (process_counts(p)) return true;
    for (const double c : other_cpu_pct)
        if (c > 15.0) return true;
    return false;
}

bool is_other_user_account(std::string_view account, std::string_view own_account) {
    if (account.empty() || account == "N/A") return false;
    for (const char* sys : {"NT AUTHORITY\\", "Window Manager\\", "Font Driver Host\\", "NT SERVICE\\"})
        if (starts_with_nocase(account, sys)) return false;
    return detail::lower(account) != detail::lower(own_account);
}

QuietVerdict quiet_verdict(const QuietInput& in) {
    QuietVerdict v;
    std::string counted;
    std::set<std::string> seen;
    for (const auto* list : {&in.processes, &in.compute_processes})
        for (const ProcessSample& p : *list)
            if (process_counts(p) && seen.insert(p.name).second) counted += (counted.empty() ? "" : ", ") + p.name;
    if (!counted.empty()) v.reasons.push_back("process running: " + counted);
    if (in.other_user_cpu_pct > 1.0) v.reasons.push_back("cpu: a process of another user uses " + detail::fmt(in.other_user_cpu_pct) + " % of the CPU (limit 1 %)");
    if (in.gpu_checked) {
        if (in.smi_missing) {
            v.reasons.push_back("nvidia-smi was not found: the GPU cannot be checked");
        } else {
            if (in.gpu_util_pct.empty()) v.reasons.push_back("utilisation: no GPU samples");
            else if (!(mean(in.gpu_util_pct) < 3.0)) v.reasons.push_back("utilisation: mean GPU utilisation " + detail::fmt(mean(in.gpu_util_pct)) + " % (limit 3 %)");
            if (in.gpu_mem_used_mib.empty()) {
                v.reasons.push_back("memory: no GPU memory samples");
            } else {
                const double top = *std::max_element(in.gpu_mem_used_mib.begin(), in.gpu_mem_used_mib.end());
                if (!(top < 1536.0)) v.reasons.push_back("memory: GPU memory used " + detail::fmt(top) + " MiB (limit 1.5 GiB)");
            }
        }
    }
    if (in.cpu_total_pct.empty()) v.reasons.push_back("cpu: no CPU samples");
    else if (!(mean(in.cpu_total_pct) < 8.0)) v.reasons.push_back("cpu: mean total CPU load " + detail::fmt(mean(in.cpu_total_pct)) + " % (limit 8 %)");
    v.quiet = v.reasons.empty();
    if (!v.quiet) {
        v.kind = "not_quiet";
        v.text = "not quiet: ";
        for (std::size_t i = 0; i < v.reasons.size(); ++i) v.text += (i ? "; " : "") + v.reasons[i];
    }
    return v;
}

Json quiet_json(const QuietInput& in) {
    const QuietVerdict v = quiet_verdict(in);
    Json j = Json::object();
    j["verdict"] = v.quiet ? "quiet" : "not_quiet";
    Json reasons = Json::array();
    for (const std::string& r : v.reasons) reasons.push_back(r);
    j["reasons"] = reasons;
    j["kind"] = v.kind;
    Json s = Json::object();
    s["gpu_util_pct"] = numbers(in.gpu_util_pct);
    s["gpu_mem_used_mib"] = numbers(in.gpu_mem_used_mib);
    s["cpu_total_pct"] = numbers(in.cpu_total_pct);
    s["compute_processes"] = processes_json(in.compute_processes);
    s["processes"] = processes_json(in.processes);
    s["other_user_cpu_pct"] = in.other_user_cpu_pct;
    s["gpu_checked"] = in.gpu_checked;
    s["smi_missing"] = in.smi_missing;
    s["power_plan"] = in.power_plan;
    s["on_ac"] = in.on_ac;
    j["samples"] = s;
    return j;
}

namespace detail {

namespace {

#ifdef _WIN32
struct CpuTimes { unsigned long long idle = 0, busy_and_idle = 0; };
CpuTimes cpu_times() {
    FILETIME i, k, u;
    GetSystemTimes(&i, &k, &u);
    auto v = [](const FILETIME& f) { return (static_cast<unsigned long long>(f.dwHighDateTime) << 32) | f.dwLowDateTime; };
    return {v(i), v(k) + v(u)};
}

std::vector<std::string> csv_fields(const std::string& line) {
    std::vector<std::string> out;
    std::string cur;
    bool in_quote = false;
    for (const char c : line) {
        if (c == '"') in_quote = !in_quote;
        else if (c == ',' && !in_quote) { out.push_back(cur); cur.clear(); }
        else if (c != '\r') cur += c;
    }
    out.push_back(cur);
    return out;
}
#endif

std::vector<double> number_array(const Json& j, const char* key) {
    std::vector<double> v;
    if (j.has(key))
        for (std::size_t i = 0; i < j.at(key).size(); ++i) v.push_back(j.at(key).at(i).as_number());
    return v;
}

std::vector<ProcessSample> process_array(const Json& j, const char* key) {
    std::vector<ProcessSample> v;
    if (j.has(key))
        for (std::size_t i = 0; i < j.at(key).size(); ++i) v.push_back(ProcessSample{j.at(key).at(i).at("name").as_string(), j.at(key).at(i).at("cpu_pct").as_number()});
    return v;
}

}

QuietInput quiet_input_from_json(const Json& samples) {
    QuietInput in;
    in.gpu_util_pct = number_array(samples, "gpu_util_pct");
    in.gpu_mem_used_mib = number_array(samples, "gpu_mem_used_mib");
    in.cpu_total_pct = number_array(samples, "cpu_total_pct");
    in.compute_processes = process_array(samples, "compute_processes");
    in.processes = process_array(samples, "processes");
    if (samples.has("other_user_cpu_pct")) in.other_user_cpu_pct = samples.at("other_user_cpu_pct").as_number();
    if (samples.has("gpu_checked")) in.gpu_checked = samples.at("gpu_checked").as_bool();
    if (samples.has("smi_missing")) in.smi_missing = samples.at("smi_missing").as_bool();
    if (samples.has("power_plan")) in.power_plan = samples.at("power_plan").as_string();
    if (samples.has("on_ac")) in.on_ac = samples.at("on_ac").as_bool();
    return in;
}

QuietInput observe_quiet(const std::string& smi, bool nvidia) {
    QuietInput in;
    in.gpu_checked = nvidia;
    in.smi_missing = nvidia && smi.empty();
    const bool gpu = nvidia && !smi.empty();
    for (int i = 0; i < 10; ++i) {
#ifdef _WIN32
        const CpuTimes a = cpu_times();
#endif
        std::this_thread::sleep_for(std::chrono::seconds(1));
#ifdef _WIN32
        const CpuTimes b = cpu_times();
        const double total = static_cast<double>(b.busy_and_idle - a.busy_and_idle);
        if (total > 0.0) in.cpu_total_pct.push_back(100.0 * (1.0 - static_cast<double>(b.idle - a.idle) / total));
#endif
        if (gpu) {
            for (const auto& row : parse_csv_numbers(smi_query_gpu(smi, "utilization.gpu,memory.used")))
                if (row.size() >= 2 && !std::isnan(row[0]) && !std::isnan(row[1])) {
                    in.gpu_util_pct.push_back(row[0]);
                    in.gpu_mem_used_mib.push_back(row[1]);
                }
        }
    }
#ifdef _WIN32
    const std::string own_pid = std::to_string(GetCurrentProcessId());
    const std::string own_account = env_value("USERDOMAIN") + "\\" + env_value("USERNAME");
    std::map<std::string, std::pair<std::string, std::string>> by_pid;
    std::istringstream tl(run_capture("tasklist /v /fo csv /nh"));
    std::string line;
    while (std::getline(tl, line)) {
        const std::vector<std::string> f = csv_fields(line);
        if (f.size() < 7 || f[1] == own_pid) continue;
        by_pid[f[1]] = {f[0], f[6]};
    }
    const std::string ps = run_capture(
        "powershell -NoProfile -Command \"Get-CimInstance Win32_PerfFormattedData_PerfProc_Process | Where-Object { $_.Name -ne '_Total' -and $_.Name -ne 'Idle' } | ForEach-Object { '{0},{1}' -f $_.IDProcess, $_.PercentProcessorTime }\"");
    SYSTEM_INFO si;
    GetSystemInfo(&si);
    std::map<std::string, double> share;
    std::istringstream pc(ps);
    while (std::getline(pc, line)) {
        const std::vector<std::string> f = split(trim(line), ',');
        if (f.size() == 2) share[f[0]] = std::atof(f[1].c_str()) / static_cast<double>(si.dwNumberOfProcessors);
    }
    for (const auto& [pid, who] : by_pid) {
        const double cpu = share.count(pid) ? share[pid] : 0.0;
        in.processes.push_back(ProcessSample{who.first, cpu});
        if (is_other_user_account(who.second, own_account)) in.other_user_cpu_pct = std::max(in.other_user_cpu_pct, cpu);
    }
    if (gpu) {
        std::istringstream apps(smi_query_apps(smi));
        while (std::getline(apps, line)) {
            const std::vector<std::string> f = split(line, ',');
            if (f.size() < 2) continue;
            const std::string pid = trim(f[0]);
            in.compute_processes.push_back(ProcessSample{base_name(trim(f[1])), share.count(pid) ? share[pid] : 0.0});
        }
    }
    const std::string plan = run_capture("powercfg /getactivescheme");
    const std::size_t open = plan.find('('), close = plan.find(')', open == std::string::npos ? 0 : open);
    if (open != std::string::npos && close != std::string::npos) in.power_plan = plan.substr(open + 1, close - open - 1);
    SYSTEM_POWER_STATUS sps;
    in.on_ac = GetSystemPowerStatus(&sps) != 0 && sps.ACLineStatus == 1;
#endif
    return in;
}

}
}
