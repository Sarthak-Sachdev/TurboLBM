#include <algorithm>
#include <charconv>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <mutex>
#include <thread>

#include "base/util.hpp"
#include "sim/bench/internal.hpp"

namespace turbolbm::sim::bench {
namespace detail {

namespace {

constexpr std::uint64_t kMiB = 1048576ull;

double to_number(const std::string& cell) {
    const std::string t = trim(cell);
    double v = 0.0;
    const auto r = std::from_chars(t.data(), t.data() + t.size(), v);
    if (t.empty() || r.ec != std::errc() || r.ptr != t.data() + t.size()) return std::nan("");
    return v;
}

}

std::vector<std::vector<double>> parse_csv_numbers(std::string_view text) {
    std::vector<std::vector<double>> rows;
    for (const std::string& line : split(text, '\n')) {
        if (trim(line).empty()) continue;
        std::vector<double> row;
        for (const std::string& cell : split(line, ',')) row.push_back(to_number(cell));
        rows.push_back(std::move(row));
    }
    return rows;
}

std::string find_nvidia_smi(const std::string& explicit_path) {
    if (!explicit_path.empty()) return fs::exists(explicit_path) ? explicit_path : std::string();
#ifdef _WIN32
    const char* names[] = {"nvidia-smi.exe"};
    const char sep = ';';
#else
    const char* names[] = {"nvidia-smi"};
    const char sep = ':';
#endif
    const std::string path = env_value("PATH");
    for (const std::string& dir : split(path, sep)) {
        if (dir.empty()) continue;
        for (const char* n : names) {
            std::error_code ec;
            const fs::path p = fs::path(dir) / n;
            if (fs::exists(p, ec)) return p.string();
        }
    }
#ifdef _WIN32
    for (const char* p : {"C:\\Windows\\System32\\nvidia-smi.exe", "C:\\Program Files\\NVIDIA Corporation\\NVSMI\\nvidia-smi.exe"}) {
        std::error_code ec;
        if (fs::exists(p, ec)) return p;
    }
#endif
    return {};
}

std::string smi_query_gpu(const std::string& smi, const std::string& what) {
    return run_capture("\"" + smi + "\" --query-gpu=" + what + " --format=csv,noheader,nounits");
}

std::string smi_query_apps(const std::string& smi) {
    return run_capture("\"" + smi + "\" --query-compute-apps=pid,process_name,used_memory --format=csv,noheader,nounits");
}

struct Sampler::Impl {
    std::string smi;
    std::thread th;
    std::mutex m;
    std::condition_variable cv;
    bool stop = false;
    Json samples = Json::array();
    std::chrono::steady_clock::time_point t0;

    void take() {
        const std::string text = smi_query_gpu(smi, "utilization.gpu,memory.used,clocks.sm,clocks.mem,power.draw,temperature.gpu");
        const auto rows = parse_csv_numbers(text);
        if (rows.empty() || rows[0].size() < 6 || std::isnan(rows[0][0])) return;
        static const char* keys[] = {"util", "mem_used_mib", "sm_mhz", "mem_mhz", "power_w", "temp_c"};
        Json s = Json::object();
        s["t_s"] = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        for (std::size_t i = 0; i < 6; ++i) s[keys[i]] = std::isnan(rows[0][i]) ? Json() : Json(rows[0][i]);
        samples.push_back(std::move(s));
    }
    void loop() {
        t0 = std::chrono::steady_clock::now();
        for (;;) {
            take();
            std::unique_lock<std::mutex> lk(m);
            if (cv.wait_for(lk, std::chrono::milliseconds(500), [&] { return stop; })) return;
        }
    }
};

Sampler::Sampler(std::string smi) : impl_(new Impl) { impl_->smi = std::move(smi); }
Sampler::~Sampler() {
    if (impl_->th.joinable()) {
        {
            std::lock_guard<std::mutex> lk(impl_->m);
            impl_->stop = true;
        }
        impl_->cv.notify_all();
        impl_->th.join();
    }
    delete impl_;
}
void Sampler::start() {
    if (impl_->smi.empty()) return;
    impl_->th = std::thread([this] { impl_->loop(); });
}
Json Sampler::stop() {
    if (impl_->th.joinable()) {
        {
            std::lock_guard<std::mutex> lk(impl_->m);
            impl_->stop = true;
        }
        impl_->cv.notify_all();
        impl_->th.join();
    }
    return impl_->samples;
}

}

BusyVerdict busy_after_retries(std::span<const BusyVerdict> verdicts) {
    if (verdicts.empty()) return {false, ""};
    for (const BusyVerdict& v : verdicts)
        if (!v.refuse) return {false, ""};
    return verdicts.back();
}

BusyVerdict busy_verdict(std::string_view smi_gpu_csv, std::string_view smi_apps_csv, std::uint64_t need_bytes) {
    using namespace detail;
    BusyVerdict v{false, ""};
    auto add = [&](const std::string& why) {
        v.refuse = true;
        if (!v.reason.empty()) v.reason += "; ";
        v.reason += why;
    };

    double total = 0.0, used = 0.0, usum = 0.0;
    std::size_t nsamples = 0;
    for (const std::vector<double>& row : parse_csv_numbers(smi_gpu_csv)) {
        if (row.size() < 3 || std::isnan(row[0]) || std::isnan(row[1])) continue;
        if (nsamples == 0) total = row[0];
        used = std::max(used, row[1]);
        if (!std::isnan(row[2])) usum += row[2];
        ++nsamples;
    }
    if (nsamples > 0) {
        const std::uint64_t total_mib = static_cast<std::uint64_t>(std::llround(total)), used_mib = static_cast<std::uint64_t>(std::llround(used));
        const std::uint64_t free_bytes = (total_mib > used_mib ? total_mib - used_mib : 0) * kMiB;
        if (free_bytes < need_bytes)
            add("not enough free memory: " + std::to_string(free_bytes / kMiB) + " MiB free of " + std::to_string(total_mib) + " MiB, " + std::to_string((need_bytes + kMiB - 1) / kMiB) + " MiB needed");
        const double mean = usum / static_cast<double>(nsamples);
        if (mean > 10.0) add("GPU utilisation " + fmt(mean) + " % (mean of " + std::to_string(nsamples) + " samples) is above 10 %");

        for (const std::string& line : split(smi_apps_csv, '\n')) {
            if (trim(line).empty()) continue;
            const std::vector<std::string> f = split(line, ',');
            if (f.size() < 3) continue;
            const double mib = to_number(f.back());
            if (std::isnan(mib)) continue;
            if (mib * 2.0 > total) {
                std::string name;
                for (std::size_t i = 1; i + 1 < f.size(); ++i) name += (i > 1 ? "," : "") + trim(f[i]);
                add("process " + trim(f[0]) + " (" + name + ") uses " + fmt(mib) + " MiB of " + fmt(total) + " MiB");
            }
        }
    }
    return v;
}

}
