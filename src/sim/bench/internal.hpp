#pragma once

#include <array>
#include <cstdint>
#include <filesystem>
#include <initializer_list>
#include <map>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <vector>

#include "sim/bench/bench.hpp"

namespace turbolbm::sim::bench::detail {

namespace fs = std::filesystem;

inline constexpr double kBandwidthSpreadLimitPct = 3.0;

std::string read_text_file(const fs::path&);
void write_text_file(const fs::path&, const std::string&);
void append_text_file(const fs::path&, const std::string&);
std::vector<Json> read_jsonl(const fs::path&);
std::string fmt(double);
std::string csv_cell(const std::string&);
std::string utc_now();
std::int64_t utc_seconds(std::string_view);
std::string lower(std::string_view);
std::vector<std::string> split(std::string_view, char sep);
std::string trim(std::string_view);
std::string new_invocation_id();
std::uint64_t host_peak_bytes();
std::string run_capture(const std::string& command);
std::string git_commit(const fs::path& repo, const fs::path& out = {});
std::string turbolbm_version(const fs::path& repo);
std::string compiler_text();

struct Options {
    std::map<std::string, std::string> kv;
    bool has(const std::string& k) const { return kv.count(k) != 0; }
    std::string get(const std::string& k, const std::string& def = "") const {
        const auto it = kv.find(k);
        return it == kv.end() ? def : it->second;
    }
    std::uint64_t get_u(const std::string& k, std::uint64_t def) const;
    double get_d(const std::string& k, double def) const;
};
bool parse_options(std::span<const std::string> args, std::size_t from, std::initializer_list<const char*> allowed, Options& out);

std::string find_nvidia_smi(const std::string& explicit_path);
std::vector<std::vector<double>> parse_csv_numbers(std::string_view text);
std::string smi_query_gpu(const std::string& smi, const std::string& what);
std::string smi_query_apps(const std::string& smi);

class Sampler {
public:
    explicit Sampler(std::string smi);
    ~Sampler();
    void start();
    Json stop();
private:
    struct Impl;
    Impl* impl_;
};

struct SweepPoint { std::string storage, shape; std::uint32_t work_group = 0; double median = 0.0, spread_pct = 0.0; std::size_t n = 0; };
std::vector<SweepPoint> sweep_points(const std::vector<Json>& recs);
const SweepPoint* top_point(const std::vector<SweepPoint>&, const std::string& storage);
const SweepPoint* best_point(const std::vector<SweepPoint>&, const std::string& storage);
const SweepPoint* default_point(const std::vector<SweepPoint>&, const std::string& storage);
void write_sweep_csv(const fs::path& dir, const std::vector<Json>& recs, const std::map<std::string, double>& reference);

int cmd_list_devices(std::span<const std::string> args);
int cmd_bandwidth(std::span<const std::string> args, const Defaults&);
int cmd_run(std::span<const std::string> args, const Defaults&);
int cmd_sweep(std::span<const std::string> args, const Defaults&);
int cmd_summarize(std::span<const std::string> args, const Defaults&);
int cmd_history(std::span<const std::string> args, const Defaults&);
int cmd_gate(std::span<const std::string> args, const Defaults&);

std::pair<std::vector<std::uint8_t>, std::uint64_t> wall_flags(std::string_view walls, std::uint32_t size);
std::pair<std::vector<std::uint8_t>, std::uint64_t> wall_flags(std::string_view walls, std::array<std::uint32_t, 3> box);

}
