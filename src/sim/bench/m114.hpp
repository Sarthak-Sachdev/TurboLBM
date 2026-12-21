#pragma once

#include <array>
#include <cstdint>
#include <filesystem>
#include <map>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "sim/bench/bench.hpp"

namespace turbolbm::sim::bench {

struct Geometry { std::string kind = "plain"; std::uint32_t bodies = 0, radius = 0; };
struct RunExtras {
    std::string lattice = "d3q19", op = "srt";
    std::optional<double> tau;
    std::optional<std::array<std::uint32_t, 3>> box;
    std::string schedule = "prototype";
    std::vector<std::string> modules_extra;
    std::optional<std::uint32_t> health_interval;
    Geometry geometry;
    std::optional<std::pair<std::uint32_t, std::uint32_t>> series;
    std::string variant = "production";
    std::filesystem::path cache_dir;
    bool quiet_check = false;
    std::uint32_t busy_looks = 5;
    std::string body_select = "group";
    std::optional<std::uint64_t> expect_bytes;
    std::filesystem::path quiet_samples;
    std::string force_pass;
};
RunExtras parse_run_extras(const std::map<std::string, std::string>& kv);

std::span<const CaseSpec> f16c_cases();
const CaseSpec* find_case_spec(std::string_view name);
model::ModelConfig make_config_ext(const CaseSpec&, const RunExtras&, std::array<std::uint32_t, 3> box, model::LaunchShape);

std::vector<std::string> test_variant_names();
std::vector<std::string> variant_names();
struct VariantInput { std::uint32_t q = 0; std::vector<float> mrt_q; };
struct VariantResult { std::string text; std::size_t replacements = 0; };
VariantResult apply_variant(std::string_view name, std::string_view program_text, const VariantInput&);

struct ProcessSample { std::string name; double cpu_pct = 0.0; };
struct QuietInput {
    std::vector<double> gpu_util_pct, gpu_mem_used_mib, cpu_total_pct;
    std::vector<ProcessSample> compute_processes;
    std::vector<ProcessSample> processes;
    double other_user_cpu_pct = 0.0;
    bool gpu_checked = true;
    bool smi_missing = false;
    std::string power_plan;
    bool on_ac = false;
};
struct QuietVerdict { bool quiet = false; std::vector<std::string> reasons; std::string kind, text; };
bool process_counts(const ProcessSample&);
QuietVerdict quiet_verdict(const QuietInput&);
Json quiet_json(const QuietInput&);
bool is_listed_process(std::string_view image_name);
bool repetition_disturbed(std::span<const double> other_cpu_pct, std::span<const ProcessSample> seen);
bool is_other_user_account(std::string_view account, std::string_view own_account);

Json parse_kinfo_log(std::string_view log);

int m114_main(std::span<const std::string> args, const Defaults&);

}
