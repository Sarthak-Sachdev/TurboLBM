#pragma once

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <span>
#include <string>
#include <string_view>
#include <vector>

#include "model/model.hpp"

namespace turbolbm::sim::bench {

class Json {
public:
    enum class Type { null, boolean, number, string, array, object };
    Json();
    Json(std::nullptr_t);
    Json(bool);
    Json(int);
    Json(std::uint32_t);
    Json(std::int64_t);
    Json(std::uint64_t);
    Json(double);
    Json(const char*);
    Json(std::string);
    static Json array();
    static Json object();
    Type type() const;
    bool as_bool() const;
    double as_number() const;
    const std::string& as_string() const;
    std::size_t size() const;
    const Json& at(std::size_t i) const;
    bool has(std::string_view key) const;
    const Json& at(std::string_view key) const;
    Json& operator[](std::string_view key);
    void push_back(Json);
    std::string dump() const;
    static Json parse(std::string_view text);

private:
    Type type_ = Type::null;
    bool b_ = false;
    double n_ = 0.0;
    std::string s_;
    std::vector<std::string> keys_;
    std::vector<Json> vals_;
};

Json rep_record_template();

struct Defaults { std::filesystem::path modules_dir, repo_dir; };
int bench_main(std::span<const std::string> args, const Defaults&);

struct Stats { double median, min, max, spread_pct; std::size_t n; };
Stats stats(std::span<const double>);
std::uint32_t traffic_bytes(model::Elem storage, bool writing, std::uint32_t q = 19);
double roofline_mlups(double gbs, std::uint32_t bytes);
double efficiency(double mlups, double gbs, std::uint32_t bytes);

struct CaseSpec { std::string name, baseline, storage, wall, flavour, walls; bool fast_math = false, fold = false, f16s_software = false; };
std::span<const CaseSpec> case_list();
model::ModelConfig make_config(const CaseSpec&, std::uint32_t size, model::LaunchShape);

struct BusyVerdict { bool refuse; std::string reason; };
BusyVerdict busy_verdict(std::string_view smi_gpu_csv, std::string_view smi_apps_csv, std::uint64_t need_bytes);

BusyVerdict busy_after_retries(std::span<const BusyVerdict> verdicts);

std::string device_slug(std::string_view device_name);

struct HistoryRow {
    std::string utc, git_commit, turbolbm_version, case_name, device, driver, platform;
    std::uint32_t size = 0, reps = 0;
    double median_mlups = 0.0, spread_pct = 0.0;
    std::string best_shape;
    std::uint32_t best_work_group = 0;
};
bool regression(std::span<const HistoryRow>, const HistoryRow& now);

}
