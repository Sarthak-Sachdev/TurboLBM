#include <doctest/doctest.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstring>
#include <filesystem>
#include <format>
#include <fstream>
#include <map>
#include <set>
#include <sstream>
#include <string>
#include <vector>

#include "l3_rig.hpp"
#include "l3_cases.hpp"

using namespace turbolbm_l3;

namespace {

struct Pass {
    std::string label;
    std::vector<Rec> rows;
};

std::string read_commit() {
    namespace fs = std::filesystem;
    const fs::path root(TURBOLBM_SOURCE_DIR);
    const auto read_first = [](const fs::path& p) {
        std::ifstream in(p);
        std::string l;
        std::getline(in, l);
        while (!l.empty() && (l.back() == '\r' || l.back() == ' ')) l.pop_back();
        return l;
    };
    fs::path git = root / ".git";
    if (fs::is_regular_file(git)) {
        const std::string l = read_first(git);
        if (l.rfind("gitdir: ", 0) != 0) return {};
        git = fs::path(l.substr(8));
    }
    if (!fs::is_directory(git)) return {};
    const std::string head = read_first(git / "HEAD");
    if (head.rfind("ref: ", 0) != 0) return head;
    const std::string ref = head.substr(5);
    fs::path common = git;
    if (fs::is_regular_file(git / "commondir")) common = (git / read_first(git / "commondir")).lexically_normal();
    for (const fs::path& base : {git, common})
        if (fs::is_regular_file(base / ref)) return read_first(base / ref);
    std::ifstream packed(common / "packed-refs");
    for (std::string l; std::getline(packed, l);)
        if (l.size() > 41 && l.compare(l.size() - ref.size(), ref.size(), ref) == 0) return l.substr(0, 40);
    return {};
}

bool bits_equal(double a, double b) { return std::memcmp(&a, &b, sizeof(double)) == 0; }

struct RunInfo {
    std::string key;
    std::array<std::optional<double>, 4> v;
};

}

TEST_CASE("re-freeze of the L3 thresholds: both variants, twice each; candidate file, freeze.csv" * doctest::test_suite("freeze")) {
    require_gpu(be::test_device());
    tier_ref() = "freeze";
    Recorder rec;
    recorder() = &rec;
    std::vector<Pass> passes;
    const auto run_pass = [&](Variant v, const std::string& label, bool big_stokes) {
        variant_override() = v;
        rec.rows.clear();
        const auto t0 = std::chrono::steady_clock::now();
        couette_f32_cases("freeze");
        p2_f32_cases();
        p2_static_field_case();
        p2_analytic_case();
        p3_f32_cases();
        p3r_f32_cases();
        sw_f32_cases();
        tg_f32_cases();
        stokes_reduced_case();
        if (big_stokes) stokes_s1_s2_cases();
        passes.push_back({label, rec.rows});
        MESSAGE("[freeze pass " << label << "] " << rec.rows.size() << " values in " << std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count() << " s");
    };
    run_pass(Variant::two_array, "two_array #1", false);
    run_pass(Variant::two_array, "two_array #2", false);
    run_pass(Variant::inplace, "inplace #1", true);
    run_pass(Variant::inplace, "inplace #2", true);
    variant_override() = Variant::inplace;
    rec.rows.clear();
    couette_16bit_cases("freeze");
    p2_16bit_cases();
    p3_16bit_cases();
    sw_16bit_cases();
    tg_16bit_cases();
    stokes_16bit_cases();
    const std::vector<Rec> rows16 = rec.rows;
    recorder() = nullptr;
    variant_override() = std::nullopt;

    std::map<std::string, RunInfo> runs;
    for (std::size_t p = 0; p < passes.size(); ++p)
        for (const Rec& r : passes[p].rows) {
            RunInfo& ri = runs[r.run_key];
            ri.key = r.key;
            if (ri.v[p].has_value()) FAIL("run key recorded twice in one pass: " << r.run_key);
            ri.v[p] = r.value;
        }
    std::vector<std::string> unequal, missing;
    TextCsv runs_csv("run_key,case_key,two_array_1,two_array_2,inplace_1,inplace_2,all_equal");
    for (const auto& [rk, ri] : runs) {
        const bool big = rk.find("L256") != std::string::npos;
        std::vector<double> present;
        bool miss = false;
        for (std::size_t p = 0; p < 4; ++p) {
            const bool want = !big || p >= 2;
            if (want && !ri.v[p]) miss = true;
            if (!want && ri.v[p]) miss = true;
            if (ri.v[p]) present.push_back(*ri.v[p]);
        }
        bool eq = !present.empty();
        for (const double d : present) eq = eq && bits_equal(d, present.front());
        if (miss) missing.push_back(rk);
        if (!eq) unequal.push_back(rk);
        const auto val = [&](std::size_t p) { return ri.v[p] ? *ri.v[p] : std::nan(""); };
        runs_csv.row(rk + "," + ri.key, {val(0), val(1), val(2), val(3), eq ? 1.0 : 0.0});
    }
    for (const std::string& u : unequal) MESSAGE("[freeze DEFECT] the four values differ for the run " << u << " (case " << runs[u].key << "): not frozen");
    for (const std::string& m : missing) MESSAGE("[freeze DEFECT] a pass lacks the run " << m);
    MESSAGE("[freeze] " << runs.size() << " run keys; unequal " << unequal.size() << ", missing " << missing.size());
    CHECK(unequal.empty());
    CHECK(missing.empty());

    const std::string committed_text = [] {
        std::ifstream in(frozen_path_for(std::nullopt), std::ios::binary);
        return std::string((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
    }();
    toml::table cand = parse_frozen_text(committed_text);
    std::vector<std::string> case_keys;
    for (const auto& [k, node] : cand)
        if (node.is_table() && std::string(k.str()) != "provenance" && std::string(k.str()) != "baseline") case_keys.emplace_back(k.str());
    const auto worst16 = [&](const std::string& key, const std::string& store) {
        double w = std::nan("");
        for (const Rec& r : rows16)
            if (r.key == key && r.store == store) w = std::isnan(w) ? r.value : std::max(w, r.value);
        return w;
    };
    TextCsv csv("key,published,reference_old,m_ref,m_prod,repeat_equal,R,threshold_old,threshold_new,ratio_m_ref_to_reference_old,ratio_min,ratio_max,finding,f16s_worst,f16c_worst");
    std::vector<std::string> flagged;
    const Provenance dev = [&] {
        const be::DeviceInfo& i = be::test_device().info();
        const std::filesystem::path d = output_dir("freeze", "freeze");
        const std::string preset = d.parent_path().parent_path().parent_path().filename().string();
        return Provenance{i.name, i.driver, i.platform, std::format("{:%Y-%m-%dT%H:%M:%SZ}", std::chrono::floor<std::chrono::seconds>(std::chrono::system_clock::now())), read_commit().empty() ? "(fill in at the commit)" : read_commit(), preset, "two_array"};
    }();
    for (const std::string& key : case_keys) {
        const Frozen f = frozen_from(cand, key);
        toml::table& kt = *cand.get_as<toml::table>(key);
        if (f.kind == "band") continue;
        const bool in_place_only = f.variant == "inplace";
        double m_ref = std::nan(""), m_prod = std::nan("");
        double rmin = std::nan(""), rmax = std::nan("");
        bool eq = true;
        bool any = false;
        for (const auto& [rk, ri] : runs) {
            if (ri.key != key) continue;
            const std::size_t first = in_place_only ? 2 : 0;
            if (!ri.v[first]) continue;
            any = true;
            m_ref = std::isnan(m_ref) ? *ri.v[first] : std::max(m_ref, *ri.v[first]);
            m_prod = std::isnan(m_prod) ? *ri.v[2] : std::max(m_prod, *ri.v[2]);
            const double rr = *ri.v[first] / (f.reference_spec ? *f.reference_spec : f.threshold);
            rmin = std::isnan(rmin) ? rr : std::min(rmin, rr);
            rmax = std::isnan(rmax) ? rr : std::max(rmax, rr);
            for (const auto& o : ri.v)
                if (o && !bits_equal(*o, *ri.v[first])) eq = false;
        }
        if (!any) {
            MESSAGE("[freeze] no run recorded for the key " << key << ": left as it is");
            CHECK(false);
            continue;
        }
        const double R = f.published ? std::max(*f.published, m_ref) : m_ref;
        const double thr_new = ceil2(1.5 * R);
        const double ref_old = f.reference_spec ? *f.reference_spec : f.threshold;
        const double ratio = m_ref / ref_old;
        const bool finding = ratio < 0.5 || ratio > 2.0;
        if (finding) flagged.push_back(key);
        csv.row(key, {f.published.value_or(0.0), ref_old, m_ref, m_prod, eq ? 1.0 : 0.0, R, f.threshold, thr_new, ratio, rmin, rmax, finding ? 1.0 : 0.0, worst16(key, "f16s"), worst16(key, "f16c")});
        kt.insert_or_assign("threshold", thr_new);
        kt.insert_or_assign("factor", 1.5);
        kt.insert_or_assign("source", "device");
        kt.insert_or_assign("measured", m_ref);
        if (key == "S3") {
            kt.insert_or_assign("kind", "discretisation");
            kt.insert_or_assign("reference_spec", ref_old);
        }
        if (f.kind == "design" && key != "S3") kt.insert_or_assign("kind", "discretisation");
    }
    for (const std::string& k : flagged) {
        const Frozen f = frozen_from(cand, k);
        MESSAGE("[freeze FINDING] " << k << ": the reference error measured on the device is outside 0.5 to 2 times the one stated before (new threshold " << f.threshold << ")");
    }
    toml::table& prov = *cand.get_as<toml::table>("provenance");
    prov.insert_or_assign("device", dev.device);
    prov.insert_or_assign("driver", dev.driver);
    prov.insert_or_assign("platform", dev.platform);
    prov.insert_or_assign("date", dev.date);
    prov.insert_or_assign("commit", dev.commit);
    prov.insert_or_assign("preset", dev.preset);
    prov.insert_or_assign("variant", dev.variant);
    cand.insert_or_assign("baseline", toml::table{});
    toml::table& base = *cand.get_as<toml::table>("baseline");
    for (const auto& [rk, ri] : runs) {
        if (ri.v[2]) base.insert_or_assign(rk, *ri.v[2]);
    }
    const std::filesystem::path dir = output_dir("freeze", "freeze");
    {
        std::ofstream out(dir / "frozen.toml", std::ios::binary);
        out << "# CANDIDATE of the re-freeze of the L3 thresholds (VAL-10), written by the suite freeze; to be reviewed and committed by a person, never written into the source tree.\n"
               "# Same schema as tests/l3/data/frozen.toml; source = \"device\"; [provenance] names the device, driver, platform, date, commit of HEAD at the run, preset and the reference variant; threshold = ceil2(1.5 R) with R = max(published, measured on the reference variant);\n"
               "# `measured` is the value m_ref of the key (informative); [baseline] holds the production (in-place) value of every run key. Run the tests against it with  TURBOLBM_L3_FROZEN=<this file>.\n\n"
            << cand << "\n";
    }
    csv.write(dir / "freeze.csv");
    runs_csv.write(dir / "freeze_runs.csv");
    MESSAGE("[freeze] candidate file " << (dir / "frozen.toml").string() << "; " << flagged.size() << " keys outside 0.5 to 2");
    CHECK(!case_keys.empty());
}
