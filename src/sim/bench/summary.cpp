#include <algorithm>
#include <array>
#include <cmath>
#include <iostream>
#include <set>

#include "base/error.hpp"
#include "sim/bench/internal.hpp"
#include "sim/bench/m114.hpp"

namespace turbolbm::sim::bench::detail {

namespace {

constexpr double kGate = 0.95;
constexpr double kHostLimit = 0.10;
constexpr double kOd6 = 0.90;

struct CaseData {
    std::string name;
    std::vector<const Json*> reps;
};

Json num_or_null(std::optional<double> v) { return v ? Json(*v) : Json(); }

bool is_ok_rep(const Json& r) { return r.has("status") && r.at("status").as_string() == "ok"; }
bool is_sweep(const Json& r) { return r.has("sweep") && r.at("sweep").type() == Json::Type::boolean && r.at("sweep").as_bool(); }

std::vector<double> mlups_of(const CaseData& c) {
    std::vector<double> v;
    for (const Json* r : c.reps) v.push_back(r->at("run").at("mlups").as_number());
    return v;
}

std::vector<double> utils_of(const CaseData& c) {
    std::vector<double> v;
    for (const Json* r : c.reps) {
        if (!r->has("gpu_samples")) continue;
        std::vector<double> u;
        for (std::size_t i = 0; i < r->at("gpu_samples").size(); ++i) {
            const Json& g = r->at("gpu_samples").at(i);
            if (g.has("util") && g.at("util").type() == Json::Type::number) u.push_back(g.at("util").as_number());
        }
        if (u.size() >= 3) v.insert(v.end(), u.begin() + 1, u.end() - 1);
    }
    return v;
}

struct UsageError : std::runtime_error {
    using std::runtime_error::runtime_error;
};

std::optional<model::Elem> elem_of(const std::string& storage) {
    if (storage == "f32") return model::Elem::f32;
    if (storage == "f16s") return model::Elem::f16s;
    if (storage == "f16c") return model::Elem::f16c;
    return std::nullopt;
}

double mean_of(const std::vector<double>& v) {
    double s = 0.0;
    for (const double x : v) s += x;
    return s / static_cast<double>(v.size());
}

std::vector<std::string> split_csv_line(const std::string& line) {
    std::vector<std::string> out;
    std::string cur;
    bool quoted = false;
    for (std::size_t i = 0; i < line.size(); ++i) {
        const char c = line[i];
        if (quoted) {
            if (c == '"' && i + 1 < line.size() && line[i + 1] == '"') {
                cur += '"';
                ++i;
            } else if (c == '"') {
                quoted = false;
            } else {
                cur += c;
            }
        } else if (c == '"') {
            quoted = true;
        } else if (c == ',') {
            out.push_back(cur);
            cur.clear();
        } else if (c != '\r') {
            cur += c;
        }
    }
    out.push_back(cur);
    return out;
}

const char* const kHistoryHeader = "utc,git_commit,turbolbm_version,case,device,driver,platform,size,reps,median_mlups,spread_pct,best_shape,best_work_group";

std::vector<HistoryRow> read_history(const fs::path& p) {
    std::vector<HistoryRow> rows;
    if (!fs::exists(p)) return rows;
    bool header = true;
    for (const std::string& line : split(read_text_file(p), '\n')) {
        if (trim(line).empty()) continue;
        if (header) {
            header = false;
            continue;
        }
        const std::vector<std::string> f = split_csv_line(line);
        if (f.size() < 13) continue;
        HistoryRow r;
        r.utc = f[0]; r.git_commit = f[1]; r.turbolbm_version = f[2]; r.case_name = f[3]; r.device = f[4]; r.driver = f[5]; r.platform = f[6];
        r.size = static_cast<std::uint32_t>(std::strtoul(f[7].c_str(), nullptr, 10));
        r.reps = static_cast<std::uint32_t>(std::strtoul(f[8].c_str(), nullptr, 10));
        r.median_mlups = std::strtod(f[9].c_str(), nullptr);
        r.spread_pct = std::strtod(f[10].c_str(), nullptr);
        r.best_shape = f[11];
        r.best_work_group = static_cast<std::uint32_t>(std::strtoul(f[12].c_str(), nullptr, 10));
        rows.push_back(std::move(r));
    }
    return rows;
}

}

std::vector<SweepPoint> sweep_points(const std::vector<Json>& recs) {
    struct Acc { SweepPoint p; std::vector<double> v; };
    std::vector<Acc> acc;
    for (const Json& r : recs) {
        if (!is_ok_rep(r) || !is_sweep(r)) continue;
        const std::string st = r.at("config").at("storage").as_string(), sh = r.at("config").at("shape").as_string();
        const std::uint32_t wg = static_cast<std::uint32_t>(r.at("config").at("work_group").as_number());
        Acc* a = nullptr;
        for (Acc& x : acc)
            if (x.p.storage == st && x.p.shape == sh && x.p.work_group == wg) a = &x;
        if (a == nullptr) {
            acc.push_back(Acc{SweepPoint{st, sh, wg, 0.0, 0.0, 0}, {}});
            a = &acc.back();
        }
        a->v.push_back(r.at("run").at("mlups").as_number());
    }
    std::vector<SweepPoint> out;
    for (Acc& a : acc) {
        const Stats s = stats(a.v);
        a.p.median = s.median;
        a.p.spread_pct = s.spread_pct;
        a.p.n = s.n;
        out.push_back(a.p);
    }
    return out;
}

const SweepPoint* default_point(const std::vector<SweepPoint>&, const std::string&);

const SweepPoint* top_point(const std::vector<SweepPoint>& pts, const std::string& storage) {
    const SweepPoint* best = nullptr;
    for (const SweepPoint& p : pts)
        if (p.storage == storage && (best == nullptr || p.median > best->median)) best = &p;
    return best;
}

const SweepPoint* best_point(const std::vector<SweepPoint>& pts, const std::string& storage) {
    const SweepPoint* def = default_point(pts, storage);
    const SweepPoint* top = nullptr;
    for (const SweepPoint& p : pts)
        if (p.storage == storage && p.spread_pct <= 2.0 && (top == nullptr || p.median > top->median)) top = &p;
    if (def == nullptr) return top != nullptr ? top : top_point(pts, storage);
    if (top == nullptr || top == def) return def;
    const double gain_pct = 100.0 * (top->median - def->median) / def->median;
    return gain_pct > std::max(top->spread_pct, def->spread_pct) ? top : def;
}

const SweepPoint* default_point(const std::vector<SweepPoint>& pts, const std::string& storage) {
    for (const SweepPoint& p : pts)
        if (p.storage == storage && p.shape == "linear" && p.work_group == 64) return &p;
    return nullptr;
}

void write_sweep_csv(const fs::path& dir, const std::vector<Json>& recs, const std::map<std::string, double>& reference) {
    const std::vector<SweepPoint> pts = sweep_points(recs);
    std::string csv = "storage,shape,work_group,median,spread_pct,best_median,ratio_to_best,reference_mlups\n";
    for (const SweepPoint& p : pts) {
        const SweepPoint* b = top_point(pts, p.storage);
        const auto ref = reference.find(p.storage);
        csv += p.storage + "," + p.shape + "," + std::to_string(p.work_group) + "," + fmt(p.median) + "," + fmt(p.spread_pct) + "," + fmt(b->median) + "," + fmt(p.median / b->median) + "," +
               (ref == reference.end() ? "" : fmt(ref->second)) + "\n";
    }
    write_text_file(dir / "sweep.csv", csv);
}

int cmd_summarize(std::span<const std::string> args, const Defaults&) {
    Options o;
    if (!parse_options(args, 1, {"out", "reference", "reference-reps", "nominal-gbs"}, o)) return 2;
    if (!o.has("out") || !o.has("reference")) {
        std::cerr << "turbolbm_bench: summarize needs --out and --reference\n";
        return 2;
    }
    try {
        const fs::path dir = o.get("out");
        const double nominal = o.get_d("nominal-gbs", 320.0);
        const std::vector<Json> recs = read_jsonl(dir / "reps.jsonl");

        std::vector<CaseData> cases;
        for (const Json& r : recs) {
            if (!is_ok_rep(r) || is_sweep(r)) continue;
            const std::string name = r.at("case").as_string();
            auto it = std::find_if(cases.begin(), cases.end(), [&](const CaseData& c) { return c.name == name; });
            if (it == cases.end()) {
                cases.push_back(CaseData{name, {}});
                it = cases.end() - 1;
            }
            it->reps.push_back(&r);
        }
        auto rank = [](const std::string& n) {
            std::size_t i = 0;
            for (const CaseSpec& c : case_list()) {
                if (c.name == n) return i;
                ++i;
            }
            for (const CaseSpec& c : f16c_cases()) {
                if (c.name == n) return i;
                ++i;
            }
            return i;
        };
        std::stable_sort(cases.begin(), cases.end(), [&](const CaseData& a, const CaseData& b) { return rank(a.name) < rank(b.name); });
        auto find_case = [&](const std::string& n) -> const CaseData* {
            for (const CaseData& c : cases)
                if (c.name == n) return &c;
            return nullptr;
        };

        std::map<std::string, std::array<std::uint64_t, 3>> failed;
        for (const Json& r : recs) {
            if (is_sweep(r) || !r.has("status") || !r.has("case")) continue;
            const std::string st = r.at("status").as_string();
            const std::size_t k = st == "error" ? 0 : st == "refused" ? 1 : st == "skipped" ? 2 : 3;
            if (k < 3) ++failed[r.at("case").as_string()][k];
        }

        auto key_of = [](const Json& r) {
            return std::array<std::string, 4>{r.at("device").at("name").as_string(), r.at("device").at("driver").as_string(), fmt(r.at("config").at("size").at(0).as_number()),
                                              r.at("build").at("git_commit").as_string()};
        };
        static const char* const kKeyNames[4] = {"device", "driver", "size", "commit"};
        std::array<std::string, 4> key{};
        bool have_key = false;
        for (const CaseData& c : cases)
            for (const Json* r : c.reps) {
                const std::array<std::string, 4> k = key_of(*r);
                if (!have_key) {
                    key = k;
                    have_key = true;
                    continue;
                }
                for (std::size_t i = 0; i < 4; ++i)
                    if (k[i] != key[i])
                        throw UsageError(std::string("the run records of ") + dir.string() + " mix " + kKeyNames[i] + "s: '" + key[i] + "' and '" + k[i] + "' (case " + c.name +
                                         "); one summary needs one device, driver, size and commit");
            }

        std::optional<double> measured;
        std::string device_name;
        if (fs::exists(dir / "bandwidth.json")) {
            const Json bw = Json::parse(read_text_file(dir / "bandwidth.json"));
            measured = bw.at("measured_gbs").as_number();
            if (bw.has("device") && bw.at("device").type() == Json::Type::string) device_name = bw.at("device").as_string();
            if (have_key) {
                if (bw.has("device") && bw.at("device").type() == Json::Type::string && bw.at("device").as_string() != key[0])
                    throw UsageError("bandwidth.json is of device '" + bw.at("device").as_string() + "', the run records of '" + key[0] + "'");
                if (bw.has("driver") && bw.at("driver").type() == Json::Type::string && bw.at("driver").as_string() != key[1])
                    throw UsageError("bandwidth.json is of driver '" + bw.at("driver").as_string() + "', the run records of '" + key[1] + "'");
            }
            const bool disturbed = bw.has("disturbed") && bw.at("disturbed").type() == Json::Type::boolean && bw.at("disturbed").as_bool();
            const double spread = bw.has("spread_pct") && bw.at("spread_pct").type() == Json::Type::number ? bw.at("spread_pct").as_number() : 0.0;
            if (disturbed || spread > kBandwidthSpreadLimitPct)
                throw UsageError("bandwidth.json is disturbed (spread " + fmt(spread) + " %, flag " + (disturbed ? "set" : "clear") + "); repeat the bandwidth measurement on an idle device");
        }
        if (have_key) device_name = key[0];

        const Json ref_file = Json::parse(read_text_file(o.get("reference")));
        std::map<std::string, double> ref;
        std::string ref_source = "provisional";
        for (const char* st : {"f32", "f16s"}) ref[st] = ref_file.at("results").at(st).at("median_mlups").as_number();
        if (o.has("reference-reps")) {
            std::map<std::string, std::vector<double>> got;
            std::size_t ln = 0;
            for (const std::string& line : split(read_text_file(o.get("reference-reps")), '\n')) {
                ++ln;
                if (trim(line).empty()) continue;
                const std::string where = "--reference-reps line " + std::to_string(ln) + ": ";
                Json j;
                try {
                    j = Json::parse(line);
                } catch (const Error& e) {
                    throw UsageError(where + e.what());
                }
                if (j.type() != Json::Type::object || !j.has("storage") || !j.has("mlups") || j.at("storage").type() != Json::Type::string || j.at("mlups").type() != Json::Type::number ||
                    (j.at("storage").as_string() != "f32" && j.at("storage").as_string() != "f16s"))
                    throw UsageError(where + "expected {\"storage\": \"f32\" or \"f16s\", \"mlups\": number}");
                got[j.at("storage").as_string()].push_back(j.at("mlups").as_number());
            }
            for (const char* st : {"f32", "f16s"}) {
                if (got[st].empty()) throw UsageError(std::string("--reference-reps has no line with storage ") + st);
                ref[st] = stats(got[st]).median;
            }
            ref_source = "interleaved";
        }

        Json summary = Json::object();
        summary["schema"] = "turbolbm-bench-summary/1";
        summary["device"] = device_name;
        summary["bandwidth"] = Json::object();
        summary["bandwidth"]["measured_gbs"] = num_or_null(measured);
        summary["bandwidth"]["nominal_gbs"] = nominal;
        summary["bandwidth"]["nominal_source"] = "data sheet, unverified";
        summary["reference"] = Json::object();
        summary["reference"]["file"] = o.get("reference");
        summary["reference"]["f32"] = ref["f32"];
        summary["reference"]["f16s"] = ref["f16s"];
        summary["reference"]["source"] = ref_source;

        std::string costs = "case,baseline,median,baseline_median,ratio,spread_pct\n";
        std::string roof = "case,traffic_bytes,median,roof_measured,roof_nominal,eff_measured,eff_nominal\n";
        std::string util_csv = "case,rep,t_s,util,sm_mhz,mem_mhz,power_w\n";
        Json jcases = Json::object(), val13 = Json::object();
        std::map<std::string, std::pair<std::optional<double>, std::optional<double>>> eff;

        for (const CaseData& c : cases) {
            const Json& first = *c.reps.front();
            const Stats s = stats(mlups_of(c));
            std::string baseline = c.name, storage = first.at("config").at("storage").as_string(), flavour = first.at("config").at("flavour").as_string();
            if (const CaseSpec* cs = find_case_spec(c.name)) {
                baseline = cs->baseline;
                storage = cs->storage;
                flavour = cs->flavour;
            }
            const CaseData* bc = find_case(baseline);
            std::optional<double> bmedian, ratio;
            if (bc != nullptr) {
                bmedian = stats(mlups_of(*bc)).median;
                ratio = baseline == c.name ? 1.0 : s.median / *bmedian;
            }
            std::optional<std::uint32_t> traffic;
            std::optional<double> em, en;
            if (const auto el = elem_of(storage)) {
                traffic = traffic_bytes(*el, flavour == "writing");
                if (measured) em = efficiency(s.median, *measured, *traffic);
                en = efficiency(s.median, nominal, *traffic);
            }
            eff[c.name] = {em, en};

            double hf = 0.0;
            bool unchanged = true;
            for (const Json* r : c.reps) {
                hf = std::max(hf, r->at("run").at("host_fraction").as_number());
                unchanged = unchanged && r->at("transfers").at("unchanged").as_bool();
            }
            const std::vector<double> u = utils_of(c);

            Json j = Json::object();
            j["n"] = static_cast<std::uint64_t>(s.n);
            j["n_error"] = failed[c.name][0];
            j["n_refused"] = failed[c.name][1];
            j["n_skipped"] = failed[c.name][2];
            j["mlups"] = Json::array();
            for (const double v : mlups_of(c)) j["mlups"].push_back(v);
            j["median"] = s.median;
            j["min"] = s.min;
            j["max"] = s.max;
            j["spread_pct"] = s.spread_pct;
            j["unstable"] = s.spread_pct > 2.0;
            j["baseline"] = baseline;
            j["ratio"] = num_or_null(ratio);
            j["traffic_bytes"] = traffic ? Json(*traffic) : Json();
            j["eff_measured"] = num_or_null(em);
            j["eff_nominal"] = num_or_null(en);
            j["host_fraction_max"] = hf;
            j["transfers_unchanged"] = unchanged;
            j["util_mean"] = u.empty() ? Json() : Json(mean_of(u));
            j["util_min"] = u.empty() ? Json() : Json(*std::min_element(u.begin(), u.end()));
            jcases[c.name] = j;

            Json e = Json::object();
            e["traffic_bytes"] = j.at("traffic_bytes");
            e["eff_measured"] = j.at("eff_measured");
            e["eff_nominal"] = j.at("eff_nominal");
            val13[c.name] = e;

            costs += c.name + "," + baseline + "," + fmt(s.median) + "," + (bmedian ? fmt(*bmedian) : "") + "," + (ratio ? fmt(*ratio) : "") + "," + fmt(s.spread_pct) + "\n";
            roof += c.name + "," + (traffic ? std::to_string(*traffic) : "") + "," + fmt(s.median) + "," +
                    (traffic && measured ? fmt(roofline_mlups(*measured, *traffic)) : "") + "," + (traffic ? fmt(roofline_mlups(nominal, *traffic)) : "") + "," + (em ? fmt(*em) : "") + "," +
                    (en ? fmt(*en) : "") + "\n";
            std::size_t rep = 0;
            for (const Json* r : c.reps) {
                for (std::size_t i = 0; i < r->at("gpu_samples").size(); ++i) {
                    const Json& g = r->at("gpu_samples").at(i);
                    auto cell = [&](const char* k) { return g.has(k) && g.at(k).type() == Json::Type::number ? fmt(g.at(k).as_number()) : std::string(); };
                    util_csv += c.name + "," + std::to_string(rep) + "," + cell("t_s") + "," + cell("util") + "," + cell("sm_mhz") + "," + cell("mem_mhz") + "," + cell("power_w") + "\n";
                }
                ++rep;
            }
        }
        summary["cases"] = jcases;
        Json jfailed = Json::object();
        for (const auto& [name, cnt] : failed) {
            if (find_case(name) != nullptr) continue;
            Json e = Json::object();
            e["n_error"] = cnt[0];
            e["n_refused"] = cnt[1];
            e["n_skipped"] = cnt[2];
            jfailed[name] = e;
        }
        summary["failed_cases"] = jfailed;

        Json val12 = Json::object();
        bool all_pass = true;
        std::string invalid_reason;
        std::string parity = "storage,rep,turbolbm_mlups,reference_mlups,gate_mlups,ratio\n";
        for (const char* st : {"f32", "f16s"}) {
            const CaseData* c = find_case(std::string("parity_") + st);
            Json e = Json::object();
            const double gate = kGate * ref[st];
            bool pass = false;
            auto why = [&](const std::string& t) { invalid_reason += (invalid_reason.empty() ? "" : "; ") + t; };
            if (c == nullptr || c->reps.size() != 5) why(std::string("parity_") + st + " has " + std::to_string(c == nullptr ? 0 : c->reps.size()) + " repetitions, 5 are needed");
            else if (stats(mlups_of(*c)).spread_pct > 2.0) why(std::string("parity_") + st + " is unstable (spread " + fmt(stats(mlups_of(*c)).spread_pct) + " % above 2 %)");
            if (c != nullptr) {
                const double med = stats(mlups_of(*c)).median;
                pass = med >= gate;
                e["turbolbm"] = med;
                e["ratio"] = med / ref[st];
                std::size_t rep = 0;
                for (const double v : mlups_of(*c)) parity += std::string(st) + "," + std::to_string(rep++) + "," + fmt(v) + "," + fmt(ref[st]) + "," + fmt(gate) + "," + fmt(v / ref[st]) + "\n";
            } else {
                e["turbolbm"] = Json();
                e["ratio"] = Json();
            }
            e["reference"] = ref[st];
            e["threshold"] = kGate;
            e["pass"] = pass;
            all_pass = all_pass && pass;
            val12[st] = e;
        }
        if (!invalid_reason.empty()) {
            val12["status"] = "invalid";
            val12["reason"] = invalid_reason;
            val12["pass"] = false;
        } else {
            val12["status"] = all_pass ? "pass" : "fail";
            val12["pass"] = all_pass;
        }
        summary["val12"] = val12;
        summary["val13"] = val13;

        Json val14 = Json::object();
        for (const auto& [st, limit] : {std::pair<const char*, double>{"f32", 93.0}, std::pair<const char*, double>{"f16s", 55.0}}) {
            const CaseData* c = find_case(std::string("parity_") + st);
            Json e = Json::object();
            if (c != nullptr) {
                const double b = c->reps.front()->at("memory").at("bytes_per_cell").as_number();
                e["bytes_per_cell"] = b;
                e["limit"] = limit;
                e["pass"] = b <= limit;
            } else {
                e["bytes_per_cell"] = Json();
                e["limit"] = limit;
                e["pass"] = false;
            }
            val14[st] = e;
        }
        if (const CaseData* c = find_case("parity_f16c")) {
            const double b = c->reps.front()->at("memory").at("bytes_per_cell").as_number();
            Json e = Json::object();
            e["bytes_per_cell"] = b;
            e["limit"] = 55.0;
            e["pass"] = b <= 55.0;
            val14["f16c"] = e;
        }
        summary["val14"] = val14;

        std::vector<const CaseData*> pc;
        for (const CaseData& c : cases)
            if (c.name.rfind("parity_", 0) == 0) pc.push_back(&c);
        if (pc.empty())
            for (const CaseData& c : cases) pc.push_back(&c);
        double hf = 0.0, per_launch = 0.0, wf = 0.0;
        bool unchanged = true;
        std::vector<double> all_util;
        for (const CaseData* c : pc) {
            for (const Json* r : c->reps) {
                hf = std::max(hf, r->at("run").at("host_fraction").as_number());
                per_launch = std::max(per_launch, r->at("run").at("host_s_per_launch").as_number());
                const double wall = r->at("run").at("wall_seconds").as_number();
                if (wall > 0.0) wf = std::max(wf, r->at("run").at("wait_seconds").as_number() / wall);
                unchanged = unchanged && r->at("transfers").at("unchanged").as_bool();
            }
            const std::vector<double> u = utils_of(*c);
            all_util.insert(all_util.end(), u.begin(), u.end());
        }
        Json a24 = Json::object();
        a24["host_fraction"] = hf;
        a24["limit"] = kHostLimit;
        a24["host_s_per_launch"] = per_launch;
        a24["wait_fraction"] = wf;
        a24["transfers_unchanged"] = unchanged;
        bool util_ok = true;
        if (all_util.empty()) {
            a24["util_mean"] = Json();
            a24["util_min"] = Json();
        } else {
            const double um = mean_of(all_util), umin = *std::min_element(all_util.begin(), all_util.end());
            a24["util_mean"] = um;
            a24["util_min"] = umin;
            util_ok = um >= 90.0 && umin >= 80.0;
        }
        a24["pass"] = hf < kHostLimit && unchanged && util_ok;
        summary["arch24"] = a24;

        const std::vector<SweepPoint> pts = sweep_points(recs);
        Json sw = Json::object();
        sw["best"] = Json::object();
        sw["default"] = Json::object();
        std::set<std::string> stor;
        for (const SweepPoint& p : pts) stor.insert(p.storage);
        for (const std::string& st : stor) {
            auto put = [&](const char* key, const SweepPoint* p) {
                if (p == nullptr) return;
                Json e = Json::object();
                e["shape"] = p->shape;
                e["work_group"] = p->work_group;
                e["median"] = p->median;
                sw[key][st] = e;
            };
            put("best", best_point(pts, st));
            put("default", default_point(pts, st));
        }
        summary["sweep"] = sw;
        if (!pts.empty()) write_sweep_csv(dir, recs, ref);

        std::optional<double> om, on;
        for (const char* st : {"f32", "f16s"}) {
            const auto it = eff.find(std::string("parity_") + st);
            if (it == eff.end()) continue;
            if (it->second.first) om = om ? std::min(*om, *it->second.first) : *it->second.first;
            if (it->second.second) on = on ? std::min(*on, *it->second.second) : *it->second.second;
        }
        std::optional<double> best_eff = om;
        if (on && (!best_eff || *on < *best_eff)) best_eff = on;
        Json od6 = Json::object();
        od6["eff_measured"] = num_or_null(om);
        od6["eff_nominal"] = num_or_null(on);
        od6["efficiency"] = num_or_null(best_eff);
        od6["rule"] = kOd6;
        od6["cuda_backend_v1"] = best_eff ? Json(*best_eff < kOd6) : Json();
        summary["od6"] = od6;

        write_text_file(dir / "summary.json", summary.dump() + "\n");
        write_text_file(dir / "parity.csv", parity);
        write_text_file(dir / "costs.csv", costs);
        write_text_file(dir / "roofline.csv", roof);
        write_text_file(dir / "utilisation.csv", util_csv);
        std::cout << "summary written to " << (dir / "summary.json").string() << ": VAL-12 " << val12.at("status").as_string() << ", ARCH-24 " << (a24.at("pass").as_bool() ? "pass" : "fail") << "\n";
        return 0;
    } catch (const UsageError& e) {
        std::cerr << "turbolbm_bench: " << e.what() << "\n";
        return 2;
    } catch (const std::exception& e) {
        std::cerr << "turbolbm_bench: " << e.what() << "\n";
        return 1;
    }
}

int cmd_history(std::span<const std::string> args, const Defaults&) {
    Options o;
    if (!parse_options(args, 1, {"out", "history"}, o)) return 2;
    if (!o.has("out") || !o.has("history")) {
        std::cerr << "turbolbm_bench: history needs --out and --history\n";
        return 2;
    }
    try {
        const fs::path dir = o.get("out"), hist = o.get("history");
        const Json summary = Json::parse(read_text_file(dir / "summary.json"));
        const std::vector<Json> recs = read_jsonl(dir / "reps.jsonl");
        const std::vector<HistoryRow> old = read_history(hist);
        const std::string now = utc_now();

        std::string text;
        if (!fs::exists(hist) || fs::file_size(hist) == 0) text = std::string(kHistoryHeader) + "\n";
        const Json& cases = summary.at("cases");
        const std::set<std::string> in_summary = [&] {
            std::set<std::string> s;
            for (const CaseSpec& c : case_list())
                if (cases.has(c.name)) s.insert(c.name);
            return s;
        }();
        int regressions = 0;
        for (const CaseSpec& cs : case_list()) {
            if (!in_summary.count(cs.name)) continue;
            const Json* rep = nullptr;
            const Json* last = nullptr;
            for (const Json& r : recs)
                if (is_ok_rep(r) && !is_sweep(r) && r.at("case").as_string() == cs.name) {
                    if (rep == nullptr) rep = &r;
                    last = &r;
                }
            if (rep == nullptr) continue;
            const Json& c = cases.at(cs.name);
            HistoryRow row;
            row.utc = last->at("utc").as_string().empty() ? now : last->at("utc").as_string();
            row.git_commit = rep->at("build").at("git_commit").as_string();
            row.turbolbm_version = rep->at("build").at("turbolbm_version").as_string();
            row.case_name = cs.name;
            row.device = rep->at("device").at("name").as_string();
            row.driver = rep->at("device").at("driver").as_string();
            row.platform = rep->at("device").at("platform").as_string();
            row.size = static_cast<std::uint32_t>(rep->at("config").at("size").at(0).as_number());
            row.reps = static_cast<std::uint32_t>(c.at("n").as_number());
            row.median_mlups = c.at("median").as_number();
            row.spread_pct = c.at("spread_pct").as_number();
            row.best_shape = rep->at("config").at("shape").as_string();
            row.best_work_group = static_cast<std::uint32_t>(rep->at("config").at("work_group").as_number());
            const bool bad = regression(old, row);
            if (bad) ++regressions;
            std::cout << "VAL-17 " << cs.name << ": " << fmt(std::round(row.median_mlups * 100.0) / 100.0) << " MLUPs, " << (bad ? "REGRESSION (more than 3 % below the 7-day median)" : "no regression against the 7-day window") << "\n";
            text += csv_cell(row.utc) + "," + csv_cell(row.git_commit) + "," + csv_cell(row.turbolbm_version) + "," + csv_cell(row.case_name) + "," + csv_cell(row.device) + "," + csv_cell(row.driver) + "," +
                    csv_cell(row.platform) + "," + std::to_string(row.size) + "," + std::to_string(row.reps) + "," + fmt(row.median_mlups) + "," + fmt(row.spread_pct) + "," + csv_cell(row.best_shape) + "," +
                    std::to_string(row.best_work_group) + "\n";
        }
        append_text_file(hist, text);
        std::cout << "VAL-17 verdict: " << (regressions == 0 ? "no regression" : std::to_string(regressions) + " case(s) regressed") << "\n";
        return 0;
    } catch (const std::exception& e) {
        std::cerr << "turbolbm_bench: " << e.what() << "\n";
        return 1;
    }
}

}
