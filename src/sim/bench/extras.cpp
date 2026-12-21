#include <algorithm>
#include <cmath>

#include "base/error.hpp"
#include "model/collision/mrt.hpp"
#include "model/lattice/lattice.hpp"
#include "sim/bench/m114.hpp"
#include "sim/bench/m114_internal.hpp"

namespace turbolbm::sim::bench {

namespace {

[[noreturn]] void refuse(const std::string& key, const std::string& why) { throw Error(ErrorKind::InvalidArgument, "--" + key + ": " + why); }

bool whole(const std::string& t, std::uint32_t& v) {
    if (t.empty() || t.size() > 9) return false;
    std::uint64_t x = 0;
    for (const char c : t) {
        if (c < '0' || c > '9') return false;
        x = x * 10 + static_cast<std::uint64_t>(c - '0');
    }
    v = static_cast<std::uint32_t>(x);
    return true;
}

std::uint32_t positive(const std::string& key, const std::string& t) {
    std::uint32_t v = 0;
    if (!whole(t, v) || v == 0) refuse(key, "'" + t + "' is not a positive whole number");
    return v;
}

bool one_of(const std::string& t, std::initializer_list<const char*> names) {
    for (const char* n : names)
        if (t == n) return true;
    return false;
}

bool module_name(const std::string& t) {
    std::size_t dots = 0;
    char prev = '.';
    for (const char c : t) {
        const bool word = (c >= 'a' && c <= 'z') || (c >= '0' && c <= '9') || c == '_';
        if (c == '.') {
            if (prev == '.') return false;
            ++dots;
        } else if (!word) {
            return false;
        }
        prev = c;
    }
    return dots >= 1 && prev != '.';
}

Geometry parse_geometry(const std::string& t) {
    Geometry g;
    const std::vector<std::string> f = detail::split(t, ':');
    if (f.size() == 1 && one_of(t, {"plain", "lid", "pressure2", "eq_inlet"})) {
        g.kind = t;
    } else if (f.size() == 2 && f[0] == "ball") {
        g.kind = "ball";
        g.bodies = 1;
        g.radius = positive("geometry", f[1]);
    } else if (f.size() == 3 && f[0] == "balls") {
        g.kind = "balls";
        g.bodies = positive("geometry", f[1]);
        g.radius = positive("geometry", f[2]);
    } else {
        refuse("geometry", "'" + t + "' is not plain, lid, pressure2, eq_inlet, ball:R or balls:K:R");
    }
    return g;
}

std::vector<CaseSpec> build_f16c() {
    std::vector<CaseSpec> v;
    auto add = [&](const char* name, const char* flavour, const char* walls) {
        CaseSpec c;
        c.name = name; c.baseline = "parity_f16c"; c.storage = "f16c"; c.wall = "one_step"; c.flavour = flavour; c.walls = walls;
        v.push_back(c);
    };
    add("parity_f16c", "lean", "none");
    add("writing_f16c", "writing", "none");
    add("porous_f16c_one_step", "lean", "porous");
    return v;
}

}

RunExtras parse_run_extras(const std::map<std::string, std::string>& kv) {
    static const char* const known[] = {"size", "lattice", "operator", "tau", "box", "schedule", "modules-extra", "health-interval", "geometry", "series", "variant", "cache-dir", "quiet-check", "busy-looks", "body-select", "expect-bytes", "quiet-samples", "force-pass"};
    for (const auto& [k, v] : kv) {
        (void)v;
        if (std::find(std::begin(known), std::end(known), k) == std::end(known)) refuse(k, "unknown option");
    }
    auto get = [&](const char* k) -> const std::string* {
        const auto it = kv.find(k);
        return it == kv.end() ? nullptr : &it->second;
    };
    RunExtras e;
    if (const std::string* t = get("lattice")) {
        if (!one_of(*t, {"d2q9", "d3q15", "d3q19", "d3q27"})) refuse("lattice", "'" + *t + "' is not d2q9, d3q15, d3q19 or d3q27");
        e.lattice = *t;
    }
    if (const std::string* t = get("operator")) {
        if (!one_of(*t, {"srt", "trt", "mrt"})) refuse("operator", "'" + *t + "' is not srt, trt or mrt");
        if (*t == "mrt" && e.lattice == "d3q27") refuse("operator", "no MRT matrix for d3q27 (CORE-9)");
        e.op = *t;
    }
    if (const std::string* t = get("tau")) {
        std::size_t used = 0;
        double v = 0.0;
        try {
            v = std::stod(*t, &used);
        } catch (const std::exception&) {
            used = 0;
        }
        if (used == 0 || used != t->size() || !std::isfinite(v) || !(v > 0.5)) refuse("tau", "'" + *t + "' is not a number above 0.5");
        e.tau = v;
    }
    if (const std::string* t = get("box")) {
        const std::vector<std::string> f = detail::split(*t, ',');
        if (f.size() != 3) refuse("box", "'" + *t + "' is not X,Y,Z");
        std::array<std::uint32_t, 3> b{};
        for (std::size_t i = 0; i < 3; ++i) b[i] = positive("box", f[i]);
        if (get("size") != nullptr) refuse("box", "--box replaces --size; give one of them");
        e.box = b;
    }
    if (const std::string* t = get("schedule")) {
        if (!one_of(*t, {"prototype", "make"})) refuse("schedule", "'" + *t + "' is not prototype or make");
        e.schedule = *t;
    }
    if (const std::string* t = get("modules-extra")) {
        for (const std::string& m : detail::split(*t, ',')) {
            if (!module_name(m)) refuse("modules-extra", "'" + m + "' is not a module name (comma separated, e.g. observe.health,observe.force)");
            e.modules_extra.push_back(m);
        }
    }
    if (const std::string* t = get("health-interval")) {
        std::uint32_t v = 0;
        if (!whole(*t, v)) refuse("health-interval", "'" + *t + "' is not a whole number");
        if (std::find(e.modules_extra.begin(), e.modules_extra.end(), "observe.health") == e.modules_extra.end()) refuse("health-interval", "needs observe.health in --modules-extra");
        e.health_interval = v;
    }
    if (const std::string* t = get("geometry")) e.geometry = parse_geometry(*t);
    if (const std::string* t = get("series")) {
        const std::vector<std::string> f = detail::split(*t, ':');
        if (f.size() != 2) refuse("series", "'" + *t + "' is not every:flush");
        const std::uint32_t every = positive("series", f[0]), flush = positive("series", f[1]);
        if (e.geometry.kind != "ball" && e.geometry.kind != "balls") refuse("series", "needs --geometry ball:R or balls:K:R (a series samples bodies)");
        e.series = std::make_pair(every, flush);
    }
    if (const std::string* t = get("variant")) {
        const std::vector<std::string> names = variant_names();
        if (*t != "production" && std::find(names.begin(), names.end(), *t) == names.end()) refuse("variant", "'" + *t + "' is not production or a variant name");
        e.variant = *t;
    }
    if (const std::string* t = get("cache-dir")) {
        if (t->empty()) refuse("cache-dir", "empty path");
        e.cache_dir = *t;
    }
    if (const std::string* t = get("quiet-check")) {
        if (!one_of(*t, {"on", "off"})) refuse("quiet-check", "'" + *t + "' is not on or off");
        e.quiet_check = *t == "on";
    }
    if (const std::string* t = get("busy-looks")) e.busy_looks = positive("busy-looks", *t);
    if (const std::string* t = get("body-select")) {
        if (!one_of(*t, {"group", "id"})) refuse("body-select", "'" + *t + "' is not group or id");
        if (e.geometry.kind != "ball" && e.geometry.kind != "balls") refuse("body-select", "needs --geometry ball:R or balls:K:R (nothing to select otherwise)");
        e.body_select = *t;
    }
    if (const std::string* t = get("expect-bytes")) {
        std::uint32_t v = 0;
        if (!whole(*t, v)) refuse("expect-bytes", "'" + *t + "' is not a non-negative whole number");
        e.expect_bytes = v;
    }
    if (const std::string* t = get("quiet-samples")) {
        if (!e.quiet_check) refuse("quiet-samples", "needs --quiet-check on");
        if (t->empty()) refuse("quiet-samples", "empty path");
        e.quiet_samples = *t;
    }
    if (const std::string* t = get("force-pass")) {
        if (!one_of(*t, {"wall", "full"})) refuse("force-pass", "'" + *t + "' is not wall or full");
        e.force_pass = *t;
    }
    if (e.variant == "force_loop" || e.variant == "force_helper") {
        if (e.force_pass == "wall") refuse("force-pass", "wall: the variant " + e.variant + " transforms force_f and needs the full pass");
        e.force_pass = "full";
    }
    return e;
}

std::span<const CaseSpec> f16c_cases() {
    static const std::vector<CaseSpec> cases = build_f16c();
    return cases;
}

const CaseSpec* find_case_spec(std::string_view name) {
    for (const CaseSpec& c : case_list())
        if (c.name == name) return &c;
    for (const CaseSpec& c : f16c_cases())
        if (c.name == name) return &c;
    return nullptr;
}

namespace detail {

double omega_of(const RunExtras& e) { return e.tau ? 1.0 / *e.tau : 2.0 / 7.0; }

std::string geometry_text(const Geometry& g) {
    if (g.kind == "ball") return "ball:" + std::to_string(g.radius);
    if (g.kind == "balls") return "balls:" + std::to_string(g.bodies) + ":" + std::to_string(g.radius);
    return g.kind;
}

std::map<std::string, std::string> extras_kv(const Options& o) {
    std::map<std::string, std::string> kv;
    for (const char* k : {"size", "lattice", "operator", "tau", "box", "schedule", "modules-extra", "health-interval", "geometry", "series", "variant", "cache-dir", "quiet-check", "busy-looks", "body-select", "expect-bytes", "quiet-samples", "force-pass"})
        if (o.has(k)) kv[k] = o.get(k);
    return kv;
}

std::array<std::uint32_t, 3> resolve_box(const RunExtras& e, std::uint32_t size) {
    if (e.box) return *e.box;
    return {size, size, e.lattice == "d2q9" ? 1u : size};
}

}

model::ModelConfig make_config_ext(const CaseSpec& spec, const RunExtras& e, std::array<std::uint32_t, 3> box, model::LaunchShape shape) {
    model::ModelConfig cfg;
    const std::string coll = e.op == "srt" ? "collision.srt" : (e.op == "trt" ? "collision.trt" : "collision.mrt." + e.lattice);
    cfg.modules = {"lattice." + e.lattice, "streaming.inplace", "boundary.wall", coll, "output.fields"};
    const std::string& g = e.geometry.kind;
    if (g == "lid") cfg.modules.push_back("boundary.moving_wall");
    if (g == "pressure2") cfg.modules.push_back("boundary.pressure");
    if (g == "eq_inlet") cfg.modules.push_back("boundary.equilibrium");
    if (g == "ball" || g == "balls") {
        cfg.modules.push_back("observe.force");
        if (e.body_select == "id") cfg.modules.push_back("observe.body_ids");
        if (e.force_pass == "wall") cfg.modules.push_back("observe.force_wall");
    }
    for (const std::string& m : e.modules_extra)
        if (std::find(cfg.modules.begin(), cfg.modules.end(), m) == cfg.modules.end()) cfg.modules.push_back(m);
    cfg.storage["f"] = spec.storage == "f32" ? model::Elem::f32 : (spec.storage == "f16c" ? model::Elem::f16c : model::Elem::f16s);
    cfg.wall = spec.wall == "one_step" ? model::WallMode::one_step : model::WallMode::implicit;
    cfg.flavours = {model::Flavour::lean, model::Flavour::writing};
    cfg.derived_outputs = {"rho", "u"};
    cfg.block = model::BlockGeometry{box, {false, false, false}, 0};
    cfg.shape = shape;
    cfg.f16s = spec.f16s_software ? model::F16sVariant::software : model::F16sVariant::hardware;
    cfg.deterministic = !spec.fast_math;
    if (e.op == "mrt") {
        model::MrtRates r;
        r.omega = detail::omega_of(e);
        r.lambda = 3.0 / 16.0;
        r.preset = model::MrtPreset::trt;
        cfg.params["mrt_q"] = model::ParamValue{model::mrt_collision_matrix(turbolbm::lattice(e.lattice), r), spec.fold};
    } else {
        cfg.params["omega"] = model::ParamValue{{detail::omega_of(e)}, spec.fold};
    }
    return cfg;
}

model::ModelConfig make_config(const CaseSpec& spec, std::uint32_t size, model::LaunchShape shape) {
    return make_config_ext(spec, RunExtras{}, {size, size, size}, shape);
}

}
