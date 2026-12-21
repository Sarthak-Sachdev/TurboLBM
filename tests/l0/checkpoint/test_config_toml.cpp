#include <doctest/doctest.h>

#include <toml++/toml.hpp>

#include <array>
#include <bit>
#include <cfloat>
#include <cmath>
#include <limits>
#include <cstdint>
#include <cmath>
#include <cstring>
#include <random>
#include <sstream>
#include <string>
#include <vector>

#include "base/error.hpp"
#include "model/model.hpp"
#include "sim/io/checkpoint/checkpoint.hpp"
#include "sim/io/checkpoint/config_toml.hpp"

namespace {

namespace md = turbolbm::model;
namespace ck = turbolbm::sim::ckpt;

std::uint64_t bits(double v) { return std::bit_cast<std::uint64_t>(v); }

md::ModelConfig full_config() {
    md::ModelConfig c;
    c.modules = {"lattice.d3q19", "streaming.inplace", "boundary.wall", "collision.mrt.d3q19", "force.static", "boundary.pressure", "output.fields"};
    c.storage = {{"f", md::Elem::f16s}, {"g", md::Elem::f32}};
    c.streaming = {{"f", "streaming.two_array"}, {"g", "streaming.inplace"}};
    c.wall = md::WallMode::implicit;
    c.instances = {md::FusedInstance{"main", {"f"}}, md::FusedInstance{"aux", {"g", "h"}}};
    c.flavours = {md::Flavour::lean, md::Flavour::writing, md::Flavour::moments_only};
    c.derived_outputs = {"rho", "u", "nu_t"};
    c.block = md::BlockGeometry{{12, 10, 8}, {true, false, true}, 2};
    c.shape = md::LaunchShape::grid3d;
    c.f16s = md::F16sVariant::software;
    c.deterministic = false;
    c.params["omega"] = md::ParamValue{{1.0 / 3.0}, false};
    c.params["body_force"] = md::ParamValue{{0.1, 5e-324, -0.0}, true};
    c.params["limits"] = md::ParamValue{{DBL_MAX, -DBL_MAX, DBL_MIN, 1e-310, -1e300, 4.9406564584124654e-324, 0.30000000000000004, 1.0 / 7.0}, false};
    std::vector<double> q(361);
    std::mt19937_64 g(20261119);
    std::uniform_real_distribution<double> u(-1.0, 1.0);
    for (double& v : q) v = u(g);
    q[0] = 1.0 / 3.0;
    q[1] = 0.1;
    q[2] = 5e-324;
    q[3] = -0.0;
    q[360] = -1.0 / 3.0;
    c.params["mrt_q"] = md::ParamValue{q, true};
    return c;
}

int config_diff(const md::ModelConfig& a, const md::ModelConfig& b) {
    int d = 0;
    const auto note = [&](const char* what) {
        if (d++ == 0) MESSAGE("configurations differ first in " << what);
    };
    if (a.modules != b.modules) note("modules");
    if (a.storage != b.storage) note("storage");
    if (a.streaming != b.streaming) note("streaming");
    if (a.wall != b.wall) note("wall");
    if (a.instances.size() != b.instances.size()) note("instances (count)");
    else
        for (std::size_t i = 0; i < a.instances.size(); ++i)
            if (a.instances[i].name != b.instances[i].name || a.instances[i].sets != b.instances[i].sets) note("instances");
    if (a.flavours != b.flavours) note("flavours");
    if (a.derived_outputs != b.derived_outputs) note("derived_outputs");
    if (a.shape != b.shape) note("shape");
    if (a.f16s != b.f16s) note("f16s");
    if (a.deterministic != b.deterministic) note("deterministic");
    if (a.params.size() != b.params.size()) note("params (count)");
    else {
        auto ia = a.params.begin();
        auto ib = b.params.begin();
        for (; ia != a.params.end(); ++ia, ++ib) {
            if (ia->first != ib->first) { note("params (names)"); continue; }
            if (ia->second.fold != ib->second.fold) note("params (fold)");
            if (ia->second.v.size() != ib->second.v.size()) { note("params (length)"); continue; }
            for (std::size_t i = 0; i < ia->second.v.size(); ++i)
                if (bits(ia->second.v[i]) != bits(ib->second.v[i])) {
                    MESSAGE("parameter " << ia->first << " entry " << i << ": " << std::hex << bits(ia->second.v[i]) << " against " << bits(ib->second.v[i]));
                    note("params (bit pattern)");
                }
        }
    }
    return d;
}

void check_refused(const std::string& text, const std::string& why) {
    INFO("case: " << why);
    bool thrown = false;
    try {
        (void)ck::from_toml(text);
    } catch (const turbolbm::Error& e) {
        thrown = true;
        CHECK(e.kind() == turbolbm::ErrorKind::InvalidArgument);
        CHECK(std::string(e.what()).find("IO-19") != std::string::npos);
    }
    CHECK(thrown);
}

std::string dump(const toml::table& t) {
    std::ostringstream o;
    o << t;
    return o.str();
}

}

TEST_CASE("config round trip: every member, every double equal by bit pattern") {
    const md::ModelConfig c = full_config();
    REQUIRE(c.params.at("mrt_q").v.size() == 361);
    const std::string text = ck::to_toml(c);
    REQUIRE(!text.empty());
    const md::ModelConfig back = ck::from_toml(text);
    CHECK(config_diff(c, back) == 0);
    CHECK(bits(back.params.at("body_force").v[2]) == bits(-0.0));
    CHECK(bits(back.params.at("body_force").v[1]) == bits(5e-324));
    CHECK(ck::to_toml(back) == text);
}

TEST_CASE("config round trip: the configuration of every default member") {
    const md::ModelConfig c;
    const md::ModelConfig back = ck::from_toml(ck::to_toml(c));
    CHECK(config_diff(c, back) == 0);
}

TEST_CASE("config table: the keys and value types") {
    const std::string text = ck::to_toml(full_config());
    toml::table t;
    REQUIRE_NOTHROW(t = toml::parse(text));
    for (const char* key : {"modules", "storage", "streaming", "wall", "instances", "flavours", "derived_outputs", "shape", "f16s", "deterministic", "params"})
        CHECK_MESSAGE(t.contains(key), "missing key " << key);
    CHECK(t["modules"].is_array());
    CHECK(t["modules"].as_array()->size() == 7);
    CHECK(t["wall"].is_string());
    CHECK(t["shape"].is_string());
    CHECK(t["f16s"].is_string());
    CHECK(t["deterministic"].is_boolean());
    CHECK(t["deterministic"].value<bool>() == false);
    CHECK(t["storage"].is_table());
    CHECK(t["streaming"].is_table());
    REQUIRE(t["params"].is_table());
    const toml::table& p = *t["params"].as_table();
    CHECK(p.size() == 4);
    for (const char* name : {"omega", "body_force", "limits", "mrt_q"}) {
        INFO("param " << name);
        REQUIRE(p[name].is_table());
        const toml::table& e = *p[name].as_table();
        CHECK(e["values"].is_array());
        CHECK(e["fold"].is_boolean());
    }
    CHECK(p["mrt_q"]["values"].as_array()->size() == 361);
    CHECK(p["mrt_q"]["fold"].value<bool>() == true);
    CHECK(p["omega"]["fold"].value<bool>() == false);
    for (const toml::node& n : *p["limits"]["values"].as_array()) CHECK((n.is_floating_point() || n.is_integer()));
}

TEST_CASE("config refusals: a missing key and an unknown key are InvalidArgument naming its requirement code") {
    const std::string text = ck::to_toml(full_config());
    REQUIRE_NOTHROW((void)ck::from_toml(text));
    const toml::table t = toml::parse(text);
    for (const auto& kv : t) {
        toml::table cut = t;
        cut.erase(kv.first);
        check_refused(dump(cut), "key " + std::string(kv.first.str()) + " removed");
    }
    {
        toml::table extra = t;
        extra.insert("bogus_key", 1);
        check_refused(dump(extra), "unknown top-level key");
    }
    {
        toml::table sub = t;
        sub["params"]["omega"].as_table()->erase("fold");
        check_refused(dump(sub), "params.omega.fold removed");
    }
    {
        toml::table sub = t;
        sub["params"]["omega"].as_table()->erase("values");
        check_refused(dump(sub), "params.omega.values removed");
    }
    {
        toml::table sub = t;
        sub["params"]["omega"].as_table()->insert("extra", true);
        check_refused(dump(sub), "unknown key in params.omega");
    }
}

TEST_CASE("check_same_config: equal configurations pass, a different collision operator, lattice, relaxation value or wall mode throws naming its key") {
    const md::ModelConfig base = full_config();
    CHECK_NOTHROW(ck::check_same_config(base, base));
    {
        md::ModelConfig other = base;
        other.storage["f"] = md::Elem::f32;
        other.block.halo = 7;
        CHECK_NOTHROW(ck::check_same_config(base, other));
    }
    const auto expect_names = [&](const md::ModelConfig& other, const std::string& key, const std::string& why) {
        INFO("case: " << why);
        bool thrown = false;
        try {
            ck::check_same_config(base, other);
        } catch (const turbolbm::Error& e) {
            thrown = true;
            CHECK(e.kind() == turbolbm::ErrorKind::InvalidArgument);
            const std::string what = e.what();
            CHECK_MESSAGE(what.find("IO-19") != std::string::npos, "message: " << what);
            CHECK_MESSAGE(what.find(key) != std::string::npos, "message: " << what);
        }
        CHECK(thrown);
    };
    {
        md::ModelConfig o = base;
        o.modules[3] = "collision.srt.d3q19";
        expect_names(o, "modules", "collision operator");
    }
    {
        md::ModelConfig o = base;
        o.modules[0] = "lattice.d3q27";
        expect_names(o, "modules", "lattice");
    }
    {
        md::ModelConfig o = base;
        o.params["omega"].v[0] = std::nextafter(o.params["omega"].v[0], 1.0);
        expect_names(o, "params.omega", "relaxation value, one ulp");
    }
    {
        md::ModelConfig o = base;
        o.wall = md::WallMode::one_step;
        expect_names(o, "wall", "wall mode");
    }
    {
        md::ModelConfig o = base;
        o.params["body_force"].v[2] = 0.0;
        expect_names(o, "params.body_force", "sign of zero");
    }
    {
        md::ModelConfig o = base;
        o.params.erase("limits");
        expect_names(o, "params", "a parameter missing");
    }
    {
        md::ModelConfig o = base;
        o.deterministic = true;
        expect_names(o, "deterministic", "deterministic");
    }
}

TEST_CASE("config round trip: non-finite doubles are written as TOML inf, -inf and nan and come back (the payload of a NaN is not kept)") {
    md::ModelConfig c;
    const double inf = std::numeric_limits<double>::infinity();
    c.params["relax"] = md::ParamValue{{inf, -inf, std::numeric_limits<double>::quiet_NaN(), 0.5}, false};
    const std::string text = ck::to_toml(c);
    toml::table t;
    REQUIRE_NOTHROW(t = toml::parse(text));
    const md::ModelConfig back = ck::from_toml(text);
    REQUIRE(back.params.count("relax") == 1);
    const std::vector<double>& v = back.params.at("relax").v;
    REQUIRE(v.size() == 4);
    CHECK(bits(v[0]) == bits(inf));
    CHECK(bits(v[1]) == bits(-inf));
    CHECK(std::isnan(v[2]));
    CHECK(bits(v[3]) == bits(0.5));
    md::ModelConfig only_nan;
    only_nan.params["x"] = md::ParamValue{{-std::numeric_limits<double>::quiet_NaN()}, true};
    const md::ModelConfig b2 = ck::from_toml(ck::to_toml(only_nan));
    REQUIRE(b2.params.at("x").v.size() == 1);
    CHECK(std::isnan(b2.params.at("x").v[0]));
    CHECK(b2.params.at("x").fold == true);
}
