#include <ostream>

#include <doctest/doctest.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <memory>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "../../common/m17a_support.hpp"
#include "../modules_core/modules_root.hpp"
#include "model/model.hpp"
#include "model/modules/registry.hpp"
#include "model/program/host_finalise.hpp"
#include "model/registry/registry.hpp"

using namespace turbolbm::model;

namespace {

using Vec3 = std::array<float, 3>;

struct Setup {
    std::string lat;
    std::array<std::uint32_t, 3> n;
    bool two_d;
    std::size_t cells() const { return static_cast<std::size_t>(n[0]) * n[1] * n[2]; }
};

const Setup kD2{"d2q9", {12, 10, 1}, true};
const Setup kD3{"d3q19", {8, 6, 4}, false};

std::array<std::uint32_t, 3> coords(const Setup& s, std::size_t i) {
    return {static_cast<std::uint32_t>(i % s.n[0]), static_cast<std::uint32_t>((i / s.n[0]) % s.n[1]), static_cast<std::uint32_t>(i / (static_cast<std::size_t>(s.n[0]) * s.n[1]))};
}
std::size_t index_of(const Setup& s, std::uint32_t x, std::uint32_t y, std::uint32_t z) { return x + static_cast<std::size_t>(s.n[0]) * (y + static_cast<std::size_t>(s.n[1]) * z); }

std::string cell_text(const Setup& s, std::size_t i) {
    const auto c = coords(s, i);
    return "(" + std::to_string(c[0]) + ", " + std::to_string(c[1]) + ", " + std::to_string(c[2]) + ")";
}

struct Geometry {
    std::vector<std::uint32_t> words;
    std::vector<bool> updated;
    std::size_t first_updated = 0, n_updated = 0;
};

class Case {
public:
    Case(const Setup& s, bool with_static) : s_(s) {
        reg_.load_tree(turbolbm_m08::modules_root());
        cfg_ = turbolbm_m17a::config(s.lat, s.n, with_static ? std::vector<std::string>{"force.uniform", "force.static"} : std::vector<std::string>{"force.uniform"});
        active_ = std::make_unique<ActiveSet>(resolve(reg_, cfg_.modules));
        mreg_ = std::make_unique<ModelRegistry>(build_registry(*active_, cfg_));
        const CelltypeLayout& layout = mreg_->celltypes;
        const BitGroup* kind = layout.find("kind");
        REQUIRE(kind != nullptr);
        width_ = elem_bytes(layout.elem());
        geo_.words.assign(s.cells(), 0u);
        geo_.updated.assign(s.cells(), true);
        for (std::uint32_t z = 0; z < s.n[2]; ++z)
            for (std::uint32_t y = 0; y < s.n[1]; ++y) {
                geo_.words[index_of(s, 0, y, z)] = kind->code("wall");
                geo_.updated[index_of(s, 0, y, z)] = false;
            }
        geo_.words[index_of(s, 5, 3, s.two_d ? 0u : 1u)] = kind->code("equilibrium");
        bool found = false;
        for (std::size_t i = 0; i < s.cells(); ++i) {
            if (!geo_.updated[i]) continue;
            geo_.n_updated += 1;
            if (!found) {
                geo_.first_updated = i;
                found = true;
            }
        }
        field_.assign(3 * s.cells(), 0.0f);
    }

    void set_field(std::size_t i, const Vec3& v) {
        for (std::size_t a = 0; a < 3; ++a) field_[a * s_.cells() + i] = v[a];
    }
    void fill_field(const Vec3& v) {
        for (std::size_t i = 0; i < s_.cells(); ++i) set_field(i, v);
    }
    const Geometry& geo() const { return geo_; }

    FinaliseOutput run(const std::vector<Vec3>& force_params) {
        std::vector<std::byte> celltype(s_.cells() * width_);
        for (std::size_t i = 0; i < s_.cells(); ++i) std::memcpy(celltype.data() + i * width_, &geo_.words[i], width_);
        reads_of_field_ = 0;
        const FieldBytes field = [this](std::string_view name) {
            std::vector<std::byte> b;
            if (name == "force_static") {
                ++reads_of_field_;
                b.resize(field_.size() * sizeof(float));
                std::memcpy(b.data(), field_.data(), b.size());
                return b;
            }
            const FieldSpec* f = mreg_->fields.find(std::string(name));
            REQUIRE(f != nullptr);
            b.assign(static_cast<std::size_t>(f->components) * s_.cells() * elem_bytes(f->elem), std::byte{0});
            return b;
        };
        std::vector<std::array<float, 3>> params;
        for (const Vec3& v : force_params) params.push_back(v);
        const FinaliseInput in{reg_, *active_, *mreg_, cfg_, std::span<const std::byte>(celltype.data(), celltype.size()), field, params};
        return host_finalise(in);
    }
    int reads_of_field() const { return reads_of_field_; }

private:
    Setup s_;
    ModuleRegistry reg_;
    ModelConfig cfg_;
    std::unique_ptr<ActiveSet> active_;
    std::unique_ptr<ModelRegistry> mreg_;
    std::size_t width_ = 4;
    Geometry geo_;
    std::vector<float> field_;
    int reads_of_field_ = 0;
};

std::vector<HostWarning> core11(const FinaliseOutput& out) {
    std::vector<HostWarning> v;
    for (const HostWarning& w : out.warnings)
        if (w.requirement == "CORE-11") v.push_back(w);
    return v;
}

std::string expected_text(const Setup& s, std::size_t count, std::size_t first) {
    return "[CORE-11] force density: 0 < |f| < 1e-5 in " + std::to_string(count) + " cell(s), first at " + cell_text(s, first);
}

struct Brute {
    std::size_t count = 0, first = 0;
};
Brute brute(const Setup& s, const Geometry& g, const std::vector<Vec3>& params, const std::vector<Vec3>* field) {
    Brute b;
    bool found = false;
    for (std::size_t i = 0; i < s.cells(); ++i) {
        if (!g.updated[i]) continue;
        float F[3] = {0.0f, 0.0f, 0.0f};
        for (const Vec3& p : params)
            for (int a = 0; a < 3; ++a) F[a] = F[a] + p[static_cast<std::size_t>(a)];
        if (field != nullptr)
            for (int a = 0; a < 3; ++a) F[a] = F[a] + (*field)[i][static_cast<std::size_t>(a)];
        const double m = std::sqrt(static_cast<double>(F[0]) * F[0] + static_cast<double>(F[1]) * F[1] + static_cast<double>(F[2]) * F[2]);
        if (m > 0.0 && m < 1e-5) {
            b.count += 1;
            if (!found) {
                b.first = i;
                found = true;
            }
        }
    }
    return b;
}

}

TEST_CASE("host check (i) (ii): a uniform force alone, the count is the number of owned updated cells; at or above the bound there is no warning") {
    for (const Setup* s : {&kD2, &kD3}) {
        INFO(s->lat);
        Case c(*s, false);
        {
            const FinaliseOutput out = c.run({{5e-6f, 0.0f, 0.0f}});
            const std::vector<HostWarning> w = core11(out);
            REQUIRE(w.size() == 1);
            CHECK(w[0].text == expected_text(*s, c.geo().n_updated, c.geo().first_updated));
            CHECK(c.reads_of_field() == 0);
            const Brute b = brute(*s, c.geo(), {{5e-6f, 0.0f, 0.0f}}, nullptr);
            CHECK(b.count == c.geo().n_updated);
            CHECK(b.first == c.geo().first_updated);
        }
        {
            const FinaliseOutput out = c.run({{2e-5f, 0.0f, 0.0f}});
            CHECK(core11(out).empty());
        }
        {
            const FinaliseOutput out = c.run({{0.0f, 0.0f, 0.0f}});
            CHECK(core11(out).empty());
        }
    }
}

TEST_CASE("host check (iii) (iv): a force field, three updated cells and one wall cell at magnitude 3e-6; a field that cancels the uniform force exactly") {
    for (const Setup* s : {&kD2, &kD3}) {
        INFO(s->lat);
        Case c(*s, true);
        const std::uint32_t z1 = s->two_d ? 0u : 1u;
        const std::size_t a = index_of(*s, 4, 2, z1), b = index_of(*s, 2, 7 % s->n[1], z1), d = index_of(*s, 6, 1, z1), wall = index_of(*s, 0, 3, z1);
        REQUIRE(c.geo().updated[a]);
        REQUIRE(c.geo().updated[b]);
        REQUIRE(c.geo().updated[d]);
        REQUIRE_FALSE(c.geo().updated[wall]);
        {
            c.fill_field({0.0f, 0.0f, 0.0f});
            c.set_field(a, {3e-6f, 0.0f, 0.0f});
            c.set_field(b, {0.0f, -3e-6f, 0.0f});
            c.set_field(d, s->two_d ? Vec3{3e-6f, 0.0f, 0.0f} : Vec3{0.0f, 0.0f, 3e-6f});
            c.set_field(wall, {3e-6f, 0.0f, 0.0f});
            const FinaliseOutput out = c.run({{0.0f, 0.0f, 0.0f}});
            const std::vector<HostWarning> w = core11(out);
            REQUIRE(w.size() == 1);
            std::size_t lowest = a;
            for (const std::size_t i : {b, d}) lowest = std::min(lowest, i);
            CHECK(w[0].text == expected_text(*s, 3, lowest));
            CHECK(c.reads_of_field() == 1);
        }
        {
            const Vec3 p = {1e-5f, -2e-5f, s->two_d ? 0.0f : 1.5e-5f};
            c.fill_field({2e-5f, 0.0f, 0.0f});
            const std::size_t at = index_of(*s, 3, 4, z1);
            REQUIRE(c.geo().updated[at]);
            c.set_field(at, {-p[0], -p[1], -p[2]});
            const FinaliseOutput out = c.run({p});
            CHECK(core11(out).empty());
            CHECK(c.reads_of_field() == 1);
        }
        {
            std::vector<Vec3> field(s->cells(), Vec3{0.0f, 0.0f, 0.0f});
            for (std::size_t i = 0; i < s->cells(); ++i) {
                const float m = (i % 5 == 0) ? 4e-6f : ((i % 5 == 1) ? 2e-5f : 0.0f);
                field[i] = {m, i % 2 == 0 ? m : -m, 0.0f};
                c.set_field(i, field[i]);
            }
            const Vec3 p = {3e-6f, 0.0f, 0.0f};
            const Brute want = brute(*s, c.geo(), {p}, &field);
            REQUIRE(want.count > 0);
            const std::vector<HostWarning> w = core11(c.run({p}));
            REQUIRE(w.size() == 1);
            CHECK(w[0].text == expected_text(*s, want.count, want.first));
        }
    }
}

TEST_CASE("host check (v): a z component in a force field on D2Q9 is a Configuration error with the count and the lowest cell, nothing returned") {
    Case c(kD2, true);
    const std::size_t first = index_of(kD2, 3, 2, 0), second = index_of(kD2, 7, 5, 0);
    c.set_field(first, {0.0f, 0.0f, 1e-9f});
    c.set_field(second, {1e-5f, 0.0f, 1e-9f});
    try {
        const FinaliseOutput out = c.run({{1e-5f, 0.0f, 0.0f}});
        FAIL("a z component on D2Q9 was accepted, warnings: " << out.warnings.size());
    } catch (const turbolbm::Error& e) {
        CHECK(e.kind() == turbolbm::ErrorKind::Configuration);
        const std::string w = e.what();
        CHECK(w.find("CORE-10: field 'force_static' has a non-zero z component on a two-dimensional lattice in 2 cell(s), first at (3, 2, 0)") != std::string::npos);
    }
    Case d(kD2, true);
    d.set_field(index_of(kD2, 0, 4, 0), {0.0f, 0.0f, 1e-9f});
    d.set_field(index_of(kD2, 6, 6, 0), {0.0f, 0.0f, -0.0f});
    try {
        d.run({{1e-5f, 0.0f, 0.0f}});
        FAIL("a z component in a wall cell of D2Q9 was accepted");
    } catch (const turbolbm::Error& e) {
        CHECK(e.kind() == turbolbm::ErrorKind::Configuration);
        CHECK(std::string(e.what()).find("in 1 cell(s), first at (0, 4, 0)") != std::string::npos);
    }
    Case e3(kD3, true);
    e3.set_field(index_of(kD3, 3, 2, 1), {0.0f, 0.0f, 1e-9f});
    CHECK_NOTHROW(e3.run({{1e-5f, 0.0f, 0.0f}}));
}
