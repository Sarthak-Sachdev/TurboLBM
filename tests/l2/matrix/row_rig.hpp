#pragma once

#include <algorithm>
#include <array>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <limits>
#include <memory>
#include <optional>
#include <set>
#include <string>
#include <utility>
#include <vector>

#include <doctest/doctest.h>

#include "base/exact_sum.hpp"
#include "boundary/pressure_rig.hpp"
#include "common/l2_rows.hpp"
#include "model/collision/mrt.hpp"
#include "reference/pair_rig.hpp"
#include "restart/geometry_rig.hpp"
#include "restart/restart_rig.hpp"
#include "sim_core/m12b_rig.hpp"

namespace turbolbm_l2 {

namespace m13 = turbolbm_m13b;
namespace m18 = turbolbm_m18;
namespace md = turbolbm::model;
namespace sm = turbolbm::sim;
namespace be = turbolbm::backend;

inline std::set<std::size_t>& program_set() {
    static std::set<std::size_t> s;
    return s;
}
inline void note_program(const sm::BuiltModel& b) {
    program_set().insert(std::hash<std::string>{}(b.source.text + (b.config.f16s == md::F16sVariant::hardware ? "|hw" : "|sw") + (b.config.deterministic ? "|det" : "|nodet")));
}
struct ProgramReport {
    ~ProgramReport() {
        if (!program_set().empty()) std::printf("[m112c] distinct programs built by this process: %zu\n", program_set().size());
    }
};
inline const ProgramReport program_report{};

inline double seconds_since(std::chrono::steady_clock::time_point t0) { return std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count(); }

inline const m13::LatSpec& lat_of(Lat l) { return m13::lat_spec(name(l)); }
inline md::Elem elem_of(Store s) { return s == Store::f32 ? md::Elem::f32 : (s == Store::f16s ? md::Elem::f16s : md::Elem::f16c); }
inline md::WallMode mode_of(Wall w) { return w == Wall::one_step ? md::WallMode::one_step : md::WallMode::implicit; }
inline bool has_moving(const MatrixRow& r) { return r.bnd != Bnd::plain; }
inline bool is_local(const MatrixRow& r) { return r.bnd == Bnd::mw_local || r.bnd == Bnd::pr_local; }
inline bool has_pressure(const MatrixRow& r) { return r.bnd == Bnd::pr_ref || r.bnd == Bnd::pr_local; }
inline bool has_force(const MatrixRow& r) { return r.force != Frc::none; }
inline bool has_les(const MatrixRow& r) { return r.extra == Extra::les; }

inline md::ModelConfig row_config(const MatrixRow& r, const char* streaming) {
    const std::string l = name(r.lat);
    const turbolbm::Lattice& lat = turbolbm::lattice(l);
    md::ModelConfig cfg;
    cfg.modules = {"lattice." + l, streaming, "boundary.wall"};
    if (r.op == Op::srt) cfg.modules.push_back("collision.srt");
    else if (r.op == Op::trt) cfg.modules.push_back("collision.trt");
    else cfg.modules.push_back("collision.mrt." + l);
    if (has_force(r)) cfg.modules.push_back("force.uniform");
    if (r.force == Frc::field) cfg.modules.push_back("force.static");
    if (has_les(r)) {
        cfg.modules.push_back("subgrid.smagorinsky");
        cfg.modules.push_back("subgrid.nu_t");
    }
    cfg.modules.push_back("observe.sums");
    cfg.modules.push_back("observe.force");
    cfg.modules.push_back("output.fields");
    if (has_moving(r)) cfg.modules.push_back("boundary.moving_wall");
    if (is_local(r)) cfg.modules.push_back("boundary.wall_density_local");
    if (has_moving(r)) cfg.modules.push_back("boundary.equilibrium");
    if (has_pressure(r)) cfg.modules.push_back("boundary.pressure");
    cfg.storage["f"] = elem_of(r.store);
    cfg.wall = mode_of(r.wall);
    cfg.f16s = md::F16sVariant::software;
    cfg.flavours = {md::Flavour::lean, md::Flavour::writing, md::Flavour::moments_only};
    cfg.block = md::BlockGeometry{lat_of(r.lat).box, {false, false, false}, 0};
    cfg.derived_outputs = {"rho", "u"};
    if (r.op == Op::mrt) {
        md::MrtRates rates;
        rates.omega = 1.6;
        cfg.params["mrt_q"] = md::ParamValue{md::mrt_collision_matrix(lat, rates), false};
    } else {
        cfg.params["omega"] = md::ParamValue{{1.6}, false};
    }
    if (has_force(r)) {
        const std::array<double, 3> f = m13::body_force(lat);
        cfg.params["body_force"] = md::ParamValue{{f[0], f[1], f[2]}, false};
    }
    return cfg;
}

inline m13::HostState row_state(const MatrixRow& r, std::optional<m13::Fractions> fractions = std::nullopt) {
    const m13::Fractions fr = fractions ? *fractions : (r.bnd == Bnd::plain ? m13::Fractions{} : m13::Fractions{0.15, 0.03, 0.03, 0.03, true});
    m13::HostState hs = m13::make_state(lat_of(r.lat), fr);
    if (has_pressure(r)) turbolbm_m17d::pressure_densities(hs);
    return hs;
}

inline std::vector<float> static_force_field(const m13::HostState& hs) {
    const std::size_t N = static_cast<std::size_t>(hs.n_cells);
    std::vector<float> f(3 * N, 0.0f);
    std::mt19937 g(20261118);
    for (std::size_t n = 0; n < N; ++n)
        for (int a = 0; a < hs.L->dim; ++a) f[static_cast<std::size_t>(a) * N + n] = static_cast<float>(1e-4 * (2.0 * turbolbm_m09b::uniform(g) - 1.0));
    return f;
}

inline void load_row(m13::Side& s, const MatrixRow& r, const m13::HostState& hs, bool zero_force_field = false) {
    s.load(hs);
    if (r.force == Frc::field) {
        const std::vector<float> f = zero_force_field ? std::vector<float>(3u * static_cast<std::size_t>(hs.n_cells), 0.0f) : static_force_field(hs);
        s.drv->write_field("force_static", turbolbm_m09b::bytes_of(f));
    }
}

struct Tally {
    std::size_t asserts = 0, failures = 0;
    std::string checks;
    std::string notes;
    void expect(bool ok) {
        ++asserts;
        if (!ok) ++failures;
        CHECK(ok);
    }
    void expect_zero(std::size_t diff) {
        ++asserts;
        if (diff != 0) ++failures;
        CHECK(diff == 0);
    }
    void ran(const char* name) { checks += (checks.empty() ? "" : " ") + std::string(name); }
};

struct Checks {
    bool views_sums_flavours_rest = true, work_groups = false, restarts = false, geometry = false, force = false;
};

inline std::vector<float> floats_of_field(sm::Driver& d, const char* name) { return turbolbm_m09b::floats_of(d.read_field(name)); }

inline std::vector<std::pair<std::string, std::vector<std::byte>>> population_and_payload(const sm::RawState& s) {
    std::vector<std::pair<std::string, std::vector<std::byte>>> out;
    for (const auto& f : s.fields)
        if (f.first == "f" || f.first == "outlet_u_prev" || f.first == "probe") out.push_back(f);
    return out;
}
inline std::size_t bytes_differ(const std::vector<std::pair<std::string, std::vector<std::byte>>>& a, const std::vector<std::pair<std::string, std::vector<std::byte>>>& b) {
    if (a.size() != b.size()) return a.size() + b.size() + 1;
    std::size_t d = 0;
    for (std::size_t i = 0; i < a.size(); ++i) {
        if (a[i].first != b[i].first || a[i].second.size() != b[i].second.size()) {
            ++d;
            continue;
        }
        for (std::size_t j = 0; j < a[i].second.size(); ++j) d += a[i].second[j] != b[i].second[j] ? 1u : 0u;
    }
    return d;
}

struct HostSums {
    std::uint64_t cells = 0;
    turbolbm::Fixed128 mass;
    std::array<turbolbm::Fixed128, 3> momentum;
};
inline HostSums host_sums(const m13::HostState& hs, const std::vector<float>& incoming) {
    const std::size_t q = static_cast<std::size_t>(hs.L->q), N = static_cast<std::size_t>(hs.n_cells);
    REQUIRE(incoming.size() == q * N);
    HostSums s;
    for (std::size_t n = 0; n < N; ++n) {
        if (!hs.updated(n)) continue;
        ++s.cells;
        for (std::size_t k = 0; k < q; ++k) {
            const std::optional<std::int64_t> v = turbolbm::to_fixed(static_cast<double>(incoming[k * N + n]), 62);
            if (!v.has_value()) FAIL("host_sums: a value of the incoming view is not finite or exceeds the bound");
            s.mass.add(*v);
            for (std::size_t a = 0; a < 3; ++a) {
                const int c = hs.L->c[k][a];
                if (c > 0) s.momentum[a].add(*v);
                else if (c < 0) s.momentum[a].add(-*v);
            }
        }
    }
    return s;
}
inline std::size_t sums_differ(const sm::IncomingSums& a, const sm::IncomingSums& b) {
    std::size_t d = (a.cells != b.cells ? 1u : 0u) + (a.mass_raw == b.mass_raw ? 0u : 1u) + (a.s != b.s ? 1u : 0u);
    for (std::size_t i = 0; i < 3; ++i) d += a.momentum_raw[i] == b.momentum_raw[i] ? 0u : 1u;
    return d;
}
inline std::size_t sums_differ(const sm::IncomingSums& a, const HostSums& h) {
    std::size_t d = (a.cells != h.cells ? 1u : 0u) + (a.mass_raw == h.mass ? 0u : 1u) + (a.s != 62 ? 1u : 0u);
    for (std::size_t i = 0; i < 3; ++i) d += a.momentum_raw[i] == h.momentum[i] ? 0u : 1u;
    return d;
}

inline std::vector<std::uint32_t> decoded_patterns(md::Elem storage, const std::vector<std::uint32_t>& raw) {
    std::vector<std::uint32_t> out(raw.size());
    for (std::size_t i = 0; i < raw.size(); ++i) out[i] = m18::decode_bits(storage, raw[i]);
    return out;
}

inline std::vector<float> unique_view(const m13::HostState& hs, md::Elem storage, float other = 0.0f) {
    const std::size_t q = static_cast<std::size_t>(hs.L->q), N = static_cast<std::size_t>(hs.n_cells);
    std::vector<float> v(q * N, other);
    const std::vector<std::uint16_t>* pat = nullptr;
    if (storage != md::Elem::f32) {
        pat = &m18::unique_patterns(storage);
        REQUIRE(q * N <= pat->size());
    }
    for (std::size_t n = 0; n < N; ++n) {
        if (!hs.updated(n)) continue;
        for (std::size_t k = 0; k < q; ++k) {
            const std::size_t i = q * n + k;
            v[k * N + n] = pat == nullptr ? 1.0f + static_cast<float>(i) : m18::float_of(m18::decode_bits(storage, (*pat)[i]));
        }
    }
    return v;
}
inline std::size_t nonzero_elements(const std::vector<std::byte>& raw, std::size_t eb) {
    REQUIRE(raw.size() % eb == 0);
    std::size_t count = 0;
    for (std::size_t i = 0; i < raw.size() / eb; ++i) count += m13::pattern_at(raw, i, eb) != 0u ? 1u : 0u;
    return count;
}

struct Continuation {
    m18::Trace trace, payload;
    std::vector<std::uint32_t> outputs;
    sm::RawState end;
};
inline Continuation continue_run(sm::Driver& d, std::uint32_t steps, bool nu_t, const char* payload_field) {
    Continuation c;
    const auto record = [&] {
        c.trace.push_back(d.incoming("f"));
        if (payload_field != nullptr) c.payload.push_back(turbolbm_m09b::floats_of(d.read_field(payload_field)));
    };
    record();
    for (std::uint32_t i = 0; i < steps; ++i) {
        d.run(1, "lean");
        record();
    }
    d.run(1, "writing");
    c.outputs = m18::output_bits(d, nu_t);
    if (payload_field != nullptr) c.payload.push_back(turbolbm_m09b::floats_of(d.read_field(payload_field)));
    c.end = d.raw_state();
    return c;
}
inline std::size_t continuation_differs(const Continuation& a, const Continuation& b) {
    std::size_t d = m18::trace_diff(a.trace, b.trace);
    d += m18::trace_diff(a.payload, b.payload);
    d += m13::differing(a.outputs, b.outputs);
    d += m18::raw_state_diff(a.end, b.end);
    return d;
}

inline void rebuild_driver(m13::Side& s, sm::DriverOptions options) {
    s.drv.reset();
    s.drv = std::make_unique<sm::Driver>(be::test_device(), *s.built, turbolbm_m12b::computed_schedule(m13::modules(), *s.built), options);
}

inline void force_check(const MatrixRow& row, const m13::HostState& hs, m13::Side& p, m13::Side& q, Tally& tl);

class RowRig {
public:
    RowRig(const MatrixRow& row, std::size_t index)
        : row_(row), index_(index), hs_(row_state(row)), build_start_(std::chrono::steady_clock::now()), p_(row_config(row, "streaming.inplace")), q_(row_config(row, "streaming.two_array")) {
        build_seconds_ = seconds_since(build_start_);
        note_program(*p_.built);
        note_program(*q_.built);
        rebuild_driver(p_, sm::DriverOptions{});
        rebuild_driver(q_, sm::DriverOptions{});
    }
    double build_seconds() const { return build_seconds_; }

    void run(const Checks& c, Tally& t) {
        if (c.views_sums_flavours_rest) {
            r1_r2(t);
            r3(t);
            r4(t);
            r5(p_, "P", t);
            r5(q_, "Q", t);
            r10(t);
        }
        if (c.work_groups) work_groups(t);
        if (c.restarts) {
            r6(p_, "P", 0, t);
            r6(q_, "Q", 1, t);
            r7(p_, "P", 0, t);
            r7(q_, "Q", 1, t);
            r8(p_, "P", 0, t);
            r8(q_, "Q", 1, t);
        }
        if (c.geometry && row_.bnd == Bnd::plain) r9(t);
        if (c.force) force_check(row_, hs_, p_, q_, t);
    }

private:
    std::string where(const char* check, const char* generator, std::uint64_t time) const {
        return label(row_) + ", check " + check + ", generator " + generator + ", t " + std::to_string(time);
    }
    const char* payload_name() const { return has_pressure(row_) ? "outlet_u_prev" : nullptr; }
    std::size_t eb() const { return m13::storage_bytes(elem_of(row_.store)); }
    void start(m13::Side& s) {
        load_row(s, row_, hs_);
        s.drv->setup();
    }
    void start_both() {
        start(p_);
        start(q_);
    }

    std::size_t payload_diff() {
        if (payload_name() == nullptr) return 0;
        return m13::differing(floats_of_field(*p_.drv, payload_name()), floats_of_field(*q_.drv, payload_name()));
    }
    std::size_t views_diff(std::uint64_t t) {
        std::size_t d = 0;
        {
            const std::vector<float> a = p_.drv->incoming("f"), b = q_.drv->incoming("f");
            REQUIRE(a.size() == static_cast<std::size_t>(hs_.L->q) * static_cast<std::size_t>(hs_.n_cells));
            d += m13::differing(a, b);
        }
        {
            const std::vector<float> a = p_.drv->outgoing("f"), b = q_.drv->outgoing("f");
            REQUIRE(a.size() == static_cast<std::size_t>(hs_.L->q) * static_cast<std::size_t>(hs_.n_cells));
            d += m13::differing(a, b);
            if (t >= 1) {
                const unsigned parity = static_cast<unsigned>(t % 2);
                const md::Elem st = elem_of(row_.store);
                const std::vector<std::uint32_t> g_in = decoded_patterns(st, m13::gather_inplace_outgoing(hs_, mode_of(row_.wall), p_.drv->read_field("f"), eb(), parity));
                const std::vector<std::uint32_t> g_ref = decoded_patterns(st, m13::gather_two_array_outgoing(hs_, q_.drv->read_field("f"), eb(), parity));
                d += m13::differing(m18::bits_of(a), g_in);
                d += m13::differing(m18::bits_of(b), g_ref);
                d += m13::differing(g_in, g_ref);
            }
        }
        d += payload_diff();
        return d;
    }
    std::size_t writing_diff() {
        p_.drv->run(1, "writing");
        q_.drv->run(1, "writing");
        std::size_t d = m13::differing(floats_of_field(*p_.drv, "rho"), floats_of_field(*q_.drv, "rho"));
        d += m13::differing(floats_of_field(*p_.drv, "u"), floats_of_field(*q_.drv, "u"));
        if (has_les(row_)) d += m13::differing(floats_of_field(*p_.drv, "nu_t"), floats_of_field(*q_.drv, "nu_t"));
        d += payload_diff();
        return d;
    }
    std::size_t sums_diff(sm::IncomingSums* keep) {
        const sm::IncomingSums a = p_.drv->sum_incoming("f"), b = q_.drv->sum_incoming("f");
        std::size_t d = sums_differ(a, b);
        d += sums_differ(a, host_sums(hs_, p_.drv->incoming("f")));
        d += sums_differ(b, host_sums(hs_, q_.drv->incoming("f")));
        if (a.cells == 0 || a.mass_raw == turbolbm::Fixed128{}) ++d;
        if (keep != nullptr) *keep = a;
        return d;
    }

    void r1_r2(Tally& tl) {
        tl.ran("R1");
        tl.ran("R2");
        start_both();
        std::uint64_t t = 0;
        {
            const std::string w = where("R1 R2 views and sums", "P/Q", t);
            INFO(w);
            tl.expect_zero(views_diff(t));
            tl.expect_zero(sums_diff(&sums_t0_));
        }
        for (const std::uint64_t target : {1u, 2u, 3u, 100u}) {
            p_.drv->run(target - t, "lean");
            q_.drv->run(target - t, "lean");
            t = target;
            const std::string w = where("R1 R2 views and sums", "P/Q", t);
            INFO(w);
            tl.expect_zero(views_diff(t));
            if (t == 100) tl.expect_zero(sums_diff(&sums_t100_));
            if (t == 3) {
                const std::string w3 = where("R1 writing step", "P/Q", t);
                INFO(w3);
                tl.expect_zero(writing_diff());
                ++t;
            }
        }
        {
            const std::string w = where("R1 writing step", "P/Q", t);
            INFO(w);
            tl.expect_zero(writing_diff());
        }
    }

    void work_groups(Tally& tl) {
        tl.ran("R2wg");
        for (const std::uint32_t wg : {1u, 64u}) {
            rebuild_driver(p_, [&] {
                sm::DriverOptions o;
                o.reduce_work_group = wg;
                return o;
            }());
            start(p_);
            std::uint64_t t = 0;
            for (const std::uint64_t target : {0u, 100u}) {
                if (target > t) p_.drv->run(target - t, "lean");
                t = target;
                const std::string w = where(("R2 work group " + std::to_string(wg)).c_str(), "P", t);
                INFO(w);
                const sm::IncomingSums s = p_.drv->sum_incoming("f");
                tl.expect_zero(sums_differ(s, t == 0 ? sums_t0_ : sums_t100_));
                tl.expect_zero(sums_differ(s, host_sums(hs_, p_.drv->incoming("f"))));
            }
        }
        rebuild_driver(p_, sm::DriverOptions{});
    }

    std::vector<const char*> derived_names() const {
        std::vector<const char*> n;
        if (has_les(row_)) n.push_back("nu_t");
        n.push_back("rho");
        n.push_back("u");
        return n;
    }
    void fill_nan(m13::Side& s, const char* name) {
        std::vector<float> v = turbolbm_m09b::floats_of(s.drv->read_field(name));
        const std::size_t N = static_cast<std::size_t>(hs_.n_cells);
        for (std::size_t i = 0; i < v.size(); ++i)
            if (hs_.updated(i % N) && hs_.kind[i % N] != m13::Kind::equilibrium) v[i] = std::numeric_limits<float>::quiet_NaN();
        s.drv->write_field(name, turbolbm_m09b::bytes_of(v));
    }
    void r3(Tally& tl) {
        tl.ran("R3");
        const std::vector<const char*> names = derived_names();
        std::vector<std::vector<float>> a0, m5;
        std::vector<std::pair<std::string, std::vector<std::byte>>> f6;
        {
            start(p_);
            for (const char* n : names) a0.push_back(turbolbm_m09b::floats_of(p_.drv->read(n)));
            p_.drv->run(5, "lean");
            for (const char* n : names) m5.push_back(turbolbm_m09b::floats_of(p_.drv->read(n)));
            p_.drv->run(1, "lean");
            f6 = population_and_payload(p_.drv->raw_state());
        }
        {
            start(p_);
            for (const char* n : names) fill_nan(p_, n);
            p_.drv->run(1, "writing");
            for (std::size_t i = 0; i < names.size(); ++i) {
                const std::string w = where((std::string("R3 VAL-6 writing at t = 0, field ") + names[i]).c_str(), "P", 0);
                INFO(w);
                tl.expect_zero(m13::differing(floats_of_field(*p_.drv, names[i]), a0[i]));
            }
            p_.drv->run(4, "writing");
            for (const char* n : names) fill_nan(p_, n);
            p_.drv->run(1, "writing");
            for (std::size_t i = 0; i < names.size(); ++i) {
                const std::string w = where((std::string("R3 VAL-6 writing at t = 5, field ") + names[i]).c_str(), "P", 5);
                INFO(w);
                tl.expect_zero(m13::differing(floats_of_field(*p_.drv, names[i]), m5[i]));
            }
            const std::string w = where("R3 VAL-6 populations and payload at t = 6", "P", 6);
            INFO(w);
            tl.expect_zero(bytes_differ(population_and_payload(p_.drv->raw_state()), f6));
        }
    }
    void r4(Tally& tl) {
        tl.ran("R4");
        std::vector<std::pair<std::string, std::vector<std::byte>>> with_reads;
        start(p_);
        p_.drv->run(5, "lean");
        for (const char* n : derived_names()) (void)p_.drv->read(n);
        p_.drv->run(5, "lean");
        with_reads = population_and_payload(p_.drv->raw_state());
        start(p_);
        p_.drv->run(10, "lean");
        const std::string w = where("R4 VAL-21 read between steps", "P", 10);
        INFO(w);
        tl.expect_zero(bytes_differ(with_reads, population_and_payload(p_.drv->raw_state())));
    }

    void r5(m13::Side& s, const char* g, Tally& tl) {
        tl.ran(std::string(std::string("R5") + g).c_str());
        m13::HostState rest = hs_;
        std::fill(rest.rho.begin(), rest.rho.end(), 1.0f);
        std::fill(rest.u.begin(), rest.u.end(), 0.0f);
        load_row(s, row_, rest, true);
        if (has_force(row_)) s.drv->set_parameter("body_force", std::vector<double>{0.0, 0.0, 0.0});
        s.drv->setup();
        s.drv->run(10, "lean");
        s.drv->run(1, "writing");
        const std::string w = where("R5 VAL-19 rest state", g, 11);
        INFO(w);
        const std::vector<std::byte> raw = s.drv->read_field("f");
        const std::uint32_t mask = eb() == 4u ? 0x7fffffffu : 0x7fffu;
        std::size_t bad_pop = 0;
        for (std::size_t i = 0; i < raw.size() / eb(); ++i) bad_pop += (m13::pattern_at(raw, i, eb()) & mask) != 0u ? 1u : 0u;
        tl.expect_zero(bad_pop);
        const std::vector<float> rho = floats_of_field(*s.drv, "rho"), u = floats_of_field(*s.drv, "u");
        const std::size_t N = static_cast<std::size_t>(hs_.n_cells);
        std::size_t bad_rho = 0, bad_u = 0, bad_nu = 0;
        const std::vector<float> nu = has_les(row_) ? floats_of_field(*s.drv, "nu_t") : std::vector<float>{};
        for (std::size_t n = 0; n < N; ++n) {
            if (!hs_.updated(n)) continue;
            bad_rho += rho[n] != 1.0f ? 1u : 0u;
            for (int a = 0; a < hs_.L->dim; ++a) bad_u += u[static_cast<std::size_t>(a) * N + n] != 0.0f ? 1u : 0u;
            if (!nu.empty()) bad_nu += nu[n] != 0.0f ? 1u : 0u;
        }
        tl.expect_zero(bad_rho);
        tl.expect_zero(bad_u);
        tl.expect_zero(bad_nu);
        if (payload_name() != nullptr) {
            const std::vector<float> pl = floats_of_field(*s.drv, payload_name());
            std::size_t bad = 0;
            for (const float v : pl) bad += v != 0.0f ? 1u : 0u;
            tl.expect(!pl.empty());
            tl.expect_zero(bad);
        }
        if (has_force(row_)) {
            const std::array<double, 3> f = m13::body_force(*hs_.L);
            s.drv->set_parameter("body_force", std::vector<double>{f[0], f[1], f[2]});
            s.drv->run(1, "lean");
            tl.expect(nonzero_elements(s.drv->read_field("f"), eb()) > 0);
        }
    }

    void r6(m13::Side& s, const char* g, std::size_t gi, Tally& tl) {
        (void)gi;
        tl.ran((std::string("R6") + g).c_str());
        const md::Elem st = elem_of(row_.store);
        const std::size_t q = static_cast<std::size_t>(hs_.L->q);
        std::size_t n_updated = 0;
        for (std::uint64_t n = 0; n < hs_.n_cells; ++n) n_updated += hs_.updated(n) ? 1u : 0u;
        REQUIRE(n_updated > 0);
        const std::vector<float> v = unique_view(hs_, st);
        const float sentinel = st == md::Elem::f32 ? 12345.0f : m18::float_of(m18::decode_bits(st, m18::unique_patterns(st).back()));
        const std::vector<float> written = unique_view(hs_, st, sentinel);
        for (const std::uint64_t t : {3u, 4u}) {
            start(s);
            s.drv->run(t, "lean");
            const std::string w = where("R6 MEM-25 write_incoming", g, t);
            INFO(w);
            s.drv->write_field("f", std::vector<std::byte>(s.drv->read_field("f").size(), std::byte{0}));
            tl.expect(nonzero_elements(s.drv->read_field("f"), eb()) == 0);
            s.drv->write_incoming("f", written);
            tl.expect(s.drv->step() == t);
            tl.expect_zero(m13::differing(s.drv->incoming("f"), v));
            tl.expect(nonzero_elements(s.drv->read_field("f"), eb()) == q * n_updated);
        }
    }

    void r7(m13::Side& s, const char* g, std::size_t gi, Tally& tl) {
        tl.ran((std::string("R7") + g).c_str());
        const std::uint64_t t0 = 5u + static_cast<std::uint64_t>((index_ + gi) % 2u);
        const std::string w = where("R7 VAL-5 raw restart", g, t0);
        INFO(w);
        start(s);
        s.drv->run(t0, "lean");
        const sm::RawState state = s.drv->raw_state();
        tl.expect(state.step == t0);
        const Continuation ca = continue_run(*s.drv, 50, has_les(row_), payload_name());
        {
            s.drv->restore(state);
            tl.expect(s.drv->step() == state.step);
            tl.expect_zero(m18::raw_state_diff(state, s.drv->raw_state()));
            const Continuation cb = continue_run(*s.drv, 50, has_les(row_), payload_name());
            tl.expect_zero(continuation_differs(ca, cb));
        }
        {
            rebuild_driver(s, sm::DriverOptions{});
            s.drv->restore(state);
            tl.expect(s.drv->step() == state.step);
            tl.expect_zero(m18::raw_state_diff(state, s.drv->raw_state()));
            const Continuation cc = continue_run(*s.drv, 50, has_les(row_), payload_name());
            tl.expect_zero(continuation_differs(ca, cc));
        }
        {
            sm::RawState flipped = state;
            bool found = false;
            for (auto& p : flipped.parity)
                if (p.first == "f") {
                    p.second = static_cast<std::uint8_t>(p.second ^ 1u);
                    found = true;
                }
            tl.expect(found);
            s.drv->restore(flipped);
            const std::size_t diff = m18::trace_diff_count(m18::Trace{ca.trace.front()}, m18::Trace{s.drv->incoming("f")});
            tl.notes += std::string("R7") + g + " flipped parity " + std::to_string(diff) + ";";
            tl.expect(diff > 0);
        }
    }

    void r8(m13::Side& s, const char* g, std::size_t gi, Tally& tl) {
        tl.ran((std::string("R8") + g).c_str());
        const std::uint64_t t0 = 5u + static_cast<std::uint64_t>((index_ + gi) % 2u);
        const std::string w = where("R8 MEM-14 (c) incoming-view restart", g, t0);
        INFO(w);
        constexpr std::uint32_t kSteps = 20;
        start(s);
        s.drv->run(t0, "lean");
        sm::RawState zeroed = s.drv->raw_state();
        std::vector<std::byte>* pop = m18::field_of(zeroed, "f");
        REQUIRE(pop != nullptr);
        std::fill(pop->begin(), pop->end(), std::byte{0});
        const std::vector<float> view = s.drv->incoming("f");
        const m18::Trace ta = m18::trace_incoming(*s.drv, kSteps);
        s.drv->run(1, "writing");
        const std::vector<std::uint32_t> oa = m18::output_bits(*s.drv, has_les(row_));
        s.drv->restore(zeroed);
        tl.expect(s.drv->step() == t0);
        s.drv->write_incoming("f", view);
        const m18::Trace tb = m18::trace_incoming(*s.drv, kSteps);
        s.drv->run(1, "writing");
        const std::vector<std::uint32_t> ob = m18::output_bits(*s.drv, has_les(row_));
        if (row_.wall == Wall::one_step) {
            tl.expect_zero(m18::trace_diff(ta, tb));
            tl.expect_zero(m13::differing(oa, ob));
        } else {
            tl.expect_zero(m13::differing(ta.front(), tb.front()));
            const std::size_t d = m18::trace_diff_count(ta, tb);
            tl.notes += std::string("R8") + g + " implicit control " + std::to_string(d) + ";";
            tl.expect(d > 0);
        }
    }

    std::size_t r9_script(bool quiet) {
        const bool one_step = row_.wall == Wall::one_step;
        const std::vector<m18::Event> events = one_step ? m18::events_one_step(hs_) : m18::events_implicit(hs_);
        start_both();
        m13::HostState cur = hs_;
        std::uint64_t t = 0;
        std::size_t d = 0;
        const auto cmp = [&](const std::vector<float>& a, const std::vector<float>& b) { return quiet ? m18::silent_diff(a, b) : m13::differing(a, b); };
        const auto views = [&] {
            const std::string w = where("R9 MEM-20 geometry changes", "P/Q", t);
            INFO(w);
            d += cmp(p_.drv->incoming("f"), q_.drv->incoming("f"));
            d += cmp(p_.drv->outgoing("f"), q_.drv->outgoing("f"));
        };
        views();
        std::size_t next = 0;
        constexpr std::uint64_t kEnd = 20;
        while (t < kEnd) {
            while (next < events.size() && events[next].t == t) {
                const std::string what = "change at t = " + std::to_string(t) + ": " + events[next].what;
                INFO(what);
                const m13::HostState to = m18::with_kinds(cur, events[next].to);
                const std::vector<std::uint64_t> cells = m18::newly_updated(cur, to);
                const std::vector<float> values = m18::weight_values(*cur.L, cells.size());
                m18::change(p_, to, cells, values);
                m18::change(q_, to, cells, values);
                cur = to;
                ++next;
                views();
            }
            p_.drv->run(1, "lean");
            q_.drv->run(1, "lean");
            ++t;
            views();
        }
        p_.drv->run(1, "writing");
        q_.drv->run(1, "writing");
        const std::string w = where("R9 MEM-20 writing step after the changes", "P/Q", t);
        INFO(w);
        d += cmp(floats_of_field(*p_.drv, "rho"), floats_of_field(*q_.drv, "rho"));
        d += cmp(floats_of_field(*p_.drv, "u"), floats_of_field(*q_.drv, "u"));
        return d;
    }
    void r9(Tally& tl) {
        tl.ran("R9");
        tl.expect_zero(r9_script(false));
        if (row_.wall != Wall::one_step) return;
        for (const sm::GeometryFault fault : {sm::GeometryFault::no_refile, sm::GeometryFault::store_before_types}) {
            sm::DriverOptions o;
            o.geometry_fault = fault;
            rebuild_driver(p_, o);
            const std::size_t diff = r9_script(true);
            tl.notes += std::string("R9 ") + (fault == sm::GeometryFault::no_refile ? "no_refile " : "store_before_types ") + std::to_string(diff) + ";";
            tl.expect(diff > 0);
        }
        rebuild_driver(p_, sm::DriverOptions{});
    }

    void r10(Tally& tl) {
        tl.ran("R10");
        const auto run_one = [&](std::vector<float>& inc, std::vector<float>& out, std::vector<std::byte>& pop, std::vector<std::vector<float>>& fields) {
            start(p_);
            p_.drv->run(7, "lean");
            inc = p_.drv->incoming("f");
            out = p_.drv->outgoing("f");
            p_.drv->run(1, "writing");
            pop = p_.drv->read_field("f");
            fields.clear();
            for (const char* n : {"rho", "u"}) fields.push_back(floats_of_field(*p_.drv, n));
            if (has_les(row_)) fields.push_back(floats_of_field(*p_.drv, "nu_t"));
        };
        std::vector<float> inc_c, out_c, inc_p, out_p;
        std::vector<std::byte> pop_c, pop_p;
        std::vector<std::vector<float>> f_c, f_p;
        run_one(inc_c, out_c, pop_c, f_c);
        p_.drv.reset();
        p_.drv = std::make_unique<sm::Driver>(be::test_device(), *p_.built, sm::prototype_schedule(p_.built->source, p_.built->active, p_.built->config), sm::DriverOptions{});
        run_one(inc_p, out_p, pop_p, f_p);
        const std::string w = where("R10 prototype schedule against computed schedule", "P", 8);
        INFO(w);
        tl.expect_zero(m13::differing(inc_c, inc_p));
        tl.expect_zero(m13::differing(out_c, out_p));
        tl.expect(pop_c == pop_p);
        for (std::size_t i = 0; i < f_c.size(); ++i) tl.expect_zero(m13::differing(f_c[i], f_p[i]));
        rebuild_driver(p_, sm::DriverOptions{});
    }

    MatrixRow row_;
    std::size_t index_;
    m13::HostState hs_;
    std::chrono::steady_clock::time_point build_start_;
    m13::Side p_, q_;
    double build_seconds_ = 0.0;
    sm::IncomingSums sums_t0_, sums_t100_;
};

inline Tally run_row(const MatrixRow& row, std::size_t index, const Checks& checks, double* build_seconds = nullptr) {
    INFO("row " << label(row));
    Tally t;
    RowRig rig(row, index);
    if (build_seconds != nullptr) *build_seconds = rig.build_seconds();
    rig.run(checks, t);
    return t;
}

inline std::string rows_selector() {
    std::string v;
#ifdef _MSC_VER
    char* env = nullptr;
    std::size_t len = 0;
    if (_dupenv_s(&env, &len, "TURBOLBM_L2_ROWS") == 0 && env != nullptr) {
        v = env;
        std::free(env);
    }
#else
    if (const char* env = std::getenv("TURBOLBM_L2_ROWS")) v = env;
#endif
    return v;
}

}

#include "matrix/force_rows.hpp"
