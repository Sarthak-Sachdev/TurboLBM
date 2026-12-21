#include <doctest/doctest.h>

#include <algorithm>
#include <cstdint>
#include <random>
#include <string>
#include <vector>

#include "model/collision/mrt.hpp"
#include "reference/pair_rig.hpp"

using namespace turbolbm_m13b;

namespace {

struct RowSpec {
    Row row;
    bool smagorinsky = false;
};

std::vector<float> make_field(const HostState& hs) {
    const std::size_t N = static_cast<std::size_t>(hs.n_cells);
    std::vector<float> f(3 * N, 0.0f);
    std::mt19937 g(20261118);
    for (std::size_t n = 0; n < N; ++n)
        for (int a = 0; a < hs.L->dim; ++a) f[static_cast<std::size_t>(a) * N + n] = static_cast<float>(1e-4 * (2.0 * turbolbm_m09b::uniform(g) - 1.0));
    return f;
}

md::ModelConfig config_for(const RowSpec& r, const char* streaming, const std::vector<double>& mrt_q, bool with_static) {
    md::ModelConfig cfg = config_of(r.row, streaming, mrt_q);
    std::vector<std::string> add;
    if (with_static) add.push_back("force.static");
    if (r.smagorinsky) {
        add.push_back("subgrid.smagorinsky");
        add.push_back("subgrid.nu_t");
    }
    cfg.modules.insert(std::find(cfg.modules.begin(), cfg.modules.end(), "output.fields"), add.begin(), add.end());
    return cfg;
}

void load_side(Side& s, const HostState& hs, const std::vector<float>& field, bool with_static) {
    s.load(hs);
    if (with_static) s.drv->write_field("force_static", turbolbm_m09b::bytes_of(field));
}

class StaticPair {
public:
    StaticPair(const RowSpec& r, const HostState& hs, const std::vector<float>& field, bool ref_static, const std::vector<double>& mrt_q)
        : r_(r), hs_(hs), prod_(config_for(r, "streaming.inplace", mrt_q, true)), ref_(config_for(r, "streaming.two_array", mrt_q, ref_static)) {
        load_side(prod_, hs_, field, true);
        load_side(ref_, hs_, field, ref_static);
    }
    void setup() {
        prod_.drv->setup();
        ref_.drv->setup();
        t_ = 0;
    }
    void run_to(std::uint64_t t) {
        REQUIRE(t >= t_);
        if (t > t_) {
            prod_.drv->run(t - t_, "lean");
            ref_.drv->run(t - t_, "lean");
        }
        t_ = t;
    }
    std::size_t incoming_diff() {
        const std::vector<float> a = prod_.drv->incoming("f"), b = ref_.drv->incoming("f");
        REQUIRE(a.size() == static_cast<std::size_t>(hs_.L->q) * static_cast<std::size_t>(hs_.n_cells));
        return differing(a, b);
    }
    std::size_t outgoing_diff() {
        REQUIRE(t_ >= 1);
        const std::size_t eb = storage_bytes(r_.row.storage);
        const unsigned p = static_cast<unsigned>(t_ % 2);
        return differing(gather_inplace_outgoing(hs_, r_.row.mode, prod_.drv->read_field("f"), eb, p), gather_two_array_outgoing(hs_, ref_.drv->read_field("f"), eb, p));
    }
    std::size_t writing_diff() {
        prod_.drv->run(1, "writing");
        ref_.drv->run(1, "writing");
        ++t_;
        std::size_t d = differing(turbolbm_m09b::floats_of(prod_.drv->read_field("rho")), turbolbm_m09b::floats_of(ref_.drv->read_field("rho")));
        d += differing(turbolbm_m09b::floats_of(prod_.drv->read_field("u")), turbolbm_m09b::floats_of(ref_.drv->read_field("u")));
        if (r_.smagorinsky) d += differing(turbolbm_m09b::floats_of(prod_.drv->read_field("nu_t")), turbolbm_m09b::floats_of(ref_.drv->read_field("nu_t")));
        return d;
    }

private:
    RowSpec r_;
    const HostState& hs_;
    Side prod_, ref_;
    std::uint64_t t_ = 0;
};

std::vector<double> mrt_matrix_of(const RowSpec& r) {
    if (r.row.coll != Coll::mrt) return {};
    turbolbm::model::MrtRates rates;
    rates.omega = 1.6;
    return turbolbm::model::mrt_collision_matrix(turbolbm::lattice(r.row.lat.name), rates);
}

std::vector<RowSpec> rows() {
    return {{Row{lat_spec("d2q9"), Coll::srt, md::Elem::f16s, md::WallMode::implicit}, false},
            {Row{lat_spec("d3q15"), Coll::trt, md::Elem::f32, md::WallMode::one_step}, false},
            {Row{lat_spec("d3q19"), Coll::mrt, md::Elem::f16c, md::WallMode::implicit}, false},
            {Row{lat_spec("d3q27"), Coll::srt, md::Elem::f32, md::WallMode::one_step}, true}};
}

std::string label_of(const RowSpec& r) { return label(r.row) + (r.smagorinsky ? " smagorinsky" : ""); }

}

TEST_CASE("production equals reference with a force field: four rows, incoming, outgoing, rho, u (and nu_t)") {
    for (const RowSpec& r : rows()) {
        INFO("row: " << label_of(r));
        const HostState hs = make_state(r.row.lat);
        const std::vector<float> field = make_field(hs);
        StaticPair p(r, hs, field, true, mrt_matrix_of(r));
        p.setup();
        {
            INFO("t = 0");
            CHECK(p.incoming_diff() == 0);
        }
        for (const std::uint64_t t : {1u, 2u, 3u, 100u}) {
            INFO("t = " << t);
            p.run_to(t);
            CHECK(p.incoming_diff() == 0);
            CHECK(p.outgoing_diff() == 0);
            if (t == 3) {
                INFO("writing step at t = 3");
                CHECK(p.writing_diff() == 0);
            }
        }
        {
            INFO("writing step at t = 100");
            CHECK(p.writing_diff() == 0);
        }
    }
}

TEST_CASE("negative control: production with force.static against the reference without it differs at t = 1 (D2Q9 and D3Q19 rows)") {
    for (const RowSpec& r : {rows()[0], rows()[2]}) {
        INFO("row: " << label_of(r));
        const HostState hs = make_state(r.row.lat);
        const std::vector<float> field = make_field(hs);
        StaticPair p(r, hs, field, false, mrt_matrix_of(r));
        p.setup();
        p.run_to(1);
        const std::size_t d = p.incoming_diff();
        MESSAGE(label_of(r) << ": " << d << " incoming elements differ at t = 1");
        CHECK(d > 0);
    }
}
