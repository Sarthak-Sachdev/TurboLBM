#include <doctest/doctest.h>

#include <cstdint>
#include <string>
#include <vector>

#include "diag_rig.hpp"

using namespace turbolbm_m35a;

namespace {

const std::vector<std::byte>* find_field(const sm::RawState& s, const std::string& name) {
    for (const auto& f : s.fields)
        if (f.first == name) return &f.second;
    return nullptr;
}

std::vector<std::uint64_t> some_cells() {
    std::vector<std::uint64_t> c;
    for (std::uint32_t k = 0; k < kBox[2]; k += 3)
        for (std::uint32_t j = 0; j < kBox[1]; j += 2) c.push_back(cell(1 + (j + k) % 10, j, k));
    return c;
}

sm::RawState run_chunks(bool on) {
    Rig r(true);
    r.drv.setup();
    std::size_t pu = 0, prho = 0;
    if (on) {
        sm::ProbeSeries a;
        a.field = "u";
        a.cells = some_cells();
        a.start = 2;
        a.every = 2;
        a.flush = 3;
        sm::ProbeSeries b = a;
        b.field = "rho";
        b.start = 1;
        b.every = 3;
        pu = r.drv.add_probe_series(a);
        prho = r.drv.add_probe_series(b);
    }
    for (int chunk = 0; chunk < 3; ++chunk) {
        r.drv.run(10);
        if (on) {
            (void)r.drv.reduce("u", whole(), kAllKinds, sm::ExactScale{1.0, std::nullopt});
            (void)r.drv.reduce("rho", sm::Box{{1, 1, 1}, {11, 9, 7}}, r.bit("fluid"), sm::ExactScale{2.0, std::nullopt});
            (void)r.drv.reduce("force_static", whole(), kAllKinds, sm::ExactScale{1e-5, std::nullopt});
        }
    }
    if (on) {
        CHECK(!r.drv.take_probe_series(pu).empty());
        CHECK(!r.drv.take_probe_series(prho).empty());
    }
    return r.drv.raw_state();
}

}

TEST_CASE("populations after a run with probes and reductions equal those of a run without them, bit for bit") {
    const sm::RawState with = run_chunks(true);
    const sm::RawState without = run_chunks(false);
    CHECK(with.step == 30);
    CHECK(without.step == 30);

    for (const char* name : {"f", "celltype"}) {
        INFO("field " << name);
        const std::vector<std::byte>* a = find_field(with, name);
        const std::vector<std::byte>* b = find_field(without, name);
        REQUIRE(a != nullptr);
        REQUIRE(b != nullptr);
        CHECK(a->size() == b->size());
        CHECK(*a == *b);
    }
    CHECK(with.parity == without.parity);

    Rig r(true);
    r.drv.setup();
    r.drv.run(31);
    const sm::RawState longer = r.drv.raw_state();
    const std::vector<std::byte>* f31 = find_field(longer, "f");
    const std::vector<std::byte>* f30 = find_field(without, "f");
    REQUIRE(f31 != nullptr);
    REQUIRE(f30 != nullptr);
    CHECK(*f31 != *f30);
}

TEST_CASE("a reduction between two chunks does not change the populations either (reduce alone, no probes)") {
    Rig a(true), b(true);
    a.drv.setup();
    b.drv.setup();
    a.drv.run(7);
    (void)a.drv.reduce("u", whole(), kAllKinds, sm::ExactScale{1.0, std::nullopt});
    (void)a.drv.reduce("rho", whole(), kAllKinds, sm::ExactScale{2.0, std::nullopt});
    a.drv.run(8);
    b.drv.run(7);
    b.drv.run(8);
    const sm::RawState sa = a.drv.raw_state(), sb = b.drv.raw_state();
    const std::vector<std::byte>* fa = find_field(sa, "f");
    const std::vector<std::byte>* fb = find_field(sb, "f");
    REQUIRE(fa != nullptr);
    REQUIRE(fb != nullptr);
    CHECK(*fa == *fb);
}
