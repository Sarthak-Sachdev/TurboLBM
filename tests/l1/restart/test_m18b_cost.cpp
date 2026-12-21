#include <doctest/doctest.h>

#include <cstdint>
#include <functional>
#include <string>
#include <vector>

#include "base/error.hpp"
#include "restart/geometry_rig.hpp"
#include "sim_core/m12b_rig.hpp"
#include "sparse/m17a_rig.hpp"

using namespace turbolbm_m18;

namespace {

turbolbm::ErrorKind kind_of(const std::function<void()>& f) {
    try {
        f();
    } catch (const turbolbm::Error& e) {
        return e.kind();
    } catch (...) {
        FAIL_CHECK("threw something other than turbolbm::Error");
        return turbolbm::ErrorKind::Internal;
    }
    FAIL_CHECK("expected a turbolbm::Error, none thrown");
    return turbolbm::ErrorKind::Internal;
}

struct Delta {
    std::uint64_t to_device = 0, to_host = 0, copies = 0;
};

Delta measured_change(Side& s, const HostState& h1, const std::vector<std::uint64_t>& cells) {
    const std::vector<float> values = weight_values(*h1.L, cells.size());
    const be::TransferStats before = be::test_device().transfer_stats();
    change(s, h1, cells, values);
    const be::TransferStats after = be::test_device().transfer_stats();
    return Delta{after.to_device_bytes - before.to_device_bytes, after.to_host_bytes - before.to_host_bytes, after.copies_bytes - before.copies_bytes};
}

}

TEST_CASE("geometry change cost: exact transfer amounts of change_cells, nothing added by a run, identical words move nothing") {
    Case c;
    c.row = Row{lat_spec("d3q19"), Coll::srt, md::Elem::f32, md::WallMode::one_step};
    const HostState h0 = make_state(c.row.lat);
    const std::unique_ptr<Side> side = make_side(c);
    side->load(h0);
    side->drv->setup();
    side->drv->run(3, "lean");
    side->drv->finish();

    const std::uint64_t q = static_cast<std::uint64_t>(h0.L->q);
    const std::uint64_t N = h0.n_cells;
    const std::uint64_t types = N * celltype_width(*side);
    const auto list_bytes = [&](std::uint64_t e) { return e * (4u + 4u * q); };

    const HostState h1 = with_kinds(h0, flips_and_isolated(h0, 20261121));
    const std::vector<std::uint64_t> c1 = newly_updated(h0, h1);
    REQUIRE(c1.size() > 1);
    {
        const Delta d = measured_change(*side, h1, c1);
        INFO("E = " << c1.size());
        CHECK(d.to_host == types);
        CHECK(d.to_device == types + list_bytes(c1.size()));
        CHECK(d.copies == types);
    }
    {
        const be::TransferStats before = be::test_device().transfer_stats();
        side->drv->run(5, "lean");
        side->drv->finish();
        const be::TransferStats after = be::test_device().transfer_stats();
        CHECK(after.to_device_bytes == before.to_device_bytes);
        CHECK(after.to_host_bytes == before.to_host_bytes);
        CHECK(after.copies_bytes == before.copies_bytes);
    }
    const HostState h2 = with_kinds(h1, only_to_wall(h1, 6));
    REQUIRE(newly_updated(h1, h2).empty());
    {
        const Delta d = measured_change(*side, h2, {});
        CHECK(d.to_host == types);
        CHECK(d.to_device == types);
        CHECK(d.copies == types);
    }
    const HostState h3 = with_kinds(h2, flips_and_isolated(h2, 20261122));
    const std::vector<std::uint64_t> c3 = newly_updated(h2, h3);
    REQUIRE(!c3.empty());
    {
        const Delta d = measured_change(*side, h3, c3);
        INFO("E = " << c3.size());
        CHECK(d.to_host == types);
        CHECK(d.to_device == types + list_bytes(c3.size()));
        CHECK(d.copies == types);
    }
    {
        side->drv->finish();
        const std::vector<std::byte> f_before = side->drv->read_field("f");
        const std::vector<std::byte> words = side->drv->read_field("celltype");
        const std::uint64_t step = side->drv->step();
        const be::TransferStats before = be::test_device().transfer_stats();
        side->drv->change_cells(words, {});
        const be::TransferStats after = be::test_device().transfer_stats();
        CHECK(after.to_host_bytes - before.to_host_bytes == types);
        CHECK(after.to_device_bytes == before.to_device_bytes);
        CHECK(after.copies_bytes == before.copies_bytes);
        CHECK(side->drv->step() == step);
        CHECK(differing(side->drv->read_field("f"), f_before) == 0);
        CHECK(differing(side->drv->read_field("celltype"), words) == 0);
    }
}

TEST_CASE("change_cells refusals: size, missing, extra and repeated entries, unknown set, wrong value count; a refused call changes nothing") {
    Case c;
    c.row = Row{lat_spec("d3q19"), Coll::srt, md::Elem::f32, md::WallMode::one_step};
    const HostState h0 = make_state(c.row.lat);
    const std::unique_ptr<Side> side = make_side(c);
    side->load(h0);
    side->drv->setup();
    side->drv->run(3, "lean");
    const sm::RawState before = side->drv->raw_state();
    const turbolbm::ErrorKind invalid = turbolbm::ErrorKind::InvalidArgument;

    const HostState h1 = with_kinds(h0, flips_and_isolated(h0, 20261121));
    const std::vector<std::uint64_t> cells = newly_updated(h0, h1);
    REQUIRE(cells.size() > 1);
    const std::vector<float> values = weight_values(*h1.L, cells.size());
    const std::vector<std::byte> words = words_of(*side, h1.kind);
    const std::size_t q = static_cast<std::size_t>(h1.L->q);
    const auto good = [&] { return std::vector<sm::Activation>{sm::Activation{"f", cells, values}}; };
    const auto call = [&](std::span<const std::byte> w, const std::vector<sm::Activation>& a) { return kind_of([&] { side->drv->change_cells(w, a); }); };

    {
        CHECK((call(std::span<const std::byte>(words).first(words.size() - 1), good()) == invalid));
        std::vector<std::byte> longer = words;
        longer.push_back(std::byte{0});
        CHECK((call(longer, good()) == invalid));
        CHECK((call(std::span<const std::byte>(), good()) == invalid));
    }
    {
        CHECK((call(words, {}) == invalid));
        std::vector<sm::Activation> a = good();
        a[0].cells.pop_back();
        a[0].values.resize(a[0].cells.size() * q);
        CHECK((call(words, a) == invalid));
    }
    {
        std::uint64_t stays = h1.n_cells, goes = h1.n_cells;
        for (std::uint64_t n = 0; n < h1.n_cells; ++n) {
            if (stays == h1.n_cells && h0.updated(n) && h1.updated(n)) stays = n;
            if (goes == h1.n_cells && h0.updated(n) && !h1.updated(n)) goes = n;
        }
        REQUIRE(stays < h1.n_cells);
        REQUIRE(goes < h1.n_cells);
        for (const std::uint64_t extra : {stays, goes}) {
            std::vector<sm::Activation> a = good();
            a[0].cells.push_back(extra);
            a[0].values.resize(a[0].cells.size() * q, 0.5f);
            CHECK((call(words, a) == invalid));
        }
    }
    {
        std::vector<sm::Activation> a = good();
        a[0].cells.push_back(a[0].cells.front());
        a[0].values.resize(a[0].cells.size() * q, 0.5f);
        CHECK((call(words, a) == invalid));
    }
    {
        std::vector<sm::Activation> a = good();
        a[0].set = "g";
        CHECK((call(words, a) == invalid));
    }
    {
        std::vector<sm::Activation> a = good();
        a[0].values.pop_back();
        CHECK((call(words, a) == invalid));
        a = good();
        a[0].values.push_back(0.0f);
        CHECK((call(words, a) == invalid));
    }
    CHECK(raw_state_diff(before, side->drv->raw_state()) == 0);
    side->drv->change_cells(words, good());
    CHECK(side->drv->step() == 3);
}

TEST_CASE("change_cells is refused inside a consumer callback; a model with a sparse field or a cell-type rule: Configuration") {
    const Row row{lat_spec("d3q19"), Coll::srt, md::Elem::f32, md::WallMode::one_step};
    {
        turbolbm::model::ModuleRegistry reg;
        reg.load_tree(turbolbm_m08::modules_root());
        turbolbm_m12b::Rig rig(reg, config_of(row, "streaming.inplace"), turbolbm_m12b::Sched::computed, false);
        rig.drv.setup();
        const std::vector<std::byte> words = rig.drv.read_field("celltype");
        std::vector<turbolbm::ErrorKind> kinds;
        sm::Consumer cons;
        cons.name = "changer";
        cons.fields = {"rho"};
        cons.start = 0;
        cons.every = 1;
        cons.on_sample = [&](sm::Driver& d, std::uint64_t) { kinds.push_back(kind_of([&] { d.change_cells(words, {}); })); };
        rig.drv.add_consumer(cons);
        rig.drv.run(3);
        REQUIRE(!kinds.empty());
        for (const turbolbm::ErrorKind k : kinds) CHECK((k == turbolbm::ErrorKind::InvalidArgument));
        CHECK(rig.drv.step() == 3);
    }
    {
        turbolbm_m17a_l1::SparseRig rig("d2q9", {8, 6, 1}, false);
        const std::vector<std::byte> words = rig.driver().read_field("celltype");
        CHECK((kind_of([&] { rig.driver().change_cells(words, {}); }) == turbolbm::ErrorKind::Configuration));
    }
    {
        turbolbm_m17a::TempTree tmp("l1_m18b");
        turbolbm::model::ModuleRegistry reg;
        reg.load_tree(turbolbm_m08::modules_root());
        turbolbm_m17a::add_test_modules(reg, tmp, false, false, true);
        sm::BuiltModel built = sm::build_model(be::test_device(), reg, turbolbm_m17a::config("d2q9", {8, 6, 1}, {"test.hostrule"}));
        sm::Driver drv(be::test_device(), built, turbolbm_m12b::computed_schedule(reg, built), sm::DriverOptions{});
        const std::vector<std::byte> words = drv.read_field("celltype");
        CHECK((kind_of([&] { drv.change_cells(words, {}); }) == turbolbm::ErrorKind::Configuration));
    }
}
