#include <doctest/doctest.h>

#include <array>
#include <cstdint>
#include <functional>
#include <string>
#include <vector>

#include "base/error.hpp"
#include "restart/restart_rig.hpp"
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

}

TEST_CASE("restore refuses a state of another model: unknown field, wrong size, wrong field count, parity 2; the driver is unchanged") {
    Case c;
    c.row = Row{lat_spec("d2q9"), Coll::srt, md::Elem::f32, md::WallMode::one_step};
    const HostState hs = make_state(c.row.lat);
    const std::unique_ptr<Side> a = make_side(c);
    a->load(hs);
    a->drv->setup();
    a->drv->run(3, "lean");
    const sm::RawState good = a->drv->raw_state();
    REQUIRE(good.fields.size() >= 2);
    REQUIRE(!good.parity.empty());
    const turbolbm::ErrorKind invalid = turbolbm::ErrorKind::InvalidArgument;

    {
        sm::RawState s = good;
        s.fields.back().first = "no_such_field";
        CHECK((kind_of([&] { a->drv->restore(s); }) == invalid));
    }
    {
        sm::RawState s = good;
        s.fields.front().first = good.fields.back().first;
        CHECK((kind_of([&] { a->drv->restore(s); }) == invalid));
    }
    {
        sm::RawState s = good;
        s.fields.back().second.pop_back();
        CHECK((kind_of([&] { a->drv->restore(s); }) == invalid));
    }
    {
        sm::RawState s = good;
        s.fields.back().second.push_back(std::byte{0});
        CHECK((kind_of([&] { a->drv->restore(s); }) == invalid));
    }
    {
        sm::RawState s = good;
        s.fields.pop_back();
        CHECK((kind_of([&] { a->drv->restore(s); }) == invalid));
    }
    {
        sm::RawState s = good;
        s.parity.front().second = 2;
        CHECK((kind_of([&] { a->drv->restore(s); }) == invalid));
    }
    {
        sm::RawState s = good;
        s.parity.clear();
        CHECK((kind_of([&] { a->drv->restore(s); }) == invalid));
    }
    CHECK(raw_state_diff(good, a->drv->raw_state()) == 0);

    const std::size_t want = static_cast<std::size_t>(hs.L->q) * static_cast<std::size_t>(hs.n_cells);
    CHECK((kind_of([&] { a->drv->write_incoming("f", std::vector<float>(want - 1, 1.0f)); }) == invalid));
    CHECK((kind_of([&] { a->drv->write_incoming("f", std::vector<float>(want + 1, 1.0f)); }) == invalid));
    CHECK((kind_of([&] { a->drv->write_incoming("f", std::vector<float>()); }) == invalid));
    CHECK(raw_state_diff(good, a->drv->raw_state()) == 0);
}

TEST_CASE("restore and write_incoming inside a consumer callback are refused") {
    turbolbm::model::ModuleRegistry reg;
    reg.load_tree(turbolbm_m08::modules_root());
    const Row row{lat_spec("d3q19"), Coll::srt, md::Elem::f32, md::WallMode::one_step};
    turbolbm_m12b::Rig rig(reg, config_of(row, "streaming.inplace"), turbolbm_m12b::Sched::computed, false);
    rig.drv.setup();
    rig.drv.run(2, "lean");
    const sm::RawState s = rig.drv.raw_state();
    const std::size_t want = static_cast<std::size_t>(turbolbm::lattice(row.lat.name).q) * static_cast<std::size_t>(row.lat.box[0]) * row.lat.box[1] * row.lat.box[2];

    std::vector<turbolbm::ErrorKind> restore_kinds, write_kinds;
    sm::Consumer cons;
    cons.name = "refuser";
    cons.fields = {"rho"};
    cons.start = 0;
    cons.every = 1;
    cons.on_sample = [&](sm::Driver& d, std::uint64_t) {
        restore_kinds.push_back(kind_of([&] { d.restore(s); }));
        write_kinds.push_back(kind_of([&] { d.write_incoming("f", std::vector<float>(want, 1.0f)); }));
    };
    rig.drv.add_consumer(cons);
    rig.drv.run(3);
    REQUIRE(!restore_kinds.empty());
    for (const turbolbm::ErrorKind k : restore_kinds) CHECK((k == turbolbm::ErrorKind::InvalidArgument));
    for (const turbolbm::ErrorKind k : write_kinds) CHECK((k == turbolbm::ErrorKind::InvalidArgument));
    CHECK(rig.drv.step() == 5);
}

TEST_CASE("a model with a checkpointed sparse field: raw_state carries its payload, restore refuses a payload of the wrong size") {
    turbolbm_m17a_l1::SparseRig rig("d3q19", {8, 6, 4}, false);
    const std::array<std::uint32_t, 3> n = rig.owned();
    const std::vector<turbolbm_m17a_l1::Geo> geos = turbolbm_m17a_l1::geometries(rig.lattice(), n);
    const turbolbm_m17a_l1::Geo& geo = geos.back();
    REQUIRE(geo.name == "random");
    const std::size_t entries = turbolbm_m17a_l1::member_list(rig.lattice(), n, geo).size();
    REQUIRE(entries > 0);
    rig.load(geo, turbolbm_m17a_l1::random_initial(rig.cells(), rig.dim(), 20261118));
    rig.driver().setup();
    const sm::RawState s = rig.driver().raw_state();
    const std::vector<std::byte>* payload = field_of(s, "probe");
    REQUIRE(payload != nullptr);
    CHECK(payload->size() == 3u * entries * sizeof(float));
    for (const int delta : {-1, +1}) {
        sm::RawState bad = s;
        std::vector<std::byte>* p = field_of(bad, "probe");
        if (delta < 0) p->pop_back();
        else p->push_back(std::byte{0});
        CHECK((kind_of([&] { rig.driver().restore(bad); }) == turbolbm::ErrorKind::InvalidArgument));
    }
    CHECK_NOTHROW(rig.driver().restore(s));
    CHECK(raw_state_diff(s, rig.driver().raw_state()) == 0);
}
