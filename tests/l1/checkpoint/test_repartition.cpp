#include <doctest/doctest.h>

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <memory>
#include <optional>
#include <string_view>
#include <span>
#include <string>
#include <vector>

#include "../../l2/blocks/blocks_rig.hpp"
#include "ckpt_rig.hpp"
#include "sim/io/checkpoint/partition.hpp"

namespace {

using namespace turbolbm_m26;
namespace ck = turbolbm::sim::ckpt;

using Cuts = std::array<std::vector<std::uint32_t>, 3>;

constexpr std::uint64_t kN = 7;
constexpr std::array<bool, 3> kPeriodic{true, true, true}, kLined{false, false, false};
constexpr md::WallMode kModes[2] = {md::WallMode::one_step, md::WallMode::implicit};

const Cuts kNone{};
const Cuts kX{std::vector<std::uint32_t>{14}, {}, {}};
const Cuts kYZ{std::vector<std::uint32_t>{}, std::vector<std::uint32_t>{9}, std::vector<std::uint32_t>{5}};
const Cuts kXY{std::vector<std::uint32_t>{14}, std::vector<std::uint32_t>{9}, {}};
const Cuts kAll{std::vector<std::uint32_t>{14}, std::vector<std::uint32_t>{9}, std::vector<std::uint32_t>{5}};

Case generation_case(md::WallMode mode, const std::array<bool, 3>& faces) {
    Case c;
    c.lattice = "d3q19";
    c.global = {24, 16, 12};
    c.cuts = kAll;
    c.mode = mode;
    c.periodic = faces;
    c.coll = m13::Coll::trt;
    c.seed = 211;
    c.moving = true;
    c.pressure = mode == md::WallMode::one_step;
    c.pin_cut = true;
    c.moving_pct = 30;
    c.pressure_pct = 40;
    return c;
}

Case with_cuts(Case c, const Cuts& cuts) {
    c.cuts = cuts;
    return c;
}

std::unique_ptr<sm::BlockGroup> build_group(const Case& c) {
    std::vector<be::Device*> devs{&be::test_device()};
    sm::BlockGroupConfig bc;
    bc.model = model_config(c);
    bc.partition = c.partition(1, {});
    return std::make_unique<sm::BlockGroup>(std::span<be::Device* const>(devs.data(), devs.size()), m13::modules(), bc);
}

std::vector<std::uint8_t> union_skip(const Case& a, const Case& b) {
    std::size_t ca = 0, cb = 0;
    std::vector<std::uint8_t> ma = excluded_slots(a, ca), mb = excluded_slots(b, cb);
    if (ma.empty()) return mb;
    if (mb.empty()) return ma;
    REQUIRE(ma.size() == mb.size());
    for (std::size_t i = 0; i < ma.size(); ++i) ma[i] = (ma[i] != 0 || mb[i] != 0) ? 1 : 0;
    return ma;
}

void zero_ghost_populations(std::vector<sm::RawState>& states, const dm::Partition& part, std::size_t eb) {
    REQUIRE(states.size() == part.blocks().size());
    std::size_t zeroed = 0;
    for (std::size_t b = 0; b < states.size(); ++b) {
        const dm::Block& bl = part.blocks()[b];
        const std::uint64_t np = bl.cells_padded();
        for (auto& f : states[b].fields) {
            if (f.first != "f") continue;
            REQUIRE(np * eb > 0);
            REQUIRE(f.second.size() % (np * eb) == 0);
            const std::size_t slots = f.second.size() / (np * eb);
            for (std::uint64_t n = 0; n < np; ++n) {
                if (part.is_owned(static_cast<std::uint32_t>(b), n)) continue;
                for (std::size_t k = 0; k < slots; ++k) std::memset(&f.second[(k * np + n) * eb], 0, eb);
                ++zeroed;
            }
        }
    }
    REQUIRE(zeroed > 0);
}

enum class Route { repartition, raw_states };

struct Result {
    Diffs views;
    std::size_t fields = 0;
    std::size_t files = 0;
    std::size_t force_diff = 0;
    std::uint64_t links = 0;
    bool ran = false;
};

Result run_transition(const Case& gen, const State& s, const Cuts& src_cuts, const Cuts& dst_cuts, const std::string& tag, Route route = Route::repartition, bool zero_ghosts = false) {
    const Case csrc = with_cuts(gen, src_cuts), cdst = with_cuts(gen, dst_cuts);
    const md::ModelConfig cfg = model_config(gen);
    Result r;

    Ref ref(be::test_device(), cfg);
    std::unique_ptr<sm::BlockGroup> src = build_group(csrc);
    const auto fill = [&](auto& dest) {
        dest.write_field("celltype", words_of(ref.built.registry, s.kind));
        dest.write_field("rho", turbolbm_m09b::bytes_of(s.rho));
        dest.write_field("u", turbolbm_m09b::bytes_of(s.u));
    };
    fill(ref.drv);
    fill(*src);
    if (gen.bodies) {
        std::vector<std::byte> payload(s.body_ids.size() * sizeof(std::uint32_t));
        std::memcpy(payload.data(), s.body_ids.data(), payload.size());
        ref.drv.set_sparse_list("body_id", s.body_cells, payload);
        src->set_sparse_list("body_id", s.body_cells, payload);
    }
    ref.drv.setup();
    src->setup();
    ref.drv.run(kN, "lean");
    src->run(kN, "lean");
    REQUIRE(src->step() == kN);

    const std::vector<sm::RawState> states = src->raw_states();
    REQUIRE(states.size() == src->size());
    std::unique_ptr<sm::BlockGroup> dst = build_group(cdst);
    std::vector<sm::RawState> restored;
    if (route == Route::repartition) {
        ck::Meta meta;
        meta.code_version = "turbolbm-test 0.0.1";
        meta.step = kN;
        meta.config = cfg;
        meta.shape = gen.global;
        for (const dm::Block& b : src->partition().blocks()) {
            ck::BlockPlace p;
            p.index = b.index;
            p.owned = b.owned;
            p.offset = b.origin;
            p.split = b.split;
            p.halo = (b.split[0] || b.split[1] || b.split[2]) ? b.halo : 0;
            meta.partition.push_back(p);
        }
        meta.celltype_table = ck::celltype_to_toml(src->model(0).registry.celltypes);
        const std::filesystem::path root = turbolbm_m37a::fresh_dir("m37b_" + tag);
        const std::filesystem::path dir = ck::write(root, meta, states, src->model(0).registry.fields, 1);
        const ck::Loaded loaded = ck::read(dir);
        for (const auto& e : std::filesystem::directory_iterator(dir))
            if (e.path().extension() == ".h5") ++r.files;
        std::vector<const md::FieldRegistry*> regs;
        for (std::size_t b = 0; b < dst->size(); ++b) regs.push_back(&dst->model(b).registry.fields);
        restored = ck::repartition(loaded, dst->partition(), std::span<const md::FieldRegistry* const>(regs.data(), regs.size()), &m13::modules());
        if (zero_ghosts) zero_ghost_populations(restored, dst->partition(), m13::storage_bytes(gen.storage));
    } else {
        restored = states;
        r.files = states.size();
    }
    REQUIRE(restored.size() == dst->size());
    for (const sm::RawState& st : restored) REQUIRE(st.step == kN);
    dst->restore(restored);
    REQUIRE(dst->step() == kN);

    dst->run(kN, "lean");
    ref.drv.run(kN, "lean");
    REQUIRE(dst->step() == 2 * kN);

    const std::vector<std::uint8_t> skip = union_skip(csrc, cdst);
    r.views.in = m24::count_diff(ref.drv.incoming("f"), dst->incoming("f"));
    r.views.out = m24::count_diff(ref.drv.outgoing("f"), dst->outgoing("f"));
    const sm::RawState rs = ref.drv.raw_state();
    std::vector<std::byte> expected;
    for (const auto& f : rs.fields)
        if (f.first == "f") expected = f.second;
    REQUIRE_FALSE(expected.empty());
    r.views.raw = raw_diff(expected, dst->raw_owned("f"), m13::storage_bytes(gen.storage), skip);

    if (gen.bodies) {
        const std::vector<sm::ForceBody> ids{sm::ForceBody{1, 0, std::nullopt}};
        const std::vector<sm::ForceResult> a = ref.drv.forces("f", ids);
        std::vector<sm::ForceResult> b;
        try {
            b = dst->forces("f", ids);
        } catch (const turbolbm::Error& e) {
            FAIL("the restored group refuses the force of body 1: " << e.what());
        }
        REQUIRE(a.size() == 1);
        REQUIRE(b.size() == 1);
        r.links = a[0].links;
        r.force_diff = (a[0].links != b[0].links ? 1u : 0u) + (a[0].raw != b[0].raw ? 1u : 0u) + (a[0].force != b[0].force ? 1u : 0u) + (a[0].torque != b[0].torque ? 1u : 0u) + (a[0].R != b[0].R ? 1u : 0u);
    }
    ref.drv.run(1, "writing");
    dst->run(1, "writing");
    r.fields = m24::count_diff(ref.drv.read_field("rho"), dst->read_field("rho")) + m24::count_diff(ref.drv.read_field("u"), dst->read_field("u")) + m24::count_diff(ref.drv.read_field("celltype"), dst->read_field("celltype"));
    r.ran = true;
    return r;
}

void check_non_vacuous(const Case& gen, const State& s) {
    std::size_t count[4] = {0, 0, 0, 0};
    for (const std::uint8_t k : s.kind) ++count[k];
    REQUIRE(count[0] > 0);
    REQUIRE(count[1] > 0);
    REQUIRE(count[2] > 0);
    if (gen.pressure) REQUIRE(count[3] > 0);
    for (const Cuts* cuts : {&kX, &kYZ, &kXY}) {
        const Case c = with_cuts(gen, *cuts);
        const std::unique_ptr<sm::BlockGroup> g = build_group(c);
        REQUIRE(cut_links_wall_like(c, s, g->partition()) > 0);
    }
}

struct Transition {
    const char* name;
    const Cuts* from;
    const Cuts* to;
};
const Transition kTransitions[3] = {{"1 -> 2 unequal along x", &kNone, &kX}, {"2 along x -> 1", &kX, &kNone}, {"2 along x -> 2 x 2 along y and z", &kX, &kYZ}};

}

TEST_CASE("different partition") {
    for (const md::WallMode mode : kModes)
        for (const std::array<bool, 3> faces : {kPeriodic, kLined}) {
            const Case gen = generation_case(mode, faces);
            const State s = make_state(gen);
            check_non_vacuous(gen, s);
            for (const Transition& t : kTransitions) {
                const std::string tag = std::string(mode == md::WallMode::one_step ? "one_step_" : "implicit_") + (faces[0] ? "periodic_" : "lined_") + std::to_string(&t - kTransitions);
                INFO(t.name << ", " << (mode == md::WallMode::one_step ? "one_step" : "implicit") << ", faces " << (faces[0] ? "periodic" : "lined"));
                const Result r = run_transition(gen, s, *t.from, *t.to, tag);
                REQUIRE(r.ran);
                CHECK_MESSAGE(r.views.in == 0, r.views.in << " differing values in the incoming view");
                CHECK_MESSAGE(r.views.out == 0, r.views.out << " differing values in the outgoing view");
                CHECK_MESSAGE(r.views.raw == 0, r.views.raw << " differing raw slots");
                CHECK_MESSAGE(r.fields == 0, r.fields << " differing bytes in rho, u, celltype");
                CHECK(r.files == (t.from == &kNone ? 1u : 2u));
            }
        }
}

TEST_CASE("same partition on blocks") {
    for (const md::WallMode mode : kModes)
        for (const std::array<bool, 3> faces : {kPeriodic, kLined}) {
            const Case gen = generation_case(mode, faces);
            const State s = make_state(gen);
            check_non_vacuous(gen, s);
            for (const Route route : {Route::raw_states, Route::repartition}) {
                const std::string tag = std::string("same_") + (mode == md::WallMode::one_step ? "one_step_" : "implicit_") + (faces[0] ? "periodic_" : "lined_") + (route == Route::raw_states ? "raw" : "rep");
                INFO(tag);
                const Result r = run_transition(gen, s, kXY, kXY, tag, route);
                REQUIRE(r.ran);
                CHECK_MESSAGE(r.views.in == 0, r.views.in << " differing values in the incoming view");
                CHECK_MESSAGE(r.views.out == 0, r.views.out << " differing values in the outgoing view");
                CHECK_MESSAGE(r.views.raw == 0, r.views.raw << " differing raw slots");
                CHECK_MESSAGE(r.fields == 0, r.fields << " differing bytes in rho, u, celltype");
                CHECK(r.files == 4u);
            }
        }
}

TEST_CASE("different partition, negative control: ghost population slots left zero") {
    for (const md::WallMode mode : kModes) {
        const Case gen = generation_case(mode, kPeriodic);
        const State s = make_state(gen);
        for (const Transition* t : {&kTransitions[0], &kTransitions[2]}) {
            INFO(t->name << ", " << (mode == md::WallMode::one_step ? "one_step" : "implicit"));
            const Result r = run_transition(gen, s, *t->from, *t->to, std::string("control_") + (mode == md::WallMode::one_step ? "one_step_" : "implicit_") + std::to_string(t - kTransitions), Route::repartition, true);
            REQUIRE(r.ran);
            const std::size_t total = r.views.in + r.views.out + r.views.raw + r.fields;
            CHECK_MESSAGE(total > 0, "a restart with zero ghost population slots equals the single block: the ghost fill is not exercised");
        }
    }
}

namespace {

Case body_case() {
    Case c = generation_case(md::WallMode::one_step, kPeriodic);
    c.pressure = false;
    c.moving = false;
    c.pin_cut = false;
    c.bodies = true;
    c.body_lo = {11, 5, 4};
    c.body_hi = {17, 11, 9};
    return c;
}

ck::Loaded stored_of(const Case& gen, const State& s, const Cuts& src_cuts, const std::string& tag) {
    const Case csrc = with_cuts(gen, src_cuts);
    std::unique_ptr<sm::BlockGroup> src = build_group(csrc);
    src->write_field("celltype", words_of(src->model(0).registry, s.kind));
    src->write_field("rho", turbolbm_m09b::bytes_of(s.rho));
    src->write_field("u", turbolbm_m09b::bytes_of(s.u));
    if (gen.bodies) {
        std::vector<std::byte> payload(s.body_ids.size() * sizeof(std::uint32_t));
        std::memcpy(payload.data(), s.body_ids.data(), payload.size());
        src->set_sparse_list("body_id", s.body_cells, payload);
    }
    src->setup();
    src->run(kN, "lean");
    ck::Meta meta;
    meta.code_version = "turbolbm-test 0.0.1";
    meta.step = kN;
    meta.config = model_config(gen);
    meta.shape = gen.global;
    for (const dm::Block& b : src->partition().blocks()) {
        ck::BlockPlace p;
        p.index = b.index;
        p.owned = b.owned;
        p.offset = b.origin;
        p.split = b.split;
        p.halo = (b.split[0] || b.split[1] || b.split[2]) ? b.halo : 0;
        meta.partition.push_back(p);
    }
    meta.celltype_table = ck::celltype_to_toml(src->model(0).registry.celltypes);
    const std::vector<sm::RawState> states = src->raw_states();
    return ck::read(ck::write(turbolbm_m37a::fresh_dir("m37b_" + tag), meta, states, src->model(0).registry.fields, 1));
}

struct Attempt {
    bool thrown = false;
    bool invalid_argument = false;
    std::string message;
    std::size_t states = 0;
};
Attempt attempt(const Case& gen, const ck::Loaded& loaded, const Cuts& dst_cuts) {
    std::unique_ptr<sm::BlockGroup> dst = build_group(with_cuts(gen, dst_cuts));
    std::vector<const md::FieldRegistry*> regs;
    for (std::size_t b = 0; b < dst->size(); ++b) regs.push_back(&dst->model(b).registry.fields);
    Attempt a;
    try {
        a.states = ck::repartition(loaded, dst->partition(), std::span<const md::FieldRegistry* const>(regs.data(), regs.size()), &m13::modules()).size();
    } catch (const turbolbm::Error& e) {
        a.thrown = true;
        a.invalid_argument = e.kind() == turbolbm::ErrorKind::InvalidArgument;
        a.message = e.what();
    }
    return a;
}

std::pair<std::string, std::vector<std::byte>>* find_field(sm::RawState& st, std::string_view name) {
    for (auto& f : st.fields)
        if (f.first == name) return &f;
    return nullptr;
}

}

TEST_CASE("repartition refuses a stored sparse payload or user list of the wrong size") {
    {
        const Case gen = generation_case(md::WallMode::one_step, kPeriodic);
        const State s = make_state(gen);
        const ck::Loaded good = stored_of(gen, s, kX, "guard_sparse");
        const Attempt control = attempt(gen, good, kYZ);
        CHECK_MESSAGE(!control.thrown, "the untouched checkpoint was refused: " << control.message);
        CHECK(control.states == 4);
        std::size_t best = 0, size = 0;
        for (std::size_t b = 0; b < good.states.size(); ++b) {
            sm::RawState st = good.states[b];
            const auto* f = find_field(st, "outlet_u_prev");
            REQUIRE(f != nullptr);
            if (f->second.size() > size) {
                size = f->second.size();
                best = b;
            }
        }
        REQUIRE(size >= 3 * sizeof(float));
        for (const int delta : {-4, 4}) {
            ck::Loaded bad = good;
            auto* f = find_field(bad.states[best], "outlet_u_prev");
            f->second.resize(static_cast<std::size_t>(static_cast<std::int64_t>(f->second.size()) + delta));
            const Attempt a = attempt(gen, bad, kYZ);
            INFO("payload of outlet_u_prev " << (delta < 0 ? "one element short" : "one element too long"));
            CHECK_MESSAGE(a.thrown, "a payload of the wrong size was accepted");
            CHECK(a.invalid_argument);
            CHECK_MESSAGE(a.message.find("IO-20") != std::string::npos, a.message);
            CHECK(a.states == 0);
        }
    }
    {
        const Case gen = body_case();
        const State s = make_state(gen);
        const ck::Loaded good = stored_of(gen, s, kX, "guard_user");
        const Attempt control = attempt(gen, good, kYZ);
        CHECK_MESSAGE(!control.thrown, "the untouched checkpoint was refused: " << control.message);
        std::size_t blk = good.states.size();
        for (std::size_t b = 0; b < good.states.size(); ++b)
            for (const sm::UserListState& l : good.states[b].user_lists)
                if (l.field == "body_id" && !l.cells.empty() && blk == good.states.size()) blk = b;
        REQUIRE(blk < good.states.size());
        {
            ck::Loaded bad = good;
            for (sm::UserListState& l : bad.states[blk].user_lists)
                if (l.field == "body_id") l.cells.pop_back();
            const Attempt a = attempt(gen, bad, kYZ);
            INFO("one cell of the body_id list removed, payload unchanged");
            CHECK_MESSAGE(a.thrown, "a user list whose cell count does not match its payload was accepted");
            CHECK(a.invalid_argument);
            CHECK_MESSAGE(a.message.find("IO-20") != std::string::npos, a.message);
        }
        {
            ck::Loaded bad = good;
            auto* f = find_field(bad.states[blk], "body_id");
            REQUIRE(f != nullptr);
            REQUIRE(f->second.size() >= sizeof(std::uint32_t));
            f->second.resize(f->second.size() - sizeof(std::uint32_t));
            const Attempt a = attempt(gen, bad, kYZ);
            INFO("one element cut from the body_id payload, cells unchanged");
            CHECK_MESSAGE(a.thrown, "a user list whose payload does not match its cells was accepted");
            CHECK(a.invalid_argument);
            CHECK_MESSAGE(a.message.find("IO-20") != std::string::npos, a.message);
        }
    }
}

TEST_CASE("different partition, a body selected by an id list across the cut") {
    const Case gen = body_case();
    const State s = make_state(gen);
    REQUIRE(!s.body_cells.empty());
    for (const Transition& t : kTransitions) {
        INFO(t.name);
        const Result r = run_transition(gen, s, *t.from, *t.to, "body_" + std::to_string(&t - kTransitions));
        REQUIRE(r.ran);
        CHECK_MESSAGE(r.links > 0, "the body has no links: the force is vacuous");
        CHECK_MESSAGE(r.force_diff == 0, r.force_diff << " differing entries of the force of body 1");
        CHECK(r.views.in == 0);
        CHECK(r.views.out == 0);
        CHECK(r.views.raw == 0);
        CHECK(r.fields == 0);
    }
}

namespace {

struct Row {
    const char* name;
    const char* lattice;
    std::array<std::uint32_t, 3> global;
    Cuts walls;
    Cuts from, to;
};

const Row kRows[5] = {
    {"D3Q19 2 x 2 -> 3 x 1 x 2 with a 1-cell x block and a 1-cell z block", "d3q19", {24, 16, 12}, {std::vector<std::uint32_t>{1, 14}, std::vector<std::uint32_t>{9}, std::vector<std::uint32_t>{11}}, kXY,
     {std::vector<std::uint32_t>{1, 14}, {}, std::vector<std::uint32_t>{11}}},
    {"D3Q19 3 x 1 x 2 with 1-cell blocks -> 2 x 2", "d3q19", {24, 16, 12}, {std::vector<std::uint32_t>{1, 14}, std::vector<std::uint32_t>{9}, std::vector<std::uint32_t>{11}},
     {std::vector<std::uint32_t>{1, 14}, {}, std::vector<std::uint32_t>{11}}, kXY},
    {"D3Q19 2 x 2 x 2 -> 3 x 1 x 2 unequal (6 + 8 + 10 by 5 + 7)", "d3q19", {24, 16, 12}, {std::vector<std::uint32_t>{6, 14}, std::vector<std::uint32_t>{9}, std::vector<std::uint32_t>{5}}, kAll,
     {std::vector<std::uint32_t>{6, 14}, {}, std::vector<std::uint32_t>{5}}},
    {"D2Q9 1 block -> 2 x 2", "d2q9", {24, 16, 1}, {std::vector<std::uint32_t>{14}, std::vector<std::uint32_t>{9, 15}, {}}, kNone, {std::vector<std::uint32_t>{14}, std::vector<std::uint32_t>{9}, {}}},
    {"D2Q9 2 x 2 -> 2 blocks along y with a 1-cell block (15 + 1)", "d2q9", {24, 16, 1}, {std::vector<std::uint32_t>{14}, std::vector<std::uint32_t>{9, 15}, {}}, {std::vector<std::uint32_t>{14}, std::vector<std::uint32_t>{9}, {}},
     {std::vector<std::uint32_t>{}, std::vector<std::uint32_t>{15}, {}}},
};

}

TEST_CASE("different partition, thin blocks and 2D") {
    for (const md::WallMode mode : kModes)
        for (const Row& row : kRows) {
            Case gen = generation_case(mode, kPeriodic);
            gen.lattice = row.lattice;
            gen.global = row.global;
            gen.cuts = row.walls;
            const State s = make_state(gen);
            std::size_t walls = 0;
            for (const std::uint8_t k : s.kind) walls += k != 0 ? 1 : 0;
            REQUIRE(walls > 0);
            const std::string tag = std::string("rows_") + (mode == md::WallMode::one_step ? "one_step_" : "implicit_") + std::to_string(&row - kRows);
            INFO(row.name << ", " << (mode == md::WallMode::one_step ? "one_step" : "implicit"));
            const Result r = run_transition(gen, s, row.from, row.to, tag);
            REQUIRE(r.ran);
            CHECK_MESSAGE(r.views.in == 0, r.views.in << " differing values in the incoming view");
            CHECK_MESSAGE(r.views.out == 0, r.views.out << " differing values in the outgoing view");
            CHECK_MESSAGE(r.views.raw == 0, r.views.raw << " differing raw slots");
            CHECK_MESSAGE(r.fields == 0, r.fields << " differing bytes in rho, u, celltype");
        }
}
