#include <doctest/doctest.h>

#include <toml++/toml.hpp>

#include <algorithm>
#include <charconv>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <functional>
#include <memory>
#include <set>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

#include "base/error.hpp"
#include "boundary/pressure_rig.hpp"
#include "checkpoint/ckpt_rig.hpp"

using namespace turbolbm_m37a;
using turbolbm_m13b::Side;
using turbolbm_m19b::ForceSide;
using turbolbm_m19b::Geometry;

namespace {

const char* const kInplace = "streaming.inplace";

md::ModelConfig rich_config() {
    const m13::LatSpec& lat = m13::lat_spec("d3q19");
    const m13::Row row = turbolbm_m17d::pressure_row(lat, true, false, false, md::Elem::f16s, m13::Coll::trt);
    md::ModelConfig cfg = turbolbm_m19b::force_config(row, kInplace);
    cfg.modules.push_back("force.static");
    return cfg;
}

std::vector<float> static_force(std::size_t cells) {
    std::vector<float> f(3 * cells);
    for (std::size_t i = 0; i < f.size(); ++i) f[i] = 2e-6f * static_cast<float>(static_cast<int>((i * 37u) % 17u) - 8) / 8.0f;
    return f;
}

const std::string kFrontEnd =
    "run_step = 13\nnote = \"opaque to the checkpoint\"\ncallable = true\nnext_samples = [25, 50, 75]\nparams = { omega = 1.25, name = \"cavity\" }\nbodies = [ { id = 1, motion = \"none\" }, { id = 2, motion = \"table\" } ]\n";

void expect_same_partition(const std::vector<ck::BlockPlace>& a, const std::vector<ck::BlockPlace>& b) {
    REQUIRE(a.size() == b.size());
    for (std::size_t i = 0; i < a.size(); ++i) {
        CHECK(a[i].index == b[i].index);
        CHECK(a[i].owned == b[i].owned);
        CHECK(a[i].offset == b[i].offset);
        CHECK(a[i].split == b[i].split);
        CHECK(a[i].halo == b[i].halo);
    }
}

struct Program {
    std::string name;
    md::ModelConfig cfg;
    m13::HostState hs;
};

std::vector<Program> programs() {
    std::vector<Program> v;
    {
        const m13::LatSpec& lat = m13::lat_spec("d2q9");
        const m13::Row row{lat, m13::Coll::srt, md::Elem::f32, md::WallMode::one_step};
        v.push_back({"d2q9 srt walls body force", m13::config_of(row, kInplace), m13::make_state(lat, m13::Fractions{0.15, 0.0, 0.0})});
    }
    {
        const m13::LatSpec& lat = m13::lat_spec("d3q19");
        const m13::Row row{lat, m13::Coll::trt, md::Elem::f32, md::WallMode::one_step};
        v.push_back({"d3q19 trt walls body force", m13::config_of(row, kInplace), m13::make_state(lat, m13::Fractions{0.15, 0.0, 0.0})});
    }
    {
        const m13::LatSpec& lat = m13::lat_spec("d3q19");
        const m13::Row row = turbolbm_m17d::pressure_row(lat, true, false, false, md::Elem::f32, m13::Coll::trt);
        m13::HostState hs = m13::make_state(lat, m13::Fractions{0.15, 0.03, 0.05, 0.0, true});
        turbolbm_m17d::pressure_densities(hs);
        v.push_back({"d3q19 trt moving wall pressure outlet", m13::config_of(row, kInplace), std::move(hs)});
    }
    return v;
}

void load_rich(ForceSide& side, const Geometry& g) {
    side.load(g);
    side.drv->write_field("force_static", turbolbm_m09b::bytes_of(static_force(g.cells())));
}

std::vector<std::string>& control_log() {
    static std::vector<std::string> v;
    return v;
}
bool& prepared_seen() {
    static bool seen = false;
    return seen;
}

enum class Outcome { differs, equal, refused, absent };
const char* outcome_name(Outcome o) {
    switch (o) {
        case Outcome::differs: return "differs";
        case Outcome::equal: return "EQUAL";
        case Outcome::refused: return "refused";
        case Outcome::absent: return "absent";
    }
    return "?";
}

template <class S>
void check_val5(const std::string& name, const md::ModelConfig& cfg, const std::function<void(S&)>& load) {
    INFO("program: " << name);
    const fs::path root = fresh_dir("val5_" + std::to_string(std::hash<std::string>{}(name) % 100000));

    S a(cfg);
    load(a);
    a.drv->setup();
    a.drv->run(39, "lean");
    a.drv->run(1, "writing");
    const sm::RawState sa = a.drv->raw_state();
    REQUIRE(sa.step == 40);
    const std::vector<float> inc_a = a.drv->incoming("f");
    REQUIRE(!inc_a.empty());

    S b(cfg);
    load(b);
    b.drv->setup();
    b.drv->run(19, "lean");
    const sm::RawState s19 = b.drv->raw_state();
    const fs::path d19 = write_one(root, *b.built, s19, 2);
    b.drv->run(1, "lean");
    const sm::RawState s20 = b.drv->raw_state();
    REQUIRE(s20.step == 20);
    const fs::path d20 = write_one(root, *b.built, s20, 2);
    CHECK(d19.filename().string() == ckpt_name(19));
    CHECK(d20.filename().string() == ckpt_name(20));
    if (!s19.prepared.empty() || !s20.prepared.empty()) prepared_seen() = true;

    const ck::Loaded l20 = ck::read(d20);
    REQUIRE(l20.states.size() == 1);
    CHECK(l20.meta.step == 20);
    CHECK(state_diff(l20.states[0], s20) == 0);
    CHECK(config_diff(l20.meta.config, b.built->config) == 0);

    S c(l20.meta.config);
    c.drv->restore(l20.states[0]);
    CHECK(c.drv->step() == 20);
    CHECK(state_diff(c.drv->raw_state(), s20) == 0);
    c.drv->run(19, "lean");
    c.drv->run(1, "writing");
    const sm::RawState sc = c.drv->raw_state();
    CHECK(sc.step == 40);
    CHECK(state_diff(sa, sc) == 0);
    CHECK(m13::differing(inc_a, c.drv->incoming("f")) == 0);

    const ck::Loaded l19 = ck::read(d19);
    REQUIRE(l19.states.size() == 1);
    CHECK(l19.meta.step == 19);
    c.drv->restore(l19.states[0]);
    CHECK(c.drv->step() == 19);
    c.drv->run(19, "lean");
    c.drv->run(1, "writing");
    const sm::RawState sc39 = c.drv->raw_state();
    CHECK(sc39.step == 39);
    const std::size_t differing_fields = fields_differing(sa, sc39);
    MESSAGE(name << ": restart from step 19 and 20 steps: " << differing_fields << " of " << sa.fields.size() << " fields differ from the uninterrupted run");
    CHECK(differing_fields > 0);
    CHECK(state_diff(sa, sc39) > 0);

    c.drv->restore(l19.states[0]);
    c.drv->run(20, "lean");
    c.drv->run(1, "writing");
    const sm::RawState sc40 = c.drv->raw_state();
    CHECK(sc40.step == 40);
    CHECK(state_diff(sa, sc40) == 0);
    CHECK(m13::differing(inc_a, c.drv->incoming("f")) == 0);

    const md::CelltypeLayout& layout = b.built->registry.celltypes;
    const auto control = [&](const std::string& what, const std::function<bool(sm::RawState&)>& damage) {
        sm::RawState d = l20.states[0];
        Outcome o = Outcome::absent;
        std::string note;
        if (damage(d)) {
            try {
                c.drv->restore(d);
                c.drv->run(19, "lean");
                c.drv->run(1, "writing");
                const sm::RawState sd = c.drv->raw_state();
                o = (fields_differing(sa, sd) > 0 || sd.parity != sa.parity || sd.valid != sa.valid) ? Outcome::differs : Outcome::equal;
            } catch (const turbolbm::Error& e) {
                o = Outcome::refused;
                note = std::string(": ") + e.what();
            }
        }
        const std::string line = name + " | " + what + " | " + outcome_name(o) + note;
        control_log().push_back(line);
        MESSAGE("control " << line);
        return o;
    };
    const auto zero_field = [](sm::RawState& d, const char* field) {
        for (auto& f : d.fields)
            if (f.first == field) {
                std::fill(f.second.begin(), f.second.end(), std::byte{0});
                return true;
            }
        return false;
    };
    const Outcome o_outlet = control("outlet_u_prev payload zeroed", [&](sm::RawState& d) { return zero_field(d, "outlet_u_prev"); });
    const Outcome o_parity = control("parity of f flipped", [](sm::RawState& d) {
        for (auto& p : d.parity)
            if (p.first == "f") {
                p.second = static_cast<std::uint8_t>(p.second ^ 1u);
                return true;
            }
        return false;
    });
    const Outcome o_tags = control("tag bits of the cell types cleared", [&](sm::RawState& d) {
        std::uint32_t tags = 0;
        for (const md::BitGroup& g : layout.groups())
            if (g.name != "kind" && g.name != "user") tags |= g.mask();
        if (tags == 0) return false;
        for (auto& f : d.fields)
            if (f.first == "celltype") {
                const std::size_t eb = layout.elem() == md::Elem::u8 ? 1u : (layout.elem() == md::Elem::u16 ? 2u : 4u);
                for (std::size_t i = 0; i + eb <= f.second.size(); i += eb) {
                    std::uint32_t w = 0;
                    std::memcpy(&w, f.second.data() + i, eb);
                    w &= ~tags;
                    std::memcpy(f.second.data() + i, &w, eb);
                }
                return true;
            }
        return false;
    });
    const Outcome o_force = control("force_static zeroed", [&](sm::RawState& d) { return zero_field(d, "force_static"); });
    for (const Outcome o : {o_outlet, o_parity, o_tags, o_force}) CHECK(o != Outcome::equal);
    c.drv->restore(l20.states[0]);
    CHECK(c.drv->step() == 20);
}

struct Small {
    std::unique_ptr<Side> side;
    std::vector<sm::RawState> states;
};

Small small_run(md::Elem storage) {
    const m13::LatSpec& lat = m13::lat_spec("d2q9");
    const m13::Row row{lat, m13::Coll::srt, storage, md::WallMode::one_step};
    Small s;
    s.side = std::make_unique<Side>(m13::config_of(row, kInplace));
    s.side->load(m13::make_state(lat, m13::Fractions{0.15, 0.0, 0.0}));
    s.side->drv->setup();
    for (int i = 0; i < 4; ++i) {
        s.side->drv->run(10, "lean");
        s.states.push_back(s.side->drv->raw_state());
    }
    REQUIRE(s.states.back().step == 40);
    return s;
}

sm::RawState damaged(sm::RawState st) {
    REQUIRE(!st.fields.empty());
    REQUIRE(!st.fields.back().second.empty());
    st.fields.back().second.pop_back();
    return st;
}

void check_refused(const fs::path& p, const std::string& why) {
    INFO("case: " << why << ", path " << p.string());
    bool thrown = false;
    try {
        (void)ck::read(p);
    } catch (const turbolbm::Error& e) {
        thrown = true;
        CHECK((e.kind() == turbolbm::ErrorKind::Io || e.kind() == turbolbm::ErrorKind::InvalidArgument));
        CHECK_MESSAGE(std::string(e.what()).find("IO-19") != std::string::npos, "message: " << e.what());
    }
    CHECK(thrown);
}

void edit_manifest(const fs::path& dir, const std::function<void(toml::table&)>& edit) {
    toml::table t = toml::parse_file((dir / "checkpoint.toml").string());
    edit(t);
    std::ofstream out(dir / "checkpoint.toml", std::ios::trunc);
    out << t;
}

}

TEST_CASE("file round trip: D3Q19 TRT f16s with pressure outlet, moving wall, force.static and a user list after 13 steps; layout of") {
    const Geometry g = turbolbm_m19b::box_geometry(m13::lat_spec("d3q19"), true);
    ForceSide side(rich_config());
    side.load(g);
    side.drv->write_field("force_static", turbolbm_m09b::bytes_of(static_force(g.cells())));
    side.drv->setup();
    side.drv->run(12, "lean");
    side.drv->run(1, "writing");
    const sm::RawState st = side.drv->raw_state();
    REQUIRE(st.step == 13);

    const md::FieldSpec* f = side.built->registry.fields.find("f");
    REQUIRE(f != nullptr);
    CHECK(f->elem == md::Elem::f16s);
    CHECK(f->components == 19);
    const auto outlet = std::find_if(st.fields.begin(), st.fields.end(), [](const auto& x) { return x.first == "outlet_u_prev"; });
    REQUIRE(outlet != st.fields.end());
    CHECK(outlet->second.size() > 0);
    REQUIRE(!st.user_lists.empty());
    CHECK(!st.user_lists[0].cells.empty());
    CHECK(std::any_of(st.valid.begin(), st.valid.end(), [](const auto& v) { return v.second.has_value(); }));
    CHECK(std::any_of(st.fields.begin(), st.fields.end(), [](const auto& x) { return x.first == "force_static"; }));
    REQUIRE(!st.parity.empty());

    const fs::path root = fresh_dir("file_round_trip");
    const fs::path dir = write_one(root, *side.built, st, 3, kFrontEnd);
    CHECK(dir.filename().string() == ckpt_name(13));
    CHECK(entries(root) == std::vector<std::string>{ckpt_name(13)});
    CHECK(entries(dir) == (std::vector<std::string>{"block_0.h5", "checkpoint.toml"}));

    for (const fs::path& p : {dir, root}) {
        INFO("read(" << p.string() << ")");
        const ck::Loaded l = ck::read(p);
        CHECK(fs::equivalent(l.dir, dir));
        REQUIRE(l.states.size() == 1);
        CHECK(state_diff(l.states[0], st) == 0);
        CHECK(l.meta.step == 13);
        CHECK(l.meta.code_version == "turbolbm-test 0.0.1");
        CHECK(config_diff(l.meta.config, side.built->config) == 0);
        CHECK(l.meta.shape == side.built->config.block.owned);
        expect_same_partition(l.meta.partition, make_meta(*side.built, st).partition);
        CHECK((toml::parse(l.meta.front_end_table) == toml::parse(kFrontEnd)));
        CHECK((toml::parse(l.meta.celltype_table) == toml::parse(ck::celltype_to_toml(side.built->registry.celltypes))));
    }

    check_manifest(dir / "checkpoint.toml", make_meta(*side.built, st, kFrontEnd), side.built->registry.celltypes, kFrontEnd);
    check_block_file(dir / "block_0.h5", 0, make_meta(*side.built, st).partition[0], side.built->config.block, 13, st, side.built->registry.fields);
}

TEST_CASE("plain same partition: 40 steps against 20, checkpoint, new model from the file, fresh driver, 20 steps; bit identical in every slot; negative control") {
    for (const Program& p : programs()) check_val5<Side>(p.name, p.cfg, [&](Side& s) { s.load(p.hs); });
    const Geometry g = turbolbm_m19b::box_geometry(m13::lat_spec("d3q19"), true);
    check_val5<ForceSide>("d3q19 trt f16s rich: pressure outlet, moving wall, force.static, user list", rich_config(), [&](ForceSide& s) { load_rich(s, g); });
    const std::string prepared_note = std::string("prepared fields in a written state: ") + (prepared_seen() ? "yes" : "none of the programs reaches one");
    MESSAGE(prepared_note);
}

TEST_CASE("atomic write and keep: rotation to the newest keep, a failed write leaves the complete checkpoints untouched, read(root) finds step 30") {
    const Small s = small_run(md::Elem::f32);
    const fs::path root = fresh_dir("atomic_keep");
    const sm::BuiltModel& b = *s.side->built;

    const fs::path d10 = write_one(root, b, s.states[0], 2);
    CHECK(d10 == root / ckpt_name(10));
    CHECK(entries(root) == std::vector<std::string>{ckpt_name(10)});
    write_one(root, b, s.states[1], 2);
    CHECK(entries(root) == (std::vector<std::string>{ckpt_name(10), ckpt_name(20)}));
    const fs::path d30 = write_one(root, b, s.states[2], 2);
    CHECK(d30 == root / ckpt_name(30));
    REQUIRE(entries(root) == (std::vector<std::string>{ckpt_name(20), ckpt_name(30)}));
    CHECK(ck::read(root).meta.step == 30);
    CHECK(ck::read(root / ckpt_name(20)).meta.step == 20);

    const std::map<std::string, std::uint64_t> before = hash_tree(root);
    REQUIRE(!before.empty());

    const sm::RawState bad = damaged(s.states[3]);
    for (const std::uint32_t keep : {2u, 1u}) {
        INFO("failed write with keep = " << keep);
        CHECK_THROWS_AS(write_one(root, b, bad, keep), turbolbm::Error);
        const std::vector<std::string> now = entries(root);
        CHECK(std::find(now.begin(), now.end(), ckpt_name(40)) == now.end());
        CHECK(std::find(now.begin(), now.end(), ckpt_name(20)) != now.end());
        CHECK(std::find(now.begin(), now.end(), ckpt_name(30)) != now.end());
        for (const std::string& n : now) CHECK_MESSAGE((n == ckpt_name(20) || n == ckpt_name(30) || n.rfind(".tmp", 0) == 0), "unexpected entry " << n);
        std::map<std::string, std::uint64_t> after;
        for (const auto& [rel, h] : hash_tree(root))
            if (rel.rfind(".tmp", 0) != 0) after[rel] = h;
        CHECK(after == before);
        CHECK(ck::read(root).meta.step == 30);
        CHECK(ck::read(root / ckpt_name(30)).states.size() == 1);
    }

    CHECK_THROWS_AS(write_one(root, b, s.states[3], 0), turbolbm::Error);
    {
        std::map<std::string, std::uint64_t> after;
        for (const auto& [rel, h] : hash_tree(root))
            if (rel.rfind(".tmp", 0) != 0) after[rel] = h;
        CHECK(after == before);
    }

    const fs::path stale = root / ".tmp_ckpt_000000000099";
    fs::create_directories(stale);
    fs::copy(root / ckpt_name(30) / "checkpoint.toml", stale / "checkpoint.toml");
    fs::copy(root / ckpt_name(30) / "block_0.h5", stale / "block_0.h5");
    CHECK(ck::read(root).meta.step == 30);
    const fs::path d40 = write_one(root, b, s.states[3], 2);
    CHECK(d40 == root / ckpt_name(40));
    CHECK(entries(root) == (std::vector<std::string>{ckpt_name(30), ckpt_name(40)}));
    CHECK(ck::read(root).meta.step == 40);
}

TEST_CASE("refusals: format, version, missing files, temporary directory alone, empty root storage") {
    const Small s = small_run(md::Elem::f16s);
    const sm::BuiltModel& b = *s.side->built;
    const fs::path base = fresh_dir("refusals");
    fs::create_directories(base / "good");
    const fs::path good = write_one(base / "good", b, s.states[0], 1);
    REQUIRE_NOTHROW((void)ck::read(good));
    REQUIRE_NOTHROW((void)ck::read(base / "good"));

    const auto copy_of = [&](const std::string& name) {
        const fs::path root = base / name;
        fs::create_directories(root);
        const fs::path dir = root / good.filename();
        fs::copy(good, dir, fs::copy_options::recursive);
        REQUIRE_NOTHROW((void)ck::read(dir));
        return dir;
    };

    {
        const fs::path dir = copy_of("version3");
        edit_manifest(dir, [](toml::table& t) { t["checkpoint"].as_table()->insert_or_assign("format_version", 3); });
        check_refused(dir, "format_version = 3");
        check_refused(dir.parent_path(), "format_version = 3, read from the root");
    }
    {
        const fs::path dir = copy_of("version2");
        edit_manifest(dir, [](toml::table& t) { t["checkpoint"].as_table()->insert_or_assign("format_version", 2); });
        check_refused(dir, "format_version = 2 without patches");
    }
    {
        const fs::path dir = copy_of("format");
        edit_manifest(dir, [](toml::table& t) { t["checkpoint"].as_table()->insert_or_assign("format", "not-turbolbm"); });
        check_refused(dir, "format = not-turbolbm");
    }
    {
        const fs::path dir = copy_of("no_block");
        REQUIRE(fs::remove(dir / "block_0.h5"));
        check_refused(dir, "block_0.h5 missing");
    }
    {
        const fs::path dir = copy_of("no_manifest");
        REQUIRE(fs::remove(dir / "checkpoint.toml"));
        check_refused(dir, "checkpoint.toml missing");
    }
    {
        const fs::path root = base / "tmp_only";
        fs::create_directories(root);
        const fs::path tmp = root / ".tmp_ckpt_000000000010";
        fs::copy(good, tmp, fs::copy_options::recursive);
        check_refused(root, "only a .tmp_ckpt_* directory in the root");
        check_refused(tmp, "the .tmp_ckpt_* directory itself");
    }
    {
        const fs::path root = base / "empty_root";
        fs::create_directories(root);
        check_refused(root, "empty root");
        check_refused(base / "does_not_exist", "path that does not exist");
    }

    {
        const ck::Loaded l = ck::read(good);
        REQUIRE(l.meta.config.storage.at("f") == md::Elem::f16s);
        md::ModelConfig same = l.meta.config;
        CHECK_NOTHROW(ck::check_same_storage(same, l.meta));
        for (const md::Elem other : {md::Elem::f32, md::Elem::f16c}) {
            INFO("storage of f: " << elem_name(other) << " against f16s");
            md::ModelConfig wanted = l.meta.config;
            wanted.storage["f"] = other;
            bool thrown = false;
            try {
                ck::check_same_storage(wanted, l.meta);
            } catch (const turbolbm::Error& e) {
                thrown = true;
                CHECK(e.kind() == turbolbm::ErrorKind::InvalidArgument);
                CHECK_MESSAGE(std::string(e.what()).find("IO-21") != std::string::npos, "message: " << e.what());
            }
            CHECK(thrown);
        }
    }
}

TEST_CASE("a failure between the block file and the rename keeps the last good checkpoint") {
    const Small s = small_run(md::Elem::f32);
    const fs::path root = fresh_dir("hook_failure");
    const sm::BuiltModel& b = *s.side->built;
    write_one(root, b, s.states[0], 3);
    write_one(root, b, s.states[1], 3);
    REQUIRE(entries(root) == (std::vector<std::string>{ckpt_name(10), ckpt_name(20)}));
    const std::map<std::string, std::uint64_t> before = hash_tree(root);

    const auto write_step_30 = [&](const ck::WriteHook& hook, std::uint32_t keep) {
        return ck::write(root, make_meta(b, s.states[2]), std::span<const sm::RawState>(&s.states[2], 1), b.registry.fields, keep, hook);
    };

    for (const std::string stage : {"block_file_written", "before_rename"}) {
        INFO("hook throws at stage " << stage);
        std::vector<std::string> seen;
        const ck::WriteHook hook = [&](std::string_view at) {
            seen.emplace_back(at);
            if (at == stage) throw turbolbm::Error(turbolbm::ErrorKind::Io, "test hook at " + std::string(at));
        };
        CHECK_THROWS_AS(write_step_30(hook, 1), turbolbm::Error);
        REQUIRE(!seen.empty());
        CHECK(seen.back() == stage);
        const std::vector<std::string> now = entries(root);
        CHECK(std::find(now.begin(), now.end(), ckpt_name(30)) == now.end());
        CHECK(std::find(now.begin(), now.end(), ".tmp_ckpt_000000000030") != now.end());
        std::map<std::string, std::uint64_t> after;
        for (const auto& [rel, h] : hash_tree(root))
            if (rel.rfind(".tmp", 0) != 0) after[rel] = h;
        CHECK(after == before);
        CHECK(ck::read(root).meta.step == 20);
        CHECK(ck::read(root / ckpt_name(10)).meta.step == 10);
        CHECK_THROWS_AS((void)ck::read(root / ".tmp_ckpt_000000000030"), turbolbm::Error);
    }

    {
        const ck::WriteHook hook = [](std::string_view) { throw std::runtime_error("not a turbolbm::Error"); };
        CHECK_THROWS_AS(write_step_30(hook, 3), turbolbm::Error);
        CHECK(ck::read(root).meta.step == 20);
    }

    std::vector<std::string> seen;
    const fs::path d30 = write_step_30([&](std::string_view at) { seen.emplace_back(at); }, 3);
    CHECK(d30 == root / ckpt_name(30));
    CHECK(seen == (std::vector<std::string>{"block_file_written", "before_rename"}));
    CHECK(entries(root) == (std::vector<std::string>{ckpt_name(10), ckpt_name(20), ckpt_name(30)}));
    CHECK(ck::read(root).meta.step == 30);
}

TEST_CASE("write creates the root directory with its parents") {
    const Small s = small_run(md::Elem::f32);
    const fs::path root = fresh_dir("create_root") / "a" / "b" / "checkpoints";
    REQUIRE(!fs::exists(root));
    const fs::path d = write_one(root, *s.side->built, s.states[0], 2);
    CHECK(d == root / ckpt_name(10));
    CHECK(entries(root) == std::vector<std::string>{ckpt_name(10)});
    CHECK(ck::read(root).meta.step == 10);
}

TEST_CASE("the block file is closed when block_file_written is reported (no HDF5 object of the writer is open)") {
    static const bool silenced = (H5Eset_auto2(H5E_DEFAULT, nullptr, nullptr), true);
    (void)silenced;
    {
        const fs::path probe = fresh_dir("probe_self_check") / "probe.h5";
        const hid_t f1 = H5Fcreate(u8(probe).c_str(), H5F_ACC_TRUNC, H5P_DEFAULT, H5P_DEFAULT);
        REQUIRE(f1 >= 0);
        const hid_t g = H5Gcreate2(f1, "/g", H5P_DEFAULT, H5P_DEFAULT, H5P_DEFAULT);
        REQUIRE(g >= 0);
        const hid_t f2 = H5Fopen(u8(probe).c_str(), H5F_ACC_RDWR, H5P_DEFAULT);
        REQUIRE(f2 >= 0);
        CHECK(H5Fget_obj_count(f2, H5F_OBJ_ALL) > 1);
        H5Gclose(g);
        H5Fclose(f1);
        CHECK(H5Fget_obj_count(f2, H5F_OBJ_ALL) == 1);
        H5Fclose(f2);
    }

    const Small s = small_run(md::Elem::f32);
    const fs::path root = fresh_dir("closed_before_rename");
    int calls = 0;
    const fs::path tmp = root / (".tmp_" + ckpt_name(10));
    const ck::WriteHook hook = [&](std::string_view stage) {
        if (stage != "block_file_written") return;
        ++calls;
        H5Rw f(tmp / "block_0.h5");
        const auto n = H5Fget_obj_count(f.id(), H5F_OBJ_ALL);
        CHECK_MESSAGE(n == 1, n << " HDF5 objects are open in the block file (the handle of the test is one)");
        CHECK(H5Fget_obj_count(f.id(), H5F_OBJ_GROUP | H5F_OBJ_DATASET | H5F_OBJ_ATTR | H5F_OBJ_DATATYPE) == 0);
    };
    write_hooked(root, *s.side->built, s.states[0], 2, hook);
    CHECK(calls == 1);
    CHECK(entries(root) == std::vector<std::string>{ckpt_name(10)});
}

TEST_CASE("the same step written twice never loses the complete checkpoint that was set aside") {
    const Small s = small_run(md::Elem::f32);
    const sm::BuiltModel& b = *s.side->built;
    const sm::RawState& first = s.states[2];
    sm::RawState second = first;
    {
        auto f = std::find_if(second.fields.begin(), second.fields.end(), [](const auto& x) { return x.first == "f"; });
        REQUIRE(f != second.fields.end());
        f->second[0] ^= std::byte{0x5a};
    }
    REQUIRE(state_diff(first, second) > 0);
    const ck::WriteHook stop = throw_at("after_set_aside");

    {
        const fs::path root = fresh_dir("twice_read");
        write_one(root, b, first, 2);
        CHECK_THROWS_AS(write_hooked(root, b, second, 2, stop), turbolbm::Error);
        const ck::Loaded l = ck::read(root);
        CHECK(l.meta.step == 30);
        CHECK(l.dir.filename().string() == ckpt_name(30));
        REQUIRE(l.states.size() == 1);
        CHECK(state_diff(l.states[0], first) == 0);
        CHECK(state_diff(l.states[0], second) > 0);
        write_one(root, b, s.states[3], 2);
        CHECK(entries(root) == (std::vector<std::string>{ckpt_name(30), ckpt_name(40)}));
        CHECK(state_diff(ck::read(root / ckpt_name(30)).states[0], first) == 0);
    }
    {
        const fs::path root = fresh_dir("twice_write");
        write_one(root, b, first, 2);
        CHECK_THROWS_AS(write_hooked(root, b, second, 2, stop), turbolbm::Error);
        write_one(root, b, s.states[3], 2);
        CHECK(entries(root) == (std::vector<std::string>{ckpt_name(30), ckpt_name(40)}));
        CHECK(state_diff(ck::read(root / ckpt_name(30)).states[0], first) == 0);
        CHECK(ck::read(root).meta.step == 40);
    }
    {
        const fs::path root = fresh_dir("twice_ok");
        write_one(root, b, first, 2);
        write_one(root, b, second, 2);
        CHECK(entries(root) == std::vector<std::string>{ckpt_name(30)});
        const ck::Loaded l = ck::read(root);
        REQUIRE(l.states.size() == 1);
        CHECK(state_diff(l.states[0], second) == 0);
        CHECK(state_diff(l.states[0], first) > 0);
    }
}

TEST_CASE("a checkpoint written after a restart from an older one removes every checkpoint of a later step") {
    const Small s = small_run(md::Elem::f32);
    const sm::BuiltModel& b = *s.side->built;
    const fs::path root = fresh_dir("older_history");
    for (const sm::RawState& st : s.states) write_one(root, b, st, 4);
    REQUIRE(entries(root) == (std::vector<std::string>{ckpt_name(10), ckpt_name(20), ckpt_name(30), ckpt_name(40)}));
    const sm::RawState st25 = with_step(s.states[1], 25);
    write_one(root, b, st25, 2);
    CHECK(entries(root) == (std::vector<std::string>{ckpt_name(20), ckpt_name(25)}));
    CHECK(ck::read(root).meta.step == 25);
}

TEST_CASE("a checkpoint that read would refuse is not completed (invalid UTF-8 in code_version)") {
    const Small s = small_run(md::Elem::f32);
    const sm::BuiltModel& b = *s.side->built;
    const fs::path root = fresh_dir("self_check");
    write_one(root, b, s.states[1], 2);
    write_one(root, b, s.states[2], 2);
    const std::map<std::string, std::uint64_t> before = hash_tree(root);
    ck::Meta bad = make_meta(b, s.states[3]);
    bad.code_version = std::string("v1.\xff\xfe-broken");
    for (const std::uint32_t keep : {2u, 1u}) {
        INFO("keep = " << keep);
        bool thrown = false;
        try {
            ck::write(root, bad, std::span<const sm::RawState>(&s.states[3], 1), b.registry.fields, keep);
        } catch (const turbolbm::Error& e) {
            thrown = true;
            CHECK_MESSAGE(std::string(e.what()).find("IO-22") != std::string::npos, "message: " << e.what());
        }
        CHECK(thrown);
        const std::vector<std::string> now = entries(root);
        CHECK(std::find(now.begin(), now.end(), ckpt_name(40)) == now.end());
        std::map<std::string, std::uint64_t> after;
        for (const auto& [rel, h] : hash_tree(root))
            if (rel.rfind(".tmp", 0) != 0) after[rel] = h;
        CHECK(after == before);
        CHECK(ck::read(root).meta.step == 30);
    }
}

TEST_CASE("check_same_celltype compares the stored bit map with the layout and names the first group that differs") {
    const Small s = small_run(md::Elem::f32);
    const sm::BuiltModel& b = *s.side->built;
    const md::CelltypeLayout& layout = b.registry.celltypes;
    REQUIRE(layout.groups().size() >= 3);
    const fs::path root = fresh_dir("celltype_check");
    write_one(root, b, s.states[0], 1);
    const ck::Loaded l = ck::read(root);
    CHECK_NOTHROW(ck::check_same_celltype(layout, l.meta));

    const auto edited = [&](const std::function<void(toml::array&)>& edit) {
        ck::Meta m = l.meta;
        toml::table t = toml::parse(m.celltype_table);
        REQUIRE(t["group"].is_array());
        edit(*t["group"].as_array());
        std::ostringstream o;
        o << t;
        m.celltype_table = o.str();
        return m;
    };
    const auto refused_naming = [&](const ck::Meta& m, const std::string& group, const std::string& why) {
        INFO(why << ", group " << group);
        bool thrown = false;
        try {
            ck::check_same_celltype(layout, m);
        } catch (const turbolbm::Error& e) {
            thrown = true;
            CHECK(e.kind() == turbolbm::ErrorKind::InvalidArgument);
            CHECK_MESSAGE(std::string(e.what()).find("IO-19") != std::string::npos, "message: " << e.what());
            CHECK_MESSAGE(std::string(e.what()).find(group) != std::string::npos, "message: " << e.what());
        }
        CHECK(thrown);
    };
    for (std::size_t i = 0; i < layout.groups().size(); ++i) {
        const std::string name = layout.groups()[i].name;
        refused_naming(edited([&](toml::array& a) { auto& t = *a[i].as_table(); t.insert_or_assign("offset", *t["offset"].value<std::int64_t>() + 1); }), name, "offset changed");
        refused_naming(edited([&](toml::array& a) { auto& t = *a[i].as_table(); t.insert_or_assign("width", *t["width"].value<std::int64_t>() + 1); }), name, "width changed");
        refused_naming(edited([&](toml::array& a) { a.erase(a.begin() + static_cast<std::ptrdiff_t>(i)); }), name, "group missing");
    }
}

TEST_CASE("read checks dimensions, attributes and the exact element type; a damaged newest checkpoint names the older complete one") {
    const Small s = small_run(md::Elem::f32);
    const sm::BuiltModel& b = *s.side->built;
    struct Damage {
        std::string what;
        std::function<void(const fs::path&)> apply;
    };
    const std::vector<Damage> damages = {
        {"dataset rho reshaped to the reversed dimensions (same byte count)",
         [&](const fs::path& f) {
             const m13::LatSpec& lat = m13::lat_spec("d2q9");
             reshape_dataset(f, "rho", {lat.box[0], lat.box[1], lat.box[2], 1});
         }},
        {"element attribute of f changed from f32 to u32", [](const fs::path& f) { edit_dataset(f, "f", [](hid_t ds) { replace_string_attr(ds, "element", "u32"); }); }},
        {"element attribute of f changed from f32 to i32", [](const fs::path& f) { edit_dataset(f, "f", [](hid_t ds) { replace_string_attr(ds, "element", "i32"); }); }},
        {"kind attribute of f changed to scalar", [](const fs::path& f) { edit_dataset(f, "f", [](hid_t ds) { replace_string_attr(ds, "kind", "scalar"); }); }},
        {"components attribute of f changed", [](const fs::path& f) { edit_dataset(f, "f", [](hid_t ds) { replace_u32_attr(ds, "components", 10); }); }},
        {"copies attribute of f changed", [](const fs::path& f) { edit_dataset(f, "f", [](hid_t ds) { replace_u32_attr(ds, "copies", 2); }); }},
        {"block_0.h5 truncated to half its size", [](const fs::path& f) { fs::resize_file(f, fs::file_size(f) / 2); }},
    };
    for (std::size_t k = 0; k < damages.size(); ++k) {
        INFO("damage: " << damages[k].what);
        const fs::path root = fresh_dir("damaged_" + std::to_string(k));
        write_one(root, b, s.states[1], 3);
        const fs::path newest = write_one(root, b, s.states[2], 3);
        REQUIRE_NOTHROW((void)ck::read(root));
        damages[k].apply(newest / "block_0.h5");
        for (const fs::path& p : {newest, root}) {
            INFO("read(" << p.string() << ")");
            bool thrown = false;
            try {
                (void)ck::read(p);
            } catch (const turbolbm::Error& e) {
                thrown = true;
                CHECK((e.kind() == turbolbm::ErrorKind::Io || e.kind() == turbolbm::ErrorKind::InvalidArgument));
                const std::string msg = e.what();
                CHECK_MESSAGE(msg.find("IO-19") != std::string::npos, "message: " << msg);
                if (p == root) CHECK_MESSAGE(msg.find(ckpt_name(20)) != std::string::npos, "the message does not name the older checkpoint: " << msg);
            }
            CHECK(thrown);
        }
        CHECK_NOTHROW((void)ck::read(root / ckpt_name(20)));
    }
}

TEST_CASE("names outside the ANSI code page (Devanagari file, Korean root) in write, rotation, clean-up and read") {
    const fs::path root = fresh_dir("utf8_names") / fs::path(L"한글_checkpoint");
    fs::create_directories(root);
    const fs::path devanagari = root / fs::path(L"क.txt");
    {
        std::ofstream o(devanagari);
        o << "user file";
    }
    REQUIRE(fs::exists(devanagari));
    const fs::path stale = root / ".tmp_ckpt_000000000099";
    fs::create_directories(stale);
    {
        std::ofstream o(stale / fs::path(L"한.txt"));
        o << "stale";
    }
    const Small s = small_run(md::Elem::f32);
    const sm::BuiltModel& b = *s.side->built;
    try {
        write_one(root, b, s.states[0], 2);
        write_one(root, b, s.states[1], 2);
        CHECK_THROWS_AS(write_hooked(root, b, s.states[2], 2, throw_at("before_rename")), turbolbm::Error);
        write_one(root, b, s.states[2], 2);
        const ck::Loaded l = ck::read(root);
        CHECK(l.meta.step == 30);
        CHECK(fs::equivalent(l.dir, root / ckpt_name(30)));
        CHECK(state_diff(l.states[0], s.states[2]) == 0);
        CHECK(ck::read(root / ckpt_name(20)).meta.step == 20);
    } catch (const turbolbm::Error& e) {
        FAIL("turbolbm::Error where none is expected: " << e.what());
    }
    std::set<fs::path> want = as_paths({ckpt_name(20), ckpt_name(30)});
    want.insert(fs::path(L"क.txt"));
    CHECK(entry_paths(root) == want);
}

TEST_CASE("clean-up deletes only directories named .tmp_ckpt_<12 digits> or .tmp_replaced_ckpt_<12 digits>") {
    const Small s = small_run(md::Elem::f32);
    const sm::BuiltModel& b = *s.side->built;
    const fs::path root = fresh_dir("cleanup_names");
    write_one(root, b, s.states[1], 2);
    write_one(root, b, s.states[2], 2);
    {
        std::ofstream o(root / ".tmpnotes.txt");
        o << "notes";
    }
    fs::create_directories(root / ".tmp_user");
    {
        std::ofstream o(root / ".tmp_user" / "keep.txt");
        o << "mine";
    }
    {
        std::ofstream o(root / ".tmp_ckpt_000000000098");
        o << "file";
    }
    fs::create_directories(root / ".tmp_ckpt_12");
    fs::create_directories(root / ".tmp_ckpt_000000000099");
    fs::create_directories(root / ".tmp_replaced_ckpt_000000000030");
    write_one(root, b, s.states[3], 2);
    CHECK(entry_paths(root) == as_paths({ckpt_name(30), ckpt_name(40), ".tmpnotes.txt", ".tmp_user", ".tmp_ckpt_000000000098", ".tmp_ckpt_12"}));
    CHECK(fs::exists(root / ".tmp_user" / "keep.txt"));
    CHECK(fs::is_regular_file(root / ".tmp_ckpt_000000000098"));
    CHECK(ck::read(root).meta.step == 40);
}

TEST_CASE("doubles in the [front_end] table come back bit for bit") {
    const Small s = small_run(md::Elem::f32);
    const sm::BuiltModel& b = *s.side->built;
    const std::array<double, 3> values = {0.1, 1.0 / 3.0, 5e-324};
    std::string text = "reals = [";
    for (std::size_t i = 0; i < values.size(); ++i) {
        char buf[64];
        const auto r = std::to_chars(buf, buf + sizeof buf, values[i]);
        text += (i ? ", " : "") + std::string(buf, r.ptr);
    }
    text += "]\nnegative_zero = -0.0\n";
    const fs::path root = fresh_dir("front_end_doubles");
    write_one(root, b, s.states[0], 1, text);
    const ck::Loaded l = ck::read(root);
    const toml::table t = toml::parse(l.meta.front_end_table);
    REQUIRE(t["reals"].is_array());
    const toml::array& a = *t["reals"].as_array();
    REQUIRE(a.size() == values.size());
    for (std::size_t i = 0; i < values.size(); ++i) {
        INFO("value " << i);
        REQUIRE(a[i].is_floating_point());
        CHECK(bits(*a[i].value<double>()) == bits(values[i]));
    }
    CHECK(bits(*t["negative_zero"].value<double>()) == bits(-0.0));
    const toml::table file = toml::parse_file((l.dir / "checkpoint.toml").string());
    const toml::array& fa = *file["front_end"]["reals"].as_array();
    REQUIRE(fa.size() == values.size());
    for (std::size_t i = 0; i < values.size(); ++i) CHECK(bits(*fa[i].value<double>()) == bits(values[i]));
}
