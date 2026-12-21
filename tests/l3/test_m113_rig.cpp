#include <doctest/doctest.h>

#include <string>
#include <vector>

#include "l3_rig.hpp"

using namespace turbolbm_l3;

TEST_CASE("per-step read: refused above 4096 cells with a message naming its requirement code, allowed on 64 cells") {
    const auto config = [](std::array<std::uint32_t, 3> box) {
        CaseConfig c;
        c.lat = Lat::d2q9;
        c.op = Op::srt;
        c.box = box;
        c.tau = 0.8;
        return c;
    };
    {
        Program prog(config({64, 1, 1}));
        std::unique_ptr<sm::Driver> drv = prog.driver();
        load(*drv, prog.built(), make_init(Lat::d2q9, 64));
        drv->setup();
        const std::vector<std::vector<float>> views = run_reading_each_step(*drv, prog.built(), 3);
        REQUIRE(views.size() == 3);
        CHECK(views[0].size() == 9u * 64u);
        CHECK(drv->step() == 3u);
    }
    {
        Program prog(config({64, 65, 1}));
        std::unique_ptr<sm::Driver> drv = prog.driver();
        load(*drv, prog.built(), make_init(Lat::d2q9, 64 * 65));
        drv->setup();
        bool threw = false;
        try {
            (void)run_reading_each_step(*drv, prog.built(), 3);
        } catch (const turbolbm::Error& e) {
            threw = true;
            CHECK(std::string(e.what()).find("4096 cells") != std::string::npos);
        }
        CHECK(threw);
        CHECK(drv->step() == 0u);
    }
    {
        Program prog(config({64, 64, 1}));
        std::unique_ptr<sm::Driver> drv = prog.driver();
        load(*drv, prog.built(), make_init(Lat::d2q9, 64 * 64));
        drv->setup();
        CHECK_NOTHROW((void)run_reading_each_step(*drv, prog.built(), 1));
        CHECK(drv->step() == 1u);
    }
}

TEST_CASE("run_key and Init user group (rig for the Stokes cases)") {
    CHECK(run_key("P2", "d2q9", "trt", 1.0) == "P2/d2q9/trt/tau1");
    CHECK(run_key("P3R", "d3q19", "trt", 3.47619, "R15") == "P3R/d3q19/trt/tau3.47619/R15");
    CaseConfig c;
    c.lat = Lat::d2q9;
    c.op = Op::srt;
    c.box = {1, 4, 1};
    c.tau = 0.9;
    c.observe_force = true;
    Program prog(c);
    std::unique_ptr<sm::Driver> drv = prog.driver();
    Init s = make_init(Lat::d2q9, 4);
    s.kind[0] = 1;
    s.user[0] = 1;
    load(*drv, prog.built(), s);
    const std::vector<std::byte> ct = drv->read_field("celltype");
    const md::BitGroup* user = prog.built().registry.celltypes.find("user");
    REQUIRE(user != nullptr);
    const std::size_t w = md::elem_bytes(prog.built().registry.celltypes.elem());
    std::uint32_t word0 = 0;
    std::memcpy(&word0, ct.data(), w);
    CHECK((word0 & user->code("u1")) == user->code("u1"));
    std::uint32_t word1 = 0;
    std::memcpy(&word1, ct.data() + w, w);
    CHECK(word1 == 0u);
}

TEST_CASE("the frozen file the tests read can be pointed at a candidate without editing the source tree (TURBOLBM_L3_FROZEN)") {
    CHECK(frozen_path_for(std::nullopt).find("frozen.toml") != std::string::npos);
    CHECK(frozen_path_for(std::string("")) == frozen_path_for(std::nullopt));
    const std::filesystem::path tmp = std::filesystem::temp_directory_path() / "turbolbm_l3_candidate_test.toml";
    {
        std::ofstream out(tmp);
        out << "[provenance]\ndevice = \"d\"\n[\"X/y\"]\nthreshold = 0.25\nsource = \"device\"\nkind = \"discretisation\"\nfactor = 1.5\n";
    }
    CHECK(frozen_path_for(tmp.string()) == tmp.string());
    std::ifstream in(tmp, std::ios::binary);
    const std::string text((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
    const Frozen f = frozen_from(parse_frozen_text(text), "X/y");
    CHECK(f.threshold == 0.25);
    CHECK(f.source == "device");
    CHECK_THROWS_AS(frozen_from(parse_frozen_text(text), "P2/trt/f32"), turbolbm::Error);
    std::error_code ec;
    std::filesystem::remove(tmp, ec);
}
