#include <ostream>

#include <doctest/doctest.h>

#include "../../common/service_kernels_cut.hpp"

#include <cstdint>
#include <string>
#include <string_view>
#include <vector>

#include "../modules_core/modules_root.hpp"
#include "model/assembler/assembler.hpp"
#include "model/model.hpp"
#include "model/modules/registry.hpp"
#include "sim/bench/bench.hpp"
#include "../../common/text_util.hpp"

namespace md = turbolbm::model;

namespace {

using turbolbm::test::fnv1a64;

std::string hashed_text(const std::string& text, const std::string& label) {
    REQUIRE_MESSAGE(turbolbm_test::has_view_outgoing(text), "program text of " << label << " has no KERNEL void view_outgoing_ head");
    return turbolbm_test::before_service_kernels(text);
}

struct Entry {
    std::string label;
    std::uint64_t hash;
};

std::vector<Entry> compute() {
    md::ModuleRegistry reg;
    reg.load_tree(turbolbm_m08::modules_root());
    std::vector<Entry> out;
    for (const turbolbm::sim::bench::CaseSpec& c : turbolbm::sim::bench::case_list()) {
        for (const md::LaunchShape shape : {md::LaunchShape::linear, md::LaunchShape::grid3d}) {
            const md::ModelConfig cfg = turbolbm::sim::bench::make_config(c, 256, shape);
            const std::string label = c.name + (shape == md::LaunchShape::linear ? "/linear" : "/grid3d");
            out.push_back({label, fnv1a64(hashed_text(md::assemble(reg, cfg).text, label))});
        }
    }
    for (const md::WallMode wall : {md::WallMode::one_step, md::WallMode::implicit}) {
        for (const md::Elem elem : {md::Elem::f32, md::Elem::f16s}) {
            md::ModelConfig cfg;
            cfg.modules = {"lattice.d3q19", "streaming.inplace", "boundary.wall", "collision.srt", "force.uniform", "output.fields"};
            cfg.storage["f"] = elem;
            cfg.flavours = {md::Flavour::lean, md::Flavour::writing};
            cfg.block = md::BlockGeometry{{8, 6, 4}, {false, false, false}, 0};
            cfg.derived_outputs = {"rho", "u"};
            cfg.params["omega"] = md::ParamValue{{1.7}, false};
            cfg.wall = wall;
            cfg.f16s = md::F16sVariant::software;
            cfg.shape = md::LaunchShape::linear;
            const std::string label = std::string("m08/") + (wall == md::WallMode::one_step ? "one_step" : "implicit") + (elem == md::Elem::f32 ? "/f32" : "/f16s");
            out.push_back({label, fnv1a64(hashed_text(md::assemble(reg, cfg).text, label))});
        }
    }
    return out;
}

const std::uint64_t kExpected[42] = {
    14599953705996031791ull, 682062879135302576ull, 4482049873633736325ull, 1957125130341617706ull, 779372529503243523ull, 7312440813367521020ull,
    8465292471416543785ull, 11971183072962719974ull, 253729333246624351ull, 15193582624134569540ull, 18227810863495618077ull, 9815581457591684270ull,
    12920833414734458313ull, 17049066356015675258ull, 6673437285757978139ull, 7321984824379416216ull, 14599953705996031791ull, 682062879135302576ull,
    4482049873633736325ull, 1957125130341617706ull, 14599953705996031791ull, 682062879135302576ull, 12920833414734458313ull, 17049066356015675258ull,
    4482049873633736325ull, 1957125130341617706ull, 6673437285757978139ull, 7321984824379416216ull, 14599953705996031791ull, 682062879135302576ull,
    12920833414734458313ull, 17049066356015675258ull, 4482049873633736325ull, 1957125130341617706ull, 6673437285757978139ull, 7321984824379416216ull,
    5368296823973458446ull, 1042044105024161797ull, 2188357895400433598ull, 13242633116413159443ull, 17703477591195266512ull, 9473283362647345393ull,
};

}

TEST_CASE("d3q19 program text unchanged: 42 FNV-1a 64 hashes of assemble() equal the recorded hashes") {
    const std::vector<Entry> got = compute();
    REQUIRE(got.size() == 42);
    std::string dump;
    for (const Entry& e : got) dump += "    " + std::to_string(e.hash) + "ull,  // " + e.label + "\n";
    MESSAGE("hashes:\n" << dump);
    for (std::size_t i = 0; i < got.size(); ++i) {
        INFO("text " << i << " " << got[i].label);
        CHECK(got[i].hash == kExpected[i]);
    }
}

TEST_CASE("text unchanged before the preparation: the marker line exists exactly with a force module") {
    md::ModuleRegistry reg;
    reg.load_tree(turbolbm_m08::modules_root());
    const std::string marker = "/* ==== kernel prepare_f ==== */";
    for (const bool force : {true, false}) {
        md::ModelConfig cfg;
        cfg.modules = {"lattice.d3q19", "streaming.inplace", "boundary.wall", "collision.srt"};
        if (force) cfg.modules.push_back("force.uniform");
        cfg.modules.push_back("output.fields");
        cfg.storage["f"] = md::Elem::f32;
        cfg.flavours = {md::Flavour::lean, md::Flavour::writing};
        cfg.block = md::BlockGeometry{{8, 6, 4}, {false, false, false}, 0};
        cfg.derived_outputs = {"rho", "u"};
        cfg.params["omega"] = md::ParamValue{{1.7}, false};
        cfg.f16s = md::F16sVariant::software;
        const std::string text = md::assemble(reg, cfg).text;
        std::size_t count = 0;
        for (std::size_t p = text.find(marker); p != std::string::npos; p = text.find(marker, p + 1)) ++count;
        INFO("force " << force);
        CHECK(count == (force ? 1u : 0u));
        CHECK(turbolbm_test::has_view_outgoing(text));
        CHECK(turbolbm_test::before_service_kernels(text).size() < text.size());
    }
}
