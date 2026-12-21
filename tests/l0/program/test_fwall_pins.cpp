#include <ostream>

#include <doctest/doctest.h>

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <map>
#include <sstream>
#include <string>
#include <vector>

#include "../modules_core/modules_root.hpp"
#include "model/assembler/assembler.hpp"
#include "model/model.hpp"
#include "model/modules/registry.hpp"

namespace {

namespace mdl = turbolbm::model;

struct Pin {
    const char* label;
    const char* lat;
    const char* streaming;
    bool body_ids, moving, pressure, local, ibb;
};

const std::vector<Pin>& pin_rows() {
    static const std::vector<Pin> v = {
        {"d3q19_inplace_mask", "d3q19", "streaming.inplace", false, false, false, false, false},
        {"d3q19_inplace_ids", "d3q19", "streaming.inplace", true, false, false, false, false},
        {"d2q9_inplace_ids_moving_pressure_local", "d2q9", "streaming.inplace", true, true, true, true, false},
        {"d2q9_twoarray_ids_moving_pressure", "d2q9", "streaming.two_array", true, true, true, false, false},
        {"d3q19_twoarray_mask_moving_local", "d3q19", "streaming.two_array", false, true, false, true, false},
        {"d2q9_inplace_ids_moving_ibb", "d2q9", "streaming.inplace", true, true, false, false, true},
        {"d3q19_inplace_mask_moving_pressure_local_ibb", "d3q19", "streaming.inplace", false, true, true, true, true},
    };
    return v;
}

mdl::ModelConfig pin_config(const Pin& v) {
    mdl::ModelConfig c;
    const std::string lat = v.lat;
    c.modules = {"lattice." + lat, v.streaming, "boundary.wall", "collision.srt", "force.uniform", "output.fields"};
    if (v.moving) c.modules.push_back("boundary.moving_wall");
    if (v.local) c.modules.push_back("boundary.wall_density_local");
    if (v.pressure) c.modules.push_back("boundary.pressure");
    if (v.ibb) c.modules.push_back("boundary.interpolated");
    c.modules.push_back("observe.force");
    if (v.body_ids) c.modules.push_back("observe.body_ids");
    c.storage["f"] = mdl::Elem::f32;
    c.wall = mdl::WallMode::one_step;
    c.flavours = {mdl::Flavour::lean, mdl::Flavour::writing};
    c.block = lat == "d2q9" ? mdl::BlockGeometry{{12, 10, 1}, {false, false, false}, 0} : mdl::BlockGeometry{{8, 6, 4}, {false, false, false}, 0};
    c.derived_outputs = {"rho", "u"};
    c.params["omega"] = mdl::ParamValue{{1.7}, false};
    c.f16s = mdl::F16sVariant::software;
    return c;
}

std::uint64_t fnv1a(const std::string& s) {
    std::uint64_t h = 0xcbf29ce484222325ull;
    for (const char ch : s) {
        h ^= static_cast<unsigned char>(ch);
        h *= 0x100000001b3ull;
    }
    return h;
}

std::string hex(std::uint64_t h) {
    char b[32];
    std::snprintf(b, sizeof(b), "0x%016llx", static_cast<unsigned long long>(h));
    return b;
}

std::map<std::string, std::string> read_pins() {
    std::map<std::string, std::string> m;
    std::ifstream in(std::string(TURBOLBM_SOURCE_DIR) + "/tests/data/perf_fwall/pins_aef46aa.txt");
    std::string line;
    while (std::getline(in, line)) {
        if (line.empty() || line[0] == '#') continue;
        std::istringstream ls(line);
        std::string k, v;
        ls >> k >> v;
        m[k] = v;
    }
    return m;
}

}

TEST_CASE("without observe.force_wall the program text of a force model is the text of aef46aa") {
    mdl::ModuleRegistry reg;
    reg.load_tree(turbolbm_m08::modules_root());
#ifdef _MSC_VER
    char* env = nullptr;
    std::size_t len = 0;
    const bool capture = _dupenv_s(&env, &len, "TURBOLBM_FWALL_CAPTURE") == 0 && env != nullptr;
    std::free(env);
#else
    const bool capture = std::getenv("TURBOLBM_FWALL_CAPTURE") != nullptr;
#endif
    if (capture) {
        for (const Pin& p : pin_rows()) std::printf("%s %s\n", p.label, hex(fnv1a(mdl::assemble(reg, pin_config(p)).text)).c_str());
        return;
    }
    const std::map<std::string, std::string> pins = read_pins();
    REQUIRE(pins.size() == pin_rows().size());
    for (const Pin& p : pin_rows()) {
        INFO(p.label);
        REQUIRE(pins.count(p.label) == 1);
        CHECK(hex(fnv1a(mdl::assemble(reg, pin_config(p)).text)) == pins.at(p.label));
    }
    mdl::ModelConfig with = pin_config(pin_rows().front());
    with.modules.push_back("observe.force_wall");
    CHECK(hex(fnv1a(mdl::assemble(reg, with).text)) != pins.at(pin_rows().front().label));
}
