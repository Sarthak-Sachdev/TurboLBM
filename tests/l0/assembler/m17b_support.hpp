#pragma once

#include <array>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <random>
#include <string>
#include <utility>
#include <vector>

#include "../modules_core/modules_root.hpp"
#include "model/assembler/assembler.hpp"
#include "model/model.hpp"
#include "model/modules/errors.hpp"
#include "model/modules/manifest.hpp"
#include "model/modules/registry.hpp"
#include "../../common/text_util.hpp"

namespace turbolbm_m17b {

namespace md = turbolbm::model;
namespace fs = std::filesystem;

inline bool has(const std::string& hay, const std::string& needle) { return hay.find(needle) != std::string::npos; }

using turbolbm::test::count_of;
using turbolbm::test::trim;
using turbolbm::test::split_lines;
using turbolbm::test::fnv1a64;

inline std::size_t find_line(const std::vector<std::string>& lines, const std::string& what, std::size_t from = 0) {
    for (std::size_t i = from; i < lines.size(); ++i)
        if (trim(lines[i]) == what) return i;
    return lines.size();
}

inline std::string kernel_text(const md::ProgramSource& ps, const std::string& name) {
    const std::string key = "KERNEL void " + name + "(";
    const std::size_t a = ps.text.find(key);
    if (a == std::string::npos) return {};
    const std::size_t b = ps.text.find("KERNEL void ", a + key.size());
    return ps.text.substr(a, b == std::string::npos ? std::string::npos : b - a);
}

class ParsedModule {
public:
    ParsedModule(const std::string& toml, const std::vector<std::pair<std::string, std::string>>& files) {
        std::random_device rd;
        dir_ = fs::temp_directory_path() / ("turbolbm-m17b-module-" + std::to_string(rd()) + std::to_string(rd()));
        fs::create_directories(dir_);
        std::ofstream(dir_ / "module.toml", std::ios::binary) << toml;
        for (const auto& [name, text] : files) std::ofstream(dir_ / name, std::ios::binary) << text;
        module = md::parse_manifest(dir_ / "module.toml");
    }
    ~ParsedModule() {
        std::error_code ec;
        fs::remove_all(dir_, ec);
    }
    ParsedModule(const ParsedModule&) = delete;
    ParsedModule& operator=(const ParsedModule&) = delete;
    md::Module module;

private:
    fs::path dir_;
};

inline std::string observe_toml(const std::string& name, const std::string& reads, const std::string& flavours = "", const std::string& writes = "") {
    std::string t = "[module]\nname = \"" + name + "\"\n\n[[fragment]]\nstage = \"observe\"\nset = \"f\"\nfile = \"frag.clh\"\n";
    t += "reads = [" + reads + "]\n";
    if (!writes.empty()) t += "writes = [" + writes + "]\n";
    if (!flavours.empty()) t += "flavours = [" + flavours + "]\n";
    return t;
}

struct Lat {
    const char* module;
    std::uint32_t q;
    std::uint32_t dim;
    std::array<std::uint32_t, 3> owned;
};
inline const Lat kD2Q9{"lattice.d2q9", 9, 2, {8, 6, 1}};
inline const Lat kD3Q19{"lattice.d3q19", 19, 3, {8, 6, 4}};
inline const Lat kD3Q27{"lattice.d3q27", 27, 3, {8, 6, 4}};

inline const std::vector<md::Flavour> kThree = {md::Flavour::lean, md::Flavour::writing, md::Flavour::moments_only};

inline md::ModelConfig config(const Lat& lat, const char* streaming, md::WallMode wall, const std::vector<std::string>& extra = {},
                              const std::vector<md::Flavour>& flavours = kThree) {
    md::ModelConfig c;
    c.modules = {lat.module, streaming, "boundary.wall", "collision.srt", "force.uniform", "output.fields"};
    for (const std::string& m : extra) c.modules.push_back(m);
    c.storage["f"] = md::Elem::f32;
    c.wall = wall;
    c.flavours = flavours;
    c.block = md::BlockGeometry{lat.owned, {false, false, false}, 0};
    c.derived_outputs = {"rho", "u"};
    c.params["omega"] = md::ParamValue{{1.7}, false};
    c.f16s = md::F16sVariant::software;
    return c;
}

inline md::ModuleRegistry registry_with(const std::vector<const md::Module*>& extra = {}) {
    md::ModuleRegistry reg;
    reg.load_tree(turbolbm_m08::modules_root());
    for (const md::Module* m : extra) reg.add(*m);
    return reg;
}

inline const char* wall_name(md::WallMode w) { return w == md::WallMode::one_step ? "one_step" : "implicit"; }

}
