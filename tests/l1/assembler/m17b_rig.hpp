#pragma once

#include <array>
#include <bit>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <random>
#include <string>
#include <utility>
#include <vector>

#include <doctest/doctest.h>

#include "sim_core/m12b_rig.hpp"

namespace turbolbm_m17b {

namespace fs = std::filesystem;
namespace be = turbolbm::backend;
namespace md = turbolbm::model;
namespace sm = turbolbm::sim;

class ParsedModule {
public:
    ParsedModule(const std::string& toml, const std::vector<std::pair<std::string, std::string>>& files) {
        std::random_device rd;
        dir_ = fs::temp_directory_path() / ("turbolbm-m17b-l1-module-" + std::to_string(rd()) + std::to_string(rd()));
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

struct Rig {
    sm::BuiltModel built;
    sm::Driver drv;
    Rig(const md::ModuleRegistry& reg, const md::ModelConfig& cfg)
        : built(sm::build_model(be::test_device(), reg, cfg)),
          drv(be::test_device(), built, turbolbm_m12b::computed_schedule(reg, built), turbolbm_m12b::Rig::options(sm::ReadPolicy::automatic)) {}
};

inline std::vector<std::byte> bytes_of_floats(const std::vector<float>& v) {
    std::vector<std::byte> b(v.size() * sizeof(float));
    std::memcpy(b.data(), v.data(), b.size());
    return b;
}
inline std::vector<float> floats_of_bytes(const std::vector<std::byte>& b) {
    std::vector<float> v(b.size() / sizeof(float));
    std::memcpy(v.data(), b.data(), v.size() * sizeof(float));
    return v;
}
inline std::uint32_t bits_of(float f) { return std::bit_cast<std::uint32_t>(f); }

}
