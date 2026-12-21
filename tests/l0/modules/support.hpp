#pragma once

#include <ostream>

#include <doctest/doctest.h>

#include <filesystem>
#include <fstream>
#include <iterator>
#include <string>

#include "model/modules/errors.hpp"
#include "model/modules/manifest.hpp"
#include "model/modules/registry.hpp"

namespace turbolbm_test {

inline std::filesystem::path manifests_dir() {
    return std::filesystem::path(TURBOLBM_SOURCE_DIR) / "tests" / "data" / "manifests";
}

inline std::string read_file(const std::filesystem::path& p) {
    std::ifstream in(p, std::ios::binary);
    REQUIRE_MESSAGE(in.good(), "cannot open " << p.string());
    return std::string(std::istreambuf_iterator<char>(in), std::istreambuf_iterator<char>());
}

template <class F>
turbolbm::model::AssemblyError expect_error(F&& f) {
    try {
        f();
    } catch (const turbolbm::model::AssemblyError& e) {
        return e;
    } catch (...) {
        FAIL("threw something other than AssemblyError");
    }
    FAIL("expected an AssemblyError, none thrown");
    return turbolbm::model::AssemblyError(turbolbm::model::ErrorCode::E_MANIFEST, "", "", {}, "");
}

inline bool contains(const std::string& hay, const std::string& needle) {
    return hay.find(needle) != std::string::npos;
}

inline turbolbm::model::Module make_module(const std::string& name, std::vector<std::string> requires_ = {},
                                       std::vector<std::string> conflicts = {},
                                       std::vector<std::string> provides = {}) {
    turbolbm::model::Module m;
    m.name = name;
    m.requires_ = std::move(requires_);
    m.conflicts = std::move(conflicts);
    m.provides = std::move(provides);
    return m;
}

inline turbolbm::model::FragmentDecl make_fragment(const std::string& module, const std::string& stem,
                                               turbolbm::model::Stage stage, const std::string& set = "f",
                                               std::optional<std::string> when = std::nullopt) {
    turbolbm::model::FragmentDecl f;
    f.id = module + "/" + stem;
    f.stage = stage;
    f.set = set;
    f.when = std::move(when);
    return f;
}

}
