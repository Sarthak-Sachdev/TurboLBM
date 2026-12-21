#pragma once

#include <array>
#include <atomic>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <map>
#include <string>
#include <utility>
#include <vector>

#include <doctest/doctest.h>

#include "base/error.hpp"
#include "model/model.hpp"
#include "model/modules/errors.hpp"
#include "model/modules/manifest.hpp"
#include "model/modules/registry.hpp"

#ifdef _MSC_VER
#include <process.h>
#else
#include <unistd.h>
#endif

namespace turbolbm_m17a {

namespace md = turbolbm::model;

class TempTree {
public:
    explicit TempTree(const std::string& tag) {
        static std::atomic<unsigned> counter{0};
#ifdef _MSC_VER
        const long pid = static_cast<long>(_getpid());
#else
        const long pid = static_cast<long>(getpid());
#endif
        root_ = std::filesystem::temp_directory_path() / ("turbolbm_m17a_" + tag + "_" + std::to_string(pid) + "_" + std::to_string(counter++));
        std::filesystem::remove_all(root_);
        std::filesystem::create_directories(root_);
    }
    ~TempTree() {
        std::error_code ec;
        std::filesystem::remove_all(root_, ec);
    }
    TempTree(const TempTree&) = delete;
    TempTree& operator=(const TempTree&) = delete;
    const std::filesystem::path& root() const { return root_; }

private:
    std::filesystem::path root_;
};

inline md::Module write_and_parse(const TempTree& t, const std::string& dir, const std::string& toml,
                                  const std::map<std::string, std::string>& files = {}) {
    const std::filesystem::path d = t.root() / dir;
    std::filesystem::create_directories(d);
    {
        std::ofstream out(d / "module.toml", std::ios::binary);
        out << toml;
    }
    for (const auto& [name, text] : files) {
        std::ofstream out(d / name, std::ios::binary);
        out << text;
    }
    return md::parse_manifest(d / "module.toml");
}

template <class F>
md::AssemblyError expect_assembly_error(F&& f) {
    try {
        f();
    } catch (const md::AssemblyError& e) {
        return e;
    } catch (...) {
        FAIL("threw something other than AssemblyError");
    }
    FAIL("expected an AssemblyError, none thrown");
    return md::AssemblyError(md::ErrorCode::E_MANIFEST, "", "", {}, "");
}

template <class F>
turbolbm::ErrorKind expect_error_kind(F&& f) {
    try {
        f();
    } catch (const turbolbm::Error& e) {
        return e.kind();
    } catch (...) {
        FAIL("threw something other than turbolbm::Error");
    }
    FAIL("expected a turbolbm::Error, none thrown");
    return turbolbm::ErrorKind::Internal;
}

inline constexpr const char* kNearWallRule = R"toml({ class = "kind:fluid", near = "kind:wall", stencil = "lattice(f)" })toml";

inline const std::string kFoundClh = "FIELD_WRITE(found, n, (float)sparse_find(probe, n));\n";

inline std::string sparse_toml() {
    return std::string(R"toml(
[module]
name     = "test.sparse"
requires = ["boundary.wall", "velocity:f"]

[[field]]
name        = "probe"
element     = "f32"
kind        = "sparse(3)"
halo        = "none"
persistence = "checkpointed"
entries     = )toml") + kNearWallRule + R"toml(
initial     = "u"

[[field]]
name         = "found"
element      = "f32"
kind         = "scalar"
mirror       = "mirrored"
persistence  = "derived"
si_exponents = [0, 0, 0, 0]
output       = true

[[fragment]]
stage    = "observe"
set      = "f"
file     = "found.clh"
flavours = ["writing"]
reads    = ["probe"]
writes   = ["found"]
)toml";
}

inline const std::string kCopyClh =
    "if (CELL_KIND(celltype) == KIND_FLUID) {\n"
    "    const int e = sparse_find(probe, n);\n"
    "    if (e >= 0) {\n"
    "        FIELD_WRITE_C(probe, e, 0, f.u[0]);\n"
    "        FIELD_WRITE_C(probe, e, 1, f.u[1]);\n"
    "        FIELD_WRITE_C(probe, e, 2, f.u[2]);\n"
    "    }\n"
    "}\n";

inline std::string copy_toml() {
    return R"toml(
[module]
name     = "test.sparse_copy"
requires = ["test.sparse"]

[[fragment]]
stage    = "observe"
set      = "f"
file     = "copy_u.clh"
flavours = ["lean", "writing"]
after    = ["test.sparse"]
reads    = ["celltype", "f.u"]
writes   = ["probe"]
)toml";
}

inline std::string hostrule_toml() {
    return std::string(R"toml(
[module]
name     = "test.hostrule"
requires = ["boundary.wall", "velocity:f"]

[[celltype]]
name   = "near_wall"
width  = 1
values = ["clear", "set"]
rule   = )toml") + kNearWallRule + R"toml(

[[celltype]]
name   = "near_moving"
width  = 1
values = ["clear", "set"]
rule   = { class = "near_wall:set", near = "kind:moving_wall", stencil = "lattice(f)" }

[[celltype]]
name   = "wall_faces"
width  = 1
values = ["clear", "set"]
rule   = { class = "kind:wall", near = "kind:wall", stencil = "faces" }

[[celltype]]
name   = "wall"
width  = 1
values = ["clear", "set"]
rule   = { class = "kind:wall", near = "kind:fluid", stencil = "lattice(f)" }

[[field]]
name        = "probe"
element     = "f32"
kind        = "sparse(3)"
persistence = "checkpointed"
entries     = )toml" + kNearWallRule + R"toml(
initial     = "u"

[[field]]
name        = "tagged"
element     = "u32"
kind        = "sparse(2)"
persistence = "checkpointed"
entries     = { class = "near_wall:set" }
initial     = "u"

[[field]]
name        = "wallrho"
element     = "f32"
kind        = "sparse(2)"
persistence = "checkpointed"
entries     = { class = "kind:wall" }
initial     = "rho"
)toml";
}

inline std::string selfrule_toml(bool in_class) {
    return std::string(R"toml(
[module]
name     = "test.selfrule"
requires = ["boundary.wall", "velocity:f"]

[[celltype]]
name   = "selfy"
width  = 1
values = ["clear", "set"]
)toml") + (in_class ? R"toml(rule   = { class = "selfy:set", near = "kind:wall", stencil = "lattice(f)" })toml"
                    : R"toml(rule   = { class = "kind:fluid", near = "selfy:set", stencil = "lattice(f)" })toml") + "\n";
}

inline std::string sparse_derived_toml() {
    return std::string(R"toml(
[module]
name     = "test.sparse_derived"
requires = ["boundary.wall", "velocity:f"]

[[field]]
name        = "probe_d"
element     = "f32"
kind        = "sparse(3)"
halo        = "none"
persistence = "derived"
entries     = )toml") + kNearWallRule + R"toml(
initial     = "u"
)toml";
}

inline void add_test_modules(md::ModuleRegistry& reg, const TempTree& t, bool sparse, bool copy, bool hostrule, bool derived = false) {
    if (derived) reg.add(write_and_parse(t, "sparse_derived", sparse_derived_toml()));
    if (sparse) reg.add(write_and_parse(t, "sparse", sparse_toml(), {{"found.clh", kFoundClh}}));
    if (copy) reg.add(write_and_parse(t, "sparse_copy", copy_toml(), {{"copy_u.clh", kCopyClh}}));
    if (hostrule) reg.add(write_and_parse(t, "hostrule", hostrule_toml()));
}

inline md::ModelConfig config(const std::string& lat, std::array<std::uint32_t, 3> owned, const std::vector<std::string>& test_modules,
                              md::WallMode wall = md::WallMode::one_step, md::Elem storage = md::Elem::f32) {
    md::ModelConfig cfg;
    cfg.modules = {"lattice." + lat, "streaming.inplace", "boundary.wall", "collision.srt"};
    for (const std::string& m : test_modules) cfg.modules.push_back(m);
    cfg.modules.push_back("output.fields");
    cfg.storage["f"] = storage;
    cfg.wall = wall;
    cfg.f16s = md::F16sVariant::software;
    cfg.flavours = {md::Flavour::lean, md::Flavour::writing};
    cfg.block = md::BlockGeometry{owned, {false, false, false}, 0};
    cfg.derived_outputs = {"rho", "u"};
    cfg.params["omega"] = md::ParamValue{{1.7}, false};
    return cfg;
}

inline std::vector<std::array<int, 3>> neighbour_offsets(const std::string& lat) {
    std::vector<std::array<int, 3>> v;
    for (int dz = -1; dz <= 1; ++dz)
        for (int dy = -1; dy <= 1; ++dy)
            for (int dx = -1; dx <= 1; ++dx) {
                const int nonzero = (dx != 0) + (dy != 0) + (dz != 0);
                if (nonzero == 0) continue;
                if (lat == "d2q9" && dz != 0) continue;
                if (lat == "d3q19" && nonzero == 3) continue;
                v.push_back({dx, dy, dz});
            }
    return v;
}

inline std::uint64_t wrapped_index(std::array<std::uint32_t, 3> n, int x, int y, int z) {
    const auto wrap = [](int c, std::uint32_t extent) {
        const int e = static_cast<int>(extent);
        return static_cast<std::uint64_t>(((c % e) + e) % e);
    };
    return wrap(x, n[0]) + n[0] * (wrap(y, n[1]) + static_cast<std::uint64_t>(n[1]) * wrap(z, n[2]));
}

}
