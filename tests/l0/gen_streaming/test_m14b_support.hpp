#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <memory>
#include <string>
#include <vector>

#include "../../common/npz.hpp"
#include "base/error.hpp"
#include "model/assembler/emitter.hpp"
#include "model/assembler/interfaces.hpp"
#include "model/lattice/lattice.hpp"
#include "model/model.hpp"
#include "model/registry/celltype.hpp"
#include "test_b_support.hpp"

namespace turbolbm_test_m14b {

struct LatInfo {
    const char* name;
    int dim;
    int q;
    bool scalar;
    std::array<std::uint32_t, 3> owned;
    bool thin;
};

inline constexpr std::array<LatInfo, 5> kLattices = {{{"d2q5", 2, 5, true, {7, 5, 1}, false},
                                                     {"d2q9", 2, 9, false, {7, 5, 1}, false},
                                                     {"d3q7", 3, 7, true, {5, 4, 3}, false},
                                                     {"d3q15", 3, 15, false, {5, 4, 3}, false},
                                                     {"d3q27", 3, 27, false, {5, 4, 3}, true}}};

inline std::vector<std::string> case_names(const LatInfo& l) {
    std::vector<std::string> v;
    std::vector<std::string> cases{"periodic_nowall", "periodic_walls", "plane_walls"};
    if (l.thin) cases.push_back("thin_walls");
    for (const std::string& c : cases)
        for (const char* m : {"one_step", "implicit"}) v.push_back(c + "_" + m);
    return v;
}

inline bool has_walls(const std::string& group) { return group.rfind("periodic_nowall", 0) != 0; }
inline bool is_one_step(const std::string& group) { return group.size() >= 8 && group.compare(group.size() - 8, 8, "one_step") == 0; }

inline std::string oracle_path(const LatInfo& l) { return std::string(TURBOLBM_SOURCE_DIR "/tests/oracles/streaming_") + l.name + ".npz"; }

inline turbolbm::model::BlockGeometry block(std::array<std::uint32_t, 3> owned, std::array<bool, 3> split = {false, false, false},
                                        std::uint32_t halo = 0) {
    turbolbm::model::BlockGeometry g;
    g.owned = owned;
    g.split = split;
    g.halo = halo;
    return g;
}

inline turbolbm::model::BlockGeometry block_of_case(const turbolbm::test::Npz& npz, const std::string& group) {
    const auto dims = npz.at(group + "__dims").as<std::int32_t>();
    if (dims.size() != 3) throw std::runtime_error("dims of " + group);
    return block({static_cast<std::uint32_t>(dims[0]), static_cast<std::uint32_t>(dims[1]), static_cast<std::uint32_t>(dims[2])});
}

inline std::size_t differing(const std::vector<float>& a, const std::vector<float>& b) {
    if (a.size() != b.size()) return a.size() + b.size() + 1;
    std::size_t d = 0;
    for (std::size_t i = 0; i < a.size(); ++i)
        if (std::memcmp(&a[i], &b[i], sizeof(float)) != 0) ++d;
    return d;
}

template <class F>
bool throws_with(F&& f, turbolbm::ErrorKind kind, const std::string& needle) {
    try {
        f();
    } catch (const turbolbm::Error& e) {
        return e.kind() == kind && std::string(e.what()).find(needle) != std::string::npos;
    } catch (...) {
        return false;
    }
    return false;
}

template <class F>
std::string error_message(F&& f) {
    try {
        f();
    } catch (const turbolbm::Error& e) {
        return e.what();
    } catch (...) {
    }
    return {};
}

struct LCtx {
    turbolbm::model::BlockGeometry geom;
    turbolbm::model::SetDecl set;
    turbolbm::model::CelltypeLayout layout;
    std::unique_ptr<turbolbm::model::IndexEmitter> index;
    turbolbm::model::SetContext sc;

    LCtx(const turbolbm::Lattice& lat, const turbolbm::model::BlockGeometry& block, turbolbm::model::Elem storage, turbolbm::model::WallMode wall)
        : geom(block),
          set{"f", std::string(lat.name), storage, 0.0, {}},
          layout(turbolbm_test_7b::make_layout()),
          index(std::make_unique<turbolbm_test_7b::RigIndexEmitter>(block)),
          sc{set, lat, storage, wall, *index, layout, geom} {}
    LCtx(const LCtx&) = delete;
    LCtx& operator=(const LCtx&) = delete;
};

}
