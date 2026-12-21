#pragma once

#include <ostream>

#include <doctest/doctest.h>

#include <cstdint>
#include <string>
#include <vector>

#include "model/model.hpp"
#include "model/modules/errors.hpp"
#include "model/modules/registry.hpp"
#include "model/registry/celltype.hpp"
#include "model/registry/registry.hpp"

namespace turbolbm_test {

using turbolbm::model::BitGroupRequest;

inline bool contains(const std::string& hay, const std::string& needle) {
    return hay.find(needle) != std::string::npos;
}

template <class F>
turbolbm::model::AssemblyError expect_assembly_error(F&& f) {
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

inline BitGroupRequest group(const std::string& name, std::uint32_t width, std::vector<std::string> values,
                             const std::string& module, std::vector<std::string> wall_like = {},
                             std::vector<std::string> not_updated = {}) {
    BitGroupRequest r;
    r.name = name;
    r.width = width;
    r.values = std::move(values);
    r.wall_like = std::move(wall_like);
    r.not_updated = std::move(not_updated);
    r.module = module;
    return r;
}

inline BitGroupRequest kind_group(const std::string& module = "boundary.wall") {
    return group("kind", 3, {"fluid", "wall", "moving_wall", "equilibrium", "pressure"}, module,
                 {"wall", "moving_wall", "pressure"}, {"wall", "moving_wall", "pressure"});
}

inline std::vector<BitGroupRequest> plain_flow_requests() {
    return {
        group("wall_adjacent", 1, {"clear", "set"}, "streaming.inplace"),
        group("user", 2, {"u0", "u1", "u2", "u3"}, "framework"),
        kind_group(),
        group("moving_adjacent", 1, {"clear", "set"}, "force.moving"),
    };
}

inline std::vector<BitGroupRequest> free_surface_requests() {
    auto r = plain_flow_requests();
    r.push_back(group("phase", 2, {"none", "fluid", "interface", "gas"}, "freesurface"));
    r.push_back(group("mark", 2, {"none", "to_fluid", "to_interface", "to_gas"}, "freesurface"));
    return r;
}

inline turbolbm::model::CelltypeLayout allocate(const std::vector<BitGroupRequest>& r) {
    return turbolbm::model::CelltypeLayout::allocate(r);
}

}
