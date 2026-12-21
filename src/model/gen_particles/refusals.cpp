#include "model/gen_particles/refusals.hpp"

#include <algorithm>
#include <string>

#include "base/error.hpp"

namespace turbolbm::model {

namespace {

bool enabled(const ActiveSet& a, const std::string& name) {
    return std::any_of(a.modules.begin(), a.modules.end(), [&](const Module* m) {
        return m->name == name || std::find(m->provides.begin(), m->provides.end(), name) != m->provides.end();
    });
}

}

void check_particle_refusals(const ActiveSet& active, const ModelConfig&) {
    if (!enabled(active, "particles")) return;
    if (enabled(active, "body.moving"))
        throw Error(ErrorKind::Configuration, "EXT-46: particles with moving bodies (module 'body.moving') are not supported in version 1; disable one of 'particles' and 'body.moving'");
    if (enabled(active, "free_surface"))
        throw Error(ErrorKind::Configuration, "EXT-46: particles with a free surface (module 'free_surface') are not supported in version 1; disable one of 'particles' and 'free_surface'");
}

}
