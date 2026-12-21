#include "model/free_surface/refusals.hpp"

#include <algorithm>
#include <string>

#include "base/error.hpp"

namespace turbolbm::model {

void check_free_surface_refusals(const ActiveSet& active, const ModelConfig& cfg) {
    const bool enabled = std::any_of(active.modules.begin(), active.modules.end(), [](const Module* m) {
        return m->name == "free_surface" || std::find(m->provides.begin(), m->provides.end(), "free_surface") != m->provides.end();
    });
    if (!enabled) return;
    if (cfg.stochastic_rounding)
        throw Error(ErrorKind::Configuration, "the free surface (module 'free_surface') is not supported with stochastic rounding (storage f16s_sr, f16c_sr): its reconstruction predicts the store by round to nearest (FS-50)");
    if (!cfg.deterministic)
        throw Error(ErrorKind::Configuration, "FS-57: the free surface (module 'free_surface') is not supported with the option 'deterministic' = false: the mass bookkeeping of a fluid cell needs the density sum of pass P0 "
                                              "bit-equal to the density of the collision, which relaxed floating-point options do not keep; set 'deterministic' = true or disable 'free_surface'");
}

}
