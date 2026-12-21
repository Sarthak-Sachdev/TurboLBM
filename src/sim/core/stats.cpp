#include "sim/core/driver.hpp"

namespace turbolbm::sim {

double RunStats::mlups() const {
    if (wall_seconds <= 0.0) return 0.0;
    return static_cast<double>(cells) * static_cast<double>(steps) / wall_seconds / 1.0e6;
}

double RunStats::host_fraction() const {
    if (wall_seconds <= 0.0) return 0.0;
    return host_seconds / wall_seconds;
}

}
