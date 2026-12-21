#include <algorithm>

#include "base/error.hpp"
#include "model/gen_particles/spread_gather.hpp"
#include "model/gen_particles/particle_step.hpp"
#include "sim/core/blocks_impl.hpp"
#include "sim/lagrangian/particle_set.hpp"

namespace turbolbm::sim {

namespace lag = lagrangian;

namespace {

constexpr std::uint64_t kRecordBytes = 64;

}

lag::E2Geometry BlockGroup::Impl::e2_geometry(std::uint32_t b) const {
    lag::E2Geometry g;
    const domain::PartitionSpec& spec = part->spec();
    for (int a = 0; a < 3; ++a) {
        g.domain[a] = static_cast<std::int32_t>(spec.global[a]);
        g.periodic[a] = spec.periodic[a];
        g.blocks[a] = part->blocks_per_axis()[a];
        g.starts[a].push_back(0);
        for (const std::uint32_t c : spec.cuts[a]) g.starts[a].push_back(static_cast<std::int32_t>(c));
        g.starts[a].push_back(static_cast<std::int32_t>(spec.global[a]));
    }
    g.self = b;
    const int kernel = model::particle_step_options(built[0]->config).kernel;
    g.reach_lo = model::spread_gather_offset_lo(kernel);
    g.reach_hi = model::spread_gather_offset_hi(kernel);
    g.ghosts = particle_gather;
    g.ghosts_before_advection = cfg.fault == ExchangeFault::ghosts_before_advection;
    return g;
}

void BlockGroup::Impl::particle_exchange() {
    const std::size_t nb = drivers.size();
    std::vector<lag::E2Counts> counts(nb);
    for (std::uint32_t b = 0; b < nb; ++b) counts[b] = drivers[b]->particle_set().e2_count(e2_geometry(b));

    std::vector<std::uint64_t> owned_after(nb), ghosts_after(nb);
    for (std::uint32_t b = 0; b < nb; ++b) {
        owned_after[b] = counts[b].kept;
        for (std::uint32_t s = 0; s < nb; ++s) {
            owned_after[b] += counts[s].migrate[b];
            ghosts_after[b] += counts[s].ghost[b];
        }
    }
    bool over = false;
    for (std::uint32_t b = 0; b < nb; ++b) over = over || owned_after[b] + ghosts_after[b] > drivers[b]->particle_set().capacity();
    if (over) {
        std::string text;
        for (std::uint32_t b = 0; b < nb; ++b)
            text += (b != 0 ? "; " : "") + std::string("block ") + std::to_string(b) + ": owned " + std::to_string(owned_after[b]) + ", ghost " + std::to_string(ghosts_after[b]) + ", capacity " +
                    std::to_string(drivers[b]->particle_set().capacity());
        throw Error(ErrorKind::Configuration, "EXT-44: exchange E2: owned plus ghost particles of a block would exceed its capacity (" + text +
                                                  "); no silent loss, no reallocation during the run; raise the parameter capacity");
    }

    std::vector<lag::E2Records> records(nb);
    for (std::uint32_t b = 0; b < nb; ++b) records[b] = drivers[b]->particle_set().e2_extract(counts[b]);

    for (std::uint32_t d = 0; d < nb; ++d) {
        std::vector<lag::ParticleRecord> arrivals;
        std::vector<lag::GhostRecord> ghosts;
        for (std::uint32_t s = 0; s < nb; ++s) {
            arrivals.insert(arrivals.end(), records[s].migrate[d].begin(), records[s].migrate[d].end());
            ghosts.insert(ghosts.end(), records[s].ghost[d].begin(), records[s].ghost[d].end());
        }
        const auto by_id = [](const auto& x, const auto& y) { return x.id < y.id; };
        std::sort(arrivals.begin(), arrivals.end(), by_id);
        std::sort(ghosts.begin(), ghosts.end(), by_id);
        drivers[d]->particle_set().merge_arrivals(arrivals, ghosts);
    }
    for (std::uint32_t b = 0; b < nb; ++b) {
        ++counters[b].points;
        ++counters[b].messages;
        counters[b].bytes += 4ull * (2 * nb + 2);
        for (std::uint32_t d = 0; d < nb; ++d) {
            for (const std::uint32_t n : {counts[b].migrate[d], counts[b].ghost[d]}) {
                if (n == 0) continue;
                ++counters[b].messages;
                counters[b].bytes += kRecordBytes * n;
            }
        }
    }
}

void BlockGroup::Impl::check_particle_health() {
    if (!particles) return;
    for (const auto& d : drivers) d->check_particle_health();
}

}
