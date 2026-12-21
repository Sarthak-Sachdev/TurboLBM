#pragma once

#include <array>
#include <cstdint>
#include <memory>
#include <span>
#include <vector>

#include "backend/backend.hpp"
#include "sim/lagrangian/particle_pass.hpp"
#include "sim/lagrangian/particle_set.hpp"

namespace turbolbm::sim {
class Driver;
}

namespace turbolbm::sim::lagrangian {

struct GatherOptions {
    bool bin_order_reversed = false;
    bool three_bins_phi3 = false;
};

class SpreadGather {
public:
    SpreadGather(backend::Device& device, ParticleSet& set, const PassDomain& domain, InterpKernel kernel, GatherOptions options = {});
    ~SpreadGather();
    SpreadGather(const SpreadGather&) = delete;
    SpreadGather& operator=(const SpreadGather&) = delete;

    void set_classes(std::span<const CellClass> classes);

    void step();

    std::vector<float> read_force_spread() const;

private:
    struct Impl;
    std::unique_ptr<Impl> p_;
};

ParticleSet& particles_of(turbolbm::sim::Driver& driver);

}
