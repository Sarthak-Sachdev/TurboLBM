#pragma once

#include <array>
#include <cstdint>
#include <functional>
#include <span>
#include <vector>

#include "sim/lagrangian/particle_set.hpp"

namespace turbolbm::sim::api {

class ParticleOps {
public:
    using Owner = std::function<std::size_t(const std::array<std::int32_t, 3>& index)>;
    ParticleOps(std::vector<lagrangian::ParticleSet*> sets, Owner owner) : sets_(std::move(sets)), owner_(std::move(owner)) {}

    std::vector<std::uint64_t> create(std::vector<lagrangian::ParticleRecord> records);
    lagrangian::ParticleImage image() const;
    void set_force(std::span<const std::uint64_t> ids, std::span<const std::array<float, 3>> forces);

    std::size_t sampler_open(std::uint32_t slots, lagrangian::SampleSpec spec);
    void sample(std::size_t sampler, std::uint64_t step);
    std::uint32_t pending(std::size_t sampler) const;
    std::vector<lagrangian::SampledStep> flush(std::size_t sampler);
    std::uint32_t capacity() const { return sets_.empty() ? 0u : sets_.front()->capacity(); }

private:
    std::vector<lagrangian::ParticleSet*> sets_;
    Owner owner_;
};

}
