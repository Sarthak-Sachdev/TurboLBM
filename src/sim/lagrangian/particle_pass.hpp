#pragma once

#include <array>
#include <cstdint>
#include <memory>
#include <span>

#include "backend/backend.hpp"
#include "sim/lagrangian/particle_set.hpp"

namespace turbolbm::sim::lagrangian {

enum class InterpKernel : int { phi2 = 0, phi3 = 1, phi4 = 2, phi4p = 3 };
enum class Integrator : int { euler = 0, adams_bashforth = 1 };
enum class CellClass : std::uint8_t { fluid = 0, wall = 1, moving_wall = 2, equilibrium = 3, pressure = 4 };

inline constexpr std::uint8_t kKindTracer = 0, kKindForceCarrying = 1;

inline constexpr int kLostForceScale = 62;

struct PassDomain {
    std::array<std::uint32_t, 3> shape;
    std::array<bool, 3> periodic;
};

class ParticlePass {
public:
    ParticlePass(backend::Device& device, ParticleSet& set, const PassDomain& domain, InterpKernel kernel, Integrator integrator);
    ~ParticlePass();
    ParticlePass(const ParticlePass&) = delete;
    ParticlePass& operator=(const ParticlePass&) = delete;

    void set_fields(std::span<const float> u, std::span<const CellClass> classes);

    void step();

    std::uint64_t steps_done() const;

    void check_health();

private:
    struct Impl;
    std::unique_ptr<Impl> p_;
};

}
