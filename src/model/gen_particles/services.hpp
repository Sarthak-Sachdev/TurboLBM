#pragma once

#include <cstdint>
#include <string>
#include <vector>

#include "backend/backend.hpp"

namespace turbolbm::model {

struct ParticleLayout {
    std::uint64_t id, index, offset, force, u_prev, active, kind, valid, total;
};

constexpr ParticleLayout particle_layout(std::uint64_t capacity) {
    ParticleLayout l{};
    l.id = 0;
    l.index = 8 * capacity;
    l.offset = 20 * capacity;
    l.force = 32 * capacity;
    l.u_prev = 44 * capacity;
    l.active = 56 * capacity;
    l.kind = 57 * capacity;
    l.valid = 58 * capacity;
    l.total = (59 * capacity + 7) / 8 * 8;
    return l;
}

inline constexpr std::uint32_t kParticleScanChunk = 64;
inline constexpr std::uint32_t kParticleGroup = 64;

const char* particle_layout_source();
std::string particle_services_source();
std::vector<backend::KernelSignature> particle_services_signatures();

}
