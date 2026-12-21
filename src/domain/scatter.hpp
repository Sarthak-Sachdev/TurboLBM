#pragma once

#include <cstddef>
#include <cstdint>
#include <span>
#include <vector>

#include "domain/partition.hpp"

namespace turbolbm::domain {

std::vector<std::byte> scatter(const Partition&, std::uint32_t block, std::span<const std::byte> global, std::uint32_t elem_bytes,
                               std::uint32_t components, std::span<const std::byte> beyond);

void gather(const Partition&, std::uint32_t block, std::span<const std::byte> local, std::span<std::byte> global, std::uint32_t elem_bytes,
            std::uint32_t components);

}
