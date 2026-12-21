#pragma once

#include <array>
#include <cstdint>
#include <optional>
#include <span>
#include <vector>

namespace turbolbm::domain {

using Offset = std::array<int, 3>;

int offset_code(const Offset&);

struct PartitionSpec {
    std::array<std::uint32_t, 3> global{};
    std::array<std::vector<std::uint32_t>, 3> cuts{};
    std::array<bool, 3> periodic{true, true, true};
    std::uint32_t halo = 1;
    std::uint32_t devices = 1;
    std::vector<std::uint32_t> device_of_block{};
};

struct Block {
    std::uint32_t index = 0;
    std::array<std::uint32_t, 3> coord{}, origin{}, owned{};
    std::array<bool, 3> split{};
    std::uint32_t halo = 0, device = 0;
    std::uint32_t level = 0;
    std::array<std::uint32_t, 3> pad() const;
    std::array<std::uint32_t, 3> padded() const;
    std::uint64_t cells_padded() const;
};

class Partition {
public:
    explicit Partition(PartitionSpec);
    const PartitionSpec& spec() const { return spec_; }
    std::array<std::uint32_t, 3> blocks_per_axis() const { return nb_; }
    std::span<const Block> blocks() const { return blocks_; }
    std::vector<Offset> offsets(std::uint32_t block) const;
    std::optional<std::uint32_t> neighbour(std::uint32_t block, const Offset&) const;
    std::uint32_t owner(const std::array<std::uint32_t, 3>& global_cell) const;
    std::optional<std::array<std::uint32_t, 3>> global_of(std::uint32_t block, std::uint64_t n) const;
    bool is_owned(std::uint32_t block, std::uint64_t n) const;
    std::optional<std::uint64_t> local_owned(std::uint32_t block, const std::array<std::uint32_t, 3>& global_cell) const;

private:
    PartitionSpec spec_;
    std::array<std::uint32_t, 3> nb_{1, 1, 1};
    std::vector<Block> blocks_;
};

PartitionSpec default_partition(std::array<std::uint32_t, 3> global, std::uint32_t devices, std::uint32_t halo);

}
