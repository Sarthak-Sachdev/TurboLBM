#pragma once

#include <array>
#include <cstdint>
#include <optional>
#include <span>
#include <string>
#include <variant>
#include <vector>

namespace turbolbm::sim::out {

struct FieldSnapshot {
    std::string name;
    std::uint32_t components = 1;
    std::variant<std::vector<float>, std::vector<std::uint8_t>> soa;
    std::array<int, 3> si_dim{};
};

struct Snapshot {
    std::uint64_t step = 0;
    std::optional<std::uint64_t> valid_time;
    std::array<std::uint32_t, 3> grid{};
    std::array<std::uint32_t, 3> origin_cell{};
    std::uint32_t stride = 1;
    std::optional<std::array<double, 3>> m_kg_s;
    std::vector<FieldSnapshot> fields;
};

Snapshot restrict(const Snapshot& whole, std::array<std::uint32_t, 3> lo, std::array<std::uint32_t, 3> hi, std::uint32_t stride, std::span<const std::string> fields);

}
