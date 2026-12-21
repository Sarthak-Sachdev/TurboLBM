#pragma once

#include <cstdint>
#include <span>
#include <vector>

#include "model/modules/manifest.hpp"

namespace turbolbm::model {

inline constexpr std::uint32_t kSparseMul32 = 2654435769u;
inline constexpr std::uint64_t kSparseMul64 = 11400714819323198485ull;

std::uint64_t sparse_empty_key(bool index64);
std::uint64_t sparse_first_slot(std::uint64_t key, std::uint32_t bits, bool index64);

struct SparseTable {
    std::uint32_t bits = 0;
    std::vector<std::uint64_t> keys;
    std::vector<std::uint32_t> values;
};

std::uint32_t sparse_table_bits(std::uint64_t entries, bool index64);

SparseTable build_sparse_table(std::span<const std::uint64_t> cells, bool index64);

std::int64_t sparse_lookup(const SparseTable&, std::uint64_t cell, bool index64, std::uint32_t* probes = nullptr);

struct SparseBytes {
    std::uint64_t payload, list, table;
};
SparseBytes sparse_bytes(std::uint64_t entries, std::uint32_t components, Elem, bool index64);

}
