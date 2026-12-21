#include "model/registry/sparse.hpp"

#include <string>

#include "base/error.hpp"
#include "model/registry/registry.hpp"

namespace turbolbm::model {

std::uint64_t sparse_empty_key(bool index64) { return index64 ? 0xFFFFFFFFFFFFFFFFull : 0xFFFFFFFFull; }

std::uint64_t sparse_first_slot(std::uint64_t key, std::uint32_t bits, bool index64) {
    if (index64) return (key * kSparseMul64) >> (64u - bits);
    return static_cast<std::uint32_t>(static_cast<std::uint32_t>(key) * kSparseMul32) >> (32u - bits);
}

std::uint32_t sparse_table_bits(std::uint64_t entries, bool index64) {
    if (entries == 0) return 0;
    if (index64 ? entries >= (std::uint64_t{1} << 31) : entries > (std::uint64_t{1} << 30))
        throw Error(ErrorKind::InvalidArgument, "a sparse list of " + std::to_string(entries) + " entries is too long for " + (index64 ? "64" : "32") + "-bit indices");
    std::uint32_t m = 1;
    while ((std::uint64_t{1} << m) < 2 * entries) ++m;
    return m;
}

SparseTable build_sparse_table(std::span<const std::uint64_t> cells, bool index64) {
    const std::uint64_t empty = sparse_empty_key(index64);
    const std::uint32_t m = sparse_table_bits(cells.size(), index64);
    for (std::size_t e = 0; e < cells.size(); ++e) {
        if (cells[e] >= empty)
            throw Error(ErrorKind::InvalidArgument, "sparse list: cell " + std::to_string(cells[e]) + " is not below the empty key of the index width");
        if (e > 0 && cells[e] <= cells[e - 1])
            throw Error(ErrorKind::InvalidArgument, "sparse list: cells must be strictly ascending");
    }
    SparseTable t;
    if (cells.empty()) return t;
    t.bits = m;
    const std::uint64_t slots = std::uint64_t{1} << m, mask = slots - 1;
    t.keys.assign(slots, empty);
    t.values.assign(slots, 0u);
    for (std::size_t e = 0; e < cells.size(); ++e) {
        std::uint64_t i = sparse_first_slot(cells[e], m, index64);
        while (t.keys[i] != empty) i = (i + 1) & mask;
        t.keys[i] = cells[e];
        t.values[i] = static_cast<std::uint32_t>(e);
    }
    return t;
}

std::int64_t sparse_lookup(const SparseTable& t, std::uint64_t cell, bool index64, std::uint32_t* probes) {
    std::uint32_t n = 0;
    std::int64_t result = -1;
    if (t.bits != 0) {
        const std::uint64_t empty = sparse_empty_key(index64);
        const std::uint64_t mask = (std::uint64_t{1} << t.bits) - 1;
        if (!index64) cell &= 0xFFFFFFFFull;
        std::uint64_t i = sparse_first_slot(cell, t.bits, index64);
        for (std::uint64_t p = 0; p <= mask; ++p) {
            ++n;
            const std::uint64_t s = t.keys[i];
            if (s == cell) { result = static_cast<std::int64_t>(t.values[i]); break; }
            if (s == empty) break;
            i = (i + 1) & mask;
        }
    }
    if (probes != nullptr) *probes = n;
    return result;
}

SparseBytes sparse_bytes(std::uint64_t entries, std::uint32_t components, Elem elem, bool index64) {
    SparseBytes b{0, 0, 0};
    if (entries == 0) return b;
    const std::uint64_t idx = index64 ? 8 : 4;
    const std::uint32_t m = sparse_table_bits(entries, index64);
    b.payload = entries * components * elem_bytes(elem);
    b.list = entries * idx;
    b.table = (std::uint64_t{1} << m) * (idx + 4);
    return b;
}

}
