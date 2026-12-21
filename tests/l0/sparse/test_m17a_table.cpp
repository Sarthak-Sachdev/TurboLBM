#include <doctest/doctest.h>

#include <cstddef>
#include <cstdint>
#include <set>
#include <span>
#include <vector>

#include "base/error.hpp"
#include "model/registry/sparse.hpp"

using namespace turbolbm::model;

namespace {

constexpr std::uint64_t kEmpty32 = 0xFFFFFFFFull;
constexpr std::uint64_t kEmpty64 = 0xFFFFFFFFFFFFFFFFull;

std::uint64_t first_slot32(std::uint64_t k, std::uint32_t bits) {
    return static_cast<std::uint32_t>(static_cast<std::uint32_t>(k) * 2654435769u) >> (32u - bits);
}
std::uint64_t first_slot64(std::uint64_t k, std::uint32_t bits) {
    return (k * 11400714819323198485ull) >> (64u - bits);
}

template <class F>
turbolbm::ErrorKind error_kind_of(F&& f) {
    try {
        f();
    } catch (const turbolbm::Error& e) {
        return e.kind();
    } catch (...) {
        FAIL("threw something other than turbolbm::Error");
    }
    FAIL("expected a turbolbm::Error, none thrown");
    return turbolbm::ErrorKind::Internal;
}

SparseTable build(const std::vector<std::uint64_t>& cells, bool index64) {
    return build_sparse_table(std::span<const std::uint64_t>(cells.data(), cells.size()), index64);
}

struct Slot {
    std::size_t index;
    std::uint64_t key;
    std::uint32_t value;
};

void check_slots(const SparseTable& t, std::uint32_t bits, bool index64, const std::vector<Slot>& slots) {
    REQUIRE(t.bits == bits);
    REQUIRE(t.keys.size() == (std::size_t{1} << bits));
    REQUIRE(t.values.size() == (std::size_t{1} << bits));
    const std::uint64_t empty = index64 ? kEmpty64 : kEmpty32;
    std::set<std::size_t> listed;
    for (const Slot& s : slots) {
        listed.insert(s.index);
        CHECK(t.keys[s.index] == s.key);
        CHECK(t.values[s.index] == s.value);
    }
    for (std::size_t i = 0; i < t.keys.size(); ++i)
        if (listed.count(i) == 0) CHECK(t.keys[i] == empty);
}

struct Found {
    bool present;
    std::uint32_t probes;
    std::uint32_t value;
};
Found own_lookup(const SparseTable& t, std::uint64_t cell, bool index64) {
    const std::uint64_t empty = index64 ? kEmpty64 : kEmpty32;
    const std::uint64_t mask = (std::uint64_t{1} << t.bits) - 1;
    std::uint64_t i = index64 ? first_slot64(cell, t.bits) : first_slot32(cell, t.bits);
    std::uint32_t probes = 0;
    for (;;) {
        ++probes;
        if (t.keys[i] == cell) return {true, probes, t.values[i]};
        if (t.keys[i] == empty) return {false, probes, 0};
        i = (i + 1) & mask;
    }
}

struct Stats {
    std::uint64_t total = 0;
    std::uint32_t max = 0;
};
Stats check_all_found(const SparseTable& t, const std::vector<std::uint64_t>& cells, bool index64) {
    Stats s;
    Stats prod;
    for (std::size_t e = 0; e < cells.size(); ++e) {
        const Found f = own_lookup(t, cells[e], index64);
        CHECK(f.present);
        CHECK(f.value == e);
        s.total += f.probes;
        if (f.probes > s.max) s.max = f.probes;
        std::uint32_t probes = 0;
        const std::int64_t got = sparse_lookup(t, cells[e], index64, &probes);
        CHECK(got == static_cast<std::int64_t>(e));
        CHECK(probes == f.probes);
        prod.total += probes;
        if (probes > prod.max) prod.max = probes;
    }
    CHECK(prod.total == s.total);
    CHECK(prod.max == s.max);
    return s;
}

}

TEST_CASE("host table, frozen cases: constants, empty key, first slot") {
    CHECK(kSparseMul32 == 2654435769u);
    CHECK(kSparseMul64 == 11400714819323198485ull);
    CHECK(sparse_empty_key(false) == kEmpty32);
    CHECK(sparse_empty_key(true) == kEmpty64);

    CHECK(sparse_first_slot(0, 1, false) == 0);
    CHECK(sparse_first_slot(1, 3, false) == 4);
    CHECK(sparse_first_slot(2, 3, false) == 1);
    CHECK(sparse_first_slot(3, 2, false) == 3);
    CHECK(sparse_first_slot(8, 2, false) == 3);
    CHECK(sparse_first_slot(4294967294ull, 1, false) == 1);
    CHECK(sparse_first_slot(64, 13, false) == 4539);
    CHECK(sparse_first_slot(65, 13, false) == 1410);
    CHECK(sparse_first_slot(62, 13, false) == 2605);
    CHECK(sparse_first_slot(0, 3, true) == 0);
    CHECK(sparse_first_slot(1, 3, true) == 4);
    CHECK(sparse_first_slot(2, 3, true) == 1);
    CHECK(sparse_first_slot((std::uint64_t{1} << 40) + 3, 2, true) == 0);
    CHECK(sparse_first_slot((std::uint64_t{1} << 40) + 4, 2, true) == 3);
    for (const std::uint32_t bits : {1u, 2u, 5u, 13u, 20u, 31u})
        for (const std::uint64_t k : {0ull, 1ull, 7ull, 64ull, 4095ull, 262143ull, 4294967294ull}) {
            CHECK(sparse_first_slot(k, bits, false) == first_slot32(k, bits));
            CHECK(sparse_first_slot(k, bits, true) == first_slot64(k, bits));
        }
}

TEST_CASE("host table, frozen cases: empty list, single entry, key 0, largest index") {
    SUBCASE("{}: no table, -1 without a probe") {
        for (const bool index64 : {false, true}) {
            const SparseTable t = build({}, index64);
            CHECK(t.bits == 0);
            CHECK(t.keys.empty());
            CHECK(t.values.empty());
            std::uint32_t probes = 99;
            CHECK(sparse_lookup(t, 0, index64, &probes) == -1);
            CHECK(probes == 0);
            probes = 99;
            CHECK(sparse_lookup(t, 12345, index64, &probes) == -1);
            CHECK(probes == 0);
            CHECK(sparse_lookup(t, 5, index64) == -1);
        }
    }
    SUBCASE("{0}: bits 1, slot 0 = (0, 0)") {
        for (const bool index64 : {false, true}) {
            const SparseTable t = build({0}, index64);
            check_slots(t, 1, index64, {{0, 0, 0}});
            std::uint32_t probes = 0;
            CHECK(sparse_lookup(t, 0, index64, &probes) == 0);
            CHECK(probes == 1);
            CHECK(sparse_lookup(t, 1, index64, &probes) == -1);
        }
    }
    SUBCASE("{4294967294}: the largest cell index of a 32-bit block, bits 1, slot 1") {
        const SparseTable t = build({4294967294ull}, false);
        check_slots(t, 1, false, {{1, 4294967294ull, 0}});
        CHECK(sparse_lookup(t, 4294967294ull, false) == 0);
        CHECK(sparse_lookup(t, 0, false) == -1);
    }
}

TEST_CASE("host table, frozen cases: {0, 1, 2}, {3, 8}, 64-bit keys") {
    SUBCASE("{0, 1, 2}, 32-bit: bits 3, slots 0 = (0, 0), 1 = (2, 2), 4 = (1, 1)") {
        const SparseTable t = build({0, 1, 2}, false);
        check_slots(t, 3, false, {{0, 0, 0}, {1, 2, 2}, {4, 1, 1}});
        CHECK(sparse_lookup(t, 0, false) == 0);
        CHECK(sparse_lookup(t, 1, false) == 1);
        CHECK(sparse_lookup(t, 2, false) == 2);
        CHECK(sparse_lookup(t, 3, false) == -1);
    }
    SUBCASE("{0, 1, 2}, 64-bit formula: the same slots") {
        const SparseTable t = build({0, 1, 2}, true);
        check_slots(t, 3, true, {{0, 0, 0}, {1, 2, 2}, {4, 1, 1}});
        CHECK(sparse_lookup(t, 2, true) == 2);
    }
    SUBCASE("{3, 8}: bits 2, slot 3 = (3, 0), slot 0 = (8, 1) by wrap") {
        const SparseTable t = build({3, 8}, false);
        check_slots(t, 2, false, {{3, 3, 0}, {0, 8, 1}});
        std::uint32_t probes = 0;
        CHECK(sparse_lookup(t, 3, false, &probes) == 0);
        CHECK(probes == 1);
        CHECK(sparse_lookup(t, 8, false, &probes) == 1);
        CHECK(probes == 2);
        CHECK(sparse_lookup(t, 11, false, &probes) == -1);
        CHECK(probes == 3);
    }
    SUBCASE("64-bit {2^40 + 3, 2^40 + 4}: bits 2, slots 0 and 3") {
        const std::uint64_t a = (std::uint64_t{1} << 40) + 3, b = (std::uint64_t{1} << 40) + 4;
        const SparseTable t = build({a, b}, true);
        check_slots(t, 2, true, {{0, a, 0}, {3, b, 1}});
        CHECK(sparse_lookup(t, a, true) == 0);
        CHECK(sparse_lookup(t, b, true) == 1);
        CHECK(sparse_lookup(t, a + 2, true) == -1);
    }
}

TEST_CASE("host table, frozen cases: full planes of a 64^3 block") {
    SUBCASE("plane along x: x + 64 (1 + 64 z), total probes 12565, max 7") {
        std::vector<std::uint64_t> cells;
        for (std::uint64_t z = 0; z < 64; ++z)
            for (std::uint64_t x = 0; x < 64; ++x) cells.push_back(x + 64 * (1 + 64 * z));
        const SparseTable t = build(cells, false);
        REQUIRE(t.bits == 13);
        CHECK(t.keys[4539] == 64);
        CHECK(t.values[4539] == 0);
        CHECK(first_slot32(64, 13) == 4539);
        CHECK(first_slot32(65, 13) == 1410);
        CHECK(first_slot32(66, 13) == 6473);
        const Stats s = check_all_found(t, cells, false);
        CHECK(s.total == 12565);
        CHECK(s.max == 7);
        std::size_t used = 0;
        for (const std::uint64_t k : t.keys) used += k != kEmpty32 ? 1u : 0u;
        CHECK(used == 4096);

        std::set<std::uint64_t> member(cells.begin(), cells.end());
        std::uint64_t state = 20261118;
        int checked = 0;
        while (checked < 10000) {
            state = state * 6364136223846793005ull + 1442695040888963407ull;
            const std::uint64_t cell = (state >> 33) % 262144;
            if (member.count(cell) != 0) continue;
            CHECK(sparse_lookup(t, cell, false) == -1);
            ++checked;
        }
    }
    SUBCASE("plane across x: 62 + 64 (y + 64 z), total probes 6993, max 3") {
        std::vector<std::uint64_t> cells;
        for (std::uint64_t z = 0; z < 64; ++z)
            for (std::uint64_t y = 0; y < 64; ++y) cells.push_back(62 + 64 * (y + 64 * z));
        const SparseTable t = build(cells, false);
        REQUIRE(t.bits == 13);
        CHECK(t.keys[2605] == 62);
        CHECK(t.values[2605] == 0);
        CHECK(first_slot32(62, 13) == 2605);
        CHECK(first_slot32(126, 13) == 7145);
        CHECK(first_slot32(190, 13) == 3493);
        const Stats s = check_all_found(t, cells, false);
        CHECK(s.total == 6993);
        CHECK(s.max == 3);

        std::set<std::uint64_t> member(cells.begin(), cells.end());
        std::uint64_t state = 77;
        int checked = 0;
        while (checked < 10000) {
            state = state * 6364136223846793005ull + 1442695040888963407ull;
            const std::uint64_t cell = (state >> 33) % 262144;
            if (member.count(cell) != 0) continue;
            CHECK(sparse_lookup(t, cell, false) == -1);
            ++checked;
        }
    }
}

TEST_CASE("host table: the probe loop is bounded by the capacity") {
    SUBCASE("32-bit, 8 slots, every key replaced by 7 (neither the key sought nor the empty key)") {
        SparseTable t = build({0, 1, 2}, false);
        REQUIRE(t.bits == 3);
        for (std::uint64_t& k : t.keys) k = 7;
        std::uint32_t probes = 0;
        CHECK(sparse_lookup(t, 5, false, &probes) == -1);
        CHECK(probes == 8);
        CHECK(sparse_lookup(t, 0, false, &probes) == -1);
        CHECK(probes == 8);
        CHECK(sparse_lookup(t, 7, false, &probes) == static_cast<std::int64_t>(t.values[first_slot32(7, 3)]));
        CHECK(probes == 1);
    }
    SUBCASE("32-bit, 2^13 slots") {
        std::vector<std::uint64_t> cells;
        for (std::uint64_t z = 0; z < 64; ++z)
            for (std::uint64_t x = 0; x < 64; ++x) cells.push_back(x + 64 * (1 + 64 * z));
        SparseTable t = build(cells, false);
        for (std::uint64_t& k : t.keys) k = 123456789;
        std::uint32_t probes = 0;
        CHECK(sparse_lookup(t, 64, false, &probes) == -1);
        CHECK(probes == 8192);
    }
    SUBCASE("64-bit, 4 slots") {
        const std::uint64_t a = (std::uint64_t{1} << 40) + 3, b = (std::uint64_t{1} << 40) + 4;
        SparseTable t = build({a, b}, true);
        REQUIRE(t.bits == 2);
        for (std::uint64_t& k : t.keys) k = (std::uint64_t{1} << 40) + 9;
        std::uint32_t probes = 0;
        CHECK(sparse_lookup(t, a, true, &probes) == -1);
        CHECK(probes == 4);
    }
}

TEST_CASE("host table: invalid lists are refused") {
    const turbolbm::ErrorKind bad = turbolbm::ErrorKind::InvalidArgument;
    CHECK(error_kind_of([&] { (void)build({2, 1}, false); }) == bad);
    CHECK(error_kind_of([&] { (void)build({1, 1}, false); }) == bad);
    CHECK(error_kind_of([&] { (void)build({0, 5, 5, 9}, true); }) == bad);
    CHECK(error_kind_of([&] { (void)build({4294967295ull}, false); }) == bad);
    CHECK(error_kind_of([&] { (void)build({1, 4294967295ull}, false); }) == bad);
    CHECK(error_kind_of([&] { (void)build({4294967296ull}, false); }) == bad);
    CHECK(error_kind_of([&] { (void)build({kEmpty64}, true); }) == bad);
    CHECK_NOTHROW((void)build({4294967295ull}, true));
}

TEST_CASE("host table: sparse_bytes") {
    {
        const SparseBytes b = sparse_bytes(4096, 3, turbolbm::model::Elem::f32, false);
        CHECK(b.payload == 49152);
        CHECK(b.list == 16384);
        CHECK(b.table == 65536);
    }
    {
        const SparseBytes b = sparse_bytes(4096, 3, turbolbm::model::Elem::f32, true);
        CHECK(b.payload == 49152);
        CHECK(b.list == 32768);
        CHECK(b.table == 98304);
    }
    {
        const SparseBytes b = sparse_bytes(1, 1, turbolbm::model::Elem::u32, false);
        CHECK(b.payload == 4);
        CHECK(b.list == 4);
        CHECK(b.table == 16);
    }
    {
        const SparseBytes b = sparse_bytes(3, 2, turbolbm::model::Elem::i32, false);
        CHECK(b.payload == 24);
        CHECK(b.list == 12);
        CHECK(b.table == 64);
    }
    {
        const SparseBytes b = sparse_bytes(0, 3, turbolbm::model::Elem::f32, false);
        CHECK(b.payload == 0);
        CHECK(b.list == 0);
        CHECK(b.table == 0);
    }
}

TEST_CASE("host table, frozen cases: the two planes with 64-bit indices") {
    SUBCASE("cells along x: 12185 probes in total, at most 7") {
        std::vector<std::uint64_t> cells;
        for (std::uint64_t z = 0; z < 64; ++z)
            for (std::uint64_t x = 0; x < 64; ++x) cells.push_back(x + 64 * (1 + 64 * z));
        const SparseTable t = build(cells, true);
        REQUIRE(t.bits == 13);
        const Stats s = check_all_found(t, cells, true);
        CHECK(s.total == 12185);
        CHECK(s.max == 7);
    }
    SUBCASE("cells across x: 7333 probes in total, at most 3") {
        std::vector<std::uint64_t> cells;
        for (std::uint64_t z = 0; z < 64; ++z)
            for (std::uint64_t y = 0; y < 64; ++y) cells.push_back(62 + 64 * (y + 64 * z));
        const SparseTable t = build(cells, true);
        REQUIRE(t.bits == 13);
        const Stats s = check_all_found(t, cells, true);
        CHECK(s.total == 7333);
        CHECK(s.max == 3);
    }
}

TEST_CASE("sparse_table_bits: capacity exponent and the entry limit, no allocation") {
    const turbolbm::ErrorKind bad = turbolbm::ErrorKind::InvalidArgument;
    const std::uint64_t g30 = std::uint64_t{1} << 30, g31 = std::uint64_t{1} << 31;
    for (const bool index64 : {false, true}) {
        CHECK(sparse_table_bits(0, index64) == 0);
        CHECK(sparse_table_bits(1, index64) == 1);
        CHECK(sparse_table_bits(2, index64) == 2);
        CHECK(sparse_table_bits(3, index64) == 3);
        CHECK(sparse_table_bits(4096, index64) == 13);
        CHECK(sparse_table_bits(g30, index64) == 31);
    }
    CHECK(error_kind_of([&] { (void)sparse_table_bits(g30 + 1, false); }) == bad);
    CHECK(error_kind_of([&] { (void)sparse_table_bits(g31, false); }) == bad);
    CHECK(sparse_table_bits(g30 + 1, true) == 32);
    CHECK(sparse_table_bits(g31 - 1, true) == 32);
    CHECK(error_kind_of([&] { (void)sparse_table_bits(g31, true); }) == bad);
}
