#include <doctest/doctest.h>

#include <array>
#include <cstdint>
#include <string>
#include <vector>

#include "pack_rig.hpp"

using namespace turbolbm_m22a;

namespace {

struct LatCase {
    const char* name;
    std::size_t messages_per_block;
};
const std::vector<LatCase>& lattices() {
    static const std::vector<LatCase> v = {{"d2q9", 8}, {"d3q15", 26}, {"d3q19", 18}, {"d3q27", 26}};
    return v;
}

bool also_f16s(const std::string& name) { return name == "d2q9" || name == "d3q27"; }

std::uint64_t seed_of(const std::string& name, md::WallMode m, md::Elem e, unsigned Pn) {
    std::uint64_t s = 20261119ull;
    for (char c : name) s = s * 131u + static_cast<unsigned char>(c);
    return s * 8u + (m == md::WallMode::one_step ? 1u : 0u) * 4u + (e == md::Elem::f16s ? 2u : 0u) + Pn;
}

std::array<std::size_t, 4> combos(const Fixture& f, const Setup& s) {
    std::array<std::size_t, 4> n{};
    for (const CutLink& c : cut_links(f.lay)) {
        const bool Wn = s.st.wall[static_cast<std::size_t>(c.bm)][c.nm] != 0;
        const bool Wg = s.st.wall[static_cast<std::size_t>(c.bm)][c.g] != 0;
        const bool Wp = s.st.wall[static_cast<std::size_t>(c.bp)][c.pl] != 0;
        REQUIRE(Wg == Wp);
        n[(Wn ? 2u : 0u) + (Wg ? 1u : 0u)]++;
    }
    return n;
}

}

TEST_CASE("pack and unpack per link") {
    for (const LatCase& lc : lattices())
        for (const md::Elem elem : {md::Elem::f32, md::Elem::f16s}) {
            if (elem == md::Elem::f16s && !also_f16s(lc.name)) continue;
            for (const md::WallMode mode : {md::WallMode::one_step, md::WallMode::implicit}) {
                Fixture& f = fixture(lc.name, mode, elem);
                for (int i = 1; i < f.lay.lat->q; i += 2)
                    for (int a = 0; a < 3; ++a) REQUIRE(f.lay.lat->c[static_cast<std::size_t>(i + 1)][static_cast<std::size_t>(a)] == -f.lay.lat->c[static_cast<std::size_t>(i)][static_cast<std::size_t>(a)]);
                for (unsigned Pn = 0; Pn < 2; ++Pn) {
                    INFO(f.label() << " next-load parity " << Pn);
                    const Setup s = make_setup(f, seed_of(lc.name, mode, elem, Pn));
                    const std::array<std::size_t, 4> k = combos(f, s);
                    for (std::size_t c = 0; c < 4; ++c) CHECK_MESSAGE(k[c] > 0, "no cut link with local end wall " << (c / 2) << " and ghost end wall " << (c % 2));
                    const Outcome o = run_ddf_exchange(f, s, Pn, Pn, Pn, 7u + Pn);
                    CHECK(o.messages == lc.messages_per_block * static_cast<std::size_t>(f.lay.count()));
                    CHECK(o.entry_total > 0);
                    CHECK(o.message_mismatch == 0);
                    CHECK(o.sentinel_damage == 0);
                    CHECK_MESSAGE(o.slot_mismatch == 0, "first differing slot: block " << o.first_bad_block << " element " << o.first_bad_slot);
                    CHECK(o.changed_by_reference > 0);
                    if (mode == md::WallMode::one_step) CHECK(o.skipped_entries > 0);
                }
            }
        }
}

TEST_CASE("read pack") {
    for (const char* name : {"d2q9", "d3q19", "d3q27"}) {
        Fixture& f = fixture(name, md::WallMode::one_step, md::Elem::f32);
        for (const char* field : {"rho", "u", "celltype"}) {
            INFO(name << " field " << field);
            const FieldOutcome o = run_read_exchange(f, field, 424242u + static_cast<std::uint64_t>(field[0]));
            CHECK(o.messages > 0);
            CHECK(o.ghost_cells > 0);
            CHECK(o.message_mismatch == 0);
            CHECK(o.sentinel_damage == 0);
            CHECK_MESSAGE(o.cell_mismatch == 0, "cells (ghost cells of the receive boxes and all others) that differ from the owner's cell or from the state before");
            CHECK(o.changed_by_reference > 0);
        }
    }
}

TEST_CASE("parity swapped") {
    for (const char* name : {"d2q9", "d3q19"})
        for (const md::WallMode mode : {md::WallMode::one_step, md::WallMode::implicit}) {
            Fixture& f = fixture(name, mode, md::Elem::f32);
            for (unsigned Pn = 0; Pn < 2; ++Pn) {
                INFO(f.label() << " intended next-load parity " << Pn);
                const Setup s = make_setup(f, seed_of(name, mode, md::Elem::f32, Pn));
                const std::vector<CutLink> links = cut_links(f.lay);
                const State right = apply_transfers(f.lay, s.st, links, f.one_step(), Pn);
                const State swapped = apply_transfers(f.lay, s.st, links, f.one_step(), 1u - Pn);
                std::size_t reference_differs = 0;
                for (std::size_t b = 0; b < right.slot.size(); ++b)
                    for (std::size_t i = 0; i < right.slot[b].size(); ++i) reference_differs += right.slot[b][i] != swapped.slot[b][i] ? 1u : 0u;
                CHECK(reference_differs > 0);
                const Outcome unpack_only = run_ddf_exchange(f, s, Pn, Pn, 1u - Pn, 11u);
                CHECK(unpack_only.message_mismatch == 0);
                CHECK(unpack_only.slot_mismatch > 0);
                const Outcome both = run_ddf_exchange(f, s, Pn, 1u - Pn, 1u - Pn, 12u);
                CHECK(both.message_mismatch > 0);
                CHECK(both.slot_mismatch > 0);
                const Outcome ok = run_ddf_exchange(f, s, Pn, Pn, Pn, 13u);
                CHECK(ok.slot_mismatch == 0);
                CHECK(ok.message_mismatch == 0);
            }
        }
}
