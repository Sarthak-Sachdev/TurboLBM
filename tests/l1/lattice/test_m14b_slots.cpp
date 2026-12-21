#include <doctest/doctest.h>

#include <cstdint>
#include <string>
#include <vector>

#include "lattice/lattice_rig.hpp"
#include "model/gen_streaming/addressing.hpp"
#include "model/gen_streaming/slot_tables.hpp"

using namespace turbolbm_test_lat;

TEST_CASE("store_out, write_in, refile, every lattice") {
    for_every_case([](const LatInfo& l, const LatCase& oc) {
        const turbolbm::Lattice& lat = turbolbm::lattice(l.name);
        const md::SlotTables tables = md::slot_tables(lat);
        const std::uint64_t N = oc.n;
        const std::uint64_t q = static_cast<std::uint64_t>(l.q);

        std::vector<float> val(q * N);
        for (std::uint64_t n = 0; n < N; ++n)
            for (std::uint64_t k = 0; k < q; ++k) val[k * N + n] = static_cast<float>(1 + ((q * n + k + 1140) % 2280));

        std::vector<std::uint32_t> list;
        for (std::uint64_t m = 0; m < N; ++m)
            for (std::uint32_t k = 1; k < static_cast<std::uint32_t>(l.q); k += 2) {
                list.push_back(static_cast<std::uint32_t>(m));
                list.push_back(k);
                list.push_back(static_cast<std::uint32_t>((m + k) % 4));
            }
        REQUIRE(list.size() == 3 * N * ((q - 1) / 2));

        for (const Storage& s : storage_variants()) {
            INFO("lattice " << std::string(l.name) << " case " << oc.group << ", storage " << s.label);
            LatticeRig& rig = rig_for(oc, s);

            {
                rig.upload_celltype(rig.words_for(oc, false));
                rig.upload_pop(raw_array(s, oc.f("raw_init")));
                rig.run_store_out(0);
                CHECK(differing(rig.download_pop(), raw_array(s, oc.f("raw_init_t1"))) == 0);
            }

            for (unsigned p = 0; p < 2; ++p) {
                INFO("write_in parity " << p);
                rig.upload_celltype(rig.words_for(oc, true));
                const std::vector<std::uint32_t> start = raw_array(s, oc.f("raw_fill"));
                rig.upload_pop(start);
                rig.write_in(p, decoded_array(s, val));

                std::vector<std::uint32_t> expected = start;
                for (std::uint64_t n = 0; n < N; ++n)
                    for (std::uint64_t k = 0; k < q; ++k) expected[md::load_address(oc.block, lat, tables, n, static_cast<int>(k), p)] = s.raw(val[k * N + n]);
                CHECK(differing(rig.download_pop(), expected) == 0);

                std::vector<float> loaded(q * N, 0.0f);
                for (std::uint64_t n = 0; n < N; ++n)
                    if (oc.kind[n] == 0)
                        for (std::uint64_t k = 0; k < q; ++k) loaded[k * N + n] = s.decoded(val[k * N + n]);
                CHECK(differing(rig.gather_in(p), loaded) == 0);
            }

            for (unsigned p = 0; p < 2; ++p) {
                INFO("refile parity " << p);
                rig.upload_celltype(rig.words_for(oc, false));
                const std::vector<std::uint32_t> start = raw_array(s, oc.f("raw_fill"));
                rig.upload_pop(start);
                rig.refile(p, list);

                std::vector<std::uint32_t> expected = start;
                if (oc.mode == md::WallMode::one_step) {
                    for (std::size_t i = 0; i < list.size(); i += 3) {
                        const md::SlotCopy c = md::refile_addresses(oc.block, list[i], static_cast<int>(list[i + 1]), p, static_cast<md::RefileChange>(list[i + 2]));
                        expected[c.dst] = start[c.src];
                    }
                    CHECK(differing(expected, start) > 0);
                }
                CHECK(differing(rig.download_pop(), expected) == 0);
            }
        }
    });
}
