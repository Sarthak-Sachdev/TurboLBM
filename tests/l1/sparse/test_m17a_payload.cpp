#include <doctest/doctest.h>

#include <array>
#include <cstdint>
#include <cstdio>
#include <string>
#include <utility>
#include <vector>

#include "m17a_rig.hpp"
#include "model/registry/sparse.hpp"
#include "../../common/text_util.hpp"

namespace {

using namespace turbolbm_m17a_l1;

using turbolbm::test::lines_of;

std::pair<std::string, int> line_starting(const std::string& text, const std::string& prefix) {
    const std::vector<std::string> ls = lines_of(text);
    for (std::size_t i = 0; i < ls.size(); ++i)
        if (ls[i].rfind(prefix, 0) == 0) return {ls[i], static_cast<int>(i)};
    return {"", -1};
}

long long bytes_per_cell_of_class(const std::string& text, const std::string& name) {
    const auto [line, at] = line_starting(text, "step class " + name + " ");
    if (at < 0) return -1;
    const std::size_t colon = line.find("): ");
    if (colon == std::string::npos) return -1;
    return std::stoll(line.substr(colon + 3));
}

std::uint32_t payload_bits(const std::vector<float>& p, std::size_t entries, std::size_t c, std::size_t e) { return bits_of(p[c * entries + e]); }

}

TEST_CASE("payload") {
    const std::array<std::uint32_t, 3> owned2{24, 20, 1};
    const std::array<std::uint32_t, 3> owned3{12, 10, 8};
    struct Shape {
        const char* lat;
        std::array<std::uint32_t, 3> owned;
    };
    for (const Shape& sh : {Shape{"d2q9", owned2}, Shape{"d3q19", owned3}}) {
        CAPTURE(sh.lat);
        SparseRig rig(sh.lat, sh.owned, true);
        const std::size_t cells = rig.cells();
        const std::uint32_t dim = rig.dim();
        const std::vector<Geo> geos = geometries(sh.lat, sh.owned);
        const Geo& geo = geos.back();
        REQUIRE(geo.name == "random");
        const std::vector<std::uint64_t> list = member_list(sh.lat, sh.owned, geo);
        const std::size_t entries = list.size();
        REQUIRE(entries > 0);
        const Initial init = random_initial(cells, dim, 20261118);

        {
            const std::string text = rig.driver().describe();
            const auto [line, at] = line_starting(text, "sparse: probe ");
            CHECK(at >= 0);
            CHECK(line == "sparse: probe not built");
        }

        rig.load(geo, init);
        {
            const be::TransferStats before = be::test_device().transfer_stats();
            rig.driver().setup();
            const be::TransferStats after = be::test_device().transfer_stats();
            const std::uint64_t ct_bytes = cells * turbolbm::model::elem_bytes(rig.built().registry.celltypes.elem());
            const std::uint64_t u_bytes = static_cast<std::uint64_t>(dim) * cells * 4;
            CHECK(after.to_host_bytes - before.to_host_bytes == ct_bytes + u_bytes);
        }
        CHECK(rig.driver().warnings().empty());

        {
            const std::vector<float> payload = floats_of(rig.driver().read_field("probe"));
            REQUIRE(payload.size() == 3 * entries);
            std::size_t bad = 0;
            for (std::size_t e = 0; e < entries; ++e)
                for (std::size_t c = 0; c < 3; ++c) {
                    const std::uint32_t want = c < dim ? bits_of(init.u[c * cells + list[e]]) : 0u;
                    if (payload_bits(payload, entries, c, e) != want) ++bad;
                }
            CHECK(bad == 0);
        }

        {
            const std::string text = rig.driver().describe();
            const auto [fields, fat] = line_starting(text, "fields:");
            const auto [line, at] = line_starting(text, "sparse: probe ");
            REQUIRE(fat >= 0);
            REQUIRE(at >= 0);
            CHECK(at == fat + 1);
            const turbolbm::model::SparseBytes b = turbolbm::model::sparse_bytes(entries, 3, turbolbm::model::Elem::f32, false);
            char pct[32];
            std::snprintf(pct, sizeof pct, "%.2f", 100.0 * static_cast<double>(entries) / static_cast<double>(cells));
            const std::string want = "sparse: probe " + std::to_string(entries) + " entries, " + std::to_string(b.payload + b.list + b.table) +
                                     " bytes (payload " + std::to_string(b.payload) + ", list " + std::to_string(b.list) + ", table " + std::to_string(b.table) +
                                     "), lookups " + pct + " % of cells";
            CHECK(line == want);
            CHECK(fields.find("probe 0") != std::string::npos);
        }

        {
            std::vector<float> pattern(3 * entries);
            for (std::size_t i = 0; i < pattern.size(); ++i) pattern[i] = 0.25f * static_cast<float>(i) - 3.0f;
            CHECK_NOTHROW(rig.driver().write_field("probe", bytes_of(pattern)));
            const std::vector<float> back = floats_of(rig.driver().read_field("probe"));
            CHECK(back.size() == pattern.size());
            std::size_t bad = 0;
            for (std::size_t i = 0; i < pattern.size() && i < back.size(); ++i) bad += bits_of(back[i]) != bits_of(pattern[i]) ? 1u : 0u;
            CHECK(bad == 0);
            std::vector<float> longer = pattern;
            longer.push_back(0.0f);
            CHECK_THROWS_AS(rig.driver().write_field("probe", bytes_of(longer)), turbolbm::Error);
        }

        rig.load(geo, init);
        rig.driver().setup();
        rig.driver().run(1, "writing");
        {
            const std::vector<float> u = floats_of(rig.driver().read_field("u"));
            const std::vector<float> payload = floats_of(rig.driver().read_field("probe"));
            REQUIRE(u.size() == dim * cells);
            REQUIRE(payload.size() == 3 * entries);
            std::size_t bad = 0, differs_from_u0 = 0;
            for (std::size_t e = 0; e < entries; ++e)
                for (std::size_t c = 0; c < dim; ++c) {
                    bad += payload_bits(payload, entries, c, e) != bits_of(u[c * cells + list[e]]) ? 1u : 0u;
                    differs_from_u0 += payload_bits(payload, entries, c, e) != bits_of(init.u[c * cells + list[e]]) ? 1u : 0u;
                }
            CHECK(bad == 0);
            CHECK(differs_from_u0 > 0);

            rig.driver().run(1, "lean");
            rig.driver().run(1, "writing");
            const std::vector<float> u3 = floats_of(rig.driver().read_field("u"));
            const std::vector<float> p3 = floats_of(rig.driver().read_field("probe"));
            std::size_t bad3 = 0;
            for (std::size_t e = 0; e < entries; ++e)
                for (std::size_t c = 0; c < dim; ++c) bad3 += payload_bits(p3, entries, c, e) != bits_of(u3[c * cells + list[e]]) ? 1u : 0u;
            CHECK(bad3 == 0);

            rig.driver().setup();
            const std::vector<float> p4 = floats_of(rig.driver().read_field("probe"));
            std::size_t bad4 = 0;
            for (std::size_t e = 0; e < entries; ++e)
                for (std::size_t c = 0; c < dim; ++c) bad4 += payload_bits(p4, entries, c, e) != bits_of(u3[c * cells + list[e]]) ? 1u : 0u;
            CHECK(bad4 == 0);
        }
    }
}

TEST_CASE("traffic: a sparse field counts as 0 bytes per cell in describe()") {
    SparseRig with("d2q9", {24, 20, 1}, false, true);
    SparseRig plain("d2q9", {24, 20, 1}, false, false);
    const long long a = bytes_per_cell_of_class(with.driver().describe(), "writing");
    const long long b = bytes_per_cell_of_class(plain.driver().describe(), "writing");
    REQUIRE(a > 0);
    REQUIRE(b > 0);
    CHECK(a == b + 4);
    CHECK(bytes_per_cell_of_class(with.driver().describe(), "lean") == bytes_per_cell_of_class(plain.driver().describe(), "lean"));
}
