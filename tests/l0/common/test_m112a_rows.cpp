#include <doctest/doctest.h>

#include <array>
#include <cstddef>
#include <cstdio>
#include <set>
#include <string>
#include <tuple>
#include <vector>

#include "../../common/l2_rows.hpp"

using namespace turbolbm_l2;

namespace {

using Pair = std::array<unsigned, 4>;
using Triple = std::array<unsigned, 6>;

std::set<Pair> pairs_of(const std::vector<MatrixRow>& rows) {
    std::set<Pair> s;
    for (const MatrixRow& r : rows) {
        const auto v = levels(r);
        for (unsigned a = 0; a < 7; ++a)
            for (unsigned b = a + 1; b < 7; ++b) s.insert({a, v[a], b, v[b]});
    }
    return s;
}

std::set<Triple> triples_of(const std::vector<MatrixRow>& rows) {
    std::set<Triple> s;
    for (const MatrixRow& r : rows) {
        const auto v = levels(r);
        for (unsigned a = 0; a < 7; ++a)
            for (unsigned b = a + 1; b < 7; ++b)
                for (unsigned c = b + 1; c < 7; ++c) s.insert({a, v[a], b, v[b], c, v[c]});
    }
    return s;
}

}

TEST_CASE("row tables cover the factor pairs and triples") {
    const std::vector<MatrixRow> product = full_product();
    const std::set<Pair> required_pairs = pairs_of(product);
    const std::set<Triple> required_triples = triples_of(product);

    SUBCASE("the seven-factor product") {
        CHECK(product.size() == 1368);
        CHECK(required_pairs.size() == 200);
        CHECK(required_triples.size() == 973);
    }

    SUBCASE("the covering set P01-P21") {
        const std::vector<MatrixRow> rows = covering_rows();
        REQUIRE(rows.size() == 21);
        for (std::size_t i = 0; i < rows.size(); ++i) {
            char id[8];
            std::snprintf(id, sizeof id, "P%02u", static_cast<unsigned>(i + 1));
            CHECK(rows[i].id == id);
            CHECK_MESSAGE(valid(rows[i]), label(rows[i]));
        }
        const std::set<Pair> have = pairs_of(rows);
        std::size_t missing = 0;
        for (const Pair& p : required_pairs)
            if (!have.count(p)) ++missing;
        CHECK(missing == 0);
        CHECK(have.size() == 200);

        const char* const expect[21] = {
            "P01 d2q9 srt f32 one_step plain none none",
            "P02 d2q9 trt f16s implicit mw_ref uniform les",
            "P03 d3q15 mrt f16c implicit mw_local field none",
            "P04 d3q19 srt f16s one_step pr_ref field les",
            "P05 d3q27 trt f16c one_step pr_local none les",
            "P06 d3q19 mrt f32 one_step mw_ref uniform none",
            "P07 d3q15 trt f32 implicit plain field les",
            "P08 d3q27 srt f16s implicit mw_local none none",
            "P09 d3q15 srt f16s one_step pr_local uniform none",
            "P10 d2q9 trt f16c one_step pr_ref uniform none",
            "P11 d3q19 srt f16c implicit mw_ref none none",
            "P12 d3q19 trt f32 one_step mw_local uniform les",
            "P13 d2q9 mrt f32 one_step pr_local field none",
            "P14 d3q15 mrt f32 one_step pr_ref none none",
            "P15 d3q19 mrt f16s one_step plain uniform none",
            "P16 d3q27 srt f32 one_step mw_ref field none",
            "P17 d3q27 srt f16c one_step plain uniform none",
            "P18 d2q9 srt f32 one_step mw_local none none",
            "P19 d3q15 srt f32 one_step mw_ref none none",
            "P20 d3q19 srt f32 one_step pr_local none none",
            "P21 d3q27 srt f32 one_step pr_ref none none",
        };
        for (std::size_t i = 0; i < 21; ++i) CHECK(label(rows[i]) == expect[i]);
    }

    SUBCASE("negative control: without P21 a pair is uncovered") {
        std::vector<MatrixRow> rows = covering_rows();
        rows.pop_back();
        const std::set<Pair> have = pairs_of(rows);
        std::size_t missing = 0;
        for (const Pair& p : required_pairs)
            if (!have.count(p)) ++missing;
        CHECK(missing >= 1);
    }

    SUBCASE("the gate product M001-M264") {
        const std::vector<MatrixRow> rows = matrix_rows();
        REQUIRE(rows.size() == 264);
        std::set<std::tuple<unsigned, unsigned, unsigned, unsigned, unsigned>> primary;
        for (std::size_t i = 0; i < rows.size(); ++i) {
            char id[8];
            std::snprintf(id, sizeof id, "M%03u", static_cast<unsigned>(i + 1));
            CHECK(rows[i].id == id);
            CHECK_MESSAGE(valid(rows[i]), label(rows[i]));
            const auto v = levels(rows[i]);
            primary.insert({v[0], v[1], v[2], v[3], v[4]});
        }
        CHECK(primary.size() == 264);
        CHECK(pairs_of(rows).size() == 200);
        const std::set<Triple> have = triples_of(rows);
        std::size_t missing = 0;
        for (const Triple& t : required_triples)
            if (!have.count(t)) ++missing;
        CHECK(missing == 0);
        CHECK(have.size() == 973);
        CHECK(label(rows[0]) == "M001 d2q9 srt f32 one_step plain none none");
        CHECK(label(rows[1]) == "M002 d2q9 srt f32 one_step mw_ref uniform none");
        CHECK(label(rows[136]) == "M137 d3q15 mrt f16c one_step plain field none");
        CHECK(label(rows[263]) == "M264 d3q27 trt f16c implicit mw_local uniform none");
        for (const MatrixRow& r : rows)
            if (r.op == Op::mrt) {
                CHECK(r.extra == Extra::none);
                CHECK(r.lat != Lat::d3q27);
            }
    }

    SUBCASE("select_rows") {
        const std::vector<MatrixRow> sel = select_rows(covering_rows(), "P04;P01");
        REQUIRE(sel.size() == 2);
        CHECK(sel[0].id == "P01");
        CHECK(sel[1].id == "P04");
        CHECK(select_rows(covering_rows(), "").size() == 21);
        CHECK(select_rows(matrix_rows(), "M264").size() == 1);
        CHECK(select_rows(covering_rows(), "M001").empty());
    }
}
