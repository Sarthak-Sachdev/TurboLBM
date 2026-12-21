#include <doctest/doctest.h>

#include "support.hpp"

using namespace turbolbm::model;
using namespace turbolbm_test;

namespace {

FieldSpec spec(const std::string& name, Elem e, FieldKind k, std::uint32_t comps = 1, std::uint32_t copies = 1) {
    FieldSpec s;
    s.name = name;
    s.elem = e;
    s.kind = k;
    s.components = comps;
    s.copies = copies;
    s.module = "m";
    return s;
}

FieldRegistry flow(std::uint32_t copies) {
    FieldRegistry r(BlockGeometry{{16, 16, 16}, {false, false, false}, 0});
    r.add(spec("celltype", Elem::u8, FieldKind::scalar));
    r.add(spec("f", Elem::f32, FieldKind::ddf, 19, copies));
    r.add(spec("rho", Elem::f32, FieldKind::scalar));
    r.add(spec("u", Elem::f32, FieldKind::vector, 3));
    return r;
}

constexpr std::uint64_t kOne = 4ull * 19 * 4096;
constexpr std::uint64_t kTwo = 2 * kOne;
constexpr std::uint64_t kBig = 8ull << 30;

std::string refusal(const FieldRegistry& r, std::uint64_t mem, std::uint64_t max_alloc) {
    try {
        r.check_fits(mem, max_alloc);
    } catch (const turbolbm::Error& e) {
        CHECK(e.kind() == turbolbm::ErrorKind::Configuration);
        return e.what();
    }
    return "";
}

bool names_f(const std::string& t) { return contains(t, "'f'") || contains(t, "\"f\"") || contains(t, "buffer f"); }

}

TEST_CASE("two-array: a population buffer of both copies above max_alloc is refused naming its requirement code, the field, its size and the limit") {
    const FieldRegistry two = flow(2);
    REQUIRE(two.buffer_bytes("f") == kOne);
    const std::uint64_t limit = 400000;
    const std::string t = refusal(two, kBig, limit);
    REQUIRE_MESSAGE(!t.empty(), "no refusal: check_fits sized one copy, the driver allocates two in one buffer");
    CHECK(contains(t, "MEM-18"));
    CHECK(names_f(t));
    CHECK(contains(t, std::to_string(kTwo)));
    CHECK(contains(t, std::to_string(limit)));
}

TEST_CASE("two-array: the limit is exact on the two-copy buffer, equal passes and one byte less is refused") {
    const FieldRegistry two = flow(2);
    CHECK_NOTHROW(two.check_fits(kBig, kTwo));
    const std::string t = refusal(two, kBig, kTwo - 1);
    REQUIRE_MESSAGE(!t.empty(), "no refusal at max_alloc = two copies - 1");
    CHECK(contains(t, "MEM-18"));
    CHECK(contains(t, std::to_string(kTwo)));
    CHECK(contains(t, std::to_string(kTwo - 1)));
}

TEST_CASE("in place: the same model with one copy passes under the limit that refuses the two-array model") {
    const std::uint64_t limit = 400000;
    CHECK_NOTHROW(flow(1).check_fits(kBig, limit));
    CHECK_NOTHROW(flow(1).check_fits(kBig, kOne));
    CHECK(!refusal(flow(1), kBig, kOne - 1).empty());
}

TEST_CASE("two-array: a model whose single two-copy buffer fits passes") {
    CHECK_NOTHROW(flow(2).check_fits(kBig, 1ull << 20));
    CHECK_NOTHROW(flow(2).check_fits(kBig, 0));
    CHECK_NOTHROW(flow(2).check_fits(flow(2).footprint_bytes(), kTwo));
}

TEST_CASE("two-array: the footprint counts both copies of the populations and the device-memory check uses it") {
    const FieldRegistry in = flow(1), two = flow(2);
    CHECK(two.footprint_bytes() - in.footprint_bytes() == kOne);
    CHECK(two.bytes_per_cell() - in.bytes_per_cell() == 76);
    CHECK(in.footprint_bytes() == 93ull * 4096);
    CHECK(two.footprint_bytes() == 169ull * 4096);

    const std::uint64_t mem = in.footprint_bytes() + kOne / 2;
    CHECK_NOTHROW(in.check_fits(mem));
    const std::string t = refusal(two, mem, 0);
    REQUIRE(!t.empty());
    CHECK(contains(t, "MEM-18"));
    CHECK(contains(t, std::to_string(two.footprint_bytes())));
    CHECK(contains(t, std::to_string(mem)));
    CHECK_NOTHROW(in.check_fits(mem, 1ull << 20));
    CHECK(!refusal(two, mem, 1ull << 20).empty());
}

TEST_CASE("two-array: the offending buffer is the population field, not the small fields, and a second field is checked on its own copies") {
    FieldRegistry r(BlockGeometry{{16, 16, 16}, {false, false, false}, 0});
    r.add(spec("celltype", Elem::u8, FieldKind::scalar));
    r.add(spec("g", Elem::f32, FieldKind::ddf, 7, 2));
    r.add(spec("population_main", Elem::f32, FieldKind::ddf, 19, 2));
    const std::string t = refusal(r, kBig, 300000);
    REQUIRE(!t.empty());
    CHECK(contains(t, "population_main"));
    CHECK(contains(t, std::to_string(kTwo)));
    CHECK_FALSE(contains(t, "229376"));
}

TEST_CASE("two-array: the memory report shows both copies of the populations") {
    const FieldRegistry in = flow(1), two = flow(2);
    const CelltypeLayout lay = allocate(plain_flow_requests());
    const MemoryReport ri = in.report(lay), rt = two.report(lay);
    REQUIRE(rt.rows.size() == 4);
    CHECK(rt.rows[1].name == "f");
    CHECK(rt.rows[1].copies == 2);
    CHECK(rt.rows[1].bytes_per_cell == 152);
    CHECK(rt.rows[1].bytes == kTwo);
    CHECK(ri.rows[1].copies == 1);
    CHECK(ri.rows[1].bytes == kOne);
    CHECK(rt.bytes - ri.bytes == kOne);
    CHECK(rt.bytes_per_cell - ri.bytes_per_cell == 76);
    const std::string text = rt.text();
    const std::size_t at = text.find("\nf ");
    REQUIRE(at != std::string::npos);
    const std::string line = text.substr(at + 1, text.find('\n', at + 1) - at - 1);
    CHECK(contains(line, " 2 "));
    CHECK(contains(line, std::to_string(kTwo)));
}
