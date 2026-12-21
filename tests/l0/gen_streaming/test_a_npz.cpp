#include <doctest/doctest.h>

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <initializer_list>
#include <utility>
#include <stdexcept>
#include <string>
#include <vector>

#include "../../common/npz.hpp"

namespace {

using Bytes = std::vector<unsigned char>;

void put(Bytes& b, std::uint64_t v, int n) { for (int i = 0; i < n; ++i) b.push_back(static_cast<unsigned char>(v >> (8 * i))); }
void put(Bytes& b, const std::string& s) { b.insert(b.end(), s.begin(), s.end()); }

Bytes npy(int version, const std::string& descr, const std::string& shape, const Bytes& payload, const std::string& fortran = "False") {
    std::string h = "{'descr': '" + descr + "', 'fortran_order': " + fortran + ", 'shape': " + shape + ", }";
    const std::size_t pre = version == 1 ? 10 : 12;
    while ((pre + h.size() + 1) % 64 != 0) h += ' ';
    h += '\n';
    Bytes b = {0x93, 'N', 'U', 'M', 'P', 'Y', static_cast<unsigned char>(version), 0};
    put(b, h.size(), version == 1 ? 2 : 4);
    put(b, h);
    b.insert(b.end(), payload.begin(), payload.end());
    return b;
}

enum class SizeStyle { plain, zip64 };

Bytes zip(const std::vector<std::pair<std::string, Bytes>>& members, SizeStyle style, unsigned method = 0, unsigned flags = 0) {
    Bytes z;
    for (const auto& [name, data] : members) {
        put(z, 0x04034b50u, 4); put(z, 20, 2); put(z, flags, 2); put(z, method, 2); put(z, 0, 2); put(z, 0x21, 2); put(z, 0, 4);
        if (style == SizeStyle::plain) { put(z, data.size(), 4); put(z, data.size(), 4); }
        else { put(z, 0xFFFFFFFFu, 4); put(z, 0xFFFFFFFFu, 4); }
        put(z, name.size(), 2);
        put(z, style == SizeStyle::plain ? 0 : 20, 2);
        put(z, name);
        if (style == SizeStyle::zip64) { put(z, 1, 2); put(z, 16, 2); put(z, data.size(), 8); put(z, data.size(), 8); }
        z.insert(z.end(), data.begin(), data.end());
    }
    put(z, 0x02014b50u, 4);
    put(z, 0, 16);
    return z;
}

std::filesystem::path write_tmp(const std::string& name, const Bytes& b) {
    const auto dir = std::filesystem::temp_directory_path() / "turbolbm_test_npz";
    std::filesystem::create_directories(dir);
    const auto p = dir / name;
    std::ofstream out(p, std::ios::binary);
    out.write(reinterpret_cast<const char*>(b.data()), static_cast<std::streamsize>(b.size()));
    return p;
}

Bytes floats(std::initializer_list<float> v) {
    Bytes b;
    for (const float f : v) { std::uint32_t u; std::memcpy(&u, &f, 4); put(b, u, 4); }
    return b;
}

template <class F>
std::string runtime_error_text(F&& f) {
    try { f(); } catch (const std::runtime_error& e) { return e.what(); }
    return {};
}

}

TEST_CASE("npz reader: the D3Q19 table oracle (numpy zip64 layout)") {
    const turbolbm::test::Npz npz(TURBOLBM_SOURCE_DIR "/tests/oracles/streaming_d3q19_tables.npz");
    CHECK(npz.names().size() == 8);
    for (const char* n : {"c", "opp", "load_dir", "load_slot", "store_dir", "store_slot", "redir_slot", "redir_test"}) CHECK(npz.has(n));
    CHECK_FALSE(npz.has("c.npy"));
    CHECK_FALSE(npz.has("nothing"));

    const auto& c = npz.at("c");
    CHECK(c.dtype == "<i4");
    REQUIRE(c.shape.size() == 2);
    CHECK(c.shape[0] == 19);
    CHECK(c.shape[1] == 3);
    const auto cv = c.as<std::int32_t>();
    REQUIRE(cv.size() == 57);
    CHECK(cv[3 * 7 + 0] == 1);
    CHECK(cv[3 * 7 + 1] == 1);
    CHECK(cv[3 * 7 + 2] == 0);
    CHECK(cv[3 * 18 + 1] == -1);
    CHECK(cv[3 * 18 + 2] == 1);
    const auto opp = npz.at("opp").as<std::int32_t>();
    CHECK(opp[7] == 8);
    CHECK(opp[8] == 7);
}

TEST_CASE("npz reader: float, uint8, int64 and string members of a case oracle") {
    const turbolbm::test::Npz npz(TURBOLBM_SOURCE_DIR "/tests/oracles/streaming_d3q19_periodic_walls_one_step.npz");
    CHECK(npz.at("mode").str() == "one_step");
    CHECK(npz.at("mode").shape.empty());
    CHECK(npz.at("E").dtype == "<f4");
    const auto E = npz.at("E").as<float>();
    REQUIRE(E.size() == 19 * 120);
    CHECK(E[0] == 1.0f);
    CHECK(E[2 * 120 + 5] == 1.0f + 19.0f * 5 + 2.0f);
    const auto kind = npz.at("kind").as<std::uint8_t>();
    REQUIRE(kind.size() == 120);
    CHECK(std::count(kind.begin(), kind.end(), std::uint8_t{1}) == 19);
    CHECK(npz.has("raw_init_t1_notag"));
    const turbolbm::test::Npz idx(TURBOLBM_SOURCE_DIR "/tests/oracles/streaming_d3q19_index.npz");
    CHECK(idx.at("h0_owned").dtype == "<i8");
    CHECK(idx.at("h0_owned").as<std::int64_t>().size() == 120);
    CHECK(idx.at("h0_h").shape.empty());
    CHECK(idx.at("h0_h").as<std::int32_t>().size() == 1);
}

TEST_CASE("npz reader: as<T> with the wrong dtype throws runtime_error") {
    const turbolbm::test::Npz npz(TURBOLBM_SOURCE_DIR "/tests/oracles/streaming_d3q19_tables.npz");
    CHECK_THROWS_AS((void)npz.at("c").as<float>(), std::runtime_error);
    CHECK_THROWS_AS((void)npz.at("c").as<std::int64_t>(), std::runtime_error);
    CHECK_THROWS_AS((void)npz.at("c").str(), std::runtime_error);
    CHECK_THROWS_AS((void)npz.at("missing"), std::runtime_error);
}

TEST_CASE("npz reader: plain sizes, NPY 1.0 and 2.0, scalar, 1-D and 2-D shapes") {
    const Bytes z = zip({{"a.npy", npy(1, "<f4", "(2, 3)", floats({1, 2, 3, 4, 5, 6}))},
                         {"b.npy", npy(2, "<f4", "(2,)", floats({-1.5f, 8.25f}))},
                         {"s.npy", npy(1, "<f4", "()", floats({7.0f}))}},
                        SizeStyle::plain);
    const turbolbm::test::Npz npz(write_tmp("plain.npz", z));
    REQUIRE(npz.names().size() == 3);
    CHECK(npz.at("a").shape == std::vector<std::uint64_t>{2, 3});
    CHECK(npz.at("a").as<float>() == std::vector<float>{1, 2, 3, 4, 5, 6});
    CHECK(npz.at("b").shape == std::vector<std::uint64_t>{2});
    CHECK(npz.at("b").as<float>() == std::vector<float>{-1.5f, 8.25f});
    CHECK(npz.at("s").shape.empty());
    CHECK(npz.at("s").as<float>() == std::vector<float>{7.0f});
}

TEST_CASE("npz reader: sizes 0xFFFFFFFF are taken from the zip64 extra field") {
    Bytes ints;
    put(ints, 5, 8); put(ints, static_cast<std::uint64_t>(-9), 8);
    Bytes str;
    for (const char ch : std::string("one_step")) put(str, static_cast<unsigned char>(ch), 4);
    const Bytes z = zip({{"i.npy", npy(1, "<i8", "(2,)", ints)}, {"m.npy", npy(1, "<U8", "()", str)}, {"u.npy", npy(1, "|u1", "(3,)", Bytes{1, 2, 3})}},
                        SizeStyle::zip64);
    const turbolbm::test::Npz npz(write_tmp("zip64.npz", z));
    CHECK(npz.at("i").as<std::int64_t>() == std::vector<std::int64_t>{5, -9});
    CHECK(npz.at("m").str() == "one_step");
    CHECK(npz.at("u").as<std::uint8_t>() == std::vector<std::uint8_t>{1, 2, 3});
}

TEST_CASE("npz reader: a short string is read without its NUL padding") {
    Bytes str;
    for (const char ch : std::string("ab")) put(str, static_cast<unsigned char>(ch), 4);
    put(str, 0, 8);
    const Bytes z = zip({{"t.npy", npy(1, "<U4", "()", str)}}, SizeStyle::plain);
    const turbolbm::test::Npz npz(write_tmp("str.npz", z));
    CHECK(npz.at("t").str() == "ab");
}

TEST_CASE("npz reader: unsupported members throw runtime_error naming the member") {
    {
        const Bytes z = zip({{"zz.npy", npy(1, "<f4", "(1,)", floats({1}))}}, SizeStyle::plain, 8);
        const std::string msg = runtime_error_text([&] { turbolbm::test::Npz(write_tmp("deflate.npz", z)); });
        CHECK(msg.find("zz") != std::string::npos);
    }
    {
        const Bytes z = zip({{"dd.npy", npy(1, "<f4", "(1,)", floats({1}))}}, SizeStyle::plain, 0, 8);
        const std::string msg = runtime_error_text([&] { turbolbm::test::Npz(write_tmp("descriptor.npz", z)); });
        CHECK(msg.find("dd") != std::string::npos);
    }
    {
        const Bytes z = zip({{"ff.npy", npy(1, "<f4", "(1,)", floats({1}), "True")}}, SizeStyle::plain);
        const std::string msg = runtime_error_text([&] { turbolbm::test::Npz(write_tmp("fortran.npz", z)); });
        CHECK(msg.find("ff") != std::string::npos);
    }
    {
        const Bytes z = zip({{"dt.npy", npy(1, "<f8", "(1,)", Bytes(8, 0))}}, SizeStyle::plain);
        const std::string msg = runtime_error_text([&] { turbolbm::test::Npz(write_tmp("f8.npz", z)); });
        CHECK(msg.find("dt") != std::string::npos);
    }
    CHECK_THROWS_AS(turbolbm::test::Npz(std::filesystem::path(TURBOLBM_SOURCE_DIR "/tests/oracles/does_not_exist.npz")), std::runtime_error);
}

TEST_CASE("npz reader: malformed shape, bad string dtype and truncated archive throw runtime_error naming the member") {
    const Bytes ok = npy(1, "<f4", "(1,)", floats({1}));
    {
        const Bytes z = zip({{"sh.npy", npy(1, "<f4", "(x,)", floats({1}))}}, SizeStyle::plain);
        const std::string msg = runtime_error_text([&] { turbolbm::test::Npz(write_tmp("shape_nan.npz", z)); });
        CHECK(msg.find("sh") != std::string::npos);
    }
    {
        Bytes bad = npy(1, "<f4", "(1,", floats({1}));
        const Bytes z = zip({{"sp.npy", bad}}, SizeStyle::plain);
        const std::string msg = runtime_error_text([&] { turbolbm::test::Npz(write_tmp("shape_open.npz", z)); });
        CHECK(msg.find("sp") != std::string::npos);
    }
    {
        const Bytes z = zip({{"us.npy", npy(1, "<Uxx", "()", Bytes(4, 0))}}, SizeStyle::plain);
        const std::string msg = runtime_error_text([&] { turbolbm::test::Npz(write_tmp("u_bad.npz", z)); });
        CHECK(msg.find("us") != std::string::npos);
    }
    {
        Bytes z = zip({{"a.npy", ok}}, SizeStyle::plain);
        z.resize(z.size() - 20);
        CHECK_THROWS_AS(turbolbm::test::Npz(write_tmp("truncated.npz", z)), std::runtime_error);
    }
    {
        Bytes z = zip({{"a.npy", ok}}, SizeStyle::plain);
        z.resize(z.size() - 20 - 8);
        CHECK_THROWS_AS(turbolbm::test::Npz(write_tmp("truncated2.npz", z)), std::runtime_error);
    }
}
