#include <ostream>

#include <doctest/doctest.h>

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <memory>
#include <random>
#include <string>
#include <vector>

#include "../collision/collision_rig.hpp"
#include "backend/probe.hpp"
#include "base/error.hpp"
#include "l1_device.hpp"
#include "model/gen_storage/f16c_soft.hpp"
#include "model/gen_storage/gen_storage.hpp"
#include "model/gen_storage/selftest.hpp"

namespace be = turbolbm::backend;
namespace om = turbolbm::model;

namespace {

class F16cRig {
public:
    explicit F16cRig(be::Device& dev, om::F16cFault fault = om::F16cFault::none) : dev_(dev) {
        const std::vector<om::StorageBuffer> bufs{{"st", om::Elem::f16c}};
        const std::string source = std::string(be::portability_prologue()) + "\n" +
                                   om::accessor_section(bufs, om::F16sVariant::software, om::F16sFault::none, fault) +
                                   "KERNEL void st_store(GLOBAL uint* in, GLOBAL st_t* out, const uint n) {\n"
                                   "  const uint i = (uint)get_global_id(0);\n"
                                   "  if (i < n) st_st(out, (ulong)i, AS_FLOAT(in[i]));\n"
                                   "}\n"
                                   "KERNEL void st_load(GLOBAL st_t* in, GLOBAL uint* out, const uint n) {\n"
                                   "  const uint i = (uint)get_global_id(0);\n"
                                   "  if (i < n) out[i] = AS_UINT(st_ld(in, (ulong)i));\n"
                                   "}\n";
        const std::vector<be::KernelSignature> sigs{
            {"st_store", {{"in", turbolbm::ArgType::buffer}, {"out", turbolbm::ArgType::buffer}, {"n", turbolbm::ArgType::u32}}},
            {"st_load", {{"in", turbolbm::ArgType::buffer}, {"out", turbolbm::ArgType::buffer}, {"n", turbolbm::ArgType::u32}}}};
        prog_ = dev.build(source, sigs, be::BuildOptions{});
        q_ = dev.queue();
    }

    std::vector<std::uint16_t> store(const std::vector<std::uint32_t>& bits) {
        std::vector<std::uint16_t> out(bits.size());
        run("st_store", bits.data(), bits.size() * 4, out.data(), out.size() * 2, bits.size());
        return out;
    }

    std::vector<std::uint32_t> load(const std::vector<std::uint16_t>& pats) {
        std::vector<std::uint32_t> out(pats.size());
        run("st_load", pats.data(), pats.size() * 2, out.data(), out.size() * 4, pats.size());
        return out;
    }

private:
    void run(const char* kernel, const void* in, std::size_t in_bytes, void* out, std::size_t out_bytes, std::size_t n) {
        auto bi = dev_.allocate(be::BufferDesc{in_bytes});
        auto bo = dev_.allocate(be::BufferDesc{out_bytes});
        q_->write(*bi, 0, in_bytes, in);
        be::Kernel& k = prog_->kernel(kernel);
        k.set("in", *bi);
        k.set("out", *bo);
        k.set("n", static_cast<std::uint32_t>(n));
        be::Launch l;
        l.dims = 1;
        l.local = {64, 1, 1};
        l.global = {(static_cast<std::uint64_t>(n) + 63u) / 64u * 64u, 1, 1};
        q_->launch(k, l).wait();
        q_->read(*bo, 0, out_bytes, out).wait();
        q_->finish();
    }

    be::Device& dev_;
    std::unique_ptr<be::Program> prog_;
    std::unique_ptr<be::Queue> q_;
};

std::string name_of(std::uint32_t input) {
    for (const om::F16cVector& v : om::f16c_vectors())
        if (v.input == input) return std::string(v.name);
    return "<no vector " + std::to_string(input) + ">";
}

std::vector<std::string> sorted(std::vector<std::string> v) {
    std::sort(v.begin(), v.end());
    return v;
}

double magnitude(std::uint32_t h) {
    const std::uint32_t e = (h >> 11) & 15u, m = h & 2047u;
    return e == 0 ? std::ldexp(static_cast<double>(m), -25) : std::ldexp(static_cast<double>(2048u + m), static_cast<int>(e) - 26);
}

std::vector<std::uint32_t> midpoint_inputs() {
    std::vector<std::uint32_t> in;
    in.reserve(196602);
    for (std::uint32_t k = 0; k < 32767u; ++k) {
        const double m = 0.5 * (magnitude(k) + magnitude(k + 1));
        const float f = static_cast<float>(m);
        REQUIRE(static_cast<double>(f) == m);
        const std::uint32_t b = std::bit_cast<std::uint32_t>(f);
        for (const std::uint32_t sign : {0u, 0x80000000u})
            for (const std::uint32_t d : {b - 1u, b, b + 1u}) in.push_back(sign | d);
    }
    REQUIRE(in.size() == 196602u);
    return in;
}

}

TEST_CASE("f16c self-test passes on the device") {
    be::Device& dev = be::test_device();
    be::fresh_cache_dir("f16c_selftest");
    MESSAGE("f16c self-test on device '" << dev.info().name << "' (driver " << dev.info().driver << ")");
    const std::vector<std::string> failures = om::f16c_self_test_failures(dev);
    CHECK(failures.empty());
    for (const std::string& f : failures) MESSAGE(f);
    CHECK_NOTHROW(om::check_f16c(dev));
}

TEST_CASE("f16c device codec equals the host codec") {
    be::Device& dev = be::test_device();
    be::fresh_cache_dir("f16c_codec");
    F16cRig rig(dev);

    constexpr std::uint32_t total = 1u << 24, chunk = 1u << 22;
    std::vector<std::uint32_t> in(chunk);
    std::uint64_t bad = 0, first = ~0ull;
    for (std::uint32_t base = 0; base < total; base += chunk) {
        for (std::uint32_t j = 0; j < chunk; ++j) {
            const std::uint32_t k = base + j;
            in[j] = (k << 8) | (k & 0xFFu);
        }
        const std::vector<std::uint16_t> dv = rig.store(in);
        for (std::uint32_t j = 0; j < chunk; ++j)
            if (dv[j] != om::f16c_soft_encode(in[j]) && bad++ == 0) first = in[j];
    }
    CAPTURE(first);
    CHECK(bad == 0);

    std::vector<std::uint32_t> mid = midpoint_inputs();
    for (const std::uint32_t b : {0x7F800000u, 0xFF800000u, 0x7FC00000u, 0xFFFFFFFFu, 0x80000001u}) mid.push_back(b);
    const std::vector<std::uint16_t> dm = rig.store(mid);
    std::uint64_t badm = 0, firstm = ~0ull;
    for (std::size_t i = 0; i < mid.size(); ++i)
        if (dm[i] != om::f16c_soft_encode(mid[i]) && badm++ == 0) firstm = mid[i];
    CAPTURE(firstm);
    CHECK(badm == 0);

    std::vector<std::uint16_t> all(65536);
    for (std::uint32_t h = 0; h < 65536u; ++h) all[h] = static_cast<std::uint16_t>(h);
    const std::vector<std::uint32_t> dd = rig.load(all);
    std::uint32_t badd = 0, firstd = 0;
    for (std::uint32_t h = 0; h < 65536u; ++h)
        if (dd[h] != om::f16c_soft_decode(static_cast<std::uint16_t>(h)) && badd++ == 0) firstd = h;
    CAPTURE(firstd);
    CHECK(badd == 0u);
}

TEST_CASE("f16c fault: ties-to-even encoder stops the run") {
    be::Device& dev = be::test_device();
    be::fresh_cache_dir("f16c_ties");
    const std::vector<std::string> expected{
        name_of(0x3F800800u) + " (stored)",
        name_of(0x32800000u) + " (stored)",
    };
    CHECK(sorted(om::f16c_self_test_failures(dev, om::F16cFault::encode_ties_even)) == sorted(expected));

    bool threw = false;
    try {
        om::check_f16c(dev, om::F16cFault::encode_ties_even);
    } catch (const turbolbm::Error& e) {
        threw = true;
        CHECK(e.kind() == turbolbm::ErrorKind::Device);
        const std::string msg = e.what();
        CHECK(msg.rfind("f16c self-test fails on device '" + dev.info().name + "' (driver " + dev.info().driver + "):", 0) == 0);
        for (const std::string& f : expected) CHECK(msg.find(" " + f + ";") != std::string::npos);
    }
    CHECK(threw);
}

TEST_CASE("f16c fault: flushing decoder stops the run") {
    be::Device& dev = be::test_device();
    be::fresh_cache_dir("f16c_flush");
    const std::vector<std::string> expected{
        name_of(0x387FE000u) + " (decoded)",
        name_of(0x37FBA882u) + " (decoded)",
        name_of(0xB7FBA882u) + " (decoded)",
        name_of(0x33000000u) + " (decoded)",
        name_of(0x32800000u) + " (decoded)",
        "round trip (4094 patterns)",
    };
    CHECK(sorted(om::f16c_self_test_failures(dev, om::F16cFault::decode_flush_subnormal)) == sorted(expected));

    bool threw = false;
    try {
        om::check_f16c(dev, om::F16cFault::decode_flush_subnormal);
    } catch (const turbolbm::Error& e) {
        threw = true;
        CHECK(e.kind() == turbolbm::ErrorKind::Device);
        const std::string msg = e.what();
        CHECK(msg.rfind("f16c self-test fails on device '" + dev.info().name + "' (driver " + dev.info().driver + "):", 0) == 0);
        for (const std::string& f : expected) CHECK(msg.find(" " + f + ";") != std::string::npos);
    }
    CHECK(threw);
}

TEST_CASE("fault injection: after the fallback the run gives the hardware bits") {
    be::Device& dev = be::test_device();
    be::fresh_cache_dir("f16c_fallback_run");
    if (!dev.info().half_storage || om::select_f16s_variant(dev).variant != om::F16sVariant::hardware) {
        MESSAGE("SKIPPED on '" << dev.info().name << "': the hardware f16s accessor is absent or does not pass the self-test");
        return;
    }
    MESSAGE("ran on '" << dev.info().name << "' (hardware f16s accessor passes)");

    constexpr std::array<std::uint32_t, 3> block{8, 6, 4};
    const std::uint32_t n_cells = block[0] * block[1] * block[2];
    std::mt19937 rng(20261118u);
    std::uniform_real_distribution<float> unit(-1.0f, 1.0f);
    std::vector<float> rho(n_cells), u(3 * static_cast<std::size_t>(n_cells));
    for (std::uint32_t n = 0; n < n_cells; ++n) {
        rho[n] = 1.0f + 0.01f * unit(rng);
        for (std::size_t a = 0; a < 3; ++a) u[a * n_cells + n] = 0.05f / 1.7320508f * unit(rng);
    }

    struct Out {
        std::vector<std::uint8_t> pop;
        std::vector<float> rho, u;
    };
    const auto run_with = [&](om::F16sVariant variant) {
        turbolbm_m15a::RigOptions o;
        o.lattice = "d3q19";
        o.modules = {"collision.srt"};
        o.block = block;
        o.storage = om::Elem::f16s;
        o.variant = variant;
        o.params["omega"] = om::ParamValue{{1.0 / 0.6}, false};
        turbolbm_m15a::Program p(o);
        std::vector<std::uint32_t> celltype(n_cells, 0u);
        for (const auto& c : {std::array<std::uint32_t, 3>{2, 1, 1}, std::array<std::uint32_t, 3>{5, 3, 2}, std::array<std::uint32_t, 3>{6, 4, 3},
                              std::array<std::uint32_t, 3>{0, 5, 0}})
            celltype[p.cell(c[0], c[1], c[2])] = p.wall_code();
        turbolbm_m15a::Run run(p, celltype, rho, u);
        run.launch("tag_wall_adjacent", 0);
        run.launch("init_f", 0);
        for (std::uint32_t t = 0; t < 20; ++t) run.launch("fused_main_lean", t % 2);
        run.launch("fused_main_writing", 20 % 2);
        return Out{run.raw("pop"), run.floats("rho"), run.floats("u")};
    };
    const Out hard = run_with(om::F16sVariant::hardware);
    CHECK(std::any_of(hard.pop.begin(), hard.pop.end(), [](std::uint8_t b) { return b != 0; }));

    for (const om::F16sFault fault : {om::F16sFault::store_truncate, om::F16sFault::load_flush_subnormal}) {
        INFO("fault " << (fault == om::F16sFault::store_truncate ? "store_truncate" : "load_flush_subnormal"));
        const om::F16sSelfTest fb = om::select_f16s_variant(dev, fault);
        REQUIRE(fb.variant == om::F16sVariant::software);
        REQUIRE(!fb.hardware_failures.empty());
        const Out soft = run_with(fb.variant);
        REQUIRE(soft.pop.size() == hard.pop.size());
        CHECK(soft.pop == hard.pop);
        REQUIRE(soft.rho.size() == hard.rho.size());
        REQUIRE(soft.u.size() == hard.u.size());
        CHECK(std::memcmp(soft.rho.data(), hard.rho.data(), soft.rho.size() * 4) == 0);
        CHECK(std::memcmp(soft.u.data(), hard.u.data(), soft.u.size() * 4) == 0);
    }
}

TEST_CASE("rest state with f16c storage") {
    be::Device& dev = be::test_device();
    be::fresh_cache_dir("f16c_rest");
    struct Lat {
        const char* name;
        bool two_d;
    };
    for (const Lat& l : {Lat{"d2q9", true}, Lat{"d3q19", false}}) {
        for (const om::WallMode wall : {om::WallMode::one_step, om::WallMode::implicit}) {
            INFO(l.name << (wall == om::WallMode::one_step ? ", one_step" : ", implicit") << " on '" << dev.info().name << "'");
            turbolbm_m15a::RigOptions o;
            o.lattice = l.name;
            o.modules = {"collision.srt"};
            o.block = l.two_d ? std::array<std::uint32_t, 3>{8, 6, 1} : std::array<std::uint32_t, 3>{8, 6, 4};
            o.storage = om::Elem::f16c;
            o.wall = wall;
            o.params["omega"] = om::ParamValue{{1.7}, false};
            turbolbm_m15a::Program p(o);
            const turbolbm::Lattice& lat = *p.lat;

            const turbolbm_m15a::RestResult r = turbolbm_m15a::rest_state(
                p, [&](std::uint32_t, std::uint32_t y, std::uint32_t z) { return l.two_d ? y == 0 : z == 0; }, 10);

            REQUIRE(r.pop.size() == static_cast<std::size_t>(lat.q) * p.n_cells * 2);
            CHECK(turbolbm_m15a::nonzero_populations(r) == 0);

            const std::uint32_t n_cells = p.n_cells;
            std::size_t bad = 0, fluid = 0;
            for (std::uint32_t n = 0; n < n_cells; ++n) {
                if (r.celltype[n] != 0u) {
                    bad += turbolbm_m15a::bits_of(r.rho[n]) == turbolbm_m15a::kUnset ? 0u : 1u;
                    continue;
                }
                ++fluid;
                bad += r.rho[n] == 1.0f ? 0u : 1u;
                for (int a = 0; a < lat.dim; ++a) bad += r.u[static_cast<std::size_t>(a) * n_cells + n] == 0.0f ? 0u : 1u;
            }
            const std::uint32_t walls = l.two_d ? 8u : 8u * 6u;
            CHECK(fluid == n_cells - walls);
            CHECK(bad == 0);
        }
    }
}
