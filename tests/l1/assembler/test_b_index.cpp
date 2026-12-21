#include <doctest/doctest.h>

#include <array>
#include <cstdint>
#include <string>
#include <vector>

#include "backend/backend.hpp"
#include "backend/probe.hpp"
#include "l1_device.hpp"
#include "model/lattice/lattice.hpp"
#include "model/assembler/assembler.hpp"
#include "model/assembler/emitter.hpp"
#include "model/assembler/launch.hpp"
#include "model/model.hpp"

using namespace turbolbm::model;
namespace be = turbolbm::backend;

namespace {

constexpr std::uint32_t kEmpty = 0xFFFFFFFFu;

std::uint64_t host_neighbour(const BlockGeometry& g, std::uint32_t x, std::uint32_t y, std::uint32_t z, const std::array<int, 3>& c) {
    const auto pad = g.pad();
    const auto dim = g.padded();
    const std::array<std::int64_t, 3> p{static_cast<std::int64_t>(x + pad[0]), static_cast<std::int64_t>(y + pad[1]),
                                        static_cast<std::int64_t>(z + pad[2])};
    std::array<std::uint32_t, 3> q{};
    for (int a = 0; a < 3; ++a) {
        std::int64_t v = p[a] + c[a];
        if (!g.split[a]) {
            const std::int64_t n = dim[a];
            v = ((v % n) + n) % n;
        }
        q[a] = static_cast<std::uint32_t>(v);
    }
    return g.index(q[0], q[1], q[2]);
}

struct Blk {
    const char* name;
    BlockGeometry g;
};

}

TEST_CASE("device index: the generated cell and neighbour indices equal the host index") {
    be::Device& dev = be::test_device();
    be::fresh_cache_dir("mem1_device_index");
    const turbolbm::Lattice& lat = turbolbm::lattice("d3q19");
    REQUIRE(lat.q == 19);

    const std::vector<Blk> blocks{
        {"h0", BlockGeometry{{6, 5, 4}, {false, false, false}, 0}},
        {"x_h1", BlockGeometry{{6, 5, 4}, {true, false, false}, 1}},
        {"xy_h2", BlockGeometry{{6, 5, 4}, {true, true, false}, 2}},
    };
    for (const Blk& blk : blocks) {
        for (const LaunchShape shape : {LaunchShape::linear, LaunchShape::grid3d}) {
            INFO("block " << blk.name << (shape == LaunchShape::linear ? " linear" : " grid3d"));
            const BlockGeometry& g = blk.g;
            const auto idx = make_index_emitter(g, shape);

            Emitter e;
            e.section("test", "index_probe");
            e.line("KERNEL void index_probe(GLOBAL uint* restrict out)");
            e.line("{");
            e.indent(1);
            idx->emit_cell(e);
            e.line("const ulong base = (ulong)n * 19ul;");
            for (int k = 0; k < 19; ++k) {
                const auto& c = lat.c[static_cast<std::size_t>(k)];
                e.line("out[base + " + std::to_string(k) + "ul] = (uint)(" + idx->neighbour(c[0], c[1], c[2]) + ");");
            }
            e.indent(-1);
            e.line("}");
            const std::string src = std::string(be::portability_prologue()) + "\ntypedef uint index_t;\n" + e.text();

            const std::vector<be::KernelSignature> sigs{{"index_probe", {{"out", turbolbm::ArgType::buffer}}}};
            auto prog = dev.build(src, sigs, be::BuildOptions{}, &e.lines());
            be::Kernel& k = prog->kernel("index_probe");

            const std::uint64_t npad = g.cells_padded();
            const std::size_t words = static_cast<std::size_t>(npad) * 19u;
            std::vector<std::uint32_t> out(words, kEmpty);
            auto buf = dev.allocate(be::BufferDesc{words * 4u, false, false});
            auto q = dev.queue();
            q->write(*buf, 0, words * 4u, out.data()).wait();
            k.set("out", *buf);

            KernelInfo info;
            info.shape = shape;
            info.domain = g.owned;
            q->launch(k, launch_for(info, 8)).wait();
            q->read(*buf, 0, words * 4u, out.data()).wait();

            std::size_t owned_seen = 0;
            bool all_equal = true;
            for (std::uint32_t z = 0; z < g.owned[2]; ++z)
                for (std::uint32_t y = 0; y < g.owned[1]; ++y)
                    for (std::uint32_t x = 0; x < g.owned[0]; ++x) {
                        const std::uint64_t n = g.owned_index(x, y, z);
                        for (int kk = 0; kk < 19; ++kk) {
                            const std::uint64_t want = kk == 0 ? n : host_neighbour(g, x, y, z, lat.c[static_cast<std::size_t>(kk)]);
                            all_equal = all_equal && out[static_cast<std::size_t>(n) * 19u + static_cast<std::size_t>(kk)] == want;
                        }
                        ++owned_seen;
                    }
            CHECK(owned_seen == static_cast<std::size_t>(g.owned[0]) * g.owned[1] * g.owned[2]);
            CHECK(all_equal);

            std::size_t untouched = 0;
            for (std::size_t n = 0; n < static_cast<std::size_t>(npad); ++n) {
                bool is_untouched = true;
                for (int kk = 0; kk < 19; ++kk) is_untouched = is_untouched && out[n * 19u + static_cast<std::size_t>(kk)] == kEmpty;
                if (is_untouched) ++untouched;
            }
            CHECK(untouched == static_cast<std::size_t>(npad) - static_cast<std::size_t>(g.owned[0]) * g.owned[1] * g.owned[2]);
        }
    }
}
