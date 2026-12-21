#include <doctest/doctest.h>

#include <string>
#include <vector>

#include "backend/backend.hpp"
#include "l1_device.hpp"

TEST_CASE("runtime canary: vector3 argument of a non-inlined helper (informational) and uint4 control") {
    using namespace turbolbm::backend;
    Device& dev = test_device();
    fresh_cache_dir("runtime_canary");
    const auto run = [&](const std::string& vec, const std::string& ctor) {
        const std::string src = "__attribute__((noinline)) static void f(const uint i, const " + vec +
                                " v, global float* out) { out[i] = (float)v.x; }\n"
                                "kernel void k(global float* out) {\n"
                                "    const uint i = (uint)get_global_id(0);\n"
                                "    f(i, " + ctor + ", out);\n}\n";
        const std::vector<KernelSignature> sigs{{"k", {{"out", turbolbm::ArgType::buffer}}}};
        auto prog = dev.build(src, sigs, BuildOptions{});
        auto out = dev.allocate(BufferDesc{128 * 4});
        auto q = dev.queue();
        Kernel& k = prog->kernel("k");
        k.set("out", *out);
        Launch l;
        l.global = {128, 1, 1};
        l.local = {64, 1, 1};
        q->launch(k, l).wait();
        std::vector<float> res(128);
        q->read(*out, 0, 128 * 4, res.data()).wait();
        std::size_t bad = 0;
        for (unsigned i = 0; i < 128; ++i) bad += res[i] != static_cast<float>(i % 6u);
        return bad;
    };
    const std::size_t bad3 = run("uint3", "(uint3)(i % 6u, i / 6u, 7u)");
    const std::size_t bad4 = run("uint4", "(uint4)(i % 6u, i / 6u, 7u, 0u)");
    MESSAGE(dev.info().name << ": uint3 argument wrong in " << bad3 << " of 128 work items (runtime defect when > 0)");
    CHECK(bad4 == 0u);
}
