#include <doctest/doctest.h>

#include <cstdint>
#include <exception>
#include <string>
#include <string_view>
#include <vector>

#include "backend/probe.hpp"
#include "l1_device.hpp"

using namespace turbolbm::backend;

namespace {

const CompilerProbe& store_address() {
    for (const CompilerProbe& p : compiler_probes())
        if (p.name == "store_address") return p;
    FAIL("compiler_probes() has no probe named store_address");
    return compiler_probes().front();
}

}

TEST_CASE("open refuses exactly the devices that fail a probe") {
    fresh_cache_dir("m115_open");
    const std::vector<DeviceInfo> all = enumerate();
    REQUIRE(!all.empty());
    for (const DeviceInfo& info : all) {
        const std::vector<std::string> failed = failed_compiler_probes(info);
        std::string result = failed.empty() ? "ok" : "failed:";
        for (const std::string& f : failed) result += " " + f;
        MESSAGE("device " << info.name << ", driver " << info.driver << ", result " << result);
        try {
            auto dev = Device::open(info);
            CHECK(failed.empty());
        } catch (const turbolbm::Error& e) {
            CHECK_FALSE(failed.empty());
            CHECK(e.kind() == turbolbm::ErrorKind::Device);
            const std::string m = e.what();
            CHECK(m.find("ARCH-49") != std::string::npos);
            CHECK(m.find(info.name) != std::string::npos);
            for (const std::string& f : failed) {
                CHECK(m.find(f) != std::string::npos);
                bool starts_with_probe = false;
                for (const CompilerProbe& p : compiler_probes()) {
                    const std::string_view n = p.name;
                    if (f.compare(0, n.size(), n) == 0 && (f.size() == n.size() || f[n.size()] == ' ')) starts_with_probe = true;
                }
                CHECK(starts_with_probe);
            }
        }
    }
}

TEST_CASE("the test device passes its probes") {
    fresh_cache_dir("m115_pass");
    Device& dev = test_device();
    const CompilerProbe& p = store_address();

    const std::vector<KernelSignature> sigs{KernelSignature{"t", {{"out", turbolbm::ArgType::buffer}}}};
    auto prog = dev.build(p.source, sigs, BuildOptions{});
    Kernel& k = prog->kernel("t");
    const std::uint64_t bytes = std::uint64_t{p.elements} * sizeof(float);
    auto buf = dev.allocate(BufferDesc{bytes});
    auto q = dev.queue();
    const std::vector<float> sentinel(p.elements, -1.0f);
    q->write(*buf, 0, bytes, sentinel.data()).wait();
    k.set("out", *buf);
    Launch l;
    l.dims = 1;
    l.global = {p.global, 1, 1};
    l.local = {p.local, 1, 1};
    q->launch(k, l).wait();
    std::vector<float> out(p.elements, -2.0f);
    q->read(*buf, 0, bytes, out.data()).wait();

    const std::vector<float> ref = probe_reference(p);
    REQUIRE(out.size() == ref.size());
    std::size_t wrong = 0;
    for (std::size_t i = 0; i < out.size(); ++i) wrong += (out[i] != ref[i]) ? 1 : 0;
    CHECK(wrong == 0);
    CHECK(probe_result_ok(p, out));
}

TEST_CASE("result is stable") {
    fresh_cache_dir("m115_stable");
    const DeviceInfo info = test_device().info();
    const std::vector<std::string> a = failed_compiler_probes(info);
    const std::vector<std::string> b = failed_compiler_probes(info);
    INFO("device " << info.name << ", driver " << info.driver);
    CHECK(a == b);
}

TEST_CASE("a device that does not exist") {
    fresh_cache_dir("m115_nodev");
    DeviceInfo ghost = test_device().info();
    ghost.platform_index += 1000;
    ghost.device_index += 1000;
    try {
        (void)failed_compiler_probes(ghost);
        FAIL("failed_compiler_probes accepted a DeviceInfo that names no device");
    } catch (const turbolbm::Error& e) {
        CHECK(e.kind() == turbolbm::ErrorKind::Device);
    }
}

TEST_CASE("PoCL older than 7 is refused") {
    const DeviceInfo real = test_device().info();
    for (const char* old : {"OpenCL 1.2 pocl 1.8 Linux", "OpenCL 3.0 PoCL 5.0+debian  Linux", "OpenCL 3.0 PoCL 6.0  Linux"}) {
        DeviceInfo info = real;
        info.platform = old;
        CHECK_THROWS_WITH_AS(Device::open(info), doctest::Contains("install PoCL 7 or newer"), turbolbm::Error);
    }
    for (const char* good : {"OpenCL 3.0 PoCL 7.2  Linux", "OpenCL 3.0 PoCL 10.0  Linux"}) {
        DeviceInfo info = real;
        info.platform = good;
        CHECK_NOTHROW(Device::open(info));
    }
}
