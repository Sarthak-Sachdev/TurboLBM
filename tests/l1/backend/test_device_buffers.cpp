#include <doctest/doctest.h>

#include <cstdint>
#include <cstdlib>
#include <set>
#include <utility>
#include <vector>

#include "base/error.hpp"

#include "backend/backend.hpp"
#include "backend/probe.hpp"
#include "l1_device.hpp"

#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#endif

using namespace turbolbm::backend;

TEST_CASE("enumerate: capability report") {
    const std::vector<DeviceInfo> all = enumerate();
    REQUIRE(all.size() >= 1);
    for (const DeviceInfo& d : all) {
        CHECK(!d.name.empty());
        CHECK(!d.driver.empty());
        CHECK(!d.platform.empty());
        CHECK(d.mem_bytes > 0);
        CHECK(d.max_alloc > 0);
        CHECK(d.max_alloc <= d.mem_bytes);
        CHECK(d.est_gbs >= 0.0);
    }
    const DeviceInfo& t = test_device().info();
    CHECK(t.half_storage);
}

TEST_CASE("enumerate: devices are distinct by index") {
    const std::vector<DeviceInfo> all = enumerate();
    REQUIRE(!all.empty());
    std::set<std::pair<std::uint32_t, std::uint32_t>> seen;
    for (const DeviceInfo& d : all) CHECK(seen.insert({d.platform_index, d.device_index}).second);
    CHECK(seen.size() == all.size());
    for (const DeviceInfo& d : all) {
        if (!failed_compiler_probes(d).empty()) {
            INFO("skipped " << d.name << " (driver " << d.driver << "): refused by the ARCH-49 compiler probes");
            continue;
        }
        auto dev = Device::open(d);
        CHECK(dev->info().platform_index == d.platform_index);
        CHECK(dev->info().device_index == d.device_index);
        CHECK(dev->info().name == d.name);
    }
}

TEST_CASE("prepare_process is idempotent and enumeration still works") {
    prepare_process();
    prepare_process();
    const std::vector<DeviceInfo> all = enumerate();
    REQUIRE(all.size() >= 1);
#ifdef _WIN32
    bool intel_cpu = false;
    for (const DeviceInfo& d : all) intel_cpu = intel_cpu || (d.is_cpu && d.name.find("Intel") != std::string::npos);
    if (intel_cpu) CHECK(GetModuleHandleW(L"tbb12.dll") != nullptr);
    else INFO("skipped the tbb12.dll check: no Intel CPU OpenCL runtime");
#else
    for (const DeviceInfo& d : all)
        if (d.platform.find("PoCL 7.") != std::string::npos) CHECK(std::getenv("POCL_WORK_GROUP_METHOD") != nullptr);
#endif
}

TEST_CASE("buffers: sub-range write, read, copy") {
    Device& dev = test_device();
    auto q = dev.queue();
    constexpr std::uint64_t N = 1024;
    auto a = dev.allocate(BufferDesc{N});
    auto b = dev.allocate(BufferDesc{N});
    REQUIRE(a->size() == N);
    CHECK(a->mirror() == nullptr);

    const std::vector<std::uint8_t> zeros(N, 0x00), fill(N, 0xEE);
    q->write(*a, 0, N, zeros.data());
    q->write(*b, 0, N, fill.data());

    std::vector<std::uint8_t> pattern(200);
    for (std::size_t i = 0; i < pattern.size(); ++i) pattern[i] = static_cast<std::uint8_t>(i * 7 + 1);
    q->write(*a, 100, 200, pattern.data());
    q->finish();

    std::vector<std::uint8_t> all(N);
    q->read(*a, 0, N, all.data()).wait();
    for (std::uint64_t i = 0; i < N; ++i) {
        if (i >= 100 && i < 300)
            REQUIRE(all[i] == pattern[i - 100]);
        else
            REQUIRE(all[i] == 0x00);
    }

    std::vector<std::uint8_t> part(50);
    q->read(*a, 150, 50, part.data()).wait();
    for (std::size_t i = 0; i < part.size(); ++i) REQUIRE(part[i] == pattern[50 + i]);

    q->copy(*a, 100, *b, 500, 200).wait();
    q->read(*b, 0, N, all.data()).wait();
    for (std::uint64_t i = 0; i < N; ++i) {
        if (i >= 500 && i < 700)
            REQUIRE(all[i] == pattern[i - 500]);
        else
            REQUIRE(all[i] == 0xEE);
    }
}

TEST_CASE("transfer_stats: write, read, copy bytes") {
    Device& dev = test_device();
    auto q = dev.queue();
    auto a = dev.allocate(BufferDesc{4096});
    auto b = dev.allocate(BufferDesc{4096});
    std::vector<std::uint8_t> host(4096, 3);

    const TransferStats s0 = dev.transfer_stats();
    q->write(*a, 0, 4096, host.data());
    q->write(*a, 0, 1000, host.data());
    (void)q->read(*a, 0, 2048, host.data());
    q->copy(*a, 0, *b, 0, 512);
    q->finish();
    const TransferStats s1 = dev.transfer_stats();
    CHECK(s1.to_device_bytes - s0.to_device_bytes == 5096);
    CHECK(s1.to_host_bytes - s0.to_host_bytes == 2048);
    CHECK(s1.copies_bytes - s0.copies_bytes == 512);
    CHECK(s1.maps == s0.maps);
}

TEST_CASE("write_async: bytes arrive exact after the event is waited, sub-range leaves the neighbours untouched") {
    Device& dev = test_device();
    auto q = dev.queue();
    constexpr std::uint64_t N = 8u * 1024u * 1024u;
    auto a = dev.allocate(BufferDesc{N});
    const std::vector<std::uint8_t> base(N, 0x11);
    q->write(*a, 0, N, base.data());
    constexpr std::uint64_t off = 1001, n = 4u * 1024u * 1024u + 3u;
    std::vector<std::uint8_t> pattern(n);
    for (std::size_t i = 0; i < pattern.size(); ++i) pattern[i] = static_cast<std::uint8_t>(i * 7 + (i >> 9) + 1);
    Event ev = q->write_async(*a, off, n, pattern.data());
    q->flush();
    ev.wait();
    CHECK(ev.done());
    std::vector<std::uint8_t> all(N);
    q->read(*a, 0, N, all.data()).wait();
    bool ok = true;
    for (std::uint64_t i = 0; i < N && ok; ++i) {
        const std::uint8_t expect = (i >= off && i < off + n) ? pattern[i - off] : std::uint8_t{0x11};
        if (all[i] != expect) {
            ok = false;
            FAIL("first wrong byte at " << i);
        }
    }
    CHECK(ok);
}

TEST_CASE("write_async: a read with the write event as dependency returns the written bytes") {
    Device& dev = test_device();
    auto q = dev.queue();
    constexpr std::uint64_t N = 8u * 1024u * 1024u;
    auto a = dev.allocate(BufferDesc{N});
    q->write(*a, 0, N, std::vector<std::uint8_t>(N, 0).data());
    std::vector<std::uint8_t> pattern(N);
    for (std::size_t i = 0; i < pattern.size(); ++i) pattern[i] = static_cast<std::uint8_t>(i * 13 + (i >> 10) + 5);
    const Event deps[1] = {q->write_async(*a, 0, N, pattern.data())};
    std::vector<std::uint8_t> out(N, 0xEE);
    q->read(*a, 0, N, out.data(), Deps(deps, 1)).wait();
    CHECK(out == pattern);
}

TEST_CASE("write_async: range errors are InvalidArgument as for write, and nothing is counted") {
    Device& dev = test_device();
    auto q = dev.queue();
    auto a = dev.allocate(BufferDesc{100});
    const std::vector<std::uint8_t> host(200, 1);
    const TransferStats s0 = dev.transfer_stats();
    auto kind_of = [](auto&& fn) {
        try {
            fn();
        } catch (const turbolbm::Error& e) {
            return static_cast<int>(e.kind());
        }
        return -1;
    };
    const int invalid = static_cast<int>(turbolbm::ErrorKind::InvalidArgument);
    CHECK(kind_of([&] { (void)q->write_async(*a, 0, 101, host.data()); }) == invalid);
    CHECK(kind_of([&] { (void)q->write_async(*a, 101, 0, host.data()); }) == invalid);
    CHECK(kind_of([&] { (void)q->write_async(*a, 50, 51, host.data()); }) == invalid);
    CHECK(kind_of([&] { q->write(*a, 50, 51, host.data()); }) == invalid);
    const TransferStats s1 = dev.transfer_stats();
    CHECK(s1.to_device_bytes == s0.to_device_bytes);
    CHECK(s1.to_device_calls == s0.to_device_calls);
    CHECK_NOTHROW((void)q->write_async(*a, 50, 50, host.data()).done());
    q->finish();
}

TEST_CASE("transfer_stats: write_async counts bytes and calls once, like write") {
    Device& dev = test_device();
    auto q = dev.queue();
    auto a = dev.allocate(BufferDesc{4096});
    std::vector<std::uint8_t> host(4096, 3);
    const TransferStats s0 = dev.transfer_stats();
    Event e1 = q->write_async(*a, 0, 4096, host.data());
    Event e2 = q->write_async(*a, 0, 1000, host.data());
    q->write(*a, 0, 10, host.data());
    q->finish();
    e1.wait();
    e2.wait();
    const TransferStats s1 = dev.transfer_stats();
    CHECK(s1.to_device_bytes - s0.to_device_bytes == 4096 + 1000 + 10);
    CHECK(s1.to_device_calls - s0.to_device_calls == 3);
    CHECK(s1.to_host_bytes == s0.to_host_bytes);
    CHECK(s1.to_host_calls == s0.to_host_calls);
    CHECK(s1.copies_bytes == s0.copies_bytes);
    CHECK(s1.maps == s0.maps);
}
