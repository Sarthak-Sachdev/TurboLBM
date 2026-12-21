#include <doctest/doctest.h>

#include <cstdint>
#include <memory>
#include <random>
#include <string>
#include <vector>

#include "base/error.hpp"

#include "backend/backend.hpp"
#include "domain/transport/transport.hpp"
#include "l1_device.hpp"

using namespace turbolbm;
using namespace turbolbm::backend;
using turbolbm::domain::HostStaged;
using turbolbm::domain::TransportKind;

namespace {

std::vector<std::uint8_t> random_bytes(std::size_t n, std::uint32_t seed) {
    std::mt19937 gen(seed);
    std::vector<std::uint8_t> v(n);
    for (std::uint8_t& b : v) b = static_cast<std::uint8_t>(gen() & 0xffu);
    return v;
}

std::vector<std::uint8_t> read_back(Queue& q, Buffer& b, std::uint64_t n) {
    std::vector<std::uint8_t> out(n);
    if (n > 0) q.read(b, 0, n, out.data()).wait();
    return out;
}

void fill(Queue& q, Buffer& b, const std::vector<std::uint8_t>& data) {
    q.write(b, 0, data.size(), data.data()).wait();
}

}

TEST_CASE("T1 copy: 4096 random bytes cross two queues bit for bit, one round trip") {
    Device& dev = test_device();
    auto q_a = dev.queue();
    auto q_b = dev.queue();
    auto src = dev.allocate({4096});
    auto dst = dev.allocate({4096});
    const std::vector<std::uint8_t> data = random_bytes(4096, 1234u);
    fill(*q_a, *src, data);
    const std::vector<std::uint8_t> zeros(4096, 0);
    fill(*q_b, *dst, zeros);

    HostStaged t(4096);
    CHECK(t.capacity() == 4096);
    const TransferStats before = dev.transfer_stats();
    t.stage(*q_a, *src, 4096).wait();
    const TransferStats mid = dev.transfer_stats();
    CHECK(mid.to_host_bytes - before.to_host_bytes == 4096);
    CHECK(mid.to_device_bytes == before.to_device_bytes);
    Event ev = t.deliver(*q_b, *dst, 4096);
    ev.wait();
    const TransferStats after = dev.transfer_stats();
    CHECK(after.to_host_bytes - before.to_host_bytes == 4096);
    CHECK(after.to_device_bytes - before.to_device_bytes == 4096);
    CHECK(after.copies_bytes == before.copies_bytes);
    CHECK(after.maps == before.maps);
    CHECK(read_back(*q_b, *dst, 4096) == data);
}

TEST_CASE("T1 copy: partial messages, sizes 1 and odd, the rest of the destination is untouched") {
    Device& dev = test_device();
    auto q_a = dev.queue();
    auto q_b = dev.queue();
    for (std::uint64_t n : {std::uint64_t{1}, std::uint64_t{3}, std::uint64_t{255}, std::uint64_t{1000}}) {
        auto src = dev.allocate({2048});
        auto dst = dev.allocate({2048});
        const std::vector<std::uint8_t> data = random_bytes(2048, 77u + static_cast<std::uint32_t>(n));
        const std::vector<std::uint8_t> old = random_bytes(2048, 5u);
        fill(*q_a, *src, data);
        fill(*q_b, *dst, old);
        HostStaged t(2048);
        const TransferStats before = dev.transfer_stats();
        t.stage(*q_a, *src, n).wait();
        t.deliver(*q_b, *dst, n).wait();
        const TransferStats after = dev.transfer_stats();
        CHECK(after.to_host_bytes - before.to_host_bytes == n);
        CHECK(after.to_device_bytes - before.to_device_bytes == n);
        std::vector<std::uint8_t> expect = old;
        for (std::uint64_t i = 0; i < n; ++i) expect[i] = data[i];
        CHECK(read_back(*q_b, *dst, 2048) == expect);
    }
}

TEST_CASE("T1 copy: several staged messages delivered in another order, each with its own staging bytes") {
    Device& dev = test_device();
    auto q_a = dev.queue();
    auto q_b = dev.queue();
    constexpr int kMsgs = 6;
    std::vector<std::unique_ptr<Buffer>> src, dst;
    std::vector<std::unique_ptr<HostStaged>> stage;
    std::vector<std::vector<std::uint8_t>> data;
    std::vector<std::uint64_t> sizes;
    for (int i = 0; i < kMsgs; ++i) {
        const std::uint64_t n = 512u + 97u * static_cast<std::uint64_t>(i);
        sizes.push_back(n);
        src.push_back(dev.allocate({n}));
        dst.push_back(dev.allocate({n}));
        stage.push_back(std::make_unique<HostStaged>(n));
        data.push_back(random_bytes(n, 900u + static_cast<std::uint32_t>(i)));
        fill(*q_a, *src.back(), data.back());
    }
    const TransferStats before = dev.transfer_stats();
    std::vector<Event> stage_events;
    for (int i = 0; i < kMsgs; ++i) stage_events.push_back(stage[i]->stage(*q_a, *src[i], sizes[i]));
    for (Event& e : stage_events) e.wait();
    std::vector<Event> events;
    for (int i = kMsgs - 1; i >= 0; --i) events.push_back(stage[i]->deliver(*q_b, *dst[i], sizes[i]));
    for (Event& e : events) e.wait();
    std::uint64_t total = 0;
    for (std::uint64_t n : sizes) total += n;
    const TransferStats after = dev.transfer_stats();
    CHECK(after.to_host_bytes - before.to_host_bytes == total);
    CHECK(after.to_device_bytes - before.to_device_bytes == total);
    for (int i = 0; i < kMsgs; ++i) CHECK(read_back(*q_b, *dst[i], sizes[i]) == data[i]);
}

TEST_CASE("T1 copy: stage honours dependencies and the staging object is reusable") {
    Device& dev = test_device();
    auto q_a = dev.queue();
    auto q_b = dev.queue();
    auto q_c = dev.queue();
    constexpr std::uint64_t kBytes = 1u << 20;
    auto pre = dev.allocate({kBytes});
    auto src = dev.allocate({kBytes});
    auto dst = dev.allocate({kBytes});
    HostStaged t(kBytes);
    for (std::uint32_t round = 0; round < 20; ++round) {
        const std::vector<std::uint8_t> data = random_bytes(kBytes, 40u + round);
        fill(*q_c, *pre, data);
        const Event deps[1] = {q_c->copy(*pre, 0, *src, 0, kBytes)};
        t.stage(*q_a, *src, kBytes, Deps(deps, 1)).wait();
        Event d = t.deliver(*q_b, *dst, kBytes);
        d.wait();
        CHECK(read_back(*q_b, *dst, kBytes) == data);
    }
}

TEST_CASE("T1 across two contexts: bytes and counters of each device") {
    const DeviceInfo info = test_device().info();
    auto dev_a = Device::open(info);
    auto dev_b = Device::open(info);
    auto q_a = dev_a->queue();
    auto q_b = dev_b->queue();
    constexpr std::uint64_t kBytes = 3000;
    auto src = dev_a->allocate({kBytes});
    auto dst = dev_b->allocate({kBytes});
    const std::vector<std::uint8_t> data = random_bytes(kBytes, 321u);
    fill(*q_a, *src, data);
    fill(*q_b, *dst, std::vector<std::uint8_t>(kBytes, 0));
    HostStaged t(kBytes);
    const TransferStats a0 = dev_a->transfer_stats();
    const TransferStats b0 = dev_b->transfer_stats();
    t.stage(*q_a, *src, kBytes).wait();
    t.deliver(*q_b, *dst, kBytes).wait();
    const TransferStats a1 = dev_a->transfer_stats();
    const TransferStats b1 = dev_b->transfer_stats();
    CHECK(a1.to_host_bytes - a0.to_host_bytes == kBytes);
    CHECK(a1.to_device_bytes == a0.to_device_bytes);
    CHECK(b1.to_device_bytes - b0.to_device_bytes == kBytes);
    CHECK(b1.to_host_bytes == b0.to_host_bytes);
    CHECK(read_back(*q_b, *dst, kBytes) == data);
}

TEST_CASE("deliver guard: bytes different from the last stage, or no stage yet, are refused without a backend call") {
    Device& dev = test_device();
    auto q_a = dev.queue();
    auto q_b = dev.queue();
    auto src = dev.allocate({64});
    auto dst = dev.allocate({64});
    const std::vector<std::uint8_t> old = random_bytes(64, 3u);
    fill(*q_b, *dst, old);
    HostStaged t(64);
    TransferStats s0 = dev.transfer_stats();
    CHECK_THROWS_AS((void)t.deliver(*q_b, *dst, 16), Error);
    TransferStats s1 = dev.transfer_stats();
    CHECK(s1.to_device_bytes == s0.to_device_bytes);
    t.stage(*q_a, *src, 16).wait();
    s0 = dev.transfer_stats();
    CHECK_THROWS_AS((void)t.deliver(*q_b, *dst, 64), Error);
    CHECK_THROWS_AS((void)t.deliver(*q_b, *dst, 8), Error);
    s1 = dev.transfer_stats();
    CHECK(s1.to_device_bytes == s0.to_device_bytes);
    CHECK(s1.to_host_bytes == s0.to_host_bytes);
    CHECK(read_back(*q_b, *dst, 64) == old);
    try {
        (void)t.deliver(*q_b, *dst, 64);
    } catch (const Error& e) {
        CHECK(e.kind() == ErrorKind::InvalidArgument);
    }
    t.stage(*q_a, *src, 0).wait();
    CHECK_THROWS_AS((void)t.deliver(*q_b, *dst, 16), Error);
    CHECK_NOTHROW((void)t.deliver(*q_b, *dst, 0));
}

TEST_CASE("T1: a zero-byte message makes no backend call and delivers a completed event") {
    Device& dev = test_device();
    auto q_a = dev.queue();
    auto q_b = dev.queue();
    auto src = dev.allocate({64});
    auto dst = dev.allocate({64});
    const std::vector<std::uint8_t> old = random_bytes(64, 8u);
    fill(*q_b, *dst, old);
    HostStaged t(64);
    const TransferStats before = dev.transfer_stats();
    Event sev = t.stage(*q_a, *src, 0);
    CHECK(sev.done());
    CHECK_NOTHROW(sev.wait());
    Event ev = t.deliver(*q_b, *dst, 0);
    CHECK(ev.done());
    CHECK_NOTHROW(ev.wait());
    const TransferStats after = dev.transfer_stats();
    CHECK(after.to_host_bytes == before.to_host_bytes);
    CHECK(after.to_device_bytes == before.to_device_bytes);
    CHECK(after.copies_bytes == before.copies_bytes);
    CHECK(read_back(*q_b, *dst, 64) == old);
}

TEST_CASE("choice: host_staged for every pair, report texts") {
    const DeviceInfo& info = test_device().info();
    CHECK(domain::choose_transport(info, info) == TransportKind::host_staged);
    DeviceInfo other = info;
    other.name = "another device";
    other.platform = "another platform";
    other.platform_index = info.platform_index + 1;
    other.unified_memory = !info.unified_memory;
    other.is_cpu = !info.is_cpu;
    CHECK(domain::choose_transport(info, other) == TransportKind::host_staged);
    CHECK(domain::choose_transport(other, info) == TransportKind::host_staged);
    CHECK(domain::transport_name(TransportKind::host_staged) == "T1 host-staged");
    CHECK(domain::transport_name(TransportKind::same_context) == "T2 same context");
    CHECK(domain::transport_name(TransportKind::shared_memory) == "T3 shared memory");
}

TEST_CASE("refusals: bytes above the capacity or above a buffer size are InvalidArgument and touch nothing") {
    Device& dev = test_device();
    auto q_a = dev.queue();
    auto q_b = dev.queue();
    auto big = dev.allocate({256});
    auto small = dev.allocate({64});
    HostStaged t(128);
    t.stage(*q_a, *big, 128).wait();
    const TransferStats before = dev.transfer_stats();
    auto kind_of = [](auto&& fn) {
        try {
            fn();
        } catch (const Error& e) {
            return static_cast<int>(e.kind());
        }
        return -1;
    };
    const int invalid = static_cast<int>(ErrorKind::InvalidArgument);
    CHECK(kind_of([&] { (void)t.stage(*q_a, *big, 129); }) == invalid);
    CHECK(kind_of([&] { (void)t.deliver(*q_b, *big, 129); }) == invalid);
    CHECK(kind_of([&] { (void)t.stage(*q_a, *small, 65); }) == invalid);
    const TransferStats after = dev.transfer_stats();
    CHECK(after.to_host_bytes == before.to_host_bytes);
    CHECK(after.to_device_bytes == before.to_device_bytes);
    t.stage(*q_a, *big, 65).wait();
    const TransferStats mid = dev.transfer_stats();
    CHECK(kind_of([&] { (void)t.deliver(*q_b, *small, 65); }) == invalid);
    CHECK(dev.transfer_stats().to_device_bytes == mid.to_device_bytes);
    CHECK_NOTHROW(t.stage(*q_a, *big, 128).wait());
    CHECK_NOTHROW(t.deliver(*q_b, *big, 128).wait());
    CHECK_NOTHROW(t.stage(*q_a, *small, 64).wait());
}

namespace {

std::vector<std::uint8_t> pattern_bytes(std::size_t n, std::uint32_t seed) {
    std::vector<std::uint8_t> v(n);
    for (std::size_t i = 0; i < n; ++i) v[i] = static_cast<std::uint8_t>((i * 131u + (i >> 8) * 17u + seed * 29u + 1u) & 0xffu);
    return v;
}

constexpr std::uint64_t kSizes[3] = {5u, 100003u, 8u * 1024u * 1024u};

}

TEST_CASE("T1 non-blocking: stage returns the read event, after its wait the delivered bytes equal the source bytes") {
    Device& dev = test_device();
    auto q_a = dev.queue();
    auto q_b = dev.queue();
    for (std::uint64_t n : kSizes) {
        auto src = dev.allocate({n});
        auto dst = dev.allocate({n});
        const std::vector<std::uint8_t> data = pattern_bytes(n, static_cast<std::uint32_t>(n));
        fill(*q_a, *src, data);
        fill(*q_b, *dst, std::vector<std::uint8_t>(n, 0xA5));
        HostStaged t(n);
        Event sev = t.stage(*q_a, *src, n);
        sev.wait();
        CHECK(sev.done());
        Event dev_ev = t.deliver(*q_b, *dst, n);
        dev_ev.wait();
        CHECK(dev_ev.done());
        CHECK(read_back(*q_b, *dst, n) == data);
    }
}

TEST_CASE("T1 non-blocking: several HostStaged staged back to back on one queue, one wait, all delivered, one wait") {
    Device& dev = test_device();
    auto q_a = dev.queue();
    auto q_b = dev.queue();
    const std::vector<std::uint64_t> sizes = {5u, 100003u, 8u * 1024u * 1024u, 1u, 4097u, 2u * 1024u * 1024u + 3u};
    const std::size_t kMsgs = sizes.size();
    std::vector<std::unique_ptr<Buffer>> src, dst;
    std::vector<std::unique_ptr<HostStaged>> stage;
    std::vector<std::vector<std::uint8_t>> data;
    for (std::size_t i = 0; i < kMsgs; ++i) {
        src.push_back(dev.allocate({sizes[i]}));
        dst.push_back(dev.allocate({sizes[i]}));
        stage.push_back(std::make_unique<HostStaged>(sizes[i]));
        data.push_back(pattern_bytes(sizes[i], 500u + static_cast<std::uint32_t>(i)));
        fill(*q_a, *src.back(), data.back());
        fill(*q_b, *dst.back(), std::vector<std::uint8_t>(sizes[i], 0x5A));
    }
    const TransferStats before = dev.transfer_stats();
    std::vector<Event> stage_events;
    for (std::size_t i = 0; i < kMsgs; ++i) stage_events.push_back(stage[i]->stage(*q_a, *src[i], sizes[i]));
    q_a->flush();
    for (Event& e : stage_events) e.wait();
    std::vector<Event> deliver_events;
    for (std::size_t i = 0; i < kMsgs; ++i) deliver_events.push_back(stage[i]->deliver(*q_b, *dst[i], sizes[i]));
    q_b->flush();
    for (Event& e : deliver_events) e.wait();
    std::uint64_t total = 0;
    for (std::uint64_t n : sizes) total += n;
    const TransferStats after = dev.transfer_stats();
    CHECK(after.to_host_bytes - before.to_host_bytes == total);
    CHECK(after.to_host_calls - before.to_host_calls == kMsgs);
    CHECK(after.to_device_bytes - before.to_device_bytes == total);
    CHECK(after.to_device_calls - before.to_device_calls == kMsgs);
    for (std::size_t i = 0; i < kMsgs; ++i) CHECK(read_back(*q_b, *dst[i], sizes[i]) == data[i]);
}

TEST_CASE("T1 non-blocking: a second stage without the caller waiting the deliver does not corrupt the first message") {
    Device& dev = test_device();
    auto q_a = dev.queue();
    auto q_b = dev.queue();
    constexpr std::uint64_t kBytes = 8u * 1024u * 1024u;
    auto src1 = dev.allocate({kBytes});
    auto src2 = dev.allocate({kBytes});
    auto dst1 = dev.allocate({kBytes});
    auto dst2 = dev.allocate({kBytes});
    HostStaged t(kBytes);
    for (std::uint32_t round = 0; round < 5; ++round) {
        const std::vector<std::uint8_t> m1 = pattern_bytes(kBytes, 10u + round);
        const std::vector<std::uint8_t> m2 = pattern_bytes(kBytes, 200u + round);
        fill(*q_a, *src1, m1);
        fill(*q_a, *src2, m2);
        fill(*q_b, *dst1, std::vector<std::uint8_t>(kBytes, 0));
        fill(*q_b, *dst2, std::vector<std::uint8_t>(kBytes, 0));
        t.stage(*q_a, *src1, kBytes).wait();
        Event d1 = t.deliver(*q_b, *dst1, kBytes);
        q_b->flush();
        Event s2 = t.stage(*q_a, *src2, kBytes);
        s2.wait();
        Event d2 = t.deliver(*q_b, *dst2, kBytes);
        d2.wait();
        d1.wait();
        CHECK(read_back(*q_b, *dst1, kBytes) == m1);
        CHECK(read_back(*q_b, *dst2, kBytes) == m2);
    }
}

TEST_CASE("T1 non-blocking: a HostStaged destroyed right after deliver, with no wait by the caller, still delivers the message") {
    Device& dev = test_device();
    auto q_a = dev.queue();
    auto q_b = dev.queue();
    for (std::uint64_t n : kSizes) {
        auto src = dev.allocate({n});
        auto dst = dev.allocate({n});
        const std::vector<std::uint8_t> data = pattern_bytes(n, 7u + static_cast<std::uint32_t>(n % 101u));
        fill(*q_a, *src, data);
        fill(*q_b, *dst, std::vector<std::uint8_t>(n, 0));
        {
            HostStaged t(n);
            t.stage(*q_a, *src, n).wait();
            Event d = t.deliver(*q_b, *dst, n);
            q_b->flush();
            (void)d;
        }
        q_b->finish();
        CHECK(read_back(*q_b, *dst, n) == data);
    }
    {
        auto src = dev.allocate({kSizes[2]});
        HostStaged t(kSizes[2]);
        (void)t.stage(*q_a, *src, kSizes[2]);
    }
    q_a->finish();
}

TEST_CASE("T1 non-blocking: zero bytes, stage and deliver return completed events and count no transfer") {
    Device& dev = test_device();
    auto q_a = dev.queue();
    auto q_b = dev.queue();
    auto src = dev.allocate({64});
    auto dst = dev.allocate({64});
    const std::vector<std::uint8_t> old = random_bytes(64, 21u);
    fill(*q_b, *dst, old);
    HostStaged t(64);
    const TransferStats before = dev.transfer_stats();
    Event sev = t.stage(*q_a, *src, 0);
    CHECK(sev.done());
    CHECK_NOTHROW(sev.wait());
    Event dev_ev = t.deliver(*q_b, *dst, 0);
    CHECK(dev_ev.done());
    CHECK_NOTHROW(dev_ev.wait());
    const TransferStats after = dev.transfer_stats();
    CHECK(after.to_host_bytes == before.to_host_bytes);
    CHECK(after.to_host_calls == before.to_host_calls);
    CHECK(after.to_device_bytes == before.to_device_bytes);
    CHECK(after.to_device_calls == before.to_device_calls);
    CHECK(read_back(*q_b, *dst, 64) == old);
}

TEST_CASE("T1 non-blocking: one stage adds bytes and 1 call to the to-host counters, one deliver bytes and 1 call to the to-device counters") {
    Device& dev = test_device();
    auto q_a = dev.queue();
    auto q_b = dev.queue();
    for (std::uint64_t n : kSizes) {
        auto src = dev.allocate({n});
        auto dst = dev.allocate({n});
        fill(*q_a, *src, pattern_bytes(n, 3u));
        HostStaged t(n);
        const TransferStats s0 = dev.transfer_stats();
        t.stage(*q_a, *src, n).wait();
        const TransferStats s1 = dev.transfer_stats();
        CHECK(s1.to_host_bytes - s0.to_host_bytes == n);
        CHECK(s1.to_host_calls - s0.to_host_calls == 1);
        CHECK(s1.to_device_bytes == s0.to_device_bytes);
        CHECK(s1.to_device_calls == s0.to_device_calls);
        t.deliver(*q_b, *dst, n).wait();
        const TransferStats s2 = dev.transfer_stats();
        CHECK(s2.to_device_bytes - s1.to_device_bytes == n);
        CHECK(s2.to_device_calls - s1.to_device_calls == 1);
        CHECK(s2.to_host_bytes == s1.to_host_bytes);
        CHECK(s2.to_host_calls == s1.to_host_calls);
        CHECK(s2.copies_bytes == s0.copies_bytes);
        CHECK(s2.maps == s0.maps);
    }
}

TEST_CASE("X10 HostStaged with offsets: the bytes round-trip at off != 0 and every other byte of the destination is untouched") {
    Device& dev = test_device();
    auto q_a = dev.queue();
    auto q_b = dev.queue();
    constexpr std::uint64_t kCap = 2048;
    struct Range {
        std::uint64_t off, bytes;
    };
    const Range ranges[5] = {{512, 700}, {3, 1000}, {1024, 1024}, {kCap - 1, 1}, {0, 64}};
    auto src = dev.allocate({kCap});
    auto dst = dev.allocate({kCap});
    HostStaged t(kCap);
    std::uint32_t seed = 11;
    for (const Range& r : ranges) {
        INFO("off " << r.off << " bytes " << r.bytes);
        const std::vector<std::uint8_t> data = random_bytes(kCap, seed++);
        const std::vector<std::uint8_t> old = random_bytes(kCap, 500u + seed);
        fill(*q_a, *src, data);
        fill(*q_b, *dst, old);
        const TransferStats s0 = dev.transfer_stats();
        const std::uint64_t off = r.off, bytes = r.bytes;
        t.stage(*q_a, *src, off, bytes, {}).wait();
        t.deliver(*q_b, *dst, off, bytes, {}).wait();
        const TransferStats s1 = dev.transfer_stats();
        CHECK(s1.to_host_bytes - s0.to_host_bytes == bytes);
        CHECK(s1.to_device_bytes - s0.to_device_bytes == bytes);
        CHECK(s1.copies_bytes == s0.copies_bytes);
        std::vector<std::uint8_t> expect = old;
        for (std::uint64_t i = off; i < off + bytes; ++i) expect[i] = data[i];
        CHECK(read_back(*q_b, *dst, kCap) == expect);
    }
}

TEST_CASE("X10 HostStaged with offsets: a range beyond the capacity or a buffer, also by overflow of off + bytes, is InvalidArgument and no backend call is made") {
    Device& dev = test_device();
    auto q_a = dev.queue();
    auto q_b = dev.queue();
    auto src = dev.allocate({256});
    auto small = dev.allocate({100});
    HostStaged t(200);
    const auto kind_of = [](auto&& fn) {
        try {
            fn();
        } catch (const Error& e) {
            return static_cast<int>(e.kind());
        }
        return -1;
    };
    const int invalid = static_cast<int>(ErrorKind::InvalidArgument);
    const std::uint64_t u0 = 0, u1 = 1, u2 = 2, u100 = 100, u101 = 101, u150 = 150, u199 = 199, u200 = 200, big = ~std::uint64_t{0};
    const TransferStats before = dev.transfer_stats();
    CHECK(kind_of([&] { (void)t.stage(*q_a, *src, u150, u101, {}); }) == invalid);
    CHECK(kind_of([&] { (void)t.stage(*q_a, *src, u200, u1, {}); }) == invalid);
    CHECK(kind_of([&] { (void)t.stage(*q_a, *src, big, u2, {}); }) == invalid);
    CHECK(kind_of([&] { (void)t.stage(*q_a, *src, u2, big, {}); }) == invalid);
    CHECK(kind_of([&] { (void)t.stage(*q_a, *small, u100, u100, {}); }) == invalid);
    const TransferStats after = dev.transfer_stats();
    CHECK(after.to_host_bytes == before.to_host_bytes);
    CHECK(after.to_host_calls == before.to_host_calls);
    CHECK(after.to_device_bytes == before.to_device_bytes);
    CHECK_NOTHROW(t.stage(*q_a, *src, u199, u1, {}).wait());
    CHECK(kind_of([&] { (void)t.deliver(*q_b, *small, u199, u1, {}); }) == invalid);
    CHECK(dev.transfer_stats().to_device_calls == after.to_device_calls);
    CHECK_NOTHROW(t.stage(*q_a, *src, u0, u200, {}).wait());
    CHECK_NOTHROW(t.deliver(*q_b, *src, u0, u200, {}).wait());
}

TEST_CASE("X10 HostStaged with offsets: deliver with an offset other than the one of the last stage is refused without a backend call; the bytes rule stays") {
    Device& dev = test_device();
    auto q_a = dev.queue();
    auto q_b = dev.queue();
    auto src = dev.allocate({256});
    auto dst = dev.allocate({256});
    const std::vector<std::uint8_t> data = random_bytes(256, 21u), old = random_bytes(256, 22u);
    fill(*q_a, *src, data);
    fill(*q_b, *dst, old);
    HostStaged t(256);
    const std::uint64_t u0 = 0, u16 = 16, u32 = 32, u33 = 33, u48 = 48, u64 = 64, u65 = 65, u31 = 31;
    const auto refused = [&](std::uint64_t off, std::uint64_t bytes) {
        try {
            (void)t.deliver(*q_b, *dst, off, bytes, {});
        } catch (const Error& e) {
            return e.kind() == ErrorKind::InvalidArgument;
        }
        return false;
    };
    CHECK(refused(u32, u16));
    t.stage(*q_a, *src, u32, u16, {}).wait();
    const TransferStats before = dev.transfer_stats();
    CHECK(refused(u0, u16));
    CHECK(refused(u16, u16));
    CHECK(refused(u33, u16));
    CHECK(refused(u48, u16));
    CHECK(refused(u32, u31));
    CHECK(refused(u32, u33));
    const TransferStats after = dev.transfer_stats();
    CHECK(after.to_device_bytes == before.to_device_bytes);
    CHECK(after.to_device_calls == before.to_device_calls);
    CHECK(after.to_host_calls == before.to_host_calls);
    CHECK(read_back(*q_b, *dst, 256) == old);
    CHECK_NOTHROW(t.deliver(*q_b, *dst, u32, u16, {}).wait());
    std::vector<std::uint8_t> expect = old;
    for (std::uint64_t i = 32; i < 48; ++i) expect[i] = data[i];
    CHECK(read_back(*q_b, *dst, 256) == expect);
    t.stage(*q_a, *src, u64, u16, {}).wait();
    CHECK(refused(u32, u16));
    CHECK(refused(u65, u16));
    CHECK_NOTHROW(t.deliver(*q_b, *dst, u64, u16, {}).wait());
}

TEST_CASE("X10 HostStaged with offsets: one stage and one deliver count one call each, the bytes are those of the range") {
    Device& dev = test_device();
    auto q_a = dev.queue();
    auto q_b = dev.queue();
    for (const std::uint64_t n : kSizes) {
        const std::uint64_t off = 7, cap = n + off;
        auto src = dev.allocate({cap});
        auto dst = dev.allocate({cap});
        fill(*q_a, *src, pattern_bytes(cap, 5u));
        HostStaged t(cap);
        const TransferStats s0 = dev.transfer_stats();
        t.stage(*q_a, *src, off, n, {}).wait();
        const TransferStats s1 = dev.transfer_stats();
        CHECK(s1.to_host_bytes - s0.to_host_bytes == n);
        CHECK(s1.to_host_calls - s0.to_host_calls == 1);
        CHECK(s1.to_device_calls == s0.to_device_calls);
        t.deliver(*q_b, *dst, off, n, {}).wait();
        const TransferStats s2 = dev.transfer_stats();
        CHECK(s2.to_device_bytes - s1.to_device_bytes == n);
        CHECK(s2.to_device_calls - s1.to_device_calls == 1);
        CHECK(s2.to_host_calls == s1.to_host_calls);
        CHECK(s2.maps == s0.maps);
        const std::vector<std::uint8_t> got = read_back(*q_b, *dst, cap);
        const std::vector<std::uint8_t> ref = pattern_bytes(cap, 5u);
        for (std::uint64_t i = off; i < cap; ++i) REQUIRE(got[i] == ref[i]);
    }
}

TEST_CASE("X10 HostStaged with offsets: the overloads without an offset mean off = 0 and mix with the new ones") {
    Device& dev = test_device();
    auto q_a = dev.queue();
    auto q_b = dev.queue();
    auto src = dev.allocate({512});
    auto dst = dev.allocate({512});
    const std::vector<std::uint8_t> data = random_bytes(512, 31u), old = random_bytes(512, 32u);
    fill(*q_a, *src, data);
    fill(*q_b, *dst, old);
    HostStaged t(512);
    const std::uint64_t u0 = 0, u100 = 100, u5 = 5;
    const auto copy_of = [&](std::uint64_t n) {
        std::vector<std::uint8_t> e = old;
        for (std::uint64_t i = 0; i < n; ++i) e[i] = data[i];
        return e;
    };
    t.stage(*q_a, *src, u100).wait();
    t.deliver(*q_b, *dst, u0, u100, {}).wait();
    CHECK(read_back(*q_b, *dst, 512) == copy_of(100));
    fill(*q_b, *dst, old);
    t.stage(*q_a, *src, u0, u100, {}).wait();
    t.deliver(*q_b, *dst, u100).wait();
    CHECK(read_back(*q_b, *dst, 512) == copy_of(100));
    t.stage(*q_a, *src, u5, u100, {}).wait();
    CHECK_THROWS_AS((void)t.deliver(*q_b, *dst, u100), Error);
    CHECK_NOTHROW(t.deliver(*q_b, *dst, u5, u100, {}).wait());
    const TransferStats s0 = dev.transfer_stats();
    t.stage(*q_a, *src, u100, u0, {}).wait();
    CHECK_NOTHROW(t.deliver(*q_b, *dst, u100, u0, {}).wait());
    const TransferStats s1 = dev.transfer_stats();
    CHECK(s1.to_host_calls == s0.to_host_calls);
    CHECK(s1.to_device_calls == s0.to_device_calls);
}

TEST_CASE("choice by device object: the same object is T2 same context, two objects (two contexts) are T1 host-staged, the DeviceInfo overload stays host-staged") {
    Device& dev = test_device();
    CHECK(domain::choose_transport(dev, dev) == TransportKind::same_context);
    CHECK(domain::choose_transport(dev.info(), dev.info()) == TransportKind::host_staged);
    std::unique_ptr<Device> second;
    try {
        second = Device::open(dev.info());
    } catch (const Error&) {
        MESSAGE("a second device object cannot be opened on this rig: the two-object part is skipped");
        return;
    }
    REQUIRE(second.get() != &dev);
    CHECK(domain::choose_transport(dev, *second) == TransportKind::host_staged);
    CHECK(domain::choose_transport(*second, dev) == TransportKind::host_staged);
    CHECK(domain::choose_transport(*second, *second) == TransportKind::same_context);
    CHECK(domain::transport_name(domain::choose_transport(dev, dev)) == "T2 same context");
}
