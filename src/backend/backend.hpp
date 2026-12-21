#pragma once

#include <array>
#include <cstdint>
#include <memory>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "base/kernel_types.hpp"

namespace turbolbm::backend {

class Queue;

struct DeviceInfo {
    std::string name, driver, platform;
    std::uint64_t mem_bytes = 0, max_alloc = 0;
    bool half_storage = false, int64 = false, cr_div_sqrt = false, unified_memory = false, is_cpu = false;
    double est_gbs = 0.0;
    std::uint32_t platform_index = 0, device_index = 0;
};

void prepare_process();

std::vector<DeviceInfo> enumerate();

struct BufferDesc {
    std::uint64_t bytes = 0;
    bool host_mirror = false;
    bool device_read_only = false;
};

class Event {
public:
    Event();
    void wait();
    bool done() const;
    double elapsed_ms() const;

private:
    struct Impl;
    std::shared_ptr<Impl> impl_;
    friend class Queue;
};

class Buffer {
public:
    ~Buffer();
    Buffer(const Buffer&) = delete;
    Buffer& operator=(const Buffer&) = delete;
    std::uint64_t size() const;
    void* mirror();
    void* map(Queue& q, bool write);
    void unmap(Queue& q);

private:
    struct Impl;
    explicit Buffer(std::unique_ptr<Impl> impl);
    std::unique_ptr<Impl> impl_;
    friend class Device;
    friend class Queue;
    friend class Kernel;
};

struct KernelSignature {
    std::string name;
    std::vector<std::pair<std::string, ArgType>> args;
};

class Kernel {
public:
    ~Kernel();
    Kernel(const Kernel&) = delete;
    Kernel& operator=(const Kernel&) = delete;
    void set(std::string_view arg, float v);
    void set(std::string_view arg, std::int32_t v);
    void set(std::string_view arg, std::uint32_t v);
    void set(std::string_view arg, std::uint64_t v);
    void set(std::string_view arg, Buffer& b);
    std::vector<std::string> unbound() const;

private:
    struct Impl;
    explicit Kernel(std::unique_ptr<Impl> impl);
    std::unique_ptr<Impl> impl_;
    friend class Program;
    friend class Queue;
};

struct BuildOptions {
    bool deterministic = true;
    std::string f16s_variant = "hardware";
};

class Program {
public:
    ~Program();
    Program(const Program&) = delete;
    Program& operator=(const Program&) = delete;
    Kernel& kernel(std::string_view name);
    void replace(std::unique_ptr<Program> fresh);
    const std::string& log() const;
    std::string cache_key() const;
    bool from_cache() const;

private:
    struct Impl;
    explicit Program(std::unique_ptr<Impl> impl);
    std::unique_ptr<Impl> impl_;
    friend class Device;
};

struct Launch {
    std::uint32_t dims = 1;
    std::array<std::uint64_t, 3> global{1, 1, 1};
    std::array<std::uint32_t, 3> local{1, 1, 1};
    std::array<std::uint64_t, 3> offset{0, 0, 0};
};

using Deps = std::span<const Event>;

class Queue {
public:
    ~Queue();
    Queue(const Queue&) = delete;
    Queue& operator=(const Queue&) = delete;
    [[nodiscard]] Event launch(Kernel& k, const Launch& l, Deps deps = {});
    Event write(Buffer& b, std::uint64_t off, std::uint64_t n, const void* src, Deps deps = {});
    [[nodiscard]] Event write_async(Buffer& b, std::uint64_t off, std::uint64_t n, const void* src, Deps deps = {});
    [[nodiscard]] Event read(Buffer& b, std::uint64_t off, std::uint64_t n, void* dst, Deps deps = {});
    Event copy(Buffer& src, std::uint64_t src_off, Buffer& dst, std::uint64_t dst_off, std::uint64_t n, Deps deps = {});
    void flush();
    void finish();

private:
    struct Impl;
    explicit Queue(std::unique_ptr<Impl> impl);
    std::unique_ptr<Impl> impl_;
    friend class Device;
    friend class Buffer;
};

struct TransferStats {
    std::uint64_t to_device_bytes = 0, to_host_bytes = 0, copies_bytes = 0, maps = 0, map_bytes = 0;
    std::uint64_t to_device_calls = 0, to_host_calls = 0;
};

class Device {
public:
    ~Device();
    Device(const Device&) = delete;
    Device& operator=(const Device&) = delete;
    static std::unique_ptr<Device> open(const DeviceInfo& info);
    const DeviceInfo& info() const;
    std::unique_ptr<Buffer> allocate(const BufferDesc& desc);
    std::unique_ptr<Program> build(std::string_view source, std::span<const KernelSignature> kernels,
                                   const BuildOptions& options, const LineMap* lines = nullptr);
    std::unique_ptr<Queue> queue();
    TransferStats transfer_stats() const;

private:
    struct Impl;
    explicit Device(std::unique_ptr<Impl> impl);
    static std::unique_ptr<Device> open_unchecked(const DeviceInfo& info);
    friend std::vector<std::string> failed_compiler_probes(const DeviceInfo&);
    std::unique_ptr<Impl> impl_;
};

}
