#pragma once

#include <cstdint>
#include <string>
#include <vector>

#include "backend/backend.hpp"

namespace turbolbm::domain {

enum class TransportKind : std::uint8_t { host_staged, same_context, shared_memory };

TransportKind choose_transport(const backend::DeviceInfo& a, const backend::DeviceInfo& b);
TransportKind choose_transport(const backend::Device& a, const backend::Device& b);
std::string transport_name(TransportKind kind);

class HostStaged {
public:
    explicit HostStaged(std::uint64_t capacity);
    ~HostStaged();
    HostStaged(const HostStaged&) = delete;
    HostStaged& operator=(const HostStaged&) = delete;
    std::uint64_t capacity() const;
    [[nodiscard]] backend::Event stage(backend::Queue& src_q, backend::Buffer& src, std::uint64_t bytes, backend::Deps deps = {});
    [[nodiscard]] backend::Event stage(backend::Queue& src_q, backend::Buffer& src, std::uint64_t off, std::uint64_t bytes, backend::Deps deps);
    [[nodiscard]] backend::Event deliver(backend::Queue& dst_q, backend::Buffer& dst, std::uint64_t bytes, backend::Deps deps = {});
    [[nodiscard]] backend::Event deliver(backend::Queue& dst_q, backend::Buffer& dst, std::uint64_t off, std::uint64_t bytes, backend::Deps deps);

private:
    std::vector<std::uint8_t> bytes_;
    std::uint64_t staged_ = 0;
    std::uint64_t staged_off_ = 0;
    bool has_staged_ = false;
    backend::Event stage_event_;
    backend::Event deliver_event_;
    void wait_outstanding();
};

}
