#include "domain/transport/transport.hpp"

#include <exception>

#include "base/error.hpp"

namespace turbolbm::domain {

TransportKind choose_transport(const backend::DeviceInfo&, const backend::DeviceInfo&) {
    return TransportKind::host_staged;
}

TransportKind choose_transport(const backend::Device& a, const backend::Device& b) {
    return &a == &b ? TransportKind::same_context : TransportKind::host_staged;
}

std::string transport_name(TransportKind kind) {
    switch (kind) {
        case TransportKind::host_staged: return "T1 host-staged";
        case TransportKind::same_context: return "T2 same context";
        case TransportKind::shared_memory: return "T3 shared memory";
    }
    throw Error(ErrorKind::InvalidArgument, "transport_name: unknown TransportKind");
}

HostStaged::HostStaged(std::uint64_t capacity) : bytes_(static_cast<std::size_t>(capacity)) {}

std::uint64_t HostStaged::capacity() const { return bytes_.size(); }

HostStaged::~HostStaged() {
    try {
        wait_outstanding();
    } catch (...) {
    }
}

void HostStaged::wait_outstanding() {
    std::exception_ptr first;
    try {
        stage_event_.wait();
    } catch (...) {
        first = std::current_exception();
    }
    try {
        deliver_event_.wait();
    } catch (...) {
        if (!first) first = std::current_exception();
    }
    if (first) std::rethrow_exception(first);
}

backend::Event HostStaged::stage(backend::Queue& src_q, backend::Buffer& src, std::uint64_t bytes, backend::Deps deps) { return stage(src_q, src, std::uint64_t{0}, bytes, deps); }

backend::Event HostStaged::deliver(backend::Queue& dst_q, backend::Buffer& dst, std::uint64_t bytes, backend::Deps deps) { return deliver(dst_q, dst, std::uint64_t{0}, bytes, deps); }

backend::Event HostStaged::stage(backend::Queue& src_q, backend::Buffer& src, std::uint64_t off, std::uint64_t bytes, backend::Deps deps) {
    if (bytes > capacity() || off > capacity() - bytes)
        throw Error(ErrorKind::InvalidArgument, "HostStaged::stage: " + std::to_string(bytes) + " bytes at offset " + std::to_string(off) + " exceed the staging capacity " + std::to_string(capacity()));
    if (bytes > src.size() || off > src.size() - bytes)
        throw Error(ErrorKind::InvalidArgument, "HostStaged::stage: " + std::to_string(bytes) + " bytes at offset " + std::to_string(off) + " exceed the source buffer of " + std::to_string(src.size()));
    wait_outstanding();
    stage_event_ = {};
    deliver_event_ = {};
    has_staged_ = false;
    if (bytes > 0) stage_event_ = src_q.read(src, off, bytes, bytes_.data() + off, deps);
    staged_ = bytes;
    staged_off_ = off;
    has_staged_ = true;
    return stage_event_;
}

backend::Event HostStaged::deliver(backend::Queue& dst_q, backend::Buffer& dst, std::uint64_t off, std::uint64_t bytes, backend::Deps deps) {
    if (bytes > capacity() || off > capacity() - bytes)
        throw Error(ErrorKind::InvalidArgument, "HostStaged::deliver: " + std::to_string(bytes) + " bytes at offset " + std::to_string(off) + " exceed the staging capacity " + std::to_string(capacity()));
    if (bytes > dst.size() || off > dst.size() - bytes)
        throw Error(ErrorKind::InvalidArgument, "HostStaged::deliver: " + std::to_string(bytes) + " bytes at offset " + std::to_string(off) + " exceed the destination buffer of " + std::to_string(dst.size()));
    if (!has_staged_) throw Error(ErrorKind::InvalidArgument, "HostStaged::deliver: no message was staged");
    if (bytes != staged_) throw Error(ErrorKind::InvalidArgument, "HostStaged::deliver: " + std::to_string(bytes) + " bytes differ from the " + std::to_string(staged_) + " bytes of the last stage");
    if (off != staged_off_) throw Error(ErrorKind::InvalidArgument, "HostStaged::deliver: offset " + std::to_string(off) + " differs from the offset " + std::to_string(staged_off_) + " of the last stage");
    if (bytes == 0) return {};
    stage_event_.wait();
    deliver_event_ = dst_q.write_async(dst, off, bytes, bytes_.data() + off, deps);
    return deliver_event_;
}

}
