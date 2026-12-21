#pragma once

#include <array>
#include <cstdint>
#include <memory>
#include <span>
#include <vector>

#include "backend/backend.hpp"

namespace turbolbm::sim {

struct GridLayout {
    std::array<std::uint32_t, 3> padded{};
    std::array<std::uint32_t, 3> interior{};
    std::array<std::uint32_t, 3> pad_lo{};
};

struct SpanwiseStatsBuffer {
    static constexpr std::uint32_t kChannels = 10;

    std::uint32_t nx = 0;
    std::uint32_t ny = 0;
    std::uint64_t count = 0;
    std::unique_ptr<backend::Buffer> acc_sum;
    std::unique_ptr<backend::Buffer> acc_comp;
};

struct SpanwiseStatsResult {
    std::uint32_t nx = 0;
    std::uint32_t ny = 0;
    std::uint64_t count = 0;
    std::vector<float> u, v, w;
    std::vector<float> urms, vrms, wrms;
    std::vector<float> uv, uuv, uvv;
    std::vector<float> rho;
};

class GpuFieldOps {
public:
    explicit GpuFieldOps(backend::Device& dev);
    ~GpuFieldOps();
    GpuFieldOps(const GpuFieldOps&) = delete;
    GpuFieldOps& operator=(const GpuFieldOps&) = delete;

    std::vector<float> extract_slice(
        backend::Queue& q,
        backend::Buffer& src,
        const GridLayout& layout,
        std::uint32_t components,
        std::array<std::uint32_t, 2> x_range,
        std::array<std::uint32_t, 2> y_range,
        std::span<const std::uint32_t> z_list);

    std::vector<float> extract_probe_lines_z(
        backend::Queue& q,
        backend::Buffer& src,
        const GridLayout& layout,
        std::uint32_t components,
        std::span<const std::array<std::uint32_t, 2>> ij_list);

    void spanwise_reset(backend::Queue& q, SpanwiseStatsBuffer& buf, const GridLayout& layout);

    void spanwise_accum(
        backend::Queue& q,
        SpanwiseStatsBuffer& buf,
        backend::Buffer& u_buf,
        backend::Buffer& rho_buf,
        const GridLayout& layout,
        std::uint32_t u_components);

    SpanwiseStatsResult spanwise_read(backend::Queue& q, const SpanwiseStatsBuffer& buf);

private:
    void ensure_buf(std::unique_ptr<backend::Buffer>& b, std::uint64_t bytes);

    backend::Device* dev_ = nullptr;
    std::unique_ptr<backend::Program> prog_;
    std::unique_ptr<backend::Buffer> z_list_buf_;
    std::vector<std::uint32_t> cached_z_list_;
    std::unique_ptr<backend::Buffer> slice_out_buf_;
    std::unique_ptr<backend::Buffer> ij_list_buf_;
    std::vector<std::uint32_t> cached_ij_list_;
    std::unique_ptr<backend::Buffer> probe_out_buf_;
};

}
