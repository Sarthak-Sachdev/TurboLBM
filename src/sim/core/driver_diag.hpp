#pragma once

#include <cstddef>
#include <cstdint>
#include <map>
#include <memory>
#include <string>
#include <string_view>
#include <vector>

#include "sim/core/driver.hpp"

namespace turbolbm::sim {

class DiagState {
public:
    DiagState(Driver& driver, backend::Device& device, BuiltModel& built, std::uint32_t work_group);
    ~DiagState();
    DiagState(const DiagState&) = delete;
    DiagState& operator=(const DiagState&) = delete;

    ReduceResult reduce(std::string_view field, Box box, std::uint32_t kind_mask, ExactScale scale);
    std::size_t add_probe_series(ProbeSeries);
    std::vector<ProbeSample> take_probe_series(std::size_t id);
    void remove_probe_series(std::size_t id);
    void drain_all();
    void begin_run(std::uint64_t step);

private:
    struct Series {
        ProbeSeries cfg;
        std::string kernel;
        std::uint32_t components = 1;
        std::size_t consumer = 0;
        std::unique_ptr<backend::Buffer> ring, cells;
        std::vector<std::uint64_t> pending;
        std::vector<ProbeSample> done;
    };
    void sample(std::size_t id, std::uint64_t t);
    void drain(Series&);
    const model::FieldSpec& checked_field(std::string_view field, const char* req, const char* kernel_prefix, const char* module) const;
    void ensure_reduction_buffers(std::uint64_t groups, std::uint32_t components);

    Driver& drv_;
    backend::Device& dev_;
    BuiltModel& built_;
    std::uint32_t work_group_;
    std::unique_ptr<backend::Buffer> part_, mm_, res_;
    std::map<std::size_t, Series> series_;
    std::uint64_t run_start_ = ~0ull;
    std::size_t next_id_ = 0;
};

backend::Launch reduce_launch(std::uint64_t groups, std::uint32_t L);
backend::Kernel& bind_exact_combine(backend::Kernel& combine, backend::Buffer& part, backend::Buffer& res, std::uint64_t groups, std::uint32_t ncomp);

}
