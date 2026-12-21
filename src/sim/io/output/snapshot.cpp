#include "sim/io/output/snapshot.hpp"

#include <cstddef>

#include "base/error.hpp"
#include "sim/io/output/detail.hpp"

namespace turbolbm::sim::out {

namespace {

[[noreturn]] void refuse(const std::string& what) { throw Error(ErrorKind::InvalidArgument, "IO-16: " + what); }

template <class T>
std::vector<T> pick(const std::vector<T>& src, const std::array<std::uint32_t, 3>& g, std::uint32_t comps, const std::array<std::uint32_t, 3>& lo, std::uint32_t stride,
                    const std::array<std::uint32_t, 3>& ng) {
    const std::size_t nsrc = std::size_t(g[0]) * g[1] * g[2];
    const std::size_t ndst = std::size_t(ng[0]) * ng[1] * ng[2];
    std::vector<T> r(ndst * comps);
    for (std::uint32_t c = 0; c < comps; ++c)
        for (std::uint32_t k = 0; k < ng[2]; ++k)
            for (std::uint32_t j = 0; j < ng[1]; ++j)
                for (std::uint32_t i = 0; i < ng[0]; ++i) {
                    const std::size_t sx = lo[0] + std::size_t(stride) * i;
                    const std::size_t sy = lo[1] + std::size_t(stride) * j;
                    const std::size_t sz = lo[2] + std::size_t(stride) * k;
                    r[std::size_t(c) * ndst + i + std::size_t(ng[0]) * (j + std::size_t(ng[1]) * k)] = src[std::size_t(c) * nsrc + sx + std::size_t(g[0]) * (sy + std::size_t(g[1]) * sz)];
                }
    return r;
}

}

Snapshot restrict(const Snapshot& whole, std::array<std::uint32_t, 3> lo, std::array<std::uint32_t, 3> hi, std::uint32_t stride, std::span<const std::string> fields) {
    if (stride < 1) refuse("stride must be at least 1");
    std::array<std::uint32_t, 3> ng{};
    for (std::size_t a = 0; a < 3; ++a) {
        if (hi[a] > whole.grid[a]) refuse("box upper bound " + std::to_string(hi[a]) + " exceeds the grid extent " + std::to_string(whole.grid[a]) + " on axis " + std::to_string(a));
        if (lo[a] >= hi[a]) refuse("box is empty on axis " + std::to_string(a) + " (lo " + std::to_string(lo[a]) + ", hi " + std::to_string(hi[a]) + ")");
        ng[a] = std::uint32_t((std::uint64_t(hi[a] - lo[a]) + stride - 1) / stride);
    }
    detail::validate(whole, "IO-16");

    std::vector<const FieldSnapshot*> chosen;
    if (fields.empty()) {
        for (const auto& f : whole.fields) chosen.push_back(&f);
    } else {
        for (const auto& name : fields) {
            const FieldSnapshot* hit = nullptr;
            for (const auto& f : whole.fields)
                if (f.name == name) hit = &f;
            if (hit == nullptr) refuse("no field named '" + name + "'");
            chosen.push_back(hit);
        }
    }

    Snapshot r;
    r.step = whole.step;
    r.valid_time = whole.valid_time;
    r.grid = ng;
    for (std::size_t a = 0; a < 3; ++a) r.origin_cell[a] = whole.origin_cell[a] + whole.stride * lo[a];
    r.stride = whole.stride * stride;
    r.m_kg_s = whole.m_kg_s;
    for (const FieldSnapshot* f : chosen) {
        FieldSnapshot o;
        o.name = f->name;
        o.components = f->components;
        o.si_dim = f->si_dim;
        if (const auto* v = std::get_if<std::vector<float>>(&f->soa)) o.soa = pick(*v, whole.grid, f->components, lo, stride, ng);
        else o.soa = pick(std::get<std::vector<std::uint8_t>>(f->soa), whole.grid, f->components, lo, stride, ng);
        r.fields.push_back(std::move(o));
    }
    return r;
}

}
