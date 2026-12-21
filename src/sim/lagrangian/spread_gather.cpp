#include "sim/lagrangian/spread_gather.hpp"

#include <algorithm>
#include <string>

#include "backend/probe.hpp"
#include "base/error.hpp"
#include "model/gen_particles/spread_gather.hpp"
#include "model/gen_particles/services.hpp"
#include "sim/core/driver.hpp"

namespace turbolbm::sim::lagrangian {

namespace be = turbolbm::backend;
using turbolbm::model::kParticleGroup;

struct SpreadGather::Impl {
    be::Device& dev;
    ParticleSet& set;
    PassDomain domain;
    int kernel;
    GatherOptions options;
    std::unique_ptr<be::Program> prog;
    std::unique_ptr<be::Buffer> cls, out;
    std::uint64_t cells;

    Impl(be::Device& d, ParticleSet& s, const PassDomain& dom, InterpKernel k, const GatherOptions& opt)
        : dev(d), set(s), domain(dom), kernel(static_cast<int>(k)), options(opt), cells(static_cast<std::uint64_t>(dom.shape[0]) * dom.shape[1] * dom.shape[2]) {
        for (int a = 0; a < 3; ++a)
            if (dom.shape[a] == 0) throw Error(ErrorKind::InvalidArgument, "EXT-33: the spreading gather needs a domain of at least one cell per axis");
        if (cells >= 0xffffffffull) throw Error(ErrorKind::InvalidArgument, "EXT-33: the spreading gather has " + std::to_string(cells) + " cells");
        prog = dev.build(std::string(be::portability_prologue()) + turbolbm::model::spread_gather_harness_source(kernel), turbolbm::model::spread_gather_harness_signatures(), be::BuildOptions{});
        cls = dev.allocate(be::BufferDesc{cells});
        out = dev.allocate(be::BufferDesc{12ull * cells});
        const std::vector<std::uint8_t> fluid(static_cast<std::size_t>(cells), 0);
        const std::vector<float> zero(static_cast<std::size_t>(3 * cells), 0.0f);
        be::Queue& q = set.pass_view().queue;
        (void)q.write(*cls, 0, cells, fluid.data());
        (void)q.write(*out, 0, 12ull * cells, zero.data());
        q.finish();
    }
};

SpreadGather::SpreadGather(be::Device& device, ParticleSet& set, const PassDomain& domain, InterpKernel kernel, GatherOptions options) : p_(std::make_unique<Impl>(device, set, domain, kernel, options)) {}
SpreadGather::~SpreadGather() = default;

void SpreadGather::set_classes(std::span<const CellClass> classes) {
    Impl& s = *p_;
    if (classes.size() != s.cells) throw Error(ErrorKind::InvalidArgument, "EXT-33: the spreading gather holds " + std::to_string(s.cells) + " cell classes, got " + std::to_string(classes.size()));
    be::Queue& q = s.set.pass_view().queue;
    (void)q.write(*s.cls, 0, s.cells, classes.data());
    q.finish();
}

void SpreadGather::step() {
    Impl& s = *p_;
    BinGrid grid;
    grid.lo = {0, 0, 0};
    grid.extent = s.domain.shape;
    for (int a = 0; a < 3; ++a) grid.domain[a] = static_cast<std::int32_t>(s.domain.shape[a]);
    grid.periodic = s.domain.periodic;
    s.set.bin(grid);
    const ParticleSet::GatherView view = s.set.gather_view();
    be::Kernel& k = s.prog->kernel("spread_gather");
    k.set("pb", view.arrays);
    k.set("cap", view.capacity);
    k.set("bstart", view.bin_start);
    k.set("bslots", view.bin_slots);
    k.set("nown", view.owned);
    k.set("L0", static_cast<std::int32_t>(s.domain.shape[0]));
    k.set("L1", static_cast<std::int32_t>(s.domain.shape[1]));
    k.set("L2", static_cast<std::int32_t>(s.domain.shape[2]));
    k.set("pmask", static_cast<std::uint32_t>((s.domain.periodic[0] ? 1u : 0u) | (s.domain.periodic[1] ? 2u : 0u) | (s.domain.periodic[2] ? 4u : 0u)));
    const bool three = s.options.three_bins_phi3 && s.kernel == static_cast<int>(InterpKernel::phi3);
    k.set("olo", static_cast<std::int32_t>(turbolbm::model::spread_gather_offset_lo(s.kernel)));
    k.set("ohi", static_cast<std::int32_t>(three ? 1 : turbolbm::model::spread_gather_offset_hi(s.kernel)));
    k.set("rev", static_cast<std::uint32_t>(s.options.bin_order_reversed ? 1u : 0u));
    k.set("ncell", static_cast<std::uint32_t>(s.cells));
    k.set("gcls", *s.cls);
    k.set("gout", *s.out);
    be::Launch l;
    l.dims = 1;
    l.global = {(s.cells + kParticleGroup - 1) / kParticleGroup * kParticleGroup, 1, 1};
    l.local = {kParticleGroup, 1, 1};
    (void)view.queue.launch(k, l);
}

std::vector<float> SpreadGather::read_force_spread() const {
    const Impl& s = *p_;
    std::vector<float> v(static_cast<std::size_t>(3 * s.cells));
    be::Queue& q = s.set.pass_view().queue;
    q.read(*s.out, 0, 12ull * s.cells, v.data()).wait();
    return v;
}

ParticleSet& particles_of(turbolbm::sim::Driver& driver) { return driver.particle_set(); }

}
