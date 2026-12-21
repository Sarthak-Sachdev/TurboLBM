#include "sim/core/driver_diag.hpp"

#include <algorithm>
#include <cstring>
#include <utility>

#include "base/error.hpp"
#include "model/program/diag_kernels.hpp"

namespace turbolbm::sim {

namespace {

constexpr std::size_t kMaxProbeCells = 4096;
constexpr std::uint32_t kProbeGroup = 64;

[[noreturn]] void refuse(const std::string& text) { throw Error(ErrorKind::InvalidArgument, text); }

}

backend::Launch reduce_launch(std::uint64_t groups, std::uint32_t L) {
    backend::Launch l;
    l.dims = 1;
    l.global = {groups * L, 1, 1};
    l.local = {L, 1, 1};
    return l;
}

backend::Kernel& bind_exact_combine(backend::Kernel& combine, backend::Buffer& part, backend::Buffer& res, std::uint64_t groups, std::uint32_t ncomp) {
    combine.set("red_part", part);
    combine.set("red_res", res);
    combine.set("red_groups", groups);
    combine.set("red_ncomp", ncomp);
    return combine;
}

DiagState::DiagState(Driver& driver, backend::Device& device, BuiltModel& built, std::uint32_t work_group) : drv_(driver), dev_(device), built_(built), work_group_(work_group) {}

DiagState::~DiagState() = default;

const model::FieldSpec& DiagState::checked_field(std::string_view field, const char* req, const char* kernel_prefix, const char* module) const {
    const model::FieldSpec* f = built_.registry.fields.find(field);
    if (f == nullptr) refuse(std::string(req) + ": unknown field '" + std::string(field) + "'");
    if (!model::diag_field(*f))
        refuse(std::string(req) + ": field '" + std::string(field) + "' is not an f32 scalar or vector field with one copy (population and sparse fields cannot be read)");
    const std::string kernel = std::string(kernel_prefix) + std::string(field);
    const bool present = std::any_of(built_.source.kernels.begin(), built_.source.kernels.end(), [&](const model::KernelInfo& k) { return k.name == kernel; });
    if (!present) refuse(std::string(req) + ": the program has no kernel '" + kernel + "' (module " + module + ")");
    return *f;
}

void DiagState::ensure_reduction_buffers(std::uint64_t groups, std::uint32_t components) {
    const std::uint32_t slots = model::diag_slots(components);
    const std::uint64_t part_bytes = groups * slots * 16, mm_bytes = groups * 2ull * components * 4, res_bytes = (2ull * slots + components) * 8;
    const std::uint64_t max_alloc = dev_.info().max_alloc;
    if (max_alloc != 0 && std::max(part_bytes, mm_bytes) > max_alloc)
        throw Error(ErrorKind::Configuration, "ARCH-33: the partial results of a reduction need " + std::to_string(std::max(part_bytes, mm_bytes)) + " bytes, the largest allocation of the device is " + std::to_string(max_alloc) +
                                                  "; use a larger reduce_work_group");
    const auto grow = [&](std::unique_ptr<backend::Buffer>& b, std::uint64_t bytes) {
        if (b && b->size() >= bytes) return;
        backend::BufferDesc d;
        d.bytes = bytes;
        b = dev_.allocate(d);
    };
    grow(part_, part_bytes);
    grow(mm_, mm_bytes);
    grow(res_, res_bytes);
}

ReduceResult DiagState::reduce(std::string_view field, Box box, std::uint32_t kind_mask, ExactScale scale) {
    drv_.check_diagnostic("reduce", true);
    if (!drv_.started()) refuse("IO-10: reduce before the first setup() or restore()");
    const model::FieldSpec& f = checked_field(field, "IO-10", "reduce_", "observe.reduce");
    const std::array<std::uint32_t, 3>& owned = built_.registry.fields.block().owned;
    for (std::size_t a = 0; a < 3; ++a)
        if (box.lo[a] > box.hi[a] || box.hi[a] > owned[a])
            refuse("IO-10: the box [" + std::to_string(box.lo[a]) + ", " + std::to_string(box.hi[a]) + ") on axis " + std::to_string(a) + " is not inside the owned extent " + std::to_string(owned[a]));
    if (scale.bound && scale.s) refuse("ARCH-33: reduce: a bound and a scale are both given, only one of them is allowed");
    if (!scale.bound && !scale.s) refuse("ARCH-33: reduce needs a bound on the magnitude of the values (ExactScale::bound) or a scale (ExactScale::s); there is no default bound");
    const int s = scale.s ? *scale.s : exact_scale(scale.bound ? *scale.bound : 1.0);
    const int s_sq = scale.bound ? exact_scale(*scale.bound * *scale.bound) : 2 * s - 62;
    for (const int v : {s, s_sq})
        if (v < -128 || v > 256) refuse("ARCH-33: scale " + std::to_string(v) + " is outside [-128, 256]");
    const std::uint32_t L = work_group_;
    if (L == 0 || L > 256 || (L & (L - 1)) != 0) refuse("ARCH-33: reduce_work_group " + std::to_string(L) + " is not a power of two between 1 and 256");

    (void)drv_.bring_current(field);
    const std::uint32_t nc = f.components, slots = model::diag_slots(nc);
    const std::uint64_t cells = static_cast<std::uint64_t>(owned[0]) * owned[1] * owned[2];
    const std::uint64_t groups = std::max<std::uint64_t>((cells + L - 1) / L, 1);
    ensure_reduction_buffers(groups, nc);

    backend::Queue& q = drv_.queue();
    backend::Kernel& rk = drv_.kernel("reduce_" + std::string(field));
    rk.set("red_part", *part_);
    rk.set("dg_mm", *mm_);
    const char* const lo_names[3] = {"dg_x0", "dg_y0", "dg_z0"};
    const char* const hi_names[3] = {"dg_x1", "dg_y1", "dg_z1"};
    for (std::size_t a = 0; a < 3; ++a) {
        rk.set(lo_names[a], box.lo[a]);
        rk.set(hi_names[a], box.hi[a]);
    }
    rk.set("dg_mask", kind_mask);
    rk.set("red_s", static_cast<std::int32_t>(s));
    rk.set("red_ssq", static_cast<std::int32_t>(s_sq));
    (void)q.launch(rk, reduce_launch(groups, L));

    const backend::Launch cl = reduce_launch(1, L);
    backend::Kernel& combine = bind_exact_combine(drv_.kernel("exact_combine"), *part_, *res_, groups, slots);
    combine.set("red_slot", std::uint32_t{0});
    (void)q.launch(combine, cl);
    backend::Kernel& mm = drv_.kernel("reduce_mm_combine");
    mm.set("dg_mm", *mm_);
    mm.set("red_res", *res_);
    mm.set("red_groups", groups);
    mm.set("red_ncomp", nc);
    mm.set("dg_at", static_cast<std::uint64_t>(2u * slots));
    (void)q.launch(mm, cl);
    q.finish();
    std::vector<std::uint64_t> raw(2u * slots + nc);
    backend::Event e = q.read(*res_, 0, raw.size() * sizeof(std::uint64_t), raw.data());
    e.wait();
    if (raw[2 * 1] != 0)
        refuse("ARCH-33: " + std::to_string(raw[2 * 1]) + " contribution(s) of 'reduce_" + std::string(field) + "' exceed 2^" + std::to_string(62 - std::min(s, s_sq)) + " in magnitude or are not finite");

    ReduceResult out;
    out.step = drv_.step();
    out.count = raw[0];
    out.components = nc;
    out.s = s;
    out.s_sq = s_sq;
    for (std::uint32_t c = 0; c < nc; ++c) {
        out.sum_raw.push_back(Fixed128::from_limbs(raw[2 * (2 + c)], raw[2 * (2 + c) + 1]));
        out.sum_sq_raw.push_back(Fixed128::from_limbs(raw[2 * (2 + nc + c)], raw[2 * (2 + nc + c) + 1]));
        out.sum.push_back(out.sum_raw.back().to_double(s));
        out.sum_sq.push_back(out.sum_sq_raw.back().to_double(s_sq));
        const std::uint64_t w = raw[2 * slots + c];
        const std::uint32_t lo_bits = static_cast<std::uint32_t>(w), hi_bits = static_cast<std::uint32_t>(w >> 32);
        float lo = 0.0f, hi = 0.0f;
        std::memcpy(&lo, &lo_bits, sizeof lo);
        std::memcpy(&hi, &hi_bits, sizeof hi);
        out.min.push_back(lo);
        out.max.push_back(hi);
    }
    return out;
}

std::size_t DiagState::add_probe_series(ProbeSeries cfg) {
    drv_.check_diagnostic("add_probe_series", true);
    if (cfg.every == 0) refuse("IO-11: a probe series needs every >= 1");
    if (cfg.flush == 0) refuse("IO-11: a probe series needs flush >= 1");
    if (cfg.cells.empty()) refuse("IO-11: a probe series needs at least one cell");
    if (cfg.cells.size() > kMaxProbeCells) refuse("IO-11: a probe series has at most " + std::to_string(kMaxProbeCells) + " cells, " + std::to_string(cfg.cells.size()) + " given");
    const model::FieldSpec& f = checked_field(cfg.field, "IO-11", "probe_", "observe.probes");
    const model::BlockGeometry& block = built_.registry.fields.block();
    const std::uint64_t nx = block.owned[0], ny = block.owned[1], owned = nx * ny * block.owned[2];
    std::vector<std::uint64_t> padded;
    padded.reserve(cfg.cells.size());
    for (const std::uint64_t c : cfg.cells) {
        if (c >= owned) refuse("IO-11: probe cell " + std::to_string(c) + " is outside the block (" + std::to_string(owned) + " owned cells)");
        padded.push_back(block.owned_index(static_cast<std::uint32_t>(c % nx), static_cast<std::uint32_t>((c / nx) % ny), static_cast<std::uint32_t>(c / (nx * ny))));
    }
    const std::uint64_t ring_bytes = static_cast<std::uint64_t>(cfg.flush) * cfg.cells.size() * f.components * sizeof(float);
    const std::uint64_t max_alloc = dev_.info().max_alloc;
    if (max_alloc != 0 && ring_bytes > max_alloc)
        throw Error(ErrorKind::Configuration, "IO-11: the ring of the probe series needs " + std::to_string(ring_bytes) + " bytes (flush " + std::to_string(cfg.flush) + " x " + std::to_string(cfg.cells.size()) + " cells x " +
                                                  std::to_string(f.components) + " components x 4), the largest allocation of the device is " + std::to_string(max_alloc) + "; use a smaller flush");

    Series s;
    s.kernel = "probe_" + cfg.field;
    s.components = f.components;
    backend::BufferDesc rd;
    rd.bytes = ring_bytes;
    s.ring = dev_.allocate(rd);
    backend::BufferDesc cd;
    cd.bytes = padded.size() * sizeof(std::uint64_t);
    s.cells = dev_.allocate(cd);
    backend::Event w = drv_.queue().write(*s.cells, 0, cd.bytes, padded.data());
    w.wait();

    const std::size_t id = next_id_;
    Consumer c;
    c.name = "probe " + cfg.field;
    if (f.persistence == model::Persistence::derived) c.fields.push_back(cfg.field);
    c.start = cfg.start;
    c.every = cfg.every;
    c.on_sample = [this, id](Driver&, std::uint64_t t) { sample(id, t); };
    s.consumer = drv_.add_consumer(std::move(c));
    s.cfg = std::move(cfg);
    series_.emplace(id, std::move(s));
    ++next_id_;
    return id;
}

void DiagState::sample(std::size_t id, std::uint64_t t) {
    if (t == run_start_) return;
    Series& s = series_.at(id);
    const std::uint32_t np = static_cast<std::uint32_t>(s.cfg.cells.size());
    backend::Kernel& k = drv_.kernel(s.kernel);
    k.set("pr_ring", *s.ring);
    k.set("pr_cells", *s.cells);
    k.set("pr_np", np);
    k.set("pr_slot", static_cast<std::uint32_t>(s.pending.size()));
    backend::Launch l;
    l.dims = 1;
    l.global = {(static_cast<std::uint64_t>(np) + kProbeGroup - 1) / kProbeGroup * kProbeGroup, 1, 1};
    l.local = {kProbeGroup, 1, 1};
    (void)drv_.queue().launch(k, l);
    s.pending.push_back(t);
    if (s.pending.size() >= s.cfg.flush) drain(s);
}

void DiagState::drain(Series& s) {
    if (s.pending.empty()) return;
    const std::size_t per = s.cfg.cells.size() * s.components, n = s.pending.size();
    std::vector<float> raw(n * per);
    backend::Event e = drv_.queue().read(*s.ring, 0, raw.size() * sizeof(float), raw.data());
    e.wait();
    for (std::size_t i = 0; i < n; ++i) {
        ProbeSample p;
        p.step = s.pending[i];
        p.values.assign(raw.begin() + static_cast<std::ptrdiff_t>(i * per), raw.begin() + static_cast<std::ptrdiff_t>((i + 1) * per));
        s.done.push_back(std::move(p));
    }
    s.pending.clear();
}

void DiagState::begin_run(std::uint64_t step) { run_start_ = step; }

void DiagState::drain_all() {
    for (auto& [id, s] : series_) drain(s);
}

std::vector<ProbeSample> DiagState::take_probe_series(std::size_t id) {
    drv_.check_diagnostic("take_probe_series", true);
    const auto it = series_.find(id);
    if (it == series_.end()) refuse("IO-11: take_probe_series: no probe series with id " + std::to_string(id));
    drain(it->second);
    std::vector<ProbeSample> out = std::move(it->second.done);
    it->second.done.clear();
    return out;
}

void DiagState::remove_probe_series(std::size_t id) {
    drv_.check_diagnostic("remove_probe_series", true);
    const auto it = series_.find(id);
    if (it == series_.end()) refuse("IO-11: remove_probe_series: no probe series with id " + std::to_string(id));
    drv_.remove_consumer(it->second.consumer);
    drv_.queue().finish();
    series_.erase(it);
}

ReduceResult Driver::reduce(std::string_view field, Box box, std::uint32_t kind_mask, ExactScale scale) { return diag_->reduce(field, box, kind_mask, scale); }
std::size_t Driver::add_probe_series(ProbeSeries series) { return diag_->add_probe_series(std::move(series)); }
std::vector<ProbeSample> Driver::take_probe_series(std::size_t id) { return diag_->take_probe_series(id); }
void Driver::remove_probe_series(std::size_t id) { diag_->remove_probe_series(id); }

}
