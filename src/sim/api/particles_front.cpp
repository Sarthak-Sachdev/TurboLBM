#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstring>
#include <utility>

#include <toml++/toml.hpp>

#include "base/error.hpp"
#include "sim/api/impl.hpp"
#include "sim/api/support.hpp"
#include "sim/io/checkpoint/config_toml.hpp"
#include "sim/lagrangian/particle_pass.hpp"

namespace turbolbm {

namespace sa = turbolbm::sim::api;
namespace lag = turbolbm::sim::lagrangian;
namespace out = turbolbm::sim::out;
namespace ck = turbolbm::sim::ckpt;
using turbolbm::Error;
using turbolbm::ErrorKind;

namespace {

[[noreturn]] void bad(const std::string& msg) { throw Error(ErrorKind::InvalidArgument, msg); }
[[noreturn]] void refuse(const std::string& msg) { throw Error(ErrorKind::Configuration, msg); }

std::string lower(std::string s) {
    for (char& c : s) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    return s;
}

std::vector<lag::ParticleRecord> make_records(const std::vector<std::array<double, 3>>& positions, const std::string& kind, const std::vector<std::array<double, 3>>& force, bool si, const std::optional<turbolbm::sim::Units>& units) {
    const std::string k = lower(kind);
    if (k != "tracer" && k != "force") bad("IO-26: the particle kind '" + kind + "' is none of tracer, force");
    if (k == "force" && force.size() != positions.size()) bad("IO-26: force-carrying particles need one force vector per position (" + std::to_string(positions.size()) + " positions, " + std::to_string(force.size()) + " forces)");
    if (k == "tracer" && !force.empty() && force.size() != positions.size()) bad("IO-26: " + std::to_string(positions.size()) + " positions, " + std::to_string(force.size()) + " forces");
    if (si && !units) bad("IO-2: positions given in SI units need the units option");
    std::vector<lag::ParticleRecord> v(positions.size());
    for (std::size_t i = 0; i < positions.size(); ++i) {
        lag::ParticleRecord& r = v[i];
        r = lag::ParticleRecord{};
        for (std::size_t a = 0; a < 3; ++a) {
            double x = positions[i][a];
            if (!std::isfinite(x)) bad("IO-26: the position of particle " + std::to_string(i) + " is not finite");
            if (si) x /= units->m();
            const double f = std::floor(x);
            if (!(std::fabs(f) < 2147483647.0)) bad("IO-26: the position of particle " + std::to_string(i) + " is outside the range of the cell index");
            r.index[a] = static_cast<std::int32_t>(f);
            r.offset[a] = static_cast<float>(x - f);
            if (k == "force") {
                if (!std::isfinite(force[i][a])) bad("IO-26: the force of particle " + std::to_string(i) + " is not finite");
                r.force[a] = static_cast<float>(force[i][a]);
            }
        }
        r.active = 1;
        r.kind = k == "force" ? lag::kKindForceCarrying : lag::kKindTracer;
    }
    return v;
}

}

const Particles& Simulation::Impl::particle_decl(const std::string& name) const {
    for (const Particles& p : opt.particles)
        if (p.name == name) return p;
    bad("IO-29: no particle set named '" + name + "' is declared (Options::particles, lb.Particles)");
}

void Simulation::Impl::particles_add(const std::string& set, std::vector<std::array<double, 3>> positions, std::string kind, std::vector<std::array<double, 3>> force, bool si) {
    (void)particle_decl(set);
    std::vector<lag::ParticleRecord> records = make_records(positions, kind, force, si, units);
    if (finalized) {
        engine->particle_create(std::move(records));
        return;
    }
    PendingParticles p;
    p.set = set;
    p.kind = std::move(kind);
    p.positions = std::move(positions);
    p.force = std::move(force);
    p.si = si;
    pending_particles.push_back(std::move(p));
}

void Simulation::Impl::apply_pending_particles() {
    std::vector<lag::ParticleRecord> all;
    for (const PendingParticles& p : pending_particles) {
        std::vector<lag::ParticleRecord> r = make_records(p.positions, p.kind, p.force, p.si, units);
        all.insert(all.end(), r.begin(), r.end());
    }
    if (!all.empty()) engine->particle_create(std::move(all));
}

void Simulation::Impl::particles_set_force(const std::string& set, std::vector<std::uint64_t> ids, std::vector<std::array<double, 3>> forces) {
    (void)particle_decl(set);
    finalize();
    if (ids.size() != forces.size()) bad("IO-26: set_force: " + std::to_string(ids.size()) + " ids, " + std::to_string(forces.size()) + " forces");
    std::vector<std::array<float, 3>> f(forces.size());
    for (std::size_t i = 0; i < forces.size(); ++i)
        for (std::size_t a = 0; a < 3; ++a) {
            if (!std::isfinite(forces[i][a])) bad("IO-26: the force of particle " + std::to_string(ids[i]) + " is not finite");
            f[i][a] = static_cast<float>(forces[i][a]);
        }
    engine->particle_set_force(ids, f);
}

lag::ParticleImage Simulation::Impl::particles_image(const std::string& set) {
    (void)particle_decl(set);
    finalize();
    return engine->particle_image();
}

void ParticleHandle::add(std::vector<std::array<double, 3>> positions, std::string kind, std::vector<std::array<double, 3>> force, bool si) {
    static_cast<Simulation::Impl*>(impl_)->particles_add(name_, std::move(positions), std::move(kind), std::move(force), si);
}
void ParticleHandle::set_force(std::vector<std::uint64_t> ids, std::vector<std::array<double, 3>> forces) {
    static_cast<Simulation::Impl*>(impl_)->particles_set_force(name_, std::move(ids), std::move(forces));
}
std::vector<std::array<double, 3>> ParticleHandle::positions() {
    const lag::ParticleImage im = static_cast<Simulation::Impl*>(impl_)->particles_image(name_);
    std::vector<std::array<double, 3>> v;
    v.reserve(im.owned.size());
    for (const lag::ParticleRecord& r : im.owned) v.push_back({static_cast<double>(r.index[0]) + static_cast<double>(r.offset[0]), static_cast<double>(r.index[1]) + static_cast<double>(r.offset[1]), static_cast<double>(r.index[2]) + static_cast<double>(r.offset[2])});
    return v;
}
std::vector<std::uint64_t> ParticleHandle::ids() {
    const lag::ParticleImage im = static_cast<Simulation::Impl*>(impl_)->particles_image(name_);
    std::vector<std::uint64_t> v;
    for (const lag::ParticleRecord& r : im.owned) v.push_back(r.id);
    return v;
}
std::vector<std::uint8_t> ParticleHandle::active() {
    const lag::ParticleImage im = static_cast<Simulation::Impl*>(impl_)->particles_image(name_);
    std::vector<std::uint8_t> v;
    for (const lag::ParticleRecord& r : im.owned) v.push_back(r.active);
    return v;
}
ParticleCounters ParticleHandle::counters() {
    const lag::ParticleImage im = static_cast<Simulation::Impl*>(impl_)->particles_image(name_);
    ParticleCounters c;
    c.lost_count = im.state.lost_count;
    for (std::size_t a = 0; a < 3; ++a) c.lost_force[a] = im.state.lost_force[a].to_double(lag::kLostForceScale);
    c.next_id = im.state.next_id;
    return c;
}

void Simulation::Impl::output_particles(std::string path, std::string set, std::vector<std::string> attributes, std::uint64_t every, std::uint32_t flush, std::vector<std::string> formats) {
    require_open("output_particles");
    if (path.empty()) bad("IO-26: a particle output needs a directory");
    (void)particle_decl(set);
    if (every == 0) bad("IO-26: every must be at least 1");
    if (flush < 100 || flush > 1000) refuse("IO-26: flush = " + std::to_string(flush) + " is outside 100 to 1000 (the samples are flushed to the host every `flush` samples)");
    if (formats.empty()) bad("IO-15: an output needs at least one format");
    for (const std::string& f : formats)
        if (f != "vtkhdf" && f != "vtk") bad("IO-15: format '" + f + "' is none of vtkhdf, vtk");
    lag::SampleSpec spec;
    for (const std::string& a : attributes) {
        if (a == "id") continue;
        else if (a == "kind") spec.kind = true;
        else if (a == "force") spec.force = true;
        else if (a == "u_prev") spec.u_prev = true;
        else if (a != "active") bad("IO-26: the particle attribute '" + a + "' cannot be written (id, kind, active, force, u_prev)");
    }
    ParticleOutDecl o;
    o.path = std::filesystem::absolute(sa::path_from_utf8(path));
    o.set = std::move(set);
    o.attributes = std::move(attributes);
    o.every = every;
    o.flush = flush;
    o.formats = std::move(formats);
    o.spec = spec;
    std::size_t same = 0;
    for (const ParticleOutDecl& e : pouts) same += e.path == o.path;
    o.series = same == 0 ? std::string("particles") : "particles_" + std::to_string(same);
    pouts.push_back(std::move(o));
}

void Simulation::Impl::open_particle_samplers() {
    for (ParticleOutDecl& o : pouts) {
        const std::uint32_t cap = engine->particle_capacity();
        const std::uint64_t bytes = lag::ParticleSet::sample_buffer_bytes(cap, o.flush, o.spec);
        for (const sa::DeviceUse& u : engine->device_infos()) {
            const std::uint64_t quarter = u.info.mem_bytes / 4, largest = u.info.max_alloc;
            if ((quarter != 0 && bytes > quarter) || (largest != 0 && bytes > largest))
                refuse("IO-26: the sample buffer of the particle output " + sa::path_to_utf8(o.path) + " would take " + std::to_string(bytes) + " bytes per block (flush " + std::to_string(o.flush) + " x (8 + capacity " + std::to_string(cap) +
                       " x " + std::to_string(bytes / std::max<std::uint64_t>(o.flush, 1) / std::max<std::uint32_t>(cap, 1)) + " bytes of attributes)), more than a quarter of the memory (" + std::to_string(quarter) + ") or the largest allocation (" +
                       std::to_string(largest) + ") of device " + u.info.name + "; lower flush or the capacity of the particle set");
        }
        o.sampler = engine->particle_sampler_open(o.flush, o.spec);
    }
}

void Simulation::Impl::sample_particles(std::uint64_t t) {
    for (ParticleOutDecl& o : pouts) {
        if (o.every == 0 || t == 0 || t % o.every != 0 || o.sampler == npos) continue;
        engine->particle_sample(o.sampler, t);
        if (engine->particle_pending(o.sampler) >= o.flush) flush_particle_outputs();
    }
}

void Simulation::Impl::flush_particle_outputs() {
    for (ParticleOutDecl& o : pouts) {
        if (o.sampler == npos || !o.writer || engine->particle_pending(o.sampler) == 0) continue;
        const std::vector<lag::SampledStep> batch = engine->particle_sample_flush(o.sampler);
        for (const lag::SampledStep& st : batch) {
            out::ParticleSnapshot snap;
            snap.step = st.step;
            const std::size_t n = st.owned.size();
            snap.points.reserve(n);
            for (const lag::ParticleRecord& r : st.owned)
                snap.points.push_back({static_cast<float>(static_cast<double>(r.index[0]) + static_cast<double>(r.offset[0])), static_cast<float>(static_cast<double>(r.index[1]) + static_cast<double>(r.offset[1])),
                                       static_cast<float>(static_cast<double>(r.index[2]) + static_cast<double>(r.offset[2]))});
            for (const std::string& a : o.attributes) {
                out::ParticleAttribute at;
                at.name = a;
                if (a == "id") {
                    std::vector<std::int64_t> v(n);
                    for (std::size_t i = 0; i < n; ++i) v[i] = static_cast<std::int64_t>(st.owned[i].id);
                    at.values = std::move(v);
                } else if (a == "kind" || a == "active") {
                    std::vector<std::uint8_t> v(n);
                    for (std::size_t i = 0; i < n; ++i) v[i] = a == "kind" ? st.owned[i].kind : st.owned[i].active;
                    at.values = std::move(v);
                } else {
                    at.components = 3;
                    std::vector<float> v(3 * n);
                    for (std::size_t i = 0; i < n; ++i)
                        for (std::size_t c = 0; c < 3; ++c) v[3 * i + c] = a == "force" ? st.owned[i].force[c] : st.owned[i].u_prev[c];
                    at.values = std::move(v);
                }
                snap.attributes.push_back(std::move(at));
            }
            o.writer->write(snap);
        }
        o.writer->write_series();
    }
}

std::string Simulation::Impl::particles_text() const {
    const auto q = [](const std::string& s) { return ck::quote_toml(s); };
    const auto hx = [](double v) { return ck::quote_toml(sa::double_bits(v)); };
    std::string t;
    if (opt.thermal) {
        const Thermal& th = *opt.thermal;
        t += "[thermal]\n";
        if (th.alpha) t += "alpha = " + hx(*th.alpha) + "\n";
        if (th.tau) t += "tau = " + hx(*th.tau) + "\n";
        t += "beta = " + hx(th.beta) + "\nT0 = " + hx(th.T0) + "\n";
        if (th.T_ref) t += "T_ref = " + hx(*th.T_ref) + "\n";
        t += "gravity = [" + hx(th.gravity[0]) + ", " + hx(th.gravity[1]) + ", " + hx(th.gravity[2]) + "]\n";
        if (th.storage) t += "storage = " + q(*th.storage) + "\n";
        t += "\n";
    }
    for (const Particles& p : opt.particles)
        t += "[[particles_set]]\nname = " + q(p.name) + "\nkernel = " + q(p.kernel) + "\nintegrator = " + q(p.integrator) + "\ncoupling = " + q(p.coupling) + "\ncapacity = " + std::to_string(p.capacity) + "\n\n";
    for (const ParticleOutDecl& o : pouts) {
        std::string attrs = "[", fmts = "[";
        for (std::size_t i = 0; i < o.attributes.size(); ++i) attrs += (i ? ", " : "") + q(o.attributes[i]);
        for (std::size_t i = 0; i < o.formats.size(); ++i) fmts += (i ? ", " : "") + q(o.formats[i]);
        t += "[[particles_output]]\npath = " + q(sa::path_to_utf8(o.path)) + "\nset = " + q(o.set) + "\nattributes = " + attrs + "]\nevery = " + std::to_string(o.every) + "\nflush = " + std::to_string(o.flush) + "\nformats = " + fmts + "]\n";
        if (ckpt) {
            const std::filesystem::path rel = o.path.lexically_relative(ckpt->path);
            if (!rel.empty()) t += "rel = " + q(sa::path_to_utf8(rel)) + "\n";
        }
        t += "\n";
    }
    return t;
}

}
