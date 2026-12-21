#include "sim/api/particle_ops.hpp"

#include <algorithm>
#include <map>
#include <string>

#include "base/error.hpp"

namespace turbolbm::sim::api {

namespace lag = lagrangian;

std::vector<std::uint64_t> ParticleOps::create(std::vector<lag::ParticleRecord> records) {
    std::vector<std::uint64_t> ids;
    if (records.empty()) return ids;
    std::uint64_t next = 0;
    std::vector<lag::ParticleState> states;
    for (lag::ParticleSet* s : sets_) {
        states.push_back(s->state());
        next = std::max(next, states.back().next_id);
    }
    std::vector<std::vector<lag::ParticleRecord>> per(sets_.size());
    for (std::size_t i = 0; i < records.size(); ++i) {
        records[i].id = next + i;
        ids.push_back(records[i].id);
        per[owner_(records[i].index)].push_back(records[i]);
    }
    {
        std::string text;
        bool over = false;
        for (std::size_t b = 0; b < sets_.size(); ++b) {
            const std::uint64_t after = static_cast<std::uint64_t>(sets_[b]->owned_count()) + per[b].size() + sets_[b]->ghost_count();
            text += (b != 0 ? "; " : "") + std::string("block ") + std::to_string(b) + ": owned " + std::to_string(sets_[b]->owned_count()) + " + " + std::to_string(per[b].size()) + " new + ghost " +
                    std::to_string(sets_[b]->ghost_count()) + " against capacity " + std::to_string(sets_[b]->capacity());
            over = over || after > sets_[b]->capacity();
        }
        if (over)
            throw Error(ErrorKind::Configuration, "EXT-44: creating " + std::to_string(records.size()) + " particles would exceed the capacity of a block (" + text + "); nothing was created and no id was used (EXT-48); raise the capacity of Particles");
    }
    for (std::size_t b = 0; b < sets_.size(); ++b)
        if (!per[b].empty()) sets_[b]->add(per[b]);
    for (std::size_t b = 0; b < sets_.size(); ++b) {
        lag::ParticleState st = sets_[b]->state();
        st.next_id = next + records.size();
        sets_[b]->set_state(st);
    }
    return ids;
}

lag::ParticleImage ParticleOps::image() const {
    std::vector<lag::ParticleImage> images;
    for (const lag::ParticleSet* s : sets_) images.push_back(s->checkpoint_image());
    return lag::merge_images(images);
}

void ParticleOps::set_force(std::span<const std::uint64_t> ids, std::span<const std::array<float, 3>> forces) {
    if (ids.size() != forces.size()) throw Error(ErrorKind::InvalidArgument, "IO-26: set_force: " + std::to_string(ids.size()) + " ids, " + std::to_string(forces.size()) + " forces");
    for (lag::ParticleSet* s : sets_) s->set_force(ids, forces);
}

std::size_t ParticleOps::sampler_open(std::uint32_t slots, lag::SampleSpec spec) {
    std::size_t id = 0;
    for (std::size_t b = 0; b < sets_.size(); ++b) id = sets_[b]->sample_open(slots, spec);
    return id;
}

void ParticleOps::sample(std::size_t sampler, std::uint64_t step) {
    for (lag::ParticleSet* s : sets_) s->sample_take(sampler, step);
}

std::uint32_t ParticleOps::pending(std::size_t sampler) const { return sets_.empty() ? 0u : sets_.front()->sample_pending(sampler); }

std::vector<lag::SampledStep> ParticleOps::flush(std::size_t sampler) {
    std::vector<lag::SampledStep> out;
    for (std::size_t b = 0; b < sets_.size(); ++b) {
        std::vector<lag::SampledStep> part = sets_[b]->sample_flush(sampler);
        if (b == 0) {
            out = std::move(part);
            continue;
        }
        if (part.size() != out.size()) throw Error(ErrorKind::Internal, "IO-26: the blocks hold different numbers of samples");
        for (std::size_t k = 0; k < part.size(); ++k) {
            out[k].owned.insert(out[k].owned.end(), part[k].owned.begin(), part[k].owned.end());
            std::sort(out[k].owned.begin(), out[k].owned.end(), [](const lag::ParticleRecord& x, const lag::ParticleRecord& y) { return x.id < y.id; });
        }
    }
    return out;
}

}
