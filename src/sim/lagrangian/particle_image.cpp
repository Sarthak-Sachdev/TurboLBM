#include <algorithm>
#include <cstring>
#include <string>

#include "base/error.hpp"
#include "sim/lagrangian/particle_set.hpp"

namespace turbolbm::sim::lagrangian {

namespace {

constexpr char kMagic[8] = {'O', 'L', 'B', 'X', 'P', 'I', 'M', 'G'};
constexpr std::uint32_t kVersion = 1;
constexpr std::size_t kHeaderBytes = 8 + 4 + 4 + 8 + 3 * 8 + 3 * 16 + 8;
constexpr std::size_t kRecordBytes = 8 + 12 + 12 + 12 + 12 + 3;

void put64(std::vector<std::uint8_t>& out, std::uint64_t v) {
    for (int i = 0; i < 8; ++i) out.push_back(static_cast<std::uint8_t>(v >> (8 * i)));
}
void put32(std::vector<std::uint8_t>& out, std::uint32_t v) {
    for (int i = 0; i < 4; ++i) out.push_back(static_cast<std::uint8_t>(v >> (8 * i)));
}

std::uint64_t get64(const std::uint8_t* p) {
    std::uint64_t v = 0;
    for (int i = 0; i < 8; ++i) v |= static_cast<std::uint64_t>(p[i]) << (8 * i);
    return v;
}
std::uint32_t get32(const std::uint8_t* p) {
    std::uint32_t v = 0;
    for (int i = 0; i < 4; ++i) v |= static_cast<std::uint32_t>(p[i]) << (8 * i);
    return v;
}

std::uint32_t float_bits(float f) {
    std::uint32_t u;
    std::memcpy(&u, &f, 4);
    return u;
}
float bits_float(std::uint32_t u) {
    float f;
    std::memcpy(&f, &u, 4);
    return f;
}

}

std::vector<std::uint8_t> serialise(const ParticleImage& img) {
    std::vector<std::uint8_t> out;
    out.reserve(kHeaderBytes + img.owned.size() * kRecordBytes);
    out.insert(out.end(), kMagic, kMagic + 8);
    put32(out, kVersion);
    put32(out, 0);
    put64(out, img.state.next_id);
    for (const std::uint64_t c : img.state.lost_count) put64(out, c);
    for (const Fixed128& f : img.state.lost_force) {
        put64(out, f.lo());
        put64(out, static_cast<std::uint64_t>(f.hi()));
    }
    put64(out, img.owned.size());
    for (const ParticleRecord& r : img.owned) {
        put64(out, r.id);
        for (const std::int32_t v : r.index) put32(out, static_cast<std::uint32_t>(v));
        for (const float v : r.offset) put32(out, float_bits(v));
        for (const float v : r.force) put32(out, float_bits(v));
        for (const float v : r.u_prev) put32(out, float_bits(v));
        out.push_back(r.active);
        out.push_back(r.kind);
        out.push_back(r.u_prev_valid);
    }
    return out;
}

ParticleImage deserialise(std::span<const std::uint8_t> bytes) {
    if (bytes.size() < kHeaderBytes) throw Error(ErrorKind::Io, "EXT-35: particle image of " + std::to_string(bytes.size()) + " bytes is shorter than its header (" + std::to_string(kHeaderBytes) + ")");
    const std::uint8_t* p = bytes.data();
    if (std::memcmp(p, kMagic, 8) != 0) throw Error(ErrorKind::Io, "EXT-35: not a particle image (bad magic)");
    if (get32(p + 8) != kVersion) throw Error(ErrorKind::Io, "EXT-35: unsupported particle image version " + std::to_string(get32(p + 8)));
    ParticleImage img;
    std::size_t o = 16;
    img.state.next_id = get64(p + o);
    o += 8;
    for (std::uint64_t& c : img.state.lost_count) {
        c = get64(p + o);
        o += 8;
    }
    for (Fixed128& f : img.state.lost_force) {
        f = Fixed128::from_limbs(get64(p + o), get64(p + o + 8));
        o += 16;
    }
    const std::uint64_t n = get64(p + o);
    o += 8;
    const std::uint64_t avail = bytes.size() - o;
    if (avail % kRecordBytes != 0 || avail / kRecordBytes != n)
        throw Error(ErrorKind::Io, "EXT-35: particle image holds " + std::to_string(avail) + " record bytes, " + std::to_string(n) + " records of " + std::to_string(kRecordBytes) + " bytes declared");
    img.owned.resize(static_cast<std::size_t>(n));
    for (ParticleRecord& r : img.owned) {
        r.id = get64(p + o);
        o += 8;
        for (std::int32_t& v : r.index) {
            v = static_cast<std::int32_t>(get32(p + o));
            o += 4;
        }
        for (float& v : r.offset) {
            v = bits_float(get32(p + o));
            o += 4;
        }
        for (float& v : r.force) {
            v = bits_float(get32(p + o));
            o += 4;
        }
        for (float& v : r.u_prev) {
            v = bits_float(get32(p + o));
            o += 4;
        }
        r.active = p[o++];
        r.kind = p[o++];
        r.u_prev_valid = p[o++];
    }
    return img;
}

ParticleImage merge_images(std::span<const ParticleImage> images) {
    ParticleImage out;
    for (const ParticleImage& im : images) {
        out.owned.insert(out.owned.end(), im.owned.begin(), im.owned.end());
        out.state.next_id = std::max(out.state.next_id, im.state.next_id);
        for (int k = 0; k < 3; ++k) {
            out.state.lost_count[k] += im.state.lost_count[k];
            out.state.lost_force[k] += im.state.lost_force[k];
        }
    }
    std::stable_sort(out.owned.begin(), out.owned.end(), [](const ParticleRecord& a, const ParticleRecord& b) { return a.id < b.id; });
    for (std::size_t i = 1; i < out.owned.size(); ++i)
        if (out.owned[i - 1].id == out.owned[i].id)
            throw Error(ErrorKind::InvalidArgument, "EXT-48: particle id " + std::to_string(out.owned[i].id) + " is owned by more than one block in the images to merge");
    return out;
}

}
