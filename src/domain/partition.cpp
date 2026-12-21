#include "domain/partition.hpp"

#include <algorithm>
#include <string>
#include <utility>

#include "base/error.hpp"

namespace turbolbm::domain {

namespace {

constexpr char kAxis[3] = {'x', 'y', 'z'};

[[noreturn]] void config_error(const std::string& msg) { throw Error(ErrorKind::Configuration, msg); }
[[noreturn]] void arg_error(const std::string& msg) { throw Error(ErrorKind::InvalidArgument, "DEV-3: " + msg); }

}

int offset_code(const Offset& o) { return (o[0] + 1) + 3 * (o[1] + 1) + 9 * (o[2] + 1); }

std::array<std::uint32_t, 3> Block::pad() const {
    std::array<std::uint32_t, 3> p{};
    for (int a = 0; a < 3; ++a) p[a] = split[a] ? halo : 0u;
    return p;
}

std::array<std::uint32_t, 3> Block::padded() const {
    const auto p = pad();
    std::array<std::uint32_t, 3> q{};
    for (int a = 0; a < 3; ++a) q[a] = owned[a] + 2 * p[a];
    return q;
}

std::uint64_t Block::cells_padded() const {
    const auto q = padded();
    return static_cast<std::uint64_t>(q[0]) * q[1] * q[2];
}

Partition::Partition(PartitionSpec spec) : spec_(std::move(spec)) {
    for (int a = 0; a < 3; ++a)
        if (spec_.global[a] == 0) config_error(std::string("DEV-3: global extent along ") + kAxis[a] + " is zero");
    if (spec_.devices == 0) config_error("DEV-1: devices must be at least 1, got 0");
    if (spec_.halo != 1 && spec_.halo != 2) config_error("DEV-15: halo width must be 1 or 2, got " + std::to_string(spec_.halo));

    std::array<std::vector<std::uint32_t>, 3> starts, extents;
    for (int a = 0; a < 3; ++a) {
        const auto& cuts = spec_.cuts[a];
        std::uint32_t prev = 0;
        for (const std::uint32_t c : cuts) {
            if (c <= prev || c >= spec_.global[a])
                config_error(std::string("DEV-3: cut ") + std::to_string(c) + " along " + kAxis[a] + " is not strictly increasing within (0, " +
                             std::to_string(spec_.global[a]) + ")");
            prev = c;
        }
        starts[a].push_back(0);
        starts[a].insert(starts[a].end(), cuts.begin(), cuts.end());
        nb_[a] = static_cast<std::uint32_t>(starts[a].size());
        for (std::size_t i = 0; i < starts[a].size(); ++i) {
            const std::uint32_t end = i + 1 < starts[a].size() ? starts[a][i + 1] : spec_.global[a];
            extents[a].push_back(end - starts[a][i]);
        }
    }
    for (int a = 0; a < 3; ++a) {
        if (nb_[a] < 2) continue;
        for (std::size_t i = 0; i < extents[a].size(); ++i)
            if (extents[a][i] < spec_.halo)
                config_error(std::string("DEV-3: owned extent ") + std::to_string(extents[a][i]) + " of block " + std::to_string(i) + " along " +
                             kAxis[a] + " is below the halo width " + std::to_string(spec_.halo) + " (halo)");
    }

    const std::uint32_t count = nb_[0] * nb_[1] * nb_[2];
    if (!spec_.device_of_block.empty()) {
        if (spec_.device_of_block.size() != count)
            config_error("DEV-1: device_of_block has " + std::to_string(spec_.device_of_block.size()) + " entries for " + std::to_string(count) + " blocks");
        for (const std::uint32_t d : spec_.device_of_block)
            if (d >= spec_.devices) config_error("DEV-1: device " + std::to_string(d) + " in device_of_block is not below devices = " + std::to_string(spec_.devices));
    }

    blocks_.resize(count);
    for (std::uint32_t i = 0; i < count; ++i) {
        Block& b = blocks_[i];
        b.index = i;
        b.coord = {i % nb_[0], (i / nb_[0]) % nb_[1], i / (nb_[0] * nb_[1])};
        for (int a = 0; a < 3; ++a) {
            b.origin[a] = starts[a][b.coord[a]];
            b.owned[a] = extents[a][b.coord[a]];
            b.split[a] = nb_[a] > 1;
        }
        b.halo = spec_.halo;
        b.device = spec_.device_of_block.empty() ? 0u : spec_.device_of_block[i];
        b.level = 0;
    }
}

std::vector<Offset> Partition::offsets(std::uint32_t block) const {
    if (block >= blocks_.size()) arg_error("offsets: block " + std::to_string(block) + " is not below the block count " + std::to_string(blocks_.size()));
    std::vector<Offset> out;
    const bool sx = nb_[0] > 1, sy = nb_[1] > 1, sz = nb_[2] > 1;
    for (int oz = sz ? -1 : 0; oz <= (sz ? 1 : 0); ++oz)
        for (int oy = sy ? -1 : 0; oy <= (sy ? 1 : 0); ++oy)
            for (int ox = sx ? -1 : 0; ox <= (sx ? 1 : 0); ++ox) {
                if (ox == 0 && oy == 0 && oz == 0) continue;
                out.push_back({ox, oy, oz});
            }
    return out;
}

std::optional<std::uint32_t> Partition::neighbour(std::uint32_t block, const Offset& o) const {
    if (block >= blocks_.size()) arg_error("neighbour: block " + std::to_string(block) + " is not below the block count " + std::to_string(blocks_.size()));
    for (int a = 0; a < 3; ++a)
        if (o[a] < -1 || o[a] > 1) arg_error(std::string("neighbour: offset component along ") + kAxis[a] + " is " + std::to_string(o[a]) + ", not in -1..1");
    if (o[0] == 0 && o[1] == 0 && o[2] == 0) return std::nullopt;
    const Block& b = blocks_[block];
    std::array<std::uint32_t, 3> c{};
    for (int a = 0; a < 3; ++a) {
        if (o[a] == 0) {
            c[a] = b.coord[a];
            continue;
        }
        if (nb_[a] < 2) return std::nullopt;
        const long long n = nb_[a];
        long long v = static_cast<long long>(b.coord[a]) + o[a];
        if (v < 0 || v >= n) {
            if (!spec_.periodic[a]) return std::nullopt;
            v = ((v % n) + n) % n;
        }
        c[a] = static_cast<std::uint32_t>(v);
    }
    return c[0] + nb_[0] * (c[1] + nb_[1] * c[2]);
}

std::uint32_t Partition::owner(const std::array<std::uint32_t, 3>& g) const {
    for (int a = 0; a < 3; ++a)
        if (g[a] >= spec_.global[a]) arg_error(std::string("owner: global cell coordinate ") + std::to_string(g[a]) + " along " + kAxis[a] + " is outside the grid of " + std::to_string(spec_.global[a]) + " cells");
    std::array<std::uint32_t, 3> c{};
    for (int a = 0; a < 3; ++a) {
        const auto& cuts = spec_.cuts[a];
        c[a] = static_cast<std::uint32_t>(std::upper_bound(cuts.begin(), cuts.end(), g[a]) - cuts.begin());
    }
    return c[0] + nb_[0] * (c[1] + nb_[1] * c[2]);
}

std::optional<std::array<std::uint32_t, 3>> Partition::global_of(std::uint32_t block, std::uint64_t n) const {
    if (block >= blocks_.size()) arg_error("global_of: block " + std::to_string(block) + " is not below the block count " + std::to_string(blocks_.size()));
    if (n >= blocks_[block].cells_padded()) arg_error("global_of: local index " + std::to_string(n) + " is not below cells_padded " + std::to_string(blocks_[block].cells_padded()));
    const Block& b = blocks_[block];
    const auto pd = b.padded();
    const auto pad = b.pad();
    const std::uint64_t lc[3] = {n % pd[0], (n / pd[0]) % pd[1], n / (static_cast<std::uint64_t>(pd[0]) * pd[1])};
    std::array<std::uint32_t, 3> g{};
    for (int a = 0; a < 3; ++a) {
        const long long ga = spec_.global[a];
        long long v = static_cast<long long>(b.origin[a]) + static_cast<long long>(lc[a]) - static_cast<long long>(pad[a]);
        if (v < 0 || v >= ga) {
            if (!spec_.periodic[a]) return std::nullopt;
            v = ((v % ga) + ga) % ga;
        }
        g[a] = static_cast<std::uint32_t>(v);
    }
    return g;
}

bool Partition::is_owned(std::uint32_t block, std::uint64_t n) const {
    if (block >= blocks_.size()) arg_error("is_owned: block " + std::to_string(block) + " is not below the block count " + std::to_string(blocks_.size()));
    if (n >= blocks_[block].cells_padded()) arg_error("is_owned: local index " + std::to_string(n) + " is not below cells_padded " + std::to_string(blocks_[block].cells_padded()));
    const Block& b = blocks_[block];
    const auto pd = b.padded();
    const auto pad = b.pad();
    const std::uint64_t lc[3] = {n % pd[0], (n / pd[0]) % pd[1], n / (static_cast<std::uint64_t>(pd[0]) * pd[1])};
    for (int a = 0; a < 3; ++a)
        if (lc[a] < pad[a] || lc[a] >= static_cast<std::uint64_t>(pad[a]) + b.owned[a]) return false;
    return true;
}

std::optional<std::uint64_t> Partition::local_owned(std::uint32_t block, const std::array<std::uint32_t, 3>& g) const {
    if (block >= blocks_.size()) arg_error("local_owned: block " + std::to_string(block) + " is not below the block count " + std::to_string(blocks_.size()));
    for (int a = 0; a < 3; ++a)
        if (g[a] >= spec_.global[a]) arg_error(std::string("local_owned: global cell coordinate ") + std::to_string(g[a]) + " along " + kAxis[a] + " is outside the grid of " + std::to_string(spec_.global[a]) + " cells");
    const Block& b = blocks_[block];
    const auto pad = b.pad();
    std::uint64_t l[3];
    for (int a = 0; a < 3; ++a) {
        if (g[a] < b.origin[a] || g[a] >= b.origin[a] + b.owned[a]) return std::nullopt;
        l[a] = g[a] - b.origin[a] + pad[a];
    }
    const auto pd = b.padded();
    return l[0] + static_cast<std::uint64_t>(pd[0]) * (l[1] + static_cast<std::uint64_t>(pd[1]) * l[2]);
}

PartitionSpec default_partition(std::array<std::uint32_t, 3> global, std::uint32_t devices, std::uint32_t halo) {
    PartitionSpec s;
    s.global = global;
    s.halo = halo;
    s.devices = devices;
    if (devices == 0) config_error("DEV-1: devices must be at least 1, got 0");
    int axis = 0;
    for (int a = 1; a < 3; ++a)
        if (global[a] > global[axis]) axis = a;
    if (devices > global[axis])
        config_error("DEV-1: " + std::to_string(devices) + " devices exceed the " + std::to_string(global[axis]) + " cells of the longest axis " + kAxis[axis]);
    if (devices > 1) {
        const std::uint32_t q = global[axis] / devices, r = global[axis] % devices;
        std::uint32_t at = 0;
        for (std::uint32_t i = 0; i + 1 < devices; ++i) {
            at += q + (i < r ? 1u : 0u);
            s.cuts[axis].push_back(at);
        }
    }
    s.device_of_block.resize(devices);
    for (std::uint32_t i = 0; i < devices; ++i) s.device_of_block[i] = i;
    return s;
}

}
