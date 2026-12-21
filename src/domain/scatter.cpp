#include "domain/scatter.hpp"

#include <cstring>
#include <string>

#include "base/error.hpp"

namespace turbolbm::domain {

namespace {

[[noreturn]] void arg_error(const std::string& msg) { throw Error(ErrorKind::InvalidArgument, "DEV-3: " + msg); }

std::array<std::vector<long long>, 3> axis_map(const Partition& p, const Block& b) {
    std::array<std::vector<long long>, 3> m;
    const auto pd = b.padded();
    const auto pad = b.pad();
    for (int a = 0; a < 3; ++a) {
        const long long ga = p.spec().global[a];
        m[a].resize(pd[a]);
        for (std::uint32_t l = 0; l < pd[a]; ++l) {
            long long v = static_cast<long long>(b.origin[a]) + l - pad[a];
            if (v < 0 || v >= ga) v = p.spec().periodic[a] ? ((v % ga) + ga) % ga : -1;
            m[a][l] = v;
        }
    }
    return m;
}

}

std::vector<std::byte> scatter(const Partition& p, std::uint32_t block, std::span<const std::byte> global, std::uint32_t elem_bytes,
                               std::uint32_t components, std::span<const std::byte> beyond) {
    if (block >= p.blocks().size()) arg_error("scatter: block " + std::to_string(block) + " is not below the block count " + std::to_string(p.blocks().size()));
    const Block& b = p.blocks()[block];
    const auto& g = p.spec().global;
    const std::uint64_t N = static_cast<std::uint64_t>(g[0]) * g[1] * g[2];
    const std::uint64_t Np = b.cells_padded();
    if (global.size() != N * components * elem_bytes) arg_error("scatter: global array has " + std::to_string(global.size()) + " bytes, expected " + std::to_string(N * components * elem_bytes));
    if (beyond.size() != elem_bytes) arg_error("scatter: `beyond` has " + std::to_string(beyond.size()) + " bytes, expected " + std::to_string(elem_bytes));
    std::vector<std::byte> local(static_cast<std::size_t>(Np) * components * elem_bytes);
    const auto m = axis_map(p, b);
    const auto pd = b.padded();
    std::uint64_t n = 0;
    for (std::uint32_t z = 0; z < pd[2]; ++z)
        for (std::uint32_t y = 0; y < pd[1]; ++y)
            for (std::uint32_t x = 0; x < pd[0]; ++x, ++n) {
                const bool out = m[0][x] < 0 || m[1][y] < 0 || m[2][z] < 0;
                const std::uint64_t gn = out ? 0 : static_cast<std::uint64_t>(m[0][x]) + static_cast<std::uint64_t>(g[0]) * (m[1][y] + static_cast<std::uint64_t>(g[1]) * m[2][z]);
                for (std::uint32_t c = 0; c < components; ++c) {
                    std::byte* dst = local.data() + (static_cast<std::size_t>(c) * Np + n) * elem_bytes;
                    const std::byte* src = out ? beyond.data() : global.data() + (static_cast<std::size_t>(c) * N + gn) * elem_bytes;
                    std::memcpy(dst, src, elem_bytes);
                }
            }
    return local;
}

void gather(const Partition& p, std::uint32_t block, std::span<const std::byte> local, std::span<std::byte> global, std::uint32_t elem_bytes,
            std::uint32_t components) {
    if (block >= p.blocks().size()) arg_error("gather: block " + std::to_string(block) + " is not below the block count " + std::to_string(p.blocks().size()));
    const Block& b = p.blocks()[block];
    const auto& g = p.spec().global;
    const std::uint64_t N = static_cast<std::uint64_t>(g[0]) * g[1] * g[2];
    const std::uint64_t Np = b.cells_padded();
    if (global.size() != N * components * elem_bytes) arg_error("gather: global array has " + std::to_string(global.size()) + " bytes, expected " + std::to_string(N * components * elem_bytes));
    if (local.size() != Np * components * elem_bytes) arg_error("gather: local array has " + std::to_string(local.size()) + " bytes, expected " + std::to_string(Np * components * elem_bytes));
    const auto pad = b.pad();
    const auto pd = b.padded();
    for (std::uint32_t z = 0; z < b.owned[2]; ++z)
        for (std::uint32_t y = 0; y < b.owned[1]; ++y)
            for (std::uint32_t x = 0; x < b.owned[0]; ++x) {
                const std::uint64_t n = (x + pad[0]) + static_cast<std::uint64_t>(pd[0]) * ((y + pad[1]) + static_cast<std::uint64_t>(pd[1]) * (z + pad[2]));
                const std::uint64_t gn = (b.origin[0] + x) + static_cast<std::uint64_t>(g[0]) * ((b.origin[1] + y) + static_cast<std::uint64_t>(g[1]) * (b.origin[2] + z));
                for (std::uint32_t c = 0; c < components; ++c)
                    std::memcpy(global.data() + (static_cast<std::size_t>(c) * N + gn) * elem_bytes, local.data() + (static_cast<std::size_t>(c) * Np + n) * elem_bytes, elem_bytes);
            }
}

}
