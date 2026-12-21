#include "render/raster/composite.hpp"

#include <algorithm>
#include <thread>

#include "base/error.hpp"

namespace turbolbm::render {

namespace {

constexpr std::uint32_t kEmpty = 0xFFFFFFFFu;

void composite_rows(std::span<const Frame> blocks, const cam::Basis& basis, const SkySpec& sky, Composite& out, std::uint32_t j0, std::uint32_t j1) {
    for (std::uint32_t j = j0; j < j1; ++j)
        for (std::uint32_t i = 0; i < out.w; ++i) {
            const std::size_t k = static_cast<std::size_t>(j) * out.w + i;
            std::uint64_t best = ~0ull;
            for (const Frame& f : blocks) best = std::min(best, (static_cast<std::uint64_t>(f.depth[k]) << 32) | f.colour[k]);
            const std::uint32_t key = static_cast<std::uint32_t>(best >> 32);
            if (key == kEmpty) {
                float d[3], rgb[3];
                cam::pixel_ray(basis, i, j, d);
                cam::sky_colour(d, sky.nadir.data(), sky.zenith.data(), rgb);
                out.colour[k] = cam::pack_colour(rgb);
            } else {
                out.colour[k] = static_cast<std::uint32_t>(best & 0xFFFFFFFFu);
            }
            out.depth[k] = key;
        }
}

}

Composite composite_blocks(std::span<const Frame> blocks, const CameraSetup& camera, const SkySpec& sky) {
    if (blocks.empty()) throw Error(ErrorKind::InvalidArgument, "GFX-20: compositing needs at least one block frame");
    Composite out;
    out.w = camera.width;
    out.h = camera.height;
    const std::size_t px = static_cast<std::size_t>(out.w) * out.h;
    for (const Frame& f : blocks)
        if (f.w != out.w || f.h != out.h || f.colour.size() != px || f.depth.size() != px)
            throw Error(ErrorKind::InvalidArgument, "GFX-20: a block frame does not have the frame size of camera '" + camera.name + "'");
    out.colour.resize(px);
    out.depth.resize(px);
    const cam::Basis basis = cam::make_basis(camera);
    const unsigned workers = px >= 65536 ? std::min(8u, std::max(1u, std::thread::hardware_concurrency())) : 1u;
    if (workers == 1) {
        composite_rows(blocks, basis, sky, out, 0, out.h);
        return out;
    }
    std::vector<std::thread> pool;
    const std::uint32_t rows = (out.h + workers - 1) / workers;
    for (unsigned t = 0; t < workers; ++t) {
        const std::uint32_t j0 = std::min(out.h, t * rows), j1 = std::min(out.h, j0 + rows);
        if (j0 < j1) pool.emplace_back([&, j0, j1] { composite_rows(blocks, basis, sky, out, j0, j1); });
    }
    for (std::thread& th : pool) th.join();
    return out;
}

std::vector<std::uint8_t> composite_rgba(const Composite& c) {
    std::vector<std::uint8_t> rgba(4 * c.colour.size());
    for (std::size_t i = 0; i < c.colour.size(); ++i) {
        rgba[4 * i + 0] = static_cast<std::uint8_t>(c.colour[i] & 0xFFu);
        rgba[4 * i + 1] = static_cast<std::uint8_t>((c.colour[i] >> 8) & 0xFFu);
        rgba[4 * i + 2] = static_cast<std::uint8_t>((c.colour[i] >> 16) & 0xFFu);
        rgba[4 * i + 3] = 255;
    }
    return rgba;
}

}
