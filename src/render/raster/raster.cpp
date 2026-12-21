#include "render/raster/raster.hpp"

#include <bit>

#include "base/error.hpp"
#include "render/core/block_renderer.hpp"
#include "render/core/sections.hpp"

namespace turbolbm::render {

std::array<std::uint32_t, kRasterSettingsWords> raster_settings_words(const RasterScene& s) {
    const cam::Basis b = cam::make_basis(s.camera);
    std::array<std::uint32_t, kRasterSettingsWords> w{};
    std::size_t n = 0;
    for (const float* v : {b.p, b.f, b.r, b.u})
        for (int k = 0; k < 3; ++k) w[n++] = std::bit_cast<std::uint32_t>(v[k]);
    for (const float v : {b.h, b.aspect, b.near_d}) w[n++] = std::bit_cast<std::uint32_t>(v);
    for (int k = 0; k < 3; ++k) w[n++] = std::bit_cast<std::uint32_t>(s.wall_colour[static_cast<std::size_t>(k)]);
    if (s.isosurface) {
        w[n++] = std::bit_cast<std::uint32_t>(s.isosurface->isovalue);
        for (int k = 0; k < 3; ++k) w[n++] = std::bit_cast<std::uint32_t>(s.isosurface->colour[static_cast<std::size_t>(k)]);
    } else if (s.q) {
        for (const float v : {s.q->value, s.q->range_min, s.q->range_max}) w[n++] = std::bit_cast<std::uint32_t>(v);
        w[n++] = s.q->map;
    }
    return w;
}

void BlockRenderer::raster_walls(const int pass) {
    const std::string kernel = pass_kernel("rd_ras_wall", pass);
    const std::array<std::uint32_t, 3>& o = in_.geometry.owned;
    launch_1d(kernel, static_cast<std::uint64_t>(o[0]) * o[1] * o[2]);
}

std::vector<std::uint32_t> BlockRenderer::read_counts() const {
    if (!count_) throw Error(ErrorKind::InvalidArgument, "GFX-21: the fragment counters exist only when the scene asks for them (RasterScene::count_fragments)");
    std::vector<std::uint32_t> counts(count_words_);
    in_.queue->read(*count_, 0, 4 * static_cast<std::uint64_t>(count_words_), counts.data()).wait();
    return counts;
}

void BlockRenderer::set_triangles(std::span<const float> words) {
    if (!tris_ || words.size() != 12 * static_cast<std::size_t>(st_.test_triangles)) throw Error(ErrorKind::Internal, "GFX-3: the test triangles do not match the program");
    (void)in_.queue->write(*tris_, 0, 4 * static_cast<std::uint64_t>(words.size()), words.data());
    in_.queue->finish();
}

void BlockRenderer::raster_triangles(const int pass) {
    if (st_.test_triangles == 0 || in_.offset[0] != 0 || in_.offset[1] != 0 || in_.offset[2] != 0) return;
    backend::Launch l;
    l.dims = 1;
    l.global = {st_.test_triangles, 1, 1};
    l.local = {1, 1, 1};
    launch(pass == 1 ? "rd_ras_tri_1" : "rd_ras_tri_2", l);
}

std::vector<std::uint32_t> BlockRenderer::read_triangle_counts() const {
    if (!tcount_) throw Error(ErrorKind::InvalidArgument, "GFX-21: the triangle counters exist only with RasterScene::count_fragments and test triangles");
    std::vector<std::uint32_t> counts(st_.test_triangles);
    in_.queue->read(*tcount_, 0, 4 * static_cast<std::uint64_t>(counts.size()), counts.data()).wait();
    return counts;
}

}
