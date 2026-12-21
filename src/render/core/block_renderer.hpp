#pragma once

#include <cstdint>
#include <map>
#include <memory>
#include <span>
#include <string>
#include <vector>

#include "backend/backend.hpp"
#include "render/core/frame.hpp"
#include "render/core/inputs.hpp"
#include "render/core/program.hpp"
#include "render/raster/camera.hpp"

namespace turbolbm::render {

class BlockRenderer {
public:
    BlockRenderer(const BlockInputs&, const RenderSettings&);
    ~BlockRenderer();
    BlockRenderer(const BlockRenderer&) = delete;
    BlockRenderer& operator=(const BlockRenderer&) = delete;

    const RenderProgram& program() const { return program_; }
    const BlockInputs& inputs() const { return in_; }
    std::uint32_t width() const { return st_.width; }
    std::uint32_t height() const { return st_.height; }

    void upload_settings(std::uint64_t t, std::span<const std::uint32_t> extra = {});
    void clear();
    void probe();
    void raster_walls(int pass);
    std::vector<std::uint32_t> read_counts() const;
    void set_triangles(std::span<const float> words);
    void raster_triangles(int pass);
    std::vector<std::uint32_t> read_triangle_counts() const;
    void raster_iso(int pass);
    std::vector<IsoTriangle> read_iso_triangles() const;
    void raster_tracers(int pass);
    std::uint32_t read_point_count() const;
    void ray_pass(std::uint32_t tile_w = 64, std::uint32_t tile_h = 64);
    std::uint32_t last_ray_launches() const { return ray_launches_; }
    void ray_resolve();
    void raster_slices(int pass);
    void q_copy_and_pack();
    backend::Buffer* q_send() { return qsend_.get(); }
    backend::Buffer* q_recv() { return qrecv_.get(); }
    void q_set_exchange(std::span<const std::uint32_t> send_cells, std::span<const std::uint32_t> recv_cells);
    void q_unpack_and_compute();
    void raster_q(int pass);
    std::vector<float> read_q() const;
    void set_bodies(std::shared_ptr<backend::Buffer> sample);
    void raster_bodies(int pass);
    void flush();
    Frame read_frame();

    std::string describe() const;

private:
    void launch(const std::string& kernel, const backend::Launch&);
    void launch_1d(const std::string& kernel, std::uint64_t n);
    void launch_2d(const std::string& kernel);
    static std::string pass_kernel(const std::string& stem, int pass);

    BlockInputs in_;
    RenderSettings st_;
    RenderProgram program_;
    std::unique_ptr<backend::Program> device_program_;
    std::unique_ptr<backend::Buffer> frame_, ray_, settings_, count_, tris_, tcount_, isotri_, pcount_;
    std::unique_ptr<backend::Buffer> qu_, q_, qsend_idx_, qsend_, qrecv_idx_, qrecv_;
    std::uint32_t qsend_n_ = 0, qrecv_n_ = 0;
    std::shared_ptr<backend::Buffer> sb_;
    std::size_t count_words_ = 0;
    std::uint32_t ray_launches_ = 0;
    std::map<std::string, backend::Buffer*> sim_;
};

}
