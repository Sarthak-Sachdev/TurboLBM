#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <memory>
#include <optional>
#include <string>
#include <vector>

#include "sim/api/image_decls.hpp"
#if TURBOLBM_GRAPHICS
#include "render/core/block_renderer.hpp"
#include "render/core/frame.hpp"
#include "render/image/image.hpp"
#include "render/qcrit/qcrit.hpp"
#include "render/raster/camera.hpp"
#include "render/raster/composite.hpp"
#include "render/tracers/tracers.hpp"
#endif

namespace turbolbm::sim::api {

#if TURBOLBM_GRAPHICS

class ImageOutputs;
ImageOutputs& image_outputs_of(ImageRuntime&);

class LiveView {
public:
    virtual ~LiveView() = default;
    struct View {
        render::RasterScene scene;
        bool raytrace = false;
    };
    virtual bool next(std::uint64_t t, View& out) = 0;
    virtual void present(std::uint64_t t, std::vector<render::Frame>&& blocks, const render::RasterScene& scene) = 0;
    virtual bool hold(std::uint64_t t) = 0;
};

struct BodyBuffers {
    std::vector<std::shared_ptr<backend::Buffer>> blocks;
};

struct ProbeFrameOptions {
    std::uint32_t width = 0, height = 0;
    std::string colour_by;
    std::string iso_field;
    std::uint64_t every = 1;
    std::optional<render::TracerScene> tracers;
    struct FileOutput {
        std::filesystem::path dir;
        std::string name;
        render::ImageFormat format = render::ImageFormat::png;
        render::PngMode png = render::PngMode::stored;
        std::string mode = "raster";
        std::uint32_t depth = 1;
        float refractive_index = 1.333f;
        std::array<float, 3> terminal_colour{};
        std::vector<render::RasterScene> scenes;
    };
    std::optional<FileOutput> files;
    std::optional<render::RasterScene> raster;
    bool raytrace = false;
    int ray_depth = 1;
    std::uint32_t ray_tile_w = 64, ray_tile_h = 64;
    float refractive_index = 1.333f;
    std::vector<std::string> slice_fields;
    bool qcriterion = false;
    LiveView* live = nullptr;
    BodyField bodies;
};

ProbeFrameOptions image_options(Engine&, const turbolbm::Images&, bool free_surface);
render::SliceScene slice_scene_of(const turbolbm::Slice&, const std::array<std::uint32_t, 3>& shape);
std::vector<std::string> slice_fields_of(const turbolbm::Images&);
render::QScene q_scene_of(const turbolbm::QCriterion&);

class ImageOutputs {
public:
    ImageOutputs(Engine&, const ProbeFrameOptions&);
    ~ImageOutputs();
    ImageOutputs(const ImageOutputs&) = delete;
    ImageOutputs& operator=(const ImageOutputs&) = delete;

    std::string describe() const;

    std::vector<render::Frame> frame_now();
    render::Composite composite() const;
    std::vector<std::uint32_t> triangle_fragments() const;
    std::vector<std::uint32_t> tracer_counts() const;
    std::vector<std::vector<std::uint32_t>> fragment_counts() const;
    std::vector<std::vector<render::IsoTriangle>> iso_triangles() const;
    std::vector<std::vector<float>> q_fields() const;
    const std::string& program_text(std::size_t block) const { return blocks_.at(block)->program().text; }
    render::Composite composite_camera(const std::string& camera);
    void drain() { if (writer_) drain_writer(); }
    void live_due(std::uint64_t t);
    void drop_after(std::uint64_t step);
    struct FrameStats {
        std::uint64_t frames = 0;
        std::uint64_t loop_frames = 0;
        double device_seconds = 0.0;
        double file_seconds = 0.0;
    };
    FrameStats frame_stats() const;
    const std::vector<render::Frame>& last_frames() const { return frames_; }
    std::uint64_t last_time() const { return time_; }
    std::vector<std::uint32_t> ray_launches() const;

private:
    void render_frame(std::uint64_t t);
    void render_with(std::uint64_t t, const render::RasterScene* scene, bool raytrace);
    void frame_due(std::uint64_t t);
    void drain_writer();
    void check_halo() const;
    void set_body_samples();

    Engine* engine_;
    ProbeFrameOptions options_;
    std::size_t consumer_ = 0;
    bool has_consumer_ = false;
    std::vector<std::unique_ptr<render::BlockRenderer>> blocks_;
    std::unique_ptr<render::QExchange> qx_;
    std::vector<render::Frame> frames_;
    std::uint64_t time_ = 0;
    std::unique_ptr<class FrameWriter> writer_;
    double device_seconds_ = 0.0;
    std::uint64_t loop_frames_ = 0;
    bool allow_thin_halo_ = false;
    friend struct ImageOutputsTestAccess;
};

#endif

}
