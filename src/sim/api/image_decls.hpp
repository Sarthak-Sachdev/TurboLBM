#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <functional>
#include <memory>
#include <optional>
#include <string>
#include <vector>

#include "model/model.hpp"
#include "model/registry/registry.hpp"
#include "turbolbm/images.hpp"
#include "sim/api/engine.hpp"

namespace turbolbm::sim::api {

void require_graphics();

struct ImagesProblem {
    std::string key;
    std::size_t camera = static_cast<std::size_t>(-1);
    std::string text;
};
std::optional<ImagesProblem> check_images(const turbolbm::Images&);
inline constexpr double kQMin = 1e-12, kQMax = 1e3;

void check_images_model(const std::vector<turbolbm::Images>&, const model::FieldRegistry& registry, const std::vector<std::string>& particle_sets, bool free_surface, const std::array<std::uint32_t, 3>& shape);

std::uint32_t slice_layer(const turbolbm::Slice&, std::uint32_t n);
std::array<double, 2> slice_default_range(const std::string& field);

std::optional<ImagesProblem> check_window(const turbolbm::Window&);
turbolbm::Images window_view(const turbolbm::Window&);
void add_placeholder_camera(turbolbm::Images&);
bool window_headless(const turbolbm::Window&);

class WindowRuntime {
public:
    virtual ~WindowRuntime() = default;
    virtual std::string describe() const = 0;
    virtual bool open() const = 0;
    virtual std::uint64_t every() const = 0;
    virtual void frame(std::uint64_t t) = 0;
    virtual void show(std::uint64_t t, std::function<bool()> stop) = 0;
    virtual std::vector<std::string> derived_fields() const = 0;
    virtual void input_key(int key) = 0;
    virtual void input_drag(int button, int dx, int dy) = 0;
    virtual void input_wheel(int notches) = 0;
    virtual void input_close() = 0;
    virtual std::uint64_t frames_shown() const = 0;
    virtual std::vector<std::uint32_t> last_colour() const = 0;
    virtual std::vector<std::uint32_t> last_picture() = 0;
};
using BodySample = std::function<float(std::int64_t, std::int64_t, std::int64_t)>;
struct BodyBuffers;
using BodyField = std::shared_ptr<const BodyBuffers>;
BodyField make_body_field(Engine&, const BodySample& sample);
std::unique_ptr<WindowRuntime> open_window_runtime(Engine&, const turbolbm::Window&, bool free_surface, BodyField bodies = {});

std::vector<model::HaloRequest> image_halo_requests(const std::vector<turbolbm::Images>&, bool free_surface);

std::string png_form();

class ImageRuntime {
public:
    virtual ~ImageRuntime() = default;
    virtual std::string describe() const = 0;
    virtual void drain() = 0;
    virtual void drop_after(std::uint64_t step) = 0;
    struct Stats {
        std::string mode;
        std::uint32_t width = 0, height = 0;
        std::uint64_t frames = 0;
        double device_seconds = 0.0, file_seconds = 0.0;
        std::uint64_t loop_frames = 0;
        std::uint32_t depth = 0;
        std::size_t blocks = 0;
    };
    virtual Stats stats() const = 0;
};
std::unique_ptr<ImageRuntime> open_image_runtime(Engine&, const turbolbm::Images&, bool free_surface, BodyField bodies = {});

}
