#pragma once

#include <cstddef>
#include <cstdint>
#include <set>
#include <string>
#include <vector>

#include "sim/api/images.hpp"
#include "sim/api/impl.hpp"

#if TURBOLBM_GRAPHICS

namespace turbolbm::sim::api {

inline std::vector<render::Frame> frame_now(ImageOutputs& out) { return out.frame_now(); }
inline std::vector<render::Frame> last_block_frames(const ImageOutputs& out) { return out.last_frames(); }
inline render::Composite composite_now(ImageOutputs& out) {
    (void)out.frame_now();
    return out.composite();
}
inline std::vector<std::vector<std::uint32_t>> last_fragment_counts(const ImageOutputs& out) { return out.fragment_counts(); }
inline std::vector<std::uint32_t> last_triangle_fragments(const ImageOutputs& out) { return out.triangle_fragments(); }
inline std::vector<std::vector<render::IsoTriangle>> last_iso_triangles(const ImageOutputs& out) { return out.iso_triangles(); }
inline std::vector<std::uint32_t> last_ray_launches(const ImageOutputs& out) { return out.ray_launches(); }
inline std::vector<std::uint32_t> last_tracer_counts(const ImageOutputs& out) { return out.tracer_counts(); }
inline std::vector<std::vector<float>> last_q_fields(const ImageOutputs& out) { return out.q_fields(); }
inline std::string render_program_text(const ImageOutputs& out, std::size_t block) { return out.program_text(block); }
inline std::uint64_t last_frame_time(const ImageOutputs& out) { return out.last_time(); }

#define TURBOLBM_M66B_HOOKS 1
inline render::Composite composite_camera_now(turbolbm::Simulation& s, std::size_t output_index, const std::string& camera) {
    auto& impl = turbolbm::SimulationTestAccess::impl(s);
    impl.finalize();
    return image_outputs_of(*impl.image_rt.at(output_index)).composite_camera(camera);
}
inline backend::TransferStats transfer_stats_of(turbolbm::Simulation& s) {
    auto& impl = turbolbm::SimulationTestAccess::impl(s);
    impl.finalize();
    backend::TransferStats sum;
    std::set<backend::Device*> seen;
    for (std::size_t b = 0; b < impl.engine->block_count(); ++b) {
        backend::Device* d = impl.engine->render_block(b, {"celltype"}).device;
        if (!seen.insert(d).second) continue;
        const backend::TransferStats t = d->transfer_stats();
        sum.to_device_bytes += t.to_device_bytes;
        sum.to_host_bytes += t.to_host_bytes;
        sum.copies_bytes += t.copies_bytes;
        sum.maps += t.maps;
        sum.map_bytes += t.map_bytes;
        sum.to_device_calls += t.to_device_calls;
        sum.to_host_calls += t.to_host_calls;
    }
    return sum;
}

struct ImageOutputsTestAccess {
    static void allow_unrequested_halo(ImageOutputs& o) { o.allow_thin_halo_ = true; }
};

}

#endif
