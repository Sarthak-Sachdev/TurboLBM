#include "render/core/block_renderer.hpp"

#include <algorithm>
#include <array>
#include <utility>

#include "base/error.hpp"
#include "render/core/sections.hpp"
#include "render/mc/mc_section.hpp"

namespace turbolbm::render {

BlockRenderer::BlockRenderer(const BlockInputs& in, const RenderSettings& st) : in_(in), st_(st) {
    if (in_.device == nullptr || in_.queue == nullptr || !in_.buffer) throw Error(ErrorKind::Internal, "GFX-1: the render component needs the device, the queue and the buffers of the block");
    program_ = make_render_program(in_, st_);
    std::vector<backend::KernelSignature> sigs;
    for (const model::KernelInfo& k : program_.kernels) {
        backend::KernelSignature s{k.name, {}};
        for (const model::KernelArg& a : k.args) {
            s.args.emplace_back(a.name, a.type);
            if (a.src.kind == model::ArgSource::Kind::field || a.src.kind == model::ArgSource::Kind::population) sim_[a.src.name] = &in_.buffer(a.src.name);
        }
        sigs.push_back(std::move(s));
    }
    backend::BuildOptions opt;
    opt.deterministic = true;
    opt.f16s_variant = in_.config->f16s == model::F16sVariant::hardware ? "hardware" : "software";
    device_program_ = in_.device->build(program_.text, sigs, opt, &program_.lines);
    const std::uint64_t px = static_cast<std::uint64_t>(st_.width) * st_.height;
    frame_ = in_.device->allocate(backend::BufferDesc{8 * px, false, false});
    ray_ = in_.device->allocate(backend::BufferDesc{8 * px, false, false});
    settings_ = in_.device->allocate(backend::BufferDesc{kSettingsBytes, false, true});
    if (st_.count_fragments) {
        count_words_ = 6 * static_cast<std::size_t>(in_.global[0]) * in_.global[1] * in_.global[2];
        count_ = in_.device->allocate(backend::BufferDesc{4 * static_cast<std::uint64_t>(count_words_), false, false});
        const std::vector<std::uint32_t> zeros(count_words_, 0u);
        (void)in_.queue->write(*count_, 0, 4 * static_cast<std::uint64_t>(count_words_), zeros.data());
        in_.queue->finish();
    }
    if (st_.iso_emit) isotri_ = in_.device->allocate(backend::BufferDesc{4 * static_cast<std::uint64_t>(std::max<std::size_t>(iso_record_words(in_), 1)), false, false});
    if (st_.tracers) {
        if (!in_.particles || !in_.particles_owned) throw Error(ErrorKind::Configuration, "GFX-22: tracers are the particle module's set, and the engine of this block has none");
        if (st_.count_points) {
            pcount_ = in_.device->allocate(backend::BufferDesc{4, false, false});
            const std::uint32_t zero = 0;
            (void)in_.queue->write(*pcount_, 0, 4, &zero);
            in_.queue->finish();
        }
    }
    if (st_.test_triangles > 0) {
        const std::uint64_t n = st_.test_triangles;
        tris_ = in_.device->allocate(backend::BufferDesc{48 * n, false, false});
        if (st_.count_fragments) {
            tcount_ = in_.device->allocate(backend::BufferDesc{4 * n, false, false});
            const std::vector<std::uint32_t> zeros(n, 0u);
            (void)in_.queue->write(*tcount_, 0, 4 * n, zeros.data());
            in_.queue->finish();
        }
    }
}

BlockRenderer::~BlockRenderer() = default;

void BlockRenderer::launch(const std::string& kernel, const backend::Launch& l) {
    backend::Kernel& k = device_program_->kernel(kernel);
    for (const model::KernelInfo& info : program_.kernels) {
        if (info.name != kernel) continue;
        for (const model::KernelArg& a : info.args) {
            if (a.src.kind == model::ArgSource::Kind::field || a.src.kind == model::ArgSource::Kind::population) k.set(a.name, *sim_.at(a.src.name));
            else if (a.name == kFrameBuffer) k.set(a.name, *frame_);
            else if (a.name == kRayBuffer) k.set(a.name, *ray_);
            else if (a.name == kSettingsBuffer) k.set(a.name, *settings_);
            else if (a.name == kCountBuffer) k.set(a.name, *count_);
            else if (a.name == kTriBuffer) k.set(a.name, *tris_);
            else if (a.name == kTriCountBuffer) k.set(a.name, *tcount_);
            else if (a.name == kIsoTriBuffer) k.set(a.name, *isotri_);
            else if (a.name == "pb" || a.name == "pbi" || a.name == "pbu") k.set(a.name, in_.particles());
            else if (a.name == kPointCountBuffer) k.set(a.name, *pcount_);
            else if (a.name == kQUBuffer) k.set(a.name, *qu_);
            else if (a.name == kQBuffer) k.set(a.name, *q_);
            else if (a.name == kQSendIdxBuffer) k.set(a.name, *qsend_idx_);
            else if (a.name == kQSendBuffer) k.set(a.name, *qsend_);
            else if (a.name == kQRecvIdxBuffer) k.set(a.name, *qrecv_idx_);
            else if (a.name == kQRecvBuffer) k.set(a.name, *qrecv_);
            else if (a.name == kBodyBuffer) {
                if (!sb_) throw Error(ErrorKind::Internal, "GFX-37: the body sample of the block was not set");
                k.set(a.name, *sb_);
            }
        }
    }
    (void)in_.queue->launch(k, l);
}

void BlockRenderer::launch_1d(const std::string& kernel, const std::uint64_t n) {
    backend::Launch l;
    l.dims = 1;
    l.global = {(n + 63) / 64 * 64, 1, 1};
    l.local = {64, 1, 1};
    launch(kernel, l);
}

void BlockRenderer::launch_2d(const std::string& kernel) {
    backend::Launch l;
    l.dims = 2;
    l.global = {(st_.width + 7ull) / 8 * 8, (st_.height + 7ull) / 8 * 8, 1};
    l.local = {8, 8, 1};
    launch(kernel, l);
}

std::string BlockRenderer::pass_kernel(const std::string& stem, const int pass) {
    if (pass != 1 && pass != 2) throw Error(ErrorKind::Internal, "GFX-20: a raster pass is 1 or 2");
    return stem + (pass == 1 ? "_1" : "_2");
}

void BlockRenderer::upload_settings(std::uint64_t t, std::span<const std::uint32_t> extra) {
    std::array<std::uint32_t, kSettingsBytes / 4> words{};
    words[2] = static_cast<std::uint32_t>(t & 0xFFFFFFFFu);
    words[3] = static_cast<std::uint32_t>(t >> 32);
    if (extra.size() > words.size() - 4) throw Error(ErrorKind::Internal, "GFX-1: the settings of a frame do not fit the settings buffer");
    for (std::size_t i = 0; i < extra.size(); ++i) words[4 + i] = extra[i];
    (void)in_.queue->write(*settings_, 0, kSettingsBytes, words.data());
}

void BlockRenderer::clear() { launch_2d("rd_px_clear"); }

void BlockRenderer::probe() {
    const std::array<std::uint32_t, 3>& o = in_.geometry.owned;
    launch_1d("rd_probe", static_cast<std::uint64_t>(o[0]) * o[1] * o[2]);
}

void BlockRenderer::flush() { in_.queue->flush(); }

Frame BlockRenderer::read_frame() {
    const std::size_t px = static_cast<std::size_t>(st_.width) * st_.height;
    std::vector<std::uint32_t> raw(2 * px);
    in_.queue->read(*frame_, 0, 8 * static_cast<std::uint64_t>(px), raw.data()).wait();
    Frame f;
    f.w = st_.width;
    f.h = st_.height;
    f.depth.assign(raw.begin() + static_cast<std::ptrdiff_t>(px), raw.end());
    raw.resize(px);
    f.colour = std::move(raw);
    return f;
}

std::string BlockRenderer::describe() const {
    const std::uint64_t px = static_cast<std::uint64_t>(st_.width) * st_.height;
    std::string o;
    o += "colour buffer: " + std::to_string(4 * px) + " bytes per block (4 W H, first half of the frame buffer " + kFrameBuffer + ", downloaded once per frame)\n";
    o += "depth buffer: " + std::to_string(4 * px) + " bytes per block (4 W H, second half of the frame buffer " + kFrameBuffer + ")\n";
    o += std::string("ray buffer (key and colour): ") + std::to_string(8 * px) + " bytes per block (8 W H, device only)\n";
    o += "settings buffer: " + std::to_string(kSettingsBytes) + " bytes per block (uploaded once per frame)\n";
    o += "total: " + std::to_string(16 * px + kSettingsBytes) + " bytes per block\n";
    if (st_.qcriterion)
        o += "Q-criterion buffers: " + std::to_string(16 * in_.geometry.cells_padded()) + " bytes per block (copy of u and Q, 16 per padded cell, device only, allocated at the first frame with Q); exchange of the copy of u: " +
             std::to_string(16 * (static_cast<std::uint64_t>(qsend_n_) + qrecv_n_) + (qsend_n_ > 0 ? 4 : 0) + (qrecv_n_ > 0 ? 4 : 0)) + " bytes per block (lists and buffers of the halo cells, allocated with the output)\n";
    if (st_.bodies)
        o += "body sample: " + std::to_string(4 * in_.geometry.cells_padded()) + " bytes per block (signed distance of the bodies drawn smooth, 4 per padded cell, filled once by the host, device only, one buffer per block shared by every output and the window)\n";
    return o;
}

}
