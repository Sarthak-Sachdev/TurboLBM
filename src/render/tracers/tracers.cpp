#include <bit>
#include <string>

#include "base/error.hpp"
#include "model/gen_particles/services.hpp"
#include "render/core/binding.hpp"
#include "render/core/block_renderer.hpp"
#include "render/core/sections.hpp"
#include "render/tracers/tracers.hpp"

namespace turbolbm::render {

namespace {

constexpr model::ParticleLayout kRef = model::particle_layout(1024);
static_assert(kRef.offset - kRef.index == 12 * 1024 && kRef.index % 4 == 0 && kRef.offset % 4 == 0 && kRef.active == 56 * 1024, "the particle layout changed, the tracer readers must follow it (GFX-25)");

const model::FieldSpec* lagrangian_field(const model::ModelRegistry& reg) {
    for (const model::FieldSpec& f : reg.fields.fields())
        if (f.kind == model::FieldKind::lagrangian) return &f;
    return nullptr;
}

const char* kWrapText = R"(static inline int rd_pwrap(const int v, const int glob, const int per)
{
    if (per != 0) {
        const int r = v % glob;
        return r < 0 ? r + glob : r;
    }
    return v < 0 ? 0 : (v >= glob ? glob - 1 : v);
})";

}

std::array<std::uint32_t, kTracerSettingsWords> tracer_settings_words(const TracerScene& s, const std::uint32_t owned_bound) {
    std::array<std::uint32_t, kTracerSettingsWords> w{};
    w[kSetTrRangeMin] = std::bit_cast<std::uint32_t>(s.range_min);
    w[kSetTrRangeMax] = std::bit_cast<std::uint32_t>(s.range_max);
    for (std::size_t k = 0; k < 3; ++k) w[kSetTrColour + k] = std::bit_cast<std::uint32_t>(s.colour[k]);
    w[kSetTrOwned] = owned_bound;
    return w;
}

void emit_tracer_section(SectionContext& c) {
    using model::Elem;
    const model::FieldSpec* set = lagrangian_field(*c.in.registry);
    if (set == nullptr) throw Error(ErrorKind::Configuration, "GFX-22: tracers are the particle module's set, and the model has no module 'particles'");
    const std::uint64_t cap = set->capacity;
    const model::ParticleLayout l = model::particle_layout(cap);
    if (cap == 0 || l.index % 4 != 0 || l.offset % 4 != 0 || l.offset - l.index != 12 * cap || l.total > (1ull << 31))
        throw Error(ErrorKind::Configuration, "GFX-25: the particle layout of capacity " + std::to_string(cap) + " cannot be read through the typed views of the tracer section");
    const bool count = c.st.count_points;
    c.e.line("#define RD_PCAP " + std::to_string(cap) + "u");
    c.e.line("#define RD_PS_IDX " + std::to_string(l.index / 4) + "ul");
    c.e.line("#define RD_PS_OFF " + std::to_string(l.offset / 4) + "ul");
    c.e.line("#define RD_PS_ACT " + std::to_string(l.active) + "ul");
    c.e.line(std::string("#define RD_TS_FIRST ") + std::to_string(kTracerSettingsFirst));
    c.e.line(R"(static inline int rd_ps_idx(const GLOBAL int* pbi, const uint c, const uint i) { return pbi[RD_PS_IDX + (ulong)RD_PCAP * c + i]; }
static inline float rd_ps_off(const GLOBAL uint* pbu, const uint c, const uint i) { return as_float(pbu[RD_PS_OFF + (ulong)RD_PCAP * c + i]); }
static inline uint rd_ps_active(const GLOBAL uchar* pb, const uint i) { return (uint)pb[RD_PS_ACT + i]; })");
    c.e.line(kWrapText);
    std::vector<model::KernelArg> args;
    args.push_back(particle_arg(*set, true, Elem::u8));
    args.push_back(particle_arg(*set, true, Elem::i32));
    args.push_back(particle_arg(*set, true, Elem::u32));
    if (c.colour != nullptr) args.push_back(sim_arg(*c.colour));
    args.push_back(own_arg(kFrameBuffer, Elem::u32));
    args.push_back(own_arg(kSettingsBuffer, Elem::u32, true));
    std::string decl, call;
    for (const model::KernelArg& a : args) {
        decl += (decl.empty() ? "" : ", ") + arg_decl(a);
        call += (call.empty() ? "" : ", ") + a.name;
    }
    const std::string first = "RD_TS_FIRST";
    const auto off = [](const std::size_t k) { return k == 0 ? std::string() : " + " + std::to_string(k); };
    std::string body =
        "    const uint nown = rd_settings[" + first + off(kSetTrOwned) + "];\n    if (i >= nown || i >= RD_PCAP) return 0u;\n"
        "    if (rd_ps_active(pb, i) == 0u) return 0u;\n"
        "    int ix[3];\n    float x[3];\n"
        "    for (uint k = 0u; k < 3u; ++k) {\n        ix[k] = rd_ps_idx(pbi, k, i);\n        x[k] = (float)ix[k] + rd_ps_off(pbu, k, i);\n    }\n"
        "    const Basis b = rd_basis(rd_settings);\n    float xy[2], z;\n"
        "    if (!project(b, x, xy, &z)) return 0u;\n"
        "    if (!(xy[0] >= 0.0f && xy[0] < (float)RD_WIDTH && xy[1] >= 0.0f && xy[1] < (float)RD_HEIGHT)) return 0u;\n"
        "    const float dx = x[0] - b.p[0], dy = x[1] - b.p[1], dz = x[2] - b.p[2];\n"
        "    const float dist = sqrt(dx * dx + dy * dy + dz * dz);\n"
        "    if (!(dist < 3.0e38f)) return 0u;\n"
        "    const uint pixel = min((uint)xy[1], RD_HEIGHT - 1u) * RD_WIDTH + min((uint)xy[0], RD_WIDTH - 1u);\n"
        "    float rgb[3] = {as_float(rd_settings[" + first + off(kSetTrColour) + "]), as_float(rd_settings[" + first + off(kSetTrColour + 1) + "]), as_float(rd_settings[" + first + off(kSetTrColour + 2) + "])};\n";
    if (c.colour != nullptr) {
        const std::string p = "fld_" + c.colour->name;
        body += "    const long n = rd_cell(rd_pwrap(ix[0], RD_GLOB_X, RD_PER_X), rd_pwrap(ix[1], RD_GLOB_Y, RD_PER_Y), rd_pwrap(ix[2], RD_GLOB_Z, RD_PER_Z));\n    if (n < 0) return 0u;\n    float s = 0.0f;\n    {\n";
        if (c.colour->components == 1u) {
            body += "        s = (float)" + p + "_ld(" + p + ", (ulong)n);\n";
        } else {
            body += "        float q = 0.0f;\n        for (uint k = 0u; k < " + std::to_string(c.colour->components) + "u; ++k) {\n            const float v = (float)" + p + "_ld(" + p +
                    ", (ulong)k * RD_NPAD + (ulong)n);\n            q += v * v;\n        }\n        s = sqrt(q);\n";
        }
        body += "    }\n    const float gr = grey_map(s, as_float(rd_settings[" + first + off(kSetTrRangeMin) + "]), as_float(rd_settings[" + first + off(kSetTrRangeMax) + "]));\n    rgb[0] = gr;\n    rgb[1] = gr;\n    rgb[2] = gr;\n";
    }
    body += "    if (mode == 1u) rd_depth_pass1(rd_frame + RD_WIDTH * RD_HEIGHT, pixel, as_uint(dist));\n    else rd_depth_pass2(rd_frame + RD_WIDTH * RD_HEIGHT, rd_frame, pixel, as_uint(dist), pack_colour(rgb));\n    return 1u;\n";
    c.e.line("static inline uint rd_tracer_point(" + decl + ", const uint i, const uint mode)\n{\n" + body + "}");
    for (const int pass : {1, 2}) {
        std::vector<model::KernelArg> kargs = args;
        if (count && pass == 1) kargs.push_back(own_arg(kPointCountBuffer, Elem::u32));
        c.begin_kernel("rd_tracer_" + std::to_string(pass), "", std::move(kargs), {static_cast<std::uint32_t>(cap), 1, 1});
        c.e.line("{\n    const uint i = (uint)get_global_id(0);\n    const uint n = rd_tracer_point(" + call + ", i, " + std::to_string(pass) + "u);");
        if (count && pass == 1) c.e.line(std::string("    if (n != 0u) atomic_add(") + kPointCountBuffer + ", 1u);");
        else c.e.line("    (void)n;");
        c.e.line("}");
    }
}

void BlockRenderer::raster_tracers(const int pass) {
    if (!st_.tracers) return;
    const std::string kernel = pass_kernel("rd_tracer", pass);
    if (pass == 1 && pcount_) {
        const std::uint32_t zero = 0;
        (void)in_.queue->write(*pcount_, 0, 4, &zero);
    }
    const std::uint64_t n = in_.particles_owned();
    launch_1d(kernel, n == 0 ? 1 : n);
}

std::uint32_t BlockRenderer::read_point_count() const {
    if (!pcount_) throw Error(ErrorKind::InvalidArgument, "GFX-22: the point counter exists only with TracerScene::count_points");
    std::uint32_t n = 0;
    in_.queue->read(*pcount_, 0, 4, &n).wait();
    return n;
}

}
