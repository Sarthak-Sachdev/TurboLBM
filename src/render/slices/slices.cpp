#include "render/slices/slices.hpp"

#include <bit>
#include <set>
#include <string>
#include <vector>

#include "base/error.hpp"
#include "render/core/binding.hpp"
#include "render/core/block_renderer.hpp"
#include "render/core/sections.hpp"

namespace turbolbm::render {

std::optional<SliceSource> slice_source(const std::string_view name) {
    for (std::size_t k = 0; k < kSliceSourceNames.size(); ++k)
        if (kSliceSourceNames[k] == name) return static_cast<SliceSource>(k);
    return std::nullopt;
}

std::string_view slice_registry_field(const SliceSource s) {
    switch (s) {
        case SliceSource::u:
        case SliceSource::ux:
        case SliceSource::uy:
        case SliceSource::uz: return "u";
        case SliceSource::rho: return "rho";
        case SliceSource::T: return "T";
        case SliceSource::phi: return "phi";
        case SliceSource::fill: return "fill_level";
    }
    return "u";
}

std::optional<std::uint32_t> slice_colormap(const std::string_view name) {
    if (name == "grey") return 0u;
    if (name == "viridis") return 1u;
    if (name == "coolwarm") return 2u;
    return std::nullopt;
}

std::array<std::uint32_t, kSettingsSlices.count> slice_settings_words(const std::span<const SliceScene> slices) {
    if (slices.size() > kMaxSlices) throw Error(ErrorKind::InvalidArgument, "GFX-34: a frame has at most " + std::to_string(kMaxSlices) + " slices");
    std::array<std::uint32_t, kSettingsSlices.count> w{};
    for (std::size_t s = 0; s < slices.size(); ++s) {
        const SliceScene& c = slices[s];
        std::uint32_t* v = w.data() + kSliceWords * s;
        v[kSetSlAxis] = c.axis + 1u;
        v[kSetSlCell] = c.cell;
        v[kSetSlSource] = c.source;
        v[kSetSlRangeMin] = std::bit_cast<std::uint32_t>(c.range_min);
        v[kSetSlRangeMax] = std::bit_cast<std::uint32_t>(c.range_max);
        v[kSetSlMap] = c.map;
        v[kSetSlOpacity] = std::bit_cast<std::uint32_t>(c.opacity);
    }
    return w;
}

bool slice_section_enabled(const SectionContext& c) { return !c.st.slice_fields.empty(); }

void emit_slice_section(SectionContext& c) {
    const model::ModelRegistry& reg = *c.in.registry;
    std::vector<model::KernelArg> args;
    args.push_back(sim_arg(*reg.fields.find("celltype")));
    std::vector<const model::FieldSpec*> bound;
    std::set<std::string> seen;
    for (const std::string& name : c.st.slice_fields) {
        const model::FieldSpec* f = reg.fields.find(name);
        if (f == nullptr) throw Error(ErrorKind::Configuration, "GFX-34: the slice field '" + name + "' is not a field of the model");
        if (!seen.insert(name).second) continue;
        bound.push_back(f);
        args.push_back(sim_arg(*f));
    }
    args.push_back(own_arg(kFrameBuffer, model::Elem::u32));
    args.push_back(own_arg(kSettingsBuffer, model::Elem::u32, true));
    std::string decl, call;
    for (const model::KernelArg& a : args) {
        decl += (decl.empty() ? "" : ", ") + arg_decl(a);
        call += (call.empty() ? "" : ", ") + a.name;
    }
    c.e.line(slice_map_text());
    c.e.line("#define RD_SL_FIRST " + std::to_string(kSettingsSlices.first) + "u\n#define RD_SL_WORDS " + std::to_string(kSliceWords) + "u\n#define RD_SL_MAX " + std::to_string(kMaxSlices) + "u");
    std::string read;
    for (const model::FieldSpec* f : bound) {
        const std::string p = "fld_" + f->name;
        const std::string ld = "(float)" + p + "_ld(" + p + ", ";
        if (f->name == "u") {
            read += "        if (src == 0u) {\n            float q = 0.0f;\n            for (uint k = 0u; k < " + std::to_string(f->components) + "u; ++k) {\n                const float uk = " + ld +
                    "(ulong)k * RD_NPAD + (ulong)n);\n                q += uk * uk;\n            }\n            v = sqrt(q);\n            have = true;\n        }\n";
            read += "        if (src >= 1u && src <= " + std::to_string(f->components) + "u) {\n            v = " + ld + "(ulong)(src - 1u) * RD_NPAD + (ulong)n);\n            have = true;\n        }\n";
            continue;
        }
        const char* code = f->name == "rho" ? "4u" : f->name == "T" ? "5u" : f->name == "phi" ? "6u" : "7u";
        read += std::string("        if (src == ") + code + ") {\n            v = " + ld + "(ulong)n);\n            have = true;\n        }\n";
    }
    const auto ix = [](const std::size_t k) { return "w + " + std::to_string(k) + "u"; };
    c.e.line("static inline void rd_slice_px(" + decl + ", const uint x, const uint y, const uint mode)\n{\n"
             "    const Basis b = rd_basis(rd_settings);\n    float d[3];\n    pixel_ray(b, x, y, d);\n    const float t0 = ray_start(b, d);\n    const uint pixel = y * RD_WIDTH + x;\n"
             "    for (uint s = 0u; s < RD_SL_MAX; ++s) {\n        const uint w = RD_SL_FIRST + RD_SL_WORDS * s;\n        const uint axp = rd_settings[" + ix(kSetSlAxis) + "];\n"
             "        if (axp == 0u || axp > 3u) continue;\n        const uint ax = axp - 1u;\n"
             "        if (!slice_door(x, y, as_float(rd_settings[" + ix(kSetSlOpacity) + "]))) continue;\n"
             "        const int k = (int)rd_settings[" + ix(kSetSlCell) + "];\n        const float da = d[ax];\n        if (da == 0.0f) continue;\n"
             "        const float t = ((float)k - b.p[ax]) / da;\n"
             "        if (!(t > t0) || !(t < 3.0e38f)) continue;\n"
             "        int g[3];\n        bool far = false;\n"
             "        for (uint a = 0u; a < 3u; ++a) {\n            const float q = b.p[a] + t * d[a] + 0.5f;\n"
             "            far = far || !(fabs(q) < 8.0e6f);\n"
             "            g[a] = a == ax ? k : (far ? 0 : (int)floor(q));\n        }\n"
             "        if (far) continue;\n"
             "        if (g[0] < RD_OFF_X || g[0] >= RD_OFF_X + RD_OWN_X || g[1] < RD_OFF_Y || g[1] >= RD_OFF_Y + RD_OWN_Y || g[2] < RD_OFF_Z || g[2] >= RD_OFF_Z + RD_OWN_Z) continue;\n"
             "        const long n = rd_cell(g[0], g[1], g[2]);\n        if (n < 0) continue;\n        if (RD_IS_WALL(rd_ct_at(g[0], g[1], g[2]))) continue;\n"
             "        const uint src = rd_settings[" + ix(kSetSlSource) + "];\n        float v = 0.0f;\n        bool have = false;\n" + read +
             "        if (!have) continue;\n        float rgb[3];\n"
             "        slice_colour(rd_settings[" + ix(kSetSlMap) + "], slice_scale(v, as_float(rd_settings[" + ix(kSetSlRangeMin) + "]), as_float(rd_settings[" + ix(kSetSlRangeMax) + "])), rgb);\n"
             "        if (mode == 1u) rd_depth_pass1(rd_frame + RD_WIDTH * RD_HEIGHT, pixel, as_uint(t));\n        else rd_depth_pass2(rd_frame + RD_WIDTH * RD_HEIGHT, rd_frame, pixel, as_uint(t), pack_colour(rgb));\n"
             "    }\n}");
    for (const int pass : {1, 2}) {
        c.begin_kernel("rd_px_slice_" + std::to_string(pass), "__attribute__((reqd_work_group_size(8, 8, 1)))", args, {c.st.width, c.st.height, 1});
        c.e.line("{\n    const uint x = (uint)get_global_id(0), y = (uint)get_global_id(1);\n    if (x >= RD_WIDTH || y >= RD_HEIGHT) return;\n    rd_slice_px(" + call + ", x, y, " + std::to_string(pass) + "u);\n}");
    }
}

void BlockRenderer::raster_slices(const int pass) {
    if (st_.slice_fields.empty()) return;
    launch_2d(pass_kernel("rd_px_slice", pass));
}

}
