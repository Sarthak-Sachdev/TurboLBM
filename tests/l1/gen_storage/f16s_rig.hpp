#pragma once

#include <cstdint>
#include <memory>
#include <span>
#include <string>
#include <vector>

#include "backend/backend.hpp"
#include "backend/probe.hpp"
#include "model/gen_storage/gen_storage.hpp"
#include "model/gen_storage/selftest.hpp"

namespace turbolbm::testing {

inline bool is_nan32(std::uint32_t b) { return (b & 0x7F800000u) == 0x7F800000u && (b & 0x007FFFFFu) != 0u; }
inline bool is_nan16(std::uint32_t h) { return (h & 0x7C00u) == 0x7C00u && (h & 0x03FFu) != 0u; }

class F16sRig {
public:
    F16sRig(backend::Device& dev, model::F16sVariant variant, model::F16sFault fault = model::F16sFault::none, model::Elem elem = model::Elem::f16s, bool sr = false) : dev_(dev) {
        const std::vector<model::StorageBuffer> bufs{{"st", elem, sr}};
        const std::string source = std::string(backend::portability_prologue()) + "\n" +
                                   model::accessor_section(bufs, variant, fault) +
                                   "KERNEL void st_store(GLOBAL uint* in, GLOBAL st_t* out, const uint n) {\n"
                                   "  const uint i = (uint)get_global_id(0);\n"
                                   "  if (i < n) st_st(out, (ulong)i, AS_FLOAT(in[i]));\n"
                                   "}\n"
                                   "KERNEL void st_load(GLOBAL st_t* in, GLOBAL uint* out, const uint n) {\n"
                                   "  const uint i = (uint)get_global_id(0);\n"
                                   "  if (i < n) out[i] = AS_UINT(st_ld(in, (ulong)i));\n"
                                   "}\n";
        const std::vector<backend::KernelSignature> sigs{
            {"st_store", {{"in", ArgType::buffer}, {"out", ArgType::buffer}, {"n", ArgType::u32}}},
            {"st_load", {{"in", ArgType::buffer}, {"out", ArgType::buffer}, {"n", ArgType::u32}}}};
        backend::BuildOptions opt;
        opt.f16s_variant = std::string(model::variant_name(variant));
        prog_ = dev.build(source, sigs, opt);
        q_ = dev.queue();
    }

    std::vector<std::uint16_t> store(std::span<const std::uint32_t> bits) {
        std::vector<std::uint16_t> out(bits.size());
        run("st_store", bits.data(), bits.size() * 4, out.data(), out.size() * 2, bits.size());
        return out;
    }

    std::vector<std::uint32_t> load(std::span<const std::uint16_t> pats) {
        std::vector<std::uint32_t> out(pats.size());
        run("st_load", pats.data(), pats.size() * 2, out.data(), out.size() * 4, pats.size());
        return out;
    }

private:
    void run(const char* kernel, const void* in, std::size_t in_bytes, void* out, std::size_t out_bytes, std::size_t n) {
        auto bi = dev_.allocate(backend::BufferDesc{in_bytes});
        auto bo = dev_.allocate(backend::BufferDesc{out_bytes});
        q_->write(*bi, 0, in_bytes, in);
        backend::Kernel& k = prog_->kernel(kernel);
        k.set("in", *bi);
        k.set("out", *bo);
        k.set("n", static_cast<std::uint32_t>(n));
        backend::Launch l;
        l.dims = 1;
        l.local = {64, 1, 1};
        l.global = {(static_cast<std::uint64_t>(n) + 63u) / 64u * 64u, 1, 1};
        q_->launch(k, l).wait();
        q_->read(*bo, 0, out_bytes, out).wait();
        q_->finish();
    }

    backend::Device& dev_;
    std::unique_ptr<backend::Program> prog_;
    std::unique_ptr<backend::Queue> q_;
};

inline std::vector<std::string> run_f16s_checks(F16sRig& rig) {
    std::vector<std::string> failures;
    const std::span<const model::F16sVector> vec = model::f16s_vectors();
    std::vector<std::uint32_t> inputs;
    for (const model::F16sVector& v : vec) inputs.push_back(v.input);
    const std::vector<std::uint16_t> stored = rig.store(inputs);
    std::vector<std::uint16_t> patterns;
    for (const model::F16sVector& v : vec) patterns.push_back(v.stored);
    const std::vector<std::uint32_t> decoded = rig.load(patterns);
    for (std::size_t i = 0; i < vec.size(); ++i) {
        const model::F16sVector& v = vec[i];
        const bool ok_s = v.nan ? is_nan16(stored[i]) : stored[i] == v.stored;
        const bool ok_d = v.nan ? is_nan32(decoded[i]) : decoded[i] == v.decoded;
        if (!ok_s) failures.push_back(std::string(v.name) + " (stored)");
        if (!ok_d) failures.push_back(std::string(v.name) + " (decoded)");
    }
    std::vector<std::uint16_t> all(65536);
    for (std::uint32_t h = 0; h < 65536u; ++h) all[h] = static_cast<std::uint16_t>(h);
    const std::vector<std::uint32_t> dec = rig.load(all);
    const std::vector<std::uint16_t> back = rig.store(dec);
    std::size_t bad = 0;
    for (std::uint32_t h = 0; h < 65536u; ++h)
        if ((h & 0x7C00u) != 0x7C00u && back[h] != h) ++bad;
    if (bad != 0) failures.push_back("round trip (" + std::to_string(bad) + " patterns)");
    return failures;
}

}
