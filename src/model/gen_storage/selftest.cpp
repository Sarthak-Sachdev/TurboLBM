#include "model/gen_storage/selftest.hpp"

#include <memory>

#include "backend/probe.hpp"
#include "base/error.hpp"

namespace turbolbm::model {
namespace {

bool is_nan32(std::uint32_t b) { return (b & 0x7F800000u) == 0x7F800000u && (b & 0x007FFFFFu) != 0u; }
bool is_nan16(std::uint32_t h) { return (h & 0x7C00u) == 0x7C00u && (h & 0x03FFu) != 0u; }

class Rig {
public:
    Rig(backend::Device& dev, Elem elem, F16sVariant variant, F16sFault fault, F16cFault f16c_fault) : dev_(dev) {
        const std::vector<StorageBuffer> bufs{{"st", elem}};
        const std::string source = std::string(backend::portability_prologue()) + "\n" +
                                   accessor_section(bufs, variant, fault, f16c_fault) +
                                   round_trip_function(bufs[0], variant, fault, f16c_fault) + "\n" +
                                   "KERNEL void st_store(GLOBAL uint* in, GLOBAL st_t* out, const uint n) {\n"
                                   "  const uint i = (uint)get_global_id(0);\n"
                                   "  if (i < n) st_st(out, (ulong)i, AS_FLOAT(in[i]));\n"
                                   "}\n"
                                   "KERNEL void st_load(GLOBAL st_t* in, GLOBAL uint* out, const uint n) {\n"
                                   "  const uint i = (uint)get_global_id(0);\n"
                                   "  if (i < n) out[i] = AS_UINT(st_ld(in, (ulong)i));\n"
                                   "}\n"
                                   "KERNEL void st_round(GLOBAL uint* in, GLOBAL uint* out, const uint n) {\n"
                                   "  const uint i = (uint)get_global_id(0);\n"
                                   "  if (i < n) out[i] = AS_UINT(st_rt(AS_FLOAT(in[i])));\n"
                                   "}\n";
        const std::vector<backend::KernelSignature> sigs{
            {"st_store", {{"in", ArgType::buffer}, {"out", ArgType::buffer}, {"n", ArgType::u32}}},
            {"st_load", {{"in", ArgType::buffer}, {"out", ArgType::buffer}, {"n", ArgType::u32}}},
            {"st_round", {{"in", ArgType::buffer}, {"out", ArgType::buffer}, {"n", ArgType::u32}}}};
        backend::BuildOptions opt;
        opt.f16s_variant = std::string(variant_name(variant));
        prog_ = dev.build(source, sigs, opt);
        q_ = dev.queue();
    }

    std::vector<std::uint16_t> store(const std::vector<std::uint32_t>& bits) {
        std::vector<std::uint16_t> out(bits.size());
        run("st_store", bits.data(), bits.size() * 4, out.data(), out.size() * 2, bits.size());
        return out;
    }

    std::vector<std::uint32_t> load(const std::vector<std::uint16_t>& pats) {
        std::vector<std::uint32_t> out(pats.size());
        run("st_load", pats.data(), pats.size() * 2, out.data(), out.size() * 4, pats.size());
        return out;
    }

    std::vector<std::uint32_t> round(const std::vector<std::uint32_t>& bits) {
        std::vector<std::uint32_t> out(bits.size());
        run("st_round", bits.data(), bits.size() * 4, out.data(), out.size() * 4, bits.size());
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

std::string round_check(Rig& rig, const std::vector<std::uint32_t>& vector_inputs) {
    std::vector<std::uint16_t> all(65536);
    for (std::uint32_t h = 0; h < 65536u; ++h) all[h] = static_cast<std::uint16_t>(h);
    const std::vector<std::uint32_t> dec = rig.load(all);
    std::vector<std::uint32_t> in = vector_inputs;
    for (const std::uint32_t d : dec) {
        in.push_back(d);
        if (!is_nan32(d) && (d & 0x7F800000u) != 0x7F800000u) in.push_back(d + 0x1800u);
    }
    const std::vector<std::uint32_t> want = rig.load(rig.store(in));
    const std::vector<std::uint32_t> got = rig.round(in);
    std::size_t bad = 0;
    for (std::size_t i = 0; i < in.size(); ++i)
        if (got[i] != want[i] && !(is_nan32(got[i]) && is_nan32(want[i]))) ++bad;
    return bad == 0 ? std::string() : "f_ROUND (" + std::to_string(bad) + " patterns)";
}

std::vector<std::string> run_checks(backend::Device& dev, F16sVariant variant, F16sFault fault) {
    Rig rig(dev, Elem::f16s, variant, fault, F16cFault::none);
    std::vector<std::string> failures;
    const std::span<const F16sVector> vec = f16s_vectors();
    std::vector<std::uint32_t> inputs;
    std::vector<std::uint16_t> patterns;
    for (const F16sVector& v : vec) {
        inputs.push_back(v.input);
        patterns.push_back(v.stored);
    }
    const std::vector<std::uint16_t> stored = rig.store(inputs);
    const std::vector<std::uint32_t> decoded = rig.load(patterns);
    for (std::size_t i = 0; i < vec.size(); ++i) {
        const F16sVector& v = vec[i];
        const bool ok_s = v.nan ? is_nan16(stored[i]) : stored[i] == v.stored;
        const bool ok_d = v.nan ? is_nan32(decoded[i]) : decoded[i] == v.decoded;
        if (!ok_s) failures.push_back(std::string(v.name) + " (stored)");
        if (!ok_d) failures.push_back(std::string(v.name) + " (decoded)");
    }
    std::vector<std::uint16_t> all(65536);
    for (std::uint32_t h = 0; h < 65536u; ++h) all[h] = static_cast<std::uint16_t>(h);
    const std::vector<std::uint16_t> back = rig.store(rig.load(all));
    std::size_t bad = 0;
    for (std::uint32_t h = 0; h < 65536u; ++h)
        if ((h & 0x7C00u) != 0x7C00u && back[h] != h) ++bad;
    if (bad != 0) failures.push_back("round trip (" + std::to_string(bad) + " patterns)");
    if (failures.empty()) {
        const std::string r = round_check(rig, inputs);
        if (!r.empty()) failures.push_back(r);
    }
    return failures;
}

std::vector<std::string> run_f16c_checks(backend::Device& dev, F16cFault fault) {
    Rig rig(dev, Elem::f16c, F16sVariant::software, F16sFault::none, fault);
    std::vector<std::string> failures;
    const std::span<const F16cVector> vec = f16c_vectors();
    std::vector<std::uint32_t> inputs;
    std::vector<std::uint16_t> patterns;
    for (const F16cVector& v : vec) {
        inputs.push_back(v.input);
        patterns.push_back(v.stored);
    }
    const std::vector<std::uint16_t> stored = rig.store(inputs);
    const std::vector<std::uint32_t> decoded = rig.load(patterns);
    for (std::size_t i = 0; i < vec.size(); ++i) {
        if (stored[i] != vec[i].stored) failures.push_back(std::string(vec[i].name) + " (stored)");
        if (decoded[i] != vec[i].decoded) failures.push_back(std::string(vec[i].name) + " (decoded)");
    }
    std::vector<std::uint16_t> all(65536);
    for (std::uint32_t h = 0; h < 65536u; ++h) all[h] = static_cast<std::uint16_t>(h);
    const std::vector<std::uint16_t> back = rig.store(rig.load(all));
    std::size_t bad = 0;
    for (std::uint32_t h = 0; h < 65536u; ++h)
        if (back[h] != h) ++bad;
    if (bad != 0) failures.push_back("round trip (" + std::to_string(bad) + " patterns)");
    if (failures.empty()) {
        const std::string r = round_check(rig, inputs);
        if (!r.empty()) failures.push_back(r);
    }
    return failures;
}

}

F16sSelfTest select_f16s_variant(backend::Device& device, F16sFault fault, F16sVariant requested) {
    F16sSelfTest r{F16sVariant::software, false, {}};
    if (requested == F16sVariant::hardware && device.info().half_storage) {
        r.hardware_tried = true;
        try {
            r.hardware_failures = run_checks(device, F16sVariant::hardware, fault);
        } catch (const Error& e) {
            r.hardware_failures = {std::string("hardware build: ") + e.what()};
        }
        if (r.hardware_failures.empty()) {
            r.variant = F16sVariant::hardware;
            return r;
        }
    }
    const F16sFault soft_fault = (requested == F16sVariant::hardware && fault == F16sFault::storage_round_trip_truncates) ? F16sFault::none : fault;
    const std::vector<std::string> soft = run_checks(device, F16sVariant::software, soft_fault);
    if (!soft.empty()) {
        std::string msg = "f16s self-test: the software variant fails on this device:";
        for (const std::string& f : soft) msg += " " + f + ";";
        throw Error(ErrorKind::Device, msg);
    }
    return r;
}

std::vector<std::string> f16c_self_test_failures(backend::Device& device, F16cFault fault) {
    try {
        return run_f16c_checks(device, fault);
    } catch (const Error& e) {
        return {std::string("build: ") + e.what()};
    }
}

void check_f16c(backend::Device& device, F16cFault fault) {
    const std::vector<std::string> failures = f16c_self_test_failures(device, fault);
    if (failures.empty()) return;
    std::string msg = "f16c self-test fails on device '" + device.info().name + "' (driver " + device.info().driver + "):";
    for (const std::string& f : failures) msg += " " + f + ";";
    throw Error(ErrorKind::Device, msg);
}

}
