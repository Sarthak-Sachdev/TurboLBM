#include "backend/probe.hpp"

#include "backend/errors.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <memory>
#include <string>
#include <vector>

namespace turbolbm::backend {

std::string_view portability_prologue(bool deterministic) {
    if (deterministic)
        return "#pragma OPENCL FP_CONTRACT OFF\n"
               "#define KERNEL kernel\n"
               "#define GLOBAL global\n"
               "#define CONSTANT constant\n"
               "#define FMA(a, b, c) fma((a), (b), (c))\n";
    return "#pragma OPENCL FP_CONTRACT ON\n"
           "#define KERNEL kernel\n"
           "#define GLOBAL global\n"
           "#define CONSTANT constant\n"
           "#define FMA(a, b, c) fma((a), (b), (c))\n";
}

ContractionProbe probe_contraction(Device& device) {
    const std::string source = std::string(portability_prologue()) +
                               "KERNEL void probe(GLOBAL const float* in, GLOBAL float* out) {\n"
                               "  const float a = in[0], b = in[1], c = in[2];\n"
                               "  out[0] = a * b + c;\n"
                               "  out[1] = FMA(a, b, c);\n"
                               "}\n";
    const std::vector<KernelSignature> sigs{{"probe", {{"in", ArgType::buffer_const}, {"out", ArgType::buffer}}}};
    auto program = device.build(source, sigs, BuildOptions{});
    Kernel& kernel = program->kernel("probe");

    const float a = 1.0f + 0x1p-12f, b = 1.0f + 0x1p-12f, c = -(1.0f + 0x1p-11f);
    const float in[3] = {a, b, c};
    volatile float product = a * b;
    const float expect_unfused = product + c;
    const float expect_fused = std::fma(a, b, c);

    auto in_buf = device.allocate(BufferDesc{sizeof in});
    auto out_buf = device.allocate(BufferDesc{2 * sizeof(float)});
    auto queue = device.queue();
    queue->write(*in_buf, 0, sizeof in, in);
    kernel.set("in", *in_buf);
    kernel.set("out", *out_buf);
    queue->launch(kernel, Launch{}).wait();
    float out[2] = {};
    queue->read(*out_buf, 0, sizeof out, out).wait();

    return ContractionProbe{std::memcmp(&out[0], &expect_unfused, sizeof(float)) == 0,
                            std::memcmp(&out[1], &expect_fused, sizeof(float)) == 0};
}

namespace {

constexpr std::string_view kStoreAddress =
    "kernel void t(global float* restrict out) {\n"
    "    const uint id = (uint)get_global_id(0);\n"
    "    if (id >= 35u) return;\n"
    "    const uint n = id % 35u;\n"
    "    for (uint k = 0u; k < 9u; ++k) out[(ulong)k * 35u + n] = (float)(k * 35u + n + 1u);\n"
    "}\n";

const CompilerProbe kProbes[] = {
    {"store_address", kStoreAddress, 315, 64, 64},
};

}

std::span<const CompilerProbe> compiler_probes() { return std::span<const CompilerProbe>(kProbes); }

std::vector<float> probe_reference(const CompilerProbe& probe) {
    std::vector<float> ref(probe.elements);
    for (std::uint32_t i = 0; i < probe.elements; ++i) ref[i] = static_cast<float>(i + 1u);
    return ref;
}

bool probe_result_ok(const CompilerProbe& probe, std::span<const float> out) {
    const std::vector<float> ref = probe_reference(probe);
    return out.size() == ref.size() && std::memcmp(out.data(), ref.data(), ref.size() * sizeof(float)) == 0;
}

namespace {

std::string one_line(const std::string& text) {
    std::string s = text.substr(0, text.find_first_of("\r\n"));
    if (s.size() > 120) s = s.substr(0, 117) + "...";
    return s;
}

std::string probe_failure(Device& device, const CompilerProbe& probe) {
    const std::string name(probe.name);
    try {
        const std::vector<KernelSignature> sigs{{"t", {{"out", ArgType::buffer}}}};
        auto program = device.build(probe.source, sigs, BuildOptions{});
        Kernel& kernel = program->kernel("t");

        const std::uint64_t bytes = std::uint64_t{probe.elements} * sizeof(float);
        auto buffer = device.allocate(BufferDesc{bytes});
        auto queue = device.queue();
        const std::vector<float> sentinel(probe.elements, -1.0f);
        queue->write(*buffer, 0, bytes, sentinel.data()).wait();
        kernel.set("out", *buffer);
        Launch launch;
        launch.dims = 1;
        launch.global = {probe.global, 1, 1};
        launch.local = {probe.local, 1, 1};
        queue->launch(kernel, launch).wait();
        std::vector<float> out(probe.elements, -2.0f);
        queue->read(*buffer, 0, bytes, out.data()).wait();
        return probe_result_ok(probe, out) ? std::string() : name;
    } catch (const BuildError& e) {
        return name + " (" + one_line(e.what()) + ")";
    } catch (const DeviceError& e) {
        return name + " (" + one_line(e.what()) + ")";
    } catch (const LaunchError& e) {
        return name + " (" + one_line(e.what()) + ")";
    } catch (const BindError& e) {
        return name + " (" + one_line(e.what()) + ")";
    }
}

}

namespace detail {

std::vector<std::string> failed_probes_on(Device& device) {
    std::vector<std::string> failed;
    for (const CompilerProbe& probe : compiler_probes())
        if (std::string f = probe_failure(device, probe); !f.empty()) failed.push_back(std::move(f));
    return failed;
}

}

std::vector<std::string> failed_compiler_probes(const DeviceInfo& info) {
    std::unique_ptr<Device> device = Device::open_unchecked(info);
    return detail::failed_probes_on(*device);
}

}
