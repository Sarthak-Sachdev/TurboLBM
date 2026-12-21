#include <CL/cl.h>

#include <algorithm>
#include <cstdlib>
#include <iostream>
#include <map>
#include <regex>
#include <string>
#include <vector>

#include "backend/backend.hpp"
#include "backend/cache.hpp"
#include "model/gen_storage/selftest.hpp"
#include "model/program/program.hpp"
#include "sim/bench/m114_internal.hpp"

namespace bn = turbolbm::sim::bench;

namespace {

std::string quote(const std::string& s) {
    std::string o = "\"";
    for (const char c : s) {
        if (c == '"' || c == '\\') o += '\\';
        if (c == '\n') o += "\\n";
        else o += c;
    }
    return o + "\"";
}

}

int main(int argc, char** argv) {
    turbolbm::backend::prepare_process();
#ifdef _WIN32
    _putenv_s("CUDA_CACHE_DISABLE", "1");
#else
    setenv("CUDA_CACHE_DISABLE", "1", 1);
#endif
    bool identify = false;
    for (int i = 1; i < argc; ++i)
        if (std::string(argv[i]) == "--identify") {
            identify = true;
            for (int k = i; k + 1 < argc; ++k) argv[k] = argv[k + 1];
            --argc;
            break;
        }
    std::map<std::string, std::string> kv;
    for (int i = 1; i + 1 < argc; i += 2) kv[std::string(argv[i]).substr(2)] = argv[i + 1];
    if (identify) {
        try {
            if (!kv.count("device")) throw std::runtime_error("--identify needs --device");
            const std::string want = bn::detail::lower(kv["device"]);
            for (const auto& d : turbolbm::backend::enumerate()) {
                if (bn::detail::lower(d.name).find(want) == std::string::npos) continue;
                cl_uint np = 0;
                clGetPlatformIDs(0, nullptr, &np);
                std::vector<cl_platform_id> plats(np);
                clGetPlatformIDs(np, plats.data(), nullptr);
                std::string c_version;
                for (const cl_platform_id p : plats) {
                    cl_uint nd = 0;
                    clGetDeviceIDs(p, CL_DEVICE_TYPE_ALL, 0, nullptr, &nd);
                    std::vector<cl_device_id> ds(nd);
                    clGetDeviceIDs(p, CL_DEVICE_TYPE_ALL, nd, ds.data(), nullptr);
                    for (const cl_device_id dv : ds) {
                        char name[256] = {}, ver[256] = {};
                        clGetDeviceInfo(dv, CL_DEVICE_NAME, sizeof name, name, nullptr);
                        if (c_version.empty() && d.name == name) {
                            clGetDeviceInfo(dv, CL_DEVICE_OPENCL_C_VERSION, sizeof ver, ver, nullptr);
                            c_version = ver;
                        }
                    }
                }
                std::cout << "{\"device\": " << quote(d.name) << ", \"platform\": " << quote(d.platform) << ", \"driver\": " << quote(d.driver) << ", \"opencl_c_version\": " << quote(c_version) << "}" << (char)10;
                return 0;
            }
            throw std::runtime_error("no device named " + kv["device"]);
        } catch (const std::exception& e) {
            std::cerr << "turbolbm_kinfo: " << e.what() << (char)10;
            return 1;
        }
    }
    if (!kv.count("device")) {
        std::cerr << "usage: turbolbm_kinfo --device <name> [--case parity_f32] [--lattice ..] [--operator ..] [--box X,Y,Z] [--geometry ..] [--variant ..] [--modules-extra ..]\n";
        return 2;
    }
    try {
        const std::string dev_want = bn::detail::lower(kv["device"]);
        const std::string case_name = kv.count("case") ? kv["case"] : "parity_f32";
        std::map<std::string, std::string> ex_kv;
        for (const char* k : {"lattice", "operator", "tau", "box", "variant", "geometry", "modules-extra", "body-select"})
            if (kv.count(k)) ex_kv[k] = kv[k];
        const bn::RunExtras ex = bn::parse_run_extras(ex_kv);
        const bn::CaseSpec* spec = bn::find_case_spec(case_name);
        if (spec == nullptr) throw std::runtime_error("unknown case " + case_name);
        const turbolbm::backend::DeviceInfo* info = nullptr;
        const std::vector<turbolbm::backend::DeviceInfo> all = turbolbm::backend::enumerate();
        for (const auto& d : all)
            if (info == nullptr && bn::detail::lower(d.name).find(dev_want) != std::string::npos) info = &d;
        if (info == nullptr) throw std::runtime_error("no device named " + kv["device"]);
        const std::string modules = kv.count("modules") ? kv["modules"] : std::string(TURBOLBM_SOURCE_DIR) + "/modules";
        turbolbm::model::ModuleRegistry reg;
        reg.load_tree(modules);
        turbolbm::model::ModelConfig cfg = bn::make_config_ext(*spec, ex, bn::detail::resolve_box(ex, 64), turbolbm::model::LaunchShape::linear);
        for (const auto f : {turbolbm::model::Flavour::lean, turbolbm::model::Flavour::writing, turbolbm::model::Flavour::moments_only})
            if (std::find(cfg.flavours.begin(), cfg.flavours.end(), f) == cfg.flavours.end()) cfg.flavours.push_back(f);
        std::string f16s_text = "none";
        if (cfg.storage["f"] == turbolbm::model::Elem::f16s) {
            if (kv.count("f16s")) {
                if (kv["f16s"] != "hardware" && kv["f16s"] != "software") throw std::runtime_error("--f16s must be hardware or software");
                cfg.f16s = kv["f16s"] == "hardware" ? turbolbm::model::F16sVariant::hardware : turbolbm::model::F16sVariant::software;
            } else {
                std::unique_ptr<turbolbm::backend::Device> probe = turbolbm::backend::Device::open(*info);
                cfg.f16s = turbolbm::model::select_f16s_variant(*probe, turbolbm::model::F16sFault::none, cfg.f16s).variant;
            }
            f16s_text = cfg.f16s == turbolbm::model::F16sVariant::hardware ? "hardware" : "software";
        }
        turbolbm::model::ProgramSource src = turbolbm::model::assemble(reg, cfg);
        if (ex.variant != "production") {
            bn::VariantInput in;
            in.q = static_cast<std::uint32_t>(turbolbm::lattice(ex.lattice).q);
            if (cfg.params.count("mrt_q"))
                for (const double v : cfg.params.at("mrt_q").v) in.mrt_q.push_back(static_cast<float>(v));
            src.text = bn::apply_variant(ex.variant, src.text, in).text;
        }

        cl_uint np = 0;
        clGetPlatformIDs(0, nullptr, &np);
        std::vector<cl_platform_id> plats(np);
        clGetPlatformIDs(np, plats.data(), nullptr);
        cl_device_id dev = nullptr;
        for (const cl_platform_id p : plats) {
            cl_uint nd = 0;
            clGetDeviceIDs(p, CL_DEVICE_TYPE_ALL, 0, nullptr, &nd);
            std::vector<cl_device_id> ds(nd);
            clGetDeviceIDs(p, CL_DEVICE_TYPE_ALL, nd, ds.data(), nullptr);
            for (const cl_device_id d : ds) {
                char name[256] = {};
                clGetDeviceInfo(d, CL_DEVICE_NAME, sizeof name, name, nullptr);
                if (dev == nullptr && std::string(name) == info->name) dev = d;
            }
        }
        if (dev == nullptr) throw std::runtime_error("the OpenCL device was not found again");
        cl_int err = 0;
        cl_context ctx = clCreateContext(nullptr, 1, &dev, nullptr, nullptr, &err);
        const char* text = src.text.c_str();
        const std::size_t len = src.text.size();
        cl_program prog = clCreateProgramWithSource(ctx, 1, &text, &len, &err);
        turbolbm::backend::BuildOptions bo;
        bo.deterministic = cfg.deterministic;
        const bool nvidia = info->name.find("NVIDIA") != std::string::npos;
        std::string options = turbolbm::backend::build_option_string(*info, bo);
        if (nvidia) options += " -cl-nv-verbose";
        err = clBuildProgram(prog, 1, &dev, options.c_str(), nullptr, nullptr);
        std::size_t log_size = 0;
        clGetProgramBuildInfo(prog, dev, CL_PROGRAM_BUILD_LOG, 0, nullptr, &log_size);
        std::string log(log_size, '\0');
        clGetProgramBuildInfo(prog, dev, CL_PROGRAM_BUILD_LOG, log_size, log.data(), nullptr);
        if (err != CL_SUCCESS) throw std::runtime_error("build failed (" + std::to_string(err) + "): " + log);

        const turbolbm::sim::bench::Json fns = bn::parse_kinfo_log(log);
        std::cout << "{\"device\": " << quote(info->name) << ", \"driver\": " << quote(info->driver) << ", \"case\": " << quote(case_name) << ", \"variant\": " << quote(ex.variant) << ", \"f16s\": " << quote(f16s_text)
                  << ", \"options\": " << quote(options) << ", \"vendor_log\": " << (fns.size() == 0 ? "\"none: this vendor gives no register or spill log\"" : "\"nvidia -cl-nv-verbose\"") << ", \"kernels\": [";
        bool first = true;
        for (const auto& k : src.kernels) {
            cl_kernel kern = clCreateKernel(prog, k.name.c_str(), &err);
            if (err != CL_SUCCESS) continue;
            cl_ulong priv = 0;
            clGetKernelWorkGroupInfo(kern, dev, CL_KERNEL_PRIVATE_MEM_SIZE, sizeof priv, &priv, nullptr);
            long regs = -1, stores = -1, loads = -1, stack = -1;
            for (std::size_t f = 0; f < fns.size(); ++f)
                if (fns.at(f).at("name").as_string() == k.name) {
                    regs = fns.at(f).at("registers").type() == bn::Json::Type::number ? static_cast<long>(fns.at(f).at("registers").as_number()) : -1;
                    stores = static_cast<long>(fns.at(f).at("spill_stores").as_number());
                    loads = static_cast<long>(fns.at(f).at("spill_loads").as_number());
                    stack = static_cast<long>(fns.at(f).at("stack_bytes").as_number());
                }
            std::cout << (first ? "" : ", ") << "{\"name\": " << quote(k.name) << ", \"registers\": " << regs << ", \"spill_stores_bytes\": " << stores << ", \"spill_loads_bytes\": " << loads << ", \"stack_bytes\": " << stack
                      << ", \"private_mem_bytes\": " << priv << "}";
            first = false;
            clReleaseKernel(kern);
        }
        std::cout << "], \"functions\": " << fns.dump() << "}\n";
        clReleaseProgram(prog);
        clReleaseContext(ctx);
        return 0;
    } catch (const std::exception& e) {
        std::cerr << "turbolbm_kinfo: " << e.what() << "\n";
        return 1;
    }
}
