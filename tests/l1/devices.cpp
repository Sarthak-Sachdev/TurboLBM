#define CL_TARGET_OPENCL_VERSION 300
#include <CL/cl.h>

#include <cstdio>
#include <string>
#include <vector>

#include "backend/backend.hpp"
#include "backend/probe.hpp"

namespace {

std::string trim_nul(std::string s) {
  const auto z = s.find('\0');
  if (z != std::string::npos) s.resize(z);
  return s;
}

std::string platform_info(cl_platform_id p, cl_platform_info what) {
  size_t n = 0;
  if (clGetPlatformInfo(p, what, 0, nullptr, &n) != CL_SUCCESS || n == 0) return "?";
  std::string s(n, '\0');
  clGetPlatformInfo(p, what, n, s.data(), nullptr);
  return trim_nul(s);
}

std::string device_info(cl_device_id d, cl_device_info what) {
  size_t n = 0;
  if (clGetDeviceInfo(d, what, 0, nullptr, &n) != CL_SUCCESS || n == 0) return "?";
  std::string s(n, '\0');
  clGetDeviceInfo(d, what, n, s.data(), nullptr);
  return trim_nul(s);
}

}

std::string compiler_state(unsigned platform_index, unsigned device_index, const std::string& platform_version, const std::string& name) {
  try {
    for (const turbolbm::backend::DeviceInfo& info : turbolbm::backend::enumerate()) {
      if (info.platform_index != platform_index || info.device_index != device_index || info.platform != platform_version || info.name != name) continue;
      const std::vector<std::string> failed = turbolbm::backend::failed_compiler_probes(info);
      if (failed.empty()) return "ok";
      std::string s = "refused (ARCH-49: ";
      for (std::size_t i = 0; i < failed.size(); ++i) s += (i ? "; " : "") + failed[i];
      return s + ")";
    }
    return "unknown (not enumerated by the backend)";
  } catch (const std::exception& e) {
    return std::string("unusable (") + e.what() + ")";
  }
}

int main() {
  turbolbm::backend::prepare_process();
  cl_uint np = 0;
  if (clGetPlatformIDs(0, nullptr, &np) != CL_SUCCESS || np == 0) {
    std::printf("no OpenCL platforms found\n");
    return 1;
  }
  std::vector<cl_platform_id> plats(np);
  clGetPlatformIDs(np, plats.data(), nullptr);

  int total = 0;
  unsigned pi = 0;
  for (cl_platform_id p : plats) {
    const unsigned platform_index = pi++;
    cl_uint nd = 0;
    if (clGetDeviceIDs(p, CL_DEVICE_TYPE_ALL, 0, nullptr, &nd) != CL_SUCCESS || nd == 0) continue;
    std::vector<cl_device_id> devs(nd);
    clGetDeviceIDs(p, CL_DEVICE_TYPE_ALL, nd, devs.data(), nullptr);
    unsigned di = 0;
    for (cl_device_id d : devs) {
      const unsigned device_index = di++;
      cl_device_type type = 0;
      clGetDeviceInfo(d, CL_DEVICE_TYPE, sizeof type, &type, nullptr);
      cl_ulong mem = 0;
      clGetDeviceInfo(d, CL_DEVICE_GLOBAL_MEM_SIZE, sizeof mem, &mem, nullptr);
      const std::string ext = device_info(d, CL_DEVICE_EXTENSIONS);
      const auto has = [&](const char* e) { return ext.find(e) != std::string::npos; };
      const char* tname = (type & CL_DEVICE_TYPE_GPU) ? "GPU" : (type & CL_DEVICE_TYPE_CPU) ? "CPU" : "other";
      std::printf("Device %d\n", total++);
      std::printf("  platform       : %s\n", platform_info(p, CL_PLATFORM_NAME).c_str());
      std::printf("  device         : %s\n", device_info(d, CL_DEVICE_NAME).c_str());
      std::printf("  type           : %s\n", tname);
      std::printf("  vendor         : %s\n", device_info(d, CL_DEVICE_VENDOR).c_str());
      std::printf("  driver version : %s\n", device_info(d, CL_DRIVER_VERSION).c_str());
      std::printf("  OpenCL version : %s\n", device_info(d, CL_DEVICE_VERSION).c_str());
      std::printf("  global memory  : %.2f GiB\n", static_cast<double>(mem) / (1024.0 * 1024.0 * 1024.0));
      std::printf("  cl_khr_fp16    : %s\n", has("cl_khr_fp16") ? "yes" : "no");
      std::printf("  cl_khr_fp64    : %s\n", has("cl_khr_fp64") ? "yes" : "no");
      std::printf("  compiler       : %s\n", compiler_state(platform_index, device_index, platform_info(p, CL_PLATFORM_VERSION), device_info(d, CL_DEVICE_NAME)).c_str());
    }
  }
  if (total == 0) {
    std::printf("no OpenCL devices found\n");
    return 1;
  }
  return 0;
}
