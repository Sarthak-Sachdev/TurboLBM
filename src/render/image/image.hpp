#pragma once

#include <cstdint>
#include <filesystem>
#include <string>
#include <vector>

namespace turbolbm::render {

enum class PngMode { zlib, stored };
enum class ImageFormat { png, qoi };

std::vector<std::uint8_t> encode_qoi(std::uint32_t width, std::uint32_t height, const std::uint8_t* rgba);
std::vector<std::uint8_t> encode_png(std::uint32_t width, std::uint32_t height, const std::uint8_t* rgba, PngMode mode);

void write_qoi(const std::filesystem::path& path, std::uint32_t width, std::uint32_t height, const std::uint8_t* rgba);
void write_png(const std::filesystem::path& path, std::uint32_t width, std::uint32_t height, const std::uint8_t* rgba, PngMode mode);

bool png_zlib_available();

std::string image_file_name(const std::string& name, const std::string& camera, std::uint64_t step, ImageFormat format);

namespace detail {
void write_bytes(const std::filesystem::path& path, const std::vector<std::uint8_t>& bytes);
}

}
