#include "render/image/image.hpp"

namespace turbolbm::render {

std::string image_file_name(const std::string& name, const std::string& camera, std::uint64_t step, ImageFormat format) {
    std::string digits = std::to_string(step);
    if (digits.size() < 10) digits.insert(0, 10 - digits.size(), '0');
    return name + "_" + camera + "_" + digits + (format == ImageFormat::png ? ".png" : ".qoi");
}

}
