#pragma once

#include <cstdint>
#include <optional>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace turbolbm {

enum class ArgType : std::uint8_t { f32, i32, u32, u64, buffer, buffer_const };

struct Origin {
    std::string module, file;
    std::uint32_t first_line = 1;
};

struct LineSpan {
    std::uint32_t first = 0, last = 0;
    Origin origin;
};

class LineMap {
public:
    void add(LineSpan span);
    std::optional<std::pair<Origin, std::uint32_t>> lookup(std::uint32_t line) const;
    std::string remap_log(std::string_view log) const;

private:
    std::vector<LineSpan> spans_;
};

}
