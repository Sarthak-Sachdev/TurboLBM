#pragma once

#include <cstdint>
#include <map>
#include <string>
#include <string_view>

#include "base/kernel_types.hpp"

namespace turbolbm::model {

class Emitter {
public:
    void section(std::string module, std::string gen);
    void line(std::string_view text);
    void indent(int delta);
    void fragment(const Origin&, std::string_view body);
    std::uint32_t next_line() const;
    std::string text() const;
    const LineMap& lines() const;
    std::map<std::string, std::string>& helper_names() { return helpers_; }

private:
    std::string text_;
    LineMap lines_;
    std::uint32_t next_ = 1;
    int indent_ = 0;
    std::string module_, gen_;
    std::map<std::string, std::string> helpers_;
};

}
