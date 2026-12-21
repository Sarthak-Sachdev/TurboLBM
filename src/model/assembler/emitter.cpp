#include "model/assembler/emitter.hpp"

#include <algorithm>
#include <utility>

namespace turbolbm::model {

void Emitter::section(std::string module, std::string gen) {
    module_ = std::move(module);
    gen_ = std::move(gen);
}

void Emitter::line(std::string_view text) {
    std::size_t b = 0;
    for (;;) {
        const auto e = text.find('\n', b);
        const std::string_view one = text.substr(b, e == std::string_view::npos ? std::string_view::npos : e - b);
        if (!one.empty()) text_.append(static_cast<std::size_t>(indent_) * 4, ' ');
        text_.append(one);
        text_ += '\n';
        lines_.add(LineSpan{next_, next_, Origin{module_, "gen:" + gen_, 1}});
        ++next_;
        if (e == std::string_view::npos) break;
        b = e + 1;
    }
}

void Emitter::indent(int delta) { indent_ = std::max(0, indent_ + delta); }

void Emitter::fragment(const Origin& origin, std::string_view body) {
    if (body.empty()) return;
    const std::uint32_t first = next_;
    std::size_t b = 0;
    for (;;) {
        const auto e = body.find('\n', b);
        const std::string_view one = body.substr(b, e == std::string_view::npos ? std::string_view::npos : e - b);
        if (!one.empty()) text_.append(static_cast<std::size_t>(indent_) * 4, ' ');
        text_.append(one);
        text_ += '\n';
        ++next_;
        if (e == std::string_view::npos) break;
        b = e + 1;
    }
    lines_.add(LineSpan{first, next_ - 1, origin});
}

std::uint32_t Emitter::next_line() const { return next_; }

std::string Emitter::text() const { return text_; }

const LineMap& Emitter::lines() const { return lines_; }

}
