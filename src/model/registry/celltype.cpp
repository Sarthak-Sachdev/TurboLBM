#include "model/registry/celltype.hpp"

#include <algorithm>
#include <cctype>
#include <format>
#include <sstream>

#include <toml++/toml.hpp>

#include "base/error.hpp"
#include "model/modules/errors.hpp"

namespace turbolbm::model {

namespace {

[[noreturn]] void fail(ErrorCode c, const std::string& module, const std::string& detail) {
    throw AssemblyError(c, "ARCH-10", module, SrcPos{}, detail);
}

std::string quote(const std::string& s) {
    std::string o = "\"";
    for (char ch : s) {
        if (ch == '"' || ch == '\\') o += '\\';
        o += ch;
    }
    return o + "\"";
}

[[noreturn]] void malformed(const std::string& what) {
    throw Error(ErrorKind::InvalidArgument, "cell-type bit map: " + what);
}

}

std::uint32_t BitGroup::mask() const {
    const std::uint64_t m = (width >= 32 ? std::uint64_t(0xFFFFFFFFu) : ((std::uint64_t(1) << width) - 1));
    return static_cast<std::uint32_t>(m << offset);
}

std::uint32_t BitGroup::code(std::string_view value) const {
    for (std::size_t i = 0; i < values.size(); ++i)
        if (values[i] == value) return static_cast<std::uint32_t>(std::uint64_t(i) << offset);
    throw Error(ErrorKind::InvalidArgument, "cell-type group '" + name + "' has no value '" + std::string(value) + "'");
}

CelltypeLayout CelltypeLayout::allocate(std::span<const BitGroupRequest> requests) {
    std::vector<BitGroupRequest> merged;
    for (const BitGroupRequest& r : requests) {
        if (r.width == 0) fail(ErrorCode::E_MANIFEST, r.module, "cell-type group '" + r.name + "' has width 0");
        if (r.width < 32 && r.values.size() > (std::uint64_t(1) << r.width))
            fail(ErrorCode::E_MANIFEST, r.module,
                 "cell-type group '" + r.name + "' has " + std::to_string(r.values.size()) + " values, more than 2^" +
                     std::to_string(r.width));
        const auto it = std::find_if(merged.begin(), merged.end(), [&](const BitGroupRequest& m) { return m.name == r.name; });
        if (it == merged.end()) {
            merged.push_back(r);
        } else {
            fail(ErrorCode::E_CONFLICT, r.module,
                 "cell-type group '" + r.name + "' is declared by both modules '" + it->module + "' and '" + r.module + "' (one module owns a group)");
        }
    }
    std::stable_sort(merged.begin(), merged.end(), [](const BitGroupRequest& a, const BitGroupRequest& b) {
        return a.width != b.width ? a.width > b.width : a.name < b.name;
    });
    CelltypeLayout lay;
    std::uint32_t offset = 0;
    for (const BitGroupRequest& r : merged) {
        if (std::uint64_t(offset) + r.width > 32)
            fail(ErrorCode::E_MANIFEST, r.module,
                 "cell-type bit groups need more than 32 bits (group '" + r.name + "' does not fit at bit " +
                     std::to_string(offset) + ")");
        lay.groups_.push_back(BitGroup{r.name, offset, r.width, r.values, r.module});
        offset += r.width;
    }
    return lay;
}

const BitGroup* CelltypeLayout::find(std::string_view name) const {
    for (const BitGroup& g : groups_)
        if (g.name == name) return &g;
    return nullptr;
}

std::span<const BitGroup> CelltypeLayout::groups() const { return groups_; }

std::uint32_t CelltypeLayout::bits_used() const {
    std::uint32_t n = 0;
    for (const BitGroup& g : groups_) n = std::max(n, g.offset + g.width);
    return n;
}

Elem CelltypeLayout::elem() const {
    const std::uint32_t b = bits_used();
    return b <= 8 ? Elem::u8 : b <= 16 ? Elem::u16 : Elem::u32;
}

std::string CelltypeLayout::to_text() const {
    std::ostringstream o;
    for (const BitGroup& g : groups_) {
        o << "[[group]]\nname = " << quote(g.name) << "\noffset = " << g.offset << "\nwidth = " << g.width
          << "\nmodule = " << quote(g.module) << "\nvalues = [";
        for (std::size_t i = 0; i < g.values.size(); ++i) o << (i ? ", " : "") << quote(g.values[i]);
        o << "]\n\n";
    }
    return o.str();
}

CelltypeLayout CelltypeLayout::from_text(std::string_view text) {
    toml::table t;
    try {
        t = toml::parse(text);
    } catch (const toml::parse_error& e) {
        malformed(std::string(e.description()));
    }
    CelltypeLayout lay;
    const toml::node* arr_node = t.get("group");
    if (arr_node == nullptr) return lay;
    const toml::array* arr = arr_node->as_array();
    if (arr == nullptr) malformed("'group' is not an array of tables");
    std::uint64_t used_mask = 0;
    for (const toml::node& n : *arr) {
        const toml::table* g = n.as_table();
        if (g == nullptr) malformed("'group' entry is not a table");
        const toml::node_view<const toml::node> name = (*g)["name"], offset = (*g)["offset"], width = (*g)["width"];
        const toml::array* vals = g->get_as<toml::array>("values");
        if (!name.is_string() || !offset.is_integer() || !width.is_integer() || vals == nullptr)
            malformed("a group needs name (string), offset, width (integers) and values (array)");
        const std::int64_t off = offset.as_integer()->get(), wid = width.as_integer()->get();
        BitGroup b;
        b.name = name.as_string()->get();
        if (wid < 1 || off < 0 || off + wid > 32) malformed("group '" + b.name + "' has an invalid offset or width");
        b.offset = static_cast<std::uint32_t>(off);
        b.width = static_cast<std::uint32_t>(wid);
        if (const auto mod = g->get_as<std::string>("module")) b.module = mod->get();
        for (const toml::node& v : *vals) {
            const auto s = v.value<std::string>();
            if (!s) malformed("a value of group '" + b.name + "' is not a string");
            b.values.push_back(*s);
        }
        if (lay.find(b.name) != nullptr) malformed("group '" + b.name + "' appears twice");
        if (used_mask & b.mask()) malformed("group '" + b.name + "' overlaps another group");
        used_mask |= b.mask();
        lay.groups_.push_back(std::move(b));
    }
    std::stable_sort(lay.groups_.begin(), lay.groups_.end(), [](const BitGroup& a, const BitGroup& b) { return a.offset < b.offset; });
    return lay;
}

std::string upper_ident(const std::string& s) {
    std::string out;
    for (const char c : s) out += (std::isalnum(static_cast<unsigned char>(c)) != 0) ? static_cast<char>(std::toupper(static_cast<unsigned char>(c))) : '_';
    return out;
}

const char* celltype_c_type(Elem e) { return e == Elem::u8 ? "uchar" : e == Elem::u16 ? "ushort" : "uint"; }

std::string hex_literal(std::uint32_t v, Elem e) { return std::format("0x{:0{}x}u", v, e == Elem::u8 ? 2 : e == Elem::u16 ? 4 : 8); }

}
