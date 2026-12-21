#pragma once

#include <bit>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <map>
#include <stdexcept>
#include <string>
#include <string_view>
#include <type_traits>
#include <vector>

static_assert(std::endian::native == std::endian::little, "npz reader assumes a little-endian host");

namespace turbolbm::test {

struct NpyArray {
    std::string dtype;
    std::vector<std::uint64_t> shape;
    std::vector<std::byte> data;

    template <class T>
    std::vector<T> as() const {
        const char* want = nullptr;
        if constexpr (std::is_same_v<T, float>) want = "<f4";
        else if constexpr (std::is_same_v<T, std::int32_t>) want = "<i4";
        else if constexpr (std::is_same_v<T, std::int64_t>) want = "<i8";
        else if constexpr (std::is_same_v<T, std::uint8_t>) want = "|u1";
        else static_assert(!sizeof(T), "NpyArray::as<T>: unsupported element type");
        if (dtype != want) throw std::runtime_error("npz: dtype " + dtype + " requested as " + want);
        std::vector<T> out(data.size() / sizeof(T));
        if (!out.empty()) std::memcpy(out.data(), data.data(), out.size() * sizeof(T));
        return out;
    }

    std::string str() const {
        if (dtype.size() < 3 || dtype[0] != '<' || dtype[1] != 'U')
            throw std::runtime_error("npz: dtype " + dtype + " is not a unicode string");
        std::size_t n = data.size() / 4;
        const auto code_point = [&](std::size_t i) {
            std::uint32_t cp = 0;
            for (int b = 0; b < 4; ++b) cp |= static_cast<std::uint32_t>(std::to_integer<unsigned>(data[4 * i + b])) << (8 * b);
            return cp;
        };
        while (n > 0 && code_point(n - 1) == 0) --n;
        std::string out;
        for (std::size_t i = 0; i < n; ++i) {
            const std::uint32_t cp = code_point(i);
            if (cp < 0x80) out += static_cast<char>(cp);
            else if (cp < 0x800) { out += static_cast<char>(0xC0 | (cp >> 6)); out += static_cast<char>(0x80 | (cp & 0x3F)); }
            else if (cp < 0x10000) { out += static_cast<char>(0xE0 | (cp >> 12)); out += static_cast<char>(0x80 | ((cp >> 6) & 0x3F)); out += static_cast<char>(0x80 | (cp & 0x3F)); }
            else { out += static_cast<char>(0xF0 | (cp >> 18)); out += static_cast<char>(0x80 | ((cp >> 12) & 0x3F)); out += static_cast<char>(0x80 | ((cp >> 6) & 0x3F)); out += static_cast<char>(0x80 | (cp & 0x3F)); }
        }
        return out;
    }
};

class Npz {
public:
    explicit Npz(const std::filesystem::path& path) {
        std::ifstream in(path, std::ios::binary);
        if (!in) throw std::runtime_error("npz: cannot open " + path.string());
        const std::vector<unsigned char> buf((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
        parse(buf, path.string());
    }

    bool has(std::string_view name) const { return arrays_.find(std::string(name)) != arrays_.end(); }

    const NpyArray& at(std::string_view name) const {
        const auto it = arrays_.find(std::string(name));
        if (it == arrays_.end()) throw std::runtime_error("npz: no member " + std::string(name));
        return it->second;
    }

    std::vector<std::string> names() const {
        std::vector<std::string> out;
        for (const auto& kv : arrays_) out.push_back(kv.first);
        return out;
    }

private:
    using Bytes = std::vector<unsigned char>;

    static std::uint64_t rd(const Bytes& b, std::size_t off, int nbytes) {
        if (off + static_cast<std::size_t>(nbytes) > b.size()) throw std::runtime_error("npz: truncated archive");
        std::uint64_t v = 0;
        for (int i = 0; i < nbytes; ++i) v |= static_cast<std::uint64_t>(b[off + i]) << (8 * i);
        return v;
    }

    void parse(const Bytes& b, const std::string& file) {
        std::size_t pos = 0;
        while (pos + 4 <= b.size() && rd(b, pos, 4) == 0x04034b50u) {
            const std::uint64_t flags = rd(b, pos + 6, 2), method = rd(b, pos + 8, 2);
            std::uint64_t csize = rd(b, pos + 18, 4), usize = rd(b, pos + 22, 4);
            const std::size_t nlen = static_cast<std::size_t>(rd(b, pos + 26, 2)), elen = static_cast<std::size_t>(rd(b, pos + 28, 2));
            if (pos + 30 + nlen + elen > b.size()) throw std::runtime_error("npz: truncated header in " + file);
            std::string name(reinterpret_cast<const char*>(b.data() + pos + 30), nlen);
            if (flags & 8u) throw std::runtime_error("npz: member " + name + " uses a data descriptor (flag bit 3)");
            if (method != 0) throw std::runtime_error("npz: member " + name + " is compressed (method " + std::to_string(method) + ")");
            if (csize == 0xFFFFFFFFull || usize == 0xFFFFFFFFull) {
                const std::size_t ex = pos + 30 + nlen;
                std::size_t e = 0;
                bool found = false;
                while (e + 4 <= elen) {
                    const std::uint64_t id = rd(b, ex + e, 2), sz = rd(b, ex + e + 2, 2);
                    if (id == 1) {
                        std::size_t q = ex + e + 4;
                        if (usize == 0xFFFFFFFFull) { usize = rd(b, q, 8); q += 8; }
                        if (csize == 0xFFFFFFFFull) { csize = rd(b, q, 8); }
                        found = true;
                        break;
                    }
                    e += 4 + static_cast<std::size_t>(sz);
                }
                if (!found) throw std::runtime_error("npz: member " + name + " has size 0xFFFFFFFF but no zip64 extra field");
            }
            const std::size_t data0 = pos + 30 + nlen + elen;
            if (data0 + csize > b.size()) throw std::runtime_error("npz: member " + name + " is truncated");
            if (csize != usize) throw std::runtime_error("npz: member " + name + " has different stored and uncompressed sizes");
            if (name.size() > 4 && name.compare(name.size() - 4, 4, ".npy") == 0) name.resize(name.size() - 4);
            arrays_[name] = parse_npy(b, data0, static_cast<std::size_t>(csize), name);
            pos = data0 + static_cast<std::size_t>(csize);
        }
        if (pos + 4 > b.size() || (rd(b, pos, 4) != 0x02014b50u && rd(b, pos, 4) != 0x06054b50u))
            throw std::runtime_error("npz: truncated archive " + file + " (no central directory after the last member)");
    }

    static NpyArray parse_npy(const Bytes& b, std::size_t off, std::size_t size, const std::string& member) {
        const auto fail = [&](const std::string& why) { return std::runtime_error("npz: member " + member + ": " + why); };
        if (size < 10 || std::memcmp(b.data() + off, "\x93NUMPY", 6) != 0) throw fail("not an NPY array");
        const unsigned major = b[off + 6];
        std::size_t hlen, hstart;
        if (major == 1) { hlen = static_cast<std::size_t>(rd(b, off + 8, 2)); hstart = off + 10; }
        else if (major == 2) { hlen = static_cast<std::size_t>(rd(b, off + 8, 4)); hstart = off + 12; }
        else throw fail("unsupported NPY version " + std::to_string(major));
        if (hstart + hlen > off + size) throw fail("truncated NPY header");
        const std::string h(reinterpret_cast<const char*>(b.data() + hstart), hlen);

        const auto value_after = [&](const std::string& key) {
            const std::size_t k = h.find("'" + key + "'");
            if (k == std::string::npos) throw fail("header lacks '" + key + "'");
            std::size_t c = h.find(':', k);
            if (c == std::string::npos) throw fail("malformed header");
            ++c;
            while (c < h.size() && h[c] == ' ') ++c;
            return c;
        };
        NpyArray a;
        {
            std::size_t c = value_after("descr");
            if (h[c] != '\'') throw fail("malformed descr");
            const std::size_t e = h.find('\'', c + 1);
            a.dtype = h.substr(c + 1, e - c - 1);
        }
        {
            const std::size_t c = value_after("fortran_order");
            if (h.compare(c, 5, "False") != 0) throw fail("fortran_order must be False");
        }
        {
            std::size_t c = value_after("shape");
            if (h[c] != '(') throw fail("malformed shape");
            const std::size_t e = h.find(')', c);
            if (e == std::string::npos) throw fail("shape lacks ')'");
            for (++c; c < e;) {
                while (c < e && (h[c] == ' ' || h[c] == ',')) ++c;
                if (c >= e) break;
                if (h[c] < '0' || h[c] > '9') throw fail("shape token is not a number");
                std::uint64_t v = 0;
                while (c < e && h[c] >= '0' && h[c] <= '9') v = v * 10 + static_cast<std::uint64_t>(h[c++] - '0');
                a.shape.push_back(v);
            }
        }
        std::size_t item = 0;
        if (a.dtype == "<f4" || a.dtype == "<i4") item = 4;
        else if (a.dtype == "<i8") item = 8;
        else if (a.dtype == "|u1") item = 1;
        else if (a.dtype.size() > 2 && a.dtype[0] == '<' && a.dtype[1] == 'U') {
            try { item = 4 * static_cast<std::size_t>(std::stoul(a.dtype.substr(2))); }
            catch (const std::exception&) { throw fail("unsupported dtype " + a.dtype); }
        }
        else throw fail("unsupported dtype " + a.dtype);
        std::uint64_t count = 1;
        for (const auto s : a.shape) count *= s;
        const std::size_t dstart = hstart + hlen;
        if (dstart + count * item > off + size) throw fail("data shorter than the shape says");
        a.data.resize(static_cast<std::size_t>(count) * item);
        if (!a.data.empty()) std::memcpy(a.data.data(), b.data() + dstart, a.data.size());
        return a;
    }

    std::map<std::string, NpyArray> arrays_;
};

}
