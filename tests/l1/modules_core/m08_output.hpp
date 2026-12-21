#pragma once

#include <array>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <map>
#include <string>
#include <system_error>
#include <vector>

namespace turbolbm_m08 {

inline std::filesystem::path output_dir(const std::string& name) {
    std::error_code ec;
    std::filesystem::path root = std::filesystem::current_path(ec);
    std::filesystem::path base = root;
    for (std::filesystem::path p = root; !p.empty(); p = p.parent_path()) {
        if (std::filesystem::exists(p / "CMakeCache.txt", ec)) {
            base = p;
            break;
        }
        if (p == p.parent_path()) break;
    }
    const std::filesystem::path dir = base / "test-output" / name;
    std::filesystem::create_directories(dir, ec);
    return dir;
}

class Csv {
public:
    explicit Csv(std::vector<std::string> columns) : columns_(std::move(columns)) {}
    void row(const std::vector<double>& v) { rows_.push_back(v); }
    void write(const std::filesystem::path& path) const {
        std::ofstream out(path);
        for (std::size_t i = 0; i < columns_.size(); ++i) out << (i ? "," : "") << columns_[i];
        out << "\n";
        out.precision(9);
        for (const auto& r : rows_) {
            for (std::size_t i = 0; i < r.size(); ++i) out << (i ? "," : "") << r[i];
            out << "\n";
        }
    }

private:
    std::vector<std::string> columns_;
    std::vector<std::vector<double>> rows_;
};

class NpzWriter {
public:
    void add(const std::string& name, const std::vector<std::uint64_t>& shape, const std::vector<float>& data) {
        std::string header = "{'descr': '<f4', 'fortran_order': False, 'shape': (";
        for (std::size_t i = 0; i < shape.size(); ++i) header += std::to_string(shape[i]) + (shape.size() == 1 || i + 1 < shape.size() ? "," : "");
        header += "), }";
        while ((10 + header.size() + 1) % 64 != 0) header += ' ';
        header += '\n';
        std::string npy = "\x93NUMPY";
        npy += static_cast<char>(1);
        npy += static_cast<char>(0);
        npy += static_cast<char>(header.size() & 0xff);
        npy += static_cast<char>(header.size() >> 8);
        npy += header;
        npy.append(reinterpret_cast<const char*>(data.data()), data.size() * sizeof(float));
        members_.push_back({name + ".npy", std::move(npy)});
    }

    void write(const std::filesystem::path& path) const {
        std::string out, central;
        for (const Member& m : members_) {
            const std::uint32_t crc = crc32(m.data);
            const std::uint32_t offset = static_cast<std::uint32_t>(out.size());
            const std::uint32_t size = static_cast<std::uint32_t>(m.data.size());
            put32(out, 0x04034b50u);
            put16(out, 20); put16(out, 0); put16(out, 0); put16(out, 0); put16(out, 0x21);
            put32(out, crc); put32(out, size); put32(out, size);
            put16(out, static_cast<std::uint16_t>(m.name.size())); put16(out, 0);
            out += m.name;
            out += m.data;
            put32(central, 0x02014b50u);
            put16(central, 20); put16(central, 20); put16(central, 0); put16(central, 0); put16(central, 0); put16(central, 0x21);
            put32(central, crc); put32(central, size); put32(central, size);
            put16(central, static_cast<std::uint16_t>(m.name.size())); put16(central, 0); put16(central, 0);
            put16(central, 0); put16(central, 0); put32(central, 0); put32(central, offset);
            central += m.name;
        }
        const std::uint32_t cd_offset = static_cast<std::uint32_t>(out.size());
        out += central;
        put32(out, 0x06054b50u);
        put16(out, 0); put16(out, 0);
        put16(out, static_cast<std::uint16_t>(members_.size())); put16(out, static_cast<std::uint16_t>(members_.size()));
        put32(out, static_cast<std::uint32_t>(central.size())); put32(out, cd_offset); put16(out, 0);
        std::ofstream f(path, std::ios::binary);
        f.write(out.data(), static_cast<std::streamsize>(out.size()));
    }

private:
    struct Member {
        std::string name, data;
    };
    static void put16(std::string& s, std::uint16_t v) {
        s += static_cast<char>(v & 0xff);
        s += static_cast<char>(v >> 8);
    }
    static void put32(std::string& s, std::uint32_t v) {
        for (int i = 0; i < 4; ++i) s += static_cast<char>((v >> (8 * i)) & 0xff);
    }
    static std::uint32_t crc32(const std::string& d) {
        static const std::array<std::uint32_t, 256> table = [] {
            std::array<std::uint32_t, 256> t{};
            for (std::uint32_t i = 0; i < 256; ++i) {
                std::uint32_t c = i;
                for (int k = 0; k < 8; ++k) c = (c & 1u) ? 0xEDB88320u ^ (c >> 1) : c >> 1;
                t[i] = c;
            }
            return t;
        }();
        std::uint32_t c = 0xFFFFFFFFu;
        for (const unsigned char b : d) c = table[(c ^ b) & 0xffu] ^ (c >> 8);
        return c ^ 0xFFFFFFFFu;
    }
    std::vector<Member> members_;
};

}
