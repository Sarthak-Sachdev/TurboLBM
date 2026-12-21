#include "sim/io/output/vtk_legacy.hpp"

#include <bit>
#include <cstdint>
#include <cstdio>
#include <fstream>
#include <string>
#include <vector>

#include "base/error.hpp"
#include "sim/io/output/detail.hpp"

namespace turbolbm::sim::out {

namespace {

std::string num(double v) {
    char buf[40];
    std::snprintf(buf, sizeof buf, "%.17g", v);
    return buf;
}

void put_be(std::string& dst, const std::vector<float>& v) {
    dst.reserve(dst.size() + v.size() * 4);
    for (float x : v) {
        const std::uint32_t b = std::bit_cast<std::uint32_t>(x);
        for (int s = 24; s >= 0; s -= 8) dst.push_back(char((b >> s) & 0xFFu));
    }
}

}

void write_vtk_legacy(const std::filesystem::path& path, const Snapshot& s) {
    detail::validate(s, "IO-15");
    const std::size_t N = detail::cell_count(s);
    const double m = s.m_kg_s ? (*s.m_kg_s)[0] : 1.0;

    std::string out;
    out += "# vtk DataFile Version 3.0\nturbolbm step " + std::to_string(s.step) + "\nBINARY\nDATASET STRUCTURED_POINTS\n";
    out += "DIMENSIONS " + std::to_string(s.grid[0]) + " " + std::to_string(s.grid[1]) + " " + std::to_string(s.grid[2]) + "\n";
    out += "ORIGIN " + num(double(s.origin_cell[0]) * m) + " " + num(double(s.origin_cell[1]) * m) + " " + num(double(s.origin_cell[2]) * m) + "\n";
    out += "SPACING " + num(double(s.stride) * m) + " " + num(double(s.stride) * m) + " " + num(double(s.stride) * m) + "\n";
    out += "POINT_DATA " + std::to_string(N) + "\n";
    for (const auto& f : s.fields) {
        if (detail::is_float(f)) {
            const std::vector<float> v = detail::float_values(s, f);
            if (f.components == 2 || f.components == 3) {
                out += "VECTORS " + f.name + " float\n";
                std::vector<float> w(N * 3, 0.0f);
                for (std::uint32_t c = 0; c < f.components; ++c)
                    for (std::size_t n = 0; n < N; ++n) w[n * 3 + c] = v[std::size_t(c) * N + n];
                put_be(out, w);
            } else {
                out += "SCALARS " + f.name + " float " + std::to_string(f.components) + "\nLOOKUP_TABLE default\n";
                put_be(out, detail::interleave(v, N, f.components));
            }
        } else {
            out += "SCALARS " + f.name + " unsigned_char " + std::to_string(f.components) + "\nLOOKUP_TABLE default\n";
            const auto w = detail::interleave(std::get<std::vector<std::uint8_t>>(f.soa), N, f.components);
            out.append(reinterpret_cast<const char*>(w.data()), w.size());
        }
        out += "\n";
    }

    const auto tmp = detail::tmp_path(path);
    {
        std::ofstream os(tmp, std::ios::binary | std::ios::trunc);
        if (!os) throw Error(ErrorKind::Io, "IO-15: cannot create " + detail::utf8(tmp));
        os.write(out.data(), std::streamsize(out.size()));
        os.close();
        if (!os) {
            std::error_code ec;
            std::filesystem::remove(tmp, ec);
            throw Error(ErrorKind::Io, "IO-15: cannot write " + detail::utf8(tmp));
        }
    }
    detail::commit(tmp, path);
}

}
