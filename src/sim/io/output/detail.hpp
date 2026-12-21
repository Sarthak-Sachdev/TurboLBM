#pragma once

#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <mutex>
#include <string>
#include <system_error>
#include <variant>
#include <vector>

#include "base/error.hpp"
#include "base/util.hpp"
#include "sim/io/output/snapshot.hpp"

namespace turbolbm::sim::out::detail {

inline std::size_t cell_count(const Snapshot& s) { return std::size_t(s.grid[0]) * s.grid[1] * s.grid[2]; }

inline double si_factor(const std::array<int, 3>& d, const std::array<double, 3>& u) {
    return std::pow(u[0], d[0]) * std::pow(u[1], d[1]) * std::pow(u[2], d[2]);
}

inline bool is_float(const FieldSnapshot& f) { return std::holds_alternative<std::vector<float>>(f.soa); }

inline void validate(const Snapshot& s, const char* who) {
    for (std::uint32_t g : s.grid)
        if (g == 0) throw Error(ErrorKind::InvalidArgument, std::string(who) + ": the grid has a zero extent");
    const std::size_t n = cell_count(s);
    for (std::size_t a = 0; a < s.fields.size(); ++a) {
        const std::string& nm = s.fields[a].name;
        bool ok = !nm.empty();
        for (char c : nm) ok = ok && ((c >= 'A' && c <= 'Z') || (c >= 'a' && c <= 'z') || (c >= '0' && c <= '9') || c == '_');
        if (!ok) throw Error(ErrorKind::InvalidArgument, "IO-15: field name '" + nm + "' is empty or has characters outside [A-Za-z0-9_]");
        for (std::size_t b = 0; b < a; ++b)
            if (s.fields[b].name == nm) throw Error(ErrorKind::InvalidArgument, "IO-15: two fields are named '" + nm + "'");
    }
    for (const auto& f : s.fields) {
        const std::size_t have = is_float(f) ? std::get<std::vector<float>>(f.soa).size() : std::get<std::vector<std::uint8_t>>(f.soa).size();
        if (f.components == 0 || have != n * f.components)
            throw Error(ErrorKind::InvalidArgument, std::string(who) + ": field '" + f.name + "' holds " + std::to_string(have) + " values, expected " +
                                                        std::to_string(n) + " cells x " + std::to_string(f.components) + " components");
    }
}

inline void check_vtkhdf_shape(const Snapshot& s) {
    if (s.grid[1] == 1 && s.grid[2] > 1)
        throw Error(ErrorKind::InvalidArgument, "IO-15: VTKHDF cannot hold a slice normal to y (Ny = 1 with Nz > 1); use the legacy VTK writer");
}

inline std::vector<float> float_values(const Snapshot& s, const FieldSnapshot& f) {
    std::vector<float> v = std::get<std::vector<float>>(f.soa);
    if (s.m_kg_s) {
        const double k = si_factor(f.si_dim, *s.m_kg_s);
        for (float& x : v) x = float(double(x) * k);
    }
    return v;
}

template <class T>
std::vector<T> interleave(const std::vector<T>& soa, std::size_t cells, std::uint32_t comps) {
    if (comps == 1) return soa;
    std::vector<T> r(soa.size());
    for (std::uint32_t c = 0; c < comps; ++c)
        for (std::size_t n = 0; n < cells; ++n) r[n * comps + c] = soa[std::size_t(c) * cells + n];
    return r;
}

using turbolbm::utf8;

inline std::filesystem::path tmp_path(const std::filesystem::path& p) {
    auto t = p;
    t += ".tmp";
    return t;
}

inline void commit(const std::filesystem::path& tmp, const std::filesystem::path& final_path) {
    std::error_code ec;
    std::filesystem::rename(tmp, final_path, ec);
    if (ec) {
        std::error_code ignore;
        std::filesystem::remove(tmp, ignore);
        throw Error(ErrorKind::Io, "IO-15: cannot rename " + utf8(tmp) + " to " + utf8(final_path) + ": " + ec.message());
    }
}

inline std::mutex& hdf5_mutex() {
    static std::mutex mu;
    return mu;
}

}
