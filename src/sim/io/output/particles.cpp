#include "sim/io/output/particles.hpp"

#include <hdf5.h>

#include <cstdio>
#include <fstream>
#include <iterator>
#include <system_error>
#include <utility>

#include "base/error.hpp"
#include "sim/io/output/detail.hpp"

namespace turbolbm::sim::out {

namespace {

[[noreturn]] void fail(const std::string& what) { throw Error(ErrorKind::Io, "IO-26: " + what); }

class Handle {
public:
    Handle(hid_t id, herr_t (*close)(hid_t), const std::string& what) : id_(id), close_(close) {
        if (id_ < 0) fail("HDF5 failed to " + what);
    }
    Handle(const Handle&) = delete;
    Handle& operator=(const Handle&) = delete;
    ~Handle() {
        if (id_ >= 0) close_(id_);
    }
    hid_t get() const { return id_; }
    void close_checked(const std::string& what) {
        const hid_t id = id_;
        id_ = -1;
        if (close_(id) < 0) fail("HDF5 failed to " + what);
    }

private:
    hid_t id_;
    herr_t (*close_)(hid_t);
};

class QuietErrors {
public:
    QuietErrors() {
        H5Eget_auto2(H5E_DEFAULT, &func_, &data_);
        H5Eset_auto2(H5E_DEFAULT, nullptr, nullptr);
    }
    QuietErrors(const QuietErrors&) = delete;
    QuietErrors& operator=(const QuietErrors&) = delete;
    ~QuietErrors() { H5Eset_auto2(H5E_DEFAULT, func_, data_); }

private:
    H5E_auto2_t func_ = nullptr;
    void* data_ = nullptr;
};

void check(herr_t r, const std::string& what) {
    if (r < 0) fail("HDF5 failed to " + what);
}

void attr_array(hid_t obj, const char* name, hid_t file_type, hid_t mem_type, hsize_t n, const void* data) {
    const hsize_t dims[1] = {n};
    Handle sp(H5Screate_simple(1, dims, nullptr), H5Sclose, "create a dataspace");
    Handle a(H5Acreate2(obj, name, file_type, sp.get(), H5P_DEFAULT, H5P_DEFAULT), H5Aclose, std::string("create attribute ") + name);
    check(H5Awrite(a.get(), mem_type, data), std::string("write attribute ") + name);
}

void attr_scalar(hid_t obj, const char* name, hid_t file_type, hid_t mem_type, const void* data) {
    Handle sp(H5Screate(H5S_SCALAR), H5Sclose, "create a dataspace");
    Handle a(H5Acreate2(obj, name, file_type, sp.get(), H5P_DEFAULT, H5P_DEFAULT), H5Aclose, std::string("create attribute ") + name);
    check(H5Awrite(a.get(), mem_type, data), std::string("write attribute ") + name);
}

void dataset(hid_t parent, const char* name, hid_t file_type, hid_t mem_type, hsize_t rows, hsize_t cols, const void* data) {
    hsize_t dims[2] = {rows, cols};
    Handle sp(H5Screate_simple(cols == 0 ? 1 : 2, dims, nullptr), H5Sclose, "create a dataspace");
    Handle d(H5Dcreate2(parent, name, file_type, sp.get(), H5P_DEFAULT, H5P_DEFAULT, H5P_DEFAULT), H5Dclose, std::string("create dataset ") + name);
    if (rows * (cols == 0 ? 1 : cols) > 0) check(H5Dwrite(d.get(), mem_type, H5S_ALL, H5S_ALL, H5P_DEFAULT, data), std::string("write dataset ") + name);
    d.close_checked(std::string("close dataset ") + name);
}

void cell_group(hid_t root, const char* name, const std::vector<std::int64_t>& offsets, const std::vector<std::int64_t>& connectivity) {
    Handle g(H5Gcreate2(root, name, H5P_DEFAULT, H5P_DEFAULT, H5P_DEFAULT), H5Gclose, std::string("create group ") + name);
    const std::int64_t ncells = static_cast<std::int64_t>(offsets.size()) - 1, nids = static_cast<std::int64_t>(connectivity.size());
    dataset(g.get(), "NumberOfCells", H5T_STD_I64LE, H5T_NATIVE_INT64, 1, 0, &ncells);
    dataset(g.get(), "NumberOfConnectivityIds", H5T_STD_I64LE, H5T_NATIVE_INT64, 1, 0, &nids);
    dataset(g.get(), "Offsets", H5T_STD_I64LE, H5T_NATIVE_INT64, offsets.size(), 0, offsets.data());
    dataset(g.get(), "Connectivity", H5T_STD_I64LE, H5T_NATIVE_INT64, connectivity.size(), 0, connectivity.data());
    g.close_checked(std::string("close group ") + name);
}

void write_contents(const std::filesystem::path& tmp, const ParticleSnapshot& s, bool& created) {
    Handle file(H5Fcreate(out::detail::utf8(tmp).c_str(), H5F_ACC_TRUNC, H5P_DEFAULT, H5P_DEFAULT), H5Fclose, "create " + out::detail::utf8(tmp));
    created = true;
    Handle root(H5Gcreate2(file.get(), "/VTKHDF", H5P_DEFAULT, H5P_DEFAULT, H5P_DEFAULT), H5Gclose, "create group /VTKHDF");
    const std::int64_t version[2] = {2, 0};
    attr_array(root.get(), "Version", H5T_STD_I64LE, H5T_NATIVE_INT64, 2, version);
    {
        Handle t(H5Tcopy(H5T_C_S1), H5Tclose, "copy a string type");
        check(H5Tset_size(t.get(), 8), "set the string size");
        check(H5Tset_strpad(t.get(), H5T_STR_NULLPAD), "set the string padding");
        check(H5Tset_cset(t.get(), H5T_CSET_ASCII), "set the character set");
        attr_scalar(root.get(), "Type", t.get(), t.get(), "PolyData");
    }
    const std::uint64_t step = s.step;
    attr_scalar(root.get(), "turbolbm_step", H5T_STD_U64LE, H5T_NATIVE_UINT64, &step);
    const std::int64_t n = static_cast<std::int64_t>(s.points.size());
    dataset(root.get(), "NumberOfPoints", H5T_STD_I64LE, H5T_NATIVE_INT64, 1, 0, &n);
    {
        std::vector<float> flat;
        flat.reserve(s.points.size() * 3);
        for (const auto& p : s.points) flat.insert(flat.end(), p.begin(), p.end());
        dataset(root.get(), "Points", H5T_IEEE_F32LE, H5T_NATIVE_FLOAT, s.points.size(), 3, flat.data());
    }
    std::vector<std::int64_t> vo(s.points.size() + 1), vc(s.points.size());
    for (std::size_t i = 0; i <= s.points.size(); ++i) vo[i] = static_cast<std::int64_t>(i);
    for (std::size_t i = 0; i < s.points.size(); ++i) vc[i] = static_cast<std::int64_t>(i);
    cell_group(root.get(), "Vertices", vo, vc);
    for (const char* empty : {"Lines", "Polygons", "Strips"}) cell_group(root.get(), empty, {0}, {});
    Handle pd(H5Gcreate2(root.get(), "PointData", H5P_DEFAULT, H5P_DEFAULT, H5P_DEFAULT), H5Gclose, "create group PointData");
    for (const ParticleAttribute& a : s.attributes) {
        const hsize_t cols = a.components > 1 ? a.components : 0;
        if (const auto* f = std::get_if<std::vector<float>>(&a.values)) dataset(pd.get(), a.name.c_str(), H5T_IEEE_F32LE, H5T_NATIVE_FLOAT, s.points.size(), cols, f->data());
        else if (const auto* i = std::get_if<std::vector<std::int64_t>>(&a.values)) dataset(pd.get(), a.name.c_str(), H5T_STD_I64LE, H5T_NATIVE_INT64, s.points.size(), cols, i->data());
        else dataset(pd.get(), a.name.c_str(), H5T_STD_U8LE, H5T_NATIVE_UINT8, s.points.size(), cols, std::get<std::vector<std::uint8_t>>(a.values).data());
    }
    pd.close_checked("close group PointData");
    root.close_checked("close group /VTKHDF");
    file.close_checked("close " + out::detail::utf8(tmp));
}

void write_vtkhdf_points(const std::filesystem::path& path, const ParticleSnapshot& s) {
    std::lock_guard<std::mutex> hdf5_lock(out::detail::hdf5_mutex());
    const QuietErrors quiet;
    const auto tmp = out::detail::tmp_path(path);
    bool created = false;
    try {
        write_contents(tmp, s, created);
    } catch (...) {
        if (created) {
            std::error_code ec;
            std::filesystem::remove(tmp, ec);
        }
        throw;
    }
    out::detail::commit(tmp, path);
}

void write_legacy_points(const std::filesystem::path& path, const ParticleSnapshot& s) {
    const auto tmp = out::detail::tmp_path(path);
    {
        std::ofstream os(tmp, std::ios::binary | std::ios::trunc);
        if (!os) fail("cannot create " + out::detail::utf8(tmp));
        char buf[96];
        os << "# vtk DataFile Version 3.0\nturbolbm particles step " << s.step << "\nASCII\nDATASET POLYDATA\nPOINTS " << s.points.size() << " float\n";
        for (const auto& p : s.points) {
            std::snprintf(buf, sizeof buf, "%.9g %.9g %.9g\n", static_cast<double>(p[0]), static_cast<double>(p[1]), static_cast<double>(p[2]));
            os << buf;
        }
        os << "VERTICES " << s.points.size() << ' ' << 2 * s.points.size() << '\n';
        for (std::size_t i = 0; i < s.points.size(); ++i) os << "1 " << i << '\n';
        if (!s.attributes.empty()) os << "POINT_DATA " << s.points.size() << '\n';
        for (const ParticleAttribute& a : s.attributes) {
            const bool flt = std::holds_alternative<std::vector<float>>(a.values);
            const char* type = flt ? "float" : std::holds_alternative<std::vector<std::int64_t>>(a.values) ? "long" : "unsigned_char";
            os << "FIELD FieldData 1\n" << a.name << ' ' << a.components << ' ' << s.points.size() << ' ' << type << '\n';
            const std::size_t total = s.points.size() * a.components;
            for (std::size_t k = 0; k < total; ++k) {
                if (const auto* f = std::get_if<std::vector<float>>(&a.values)) {
                    std::snprintf(buf, sizeof buf, "%.9g", static_cast<double>((*f)[k]));
                    os << buf;
                } else if (const auto* i = std::get_if<std::vector<std::int64_t>>(&a.values)) os << (*i)[k];
                else os << static_cast<unsigned>(std::get<std::vector<std::uint8_t>>(a.values)[k]);
                os << ((k + 1) % a.components == 0 ? '\n' : ' ');
            }
        }
        os.close();
        if (!os) {
            std::error_code ec;
            std::filesystem::remove(tmp, ec);
            fail("cannot write " + out::detail::utf8(tmp));
        }
    }
    out::detail::commit(tmp, path);
}

struct Entry {
    std::string name;
    std::uint64_t step;
};

std::string series_text(const std::vector<Entry>& entries) {
    std::string t = "{\n  \"file-series-version\": \"1.0\",\n  \"files\": [\n";
    for (std::size_t i = 0; i < entries.size(); ++i) {
        t += "    {\"name\": \"" + entries[i].name + "\", \"time\": " + std::to_string(entries[i].step) + "}";
        t += (i + 1 < entries.size()) ? ",\n" : "\n";
    }
    t += "  ]\n}\n";
    return t;
}

void write_series_impl(const std::filesystem::path& final_path, const std::vector<Entry>& entries) {
    const auto tmp = out::detail::tmp_path(final_path);
    {
        std::ofstream os(tmp, std::ios::binary | std::ios::trunc);
        if (!os) fail("cannot create " + out::detail::utf8(tmp));
        const std::string text = series_text(entries);
        os.write(text.data(), static_cast<std::streamsize>(text.size()));
        os.close();
        if (!os) {
            std::error_code ec;
            std::filesystem::remove(tmp, ec);
            fail("cannot write " + out::detail::utf8(tmp));
        }
    }
    out::detail::commit(tmp, final_path);
}

std::uint64_t step_of(const std::string& name) {
    const auto us = name.rfind('_');
    const auto dot = name.rfind('.');
    if (us == std::string::npos || dot == std::string::npos || dot <= us + 1) return 0;
    std::uint64_t v = 0;
    for (std::size_t i = us + 1; i < dot; ++i) {
        if (name[i] < '0' || name[i] > '9') return 0;
        v = v * 10 + std::uint64_t(name[i] - '0');
    }
    return v;
}

std::vector<Entry> read_entries(const std::filesystem::path& p) {
    std::vector<Entry> r;
    std::ifstream is(p, std::ios::binary);
    if (!is) return r;
    const std::string text((std::istreambuf_iterator<char>(is)), std::istreambuf_iterator<char>());
    std::size_t pos = 0;
    while ((pos = text.find("\"name\": \"", pos)) != std::string::npos) {
        pos += 9;
        const std::size_t end = text.find('"', pos);
        if (end == std::string::npos) break;
        const std::string name = text.substr(pos, end - pos);
        r.push_back({name, step_of(name)});
        pos = end;
    }
    return r;
}

}

struct ParticleOutput::State {
    std::filesystem::path dir;
    std::string name;
    bool vtkhdf, legacy;
    std::vector<Entry> entries;
};

ParticleOutput::ParticleOutput(std::filesystem::path dir, std::string name, bool vtkhdf, bool legacy) : state_(std::make_unique<State>()) {
    state_->dir = std::move(dir);
    state_->name = std::move(name);
    state_->vtkhdf = vtkhdf;
    state_->legacy = legacy;
    std::error_code ec;
    std::filesystem::create_directories(state_->dir, ec);
    if (ec) throw Error(ErrorKind::Io, "IO-26: cannot create directory " + out::detail::utf8(state_->dir) + ": " + ec.message());
    state_->entries = read_entries(state_->dir / (state_->name + ".vtkhdf.series"));
}

ParticleOutput::~ParticleOutput() = default;
ParticleOutput::ParticleOutput(ParticleOutput&&) noexcept = default;
ParticleOutput& ParticleOutput::operator=(ParticleOutput&&) noexcept = default;

void ParticleOutput::drop_after(std::uint64_t step) {
    State& st = *state_;
    std::vector<Entry> kept;
    for (const Entry& e : st.entries)
        if (e.step <= step) kept.push_back(e);
    if (kept.size() == st.entries.size()) return;
    if (st.vtkhdf) write_series_impl(st.dir / (st.name + ".vtkhdf.series"), kept);
    st.entries = std::move(kept);
}

void ParticleOutput::write_series() {
    if (state_->vtkhdf) write_series_impl(state_->dir / (state_->name + ".vtkhdf.series"), state_->entries);
}

void ParticleOutput::write(const ParticleSnapshot& s) {
    State& st = *state_;
    for (const ParticleAttribute& a : s.attributes) {
        bool ok = !a.name.empty();
        for (const char c : a.name) ok = ok && ((c >= 'A' && c <= 'Z') || (c >= 'a' && c <= 'z') || (c >= '0' && c <= '9') || c == '_');
        if (!ok) throw Error(ErrorKind::InvalidArgument, "IO-26: attribute name '" + a.name + "' is empty or has characters outside [A-Za-z0-9_]");
    }
    char suffix[32];
    std::snprintf(suffix, sizeof suffix, "_%010llu", static_cast<unsigned long long>(s.step));
    const std::string stem = st.name + suffix;
    if (st.vtkhdf) {
        write_vtkhdf_points(st.dir / (stem + ".vtkhdf"), s);
        bool replaced = false;
        for (Entry& e : st.entries) replaced = replaced || e.name == stem + ".vtkhdf";
        if (!replaced) {
            auto at = st.entries.end();
            while (at != st.entries.begin() && (at - 1)->step > s.step) --at;
            st.entries.insert(at, Entry{stem + ".vtkhdf", s.step});
        }
    }
    if (st.legacy) write_legacy_points(st.dir / (stem + ".vtk"), s);
}

}
