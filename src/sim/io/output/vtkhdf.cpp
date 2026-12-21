#include "sim/io/output/vtkhdf.hpp"

#include <hdf5.h>

#include <array>
#include <cstdint>
#include <mutex>
#include <string>
#include <vector>

#include "base/error.hpp"
#include "sim/io/output/detail.hpp"

namespace turbolbm::sim::out {

namespace {

[[noreturn]] void fail(const std::string& what) { throw Error(ErrorKind::Io, "IO-15: " + what); }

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

void write_contents(const std::filesystem::path& tmp, const Snapshot& s, bool& created) {
    Handle file(H5Fcreate(detail::utf8(tmp).c_str(), H5F_ACC_TRUNC, H5P_DEFAULT, H5P_DEFAULT), H5Fclose, "create " + detail::utf8(tmp));
    created = true;
    Handle root(H5Gcreate2(file.get(), "/VTKHDF", H5P_DEFAULT, H5P_DEFAULT, H5P_DEFAULT), H5Gclose, "create group /VTKHDF");

    const std::int64_t version[2] = {2, 1};
    attr_array(root.get(), "Version", H5T_STD_I64LE, H5T_NATIVE_INT64, 2, version);

    {
        Handle t(H5Tcopy(H5T_C_S1), H5Tclose, "copy a string type");
        check(H5Tset_size(t.get(), 9), "set the string size");
        check(H5Tset_strpad(t.get(), H5T_STR_NULLPAD), "set the string padding");
        check(H5Tset_cset(t.get(), H5T_CSET_ASCII), "set the character set");
        attr_scalar(root.get(), "Type", t.get(), t.get(), "ImageData");
    }

    const std::int64_t extent[6] = {0, std::int64_t(s.grid[0]) - 1, 0, std::int64_t(s.grid[1]) - 1, 0, std::int64_t(s.grid[2]) - 1};
    attr_array(root.get(), "WholeExtent", H5T_STD_I64LE, H5T_NATIVE_INT64, 6, extent);

    const std::array<double, 3> units = s.m_kg_s ? *s.m_kg_s : std::array<double, 3>{1.0, 1.0, 1.0};
    const double origin[3] = {double(s.origin_cell[0]) * units[0], double(s.origin_cell[1]) * units[0], double(s.origin_cell[2]) * units[0]};
    const double spacing[3] = {double(s.stride) * units[0], double(s.stride) * units[0], double(s.stride) * units[0]};
    const double direction[9] = {1, 0, 0, 0, 1, 0, 0, 0, 1};
    attr_array(root.get(), "Origin", H5T_IEEE_F64LE, H5T_NATIVE_DOUBLE, 3, origin);
    attr_array(root.get(), "Spacing", H5T_IEEE_F64LE, H5T_NATIVE_DOUBLE, 3, spacing);
    attr_array(root.get(), "Direction", H5T_IEEE_F64LE, H5T_NATIVE_DOUBLE, 9, direction);

    const std::uint64_t step = s.step;
    const std::int64_t valid = s.valid_time ? std::int64_t(*s.valid_time) : std::int64_t(-1);
    const std::uint8_t si = s.m_kg_s ? 1 : 0;
    attr_scalar(root.get(), "turbolbm_step", H5T_STD_U64LE, H5T_NATIVE_UINT64, &step);
    attr_scalar(root.get(), "turbolbm_valid_time", H5T_STD_I64LE, H5T_NATIVE_INT64, &valid);
    attr_array(root.get(), "turbolbm_units", H5T_IEEE_F64LE, H5T_NATIVE_DOUBLE, 3, units.data());
    attr_scalar(root.get(), "turbolbm_si", H5T_STD_U8LE, H5T_NATIVE_UINT8, &si);

    Handle pd(H5Gcreate2(root.get(), "PointData", H5P_DEFAULT, H5P_DEFAULT, H5P_DEFAULT), H5Gclose, "create group PointData");
    const std::size_t N = detail::cell_count(s);
    for (const auto& f : s.fields) {
        std::vector<hsize_t> dims;
        if (s.grid[2] > 1) dims.push_back(s.grid[2]);
        if (s.grid[2] > 1 || s.grid[1] > 1) dims.push_back(s.grid[1]);
        dims.push_back(s.grid[0]);
        if (f.components > 1) dims.push_back(f.components);
        Handle sp(H5Screate_simple(int(dims.size()), dims.data(), nullptr), H5Sclose, "create a dataspace");
        const bool flt = detail::is_float(f);
        Handle d(H5Dcreate2(pd.get(), f.name.c_str(), flt ? H5T_IEEE_F32LE : H5T_STD_U8LE, sp.get(), H5P_DEFAULT, H5P_DEFAULT, H5P_DEFAULT), H5Dclose,
                 "create dataset " + f.name);
        if (flt) {
            const std::vector<float> buf = detail::interleave(detail::float_values(s, f), N, f.components);
            check(H5Dwrite(d.get(), H5T_NATIVE_FLOAT, H5S_ALL, H5S_ALL, H5P_DEFAULT, buf.data()), "write dataset " + f.name);
        } else {
            const std::vector<std::uint8_t> buf = detail::interleave(std::get<std::vector<std::uint8_t>>(f.soa), N, f.components);
            check(H5Dwrite(d.get(), H5T_NATIVE_UINT8, H5S_ALL, H5S_ALL, H5P_DEFAULT, buf.data()), "write dataset " + f.name);
        }
        const std::int32_t dim[3] = {f.si_dim[0], f.si_dim[1], f.si_dim[2]};
        attr_array(d.get(), "turbolbm_si_dim", H5T_STD_I32LE, H5T_NATIVE_INT32, 3, dim);
        d.close_checked("close dataset " + f.name);
    }
    pd.close_checked("close group PointData");
    root.close_checked("close group /VTKHDF");
    file.close_checked("close " + detail::utf8(tmp));
}

}

void write_vtkhdf(const std::filesystem::path& path, const Snapshot& s) {
    detail::validate(s, "IO-15");
    detail::check_vtkhdf_shape(s);
    std::lock_guard<std::mutex> hdf5_lock(detail::hdf5_mutex());
    const QuietErrors quiet;
    const auto tmp = detail::tmp_path(path);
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
    detail::commit(tmp, path);
}

}
