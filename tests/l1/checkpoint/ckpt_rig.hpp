#pragma once

#include <hdf5.h>

#include <toml++/toml.hpp>

#include <algorithm>
#include <array>
#include <bit>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <initializer_list>
#include <map>
#include <optional>
#include <set>
#include <span>
#include <sstream>
#include <string>
#include <string_view>
#include <vector>

#include <doctest/doctest.h>

#include "base/error.hpp"
#include "modules_core/m08_output.hpp"
#include "observe/force_rig.hpp"
#include "reference/pair_rig.hpp"
#include "sim/core/driver.hpp"
#include "sim/io/checkpoint/checkpoint.hpp"
#include "sim/io/checkpoint/config_toml.hpp"

namespace turbolbm_m37a {

namespace fs = std::filesystem;
namespace m13 = turbolbm_m13b;
namespace md = turbolbm::model;
namespace sm = turbolbm::sim;
namespace ck = turbolbm::sim::ckpt;

inline fs::path fresh_dir(const std::string& name) {
    const fs::path dir = turbolbm_m08::output_dir("m37a_checkpoint/" + name);
    std::error_code ec;
    fs::remove_all(dir, ec);
    fs::create_directories(dir);
    return dir;
}

inline std::vector<std::string> entries(const fs::path& dir) {
    std::vector<std::string> v;
    for (const fs::directory_entry& e : fs::directory_iterator(dir)) v.push_back(e.path().filename().string());
    std::sort(v.begin(), v.end());
    return v;
}

inline std::map<std::string, std::uint64_t> hash_tree(const fs::path& dir) {
    std::map<std::string, std::uint64_t> h;
    for (const fs::directory_entry& e : fs::recursive_directory_iterator(dir)) {
        if (!e.is_regular_file()) continue;
        std::ifstream in(e.path(), std::ios::binary);
        std::uint64_t x = 1469598103934665603ull;
        char buf[65536];
        while (in) {
            in.read(buf, sizeof buf);
            for (std::streamsize i = 0; i < in.gcount(); ++i) x = (x ^ static_cast<unsigned char>(buf[i])) * 1099511628211ull;
        }
        h[fs::relative(e.path(), dir).generic_string()] = x;
    }
    return h;
}

inline std::string ckpt_name(std::uint64_t step) {
    char b[32];
    std::snprintf(b, sizeof b, "ckpt_%012llu", static_cast<unsigned long long>(step));
    return b;
}

inline ck::Meta make_meta(const sm::BuiltModel& b, const sm::RawState& st, const std::string& front_end = "") {
    ck::Meta m;
    m.code_version = "turbolbm-test 0.0.1";
    m.step = st.step;
    m.config = b.config;
    m.shape = b.config.block.owned;
    ck::BlockPlace bp;
    bp.index = 0;
    bp.owned = b.config.block.owned;
    bp.offset = {0, 0, 0};
    bp.split = b.config.block.split;
    bp.halo = b.config.block.halo;
    m.partition = {bp};
    m.celltype_table = ck::celltype_to_toml(b.registry.celltypes);
    m.front_end_table = front_end;
    return m;
}

inline fs::path write_one(const fs::path& root, const sm::BuiltModel& b, const sm::RawState& st, std::uint32_t keep, const std::string& front_end = "") {
    return ck::write(root, make_meta(b, st, front_end), std::span<const sm::RawState>(&st, 1), b.registry.fields, keep);
}

inline std::uint64_t bits(double v) { return std::bit_cast<std::uint64_t>(v); }

inline std::size_t state_diff(const sm::RawState& a, const sm::RawState& b) {
    std::size_t d = 0;
    const auto note = [&](const std::string& what) {
        if (d++ == 0) MESSAGE("raw states differ first in " << what);
    };
    if (a.step != b.step) note("step (" + std::to_string(a.step) + " against " + std::to_string(b.step) + ")");
    if (a.parity != b.parity) note("parity");
    if (a.valid != b.valid) note("valid times");
    if (a.prepared != b.prepared) note("prepared");
    if (a.fields.size() != b.fields.size()) {
        note("field count");
    } else {
        for (std::size_t i = 0; i < a.fields.size(); ++i) {
            if (a.fields[i].first != b.fields[i].first) note("field name " + a.fields[i].first);
            else if (a.fields[i].second.size() != b.fields[i].second.size()) note("size of field " + a.fields[i].first);
            else if (!a.fields[i].second.empty() && std::memcmp(a.fields[i].second.data(), b.fields[i].second.data(), a.fields[i].second.size()) != 0) note("bytes of field " + a.fields[i].first);
        }
    }
    if (a.user_lists.size() != b.user_lists.size()) {
        note("user list count");
    } else {
        for (std::size_t i = 0; i < a.user_lists.size(); ++i)
            if (a.user_lists[i].field != b.user_lists[i].field || a.user_lists[i].cells != b.user_lists[i].cells) note("user list " + a.user_lists[i].field);
    }
    return d;
}

inline std::size_t fields_differing(const sm::RawState& a, const sm::RawState& b) {
    REQUIRE(a.fields.size() == b.fields.size());
    std::size_t d = 0;
    for (std::size_t i = 0; i < a.fields.size(); ++i)
        if (a.fields[i].second != b.fields[i].second) ++d;
    return d;
}

inline int config_diff(const md::ModelConfig& a, const md::ModelConfig& b) {
    int d = 0;
    const auto note = [&](const char* what) {
        if (d++ == 0) MESSAGE("configurations differ first in " << what);
    };
    if (a.modules != b.modules) note("modules");
    if (a.storage != b.storage) note("storage");
    if (a.streaming != b.streaming) note("streaming");
    if (a.wall != b.wall) note("wall");
    if (a.instances.size() != b.instances.size()) note("instances (count)");
    else
        for (std::size_t i = 0; i < a.instances.size(); ++i)
            if (a.instances[i].name != b.instances[i].name || a.instances[i].sets != b.instances[i].sets) note("instances");
    if (a.flavours != b.flavours) note("flavours");
    if (a.derived_outputs != b.derived_outputs) note("derived_outputs");
    if (a.block.owned != b.block.owned || a.block.split != b.block.split || a.block.halo != b.block.halo) note("block");
    if (a.shape != b.shape) note("shape");
    if (a.f16s != b.f16s) note("f16s");
    if (a.deterministic != b.deterministic) note("deterministic");
    if (a.params.size() != b.params.size()) note("params (count)");
    else {
        auto ia = a.params.begin();
        auto ib = b.params.begin();
        for (; ia != a.params.end(); ++ia, ++ib) {
            if (ia->first != ib->first) { note("params (names)"); continue; }
            if (ia->second.fold != ib->second.fold) note("params (fold)");
            if (ia->second.v.size() != ib->second.v.size()) { note("params (length)"); continue; }
            for (std::size_t i = 0; i < ia->second.v.size(); ++i)
                if (bits(ia->second.v[i]) != bits(ib->second.v[i])) note("params (bit pattern)");
        }
    }
    return d;
}

class H5File {
public:
    explicit H5File(const fs::path& p) {
        static const bool silenced = (H5Eset_auto2(H5E_DEFAULT, nullptr, nullptr), true);
        (void)silenced;
        id_ = H5Fopen(p.string().c_str(), H5F_ACC_RDONLY, H5P_DEFAULT);
        REQUIRE_MESSAGE(id_ >= 0, "H5Fopen failed for " << p.string());
    }
    ~H5File() {
        if (id_ >= 0) H5Fclose(id_);
    }
    H5File(const H5File&) = delete;
    H5File& operator=(const H5File&) = delete;
    hid_t id() const { return id_; }

private:
    hid_t id_ = -1;
};

struct H5Obj {
    hid_t id = -1;
    explicit H5Obj(hid_t file, const std::string& path, bool dataset) {
        id = dataset ? H5Dopen2(file, path.c_str(), H5P_DEFAULT) : H5Gopen2(file, path.c_str(), H5P_DEFAULT);
        REQUIRE_MESSAGE(id >= 0, "cannot open " << (dataset ? "dataset " : "group ") << path);
    }
    ~H5Obj() {
        if (id >= 0) H5Oclose(id);
    }
    H5Obj(const H5Obj&) = delete;
    H5Obj& operator=(const H5Obj&) = delete;
};

inline bool has_attr(hid_t obj, const char* name) { return H5Aexists(obj, name) > 0; }

inline void check_int_type(hid_t type, std::size_t size, bool is_signed, const std::string& what) {
    CHECK_MESSAGE(H5Tget_class(type) == H5T_INTEGER, what << ": class is not integer");
    CHECK_MESSAGE(H5Tget_size(type) == size, what << ": size " << H5Tget_size(type) << ", expected " << size);
    CHECK_MESSAGE((H5Tget_sign(type) == H5T_SGN_2) == is_signed, what << ": sign");
    if (size > 1) CHECK_MESSAGE(H5Tget_order(type) == H5T_ORDER_LE, what << ": byte order");
}

inline std::string attr_string(hid_t obj, const char* name) {
    REQUIRE_MESSAGE(has_attr(obj, name), "missing attribute " << name);
    const hid_t a = H5Aopen(obj, name, H5P_DEFAULT);
    REQUIRE(a >= 0);
    const hid_t t = H5Aget_type(a);
    REQUIRE_MESSAGE(H5Tget_class(t) == H5T_STRING, "attribute " << name << " is not a string");
    std::string out;
    if (H5Tis_variable_str(t) > 0) {
        const hid_t mt = H5Tcopy(H5T_C_S1);
        H5Tset_size(mt, H5T_VARIABLE);
        const hid_t sp = H5Aget_space(a);
        char* p = nullptr;
        REQUIRE(H5Aread(a, mt, &p) >= 0);
        if (p != nullptr) out = p;
        H5Treclaim(mt, sp, H5P_DEFAULT, &p);
        H5Sclose(sp);
        H5Tclose(mt);
    } else {
        const std::size_t n = H5Tget_size(t);
        std::vector<char> buf(n + 1, '\0');
        REQUIRE(H5Aread(a, t, buf.data()) >= 0);
        out.assign(buf.data(), std::strlen(buf.data()) < n ? std::strlen(buf.data()) : n);
    }
    H5Tclose(t);
    H5Aclose(a);
    return out;
}

template <class T>
T attr_int(hid_t obj, const char* name, hid_t mem, std::size_t size, bool is_signed) {
    REQUIRE_MESSAGE(has_attr(obj, name), "missing attribute " << name);
    const hid_t a = H5Aopen(obj, name, H5P_DEFAULT);
    const hid_t t = H5Aget_type(a);
    check_int_type(t, size, is_signed, std::string("attribute ") + name);
    const hid_t sp = H5Aget_space(a);
    CHECK_MESSAGE(H5Sget_simple_extent_npoints(sp) == 1, "attribute " << name << " is not a scalar");
    T v{};
    REQUIRE(H5Aread(a, mem, &v) >= 0);
    H5Sclose(sp);
    H5Tclose(t);
    H5Aclose(a);
    return v;
}

inline std::array<std::uint32_t, 3> attr_u32x3(hid_t obj, const char* name) {
    REQUIRE_MESSAGE(has_attr(obj, name), "missing attribute " << name);
    const hid_t a = H5Aopen(obj, name, H5P_DEFAULT);
    const hid_t t = H5Aget_type(a);
    check_int_type(t, 4, false, std::string("attribute ") + name);
    const hid_t sp = H5Aget_space(a);
    CHECK_MESSAGE(H5Sget_simple_extent_npoints(sp) == 3, "attribute " << name << " does not have 3 entries");
    std::array<std::uint32_t, 3> v{};
    REQUIRE(H5Aread(a, H5T_NATIVE_UINT32, v.data()) >= 0);
    H5Sclose(sp);
    H5Tclose(t);
    H5Aclose(a);
    return v;
}

inline const char* kind_name(md::FieldKind k) {
    switch (k) {
        case md::FieldKind::scalar: return "scalar";
        case md::FieldKind::vector: return "vector";
        case md::FieldKind::ddf: return "ddf";
        case md::FieldKind::sparse: return "sparse";
        case md::FieldKind::lagrangian: return "lagrangian";
    }
    return "?";
}

inline void check_dataset_type(hid_t type, md::Elem e, const std::string& what) {
    switch (e) {
        case md::Elem::f32:
        case md::Elem::f64:
            CHECK_MESSAGE(H5Tget_class(type) == H5T_FLOAT, what << ": class is not float");
            CHECK_MESSAGE(H5Tget_size(type) == (e == md::Elem::f32 ? 4u : 8u), what << ": size");
            CHECK_MESSAGE(H5Tget_order(type) == H5T_ORDER_LE, what << ": byte order");
            break;
        case md::Elem::f16s:
        case md::Elem::f16c:
        case md::Elem::u16: check_int_type(type, 2, false, what); break;
        case md::Elem::u8: check_int_type(type, 1, false, what); break;
        case md::Elem::u32: check_int_type(type, 4, false, what); break;
        case md::Elem::i32: check_int_type(type, 4, true, what); break;
        case md::Elem::i64: check_int_type(type, 8, true, what); break;
        case md::Elem::u64: check_int_type(type, 8, false, what); break;
    }
}

struct DatasetData {
    std::vector<hsize_t> dims;
    std::vector<std::byte> bytes;
};
inline DatasetData read_dataset(hid_t ds, hid_t* type_out) {
    DatasetData r;
    const hid_t sp = H5Dget_space(ds);
    const int rank = H5Sget_simple_extent_ndims(sp);
    r.dims.assign(static_cast<std::size_t>(rank), 0);
    H5Sget_simple_extent_dims(sp, r.dims.data(), nullptr);
    const hssize_t n = H5Sget_simple_extent_npoints(sp);
    H5Sclose(sp);
    const hid_t ft = H5Dget_type(ds);
    const hid_t nt = H5Tget_native_type(ft, H5T_DIR_ASCEND);
    r.bytes.resize(static_cast<std::size_t>(n) * H5Tget_size(nt));
    if (!r.bytes.empty()) REQUIRE(H5Dread(ds, nt, H5S_ALL, H5S_ALL, H5P_DEFAULT, r.bytes.data()) >= 0);
    H5Tclose(nt);
    *type_out = ft;
    return r;
}

inline std::string join_lines(const std::vector<std::string>& v) {
    std::string s;
    for (std::size_t i = 0; i < v.size(); ++i) s += (i ? "\n" : "") + v[i];
    return s;
}

inline void check_block_file(const fs::path& file, std::uint32_t block, const ck::BlockPlace& place, const md::BlockGeometry& geo, std::uint64_t step, const sm::RawState& st, const md::FieldRegistry& reg) {
    INFO("file " << file.string());
    const H5File f(file);
    const hid_t root = f.id();
    CHECK(attr_string(root, "format") == "turbolbm-checkpoint");
    CHECK(attr_int<std::int32_t>(root, "format_version", H5T_NATIVE_INT32, 4, true) == 1);
    CHECK(attr_int<std::uint32_t>(root, "block", H5T_NATIVE_UINT32, 4, false) == block);
    CHECK(attr_int<std::uint64_t>(root, "step", H5T_NATIVE_UINT64, 8, false) == step);
    CHECK(attr_u32x3(root, "owned") == place.owned);
    CHECK(attr_u32x3(root, "offset") == place.offset);
    CHECK(attr_u32x3(root, "padded") == geo.padded());
    CHECK(attr_u32x3(root, "pad") == geo.pad());
    std::vector<std::string> order;
    for (const auto& fl : st.fields) order.push_back(fl.first);
    CHECK(attr_string(root, "field_order") == join_lines(order));
    CHECK(attr_string(root, "prepared") == join_lines(st.prepared));

    const H5Obj fields(root, "/fields", false);
    H5G_info_t gi{};
    H5Gget_info(fields.id, &gi);
    CHECK(gi.nlinks == st.fields.size());
    const std::array<std::uint32_t, 3> pd = geo.padded();
    for (const auto& [name, bytes] : st.fields) {
        INFO("field " << name);
        const md::FieldSpec* spec = reg.find(name);
        REQUIRE(spec != nullptr);
        const H5Obj ds(root, "/fields/" + name, true);
        hid_t ft = -1;
        const DatasetData d = read_dataset(ds.id, &ft);
        check_dataset_type(ft, spec->elem, "dataset " + name);
        H5Tclose(ft);
        if (spec->kind == md::FieldKind::sparse) {
            REQUIRE(d.dims.size() == 2);
            CHECK(d.dims[0] == spec->components);
            const std::size_t per_entry = static_cast<std::size_t>(spec->components) * md::elem_bytes(spec->elem);
            REQUIRE(bytes.size() % per_entry == 0);
            CHECK(d.dims[1] == bytes.size() / per_entry);
        } else {
            REQUIRE(d.dims.size() == 4);
            CHECK(d.dims[0] == static_cast<hsize_t>(spec->copies) * spec->components);
            CHECK(d.dims[1] == pd[2]);
            CHECK(d.dims[2] == pd[1]);
            CHECK(d.dims[3] == pd[0]);
        }
        CHECK(d.bytes.size() == bytes.size());
        CHECK((d.bytes == bytes));
        const hid_t dcpl = H5Dget_create_plist(ds.id);
        CHECK(H5Pget_nfilters(dcpl) == 0);
        H5Pclose(dcpl);

        CHECK(attr_string(ds.id, "element") == elem_name(spec->elem));
        const std::string kind = attr_string(ds.id, "kind");
        CHECK_MESSAGE(kind.rfind(kind_name(spec->kind), 0) == 0, "kind attribute '" << kind << "' does not start with '" << kind_name(spec->kind) << "'");
        CHECK(attr_int<std::uint32_t>(ds.id, "components", H5T_NATIVE_UINT32, 4, false) == spec->components);
        CHECK(attr_int<std::uint32_t>(ds.id, "copies", H5T_NATIVE_UINT32, 4, false) == spec->copies);
        if (spec->kind == md::FieldKind::ddf) {
            const auto p = std::find_if(st.parity.begin(), st.parity.end(), [&](const auto& x) { return x.first == name; });
            REQUIRE(p != st.parity.end());
            CHECK(attr_int<std::uint8_t>(ds.id, "parity", H5T_NATIVE_UINT8, 1, false) == p->second);
        } else {
            CHECK_FALSE(has_attr(ds.id, "parity"));
        }
        if (spec->persistence == md::Persistence::derived) {
            const auto v = std::find_if(st.valid.begin(), st.valid.end(), [&](const auto& x) { return x.first == name; });
            REQUIRE(v != st.valid.end());
            const std::int64_t want = v->second ? static_cast<std::int64_t>(*v->second) : -1;
            CHECK(attr_int<std::int64_t>(ds.id, "valid_time", H5T_NATIVE_INT64, 8, true) == want);
        } else {
            CHECK_FALSE(has_attr(ds.id, "valid_time"));
        }
    }

    const H5Obj lists(root, "/user_lists", false);
    H5G_info_t li{};
    H5Gget_info(lists.id, &li);
    CHECK(li.nlinks == st.user_lists.size());
    for (const sm::UserListState& u : st.user_lists) {
        INFO("user list " << u.field);
        const H5Obj ds(root, "/user_lists/" + u.field, true);
        hid_t ft = -1;
        const DatasetData d = read_dataset(ds.id, &ft);
        check_int_type(ft, 8, false, "user list " + u.field);
        H5Tclose(ft);
        REQUIRE(d.bytes.size() == u.cells.size() * sizeof(std::uint64_t));
        CHECK((u.cells.empty() || std::memcmp(d.bytes.data(), u.cells.data(), d.bytes.size()) == 0));
    }
}

inline void check_manifest(const fs::path& file, const ck::Meta& meta, const md::CelltypeLayout& layout, const std::string& front_end) {
    INFO("file " << file.string());
    toml::table t;
    REQUIRE_NOTHROW(t = toml::parse_file(file.string()));
    REQUIRE(t["checkpoint"].is_table());
    CHECK(t["checkpoint"]["format"].value<std::string>() == "turbolbm-checkpoint");
    CHECK(t["checkpoint"]["format_version"].value<std::int64_t>() == 1);
    CHECK(t["checkpoint"]["code_version"].value<std::string>() == meta.code_version);
    CHECK(t["checkpoint"]["step"].value<std::int64_t>() == static_cast<std::int64_t>(meta.step));
    CHECK(t["checkpoint"]["blocks"].value<std::int64_t>() == 1);
    REQUIRE(t["checkpoint"]["files"].is_array());
    const toml::array& files = *t["checkpoint"]["files"].as_array();
    REQUIRE(files.size() == 1);
    CHECK(files[0].value<std::string>() == "block_0.h5");

    REQUIRE(t["model"].is_table());
    std::ostringstream model;
    model << *t["model"].as_table();
    md::ModelConfig back;
    REQUIRE_NOTHROW(back = ck::from_toml(model.str()));
    md::ModelConfig want = meta.config;
    back.block = want.block;
    CHECK(config_diff(want, back) == 0);

    REQUIRE(t["grid"].is_table());
    REQUIRE(t["grid"]["shape"].is_array());
    const toml::array& shape = *t["grid"]["shape"].as_array();
    REQUIRE(shape.size() == 3);
    for (std::size_t a = 0; a < 3; ++a) CHECK(shape[a].value<std::int64_t>() == static_cast<std::int64_t>(meta.shape[a]));

    REQUIRE(t["block"].is_array_of_tables());
    const toml::array& blocks = *t["block"].as_array();
    REQUIRE(blocks.size() == meta.partition.size());
    for (std::size_t b = 0; b < blocks.size(); ++b) {
        const toml::table& bt = *blocks[b].as_table();
        const ck::BlockPlace& p = meta.partition[b];
        CHECK(bt["index"].value<std::int64_t>() == static_cast<std::int64_t>(p.index));
        CHECK(bt["halo"].value<std::int64_t>() == static_cast<std::int64_t>(p.halo));
        REQUIRE(bt["owned"].is_array());
        REQUIRE(bt["offset"].is_array());
        REQUIRE(bt["split"].is_array());
        for (std::size_t a = 0; a < 3; ++a) {
            CHECK(bt["owned"][a].value<std::int64_t>() == static_cast<std::int64_t>(p.owned[a]));
            CHECK(bt["offset"][a].value<std::int64_t>() == static_cast<std::int64_t>(p.offset[a]));
            CHECK(bt["split"][a].value<bool>() == p.split[a]);
        }
    }

    REQUIRE(t["celltype"].is_table());
    REQUIRE(t["celltype"]["group"].is_array_of_tables());
    const toml::array& groups = *t["celltype"]["group"].as_array();
    REQUIRE(groups.size() == layout.groups().size());
    for (std::size_t g = 0; g < groups.size(); ++g) {
        const toml::table& gt = *groups[g].as_table();
        const md::BitGroup& bg = layout.groups()[g];
        INFO("group " << bg.name);
        CHECK(gt["name"].value<std::string>() == bg.name);
        CHECK(gt["offset"].value<std::int64_t>() == static_cast<std::int64_t>(bg.offset));
        CHECK(gt["width"].value<std::int64_t>() == static_cast<std::int64_t>(bg.width));
        REQUIRE(gt["values"].is_array());
        const toml::array& vals = *gt["values"].as_array();
        REQUIRE(vals.size() == bg.values.size());
        for (std::size_t i = 0; i < vals.size(); ++i) CHECK(vals[i].value<std::string>() == bg.values[i]);
    }

    REQUIRE(t["front_end"].is_table());
    CHECK((*t["front_end"].as_table() == toml::parse(front_end)));
}

inline std::string u8(const fs::path& p) {
    const auto s = p.u8string();
    return std::string(s.begin(), s.end());
}

inline fs::path write_hooked(const fs::path& root, const sm::BuiltModel& b, const sm::RawState& st, std::uint32_t keep, const ck::WriteHook& hook, const std::string& front_end = "") {
    return ck::write(root, make_meta(b, st, front_end), std::span<const sm::RawState>(&st, 1), b.registry.fields, keep, hook);
}

inline sm::RawState with_step(sm::RawState st, std::uint64_t step) {
    st.step = step;
    return st;
}

inline ck::WriteHook throw_at(std::string stage) {
    return [stage](std::string_view s) {
        if (s == stage) throw turbolbm::Error(turbolbm::ErrorKind::Io, "test hook: stop at " + stage);
    };
}

inline std::set<fs::path> entry_paths(const fs::path& dir) {
    std::set<fs::path> v;
    for (const fs::directory_entry& e : fs::directory_iterator(dir)) v.insert(e.path().filename());
    return v;
}
inline std::set<fs::path> as_paths(std::initializer_list<std::string> names) {
    std::set<fs::path> v;
    for (const std::string& n : names) v.insert(fs::path(n));
    return v;
}

inline bool has_tmp(const std::vector<std::string>& names) {
    return std::any_of(names.begin(), names.end(), [](const std::string& n) { return n.rfind(".tmp", 0) == 0; });
}

class H5Rw {
public:
    explicit H5Rw(const fs::path& p) {
        static const bool silenced = (H5Eset_auto2(H5E_DEFAULT, nullptr, nullptr), true);
        (void)silenced;
        id_ = H5Fopen(u8(p).c_str(), H5F_ACC_RDWR, H5P_DEFAULT);
        REQUIRE_MESSAGE(id_ >= 0, "H5Fopen(RDWR) failed for " << p.string());
    }
    ~H5Rw() {
        if (id_ >= 0) H5Fclose(id_);
    }
    H5Rw(const H5Rw&) = delete;
    H5Rw& operator=(const H5Rw&) = delete;
    hid_t id() const { return id_; }

private:
    hid_t id_ = -1;
};

inline void replace_string_attr(hid_t obj, const char* name, const std::string& v) {
    REQUIRE(H5Adelete(obj, name) >= 0);
    const hid_t t = H5Tcopy(H5T_C_S1);
    H5Tset_size(t, v.size() + 1);
    H5Tset_strpad(t, H5T_STR_NULLTERM);
    const hid_t sp = H5Screate(H5S_SCALAR);
    const hid_t a = H5Acreate2(obj, name, t, sp, H5P_DEFAULT, H5P_DEFAULT);
    REQUIRE(a >= 0);
    REQUIRE(H5Awrite(a, t, v.c_str()) >= 0);
    H5Aclose(a);
    H5Sclose(sp);
    H5Tclose(t);
}

inline void replace_u32_attr(hid_t obj, const char* name, std::uint32_t v) {
    REQUIRE(H5Adelete(obj, name) >= 0);
    const hid_t sp = H5Screate(H5S_SCALAR);
    const hid_t a = H5Acreate2(obj, name, H5T_STD_U32LE, sp, H5P_DEFAULT, H5P_DEFAULT);
    REQUIRE(a >= 0);
    REQUIRE(H5Awrite(a, H5T_NATIVE_UINT32, &v) >= 0);
    H5Aclose(a);
    H5Sclose(sp);
}

inline void reshape_dataset(const fs::path& file, const std::string& name, const std::vector<hsize_t>& dims) {
    H5Rw f(file);
    const std::string path = "/fields/" + name;
    const hid_t ds = H5Dopen2(f.id(), path.c_str(), H5P_DEFAULT);
    REQUIRE(ds >= 0);
    const hid_t sp = H5Dget_space(ds);
    const hssize_t n = H5Sget_simple_extent_npoints(sp);
    H5Sclose(sp);
    hsize_t want = 1;
    for (const hsize_t d : dims) want *= d;
    REQUIRE(want == static_cast<hsize_t>(n));
    const hid_t type = H5Dget_type(ds);
    std::vector<std::byte> bytes(static_cast<std::size_t>(n) * H5Tget_size(type));
    REQUIRE(H5Dread(ds, type, H5S_ALL, H5S_ALL, H5P_DEFAULT, bytes.data()) >= 0);
    struct Attr {
        std::string name;
        hid_t type, space;
        std::vector<std::byte> data;
    };
    std::vector<Attr> attrs;
    H5O_info2_t info{};
    REQUIRE(H5Oget_info3(ds, &info, H5O_INFO_NUM_ATTRS) >= 0);
    for (hsize_t i = 0; i < info.num_attrs; ++i) {
        const hid_t a = H5Aopen_by_idx(ds, ".", H5_INDEX_NAME, H5_ITER_INC, i, H5P_DEFAULT, H5P_DEFAULT);
        char nm[128] = {};
        H5Aget_name(a, sizeof nm, nm);
        Attr at;
        at.name = nm;
        at.type = H5Aget_type(a);
        at.space = H5Aget_space(a);
        at.data.resize(static_cast<std::size_t>(H5Sget_simple_extent_npoints(at.space)) * H5Tget_size(at.type));
        REQUIRE(H5Aread(a, at.type, at.data.data()) >= 0);
        H5Aclose(a);
        attrs.push_back(std::move(at));
    }
    H5Dclose(ds);
    REQUIRE(H5Ldelete(f.id(), path.c_str(), H5P_DEFAULT) >= 0);
    const hid_t nsp = H5Screate_simple(static_cast<int>(dims.size()), dims.data(), nullptr);
    const hid_t nds = H5Dcreate2(f.id(), path.c_str(), type, nsp, H5P_DEFAULT, H5P_DEFAULT, H5P_DEFAULT);
    REQUIRE(nds >= 0);
    REQUIRE(H5Dwrite(nds, type, H5S_ALL, H5S_ALL, H5P_DEFAULT, bytes.data()) >= 0);
    for (Attr& at : attrs) {
        const hid_t a = H5Acreate2(nds, at.name.c_str(), at.type, at.space, H5P_DEFAULT, H5P_DEFAULT);
        REQUIRE(a >= 0);
        REQUIRE(H5Awrite(a, at.type, at.data.data()) >= 0);
        H5Aclose(a);
        H5Tclose(at.type);
        H5Sclose(at.space);
    }
    H5Dclose(nds);
    H5Sclose(nsp);
    H5Tclose(type);
}

template <class F>
void edit_dataset(const fs::path& file, const std::string& name, F&& edit) {
    H5Rw f(file);
    const std::string path = "/fields/" + name;
    const hid_t ds = H5Dopen2(f.id(), path.c_str(), H5P_DEFAULT);
    REQUIRE(ds >= 0);
    edit(ds);
    H5Dclose(ds);
}

}
