#include <doctest/doctest.h>

#include "m312_rig.hpp"

using namespace m312;

namespace {

struct Pops {
    std::vector<std::byte> bytes;
    std::uint64_t slots = 0, eb = 0;
    std::uint8_t parity = 255;
    std::size_t blocks = 0;
};

Pops gather_pops(const fs::path& ckdir, const std::array<std::uint32_t, 3>& shape) {
    Pops r;
    for (std::size_t b = 0;; ++b) {
        const fs::path file = ckdir / ("block_" + std::to_string(b) + ".h5");
        if (!fs::exists(file)) break;
        ++r.blocks;
        const H5 h(file);
        const std::vector<std::uint32_t> owned = h.attr<std::uint32_t>("/", "owned", H5T_NATIVE_UINT32), offset = h.attr<std::uint32_t>("/", "offset", H5T_NATIVE_UINT32);
        const std::vector<std::uint32_t> padded = h.attr<std::uint32_t>("/", "padded", H5T_NATIVE_UINT32), pad = h.attr<std::uint32_t>("/", "pad", H5T_NATIVE_UINT32);
        const std::vector<std::uint8_t> parity = h.attr<std::uint8_t>("/fields/f", "parity", H5T_NATIVE_UINT8);
        REQUIRE(owned.size() == 3);
        const hid_t d = H5Dopen2(h.file, "/fields/f", H5P_DEFAULT);
        REQUIRE(d >= 0);
        const hid_t ty = H5Dget_type(d);
        const std::uint64_t eb = H5Tget_size(ty);
        const hid_t mem = H5Tget_native_type(ty, H5T_DIR_ASCEND);
        const std::vector<hsize_t> dm = h.dims("/fields/f");
        REQUIRE(dm.size() == 4);
        REQUIRE(dm[1] == padded[2]);
        REQUIRE(dm[2] == padded[1]);
        REQUIRE(dm[3] == padded[0]);
        std::vector<std::byte> buf(static_cast<std::size_t>(dm[0] * dm[1] * dm[2] * dm[3] * eb));
        REQUIRE(H5Dread(d, mem, H5S_ALL, H5S_ALL, H5P_DEFAULT, buf.data()) >= 0);
        H5Tclose(mem);
        H5Tclose(ty);
        H5Dclose(d);
        if (b == 0) {
            r.slots = dm[0];
            r.eb = eb;
            r.parity = parity[0];
            r.bytes.assign(static_cast<std::size_t>(r.slots * shape[0] * shape[1] * shape[2] * eb), std::byte{0});
        }
        CHECK_MESSAGE(parity[0] == r.parity, "parity of block " << b);
        for (std::uint64_t s = 0; s < r.slots; ++s)
            for (std::uint32_t k = 0; k < owned[2]; ++k)
                for (std::uint32_t j = 0; j < owned[1]; ++j) {
                    const std::size_t src = static_cast<std::size_t>((((s * padded[2] + k + pad[2]) * padded[1] + j + pad[1]) * padded[0] + pad[0]) * eb);
                    const std::size_t dst = static_cast<std::size_t>((((s * shape[2] + k + offset[2]) * shape[1] + j + offset[1]) * shape[0] + offset[0]) * eb);
                    std::memcpy(&r.bytes[dst], &buf[src], static_cast<std::size_t>(owned[0] * eb));
                }
    }
    return r;
}

fs::path checkpointed(const Part& blocks, const char* wall, const fs::path& root, std::uint64_t steps) {
    ol::Options o = opts_b(kCase1, blocks, "D3Q19", kCase1Nu);
    o.wall_mode = wall;
    ol::Simulation s(o);
    (void)declare_case1_mode(s, wall);
    s.checkpoint(root, 1000000);
    s.run(steps);
    s.write_checkpoint();
    REQUIRE(ckpt_steps(root) == std::vector<std::uint64_t>{steps});
    return ckpt_dir(root, steps);
}

std::map<std::string, std::pair<std::uintmax_t, std::uint64_t>> tree_state(const fs::path& root) {
    std::map<std::string, std::pair<std::uintmax_t, std::uint64_t>> m;
    for (const auto& e : fs::recursive_directory_iterator(root)) {
        if (!e.is_regular_file()) continue;
        std::ifstream in(e.path(), std::ios::binary);
        std::uint64_t h = 1469598103934665603ull;
        char c;
        while (in.get(c)) h = (h ^ static_cast<unsigned char>(c)) * 1099511628211ull;
        m[fs::relative(e.path(), root).generic_string()] = {fs::file_size(e.path()), h};
    }
    return m;
}

}

TEST_CASE("populations of a group equal the single block's") {
    const fs::path d = out_dir("io19_populations_on_blocks");
    struct Row { Part blocks; const char* wall; };
    for (const Row& row : std::vector<Row>{{{2, 2, 1}, "one_step"}, {{2, 2, 2}, "one_step"}, {{2, 2, 1}, "implicit"}}) {
        INFO("blocks " << label(row.blocks) << " " << row.wall);
        const fs::path tag = d / (label(row.blocks) + "_" + row.wall);
        const Pops ref = gather_pops(checkpointed({1, 1, 1}, row.wall, tag / "ref", 20), kCase1);
        const Pops g = gather_pops(checkpointed(row.blocks, row.wall, tag / "group", 20), kCase1);
        REQUIRE(ref.blocks == 1);
        CHECK(g.blocks == static_cast<std::size_t>(row.blocks[0]) * row.blocks[1] * row.blocks[2]);
        REQUIRE(ref.slots > 0);
        CHECK(g.slots == ref.slots);
        CHECK(g.eb == ref.eb);
        CHECK(g.parity == ref.parity);
        const std::size_t diff = count_diff(ref.bytes, g.bytes);
        std::string where;
        if (diff > 0) {
            const std::size_t at = static_cast<std::size_t>(first_diff(ref.bytes, g.bytes)) / static_cast<std::size_t>(ref.eb);
            const std::size_t cells = static_cast<std::size_t>(kCase1[0]) * kCase1[1] * kCase1[2];
            const std::size_t cell = at % cells;
            where = "first at slot " + std::to_string(at / cells) + ", cell (" + std::to_string(cell % kCase1[0]) + ", " + std::to_string((cell / kCase1[0]) % kCase1[1]) + ", " + std::to_string(cell / (static_cast<std::size_t>(kCase1[0]) * kCase1[1])) + ")";
        }
        CHECK_MESSAGE(diff == 0, diff << " bytes of the populations differ, " << where);
    }
    const Pops a = gather_pops(checkpointed({1, 1, 1}, "one_step", d / "c20", 20), kCase1);
    const Pops b = gather_pops(checkpointed({1, 1, 1}, "one_step", d / "c19", 19), kCase1);
    CHECK(count_diff(a.bytes, b.bytes) > 0);
}

TEST_CASE("restart of a group from an edited partition entry is refused") {
    const fs::path d = out_dir("io19_restart_other_partition");
    const fs::path src = d / "src";
    {
        ol::Simulation s(opts_b(kCase1, {2, 2, 1}, "D3Q19", kCase1Nu));
        (void)declare_case1(s);
        s.checkpoint(src / "ck", 1000000);
        s.run(6);
        s.write_checkpoint();
    }
    const auto edited_copy = [&](const std::string& name, const std::string& from, const std::string& to) {
        const fs::path dst = d / name;
        fs::copy(src, dst, fs::copy_options::recursive);
        const fs::path toml = ckpt_dir(dst / "ck", 6) / "checkpoint.toml";
        std::ifstream in(toml, std::ios::binary);
        std::string text((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
        in.close();
        const std::size_t at = text.find(from);
        REQUIRE_MESSAGE(at != std::string::npos, "no '" << from << "' in " << toml.string());
        text.replace(at, from.size(), to);
        std::ofstream out(toml, std::ios::binary | std::ios::trunc);
        out << text;
        return dst / "ck";
    };
    int n_edit = 0;
    for (const char* to : {"blocks = [ 1, 2, 2 ]", "blocks = [ 2, 1, 1 ]"}) {
        const fs::path ck = edited_copy("edit_" + std::to_string(n_edit++), "blocks = [ 2, 2, 1 ]", to);
        const Thrown t = catch_error([&] { (void)ol::Simulation::restart(ck); });
        CHECK_MESSAGE(t.thrown, to << " was accepted");
        CHECK(t.kind == turbolbm::ErrorKind::InvalidArgument);
        CHECK_MESSAGE(has(t.message, "IO-19"), t.message);
        CHECK_MESSAGE(!has(t.message, "not supported yet"), "the message still says the restore is pending: " << t.message);
    }
    const fs::path same = d / "same";
    fs::copy(src, same, fs::copy_options::recursive);
    ol::Simulation r = ol::Simulation::restart(same / "ck");
    CHECK(r.time() == 6);
}

TEST_CASE("restart of a group from a copied tree") {
    const fs::path d = out_dir("io19_group_restart_from_copy");
    const fs::path A = d / "A", B = d / "B";
    const auto declare = [&](ol::Simulation& s, const fs::path& root) {
        shear_wave(s);
        s.checkpoint(root / "ckpt", 10, 2);
        s.output_fields((root / "out").string(), {"rho", "u"}, 10);
    };
    {
        ol::Simulation s(opts_b({12, 12, 1}, {2, 2, 1}, "D2Q9", 0.1));
        declare(s, A);
        s.run(20);
    }
    const auto before = tree_state(A);
    REQUIRE(before.size() > 8);
    fs::copy(A, B, fs::copy_options::recursive);

    Fields ref;
    const fs::path refroot = d / "R";
    {
        ol::Simulation r(opts_b({12, 12, 1}, {1, 1, 1}, "D2Q9", 0.1));
        declare(r, refroot);
        r.run(40);
        ref = snapshot(r);
    }
    {
        ol::Simulation r = ol::Simulation::restart(B / "ckpt");
        CHECK(r.time() == 20);
        r.run(20);
        CHECK(r.time() == 40);
        compare_fields(ref, snapshot(r), "restart of a group from a copy");
    }
    CHECK_MESSAGE(before == tree_state(A), "a file under the original tree changed or appeared by the restart from the copy");
    CHECK(ckpt_steps(A / "ckpt") == std::vector<std::uint64_t>{10, 20});
    CHECK(ckpt_steps(B / "ckpt") == std::vector<std::uint64_t>{30, 40});
    CHECK(vtkhdf_files(A / "out").size() == 2);
    CHECK(vtkhdf_files(B / "out").size() == 4);
    compare_outputs(refroot / "out", B / "out", {"rho", "u"}, "outputs of the copy");
}
