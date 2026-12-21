#include <doctest/doctest.h>

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <string>
#include <vector>

#include "fields_rig.hpp"

using namespace turbolbm_m32;

namespace {

bool throws_invalid(auto&& fn, const std::string& must_contain, const std::string& must_not_contain = "") {
    try {
        fn();
    } catch (const turbolbm::Error& e) {
        const std::string what = e.what();
        return e.kind() == turbolbm::ErrorKind::InvalidArgument && turbolbm_m12b::contains(what, must_contain) &&
               (must_not_contain.empty() || !turbolbm_m12b::contains(what, must_not_contain));
    }
    return false;
}

void set_lid(std::vector<std::byte>& u, float v) {
    for (std::uint32_t k = 0; k < kBox[2]; ++k)
        for (std::uint32_t i = 0; i < kBox[0]; ++i) set_float(u, cell(i, 9, k), v);
}

std::vector<float> incoming_after(Rig& r) { return r.drv.incoming("f"); }

}

TEST_CASE("host round trip: upload before setup, then host; u at the present time in [c][k][j][i] order") {
    Rig r;
    sm::FieldAccess fa(r.drv, r.built);

    std::vector<std::string> expected;
    for (const md::FieldSpec& f : r.built.registry.fields.fields())
        if (f.name == "celltype" || f.kind == md::FieldKind::scalar || f.kind == md::FieldKind::vector) expected.push_back(f.name);
    const std::vector<std::string> names = fa.names();
    CHECK(names == expected);
    for (const char* n : {"celltype", "rho", "u", "force_static"}) CHECK(std::find(names.begin(), names.end(), n) != names.end());
    CHECK(std::find(names.begin(), names.end(), "f") == names.end());

    const std::vector<float> force = random_force();
    sm::HostArray base = fa.host("force_static");
    CHECK(base.field == "force_static");
    CHECK(base.elem == md::Elem::f32);
    CHECK((base.shape == std::array<std::uint32_t, 3>{12, 10, 8}));
    CHECK(base.components == 3);
    CHECK(base.bytes.size() == 3 * kCells * sizeof(float));
    CHECK(!base.valid_time.has_value());
    sm::HostArray edited = base;
    edited.bytes = turbolbm_m09b::bytes_of(force);
    CHECK(fa.edit_kind("force_static", false) == sm::EditKind::whole);
    fa.upload("force_static", base, edited, false);
    const sm::HostArray back = fa.host("force_static");
    CHECK(back.bytes == edited.bytes);

    CHECK(throws_invalid([&] { (void)fa.host("f"); }, "ARCH-25"));

    r.drv.setup();
    r.drv.run(20, "lean");
    const sm::HostArray u = fa.host("u");
    const std::vector<std::byte> raw = r.drv.read("u");
    CHECK(u.valid_time.has_value());
    CHECK(u.valid_time.value_or(0) == 20);
    CHECK(u.step == 20);
    CHECK(u.components == 3);
    CHECK((u.shape == std::array<std::uint32_t, 3>{12, 10, 8}));
    REQUIRE(u.bytes.size() == 3 * kCells * sizeof(float));
    const md::BlockGeometry& g = r.built.config.block;
    REQUIRE(raw.size() == 3 * g.cells_padded() * sizeof(float));
    std::size_t differ = 0;
    for (std::uint32_t c = 0; c < 3; ++c)
        for (std::uint32_t k = 0; k < kBox[2]; ++k)
            for (std::uint32_t j = 0; j < kBox[1]; ++j)
                for (std::uint32_t i = 0; i < kBox[0]; ++i) {
                    const std::size_t host_index = c * kCells + cell(i, j, k);
                    const std::size_t dev_index = c * g.cells_padded() + sm::owned_to_padded(g, i, j, k);
                    differ += turbolbm_m09b::bits_of(float_at(u.bytes, host_index)) != turbolbm_m09b::bits_of(float_at(raw, dev_index)) ? 1u : 0u;
                }
    CHECK(differ == 0);
    CHECK(float_at(u.bytes, cell(3, 9, 2)) == 0.05f);
    std::size_t nonzero = 0;
    for (std::size_t n = 0; n < 3 * kCells; ++n) nonzero += float_at(u.bytes, n) != 0.0f ? 1u : 0u;
    CHECK(nonzero > kCells / 10);
    CHECK(fa.host("force_static").bytes == edited.bytes);
}

TEST_CASE("host at present time: after run(7) without a consumer host(rho) ran the moments pass and carries valid_time 7") {
    Rig r;
    sm::FieldAccess fa(r.drv, r.built);
    r.drv.setup();
    r.drv.run(7, "lean");
    CHECK(turbolbm_m12b::vtime(r.drv, "rho") != 7);
    const sm::HostArray rho = fa.host("rho");
    CHECK(rho.valid_time.has_value());
    CHECK(rho.valid_time.value_or(0) == 7);
    CHECK(rho.step == 7);
    CHECK(rho.components == 1);
    CHECK(turbolbm_m12b::vtime(r.drv, "rho") == 7);
    CHECK(turbolbm_m12b::vtime(r.drv, "u") == 7);
    const sm::RunStats st = r.drv.finish();
    CHECK(st.moments_passes == 1);
    (void)fa.host("u");
    CHECK(r.drv.finish().moments_passes == 0);
    CHECK(!fa.host("celltype").valid_time.has_value());

    Rig s(0.05f, sm::ReadPolicy::strict);
    sm::FieldAccess fs(s.drv, s.built);
    s.drv.setup();
    s.drv.run(7, "lean");
    CHECK(throws_invalid([&] { (void)fs.host("rho"); }, "ARCH-9"));
}

TEST_CASE("edit refused at output cells: u changed at a fluid cell throws naming the lowest cell, nothing is written") {
    Rig r;
    sm::FieldAccess fa(r.drv, r.built);
    r.drv.setup();
    r.drv.run(5, "lean");
    const sm::HostArray base = fa.host("u");
    CHECK(fa.edit_kind("u", true) == sm::EditKind::input_cells);
    CHECK(fa.edit_kind("rho", true) == sm::EditKind::input_cells);
    const std::vector<std::byte> before = r.drv.read_field("u");

    sm::HostArray edited = base;
    set_float(edited.bytes, 2 * kCells + cell(3, 4, 2), 0.01f);
    set_float(edited.bytes, 0 * kCells + cell(7, 3, 1), 0.01f);
    CHECK(throws_invalid([&] { fa.upload("u", base, edited, true); }, "(7, 3, 1)", "(3, 4, 2)"));
    CHECK(throws_invalid([&] { fa.upload("u", base, edited, true); }, "ARCH-25"));
    CHECK(r.drv.read_field("u") == before);
    CHECK(turbolbm_m12b::vtime(r.drv, "u") == 5);

    sm::HostArray one = base;
    set_float(one.bytes, 1 * kCells + cell(3, 4, 2), 0.01f);
    CHECK(throws_invalid([&] { fa.upload("u", base, one, true); }, "(3, 4, 2)"));
    CHECK(r.drv.read_field("u") == before);

    fa.upload("u", base, base, true);
    CHECK(r.drv.read_field("u") == before);
    CHECK(turbolbm_m12b::vtime(r.drv, "u") == 5);

    r.drv.run(1, "lean");
    CHECK(throws_invalid([&] { fa.upload("u", base, base, true); }, ""));
    sm::HostArray current = fa.host("u");
    sm::HostArray wrong = current;
    wrong.shape = {10, 12, 8};
    CHECK(throws_invalid([&] { fa.upload("u", current, wrong, true); }, ""));
}

TEST_CASE("edit at input cells: the lid edit reaches the populations exactly like write_field, and invalidates the derived fields") {
    Rig a, b, c;
    sm::FieldAccess fa(a.drv, a.built);
    for (Rig* r : {&a, &b, &c}) {
        r->drv.setup();
        r->drv.run(10, "lean");
    }
    const sm::HostArray base = fa.host("u");
    CHECK(base.valid_time.value_or(99) == 10);
    CHECK(float_at(base.bytes, cell(5, 9, 4)) == 0.05f);
    CHECK(turbolbm_m12b::vtime(a.drv, "u") == 10);

    sm::HostArray edited = base;
    set_lid(edited.bytes, 0.08f);
    fa.upload("u", base, edited, true);
    CHECK(turbolbm_m12b::vtime(a.drv, "u") != 10);
    CHECK(turbolbm_m12b::vtime(a.drv, "rho") != 10);
    {
        const std::vector<std::byte> dev = a.drv.read_field("u");
        CHECK(float_at(dev, cell(5, 9, 4)) == 0.08f);
        CHECK(float_at(dev, cell(0, 9, 0)) == 0.08f);
        CHECK(float_at(dev, cell(5, 5, 4)) == float_at(base.bytes, cell(5, 5, 4)));
    }

    std::vector<std::byte> ub = b.drv.read_field("u");
    set_lid(ub, 0.08f);
    b.drv.write_field("u", ub);

    {
        sm::FieldAccess fb(b.drv, b.built);
        const sm::HostArray after = fa.host("u");
        CHECK(after.step == 10);
        CHECK(after.valid_time.value_or(99) == 10);
        CHECK(float_at(after.bytes, cell(5, 9, 4)) == 0.08f);
        const sm::HostArray after_b = fb.host("u");
        CHECK(after.bytes == after_b.bytes);
        std::size_t changed = 0;
        for (std::size_t n = 0; n < 3 * kCells; ++n) changed += float_at(after.bytes, n) != float_at(base.bytes, n) ? 1u : 0u;
        MESSAGE("values changed against base: " << changed << " (lid cells alone: " << kBox[0] * kBox[2] << " per component)");
        CHECK(changed > kBox[0] * kBox[2]);
    }

    for (Rig* r : {&a, &b, &c}) r->drv.run(10, "lean");
    const std::vector<float> fa_pop = incoming_after(a), fb_pop = incoming_after(b), fc_pop = incoming_after(c);
    REQUIRE(fa_pop.size() == fb_pop.size());
    CHECK(turbolbm_m12b::differing(fa_pop, fb_pop) == 0);
    CHECK(turbolbm_m12b::differing(fc_pop, fb_pop) > 0);
    CHECK(turbolbm_m12b::differing(fc_pop, fa_pop) > 0);
    CHECK(fa.host("u").valid_time.value_or(0) == 20);
}

TEST_CASE("celltype after finalisation refused; before setup accepted") {
    Rig r;
    sm::FieldAccess fa(r.drv, r.built);
    CHECK(fa.edit_kind("celltype", false) == sm::EditKind::whole);
    CHECK(fa.edit_kind("celltype", true) == sm::EditKind::refused);
    CHECK(fa.edit_kind("u", false) == sm::EditKind::whole);
    CHECK(fa.edit_kind("rho", false) == sm::EditKind::whole);
    CHECK(fa.edit_kind("force_static", true) == sm::EditKind::whole);

    const std::uint32_t wall = r.built.registry.celltypes.find("kind")->code("wall");
    const std::size_t w = md::elem_bytes(r.built.registry.celltypes.elem());
    auto make_wall = [&](sm::HostArray& h, std::uint32_t i, std::uint32_t j, std::uint32_t k) { std::memcpy(&h.bytes[cell(i, j, k) * w], &wall, w); };

    const sm::HostArray base0 = fa.host("celltype");
    sm::HostArray edited0 = base0;
    make_wall(edited0, 6, 5, 4);
    CHECK(edited0.bytes != base0.bytes);
    fa.upload("celltype", base0, edited0, false);
    CHECK(fa.host("celltype").bytes == edited0.bytes);

    r.drv.setup();
    r.drv.run(3, "lean");
    const sm::HostArray base = fa.host("celltype");
    sm::HostArray edited = base;
    make_wall(edited, 2, 5, 4);
    CHECK(edited.bytes != base.bytes);
    const std::vector<std::byte> before = r.drv.read_field("celltype");
    CHECK(throws_invalid([&] { fa.upload("celltype", base, edited, true); }, "IO-6"));
    CHECK(r.drv.read_field("celltype") == before);
}

TEST_CASE("stale base refused: a base that no longer matches the device is never written back") {
    {
        Rig r;
        sm::FieldAccess fa(r.drv, r.built);
        r.drv.setup();
        r.drv.run(10, "lean");
        const sm::HostArray old = fa.host("u");
        std::vector<float> inc = r.drv.incoming("f");
        const std::size_t np = r.built.config.block.cells_padded();
        for (std::size_t n = 0; n < np; ++n) inc[1 * np + n] *= 1.05f;
        r.drv.write_incoming("f", inc);
        CHECK(r.drv.step() == 10);
        const sm::HostArray cur = fa.host("u");
        CHECK(cur.bytes != old.bytes);
        const std::vector<std::byte> dev = r.drv.read_field("u");
        const auto vt = r.drv.valid_time("u");
        CHECK(throws_invalid([&] { fa.upload("u", old, old, true); }, "no longer matches"));
        CHECK(throws_invalid([&] { fa.upload("u", old, old, true); }, "ARCH-25"));
        CHECK(r.drv.read_field("u") == dev);
        CHECK(r.drv.valid_time("u") == vt);
        CHECK(vt.value_or(99) == 10);
        fa.upload("u", cur, cur, true);
        CHECK(r.drv.read_field("u") == dev);
    }
    {
        Rig r;
        sm::FieldAccess fa(r.drv, r.built);
        r.drv.setup();
        r.drv.run(10, "lean");
        const sm::HostArray base = fa.host("u");
        sm::HostArray e1 = base, e2 = base;
        set_lid(e1.bytes, 0.08f);
        set_lid(e2.bytes, 0.09f);
        fa.upload("u", base, e1, true);
        const std::vector<std::byte> dev = r.drv.read_field("u");
        CHECK(throws_invalid([&] { fa.upload("u", base, e2, true); }, "no longer matches"));
        CHECK(r.drv.read_field("u") == dev);
    }
}

TEST_CASE("finalised flag must equal Driver::started()") {
    Rig r;
    sm::FieldAccess fa(r.drv, r.built);
    {
        const sm::HostArray f0 = fa.host("force_static");
        CHECK(throws_invalid([&] { fa.upload("force_static", f0, f0, true); }, "ARCH-25"));
    }
    CHECK(!r.drv.started());
    r.drv.setup();
    CHECK(r.drv.started());
    r.drv.run(3, "lean");
    const sm::HostArray base = fa.host("u");
    sm::HostArray edited = base;
    set_lid(edited.bytes, 0.08f);
    const std::vector<std::byte> before = r.drv.read_field("u");
    CHECK(throws_invalid([&] { fa.upload("u", base, edited, false); }, "ARCH-25"));
    CHECK(r.drv.read_field("u") == before);
    CHECK(r.drv.valid_time("u").value_or(99) == 3);
    const sm::HostArray ct = fa.host("celltype");
    const std::vector<std::byte> ct_before = r.drv.read_field("celltype");
    CHECK(throws_invalid([&] { fa.upload("celltype", ct, ct, false); }, "ARCH-25"));
    CHECK(r.drv.read_field("celltype") == ct_before);
}

TEST_CASE("equilibrium cells are input cells only when boundary.equilibrium writes f.prescribed") {
    const std::size_t eqc = cell(6, 5, 4);
    auto make = [&](Rig& r) {
        turbolbm_m09b::State s = state(r.built, true, 0.05f);
        const md::BitGroup* kind = r.built.registry.celltypes.find("kind");
        s.celltype[eqc] = kind->code("equilibrium");
        s.rho[eqc] = 1.02f;
        s.u[0 * kCells + eqc] = 0.03f;
        turbolbm_m09b::load_state(r.drv, r.built, s);
    };
    Rig a(0.05f, sm::ReadPolicy::automatic, true), b(0.05f, sm::ReadPolicy::automatic, true);
    sm::FieldAccess fa(a.drv, a.built), fb(b.drv, b.built);
    make(a);
    make(b);
    for (Rig* r : {&a, &b}) {
        r->drv.setup();
        r->drv.run(10, "lean");
    }
    const sm::HostArray base_u = fa.host("u");
    CHECK(float_at(base_u.bytes, eqc) == 0.03f);
    sm::HostArray e_u = base_u;
    set_float(e_u.bytes, eqc, 0.04f);
    fa.upload("u", base_u, e_u, true);
    const sm::HostArray base_rho = fa.host("rho");
    sm::HostArray e_rho = base_rho;
    set_float(e_rho.bytes, eqc, 1.03f);
    fa.upload("rho", base_rho, e_rho, true);

    std::vector<std::byte> ub = b.drv.read_field("u"), rb = b.drv.read_field("rho");
    set_float(ub, eqc, 0.04f);
    set_float(rb, eqc, 1.03f);
    b.drv.write_field("u", ub);
    b.drv.write_field("rho", rb);
    b.drv.invalidate_derived();

    const sm::HostArray after_u = fa.host("u"), after_rho = fa.host("rho");
    const sm::HostArray ref_u = fb.host("u"), ref_rho = fb.host("rho");
    CHECK(after_u.step == 10);
    CHECK(float_at(after_u.bytes, eqc) == 0.04f);
    CHECK(float_at(after_rho.bytes, eqc) == 1.03f);
    CHECK(after_u.bytes == ref_u.bytes);
    CHECK(after_rho.bytes == ref_rho.bytes);
    std::size_t changed = 0;
    for (std::size_t n = 0; n < 3 * kCells; ++n) changed += float_at(after_u.bytes, n) != float_at(base_u.bytes, n) ? 1u : 0u;
    MESSAGE("u values changed against base after the equilibrium edit: " << changed);
    CHECK(changed >= 1);
    sm::HostArray bad = after_u;
    set_float(bad.bytes, cell(3, 4, 2), 0.01f);
    CHECK(throws_invalid([&] { fa.upload("u", after_u, bad, true); }, "(3, 4, 2)"));
}

TEST_CASE("equilibrium kind without boundary.equilibrium: the cell is not an input cell, an edit there is refused") {
    Rig r;
    sm::FieldAccess fa(r.drv, r.built);
    const std::size_t eqc = cell(6, 5, 4);
    const md::BitGroup* kind = r.built.registry.celltypes.find("kind");
    const std::uint32_t eq = kind->code("equilibrium");
    const std::size_t w = md::elem_bytes(r.built.registry.celltypes.elem());
    const sm::HostArray c0 = fa.host("celltype");
    sm::HostArray c1 = c0;
    std::memcpy(&c1.bytes[eqc * w], &eq, w);
    fa.upload("celltype", c0, c1, false);
    r.drv.setup();
    r.drv.run(2, "lean");
    const sm::HostArray base = fa.host("u");
    sm::HostArray edited = base;
    set_float(edited.bytes, eqc, 0.04f);
    CHECK(throws_invalid([&] { fa.upload("u", base, edited, true); }, "(6, 5, 4)"));
}
