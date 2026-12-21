import math
import struct

import numpy as np
import pytest
from pyhelpers import build_output_dir

R2_64 = 1630
R = math.sqrt(R2_64 / 64.0)
EPS = 1e-6

def icosphere(subdiv):
    t = (1.0 + 5.0 ** 0.5) / 2.0
    v = np.array([[-1, t, 0], [1, t, 0], [-1, -t, 0], [1, -t, 0], [0, -1, t], [0, 1, t], [0, -1, -t], [0, 1, -t], [t, 0, -1], [t, 0, 1], [-t, 0, -1], [-t, 0, 1]], float)
    v /= np.linalg.norm(v, axis=1)[:, None]
    f = [[0, 11, 5], [0, 5, 1], [0, 1, 7], [0, 7, 10], [0, 10, 11], [1, 5, 9], [5, 11, 4], [11, 10, 2], [10, 7, 6], [7, 1, 8],
         [3, 9, 4], [3, 4, 2], [3, 2, 6], [3, 6, 8], [3, 8, 9], [4, 9, 5], [2, 4, 11], [6, 2, 10], [8, 6, 7], [9, 8, 1]]
    tri = v[np.array(f)]
    unit = lambda m: m / np.linalg.norm(m, axis=1)[:, None]
    for _ in range(subdiv):
        a, b, c = tri[:, 0], tri[:, 1], tri[:, 2]
        ab, bc, ca = unit((a + b) / 2), unit((b + c) / 2), unit((c + a) / 2)
        tri = np.concatenate([np.stack([a, ab, ca], 1), np.stack([b, bc, ab], 1), np.stack([c, ca, bc], 1), np.stack([ab, bc, ca], 1)])
    vol = np.sum(np.einsum("ij,ij->i", tri[:, 0], np.cross(tri[:, 1], tri[:, 2])))
    if vol < 0:
        tri = tri[:, [0, 2, 1]]
    return tri

def write_binary_stl(path, tri):
    t32 = np.asarray(tri, dtype=np.float32)
    n = np.cross(t32[:, 1].astype(np.float64) - t32[:, 0], t32[:, 2].astype(np.float64) - t32[:, 0])
    n /= np.maximum(np.linalg.norm(n, axis=1), 1e-300)[:, None]
    rec = np.zeros(len(t32), dtype=[("n", "<f4", 3), ("v", "<f4", (3, 3)), ("a", "<u2")])
    rec["n"] = n.astype(np.float32)
    rec["v"] = t32
    with open(path, "wb") as f:
        f.write(b"mesh test icosphere".ljust(80, b"\0"))
        f.write(struct.pack("<I", len(t32)))
        f.write(rec.tobytes())
    return t32.astype(np.float64)

def shell(tri, centre):
    c = np.asarray(centre, float)
    n = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    n /= np.linalg.norm(n, axis=1)[:, None]
    r_in = float(np.min(np.abs(np.einsum("ij,ij->i", n, tri[:, 0] - c))))
    r_out = float(np.max(np.linalg.norm(tri.reshape(-1, 3) - c, axis=1)))
    return r_in, r_out

def centres_in_shell(shape, centre, r_in, r_out):
    g = np.meshgrid(*[np.arange(n, dtype=np.float64) for n in shape], indexing="ij")
    d = np.sqrt(sum((g[a] - centre[a]) ** 2 for a in range(3)))
    return int(np.count_nonzero((d >= r_in - EPS) & (d <= max(R, r_out) + EPS)))

def sphere_stl(path, centre, shape, min_subdiv=3):
    for s in range(min_subdiv, 7):
        tri = write_binary_stl(path, icosphere(s) * R + np.asarray(centre, float))
        r_in, r_out = shell(tri, centre)
        if centres_in_shell(shape, centre, r_in, r_out) == 0:
            return s, r_in, r_out
    pytest.fail("no icosphere up to 6 subdivisions meets the precondition")

def test_sphere_stl_equals_sphere(lb, device, tmp_path):
    shape, centre = (32, 32, 32), (16.0, 16.0, 16.0)
    src = np.array([0.3, -0.2, 0.1])
    for s in range(3, 7):
        stored = write_binary_stl(tmp_path / "unit.stl", icosphere(s) + src)
        lo, hi = stored.reshape(-1, 3).min(axis=0), stored.reshape(-1, 3).max(axis=0)
        extent = R * (hi[2] - lo[2])
        tri = (stored - (lo + hi) / 2.0) * (extent / (hi[2] - lo[2])) + np.asarray(centre)
        r_in, r_out = shell(tri, centre)
        if centres_in_shell(shape, centre, r_in, r_out) == 0:
            break
    else:
        pytest.fail("no icosphere up to 6 subdivisions meets the precondition")
    print(f"\nicosphere {s} subdivisions ({len(tri)} triangles): R {R:.9f}, r_in {r_in:.9f}, r_out {r_out:.9f}")

    def cells(shape_obj):
        sim = lb.Simulation(shape=shape, lattice="D3Q19", collision=lb.TRT(viscosity=0.1), storage="f32", devices=device)
        if shape_obj is not None:
            sim.geometry.add(shape_obj, kind="wall")
        sim.finalize()
        return np.asarray(sim.fields["celltype"].host())

    m = lb.Mesh(tmp_path / "unit.stl").fit(extent=extent, axis="z").at(centre)
    got, want, empty = cells(m), cells(lb.Sphere(centre, R)), cells(None)
    assert not np.array_equal(want, empty)
    assert np.array_equal(got, want), f"{np.count_nonzero(got != want)} cells differ"

U, RE = 0.05, 20.0
SHAPE7, CENTRE7 = (64, 32, 32), (20.0, 16.0, 16.0)
STEPS, EVERY = 1500, 25
SAFETY = 4.0

def tolerance(gap):
    return SAFETY * gap / R + 1e-5

def flow(lb, device, shape_obj, interpolated):
    nu = U * 2.0 * R / RE
    sim = lb.Simulation(shape=SHAPE7, lattice="D3Q19", collision=lb.TRT(viscosity=nu), storage="f32", devices=device)
    sim.boundary("x-", lb.EquilibriumBoundary(density=1.0, velocity=(U, 0.0, 0.0)))
    sim.boundary("x+", lb.CharacteristicBoundary())
    body = sim.geometry.add(shape_obj, kind="wall", force=True, interpolated=interpolated)
    sim.init("u", f"{U}, 0, 0")
    sim.diagnostics.add(lb.BodyForce(body, every=EVERY, name="drag"))
    sim.run(STEPS)
    return np.asarray(sim.diagnostics["drag"].values(), dtype=np.float64)

def test_flow_past_mesh_sphere(lb, device):
    out = build_output_dir(lb, "io4_mesh_flow", env=True)
    path = out / "sphere.stl"
    sub, r_in, r_out = sphere_stl(path, CENTRE7, SHAPE7, min_subdiv=5)
    gap = max(R, r_out) - r_in
    tol = tolerance(gap)
    sphere = lb.Sphere(CENTRE7, R)
    mesh = lb.Mesh(path)
    ss, ms = flow(lb, device, sphere, False), flow(lb, device, mesh, False)
    si, mi = flow(lb, device, sphere, True), flow(lb, device, mesh, True)
    np.savetxt(out / "io4_mesh_flow.csv", np.column_stack([ss[:, 0], ss[:, 1], ms[:, 1], si[:, 1], mi[:, 1]]), delimiter=",",
               header="step,Fx_sphere_staircase,Fx_mesh_staircase,Fx_sphere_interpolated,Fx_mesh_interpolated", comments="")
    np.savetxt(out / "io4_mesh_flow_meta.csv", np.array([[R, r_in, r_out, gap, sub, tol]]), delimiter=",", header="R,r_in,r_out,gap,subdivisions,tolerance", comments="")

    assert len(ss) >= STEPS // EVERY and np.all(np.isfinite(ss))
    assert ss.tobytes() == ms.tobytes(), "the staircase force series of mesh and Sphere differ"
    half = slice(len(si) // 2, None)
    fs, fm, fst = np.mean(si[half, 1]), np.mean(mi[half, 1]), np.mean(ss[half, 1])
    rel = abs(fm / fs - 1.0)
    print(f"\nsubdivision {sub}, gap {gap:.3e}, TOL {tol:.3e}: mean drag (second half) Sphere IBB {fs:.6e}, mesh IBB {fm:.6e} (rel {rel:.2e}), Sphere staircase {fst:.6e} "
          f"(rel {abs(fst / fs - 1.0):.2e})")
    assert abs(fs) > 0.0
    assert rel <= tol
    assert abs(fst / fs - 1.0) > tol

def test_mesh_python_keys(lb, device, tmp_path, monkeypatch):
    cube = np.array([[[0, 0, 0], [0, 1, 0], [1, 1, 0]], [[0, 0, 0], [1, 1, 0], [1, 0, 0]], [[0, 0, 1], [1, 0, 1], [1, 1, 1]], [[0, 0, 1], [1, 1, 1], [0, 1, 1]],
                     [[0, 0, 0], [1, 0, 0], [1, 0, 1]], [[0, 0, 0], [1, 0, 1], [0, 0, 1]], [[0, 1, 0], [0, 1, 1], [1, 1, 1]], [[0, 1, 0], [1, 1, 1], [1, 1, 0]],
                     [[0, 0, 0], [0, 0, 1], [0, 1, 1]], [[0, 0, 0], [0, 1, 1], [0, 1, 0]], [[1, 0, 0], [1, 1, 0], [1, 1, 1]], [[1, 0, 0], [1, 1, 1], [1, 0, 1]]], float)
    write_binary_stl(tmp_path / "cube.stl", cube)

    m = lb.Mesh(tmp_path / "cube.stl")
    assert isinstance(m, lb.Mesh)
    assert isinstance(lb.Mesh(str(tmp_path / "cube.stl"), repair=True), lb.Mesh)
    for chained in (m.scale(2.0), m.fit(4.0), m.fit(4.0, axis="x"), m.fit(height=4.0), m.rotate("z", 0.5), m.rotate((1.0, 1.0, 0.0), -0.2), m.at((5.0, 4.0, 3.0)),
                    m.scale(2.0).fit(extent=3.0, axis="y").rotate("x", 1.0).at((5.0, 4.0, 3.0))):
        assert isinstance(chained, lb.Mesh) and chained is not m
    from turbolbm import _api
    assert isinstance(lb.Box((1.0, 1.0, 1.0), (9.0, 7.0, 7.0)) - m.at((5.0, 4.0, 4.0)), _api._Shape)

    for bad in (lambda: lb.Mesh(3), lambda: m.scale("big"), lambda: m.fit("big"), lambda: m.rotate("z", "half"), lambda: m.at("here")):
        with pytest.raises(TypeError):
            bad()
    for bad in (lambda: m.scale(0.0), lambda: m.scale(float("nan")), lambda: m.fit(), lambda: m.fit(4.0, height=4.0), lambda: m.fit(-1.0), lambda: m.fit(4.0, axis="w"),
                lambda: m.rotate("w", 0.5), lambda: m.rotate((0.0, 0.0, 0.0), 0.5), lambda: m.rotate("z", float("inf")), lambda: m.at((1.0, 2.0, 3.0, 4.0)),
                lambda: m.at((1.0, float("nan"), 3.0))):
        with pytest.raises(ValueError):
            bad()

    monkeypatch.chdir(tmp_path)
    rel = lb.Mesh("cube.stl").at((5.0, 4.0, 4.0))
    other = tmp_path / "elsewhere"
    other.mkdir()
    monkeypatch.chdir(other)
    sim = lb.Simulation(shape=(10, 8, 8), lattice="D3Q19", collision=lb.TRT(viscosity=0.1), devices=device)
    sim.geometry.add(rel, kind="wall", interpolated=True)
    sim.geometry.add(lb.Box((0.5, 0.5, 0.5), (3.5, 3.5, 7.5)) - m.at((2.0, 2.0, 4.0)), kind="wall")
    sim.finalize()

    with pytest.raises(Exception, match="IO-4"):
        bad_sim = lb.Simulation(shape=(10, 8, 8), lattice="D3Q19", collision=lb.TRT(viscosity=0.1), devices=device)
        bad_sim.geometry.add(lb.Mesh(tmp_path / "missing.stl"), kind="wall")
        bad_sim.finalize()
