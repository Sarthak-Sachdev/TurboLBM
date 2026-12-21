import json
from pathlib import Path

import numpy as np
import pytest

import turbolbm as lb

def _cpu_spanwise_finalize(accum_list):
    n = len(accum_list)
    nx, ny = accum_list[0][0].shape[:2]
    s = {k: np.zeros((nx, ny), dtype=np.float64) for k in ("u", "v", "w", "uu", "vv", "ww", "uv", "uuv", "uvv", "rho")}
    for u_arr, rho_arr in accum_list:
        ux = u_arr[:, :, :, 0].astype(np.float64)
        uy = u_arr[:, :, :, 1].astype(np.float64)
        uz = u_arr[:, :, :, 2].astype(np.float64)
        r = rho_arr.astype(np.float64)
        s["u"] += np.mean(ux, axis=2)
        s["v"] += np.mean(uy, axis=2)
        s["w"] += np.mean(uz, axis=2)
        s["uu"] += np.mean(ux * ux, axis=2)
        s["vv"] += np.mean(uy * uy, axis=2)
        s["ww"] += np.mean(uz * uz, axis=2)
        s["uv"] += np.mean(ux * uy, axis=2)
        s["uuv"] += np.mean(ux * ux * uy, axis=2)
        s["uvv"] += np.mean(ux * uy * uy, axis=2)
        s["rho"] += np.mean(r, axis=2)

    inv_n = 1.0 / n
    U = s["u"] * inv_n
    V = s["v"] * inv_n
    W = s["w"] * inv_n
    uu = np.maximum(0.0, s["uu"] * inv_n - U * U)
    vv = np.maximum(0.0, s["vv"] * inv_n - V * V)
    ww = np.maximum(0.0, s["ww"] * inv_n - W * W)
    uv = s["uv"] * inv_n - U * V
    uuv = s["uuv"] * inv_n - 2.0 * U * uv - V * uu - U * U * V
    uvv = s["uvv"] * inv_n - 2.0 * V * uv - U * vv - U * V * V
    return {
        "U": U, "V": V, "W": W,
        "Urms": np.sqrt(uu), "Vrms": np.sqrt(vv), "Wrms": np.sqrt(ww),
        "uv": uv, "uuv": uuv, "uvv": uvv,
        "rho": s["rho"] * inv_n,
    }

def _make_single_grid_sim():
    sim = lb.Simulation(
        shape=(20, 16, 12),
        lattice="D3Q19",
        collision=lb.TRT(viscosity=0.05),
        storage="f32",
        devices="auto",
    )
    sim.init(
        "u",
        "0.04 + 0.02*sin(2*pi*x/Nx)*cos(2*pi*z/Nz), "
        "0.02*cos(2*pi*y/Ny)*sin(2*pi*z/Nz), "
        "0.015*sin(2*pi*(x/Nx + y/Ny + z/Nz))",
    )
    sim.init("rho", "1.0 + 0.01*sin(2*pi*x/Nx)*cos(2*pi*y/Ny)")
    sim.finalize()
    return sim

def test_field_slice_and_probe_lines_single_grid():
    sim = _make_single_grid_sim()
    sim.run(6)

    u_full = sim.field("u")
    rho_full = sim.field("rho")

    z_sel = [11, 0, 5, 3]
    u_sl = sim.field_slice("u", z_sel, box=((3, 2), (17, 13)))
    assert u_sl.shape == (14, 11, 4, 3)
    assert u_sl.dtype == np.float32
    np.testing.assert_array_equal(u_sl, u_full[3:17, 2:13, z_sel, :])

    rho_sl = sim.field_slice("rho", 7, box=(1, 4, 12, 10))
    assert rho_sl.shape == (11, 6, 1)
    np.testing.assert_array_equal(rho_sl, rho_full[1:12, 4:10, 7:8])

    ij = [(0, 0), (5, 7), (19, 15), (10, 3)]
    pu = sim.probe_lines_z("u", ij)
    assert pu.shape == (4, 12, 3)
    for k, (ix, iy) in enumerate(ij):
        np.testing.assert_array_equal(pu[k], u_full[ix, iy, :, :])

    prho = sim.probe_lines_z("rho", ij)
    assert prho.shape == (4, 12)
    for k, (ix, iy) in enumerate(ij):
        np.testing.assert_array_equal(prho[k], rho_full[ix, iy, :])

def test_spanwise_stats_matches_cpu_float64_single_grid():
    sim = _make_single_grid_sim()
    sim.spanwise_stats_reset()

    snaps = []
    for _ in range(8):
        sim.run(3)
        sim.spanwise_stats_accum()
        snaps.append((sim.field("u"), sim.field("rho")))

    gpu = sim.spanwise_stats_read()
    cpu = _cpu_spanwise_finalize(snaps)

    assert gpu["count"] == 8
    for key in ("U", "V", "W", "Urms", "Vrms", "Wrms", "uv", "uuv", "uvv", "rho"):
        assert gpu[key].shape == (20, 16)
        assert gpu[key].dtype == np.float32
        max_err = float(np.max(np.abs(gpu[key].astype(np.float64) - cpu[key])))
        assert max_err < 1e-5, f"mismatch on {key}: max_err={max_err}"

    sim.spanwise_stats_reset()
    z = sim.spanwise_stats_read()
    assert z["count"] == 0
    assert float(np.max(np.abs(z["U"]))) == 0.0

def test_gpu_ops_multilevel_patches():
    sim = lb.Simulation(
        shape=(24, 16, 12),
        lattice="D3Q19",
        collision=lb.Regularised(viscosity=0.04, sigma=0.9),
        storage="f32",
        devices="auto",
    )
    sim.init(
        "u",
        "0.05 + 0.02*sin(2*pi*x/Nx)*cos(2*pi*z/Nz), "
        "0.015*sin(2*pi*y/Ny)*sin(2*pi*z/Nz), "
        "0.01*cos(2*pi*(x/Nx - z/Nz))",
    )
    p1 = sim.add_refinement((6, 4, 0), (18, 12, 12), parent=0)
    assert p1 == 1
    sim.finalize()
    sim.spanwise_stats_reset(patch=None)

    snaps = {0: [], 1: []}
    for _ in range(5):
        sim.run(2)
        sim.spanwise_stats_accum(patch=None)
        for pid in (0, 1):
            snaps[pid].append((sim.field("u", patch=pid), sim.field("rho", patch=pid)))

    u1_full = sim.field("u", patch=1)
    u1_sl = sim.field_slice("u", [0, 12, 23], patch=1, box=((2, 1), (20, 15)))
    np.testing.assert_array_equal(u1_sl, u1_full[2:20, 1:15, [0, 12, 23], :])

    ij1 = [(0, 0), (12, 8), (23, 15)]
    p1_u = sim.probe_lines_z("u", ij1, patch=1)
    assert p1_u.shape == (3, 24, 3)
    for k, (ix, iy) in enumerate(ij1):
        np.testing.assert_array_equal(p1_u[k], u1_full[ix, iy, :, :])

    for pid in (0, 1):
        gpu = sim.spanwise_stats_read(patch=pid)
        cpu = _cpu_spanwise_finalize(snaps[pid])
        assert gpu["count"] == 5
        for key in ("U", "V", "W", "Urms", "Vrms", "Wrms", "uv", "uuv", "uvv", "rho"):
            max_err = float(np.max(np.abs(gpu[key].astype(np.float64) - cpu[key])))
            assert max_err < 1e-5, f"patch {pid} mismatch on {key}: max_err={max_err}"

def test_async_field_output_writes_and_drains(tmp_path: Path):
    out_dir = tmp_path / "out_async"
    sim = lb.Simulation(
        shape=(12, 10, 8),
        lattice="D3Q19",
        collision=lb.TRT(viscosity=0.05),
        storage="f32",
        devices="auto",
    )
    sim.init("u", "0.03, 0.0, 0.0")
    sim.output.add(lb.Fields(out_dir, ["u", "rho"], every=2, formats=["vtkhdf", "vtk"]))
    sim.run(10)

    series_path = out_dir / "fields.vtkhdf.series"
    assert series_path.is_file()
    series = json.loads(series_path.read_text(encoding="utf-8"))
    files = series["files"]
    assert len(files) == 5
    expected_steps = [2, 4, 6, 8, 10]
    for entry, st in zip(files, expected_steps):
        assert entry["name"] == f"fields_{st:010d}.vtkhdf"
        assert entry["time"] == pytest.approx(float(st))
        assert (out_dir / f"fields_{st:010d}.vtkhdf").stat().st_size > 0
        assert (out_dir / f"fields_{st:010d}.vtk").stat().st_size > 0
