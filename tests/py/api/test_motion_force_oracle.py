import math
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[3]

def test_force_series_follows_the_documented_order(lb, device):
    ref = np.load(ROOT / "tests" / "oracles" / "osc_force_d10.npz")
    D, U, T, A, nu = int(ref["D"]), float(ref["U"]), int(ref["T"]), float(ref["A"]), float(ref["nu"])
    nx, ny = int(ref["nx"]), int(ref["ny"])
    steps = len(ref["FA"])
    w = 2.0 * math.pi / T
    cx, cy = nx / 2.0 - 0.5, ny / 2.0 - 0.5

    def osc_x(t):
        return (A * (1.0 - math.cos(w * t)), 0.0, 0.0)
    sim = lb.Simulation(shape=(nx, ny, 1), lattice="D2Q9", collision=lb.TRT(viscosity=nu), storage="f32", devices=device)
    x0 = cx - A
    body = sim.geometry.add(lb.Cylinder((x0, cy, 0.0), D / 2.0, axis="z"), kind="moving_wall", motion=lb.Motion(position=osc_x, point=(x0, cy, 0.0)), force=True)
    diag = sim.diagnostics.add(lb.BodyForce(body, every=1, flush=100, name="osc_force"))
    sim.run(steps)
    rows = np.asarray(diag.values(), dtype=np.float64)
    assert rows.shape[0] == steps, f"{rows.shape[0]} force rows for {steps} steps"
    assert np.array_equal(rows[:, 0], ref["time"]), "the row times are not 1, 2, ..., steps"
    fx = rows[:, 1]
    amp = np.abs(ref["FA"]).max()
    err_after = np.sqrt(np.mean((fx - ref["FA"]) ** 2)) / amp
    err_before = np.sqrt(np.mean((fx - ref["Fpre"]) ** 2)) / amp
    print(f"rms(F - FA) / amplitude = {err_after:.3e}   rms(F - Fpre) / amplitude = {err_before:.3e}   (amplitude {amp:.4e})")
    assert err_after <= 1e-3, f"the force series differs from the oracle FA (CORE-25 order) by {err_after:.3e} of the amplitude (limit 1e-3); from Fpre by {err_before:.3e}"
    assert err_before > 1e-2, f"the series equals the force taken before the re-voxelisation (rms {err_before:.3e} of the amplitude)"
