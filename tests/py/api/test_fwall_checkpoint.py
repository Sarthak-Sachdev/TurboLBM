import json
import os
import subprocess
import sys
import textwrap
import tomllib
from pathlib import Path

import numpy as np
import pytest

from pyhelpers import ckpt_dir, ckpt_steps

CASE = textwrap.dedent(
    """
    def case(lb, device, ckpt):
        sim = lb.Simulation(shape=(64, 32, 1), lattice="D2Q9", collision=lb.TRT(viscosity=0.05), storage="f32", devices=device)
        sim.boundary("y-", lb.Wall())
        sim.boundary("y+", lb.Wall())
        sim.boundary("x-", lb.VelocityInlet((0.05, 0.0, 0.0)))
        sim.boundary("x+", lb.PressureOutlet(density=1.0))
        body = sim.geometry.add(lb.Cylinder((16.5, 15.5, 0.0), 4.0, axis="z"), kind="wall", force=True)
        sim.diagnostics.add(lb.BodyForce(body, every=5, flush=2))
        sim.checkpoint(str(ckpt), 1000000)
        return sim, body
    """
)
exec(CASE)

def stored_modules(root, step):
    with open(ckpt_dir(root, step) / "checkpoint.toml", "rb") as f:
        return tomllib.load(f)["model"]["modules"]

def test_fwall_restart_same_build(lb, device, tmp_path):
    ck = tmp_path / "ck"
    A, body = case(lb, device, ck)
    assert "force_wall" in A.describe()
    A.run(30)
    A.write_checkpoint()
    assert ckpt_steps(ck) == [30]
    A.run(30)
    ref = np.asarray(A.diagnostics[f"force_{body.id}"].values())
    del A
    mods = stored_modules(ck, 30)
    assert "observe.force" in mods
    assert "observe.force_wall" not in mods

    C = lb.Simulation.restart(str(ck))
    assert C.time == 30
    assert "force_wall" in C.describe()
    C.run(30)
    assert C.time == 60
    got = np.asarray(C.diagnostics[f"force_{body.id}"].values())
    assert got.dtype == ref.dtype and got.shape == ref.shape
    assert got.tobytes() == ref.tobytes()
    assert ref.shape[0] == 12
    assert np.any(ref[-1] != 0)

BASE_SCRIPT = textwrap.dedent(
    """
    import importlib.util, json, os, sys
    from pathlib import Path
    base = Path(sys.argv[1]); ck = sys.argv[2]; device = sys.argv[3]; out = sys.argv[4]
    spec = importlib.util.spec_from_file_location("_paths_base", base / "turbolbm" / "_paths.py")
    dirs = []
    if spec is not None and (base / "turbolbm" / "_paths.py").is_file():
        m = importlib.util.module_from_spec; spec.loader.exec_module(m); dirs = list(getattr(m, "dll_dirs", []))
    for d in [base / "turbolbm"] + [Path(x) for x in dirs]:
        if d.is_dir(): os.add_dll_directory(str(d))
    sys.path.insert(0, str(base))
    import numpy as np
    import turbolbm as lb
    assert Path(lb.__file__).resolve().is_relative_to(base.resolve()), lb.__file__
    """
) + CASE + textwrap.dedent(
    """
    A, body = case(lb, device, ck)
    A.run(30)
    A.write_checkpoint()
    A.run(30)
    v = np.asarray(A.diagnostics[f"force_{body.id}"].values())
    np.save(out, v)
    print(json.dumps({"body": body.id, "describe_has_force_wall": "force_wall" in A.describe(), "package": lb.__file__}))
    """
)

def test_fwall_restart_cross_version(lb, device, tmp_path):
    base = os.environ.get("TURBOLBM_BASE_PYTHON")
    if not base:
        pytest.skip("TURBOLBM_BASE_PYTHON does not name the python directory of a base build")
    ck, out = tmp_path / "ck", tmp_path / "base_rows.npy"
    env = {k: v for k, v in os.environ.items() if k != "PYTHONPATH"}
    r = subprocess.run([sys.executable, "-c", BASE_SCRIPT, base, str(ck), device, str(out)], capture_output=True, text=True, env=env, cwd=str(tmp_path), timeout=900)
    assert r.returncode == 0, r.stdout + r.stderr
    info = json.loads(r.stdout.strip().splitlines()[-1])
    assert not info["describe_has_force_wall"]
    assert "observe.force_wall" not in stored_modules(ck, 30)
    ref = np.load(out)

    C = lb.Simulation.restart(str(ck))
    assert C.time == 30
    assert "force_wall" in C.describe()
    C.run(30)
    got = np.asarray(C.diagnostics[f"force_{info['body']}"].values())
    assert got.dtype == ref.dtype and got.shape == ref.shape
    assert got.tobytes() == ref.tobytes()
    assert np.any(ref[-1] != 0)
