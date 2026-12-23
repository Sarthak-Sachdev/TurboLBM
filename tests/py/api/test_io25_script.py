import hashlib
import subprocess
import sys
import textwrap
import tomllib
from pathlib import Path

import pytest

from pyhelpers import shear_wave

CASE_TEXT = textwrap.dedent(
    """\
    import os
    import sys
    import turbolbm as lb

    out = sys.argv[1]
    sim = lb.Simulation(shape=(8, 8, 1), lattice="D2Q9", collision=lb.TRT(viscosity=0.1), devices=os.environ.get("TURBOLBM_DEVICE", "auto"))
    sim.init("u", "0.02*sin(2*pi*y/Ny), 0")
    sim.output.add(lb.Fields(out, fields=["rho"], every=1000))
    sim.checkpoint(out, 1000)
    sim.run(3)
    sim.write_checkpoint()
    """
)

def manifest(directory):
    with open(Path(directory) / "run_manifest.toml", "rb") as f:
        return tomllib.load(f)

def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def child_env(lb):
    import os
    root = str(Path(lb.__file__).resolve().parent.parent)
    env = dict(os.environ)
    env["PYTHONPATH"] = root
    return env

def run_child(lb, script, out):
    r = subprocess.run([sys.executable, str(script), str(out)], env=child_env(lb), capture_output=True, text=True, timeout=180, cwd=str(Path(script).parent))
    assert r.returncode == 0, r.stderr[-2000:]

def declared(lb, device, out, **kw):
    s = shear_wave(lb, device, n=8, **kw)
    s.output.add(lb.Fields(str(out), fields=["rho"], every=1000))
    return s

def test_child_process_records_its_own_script(lb, tmp_path):
    script = tmp_path / "some_case.py"
    script.write_text(CASE_TEXT)
    out = tmp_path / "run"
    run_child(lb, script, out)
    m = manifest(out)
    assert m["case"]["script"] == "some_case.py"
    assert m["case"]["sha256"] == sha256(script)
    assert (out / "case" / "some_case.py").read_bytes() == script.read_bytes()

def test_explicit_script_with_non_ascii_folder(lb, device, tmp_path):
    folder = tmp_path / "\uD55C\uAE00_case"
    folder.mkdir()
    script = folder / "my_case.py"
    script.write_bytes(b"# a case\nprint('x')\n")
    out = tmp_path / "out"
    s = declared(lb, device, out, script=script)
    s.run(2)
    m = manifest(out)
    assert m["case"]["script"] == "my_case.py"
    assert m["case"]["sha256"] == sha256(script)
    assert (out / "case" / "my_case.py").read_bytes() == script.read_bytes()

def test_missing_script_is_an_io_error_and_recoverable(lb, device, tmp_path):
    script = tmp_path / "late.py"
    out = tmp_path / "out"
    s = declared(lb, device, out, script=script)
    with pytest.raises(OSError, match="IO-25"):
        s.finalize()
    with pytest.raises(OSError, match="IO-25"):
        s.run(1)
    script.write_text("# now it exists\n")
    s.run(2)
    assert s.time == 2
    assert manifest(out)["case"]["script"] == "late.py"

def test_no_script_under_pytest_by_default(lb, device, tmp_path):
    for name, kw in (("default", {}), ("false", {"script": False})):
        out = tmp_path / name
        s = declared(lb, device, out, **kw)
        s.run(2)
        m = manifest(out)
        assert "case" not in m, m
        assert not (out / "case").exists()

def test_restart_records_the_second_script(lb, device, tmp_path):
    first = tmp_path / "first_case.py"
    first.write_text(CASE_TEXT)
    out = tmp_path / "run"
    run_child(lb, first, out)
    assert manifest(out)["case"]["script"] == "first_case.py"

    second = tmp_path / "second_case.py"
    second.write_text("# the second script\n")
    c = lb.Simulation.restart(str(out), script=second)
    c.run(2)
    m = manifest(out)
    assert m["case"]["script"] == "second_case.py"
    assert m["case"]["sha256"] == sha256(second)
    assert (out / "case" / "second_case.py").read_bytes() == second.read_bytes()

    d = lb.Simulation.restart(str(out))
    d.run(1)
    assert manifest(out)["case"]["script"] == "first_case.py"

CHDIR_TEXT = textwrap.dedent(
    """\
    import os
    import sys
    import turbolbm as lb

    out = sys.argv[1]
    os.chdir(os.path.dirname(out))          # the relative argv[0] of `python case.py` no longer names the script after this
    sim = lb.Simulation(shape=(8, 8, 1), lattice="D2Q9", collision=lb.TRT(viscosity=0.1), devices=os.environ.get("TURBOLBM_DEVICE", "auto"))
    sim.init("u", "0.02*sin(2*pi*y/Ny), 0")
    sim.output.add(lb.Fields(out, fields=["rho"], every=1000))
    sim.run(3)
    """
)

def test_child_that_changes_directory_still_records_its_script(lb, tmp_path):
    import os
    script = tmp_path / "chdir_case.py"
    script.write_text(CHDIR_TEXT)
    out = tmp_path / "work" / "run"
    out.parent.mkdir()
    r = subprocess.run([sys.executable, "chdir_case.py", str(out)], env=child_env(lb), capture_output=True, text=True, timeout=180, cwd=str(tmp_path))
    assert r.returncode == 0, r.stderr[-2000:]
    m = manifest(out)
    assert m["case"]["script"] == "chdir_case.py"
    assert m["case"]["sha256"] == sha256(script)
    assert (out / "case" / "chdir_case.py").read_bytes() == script.read_bytes()

def test_python_dash_c_and_dash_m_record_nothing(lb, tmp_path):
    code = ("import turbolbm as lb, os, sys\n"
            "out = sys.argv[1]\n"
            "s = lb.Simulation(shape=(8, 8, 1), lattice='D2Q9', collision=lb.TRT(viscosity=0.1), devices=os.environ.get('TURBOLBM_DEVICE', 'auto'))\n"
            "s.output.add(lb.Fields(out, fields=['rho'], every=1000))\n"
            "s.run(2)\n")
    out = tmp_path / "c"
    r = subprocess.run([sys.executable, "-c", code, str(out)], env=child_env(lb), capture_output=True, text=True, timeout=180)
    assert r.returncode == 0, r.stderr[-2000:]
    assert "case" not in manifest(out)
    (tmp_path / "modcase.py").write_text(code)
    out2 = tmp_path / "m"
    r = subprocess.run([sys.executable, "-m", "modcase", str(out2)], env=child_env(lb), capture_output=True, text=True, timeout=180, cwd=str(tmp_path))
    assert r.returncode == 0, r.stderr[-2000:]
    assert "case" not in manifest(out2)