import os
import re
from pathlib import Path

import numpy as np

def cavity(lb, device, shape=(8, 6, 4), **kw):
    sim = lb.Simulation(shape=shape, lattice="D3Q19", collision=lb.TRT(viscosity=0.1), storage="f32", devices=device, **kw)
    for face in ("y-", "y+", "z-", "z+"):
        sim.boundary(face, lb.Wall())
    sim.boundary("x-", lb.VelocityInlet((0.02, 0.0, 0.0)))
    sim.boundary("x+", lb.PressureOutlet(density=1.0))
    return sim

def shear_wave(lb, device, collision=None, n=12, **kw):
    sim = lb.Simulation(shape=(n, n, 1), lattice="D2Q9", collision=collision or lb.TRT(viscosity=0.1), storage="f32", devices=device, **kw)
    sim.init("u", "0.02*sin(2*pi*y/Ny), 0")
    return sim

def wave_amplitude(u, n=12):
    ux = np.asarray(u[..., 0, 0], dtype=np.float64)
    y = np.arange(n)
    return 2.0 * np.mean(ux * np.sin(2.0 * np.pi * y / n)[None, :])

def case_with_body(lb, device, shape=(12, 10, 8), diag_every=5, diag_flush=4, name=None, out=None, ckpt=None):
    sim = lb.Simulation(shape=shape, lattice="D3Q19", collision=lb.TRT(viscosity=0.1), storage="f32", devices=device)
    sim.add(lb.BodyForce((2e-5, 0.0, 0.0)))
    sim.boundary("y-", lb.Wall())
    sim.boundary("y+", lb.Wall())
    sim.boundary("z-", lb.Wall())
    body = sim.geometry.add(lb.Sphere((6.0, 5.0, 4.0), 2.5), kind="wall")
    sim.boundary("x-", lb.VelocityInlet((0.02, 0.0, 0.0)))
    sim.boundary("z+", lb.MovingWall((0.05, 0.0, 0.0)))
    sim.boundary("x+", lb.PressureOutlet(density=1.0))
    if diag_every:
        sim.diagnostics.add(lb.BodyForce(body, every=diag_every, flush=diag_flush, name=name))
    if out is not None:
        sim.output.add(lb.Fields(str(out), fields=["rho", "u"], every=10))
    if ckpt is not None:
        sim.checkpoint(str(ckpt), 1000000)
    return sim, body

def output_files(directory):
    found = {}
    for p in Path(directory).glob("*.vtkhdf"):
        m = re.fullmatch(r".*_([0-9]{10})\.vtkhdf", p.name)
        if m:
            found[int(m.group(1))] = p
    return dict(sorted(found.items()))

def ckpt_steps(root):
    steps = []
    for p in Path(root).iterdir():
        m = re.fullmatch(r"ckpt_([0-9]{12})", p.name)
        if m and p.is_dir():
            steps.append(int(m.group(1)))
    return sorted(steps)

def ckpt_dir(root, step):
    return Path(root) / f"ckpt_{step:012d}"

def build_output_dir(lb, name, env=False):
    env_dir = os.environ.get("TURBOLBM_BUILD_DIR") if env else None
    base = Path(env_dir) if env_dir else Path(lb.__file__).resolve().parents[2]
    d = base / "test-output" / name
    d.mkdir(parents=True, exist_ok=True)
    return d

def optional_plt():
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return None
    return plt

def savetxt_csv(path, header, rows, **kw):
    np.savetxt(path, np.asarray(rows, dtype=np.float64), delimiter=",", header=",".join(header), comments="", **kw)

def save_png(path, fig):
    import matplotlib.pyplot as plt
    fig.savefig(path, dpi=150, bbox_inches="tight", facecolor="white")
    plt.close(fig)

def channel(lb, device, shape=(24, 16, 12), radius=3.0, u_init=None):
    sim = lb.Simulation(shape=shape, lattice="D3Q19", collision=lb.SRT(viscosity=0.05), storage="f32", devices=device, health=False)
    for f in ("x-", "x+"):
        sim.boundary(f, lb.Periodic())
    for f in ("y-", "y+", "z-", "z+"):
        sim.boundary(f, lb.Wall())
    sim.add(lb.BodyForce((2e-5, 0.0, 0.0)))
    sim.geometry.add(lb.Sphere((9.0, 7.5, 5.5), radius))
    if u_init is not None:
        sim.init("u", u_init)
    return sim

def box(lb, device, collision, shape=(16, 12, 4), lattice="D3Q19"):
    return lb.Simulation(shape=shape, lattice=lattice, collision=collision, storage="f32", devices=device)
