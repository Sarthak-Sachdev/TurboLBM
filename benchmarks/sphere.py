"""3D flow past a sphere (D3Q19) for the field visualisations.

Usage:
    python benchmarks/sphere.py [--device gpu] [--collision trt] [--storage f32] [--diameter 32] [--render]
    python benchmarks/sphere.py --device cpu --quick          # smoke test

Uniform inflow U on x-, pressure outlet on x+, periodic lateral faces, a sphere of diameter D (interpolated bounce-back) at x = --sphere-x D in a box of --box D (length, width, height). A small velocity bump behind the sphere breaks the symmetry. The force on the sphere is recorded every --sample-every steps (drag coefficient cd, lateral coefficients cy and cz) in sphere_force.csv. The run ends after --conv-times flow-through times D / U, or when a file named STOP appears in the dump directory. The last --snapshots velocity snapshots (one per --snap-every flow-through times, cropped around the wake) are written as sphere_snap_<step>.npz in the dump directory (benchmarks/fields by default). With --render the solver's own renderer also writes images of the Q-criterion surface coloured by |u| at the same times. When the lateral force oscillates, the Strouhal number St = f D / U is estimated from its zero crossings after the first half of the run.
"""
import argparse
import collections
import sys
import time
from pathlib import Path

import numpy as np

from common import RESULTS, add_common_args, device_info, import_lb, write_csv

def make_collision(lb, name, nu):
    return {"trt": lambda: lb.TRT(viscosity=nu), "mrt": lambda: lb.MRT(preset="trt", viscosity=nu), "cumulant": lambda: lb.Cumulant(viscosity=nu)}[name]()

def strouhal(t, y, D, U):
    """Frequency from the up-crossings of the mean of y (t in steps); (St, number of periods) or None."""
    y = y - y.mean()
    up = np.where((y[:-1] < 0) & (y[1:] >= 0))[0]
    if len(up) < 3:
        return None
    tc = t[up] - y[up] * (t[up + 1] - t[up]) / (y[up + 1] - y[up])
    period = float(np.mean(np.diff(tc)))
    return D / (U * period), len(up) - 1

def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_common_args(ap, out=False)
    ap.add_argument("--out-dir", default=str(RESULTS), help="directory for sphere_force.csv")
    ap.add_argument("--dump-fields", default=str(RESULTS.parent / "fields"), help="directory for the snapshots and the solver images")
    ap.add_argument("--re", type=float, default=300.0)
    ap.add_argument("--diameter", type=int, default=32, help="sphere diameter in cells")
    ap.add_argument("--velocity", type=float, default=0.05, help="inflow velocity in lattice units")
    ap.add_argument("--collision", default="trt", choices=["trt", "mrt", "cumulant"])
    ap.add_argument("--storage", default="f32", choices=["f32", "f16s", "f16c"])
    ap.add_argument("--box", default="14,8,8", help="box length, width and height in diameters")
    ap.add_argument("--sphere-x", type=float, default=3.0, help="sphere centre from the inlet, in diameters")
    ap.add_argument("--conv-times", type=float, default=200.0, help="maximum run length in flow-through times D / U")
    ap.add_argument("--sample-every", type=int, default=80, help="force sampling interval in steps")
    ap.add_argument("--snapshots", type=int, default=8, help="number of snapshots kept")
    ap.add_argument("--snap-every", type=float, default=2.0, help="snapshot interval in flow-through times")
    ap.add_argument("--q-level", type=float, default=0.01, help="Q-criterion level of the solver image in units of (U / D)^2")
    ap.add_argument("--render", action="store_true", help="also write images with the solver's own renderer")
    args = ap.parse_args()
    if args.quick:
        args.diameter, args.conv_times, args.box, args.snapshots = 8, 6.0, "10,4,4", 2
    lb = import_lb(args.build_dir)
    dev = device_info(lb, args.device)
    D, U = args.diameter, args.velocity
    nu = U * D / args.re
    bl, bw, bh = (float(v) for v in args.box.split(","))
    nx, ny, nz = int(bl * D), int(bw * D), int(bh * D)
    cx, cy, cz = args.sphere_x * D, ny / 2.0, nz / 2.0
    tconv = int(round(D / U))
    total = int(round(args.conv_times * tconv))
    snap_every = int(round(args.snap_every * tconv))
    dump, out = Path(args.dump_fields), Path(args.out_dir)
    dump.mkdir(parents=True, exist_ok=True)
    print(f"device: {dev['name']} driver {dev['driver']}; {nx}x{ny}x{nz} cells, {args.collision} {args.storage}, nu = {nu:.5f}, up to {total} steps", flush=True)

    sim = lb.Simulation(shape=(nx, ny, nz), lattice="D3Q19", collision=make_collision(lb, args.collision, nu), storage=args.storage, devices=args.device)
    sim.boundary("x-", lb.VelocityInlet((U, 0.0, 0.0)))
    sim.boundary("x+", lb.PressureOutlet(1.0))
    for face in ("y-", "y+", "z-", "z+"):
        sim.boundary(face, lb.Periodic())
    body = sim.geometry.add(lb.Sphere((cx, cy, cz), D / 2.0), kind="wall", force=True, interpolated=True)
    bump = f"{0.05 * U}*exp(-(({1.0 / D})*({1.0 / D})*((x-{cx + 1.5 * D})*(x-{cx + 1.5 * D}) + (y-{cy})*(y-{cy}) + (z-{cz})*(z-{cz}))))"
    sim.init("u", f"{U}, {bump}, 0")
    if args.render:
        qv = args.q_level * (U / D) ** 2
        cams = [lb.Camera("oblique", (cx + 5.5 * D, cy - 9.5 * D, cz + 4.5 * D), (cx + 5.5 * D, cy, cz), up=(0, 0, 1), fov=45.0),
                lb.Camera("side", (cx + 5.5 * D, cy - 11.0 * D, cz), (cx + 5.5 * D, cy, cz), up=(0, 0, 1), fov=45.0)]
        sim.output.add(lb.Images(str(dump), snap_every, cams, name="sphere", size=(1200, 600), mode="raster", q_criterion=lb.QCriterion(value=qv, range=(0.0, 1.6 * U), colormap="viridis"), walls=False, smooth_bodies=True))
    sim.finalize()
    area = np.pi * D * D / 4.0
    norm = 0.5 * U * U * area
    x0, x1 = int(cx - 1.5 * D), min(nx, int(cx + 10.0 * D))
    y0, y1, z0, z1 = max(0, int(cy - 3.0 * D)), min(ny, int(cy + 3.0 * D)), max(0, int(cz - 3.0 * D)), min(nz, int(cz + 3.0 * D))
    ring = collections.deque(maxlen=args.snapshots)
    fields = ["step", "t_over_D_over_U", "cd", "cy", "cz"]
    t0 = time.perf_counter()
    rows = []
    stopped = False
    try:
        while sim.time < total:
            sim.run(args.sample_every)
            f = sim.forces(body)["force"]
            rows.append({"step": sim.time, "t_over_D_over_U": sim.time / tconv, "cd": float(f[0]) / norm, "cy": float(f[1]) / norm, "cz": float(f[2]) / norm})
            if sim.time % snap_every < args.sample_every:
                u = np.asarray(sim.fields["u"].host())[x0:x1, y0:y1, z0:z1]
                ring.append((sim.time, u.copy()))
                print(f"step {sim.time} (t = {sim.time / tconv:.1f} D/U): cd {rows[-1]['cd']:.4f} cy {rows[-1]['cy']:+.4f} cz {rows[-1]['cz']:+.4f}  [{time.perf_counter() - t0:.0f} s]", flush=True)
                write_csv(out / "sphere_force.csv", rows, fields)
                if (dump / "STOP").exists():
                    stopped = True
                    break
    except lb.NumericalError as e:
        print(f"UNSTABLE at step {sim.time}: {str(e)[:200]}", flush=True)
        write_csv(out / "sphere_force.csv", rows, fields)
        return 2
    for step, u in ring:
        np.savez_compressed(dump / f"sphere_snap_{step:08d}.npz", u=u, D=D, U=U, nu=nu, Re=args.re, step=step, center=np.array([cx - x0, cy - y0, cz - z0]))
    write_csv(out / "sphere_force.csv", rows, fields)
    t = np.array([r["step"] for r in rows], dtype=float)
    late = t > 0.5 * t[-1]
    cdm = np.array([r["cd"] for r in rows])[late]
    print(f"stopped by STOP file: {stopped}; steps {sim.time}; mean cd over the second half {cdm.mean():.4f} (min {cdm.min():.4f}, max {cdm.max():.4f}; informational)")
    for name in ("cy", "cz"):
        v = np.array([r[name] for r in rows])[late]
        st = strouhal(t[late], v, D, U)
        print(f"{name}: mean {v.mean():+.4f}, peak-to-peak {np.ptp(v):.4f}" + (f", St = {st[0]:.4f} from {st[1]} periods" if st else ", no oscillation found"))
    print(f"warnings: {sim.warnings()}")
    return 0

if __name__ == "__main__":
    sys.exit(main())
