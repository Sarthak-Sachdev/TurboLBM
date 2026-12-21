"""3D flow past a sphere (D3Q19, cumulant, f32) for the field visualisations.

Usage:
    python benchmarks/sphere.py [--device gpu] [--dump-fields benchmarks/fields] [--render]
    python benchmarks/sphere.py --device cpu --quick          # smoke test

Uniform inflow U on x-, pressure outlet on x+, periodic lateral faces, a sphere of diameter D (interpolated bounce-back) at x = 3 D in a box of 16 D x 6 D x 6 D. A small velocity bump behind the sphere breaks the symmetry. After --conv-times flow-through times of D / U the velocity field is saved as NPZ (sphere_re<Re>.npz) and the drag coefficient is averaged over the last --avg-times; the history is written to sphere_cd.csv. With --render the solver's own renderer writes an image of the Q-criterion surface coloured by |u| into the dump directory.
"""
import argparse
import sys
from pathlib import Path

import numpy as np

from common import RESULTS, add_common_args, device_info, import_lb, write_csv

def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_common_args(ap, out=False)
    ap.add_argument("--out-dir", default=str(RESULTS), help="directory for sphere_cd.csv")
    ap.add_argument("--dump-fields", default=str(RESULTS.parent / "fields"), help="directory for the NPZ dump and the solver images")
    ap.add_argument("--re", type=float, default=300.0)
    ap.add_argument("--diameter", type=int, default=24, help="sphere diameter in cells")
    ap.add_argument("--velocity", type=float, default=0.05, help="inflow velocity in lattice units")
    ap.add_argument("--conv-times", type=float, default=100.0, help="run length in flow-through times D / U")
    ap.add_argument("--avg-times", type=float, default=40.0, help="drag averaging window in flow-through times")
    ap.add_argument("--q-level", type=float, default=0.01, help="Q-criterion level of the solver image in units of (U / D)^2")
    ap.add_argument("--render", action="store_true", help="also write an image with the solver's own renderer")
    args = ap.parse_args()
    if args.quick:
        args.diameter, args.conv_times, args.avg_times = 8, 10.0, 4.0
    lb = import_lb(args.build_dir)
    dev = device_info(lb, args.device)
    D, U = args.diameter, args.velocity
    nu = U * D / args.re
    nx, ny, nz = 16 * D, 6 * D, 6 * D
    cx, cy, cz = 3.0 * D, ny / 2.0, nz / 2.0
    tconv = int(round(D / U))
    total = int(round(args.conv_times * tconv))
    dump, out = Path(args.dump_fields), Path(args.out_dir)
    dump.mkdir(parents=True, exist_ok=True)
    print(f"device: {dev['name']} driver {dev['driver']}; {nx}x{ny}x{nz} cells, nu = {nu:.5f}, {total} steps", flush=True)

    sim = lb.Simulation(shape=(nx, ny, nz), lattice="D3Q19", collision=lb.Cumulant(viscosity=nu), storage="f32", devices=args.device)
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
        sim.output.add(lb.Images(str(dump), total, cams, name="sphere", size=(1200, 600), mode="raster", q_criterion=lb.QCriterion(value=qv, range=(0.0, 1.6 * U), colormap="viridis"), walls=False, smooth_bodies=True))
    sim.finalize()
    area = np.pi * D * D / 4.0
    rows = []
    while sim.time < total:
        sim.run(tconv)
        f = sim.forces(body)["force"]
        rows.append({"t_over_D_over_U": sim.time / tconv, "cd": float(f[0]) / (0.5 * U * U * area), "cy": float(f[1]) / (0.5 * U * U * area), "cz": float(f[2]) / (0.5 * U * U * area)})
    window = [r["cd"] for r in rows if r["t_over_D_over_U"] > args.conv_times - args.avg_times]
    print(f"drag coefficient, mean over the last {args.avg_times:g} flow-through times: {np.mean(window):.4f} (min {min(window):.4f}, max {max(window):.4f}; informational)", flush=True)
    u = np.asarray(sim.fields["u"].host())
    np.savez_compressed(dump / f"sphere_re{int(args.re)}.npz", u=u, D=D, U=U, nu=nu, Re=args.re, center=np.array([cx, cy, cz]), steps=sim.time)
    write_csv(out / "sphere_cd.csv", rows, ["t_over_D_over_U", "cd", "cy", "cz"])
    print(f"max |u| {np.sqrt((u ** 2).sum(-1)).max():.4f}; warnings: {sim.warnings()}")
    return 0

if __name__ == "__main__":
    sys.exit(main())
