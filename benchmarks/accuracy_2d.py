"""2D accuracy benchmarks: lid-driven cavity against Ghia et al. (1982) and Taylor-Green vortex decay against the analytic solution.

Usage:
    python benchmarks/accuracy_2d.py [--device gpu] [--out-dir benchmarks/results]
    python benchmarks/accuracy_2d.py --device cpu --quick     # smoke test

Cavity (D2Q9, TRT, f32): square cavity of N x N fluid cells enclosed by one layer of wall cells, lid velocity --lid on the top wall, nu = lid N / Re. The run is steady when the largest change of u over 1000 steps drops below --tol times the lid velocity. The centre-line profiles are interpolated linearly to the Ghia sample positions; the deviation is in units of the lid velocity.

Taylor-Green (D2Q9, TRT, f32): u = -U cos(kx) sin(ky) e^(-2 nu k^2 t), v = U sin(kx) cos(ky) e^(-2 nu k^2 t), p = -(U^2/4)(cos 2kx + cos 2ky) e^(-4 nu k^2 t), k = 2 pi / N, in a periodic N x N box with nu = 1/(2 pi^2) and N^2/4 steps (so 2 nu k^2 t = 1) and U = U32 * 32 / N (diffusive scaling). The error is the relative L2 norm of the velocity difference to the analytic solution.

Writes cavity_summary.csv, cavity_ghia.csv, cavity_centrelines.csv and tgv2d.csv. With --dump-fields DIR it also saves the final fields as NPZ files.
"""
import argparse
import sys
from pathlib import Path
import time

import numpy as np

from common import add_common_args, device_info, import_lb, load_ghia, observed_orders, RESULTS, write_csv

CHUNK = 1000

def cavity(lb, device, ghia, Re, N, lid, tol, max_steps, dump=None):
    nu = lid * N / Re
    sim = lb.Simulation(shape=(N + 2, N + 2, 1), lattice="D2Q9", collision=lb.TRT(viscosity=nu), storage="f32", devices=device)
    for face in ("x-", "x+", "y-"):
        sim.boundary(face, lb.Wall())
    sim.boundary("y+", lb.MovingWall((lid, 0.0)))
    sim.finalize()
    prev = np.asarray(sim.fields["u"].host())[1:N + 1, 1:N + 1, 0, :]
    t0 = time.perf_counter()
    change, converged = np.inf, False
    while sim.time < max_steps:
        sim.run(CHUNK)
        u = np.asarray(sim.fields["u"].host(), dtype=np.float64)
        cur = u[1:N + 1, 1:N + 1, 0, :]
        change = float(np.abs(cur - prev).max()) / lid
        prev = cur
        if change < tol:
            converged = True
            break
    wall = time.perf_counter() - t0
    h = N // 2
    c = (np.arange(1, N + 1) - 0.5) / N
    u_line = 0.5 * (u[h, 1:N + 1, 0, 0] + u[h + 1, 1:N + 1, 0, 0]) / lid
    v_line = 0.5 * (u[1:N + 1, h, 0, 1] + u[1:N + 1, h + 1, 0, 1]) / lid
    gy, gx = np.asarray(ghia.GHIA_Y), np.asarray(ghia.GHIA_X)
    gu, gv = np.asarray(ghia.GHIA_U[Re]), np.asarray(ghia.GHIA_V[Re])
    u_i, v_i = np.interp(gy, c, u_line), np.interp(gx, c, v_line)
    summary = {"Re": Re, "N": N, "lid_velocity": lid, "viscosity": nu, "steps": sim.time, "converged": converged, "last_change": change, "wall_s": round(wall, 1),
               "max_dev_u": float(np.abs(u_i - gu).max()), "max_dev_v": float(np.abs(v_i - gv).max()),
               "rms_dev": float(np.sqrt(np.mean(np.concatenate([(u_i - gu) ** 2, (v_i - gv) ** 2])))),
               "warnings": len(sim.warnings())}
    summary["max_dev"] = max(summary["max_dev_u"], summary["max_dev_v"])
    if dump is not None:
        np.savez_compressed(dump / f"cavity_re{Re}_n{N}.npz", u=(u[1:N + 1, 1:N + 1, 0, :] / lid).astype(np.float32), Re=Re, N=N, lid=lid, steps=sim.time)
    pts = [{"Re": Re, "N": N, "kind": "u(y)", "coord": a, "ghia": b, "turbolbm": s, "diff": s - b} for a, b, s in zip(gy, gu, u_i)]
    pts += [{"Re": Re, "N": N, "kind": "v(x)", "coord": a, "ghia": b, "turbolbm": s, "diff": s - b} for a, b, s in zip(gx, gv, v_i)]
    lines = [{"Re": Re, "N": N, "coord": float(a), "u_line": float(b), "v_line": float(d)} for a, b, d in zip(c, u_line, v_line)]
    return summary, pts, lines

def tgv(lb, device, N, u32, nu, dump=None):
    steps = N * N // 4
    U = u32 * 32.0 / N
    k = 2 * np.pi / N
    sim = lb.Simulation(shape=(N, N, 1), lattice="D2Q9", collision=lb.TRT(viscosity=nu), storage="f32", devices=device)
    sim.init("u", f"-{U}*cos({k}*x)*sin({k}*y), {U}*sin({k}*x)*cos({k}*y)")
    sim.init("rho", f"1 - {0.75 * U * U}*(cos(2*{k}*x) + cos(2*{k}*y))")
    sim.finalize()
    x, y = np.meshgrid(np.arange(N), np.arange(N), indexing="ij")

    def exact(t):
        f = np.exp(-2 * nu * k * k * t)
        return np.stack([-U * np.cos(k * x) * np.sin(k * y) * f, U * np.sin(k * x) * np.cos(k * y) * f], axis=-1)

    def err(t):
        u = np.asarray(sim.fields["u"].host(), dtype=np.float64)[:, :, 0, :]
        ue = exact(t)
        return float(np.sqrt(np.sum((u - ue) ** 2) / np.sum(ue ** 2)))

    e0 = err(0)
    sim.run(steps)
    if dump is not None:
        np.savez_compressed(dump / f"tgv2d_n{N}.npz", u_sim=np.asarray(sim.fields["u"].host())[:, :, 0, :], u_exact=exact(sim.time).astype(np.float32), N=N, U=U, nu=nu, steps=sim.time)
    return {"N": N, "viscosity": nu, "U": U, "steps": sim.time, "error_t0": e0, "error_l2": err(sim.time), "decay_factor": float(np.exp(-2 * nu * k * k * sim.time))}

def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_common_args(ap, out=False)
    ap.add_argument("--out-dir", default=str(RESULTS), help="directory for the CSV files")
    ap.add_argument("--cavity-n100", default="64,128,256", help="cavity edge lengths for Re = 100")
    ap.add_argument("--cavity-n1000", default="128,256,512", help="cavity edge lengths for Re = 1000")
    ap.add_argument("--dump-fields", default=None, help="directory for NPZ dumps of the final fields (used by plot_fields.py)")
    ap.add_argument("--lid", type=float, default=0.1, help="lid velocity in lattice units")
    ap.add_argument("--tol", type=float, default=1e-5, help="steady-state criterion: max change of u over 1000 steps divided by the lid velocity")
    ap.add_argument("--max-steps", type=int, default=600000)
    ap.add_argument("--tgv-n", default="16,32,64,128", help="Taylor-Green edge lengths")
    ap.add_argument("--tgv-u32", type=float, default=0.025, help="Taylor-Green velocity amplitude at N = 32 (scales as 1/N)")
    args = ap.parse_args()
    if args.quick:
        args.cavity_n100, args.cavity_n1000, args.tgv_n, args.max_steps = "16,32", "128", "16,32,64", 150000
    lb = import_lb(args.build_dir)
    dev = device_info(lb, args.device)
    ghia = load_ghia()
    out = Path(args.out_dir)
    dump = Path(args.dump_fields) if args.dump_fields else None
    if dump is not None:
        dump.mkdir(parents=True, exist_ok=True)
    tag = {"device": dev["name"], "driver": dev["driver"], "platform": dev["platform"]}
    print(f"device: {dev['name']} driver {dev['driver']} ({dev['platform']})", flush=True)

    summ, pts, lines = [], [], []
    for Re, ns in ((100, args.cavity_n100), (1000, args.cavity_n1000)):
        for N in (int(s) for s in ns.split(",")):
            try:
                s, p, l = cavity(lb, args.device, ghia, Re, N, args.lid, args.tol, args.max_steps, dump)
            except lb.NumericalError as e:
                print(f"cavity Re={Re} N={N}: failed: {e}", flush=True)
                summ.append({**tag, "Re": Re, "N": N, "lid_velocity": args.lid, "viscosity": args.lid * N / Re, "converged": False, "note": f"NumericalError: {str(e)[:120]}"})
                continue
            summ.append({**tag, **s})
            pts += p
            lines += l
            print(f"cavity Re={Re} N={N}: {s['steps']} steps, converged={s['converged']}, max deviation {s['max_dev']:.5f} (u {s['max_dev_u']:.5f}, v {s['max_dev_v']:.5f}), {s['wall_s']} s", flush=True)
    write_csv(out / "cavity_summary.csv", summ, ["device", "driver", "platform", "Re", "N", "lid_velocity", "viscosity", "steps", "converged", "last_change", "wall_s", "max_dev_u", "max_dev_v", "max_dev", "rms_dev", "warnings", "note"])
    write_csv(out / "cavity_ghia.csv", pts, ["Re", "N", "kind", "coord", "ghia", "turbolbm", "diff"])
    write_csv(out / "cavity_centrelines.csv", lines, ["Re", "N", "coord", "u_line", "v_line"])

    nu = 1.0 / (2 * np.pi ** 2)
    rows = [tgv(lb, args.device, int(n), args.tgv_u32, nu, dump) for n in args.tgv_n.split(",")]
    pair, fit = observed_orders([r["N"] for r in rows], [r["error_l2"] for r in rows])
    for r, p in zip(rows, pair):
        r.update(order_pairwise=p, order_fit=fit, **tag)
        print(f"TGV N={r['N']}: error {r['error_l2']:.3e} (t=0: {r['error_t0']:.1e}), order {p}", flush=True)
    print(f"TGV fitted order {fit:.3f}")
    write_csv(out / "tgv2d.csv", rows, ["device", "driver", "platform", "N", "viscosity", "U", "steps", "decay_factor", "error_t0", "error_l2", "order_pairwise", "order_fit"])
    return 0

if __name__ == "__main__":
    sys.exit(main())
