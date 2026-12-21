"""3D accuracy benchmarks: body-force-driven square duct and decaying ABC (Beltrami) flow, both against exact solutions.

Usage:
    python benchmarks/accuracy_3d.py [--device gpu] [--out-dir benchmarks/results]
    python benchmarks/accuracy_3d.py --device cpu --quick     # smoke test

Duct (D3Q19, TRT, f32): flow along x (periodic, 8 cells) in a square duct of side a = N cells, walls on the four lateral faces (one layer of wall cells; the wall lies half a cell from the first fluid cell). Constant acceleration F. The exact solution of nu laplacian(u) = -F with u = 0 on the walls, with y and z measured from the duct centre, is
    u = 4 F a^2 / (nu pi^3) * sum over odd n of [1 - cosh(n pi z / a) / cosh(n pi / 2)] sin(n pi (y / a + 1/2)) / n^3
(Fourier sine series in y of the constant right-hand side, solved in z). F is scaled as 1/N^2 so that the peak velocity stays at --umax. The run lasts --settle times the slowest viscous decay time a^2 / (2 pi^2 nu), after which the remaining transient is below 1e-6 of the final velocity; the change of u over the last 1000 steps is reported. The error is the relative L2 norm over all fluid cells of one cross-section.

ABC flow (D3Q19, TRT, f32): u = U (sin kz + cos ky, sin kx + cos kz, sin ky + cos kx) exp(-nu k^2 t), k = 2 pi / N, in a periodic N^3 box. The field is a Beltrami field (curl u = k u), so (u . grad) u is a pure gradient and the field is an exact solution of the incompressible Navier-Stokes equations for any amplitude, with pressure p = -(|u|^2 - 3 U^2 exp(-2 nu k^2 t)) / 2 up to the decay factor. nu = 1/(2 pi^2) and N^2/2 steps (nu k^2 t = 1), U = U32 * 32 / N (diffusive scaling). The error is the relative L2 norm of the velocity difference.

Writes duct.csv, duct_profiles.csv, duct_analytic.csv and abc3d.csv. With --dump-fields DIR it also saves the final fields as NPZ files.
"""
import argparse
import sys
from pathlib import Path

import numpy as np

from common import add_common_args, device_info, import_lb, observed_orders, RESULTS, write_csv

CHUNK = 1000
NMAX = 199

def duct_exact(a, y, z, S):
    """Exact duct velocity for nu laplacian(u) = -F, S = F / nu; y and z in cells from the centre, side a."""
    y, z = np.asarray(y, float), np.asarray(z, float)
    u = np.zeros(np.broadcast(y, z).shape)
    for n in range(1, NMAX + 1, 2):
        ratio = (np.exp(n * np.pi * (z / a - 0.5)) + np.exp(-n * np.pi * (z / a + 0.5))) / (1.0 + np.exp(-n * np.pi))
        u += (1.0 - ratio) * np.sin(n * np.pi * (y / a + 0.5)) / n ** 3
    return 4.0 * S * a * a / np.pi ** 3 * u

def duct(lb, device, N, nu, umax, settle, tol, lattice, dump=None):
    c0 = float(duct_exact(1.0, 0.0, 0.0, 1.0))
    F = umax * nu / (c0 * N * N)
    sim = lb.Simulation(shape=(8, N + 2, N + 2), lattice=lattice, collision=lb.TRT(viscosity=nu), storage="f32", devices=device)
    for face in ("y-", "y+", "z-", "z+"):
        sim.boundary(face, lb.Wall())
    sim.add(lb.BodyForce((F, 0.0, 0.0)))
    sim.finalize()
    tau = N * N / (2 * np.pi ** 2 * nu)
    total = max(3, int(np.ceil(settle * tau / CHUNK))) * CHUNK
    prev = np.zeros((N, N))
    change = np.inf
    while sim.time < total:
        sim.run(CHUNK)
        u = np.asarray(sim.fields["u"].host(), dtype=np.float64)
        cur = u[4, 1:N + 1, 1:N + 1, 0]
        change = float(np.abs(cur - prev).max()) / umax
        prev = cur
    converged = change < tol
    c = np.arange(1, N + 1) - 0.5 - N / 2.0
    ue = duct_exact(N, c[:, None], c[None, :], F / nu)
    err = float(np.sqrt(np.sum((cur - ue) ** 2) / np.sum(ue ** 2)))
    h = N // 2
    prof = 0.5 * (u[4, 1:N + 1, h, 0] + u[4, 1:N + 1, h + 1, 0]) / ue.max()
    if dump is not None:
        np.savez_compressed(dump / f"duct_n{N}.npz", u_sim=cur.astype(np.float32), u_exact=ue.astype(np.float32), N=N, umax=float(ue.max()))
    row = {"N": N, "viscosity": nu, "force": F, "umax_exact": float(ue.max()), "steps": sim.time, "converged": converged, "last_change": change,
           "error_l2": err, "settle_taus": settle, "error_max_rel": float(np.abs(cur - ue).max() / ue.max()), "flux_ratio": float(cur.sum() / ue.sum()),
           "x_uniformity": float(np.ptp(u[:, 1:N + 1, 1:N + 1, 0], axis=0).max() / ue.max()), "warnings": len(sim.warnings())}
    return row, [{"N": N, "y_over_a": float(a), "u_num": float(b), "u_exact": float(d)} for a, b, d in zip(c / N, prof, 0.5 * (ue[:, h - 1] + ue[:, h]) / ue.max())]

def abc(lb, device, N, u32, nu, lattice, dump=None):
    steps = N * N // 2
    U = u32 * 32.0 / N
    k = 2 * np.pi / N
    ux = f"{U}*(sin({k}*z) + cos({k}*y))"
    uy = f"{U}*(sin({k}*x) + cos({k}*z))"
    uz = f"{U}*(sin({k}*y) + cos({k}*x))"
    sim = lb.Simulation(shape=(N, N, N), lattice=lattice, collision=lb.TRT(viscosity=nu), storage="f32", devices=device)
    sim.init("u", f"{ux}, {uy}, {uz}")
    sim.init("rho", f"1 - 1.5*(({ux})*({ux}) + ({uy})*({uy}) + ({uz})*({uz}) - {3 * U * U})")
    sim.finalize()
    g = np.arange(N, dtype=np.float64)
    x, y, z = np.meshgrid(g, g, g, indexing="ij")
    u0 = np.stack([U * (np.sin(k * z) + np.cos(k * y)), U * (np.sin(k * x) + np.cos(k * z)), U * (np.sin(k * y) + np.cos(k * x))], axis=-1)

    def err(t):
        ue = u0 * np.exp(-nu * k * k * t)
        u = np.asarray(sim.fields["u"].host(), dtype=np.float64)
        return float(np.sqrt(np.sum((u - ue) ** 2) / np.sum(ue ** 2)))

    e0 = err(0)
    sim.run(steps)
    if dump is not None:
        np.savez_compressed(dump / f"abc_n{N}.npz", u=np.asarray(sim.fields["u"].host()), N=N, U=U, nu=nu, steps=sim.time)
    return {"N": N, "viscosity": nu, "U": U, "steps": sim.time, "decay_factor": float(np.exp(-nu * k * k * sim.time)), "error_t0": e0, "error_l2": err(sim.time)}

def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_common_args(ap, out=False)
    ap.add_argument("--out-dir", default=str(RESULTS), help="directory for the CSV files")
    ap.add_argument("--dump-fields", default=None, help="directory for NPZ dumps of the final fields (used by plot_fields.py)")
    ap.add_argument("--lattice", default="D3Q19", choices=["D3Q19", "D3Q27"])
    ap.add_argument("--duct-n", default="8,12,16,24,32", help="duct side lengths in cells (finer grids are limited by f32 round-off)")
    ap.add_argument("--duct-nu", type=float, default=0.1)
    ap.add_argument("--umax", type=float, default=0.02, help="peak duct velocity in lattice units")
    ap.add_argument("--settle", type=float, default=15.0, help="run time in units of the slowest viscous decay time a^2 / (2 pi^2 nu)")
    ap.add_argument("--tol", type=float, default=1e-5, help="reported as converged when the change of u over the last 1000 steps, divided by the peak velocity, is below this")
    ap.add_argument("--abc-n", default="16,32,64,128", help="ABC flow edge lengths")
    ap.add_argument("--abc-u32", type=float, default=0.01, help="ABC amplitude U at N = 32 (scales as 1/N)")
    args = ap.parse_args()
    if args.quick:
        args.duct_n, args.abc_n = "8,16,24", "8,16,32"
    lb = import_lb(args.build_dir)
    dev = device_info(lb, args.device)
    out = Path(args.out_dir)
    dump = Path(args.dump_fields) if args.dump_fields else None
    if dump is not None:
        dump.mkdir(parents=True, exist_ok=True)
    tag = {"device": dev["name"], "driver": dev["driver"], "platform": dev["platform"], "lattice": args.lattice}
    print(f"device: {dev['name']} driver {dev['driver']} ({dev['platform']})", flush=True)

    rows, profs = [], []
    for n in (int(s) for s in args.duct_n.split(",")):
        r, p = duct(lb, args.device, n, args.duct_nu, args.umax, args.settle, args.tol, args.lattice, dump)
        rows.append(r)
        profs += p
        print(f"duct N={n}: {r['steps']} steps, converged={r['converged']}, L2 error {r['error_l2']:.3e}, flux ratio {r['flux_ratio']:.5f}", flush=True)
    pair, fit = observed_orders([r["N"] for r in rows], [r["error_l2"] for r in rows])
    for r, p in zip(rows, pair):
        r.update(order_pairwise=p, order_fit=fit, **tag)
    print(f"duct fitted order {fit:.3f}")
    write_csv(out / "duct.csv", rows, ["device", "driver", "platform", "lattice", "N", "viscosity", "force", "umax_exact", "steps", "converged", "last_change", "settle_taus", "error_l2", "error_max_rel", "flux_ratio", "x_uniformity", "order_pairwise", "order_fit", "warnings"])
    write_csv(out / "duct_profiles.csv", profs, ["N", "y_over_a", "u_num", "u_exact"])
    yy = np.linspace(-0.5, 0.5, 201)
    ue = duct_exact(1.0, yy, 0.0, 1.0)
    write_csv(out / "duct_analytic.csv", [{"y_over_a": float(a), "u_exact": float(b / ue.max())} for a, b in zip(yy, ue)], ["y_over_a", "u_exact"])

    nu = 1.0 / (2 * np.pi ** 2)
    rows = [abc(lb, args.device, int(n), args.abc_u32, nu, args.lattice, dump) for n in args.abc_n.split(",")]
    pair, fit = observed_orders([r["N"] for r in rows], [r["error_l2"] for r in rows])
    for r, p in zip(rows, pair):
        r.update(order_pairwise=p, order_fit=fit, **tag)
        print(f"ABC N={r['N']}: error {r['error_l2']:.3e} (t=0: {r['error_t0']:.1e}), order {p}", flush=True)
    print(f"ABC fitted order {fit:.3f}")
    write_csv(out / "abc3d.csv", rows, ["device", "driver", "platform", "lattice", "N", "viscosity", "U", "steps", "decay_factor", "error_t0", "error_l2", "order_pairwise", "order_fit"])
    return 0

if __name__ == "__main__":
    sys.exit(main())
