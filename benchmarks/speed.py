"""Throughput benchmark: MLUPS (million lattice updates per second) of TurboLBM on a periodic box.

Usage:
    python benchmarks/speed.py [--device gpu] [--out benchmarks/results/speed.csv]
    python benchmarks/speed.py --device cpu --quick        # smoke test, tiny sizes

Each case builds a simulation, runs one untimed warm-up (kernel compilation), picks a step count so that a timed run lasts at least --min-time seconds, then times --runs runs. Cases that do not fit in device memory are recorded with a status and the reason.
"""
import argparse
import gc
import math
import statistics
import sys
import time

from common import add_common_args, default_out, device_info, import_lb, nvidia_smi_driver, write_csv

BYTES = {"f32": 4, "f16s": 2, "f16c": 2}
Q = {"D2Q9": 9, "D3Q19": 19, "D3Q27": 27}
NU = 0.05
U0 = 0.02
FIELDS = ["device", "driver", "platform", "lattice", "nx", "ny", "nz", "cells", "storage", "collision", "steps", "runs",
          "mlups_median", "mlups_min", "mlups_max", "spread_pct", "pop_traffic_GBs", "setup_s", "status", "note"]

def make_collision(lb, name):
    return {"trt": lambda: lb.TRT(viscosity=NU), "mrt": lambda: lb.MRT(preset="trt", viscosity=NU), "cumulant": lambda: lb.Cumulant(viscosity=NU)}[name]()

def case_list(args):
    sizes2d = [int(s) for s in args.sizes2d.split(",")]
    sizes3d = [int(s) for s in args.sizes3d.split(",")]
    cases = []
    for lattice, sizes in (("D2Q9", sizes2d), ("D3Q19", sizes3d), ("D3Q27", sizes3d)):
        if lattice in args.lattices.split(","):
            for n in sizes:
                for storage in args.storages.split(","):
                    cases.append((lattice, n, storage, "trt"))
    if not args.no_extra:
        n = int(args.extra_size)
        cases.append(("D3Q27", n, "f32", "cumulant"))
        cases.append(("D3Q19", n, "f32", "mrt"))
    return cases

def timed(sim, steps):
    t0 = time.perf_counter()
    sim.run(steps)
    return time.perf_counter() - t0

def run_case(lb, dev, lattice, n, storage, collision, args):
    row = {"device": dev["name"], "driver": dev["driver"], "platform": dev["platform"], "lattice": lattice, "storage": storage, "collision": collision}
    shape = (n, n, 1) if lattice == "D2Q9" else (n, n, n)
    row.update(nx=shape[0], ny=shape[1], nz=shape[2], cells=shape[0] * shape[1] * shape[2])
    sim = None
    try:
        t0 = time.perf_counter()
        sim = lb.Simulation(shape=shape, lattice=lattice, collision=make_collision(lb, collision), storage=storage, devices=args.device, health=not args.no_health)
        if lattice == "D2Q9":
            sim.init("u", f"{U0}*sin(2*pi*x/Nx)*cos(2*pi*y/Ny), -{U0}*cos(2*pi*x/Nx)*sin(2*pi*y/Ny)")
        else:
            sim.init("u", f"{U0}*sin(2*pi*x/Nx)*cos(2*pi*y/Ny), -{U0}*cos(2*pi*x/Nx)*sin(2*pi*y/Ny), 0")
        sim.finalize()
        sim.run(5)
        row["setup_s"] = round(time.perf_counter() - t0, 2)
        steps = 10
        while True:
            dt = timed(sim, steps)
            if dt >= 0.2 or steps >= 10 ** 7:
                break
            steps *= 2
        steps = max(1, math.ceil(steps * args.min_time * 1.15 / dt))
        timed(sim, steps)
        times = [timed(sim, steps) for _ in range(args.runs)]
    except Exception as e:
        row.update(status="skipped", note=f"{type(e).__name__}: {str(e).splitlines()[0][:200] if str(e) else ''}")
        return row
    finally:
        del sim
        gc.collect()
    mlups = [row["cells"] * steps / t / 1e6 for t in times]
    med = statistics.median(mlups)
    row.update(steps=steps, runs=len(times), mlups_median=round(med, 1), mlups_min=round(min(mlups), 1), mlups_max=round(max(mlups), 1),
               spread_pct=round(100 * (max(mlups) - min(mlups)) / med, 2), pop_traffic_GBs=round(med * 1e6 * 2 * Q[lattice] * BYTES[storage] / 1e9, 1),
               status="ok", note=f"min run {min(times):.2f} s")
    return row

def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_common_args(ap)
    ap.add_argument("--sizes2d", default="512,1024,2048,4096", help="D2Q9 edge lengths (cells per side)")
    ap.add_argument("--sizes3d", default="64,128,192,256", help="D3Q19 and D3Q27 edge lengths")
    ap.add_argument("--lattices", default="D2Q9,D3Q19,D3Q27")
    ap.add_argument("--storages", default="f32,f16s,f16c")
    ap.add_argument("--extra-size", default="128", help="edge length of the cumulant D3Q27 and MRT D3Q19 rows")
    ap.add_argument("--no-extra", action="store_true", help="skip the cumulant and MRT rows")
    ap.add_argument("--runs", type=int, default=5, help="timed runs per case")
    ap.add_argument("--min-time", type=float, default=2.0, help="minimum duration of a timed run in seconds")
    ap.add_argument("--no-health", action="store_true", help="disable the solver health check during the timed runs")
    args = ap.parse_args()
    if args.quick:
        args.sizes2d, args.sizes3d, args.extra_size, args.runs, args.min_time = "64,128", "16,32", "32", 2, 0.3
    lb = import_lb(args.build_dir)
    dev = device_info(lb, args.device)
    out = default_out(__file__, args)
    print(f"device: {dev['name']} driver {dev['driver']} platform {dev['platform']} (nvidia-smi: {nvidia_smi_driver()})", flush=True)
    rows = []
    for lattice, n, storage, collision in case_list(args):
        r = run_case(lb, dev, lattice, n, storage, collision, args)
        rows.append(r)
        write_csv(out, rows, FIELDS)
        print(f"{lattice} {n}^{2 if lattice == 'D2Q9' else 3} {storage} {collision}: " + (f"{r['mlups_median']} MLUPS (spread {r['spread_pct']} %, {r['steps']} steps)" if r["status"] == "ok" else f"{r['status']} {r['note']}"), flush=True)
    print(f"wrote {out}")
    return 0

if __name__ == "__main__":
    sys.exit(main())
