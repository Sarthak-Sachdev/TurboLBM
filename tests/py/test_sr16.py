from functools import partial

import numpy as np
from pyhelpers import build_output_dir

NY, STEPS, EVERY, A0 = 256, 5000, 250, 0.02

def amplitude(u):
    ux = np.asarray(u[..., 0, 0], dtype=np.float64)
    y = np.arange(ux.shape[1])
    return 2.0 * np.mean(ux * np.sin(2.0 * np.pi * y / ux.shape[1])[None, :])

def mass(s):
    return float(np.sum(np.asarray(s.fields["rho"].host(), dtype=np.float64)))

def decay(lb, device, collision, storage, steps=STEPS, every=EVERY):
    s = lb.Simulation(shape=(4, NY, 1), lattice="D2Q9", collision=collision, storage=storage, devices=device)
    s.init("u", f"{A0}*sin(2*pi*y/Ny), 0")
    s.run(1)
    a0, m0 = amplitude(s.fields["u"].host()), mass(s)
    ratios = [1.0]
    for _ in range(steps // every):
        s.run(every)
        ratios.append(amplitude(s.fields["u"].host()) / a0)
    return np.array(ratios), (mass(s) - m0) / m0

out_dir = partial(build_output_dir, name="sr1")

def write(lb, name, curves):
    d = out_dir(lb)
    t = 1 + EVERY * np.arange(len(next(iter(curves.values()))))
    np.savetxt(d / f"{name}.csv", np.column_stack([t] + list(curves.values())), delimiter=",", header="step," + ",".join(curves), comments="")
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return
    fig, ax = plt.subplots(figsize=(6, 4), constrained_layout=True)
    for k, v in curves.items():
        ax.plot(t, v, label=k, linestyle="--" if k.endswith("_sr") else "-")
    ax.set_xlabel("step")
    ax.set_ylabel("a(t) / a(1)")
    ax.set_title(f"{name}: D2Q9 4 x {NY} shear wave")
    ax.grid(True, alpha=0.3)
    ax.legend(loc="lower left", framealpha=0.9)
    fig.savefig(d / f"{name}.png", dpi=150, bbox_inches="tight", facecolor="white")
    plt.close(fig)

MASS_TOL = 3e-5

def check_sr_follows_f32(curves, results):
    rate32 = np.log(curves["f32"][-1])
    for st in ("f16s_sr", "f16c_sr"):
        assert abs(np.log(curves[st][-1]) / rate32 - 1.0) < 0.02, (st, curves[st][-1], curves["f32"][-1])
        assert abs(results[st][1]) < MASS_TOL, (st, results[st][1])

def test_srt_tau1_shear_decay_frozen_without_sr_and_f32_like_with_sr(lb, device):
    results = {st: decay(lb, device, lb.SRT(viscosity=1.0 / 6.0), st) for st in ("f32", "f16s", "f16s_sr", "f16c", "f16c_sr")}
    curves = {st: r[0] for st, r in results.items()}
    write(lb, "srt_tau1_shear_decay", curves)
    assert 0.55 < curves["f32"][-1] < 0.65
    assert curves["f16s"][-1] > 0.999
    check_sr_follows_f32(curves, results)

def test_rr_shear_decay_with_sr_follows_f32(lb, device):
    results = {st: decay(lb, device, lb.Regularised(0.05, sigma=1), st) for st in ("f32", "f16s_sr", "f16c_sr")}
    curves = {st: r[0] for st, r in results.items()}
    write(lb, "rr_shear_decay", curves)
    assert curves["f32"][-1] < 0.9
    check_sr_follows_f32(curves, results)
