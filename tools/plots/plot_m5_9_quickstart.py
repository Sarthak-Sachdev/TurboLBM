import csv
import glob
import os
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))

def read_csv(path):
    with open(path, newline="") as fh:
        rows = list(csv.DictReader(fh))
    return {k: np.array([float(r[k]) for r in rows]) for k in rows[0]}

def plot(folder):
    main, prof = os.path.join(folder, "m5_9_quickstart.csv"), os.path.join(folder, "m5_9_quickstart_profile.csv")
    if not (os.path.exists(main) and os.path.exists(prof)):
        return False
    d, p = read_csv(main), read_csv(prof)
    step = d["step"]
    m0 = d["mass"][0]
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.6), constrained_layout=True)
    ax = axes[0]
    ax.plot(step, (d["mass"] - m0) / m0, "o-", ms=3, color="black", label="M_tot (exact, FS-34)")
    ax.plot(step, (d["fluid_mass"] - d["fluid_mass"][0]) / m0, "s--", ms=3, color="tab:blue", label="fluid mass (sum of phi rho)")
    nfi = d["n_f"] + d["n_i"]
    bound = 150.0 * 2.0 ** -24 * np.sqrt(np.maximum(step, 100.0) * nfi) / m0
    ax.fill_between(step, -bound, bound, color="0.88", label="bound D(t) <= 150 (11.1 a)")
    ax.set_xlabel("step")
    ax.set_ylabel("(M(t) - M(0)) / M(0)")
    ax.set_title("(a) mass")
    ax.legend(fontsize=8)
    ax = axes[1]
    for k, c in (("n_f", "tab:blue"), ("n_i", "tab:orange"), ("n_g", "tab:gray")):
        ax.plot(step, d[k], "o-", ms=3, color=c, label=k.upper().replace("N_", "N$_") + "$")
    ax.set_yscale("log")
    ax.set_xlabel("step")
    ax.set_ylabel("cells")
    ax.set_title("(b) census of the phases")
    ax.legend(fontsize=8)
    ax = axes[2]
    cols = [k for k in p if k != "x"]
    ax.step(p["x"], p[cols[0]], where="mid", color="black", label=cols[0])
    ax.step(p["x"], p[cols[1]], where="mid", color="tab:blue", label=cols[1])
    ax.set_xlabel("x (cells)")
    ax.set_ylabel("liquid column height (cells)")
    ax.set_title("(c) dam break: height profile")
    ax.legend(fontsize=8)
    fig.savefig(os.path.join(folder, "m5_9_quickstart.png"), dpi=130)
    plt.close(fig)
    return True

def main(argv):
    folders = argv or sorted(glob.glob(os.path.join(ROOT, "build", "*", "test-output", "m5_9_quickstart")))
    done = [f for f in folders if plot(f)]
    if not done:
        print("plot_m5_9_quickstart: no data found", file=sys.stderr)
        return 1
    return 0

if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
