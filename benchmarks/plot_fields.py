"""Field figures from the NPZ dumps of accuracy_2d.py, accuracy_3d.py and sphere.py.

Usage:
    python benchmarks/plot_fields.py [--fields benchmarks/fields] [--out docs/images]

Writes cavity_fields.png (speed with streamlines, vorticity), tgv_vorticity.png, duct_contour.png, abc_isosurface.png, sphere_q.png (from the newest sphere_snap_*.npz) and sphere_force.png (from results/sphere_force.csv). The surfaces are extracted with the marching-cubes filter of pyvista (no rendering library is used) and drawn with matplotlib; install matplotlib and pyvista (pip install matplotlib pyvista).
"""
import argparse
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib import cm
from matplotlib.colors import Normalize
from mpl_toolkits.mplot3d.art3d import Poly3DCollection

from common import ROOT

DPI = 150

def save(fig, path):
    fig.savefig(path, dpi=DPI, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"wrote {path} ({Path(path).stat().st_size / 1024:.0f} KB)")

def largest(fields, pattern):
    files = sorted(fields.glob(pattern), key=lambda p: int("".join(c for c in p.stem.split("_n")[-1] if c.isdigit())))
    return files[-1] if files else None

def sym_levels(vmax, n=11):
    return np.linspace(-vmax, vmax, n)

def plot_cavity(fields, out):
    fig, axes = plt.subplots(2, 2, figsize=(9, 8.6), constrained_layout=True)
    for row, Re in enumerate((100, 1000)):
        f = largest(fields, f"cavity_re{Re}_n*.npz")
        if f is None:
            return
        d = np.load(f)
        u, N = d["u"].astype(np.float64), int(d["N"])
        h = 1.0 / N
        c = (np.arange(N) + 0.5) * h
        psi = (np.cumsum(u[:, :, 0], axis=1) - 0.5 * u[:, :, 0]) * h
        omega = np.gradient(u[:, :, 1], h, axis=0) - np.gradient(u[:, :, 0], h, axis=1)
        speed = np.hypot(u[:, :, 0], u[:, :, 1])
        ax = axes[row, 0]
        cf = ax.contourf(c, c, speed.T, levels=np.linspace(0, 1, 21), cmap="viridis")
        neg = psi.min() * np.array([0.97, 0.9, 0.7, 0.5, 0.3, 0.15, 0.05, 0.01])
        pos = psi.max() * np.array([0.9, 0.5, 0.1, 0.01])
        ax.contour(c, c, psi.T, levels=np.sort(neg), colors="white", linewidths=0.7, linestyles="solid")
        ax.contour(c, c, psi.T, levels=np.sort(pos), colors="red", linewidths=0.9)
        ax.set_title(f"Re = {Re} ({N}$^2$): |u| / U$_{{lid}}$, streamlines (red: corner eddies)", fontsize=9)
        fig.colorbar(cf, ax=ax, shrink=0.8, ticks=[0, 0.25, 0.5, 0.75, 1])
        ax = axes[row, 1]
        lev = np.array([0.5, 1, 2, 4, 8, 16])
        levels = np.concatenate([-lev[::-1], lev])
        cf = ax.contourf(c, c, np.clip(omega.T, -lev[-1] * 0.999, lev[-1] * 0.999), levels=levels, cmap="RdBu_r")
        ax.contour(c, c, omega.T, levels=levels, colors="k", linewidths=0.3)
        ax.set_title(f"Re = {Re}: vorticity $\\omega L / U_{{lid}}$ (clipped at $\\pm$16)", fontsize=9)
        fig.colorbar(cf, ax=ax, shrink=0.8, ticks=[-16, -4, -1, 1, 4, 16])
        for ax in axes[row]:
            ax.set_aspect("equal")
            ax.set_xlabel("x / L")
            ax.set_ylabel("y / L")
    save(fig, out / "cavity_fields.png")

def curl_periodic(u):
    n = u.shape[0]
    k = 2j * np.pi * np.fft.fftfreq(n) * 1.0
    fu, fv = np.fft.fft2(u[:, :, 0]), np.fft.fft2(u[:, :, 1])
    return np.real(np.fft.ifft2(k[:, None] * fv - k[None, :] * fu))

def plot_tgv(fields, out):
    f = largest(fields, "tgv2d_n*.npz")
    if f is None:
        return
    d = np.load(f)
    N = int(d["N"])
    ws, we = curl_periodic(d["u_sim"].astype(np.float64)), curl_periodic(d["u_exact"].astype(np.float64))
    diff = (ws - we) / np.abs(we).max()
    x = np.arange(N)
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.9), constrained_layout=True)
    lev = sym_levels(np.abs(we).max(), 13)
    for ax, w, t in ((axes[0], ws, "TurboLBM"), (axes[1], we, "analytic")):
        cf = ax.contourf(x, x, w.T, levels=lev, cmap="RdBu_r")
        ax.set_title(f"{t}: vorticity", fontsize=10)
    fig.colorbar(cf, ax=axes[:2], shrink=0.8, label="vorticity (lattice units)", format="%.1e")
    m = np.abs(diff).max()
    cf = axes[2].contourf(x, x, diff.T, levels=sym_levels(m, 13), cmap="PuOr")
    axes[2].set_title(f"difference / max |$\\omega_{{exact}}$| (max {100 * m:.2f} %)", fontsize=10)
    fig.colorbar(cf, ax=axes[2], shrink=0.8, format="%.1e")
    for ax in axes:
        ax.set_aspect("equal")
        ax.set_xlabel("x (cells)")
    axes[0].set_ylabel("y (cells)")
    fig.suptitle(f"2D Taylor-Green vortex at t = {int(d['steps'])} steps ({N}$^2$), vorticity", fontsize=11)
    save(fig, out / "tgv_vorticity.png")

def plot_duct(fields, out):
    f = largest(fields, "duct_n*.npz")
    if f is None:
        return
    d = np.load(f)
    N, um = int(d["N"]), float(d["umax"])
    us, ue = d["u_sim"].astype(np.float64) / um, d["u_exact"].astype(np.float64) / um
    c = (np.arange(N) + 0.5) / N - 0.5
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.9), constrained_layout=True)
    lev = np.linspace(0, 1, 11)
    for ax, a, t in ((axes[0], us, "TurboLBM"), (axes[1], ue, "analytic (Fourier series)")):
        cf = ax.contourf(c, c, a.T, levels=lev, cmap="viridis")
        ax.set_title(f"{t}: u / u$_{{max}}$", fontsize=10)
    fig.colorbar(cf, ax=axes[:2], shrink=0.8)
    diff = us - ue
    m = np.abs(diff).max()
    cf = axes[2].contourf(c, c, diff.T, levels=sym_levels(m, 13), cmap="PuOr")
    axes[2].set_title(f"difference / u$_{{max}}$ (max {100 * m:.3f} %)", fontsize=10)
    fig.colorbar(cf, ax=axes[2], shrink=0.8, format="%.1e")
    for ax in axes:
        ax.set_aspect("equal")
        ax.set_xlabel("y / a")
    axes[0].set_ylabel("z / a")
    fig.suptitle(f"Square duct cross-section, N = {N}", fontsize=11)
    save(fig, out / "duct_contour.png")

def gradient_tensor(u, periodic):
    g = np.empty(u.shape[:3] + (3, 3), dtype=np.float32)
    for i in range(3):
        for j in range(3):
            if periodic:
                g[..., i, j] = 0.5 * (np.roll(u[..., i], -1, axis=j) - np.roll(u[..., i], 1, axis=j))
            else:
                g[..., i, j] = np.gradient(u[..., i], axis=j)
    return g

def q_criterion(u, periodic):
    g = gradient_tensor(u, periodic)
    s = 0.5 * (g + np.swapaxes(g, -1, -2))
    o = 0.5 * (g - np.swapaxes(g, -1, -2))
    return 0.5 * ((o ** 2).sum((-1, -2)) - (s ** 2).sum((-1, -2)))

def isosurface(fields_by_name, base, level, spacing=1.0, origin=(0, 0, 0)):
    """Marching cubes of fields_by_name[base] at level: vertices (n, 3), triangles (m, 3), point data dict."""
    import pyvista as pv
    shape = fields_by_name[base].shape
    grid = pv.ImageData(dimensions=shape, spacing=(spacing,) * 3, origin=origin)
    for k, v in fields_by_name.items():
        grid.point_data[k] = np.ascontiguousarray(v, dtype=np.float32).ravel(order="F")
    surf = grid.contour([level], scalars=base)
    tri = surf.faces.reshape(-1, 4)[:, 1:]
    return np.asarray(surf.points), tri, {k: np.asarray(surf.point_data[k]) for k in fields_by_name}

def draw_surface(ax, pts, tri, scalar, cmap, norm, light=(-0.4, -0.6, 0.7)):
    v = pts[tri]
    n = np.cross(v[:, 1] - v[:, 0], v[:, 2] - v[:, 0])
    n /= np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-30)
    l = np.asarray(light) / np.linalg.norm(light)
    shade = 0.35 + 0.65 * np.abs(n @ l)
    col = cmap(norm(scalar[tri].mean(axis=1)))
    col[:, :3] *= shade[:, None]
    pc = Poly3DCollection(v, facecolors=col, linewidths=0, antialiased=False)
    ax.add_collection3d(pc)

def box_edges(ax, lo, hi):
    for a in (0, 1):
        for b in (0, 1):
            ax.plot([lo[0], hi[0]], [(lo[1], hi[1])[a]] * 2, [(lo[2], hi[2])[b]] * 2, color="0.6", lw=0.6)
            ax.plot([(lo[0], hi[0])[a]] * 2, [lo[1], hi[1]], [(lo[2], hi[2])[b]] * 2, color="0.6", lw=0.6)
            ax.plot([(lo[0], hi[0])[a]] * 2, [(lo[1], hi[1])[b]] * 2, [lo[2], hi[2]], color="0.6", lw=0.6)

def plot_abc(fields, out):
    f = fields / "abc_n64.npz"
    if not f.exists():
        return
    d = np.load(f)
    u = d["u"].astype(np.float32)
    N = int(d["N"])
    q = q_criterion(u, True)
    uz = u[..., 2] / float(d["U"])
    level = 0.4 * float(q.max())
    pts, tri, pd_ = isosurface({"q": q, "uz": uz}, "q", level)
    fig = plt.figure(figsize=(6.4, 5.4), constrained_layout=True)
    ax = fig.add_subplot(111, projection="3d")
    m = float(np.abs(uz).max())
    norm = Normalize(-m, m)
    draw_surface(ax, pts, tri, pd_["uz"], cm.coolwarm, norm)
    box_edges(ax, (0, 0, 0), (N - 1, N - 1, N - 1))
    ax.set_xlim(0, N - 1)
    ax.set_ylim(0, N - 1)
    ax.set_zlim(0, N - 1)
    ax.set_box_aspect((1, 1, 1))
    ax.view_init(elev=24, azim=-58)
    ax.set_axis_off()
    fig.colorbar(cm.ScalarMappable(norm=norm, cmap=cm.coolwarm), ax=ax, shrink=0.65, label="u$_z$ / U (U: initial amplitude)")
    ax.set_title(f"ABC flow ({N}$^3$): Q-criterion surface Q = 0.4 Q$_{{max}}$ coloured by u$_z$", fontsize=10)
    save(fig, out / "abc_isosurface.png")

def view_basis(elev, azim):
    e, a = np.radians(elev), np.radians(azim)
    rz = np.array([[np.cos(a), -np.sin(a), 0], [np.sin(a), np.cos(a), 0], [0, 0, 1]])
    cam = np.array([[1, 0, 0], [0, np.sin(e), np.cos(e)], [0, np.cos(e), -np.sin(e)]])
    return cam @ rz

def draw_projected(ax, meshes, elev, azim, light=(-0.35, -0.55, 0.75)):
    """Orthographic painter's-algorithm rendering of (points, triangles, face colours) meshes; screen = (x, up)."""
    from matplotlib.collections import PolyCollection
    r = view_basis(elev, azim)
    l = np.asarray(light) / np.linalg.norm(light)
    polys, cols, depth = [], [], []
    for pts, tri, col in meshes:
        p = pts @ r.T
        v = p[tri]
        n = np.cross(v[:, 1] - v[:, 0], v[:, 2] - v[:, 0])
        n /= np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-30)
        c = np.array(col, dtype=float)
        c[:, :3] *= (0.35 + 0.65 * np.abs(n @ l))[:, None]
        polys.append(v[:, :, :2])
        cols.append(c)
        depth.append(-v[:, :, 2].mean(axis=1))
    polys, cols, depth = np.concatenate(polys), np.concatenate(cols), np.concatenate(depth)
    order = np.argsort(depth)
    ax.add_collection(PolyCollection(polys[order], facecolors=cols[order], edgecolors="none", linewidths=0, antialiased=False))
    ax.autoscale_view()
    ax.set_aspect("equal")
    ax.set_axis_off()

def plot_sphere(fields, out):
    files = sorted(fields.glob("sphere_snap_*.npz"))
    if not files:
        return
    d = np.load(files[-1])
    D, U, c = int(d["D"]), float(d["U"]), np.asarray(d["center"])
    u = d["u"].astype(np.float32)
    q = q_criterion(u, False) / (U / D) ** 2
    xx, yy, zz = np.meshgrid(np.arange(u.shape[0]) - c[0], np.arange(u.shape[1]) - c[1], np.arange(u.shape[2]) - c[2], indexing="ij")
    ramp = np.clip((np.sqrt(xx ** 2 + yy ** 2 + zz ** 2) - (0.5 * D + 1.5)) / 4.0, 0.0, 1.0)
    q *= ramp * ramp * (3.0 - 2.0 * ramp)
    sp = np.sqrt((u ** 2).sum(-1)) / U
    xe = int(c[0] + 8.0 * D)
    q, sp = q[:xe], sp[:xe]
    level = 0.01
    pts, tri, pd_ = isosurface({"q": q, "speed": sp}, "q", level, origin=(-c[0], -c[1], -c[2]))
    pts = pts / D
    norm = Normalize(0.0, 1.2)
    col = cm.viridis(norm(pd_["speed"][tri].mean(axis=1)))
    th, ph = np.meshgrid(np.linspace(0, np.pi, 30), np.linspace(0, 2 * np.pi, 60), indexing="ij")
    sph = np.stack([0.5 * np.cos(th), 0.5 * np.sin(th) * np.cos(ph), 0.5 * np.sin(th) * np.sin(ph)], axis=-1).reshape(-1, 3)
    idx = np.arange(30 * 60).reshape(30, 60)
    a, b, c2, e = idx[:-1, :-1].ravel(), idx[:-1, 1:].ravel(), idx[1:, :-1].ravel(), idx[1:, 1:].ravel()
    stri = np.concatenate([np.stack([a, b, c2], 1), np.stack([b, e, c2], 1)])
    scol = np.tile(np.array([0.55, 0.55, 0.55, 1.0]), (len(stri), 1))
    fig, axes = plt.subplots(2, 1, figsize=(10, 5.6), constrained_layout=True)
    for ax, (elev, azim, name) in zip(axes, ((25, 28, "oblique view"), (90, 0, "top view"))):
        draw_projected(ax, [(pts, tri, col), (sph, stri, scol)], elev, azim)
        ax.set_title(name, fontsize=9)
    fig.colorbar(cm.ScalarMappable(norm=norm, cmap=cm.viridis), ax=axes, shrink=0.7, label="|u| / U")
    fig.suptitle(f"Flow past a sphere, Re = {int(d['Re'])}, D = {D} cells, step {int(d['step'])}: Q-criterion surface Q = {level} (U/D)$^2$ coloured by |u| (window x < 8 D)", fontsize=9)
    save(fig, out / "sphere_q.png")

def plot_sphere_force(fields, out, results):
    import csv
    from sphere import strouhal
    f = results / "sphere_force.csv"
    if not f.exists():
        return
    with open(f) as fh:
        rows = list(csv.DictReader(fh))
    t = np.array([float(r["t_over_D_over_U"]) for r in rows])
    cd, cy = np.array([float(r["cd"]) for r in rows]), np.array([float(r["cy"]) for r in rows])
    steps = np.array([float(r["step"]) for r in rows])
    D, U = 32, 0.05
    snaps = sorted(fields.glob("sphere_snap_*.npz"))
    mark = float(np.load(snaps[-1])["step"]) / (D / U) if snaps else None
    settled = t > 0.5 * t[-1]
    st = strouhal(steps[settled], cy[settled], D, U)
    fig, axes = plt.subplots(2, 1, figsize=(9, 4.6), sharex=True, constrained_layout=True)
    axes[0].plot(t, cd, color="#4c78a8", lw=1)
    axes[0].set_ylabel("C$_D$")
    axes[0].set_ylim(0.5, 0.9)
    axes[1].plot(t, cy, color="#d62728", lw=1)
    axes[1].set_ylabel("lateral force coefficient C$_y$")
    axes[1].set_xlabel("t U / D")
    for ax in axes:
        ax.axvspan(t[settled][0], t[-1], color="0.9", zorder=0)
        ax.grid(alpha=0.3)
        if mark is not None:
            ax.axvline(mark, color="k", lw=0.8, ls="--")
    if st:
        axes[1].text(0.02, 0.06, f"St = {st[0]:.3f} (shaded half, {st[1]} periods)", transform=axes[1].transAxes, fontsize=9)
    save(fig, out / "sphere_force.png")

def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--fields", default=str(ROOT / "benchmarks" / "fields"), help="directory with the NPZ dumps")
    ap.add_argument("--out", default=str(ROOT / "docs" / "images"), help="directory for the PNG files")
    ap.add_argument("--results", default=str(ROOT / "benchmarks" / "results"), help="directory with sphere_force.csv")
    ap.add_argument("--only", default=None, help="comma-separated subset: cavity,tgv,duct,abc,sphere,force")
    args = ap.parse_args()
    fields, out = Path(args.fields), Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    todo = {"cavity": plot_cavity, "tgv": plot_tgv, "duct": plot_duct, "abc": plot_abc, "sphere": plot_sphere, "force": lambda f, o: plot_sphere_force(f, o, Path(args.results))}
    for name in (args.only.split(",") if args.only else todo):
        todo[name](fields, out)
    return 0

if __name__ == "__main__":
    sys.exit(main())
