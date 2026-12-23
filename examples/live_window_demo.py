"""Live window demo: flow past a sphere in a channel, with a z slice of |u| and the Q-criterion surface.

The sphere walls use interpolated bounce-back (interpolated=True), so the flow sees the true surface and the window draws it as a smooth surface. Use --cubes to draw the faces of its wall cells instead.

Run from the repository root after building (Windows only):

    $env:PYTHONPATH = "build\\release\\python"
    python examples\\live_window_demo.py

The run takes about 60 s on the first GPU (a smaller grid on the CPU).

Options:
  --seconds S      run time (default 60)
  --device D       auto, gpu, cpu or <platform>:<device>
  --every N        steps between frames (default 50)
  --headless       no window, same render path (for checks)
  --png DIR        also write a frame of the start view to DIR every 500 steps
  --cubes          draw the cell faces of the sphere, not its smooth surface

Window: left drag orbits, the wheel zooms, right drag or the arrow keys pan. P pauses or resumes stepping. Space switches the slice on or off; X, Y, Z set its axis; PageUp and PageDown move it by one cell; F switches its field (u, ux, uy, uz, rho). R switches raster and raytrace. Q switches the Q-criterion surface; = or numpad + and - multiply or divide its value by 2 (with Shift, or ] and [, or Ctrl with the wheel: by 1.25). H shows the keys. The title shows the step, the rate in MLUPS, the slice and Q. Closing the window ends the live view; the run goes on to its end.
"""
import argparse
import time

import turbolbm as lb

def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--seconds", type=float, default=60.0)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--every", type=int, default=50)
    ap.add_argument("--headless", action="store_true")
    ap.add_argument("--png", default=None)
    ap.add_argument("--cubes", action="store_true")
    a = ap.parse_args()

    nx, ny, nz = (96, 48, 48) if a.device == "cpu" else (256, 128, 128)
    radius, u_in, nu = ny / 8.0, 0.06, (0.01 if a.device == "cpu" else 0.0064)

    sim = lb.Simulation(shape=(nx, ny, nz), lattice="D3Q19", collision=lb.TRT(viscosity=nu), storage="f32", devices=a.device, health=False)
    sim.boundary("x-", lb.VelocityInlet((u_in, 0.0, 0.0)))
    sim.boundary("x+", lb.PressureOutlet(1.0))
    for f in ("y-", "y+", "z-", "z+"):
        sim.boundary(f, lb.Periodic())
    sim.init("u", "U, 0, 0", U=u_in)
    sim.geometry.add(lb.Sphere((nx / 4.0, ny / 2.0 - 0.5, nz / 2.0 - 0.5), radius), interpolated=True)

    view = lb.Camera("view", (0.62 * nx, -0.95 * ny, 1.25 * nz), (0.45 * nx, ny / 2.0, nz / 2.0), fov=45.0)
    slices = [lb.Slice("z", 0.5, "u", range=(0.0, 1.6 * u_in))]
    q = lb.QCriterion(range=(0.0, 1.6 * u_in))
    sim.output.add(lb.Window(size=(1280, 720), camera=view, every=a.every, slices=slices, walls=True, wall_colour=(0.75, 0.75, 0.75), q_criterion=q, smooth_bodies=not a.cubes, headless=a.headless))
    if a.png:
        sim.output.add(lb.Images(a.png, 500, [view], size=(640, 360), slices=slices, wall_colour=(0.75, 0.75, 0.75), q_criterion=q, smooth_bodies=not a.cubes))

    print(f"grid {nx} x {ny} x {nz}, sphere radius {radius:g}, Re = {u_in * 2 * radius / nu:.0f}; press H in the window for the keys", flush=True)
    t0 = time.time()
    while time.time() - t0 < a.seconds and (a.headless or sim.window_open or sim.time == 0):
        sim.run(200)
    print(f"ran {sim.time} steps in {time.time() - t0:.1f} s", flush=True)
    if not a.headless and sim.window_open:
        print("the run has ended; the view still turns; close the window to exit", flush=True)
        sim.show()

if __name__ == "__main__":
    main()
