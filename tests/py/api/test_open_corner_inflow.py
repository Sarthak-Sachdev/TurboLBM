import numpy as np

NX, NY, NZ = 64, 48, 4
STEPS = 1000
BOUND = 5e-5

def test_open_open_corner_with_inflow_has_no_density_spike(lb, device):
    sim = lb.Simulation(shape=(NX, NY, NZ), lattice="D3Q19", collision=lb.SRT(viscosity=0.02), storage="f32", devices=device)
    for f in ("x-", "x+", "y-", "y+"):
        sim.boundary(f, lb.CharacteristicBoundary(sigma=2.5))
    yc = NY // 2
    sim.geometry.add(lb.Box(lo=(7.5, yc - 0.5, -0.5), hi=(NX - 8.5, yc + 0.5, NZ - 0.5)), kind="moving_wall", velocity=(0.1, 0.0, 0.0))
    sim.run(STEPS)
    rho = np.asarray(sim.field("rho"), dtype=np.float64)
    u = np.asarray(sim.field("u"), dtype=np.float64)
    assert rho.shape == (NX, NY, NZ) and u.shape == (NX, NY, NZ, 3)
    assert np.isfinite(rho).all() and np.isfinite(u).all()
    report = []
    for name, j, sy in (("x-/y-", 0, -1.0), ("x-/y+", NY - 1, 1.0)):
        ys = slice(1, 6) if j == 0 else slice(NY - 6, NY - 1)
        un_x = -np.mean(u[0, ys, :, 0])
        un_y = sy * np.mean(u[1:6, j, :, 1])
        excess = np.mean(rho[0, j, :]) - 1.0
        region = np.max(rho[0:6, 0:6, :] if j == 0 else rho[0:6, NY - 6:NY, :]) - 1.0
        report.append(f"{name}: corner cell rho - 1 {excess:+.3e} (corner region max {region:+.3e}), u_n x {un_x:+.4f}, u_n y {un_y:+.4f}")
        assert un_x < -1e-3 and un_y < -1e-3, "precondition: both faces take inflow next to the corner; " + report[-1]
        assert abs(excess) < BOUND, "stagnation spike at the open/open corner (OPEN-9); " + report[-1]
    print("; ".join(report))
