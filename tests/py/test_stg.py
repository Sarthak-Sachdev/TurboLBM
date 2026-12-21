import numpy as np
import pytest

import turbolbm as lb

def _div_over_grad_3d(u):
    dux_dx = 0.5 * (u[2:, 1:-1, 1:-1, 0] - u[:-2, 1:-1, 1:-1, 0])
    duy_dy = 0.5 * (u[1:-1, 2:, 1:-1, 1] - u[1:-1, :-2, 1:-1, 1])
    duz_dz = 0.5 * (u[1:-1, 1:-1, 2:, 2] - u[1:-1, 1:-1, :-2, 2])
    div = dux_dx + duy_dy + duz_dz

    g2 = (
        dux_dx ** 2 + duy_dy ** 2 + duz_dz ** 2
        + (0.5 * (u[1:-1, 2:, 1:-1, 0] - u[1:-1, :-2, 1:-1, 0])) ** 2
        + (0.5 * (u[1:-1, 1:-1, 2:, 0] - u[1:-1, 1:-1, :-2, 0])) ** 2
        + (0.5 * (u[2:, 1:-1, 1:-1, 1] - u[:-2, 1:-1, 1:-1, 1])) ** 2
        + (0.5 * (u[1:-1, 1:-1, 2:, 1] - u[1:-1, 1:-1, :-2, 1])) ** 2
        + (0.5 * (u[2:, 1:-1, 1:-1, 2] - u[:-2, 1:-1, 1:-1, 2])) ** 2
        + (0.5 * (u[1:-1, 2:, 1:-1, 2] - u[1:-1, :-2, 1:-1, 2])) ** 2
    )
    return float(np.sqrt(np.mean(div ** 2)) / max(1e-12, np.sqrt(np.mean(g2))))

def test_stg_validation_errors():
    sim = lb.Simulation(shape=(32, 32, 1), lattice="D2Q9", collision=lb.SRT(0.05), devices="auto")
    with pytest.raises(Exception):
        sim.add(lb.SyntheticTurbulence(lo=(0, 0), hi=(10, 10), mode="bogus"))
    with pytest.raises(Exception):
        sim.add(lb.SyntheticTurbulence(lo=(0, 0), hi=(10, 10), n_modes=0))
    with pytest.raises(Exception):
        sim.add(lb.SyntheticTurbulence(lo=(0, 0), hi=(10, 10), n_modes=200))
    with pytest.raises(Exception):
        sim.add(lb.SyntheticTurbulence(lo=(10, 0), hi=(5, 10)))
    with pytest.raises(Exception):
        sim.add(lb.SyntheticTurbulence(lo=(0, 0), hi=(10, 10), intensity=-0.1))
    with pytest.raises(Exception):
        sim.add(lb.SyntheticTurbulence(lo=(0, 0), hi=(10, 10), length_scale=0.0))

    sim2 = lb.Simulation(shape=(16, 16, 1), lattice="D2Q9", collision=lb.SRT(0.05), devices="auto")
    sim2.add(lb.SyntheticTurbulence(lo=(0, 0), hi=(2, 16), mode="velocity", intensity=0.05))
    with pytest.raises(Exception):
        sim2.finalize()

def test_stg_2d_force_divergence_free_and_quiet():
    sim = lb.Simulation(shape=(64, 64, 1), lattice="D2Q9", collision=lb.SRT(0.02), devices="auto")
    sim.add(lb.SyntheticTurbulence(
        lo=(0, 0), hi=(64, 64),
        intensity=0.002, length_scale=10.0, convection=(0.0, 0.0),
        ramp=(0.0, 0.0), mode="force", n_modes=48, seed=7, force_gain=0.1,
    ))
    sim.run(60)
    u = sim.field("u")[:, :, 0, :]
    rho = sim.field("rho")[:, :, 0]

    urms = float(np.std(u[:, :, 0]))
    vrms = float(np.std(u[:, :, 1]))
    assert urms > 0.003 and vrms > 0.003

    du_dx = 0.5 * (np.roll(u[:, :, 0], -1, axis=0) - np.roll(u[:, :, 0], 1, axis=0))
    dv_dy = 0.5 * (np.roll(u[:, :, 1], -1, axis=1) - np.roll(u[:, :, 1], 1, axis=1))
    du_dy = 0.5 * (np.roll(u[:, :, 0], -1, axis=1) - np.roll(u[:, :, 0], 1, axis=1))
    dv_dx = 0.5 * (np.roll(u[:, :, 1], -1, axis=0) - np.roll(u[:, :, 1], 1, axis=0))
    div_rms = float(np.sqrt(np.mean((du_dx + dv_dy) ** 2)))
    grad_rms = float(np.sqrt(np.mean(du_dx ** 2 + dv_dy ** 2 + du_dy ** 2 + dv_dx ** 2)))
    assert div_rms / grad_rms < 0.05
    assert float(np.max(np.abs(rho - 1.0))) < 0.01

def test_stg_3d_force_slab_convected_turbulence():
    u0 = 0.06
    ti_target = 0.10
    sim = lb.Simulation(
        shape=(80, 24, 24),
        lattice="D3Q19",
        collision=lb.Regularised(viscosity=0.002, sigma=0.9),
        storage="f32",
        devices="auto",
    )
    sim.add(lb.Subgrid("wale", 0.5))
    sim.boundary("x-", lb.EquilibriumBoundary(1.0, (u0, 0.0, 0.0)))
    sim.boundary("x+", lb.CharacteristicBoundary(sigma=0.25))
    sim.init("u", f"{u0}, 0, 0")
    sim.add(lb.SyntheticTurbulence(
        lo=(12, 0, 0), hi=(28, 24, 24),
        intensity=ti_target, length_scale=5.0,
        convection=(u0, 0.0, 0.0), mode="force", n_modes=64, seed=42,
    ))
    sim.run(350)

    up_samples, dn_samples = [], []
    max_drho = 0.0
    for _ in range(12):
        sim.run(25)
        u = sim.field("u")
        rho = sim.field("rho")
        max_drho = max(max_drho, float(np.max(np.abs(rho - 1.0))))
        up_samples.append(u[6, :, :, :].copy())
        dn_samples.append(u[36, :, :, :].copy())

    up = np.stack(up_samples, axis=0)
    dn = np.stack(dn_samples, axis=0)
    ti_up = float(np.std(up[..., 0]) / u0)
    ti_dn_x = float(np.std(dn[..., 0]) / u0)
    ti_dn_y = float(np.std(dn[..., 1]) / u0)
    ti_dn_z = float(np.std(dn[..., 2]) / u0)

    assert ti_up < 0.015
    assert 0.03 < ti_dn_x < 0.18
    assert 0.03 < ti_dn_y < 0.18
    assert 0.03 < ti_dn_z < 0.18
    assert max_drho < 0.02
    assert _div_over_grad_3d(sim.field("u")[30:55, :, :, :]) < 0.12

def test_stg_3d_velocity_equilibrium_inlet():
    u0 = 0.06
    ti_target = 0.10
    sim = lb.Simulation(
        shape=(56, 20, 20),
        lattice="D3Q19",
        collision=lb.Regularised(viscosity=0.002, sigma=0.9),
        storage="f32",
        devices="auto",
    )
    sim.boundary("x-", lb.EquilibriumBoundary(1.0, (u0, 0.0, 0.0)))
    sim.boundary("x+", lb.CharacteristicBoundary(sigma=0.25))
    sim.init("u", f"{u0}, 0, 0")
    sim.add(lb.SyntheticTurbulence(
        lo=(-1, 0, 0), hi=(1.5, 20, 20),
        intensity=ti_target, length_scale=4.0,
        convection=(u0, 0.0, 0.0), mode="velocity", n_modes=64, seed=11,
    ))
    sim.run(200)

    inlet_u, mid_u = [], []
    for _ in range(12):
        sim.run(20)
        u = sim.field("u")
        inlet_u.append(u[1, :, :, :].copy())
        mid_u.append(u[12, :, :, :].copy())
    inlet_u = np.stack(inlet_u, axis=0)
    mid_u = np.stack(mid_u, axis=0)

    assert abs(float(np.mean(inlet_u[..., 0])) - u0) < 0.004
    assert 0.05 < float(np.std(inlet_u[..., 0]) / u0) < 0.15
    assert 0.05 < float(np.std(inlet_u[..., 1]) / u0) < 0.15
    assert 0.05 < float(np.std(inlet_u[..., 2]) / u0) < 0.15
    assert float(np.std(mid_u[..., 1]) / u0) > 0.02

def test_stg_3d_velocity_moving_wall_inlet():
    u0 = 0.05
    sim = lb.Simulation(
        shape=(48, 20, 20),
        lattice="D3Q19",
        collision=lb.Regularised(viscosity=0.003, sigma=0.9),
        storage="f32",
        devices="auto",
    )
    sim.boundary("x-", lb.Wall())
    sim.boundary("x+", lb.CharacteristicBoundary(sigma=0.25))
    sim.init("u", f"{u0}, 0, 0")
    sim.geometry.add(lb.Box((0, -1, -1), (4, 21, 21)), kind="wall")
    sim.geometry.add(lb.Box((4, -1, -1), (6, 21, 21)), kind="moving_wall", velocity=(u0, 0.0, 0.0))
    sim.add(lb.SyntheticTurbulence(
        lo=(3.5, 0, 0), hi=(6.5, 20, 20),
        intensity=0.12, length_scale=4.0,
        convection=(u0, 0.0, 0.0), mode="velocity", n_modes=48, seed=99,
    ))
    sim.run(250)
    u = sim.field("u")
    rho = sim.field("rho")
    assert np.all(np.isfinite(u))
    assert float(np.max(np.abs(rho - 1.0))) < 0.05
    assert float(np.std(u[12, :, :, 1]) / u0) > 0.015
    assert float(np.std(u[12, :, :, 2]) / u0) > 0.015

def test_stg_multilevel_refined_force():
    u0 = 0.06
    sim = lb.Simulation(
        shape=(64, 24, 16),
        lattice="D3Q19",
        collision=lb.Regularised(viscosity=0.003, sigma=0.9),
        storage="f32",
        devices="auto",
    )
    sim.add(lb.Subgrid("wale", 0.5))
    sim.boundary("x-", lb.EquilibriumBoundary(1.0, (u0, 0.0, 0.0)))
    sim.boundary("x+", lb.CharacteristicBoundary(sigma=0.25))
    sim.init("u", f"{u0}, 0, 0")
    sim.add_refinement((8, 0, 0), (44, 24, 16), parent=0)
    sim.add(lb.SyntheticTurbulence(
        lo=(14, 0, 0), hi=(26, 24, 16),
        intensity=0.10, length_scale=4.0,
        convection=(u0, 0.0, 0.0), mode="force", n_modes=48, seed=77,
    ))
    sim.run(260)

    u0_f = sim.field("u", patch=0)
    u1_f = sim.field("u", patch=1)
    rho1 = sim.field("rho", patch=1)
    assert np.all(np.isfinite(u0_f)) and np.all(np.isfinite(u1_f))
    assert float(np.max(np.abs(rho1 - 1.0))) < 0.025
    sl = u1_f[48, :, :, :]
    assert float(np.std(sl[..., 0]) / u0) > 0.025
    assert float(np.std(sl[..., 1]) / u0) > 0.025
    assert float(np.std(sl[..., 2]) / u0) > 0.025

def test_stg_deterministic_seed():
    def run_once(seed):
        sim = lb.Simulation(shape=(32, 32, 1), lattice="D2Q9", collision=lb.SRT(0.03), devices="auto")
        sim.add(lb.SyntheticTurbulence(
            lo=(0, 0), hi=(32, 32), intensity=0.002, length_scale=6.0,
            mode="force", n_modes=32, seed=seed, force_gain=0.1,
        ))
        sim.run(20)
        return sim.field("u")

    u_a = run_once(123)
    u_b = run_once(123)
    u_c = run_once(456)
    np.testing.assert_array_equal(u_a, u_b)
    assert float(np.max(np.abs(u_a - u_c))) > 1e-4

def test_stg_3d_integral_length_scale_matches_target():
    N = 64
    L_req = 5.0
    sim = lb.Simulation(shape=(N, N, N), lattice="D3Q19", collision=lb.SRT(0.05), devices="auto")
    sim.add(lb.SyntheticTurbulence(
        lo=(0, 0, 0), hi=(N, N, N),
        intensity=0.002, length_scale=L_req, convection=(0.0, 0.0, 0.0),
        ramp=(0.0, 0.0, 0.0), mode="force", n_modes=96, seed=17, force_gain=0.05,
    ))
    sim.run(2)
    u = sim.field("u")
    uhat = np.fft.fftn(u - np.mean(u, axis=(0, 1, 2), keepdims=True), axes=(0, 1, 2))
    ek = np.sum(np.abs(uhat) ** 2, axis=-1)
    k1 = 2.0 * np.pi * np.fft.fftfreq(N)
    kx, ky, kz = np.meshgrid(k1, k1, k1, indexing="ij")
    kmag = np.sqrt(kx ** 2 + ky ** 2 + kz ** 2)
    mask = kmag > 0.0
    l11_spec = float((0.75 * np.pi) * np.sum(ek[mask] / kmag[mask]) / np.sum(ek[mask]))
    ke = 0.7468342002221229 / L_req
    k_min = max(0.25 * ke, 2.0 * np.pi / max(float(N), 4.0 * L_req))
    k_max = max(k_min * 1.5, min(np.pi / 2.0, 8.0 * ke))
    ks = np.geomspace(k_min, k_max, 2000)
    r2 = (ks / ke) ** 2
    ek_th = (r2 * r2) / ((1.0 + r2) ** (17.0 / 6.0)) * np.exp(-2.0 * (ks / k_max) ** 2)
    l11_theory = float((0.75 * np.pi) * np.trapezoid(ek_th / ks, ks) / np.trapezoid(ek_th, ks))
    assert abs(l11_spec - l11_theory) / l11_theory < 0.15, (
        f"Spectral L_11={l11_spec:.2f} deviates from exact von Karman-Pao theory {l11_theory:.2f}"
    )
