import numpy as np
import pytest

import h5py

from pyhelpers import ckpt_dir, ckpt_steps, output_files

def case(lb, device, blocks, out=None, ckpt=None):
    sim = lb.Simulation(shape=(12, 10, 8), lattice="D3Q19", collision=lb.TRT(viscosity=0.1), storage="f32", devices=device, blocks=blocks)
    sim.add(lb.BodyForce((2e-5, 0.0, 0.0)))
    sim.boundary("y-", lb.Wall())
    sim.boundary("y+", lb.Wall())
    sim.boundary("z-", lb.Wall())
    body = sim.geometry.add(lb.Sphere((6.0, 5.0, 4.0), 2.5), kind="wall")
    sim.boundary("x-", lb.VelocityInlet((0.02, 0.0, 0.0)))
    sim.boundary("z+", lb.MovingWall((0.05, 0.0, 0.0)))
    sim.boundary("x+", lb.PressureOutlet(density=1.0))
    sim.diagnostics.add(lb.BodyForce(body, every=5, flush=4))
    if out is not None:
        sim.output.add(lb.Fields(str(out), fields=["rho", "u"], every=10))
    if ckpt is not None:
        sim.checkpoint(str(ckpt), 1000000)
    return sim, body

@pytest.mark.parametrize("target", [(1, 1, 1), (1, 2, 2), (2, 2, 1)])
def test_restart_on_another_partition(lb, device, tmp_path, target):
    out_a, out_b, ck_b = tmp_path / "out_a", tmp_path / "out_b", tmp_path / "ck_b"
    A, body_a = case(lb, device, (1, 1, 1), out=out_a)
    A.run(10)
    A.set_parameter("body_force", (4e-5, 0.0, 0.0))
    A.run(30)
    assert A.time == 40
    ref = {n: A.fields[n].host() for n in ("rho", "u", "celltype")}
    rows_ref = A.diagnostics[f"force_{body_a.id}"].values()

    B, body = case(lb, device, (2, 1, 1), out=out_b, ckpt=ck_b)
    B.run(10)
    B.set_parameter("body_force", (4e-5, 0.0, 0.0))
    B.run(10)
    B.write_checkpoint()
    assert B.time == 20
    assert ckpt_steps(ck_b) == [20]
    assert len(list(ckpt_dir(ck_b, 20).glob("block_*.h5"))) == 2
    del B

    C = lb.Simulation.restart(str(ck_b), blocks=target)
    assert C.time == 20 and C.stopped is False
    C.run(20)
    assert C.time == 40
    for n in ("rho", "u", "celltype"):
        got = C.fields[n].host()
        assert got.dtype == ref[n].dtype and got.shape == ref[n].shape
        assert np.array_equal(got, ref[n]), f"{n} differs after the restart on {target}"
        assert C.fields[n].valid_time == 40
    assert np.any(ref["u"])
    rows_c = C.diagnostics[f"force_{body.id}"].values()
    assert np.array_equal(rows_c, rows_ref)

    files_a, files_b = output_files(out_a), output_files(out_b)
    assert sorted(files_a) == [10, 20, 30, 40] and sorted(files_b) == [10, 20, 30, 40]
    for step in (10, 20, 30, 40):
        with h5py.File(files_a[step], "r") as fa, h5py.File(files_b[step], "r") as fb:
            for ds in ("rho", "u"):
                assert np.array_equal(fa[f"VTKHDF/PointData/{ds}"][...], fb[f"VTKHDF/PointData/{ds}"][...]), f"{ds} of step {step}"

    C.write_checkpoint()
    assert len(list(ckpt_dir(ck_b, 40).glob("block_*.h5"))) == target[0] * target[1] * target[2]

def test_restart_on_another_partition_negative_control(lb, device, tmp_path):
    ck = tmp_path / "ck"
    A, _ = case(lb, device, (2, 1, 1), ckpt=ck)
    A.run(20)
    A.write_checkpoint()
    A.run(20)
    C = lb.Simulation.restart(str(ck), blocks=(1, 2, 2))
    C.run(19)
    assert C.time == 39
    assert not np.array_equal(C.fields["u"].host(), A.fields["u"].host())

def test_restart_without_blocks_keeps_the_stored_partition(lb, device, tmp_path):
    ck = tmp_path / "ck"
    A, _ = case(lb, device, (2, 2, 1), ckpt=ck)
    A.run(6)
    A.write_checkpoint()
    C = lb.Simulation.restart(str(ck))
    C.run(4)
    C.write_checkpoint()
    assert len(list(ckpt_dir(ck, 10).glob("block_*.h5"))) == 4
