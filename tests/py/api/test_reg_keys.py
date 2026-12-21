import inspect

import pytest
from pyhelpers import box

def test_the_signature_and_the_defaults(lb):
    params = inspect.signature(lb.Regularised.__init__).parameters
    assert [p for p in params if p != "self"] == ["viscosity", "sigma"]
    assert params["sigma"].default == 0.9
    assert params["viscosity"].default is inspect.Parameter.empty
    r = lb.Regularised(1e-4)
    assert r.viscosity == 1e-4 and r.sigma == 0.9

def test_the_kind_follows_sigma(lb):
    c = lb.Regularised(1e-4)._to_cpp()
    assert c.kind == "HRR" and c.sigma == 0.9 and c.viscosity == 1e-4
    c = lb.Regularised(1e-4, sigma=0.7)._to_cpp()
    assert c.kind == "HRR" and c.sigma == 0.7
    c = lb.Regularised(1e-4, sigma=1)._to_cpp()
    assert c.kind == "RR" and c.sigma is None
    c = lb.Regularised(1e-4, sigma=1.0)._to_cpp()
    assert c.kind == "RR" and c.sigma is None
    c = lb.Regularised(1e-4, sigma=0.9999)._to_cpp()
    assert c.kind == "HRR" and c.sigma == 0.9999
    for other in (lb.SRT(viscosity=0.05), lb.TRT(viscosity=0.05), lb.MRT(viscosity=0.05)):
        assert other._to_cpp().kind in ("SRT", "TRT", "MRT")
        assert other._to_cpp().sigma is None

@pytest.mark.parametrize("sigma", [0.9, 0.5, 1.0])
def test_regularised_runs(lb, device, sigma):
    sim = box(lb, device, lb.Regularised(0.05, sigma=sigma))
    sim.run(2)
    assert not any("REG-" in w for w in sim.warnings()), sim.warnings()

@pytest.mark.parametrize("sigma", [0.0, -0.1, 1.1])
def test_sigma_outside_the_range_is_refused(lb, device, sigma):
    with pytest.raises(Exception, match="REG-6"):
        sim = box(lb, device, lb.Regularised(0.05, sigma=sigma))
        sim.run(1)

def test_sigma_is_a_run_parameter_of_hrr_only(lb, device):
    hrr = box(lb, device, lb.Regularised(0.05, sigma=0.9))
    hrr.run(1)
    hrr.set_parameter("reg_sigma", 0.95)
    hrr.run(1)
    with pytest.raises(Exception, match="REG-6"):
        hrr.set_parameter("reg_sigma", 0.0)
    rr = box(lb, device, lb.Regularised(0.05, sigma=1))
    rr.run(1)
    with pytest.raises(Exception) as err:
        rr.set_parameter("reg_sigma", 0.95)
    assert "reg_sigma" in str(err.value) and "REG-6" not in str(err.value), str(err.value)

def test_regularised_with_the_existing_modules(lb, device):
    for sub in (lb.Subgrid("smagorinsky"), lb.Subgrid("wale")):
        sim = box(lb, device, lb.Regularised(0.05))
        sim.add(sub)
        sim.add(lb.BodyForce((1e-5, 0.0, 0.0)))
        sim.run(2)

def test_collision_keywords_are_keys_of_the_collision_table(lb):
    from turbolbm import _turbolbm as ext
    table = {k.rpartition(".")[2] for k in ext._schema_keys() if k.rpartition(".")[0] == "simulation.collision"}
    kw = {p for p in inspect.signature(lb.Regularised.__init__).parameters if p != "self"}
    assert kw == {"viscosity", "sigma"}
    assert kw <= table, f"keywords without a key: {sorted(kw - table)}"
    assert "sigma" in table

@pytest.mark.parametrize("storage", ["f16s", "f16c"])
@pytest.mark.parametrize("sigma", [0.9, 1.0])
def test_regularised_with_16_bit_storage_is_refused(lb, device, sigma, storage):
    with pytest.raises(Exception, match="REG-13"):
        lb.Simulation(shape=(16, 12, 4), lattice="D3Q19", collision=lb.Regularised(0.05, sigma=sigma), storage=storage, devices=device).run(1)
    lb.Simulation(shape=(16, 12, 4), lattice="D3Q19", collision=lb.Regularised(0.05, sigma=sigma), storage="f32", devices=device).run(1)
    lb.Simulation(shape=(16, 12, 4), lattice="D3Q19", collision=lb.SRT(viscosity=0.05), storage="f16s", devices=device).run(1)
