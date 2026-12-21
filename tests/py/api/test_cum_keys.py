import inspect
from functools import partial

from pyhelpers import box

box = partial(box, lattice="D3Q27")

def test_the_signature_and_the_defaults(lb):
    params = inspect.signature(lb.Cumulant.__init__).parameters
    assert [p for p in params if p != "self"] == ["viscosity", "bulk_rate"]
    assert params["bulk_rate"].default == 1.0
    c = lb.Cumulant(1e-4)._to_cpp()
    assert c.kind == "CUMULANT" and c.viscosity == 1e-4 and c.bulk_rate == 1.0
    assert lb.Cumulant(0.01, bulk_rate=1.5)._to_cpp().bulk_rate == 1.5
    assert lb.Cumulant(0.01, bulk_rate=None)._to_cpp().bulk_rate is None
    for other in (lb.SRT(viscosity=0.05), lb.TRT(viscosity=0.05), lb.MRT(viscosity=0.05), lb.Regularised(0.05)):
        assert other._to_cpp().bulk_rate is None

def test_cumulant_with_subgrid_models_and_open_faces(lb, device):
    for sub in (lb.Subgrid("smagorinsky"), lb.Subgrid("wale")):
        sim = box(lb, device, lb.Cumulant(0.05))
        sim.add(sub)
        sim.add(lb.BodyForce((1e-5, 0.0, 0.0)))
        sim.run(2)
        assert "collision.cumulant" in sim.describe()
    sim = box(lb, device, lb.Cumulant(0.05, bulk_rate=None))
    sim.boundary("x-", lb.CharacteristicBoundary())
    sim.boundary("x+", lb.CharacteristicBoundary())
    sim.run(2)
    assert "omega_2 1 " in sim.describe()

def test_collision_keywords_are_keys_of_the_collision_table(lb):
    from turbolbm import _turbolbm as ext
    table = {k.rpartition(".")[2] for k in ext._schema_keys() if k.rpartition(".")[0] == "simulation.collision"}
    kw = {p for p in inspect.signature(lb.Cumulant.__init__).parameters if p != "self"}
    assert kw == {"viscosity", "bulk_rate"} and kw <= table
