import pytest

def box(lb, device, collision=None):
    return lb.Simulation(shape=(24, 16, 1), lattice="D2Q9", collision=collision or lb.SRT(viscosity=0.05), storage="f32", devices=device)

def test_every_key_is_accepted(lb, device):
    sim = box(lb, device)
    sim.boundary("x-", lb.RegularisedInlet(velocity=(0.02, 0.0, 0.0)))
    sim.boundary("x+", lb.RegularisedOutlet(density=1.001))
    sim.boundary("y-", lb.FreeSlip())
    sim.boundary("y+", lb.FreeSlip())
    sim.sponge(faces=["y+"], thickness=4, strength=0.8, density=1.0, velocity=(0.01, 0.0, 0.0))
    sim.geometry.add(lb.Cylinder(center=(12, 8), radius=3), "wall", interpolated=True)
    sim.run(2)
    d = sim.describe()
    assert "boundary.wet_face: face x- RegularisedInlet" in d
    assert "boundary.sponge: faces y+ chi 0.8" in d
    assert "boundary.interpolated:" in d

def test_bad_face_value_is_refused(lb, device):
    sim = box(lb, device)
    with pytest.raises(Exception, match="IO-8"):
        sim.boundary("x+", lb.RegularisedOutlet(density=0.0))

@pytest.mark.parametrize("kwargs, req", [
    ({"faces": ["w-"], "thickness": 4}, "BND-9"),
    ({"faces": ["x-"], "thickness": 4, "strength": 2.7}, "BND-11"),
], ids=["unknown_face", "strength_above_bound"])
def test_bad_sponge_values_are_refused(lb, device, kwargs, req):
    sim = box(lb, device)
    for f in ("x-", "x+", "y-", "y+"):
        sim.boundary(f, lb.Wall())
    sim.sponge(**kwargs)
    with pytest.raises(Exception, match=req):
        sim.run(1)
