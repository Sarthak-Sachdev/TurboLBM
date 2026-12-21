import pytest
from pyhelpers import box

def test_the_kind_follows_projected(lb):
    assert lb.SRT(viscosity=0.05)._to_cpp().kind == "SRT"
    assert lb.TRT(viscosity=0.05)._to_cpp().kind == "TRT"
    assert lb.SRT(viscosity=0.05, projected=True)._to_cpp().kind == "SRT_PROJECTED"
    c = lb.TRT(viscosity=0.05, magic=0.25, projected=True)._to_cpp()
    assert c.kind == "TRT_PROJECTED" and c.magic == 0.25

@pytest.mark.parametrize("cls,module", [("SRT", "collision.srt_projected"), ("TRT", "collision.trt_projected")])
def test_projected_selects_the_module(lb, device, cls, module):
    sim = box(lb, device, getattr(lb, cls)(viscosity=0.05, projected=True))
    sim.run(2)
    assert module in sim.describe()
    plain = box(lb, device, getattr(lb, cls)(viscosity=0.05))
    plain.run(1)
    assert "_projected" not in plain.describe()

@pytest.mark.parametrize("cls", ["SRT", "TRT"])
def test_projected_with_free_surface_is_refused(lb, device, cls):
    with pytest.raises(Exception, match="10-O4"):
        sim = lb.Simulation(shape=(8, 8, 8), lattice="D3Q19", collision=getattr(lb, cls)(viscosity=0.1, projected=True), storage="f32", devices=device,
                            modules=[lb.FreeSurface(sigma=0.0)])
        sim.run(1)
