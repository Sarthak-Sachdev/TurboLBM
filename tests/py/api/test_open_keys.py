import inspect

import pytest

KEYS = ("sigma", "length", "mach", "density", "tangential_rate")

def box(lb, device, shape=(16, 12, 4)):
    return lb.Simulation(shape=shape, lattice="D3Q19", collision=lb.TRT(viscosity=0.1), storage="f32", devices=device)

def test_the_class_and_its_signature(lb):
    cls = lb.CharacteristicBoundary
    params = inspect.signature(cls.__init__).parameters
    assert [p for p in params if p != "self"] == list(KEYS)
    assert params["sigma"].default == 0.25
    assert params["length"].default is None
    assert params["mach"].default == 0.0
    assert params["density"].default == 1.0
    assert params["tangential_rate"].default is None
    assert cls().kind == "CharacteristicBoundary"
    for bad in ("velocity", "temperature"):
        with pytest.raises(TypeError):
            cls(**{bad: 0.0})
    with pytest.raises(TypeError):
        cls(sigam=0.3)

def test_every_key_is_accepted(lb, device):
    sim = box(lb, device)
    sim.boundary("x-", lb.CharacteristicBoundary())
    sim.boundary("x+", lb.CharacteristicBoundary(sigma=0.4, length=80.0, mach=0.1, density=1.0, tangential_rate=0.002))
    sim.boundary("y-", lb.CharacteristicBoundary(sigma=0.0, mach=0.0, tangential_rate=0.0))
    sim.boundary("y+", lb.CharacteristicBoundary(sigma=0.1, length=200.0, density=1.01, tangential_rate=1.0))
    sim.run(2)

@pytest.mark.parametrize("kwargs, what", [
    ({"sigma": -0.1}, "sigma < 0"),
    ({"length": 0.0}, "length = 0"),
    ({"length": -5.0}, "length < 0"),
    ({"mach": -0.1}, "mach < 0"),
    ({"mach": 1.0}, "mach = 1"),
    ({"mach": 1.5}, "mach > 1"),
    ({"density": 0.0}, "density = 0"),
    ({"density": -1.0}, "density < 0"),
    ({"tangential_rate": -0.1}, "tangential_rate < 0"),
    ({"tangential_rate": 1.5}, "tangential_rate > 1"),
])
def test_bad_values_are_refused(lb, device, kwargs, what):
    sim = box(lb, device)
    with pytest.raises(Exception, match="OPEN-5"):
        sim.boundary("x+", lb.CharacteristicBoundary(**kwargs))

def test_k1_above_one_is_refused(lb, device):
    sim = box(lb, device)
    with pytest.raises(Exception, match="OPEN-5"):
        sim.boundary("x-", lb.CharacteristicBoundary(sigma=10.0, length=1.0))
        sim.boundary("x+", lb.CharacteristicBoundary())
        sim.run(1)

@pytest.mark.parametrize("kwargs", [{"sigma": "high"}, {"length": [1.0, 2.0]}, {"mach": "x"}, {"density": None}])
def test_wrong_types_are_refused(lb, device, kwargs):
    sim = box(lb, device)
    with pytest.raises((TypeError, ValueError, lb.ConfigurationError)):
        sim.boundary("x+", lb.CharacteristicBoundary(**kwargs))

def test_other_conditions_take_none_of_the_new_keys(lb):
    for cls in (lb.Wall, lb.MovingWall, lb.VelocityInlet, lb.EquilibriumBoundary, lb.PressureOutlet, lb.Periodic):
        params = set(inspect.signature(cls.__init__).parameters) - {"self"}
        assert not params & {"sigma", "length", "mach", "tangential_rate"}, cls.__name__

def test_keywords_equal_the_schema_keys_of_the_boundary_table(lb):
    from turbolbm import _turbolbm as ext
    table = {k.rpartition(".")[2] for k in ext._schema_keys() if k.rpartition(".")[0] == "boundary"}
    conds = [lb.Wall, lb.MovingWall, lb.VelocityInlet, lb.EquilibriumBoundary, lb.PressureOutlet, lb.CharacteristicBoundary]
    py = {p for c in [lb.Simulation.boundary] + [c.__init__ for c in conds] for p in inspect.signature(c).parameters if p != "self"}
    assert set(KEYS) <= table
    assert py == table, f"keywords without a key: {sorted(py - table)}; keys without a keyword: {sorted(table - py)}"

@pytest.mark.parametrize("name", ["rho", "u"])
def test_edit_at_an_open_cell_is_refused_naming_the_pass(lb, device, name):
    sim = box(lb, device)
    for face in ("x-", "x+", "y-", "y+"):
        sim.boundary(face, lb.CharacteristicBoundary())
    sim.geometry.add(lb.Box((7.5, 4.5, 0.5), (8.5, 5.5, 1.5)), kind="moving_wall", velocity=(0.0, 0.0, 0.0))
    sim.run(2)
    open_cell, input_cell = (15, 5, 1), (8, 5, 1)
    sim.fields[name].host()
    with pytest.raises(Exception) as err:
        with sim.fields[name].edit() as a:
            a[open_cell] = 1.01
    assert "OPEN-4" in str(err.value) and "open_target" in str(err.value), str(err.value)
    with sim.fields[name].edit() as a:
        a[input_cell] = 1.01
