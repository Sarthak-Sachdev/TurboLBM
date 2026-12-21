import importlib

import pytest

NAMES = [
    "Units", "SRT", "TRT", "MRT", "Subgrid", "Simulation", "BodyForce",
    "Sphere", "Box", "Cylinder", "Cone", "Torus", "HalfSpace", "Body",
    "Wall", "MovingWall", "VelocityInlet", "EquilibriumBoundary", "PressureOutlet", "Periodic",
    "Fields", "Mesh", "Probes", "PlaneSample", "Reduce", "RunningStatistics",
    "ConfigurationError", "NumericalError",
]
SIM_ATTRS = [
    "add", "geometry", "boundary", "init", "diagnostics", "forces", "output", "checkpoint", "write_checkpoint",
    "set_parameter", "finalize", "run", "time", "stopped", "describe", "warnings", "fields", "restart", "reinitialize",
]

def test_wiring_build_info():
    ext = importlib.import_module("turbolbm._turbolbm")
    info = ext._build_info()
    assert isinstance(info, str) and info.startswith("turbolbm ")

@pytest.mark.parametrize("name", NAMES)
def test_api_names(lb, name):
    assert hasattr(lb, name), f"turbolbm.{name} is missing"

@pytest.mark.parametrize("attr", SIM_ATTRS)
def test_api_names_simulation(lb, attr):
    assert hasattr(lb.Simulation, attr), f"Simulation.{attr} is missing"

def test_error_classes(lb):
    assert issubclass(lb.ConfigurationError, RuntimeError)
    assert issubclass(lb.NumericalError, Exception)
    assert not issubclass(lb.NumericalError, ValueError)
    assert not issubclass(lb.ConfigurationError, ValueError)

RESERVED = [
    ("Probes", ([(1.0, 1.0, 1.0)],), {"fields": ["u"], "every": 10, "flush": 1000}, "IO-11"),
    ("PlaneSample", (), {}, "IO-11"),
    ("Reduce", (), {}, "IO-10"),
    ("RunningStatistics", ("u",), {"moments": ("mean",), "start": 0, "every": 10}, "IO-12"),
]

@pytest.mark.parametrize("name,args,kwargs,req", RESERVED)
def test_api_names_reserved(lb, name, args, kwargs, req):
    with pytest.raises(NotImplementedError) as e:
        getattr(lb, name)(*args, **kwargs)
    assert req in str(e.value)
    assert "not supported yet" in str(e.value)

def test_api_names_reserved_reinitialize(lb, device):
    sim = lb.Simulation(shape=(4, 4, 1), lattice="D2Q9", collision=lb.TRT(viscosity=0.1), devices=device)
    with pytest.raises(NotImplementedError) as e:
        sim.reinitialize(((0, 0, 0), (2, 2, 1)), 1.0, (0.0, 0.0, 0.0))
    assert "ARCH-25" in str(e.value) and "not supported yet" in str(e.value)

def test_bodyforce_dispatch(lb, device):
    sim = lb.Simulation(shape=(8, 8, 8), lattice="D3Q19", collision=lb.TRT(viscosity=0.1), devices=device)
    body = sim.geometry.add(lb.Sphere((4.0, 4.0, 4.0), 2.0), kind="wall")
    with pytest.raises(TypeError):
        sim.add(lb.BodyForce(body))
    with pytest.raises(TypeError):
        sim.diagnostics.add(lb.BodyForce((1e-5, 0.0, 0.0)))
    sim.add(lb.BodyForce((1e-5, 0.0, 0.0)))
    sim.diagnostics.add(lb.BodyForce(body, every=100))
