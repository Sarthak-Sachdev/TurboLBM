import inspect

import pytest

def box(lb, device, shape=(16, 12, 4)):
    return lb.Simulation(shape=shape, lattice="D3Q19", collision=lb.SRT(viscosity=0.05), storage="f32", devices=device)

def test_the_signature_and_the_per_model_default(lb):
    params = inspect.signature(lb.Subgrid.__init__).parameters
    assert [p for p in params if p != "self"] == ["model", "constant"]
    assert params["model"].default == "smagorinsky"
    assert params["constant"].default is None
    assert lb.Subgrid("wale").constant == 0.5
    assert lb.Subgrid("wale", constant=None).constant == 0.5
    assert lb.Subgrid().constant == 0.1
    assert lb.Subgrid("smagorinsky").constant == 0.1
    assert lb.Subgrid("wale", 0.325).constant == 0.325
    assert lb.Subgrid("wale", constant=0.7).constant == 0.7
    assert lb.Subgrid("smagorinsky", constant=0.2).constant == 0.2
    assert lb.Subgrid("wale").model == "wale"

def test_wale_runs_with_and_without_constant(lb, device):
    for sub in (lb.Subgrid("wale"), lb.Subgrid("wale", constant=0.7), lb.Subgrid("smagorinsky"), lb.Subgrid()):
        sim = box(lb, device)
        sim.add(sub)
        sim.run(2)
        assert not any("WALE-3" in w for w in sim.warnings())

@pytest.mark.parametrize("constant", [-0.1, 4.5])
def test_constant_outside_the_range_is_refused(lb, device, constant):
    sim = box(lb, device)
    with pytest.raises(Exception, match="WALE-3"):
        sim.add(lb.Subgrid("wale", constant=constant))
        sim.run(1)

@pytest.mark.parametrize("constant", [0.0, 1.0, 4.0])
def test_constants_at_the_edges_are_accepted(lb, device, constant):
    sim = box(lb, device)
    sim.add(lb.Subgrid("wale", constant=constant))
    sim.run(1)
    has = any("WALE-3" in w for w in sim.warnings())
    assert has == (constant > 1.0), sim.warnings()

def test_constant_above_one_is_accepted_with_a_warning(lb, device):
    sim = box(lb, device)
    sim.add(lb.Subgrid("wale", constant=1.5))
    sim.run(1)
    assert any("WALE-3" in w for w in sim.warnings()), sim.warnings()

def test_smagorinsky_range_is_unchanged(lb, device):
    sim = box(lb, device)
    with pytest.raises(Exception, match="CORE-29"):
        sim.add(lb.Subgrid("smagorinsky", constant=1.5))
        sim.run(1)

def test_an_unknown_model_is_refused_naming_the_list(lb, device):
    sim = box(lb, device)
    with pytest.raises(Exception) as err:
        sim.add(lb.Subgrid("vreman", constant=0.1))
        sim.run(1)
    text = str(err.value)
    assert "CORE-29" in text, text
    assert "smagorinsky, wale" in text, text

def test_subgrid_keywords_are_keys_of_the_module_table(lb):
    from turbolbm import _turbolbm as ext
    table = {k.rpartition(".")[2] for k in ext._schema_keys() if k.rpartition(".")[0] == "simulation.modules"}
    kw = {p for p in inspect.signature(lb.Subgrid.__init__).parameters if p != "self"}
    assert kw == {"model", "constant"}
    assert kw <= table, f"keywords without a key: {sorted(kw - table)}"
