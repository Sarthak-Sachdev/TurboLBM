import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))

@pytest.fixture(scope="session")
def gfx(lb):
    from turbolbm import _turbolbm as e
    if not hasattr(e, "graphics"):
        pytest.fail("interface missing: turbolbm._turbolbm.graphics")
    if not e.graphics:
        pytest.skip("build without graphics (TURBOLBM_GRAPHICS=OFF)")
    for n in ("Images", "Camera", "Motion"):
        if not hasattr(lb, n):
            pytest.fail(f"interface missing: lb.{n}")
    return lb

@pytest.fixture(scope="module")
def work(tmp_path_factory):
    return tmp_path_factory.mktemp("m67"), {}
