import json
import subprocess
import sys
from pathlib import Path
from typing import Literal, get_args, get_origin

import pytest

import auxinax
import auxinax.finetune as axft
from auxinax import integrations, optim, schedules

V3_PUBLIC_API = json.loads(Path(__file__).with_name("public_api_v3.json").read_text())


def test_base_import_leaves_optional_modules_unloaded():
    loaded = subprocess.check_output(
        [sys.executable, "-c", "import auxinax, sys\nprint(*sys.modules, sep='\\n')"],
        text=True,
    ).splitlines()
    optional = {
        "equinox",
        "lignax",
        "meristax",
        "auxinax.finetune",
        "auxinax.integrations",
    }
    assert not optional.intersection(loaded)


def test_public_typing_aliases_preserve_runtime_introspection():
    assert get_origin(auxinax.MomentumAccumulator) is Literal
    assert get_args(auxinax.MomentumAccumulator) == ("ema", "heavy_ball")
    assert auxinax.MuonNsCoeffs is auxinax.NsCoeffs
    assert str in get_args(auxinax.NsCoeffs)


@pytest.mark.parametrize(
    "module",
    (auxinax, optim, schedules, axft, integrations),
    ids=lambda module: module.__name__,
)
def test_v3_public_api(module):
    expected = V3_PUBLIC_API[module.__name__]
    assert sorted(module.__all__) == expected, (
        f"{module.__name__} public API changed; review compatibility and update "
        "the v3 baseline only for an intentional release change"
    )
    for name in expected:
        assert hasattr(module, name), f"{module.__name__}.{name}"
