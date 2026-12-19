import importlib
import json
import subprocess
import sys
from pathlib import Path
from typing import Literal, get_args, get_origin

import pytest

import auxinax
import auxinax.training as axt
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
        "auxinax.training",
        "auxinax.integrations",
    }
    assert not optional.intersection(loaded)


def test_retired_finetune_namespace_is_unavailable():
    with pytest.raises(ModuleNotFoundError) as error:
        importlib.import_module("auxinax.finetune")
    assert error.value.name == "auxinax.finetune"


def test_lazy_integrations_import_firewall():
    for snippet, forbidden in (
        (
            "import auxinax.training, sys\nprint(*sys.modules, sep='\\n')",
            {"equinox", "lignax", "meristax", "auxinax.integrations"},
        ),
        (
            "import auxinax.integrations, sys\nprint(*sys.modules, sep='\\n')",
            {
                "equinox",
                "lignax",
                "meristax",
                "auxinax.training",
                "auxinax.integrations.lignax",
                "auxinax.integrations.meristax",
            },
        ),
        (
            "import auxinax.integrations.lignax, sys\nprint(*sys.modules, sep='\\n')",
            {
                "equinox",
                "lignax",
                "meristax",
                "auxinax.training",
                "auxinax.integrations.meristax",
            },
        ),
        (
            "import auxinax.integrations.meristax, sys\nprint(*sys.modules, sep='\\n')",
            {"lignax", "auxinax.integrations.lignax"},
        ),
    ):
        loaded = subprocess.check_output(
            [sys.executable, "-c", snippet],
            text=True,
        ).splitlines()
        assert not forbidden.intersection(loaded), (
            f"Unexpected modules loaded for {snippet!r}: {forbidden.intersection(loaded)}"
        )


def test_public_typing_aliases_preserve_runtime_introspection():
    assert get_origin(auxinax.MomentumAccumulator) is Literal
    assert get_args(auxinax.MomentumAccumulator) == ("ema", "heavy_ball")
    assert auxinax.MuonNsCoeffs is auxinax.NsCoeffs
    assert str in get_args(auxinax.NsCoeffs)


@pytest.mark.parametrize(
    "module",
    (auxinax, optim, schedules, axt, integrations),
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
