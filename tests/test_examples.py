"""Run every published script on CPU, including the optional integration examples."""

import runpy
from pathlib import Path

import pytest

EXAMPLES = Path(__file__).resolve().parents[1] / "examples"


def test_index_lists_each_script():
    index = (EXAMPLES / "README.md").read_text()
    for script in EXAMPLES.rglob("*.py"):
        assert f"]({script.relative_to(EXAMPLES).as_posix()})" in index


@pytest.mark.parametrize(
    "script",
    sorted(EXAMPLES.rglob("*.py")),
    ids=lambda path: str(path.relative_to(EXAMPLES)),
)
def test_script_runs(script, offline_examples):
    runpy.run_path(str(script), run_name="__main__")
