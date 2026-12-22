"""The installed package contains every subpackage and the data the environment needs."""

import importlib
from pathlib import Path

import pytest

tomllib = pytest.importorskip("tomllib")  # Python 3.11+

PKG = Path(__file__).resolve().parents[1]
PYPROJECT = tomllib.loads((PKG / "pyproject.toml").read_text())
CONFIG = PYPROJECT["tool"]["setuptools"]


def test_every_subpackage_is_packaged():
    on_disk = {
        "parkinsons_Motor." + p.parent.name
        for p in PKG.glob("*/__init__.py")
        if not p.parent.name.startswith(".")
    }
    assert on_disk <= set(CONFIG["packages"])


def test_calibration_data_is_packaged():
    patterns = CONFIG["package-data"]["parkinsons_Motor"]
    results = sorted((PKG / "fleming-model-based-brain" / "Model_Results").glob("*.csv"))
    assert results
    for path in results:
        rel = path.relative_to(PKG)
        assert any(rel.match(pattern) for pattern in patterns), rel


def test_project_scripts_resolve_and_are_callable():
    scripts = PYPROJECT.get("project", {}).get("scripts", {})
    assert scripts, "[project.scripts] in pyproject.toml must not be empty"
    for script, target in scripts.items():
        module_name, sep, attr_path = target.partition(":")
        assert sep and module_name and attr_path, (
            f"Script {script!r} has invalid entry-point target {target!r}"
        )
        obj = importlib.import_module(module_name)
        for attr in attr_path.split("."):
            assert hasattr(obj, attr), (
                f"Script {script!r} target {target!r} is missing attribute {attr!r}"
            )
            obj = getattr(obj, attr)
        assert callable(obj), f"Script {script!r} target {target!r} is not callable"
