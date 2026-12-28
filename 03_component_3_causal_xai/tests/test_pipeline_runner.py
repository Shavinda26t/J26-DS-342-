"""The pipeline runner lists every main script once, in a valid order."""

import importlib.util
import re

import pytest

from conftest import COMPONENT_ROOT

SCRIPTS_DIR = COMPONENT_ROOT / "scripts"
LEGACY_DIR = SCRIPTS_DIR / "legacy"

# Utility scripts that are not pipeline steps.
NOT_STEPS = {"profile_q4_dataset.py", "test_dataset_access.py"}


def _load_runner():
    spec = importlib.util.spec_from_file_location(
        "run_pipeline", COMPONENT_ROOT / "run_pipeline.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


runner = _load_runner()


def test_every_step_script_exists():
    for _, script, _, _ in runner.STEPS:
        assert (SCRIPTS_DIR / script).is_file(), script


def test_every_main_script_is_a_step_exactly_once():
    listed = [script for _, script, _, _ in runner.STEPS]
    assert len(listed) == len(set(listed))
    on_disk = {p.name for p in SCRIPTS_DIR.glob("*.py")} - NOT_STEPS
    assert on_disk == set(listed)


def test_step_ids_match_script_prefixes():
    for step_id, script, _, _ in runner.STEPS:
        assert script.split("_", 1)[0] == step_id


def test_legacy_scripts_are_not_steps_and_resolve_the_component_root():
    legacy = sorted(LEGACY_DIR.glob("*.py"))
    assert legacy, "expected superseded scripts under scripts/legacy/"
    listed = {script for _, script, _, _ in runner.STEPS}
    for path in legacy:
        assert path.name not in listed
        source = path.read_text(encoding="utf-8")
        assert "Path(__file__).resolve().parents[2]" in source, path.name


def test_documented_dependencies_run_in_order():
    order = runner.STEP_IDS
    must_precede = [
        ("08b", "09b"),  # splits before training
        ("09b", "14b"),
        ("09b", "16e"),  # calibration uses the deployed model
        ("14b", "16b"),  # SHAP stability reuses the 14b folds
        ("12f", "12g"),
        ("12h", "16a"),
        ("12f", "16f"),  # placebo re-uses the 12f matching inputs
        ("16c", "13i"),  # backend reads the two-tier summary
        ("13h", "13i"),
    ]
    for before, after in must_precede:
        assert order.index(before) < order.index(after), (before, after)


def test_select_steps_ranges_and_optional():
    full = runner.select_steps()
    assert all(not optional for *_, optional in full)
    with_optional = runner.select_steps(with_optional=True)
    assert len(with_optional) == len(runner.STEPS)

    part = [s[0] for s in runner.select_steps("09b", "16e")]
    assert part[0] == "09b" and part[-1] == "16e"
    assert "09c" not in part

    assert [s[0] for s in runner.select_steps(only=["16e", "09c"])] == ["09c", "16e"]

    with pytest.raises(SystemExit):
        runner.select_steps("13i", "09b")
    with pytest.raises(SystemExit):
        runner.select_steps(only=["99z"])


def test_readme_names_every_step_script():
    readme = (COMPONENT_ROOT / "README.md").read_text(encoding="utf-8")
    documented = set(re.findall(r"`(\d\d[a-z]?_[a-z0-9_]+\.py)`", readme))
    for _, script, _, _ in runner.STEPS:
        assert script in documented, script
