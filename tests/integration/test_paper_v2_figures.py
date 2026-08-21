"""The paper_v2 figure programme renders, and refuses to render bad data.

Two properties matter beyond "it runs". Validation must *gate* rendering, so a
table that stops reproducing a manuscript number produces no figure at all
rather than a plausible-looking wrong one. And the previous round's outputs
must be untouched, because `figures/paper_v1/` is the rollback reference.
"""

from __future__ import annotations

import importlib.util
import subprocess
import sys
import types
from pathlib import Path

import pytest

_REPO_ROOT = Path(__file__).resolve().parents[2]
_SCRIPTS_DIR = _REPO_ROOT / "scripts"
_DATA_DIR = _REPO_ROOT / "analysis" / "paper_v1" / "data"

pytestmark = pytest.mark.skipif(
    not (_DATA_DIR / "core_comparison.csv").exists(),
    reason="paper_v1 analysis tables are not present",
)


def _load_script_module(name: str) -> types.ModuleType:
    """Import `scripts/<name>.py` by file path (`scripts/` has no `__init__.py`)."""
    module_path = _SCRIPTS_DIR / f"{name}.py"
    spec = importlib.util.spec_from_file_location(f"_scripts_under_test.{name}", module_path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


figures_script = _load_script_module("make_paper_v2_figures")


def test_every_registered_builder_is_callable() -> None:
    assert len(figures_script.BUILDERS) == 12
    assert all(callable(builder) for builder in figures_script.BUILDERS.values())


def test_the_batch_renders_every_figure_with_its_plotted_values(tmp_path: Path) -> None:
    # A small n_boot keeps the test quick; the intervals it produces are not
    # the published ones and are never asserted on.
    code = figures_script.main(["--output", str(tmp_path), "--formats", "png", "--n-boot", "50"])
    assert code == 0

    for stem in figures_script.BUILDERS:
        assert (tmp_path / f"{stem}.png").exists(), f"{stem} produced no image"
        assert (tmp_path / "data" / f"{stem}.csv").exists(), f"{stem} produced no values"

    assert (tmp_path / "README.md").exists()
    assert (tmp_path / "figure_validation_report.txt").exists()


def test_validation_gates_rendering(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """A broken anchor must stop the build before a single figure is written."""
    validate = sys.modules["figures.paper_v2.validate"]
    real = validate.run_checks

    def sabotaged(data_dir: Path = validate.DATA_DIR):  # type: ignore[no-untyped-def]
        report = real(data_dir)
        report.checks.append(
            validate.Check(
                figure="fig02",
                name="deliberately broken anchor",
                expected="1",
                observed="2",
                passed=False,
            )
        )
        return report

    monkeypatch.setattr(validate, "run_checks", sabotaged)
    code = figures_script.main(["--output", str(tmp_path), "--formats", "png"])

    assert code == 1
    assert (tmp_path / "figure_validation_report.txt").exists()
    assert list(tmp_path.glob("*.png")) == [], "a figure was drawn from unvalidated data"


def test_the_published_metric_name_is_used_throughout(tmp_path: Path) -> None:
    figures_script.main(["--output", str(tmp_path), "--formats", "png", "--n-boot", "50"])
    readme = (tmp_path / "README.md").read_text(encoding="utf-8")
    assert "Support richness recall" in readme


def test_paper_v1_outputs_are_untouched(tmp_path: Path) -> None:
    """paper_v2 is additive; the previous round is the rollback reference."""
    v1 = _REPO_ROOT / "figures" / "paper_v1"
    if not v1.exists():
        pytest.skip("paper_v1 figures are not present")
    before = {p.name: p.stat().st_mtime_ns for p in v1.iterdir()}
    figures_script.main(["--output", str(tmp_path), "--formats", "png", "--n-boot", "50"])
    after = {p.name: p.stat().st_mtime_ns for p in v1.iterdir()}
    assert before == after


def test_rebuilding_is_byte_identical(tmp_path: Path) -> None:
    """Same code, same seed, same bytes -- across SEPARATE interpreter runs.

    The two builds must be separate processes. The failure this guards is a
    jitter seed derived from the builtin ``hash()`` of a platform name: CPython
    salts string hashing once per interpreter, so two in-process builds agree
    with each other and only a fresh process reveals the drift. The figures
    still look right either way, so nothing but a byte comparison catches it.
    """
    first, second = tmp_path / "a", tmp_path / "b"
    for out in (first, second):
        result = subprocess.run(
            [
                sys.executable,
                str(_SCRIPTS_DIR / "make_paper_v2_figures.py"),
                "--output",
                str(out),
                "--formats",
                "png",
                "--n-boot",
                "50",
            ],
            capture_output=True,
            text=True,
            check=False,
        )
        assert result.returncode == 0, result.stderr

    for stem in figures_script.BUILDERS:
        assert (first / f"{stem}.png").read_bytes() == (second / f"{stem}.png").read_bytes(), (
            f"{stem} is not reproducible across separate interpreter runs"
        )
