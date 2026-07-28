"""Integration tests for `forest_acoustics.visualization.phase_diagrams` and
the `plot-phase-diagram` CLI command.

Covers: `plot_phase_diagram` (DataFrame input, parquet-path input, bare vs
`factor_`-prefixed factor-name resolution), `plot_pareto_front` (including
its exactly-2-objectives contract), the `plot-phase-diagram` CLI command
(success, missing-parquet failure, `--version` regression), and that the
package never imports matplotlib eagerly (only when a plotting function is
actually called).

All plotting happens through the lazy, `Agg`-backed import in
`phase_diagrams._import_pyplot`, so these tests are headless by
construction -- no `matplotlib.use(...)` call is needed here.
"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import pandas as pd
from click.testing import CliRunner

from forest_acoustics import __version__
from forest_acoustics.cli import main
from forest_acoustics.visualization import plot_pareto_front, plot_phase_diagram

_REPO_ROOT = Path(__file__).resolve().parents[2]


def _small_platform_comparison() -> pd.DataFrame:
    """A 2x2 (traversability x guild) factor grid with a clear winner each."""
    return pd.DataFrame(
        [
            {
                "factor_traversability": "low",
                "factor_guild": "ground",
                "richness_recall_mean__static": 0.9,
                "richness_recall_mean__uav": 0.4,
                "richness_recall_mean__ugv": 0.6,
                "best_platform": "static",
                "best_value": 0.9,
            },
            {
                "factor_traversability": "low",
                "factor_guild": "canopy",
                "richness_recall_mean__static": 0.5,
                "richness_recall_mean__uav": 0.8,
                "richness_recall_mean__ugv": 0.3,
                "best_platform": "uav",
                "best_value": 0.8,
            },
            {
                "factor_traversability": "high",
                "factor_guild": "ground",
                "richness_recall_mean__static": 0.5,
                "richness_recall_mean__uav": 0.4,
                "richness_recall_mean__ugv": 0.85,
                "best_platform": "ugv",
                "best_value": 0.85,
            },
            {
                "factor_traversability": "high",
                "factor_guild": "canopy",
                "richness_recall_mean__static": 0.4,
                "richness_recall_mean__uav": 0.75,
                "richness_recall_mean__ugv": 0.5,
                "best_platform": "uav",
                "best_value": 0.75,
            },
        ]
    )


# ---------------------------------------------------------------------------
# plot_phase_diagram
# ---------------------------------------------------------------------------


def test_plot_phase_diagram_writes_nonempty_png_from_dataframe(tmp_path: Path) -> None:
    df = _small_platform_comparison()
    out_path = tmp_path / "phase_diagram.png"

    result = plot_phase_diagram(df, "factor_traversability", "factor_guild", out_path=out_path)

    assert result == out_path
    assert out_path.is_file()
    assert out_path.stat().st_size > 0


def test_plot_phase_diagram_accepts_parquet_path(tmp_path: Path) -> None:
    df = _small_platform_comparison()
    parquet_path = tmp_path / "platform_comparison.parquet"
    df.to_parquet(parquet_path, index=False)
    out_path = tmp_path / "phase_diagram.png"

    result = plot_phase_diagram(
        parquet_path, "factor_traversability", "factor_guild", out_path=out_path
    )

    assert result == out_path
    assert out_path.is_file()
    assert out_path.stat().st_size > 0


def test_plot_phase_diagram_resolves_bare_and_prefixed_names(tmp_path: Path) -> None:
    df = _small_platform_comparison()

    bare_out = tmp_path / "bare.png"
    prefixed_out = tmp_path / "prefixed.png"

    plot_phase_diagram(df, "traversability", "guild", out_path=bare_out)
    plot_phase_diagram(df, "factor_traversability", "factor_guild", out_path=prefixed_out)

    assert bare_out.is_file() and bare_out.stat().st_size > 0
    assert prefixed_out.is_file() and prefixed_out.stat().st_size > 0


def test_plot_phase_diagram_mixed_bare_and_prefixed_names(tmp_path: Path) -> None:
    df = _small_platform_comparison()
    out_path = tmp_path / "mixed.png"

    result = plot_phase_diagram(df, "traversability", "factor_guild", out_path=out_path)

    assert result == out_path
    assert out_path.stat().st_size > 0


def test_plot_phase_diagram_unknown_factor_raises() -> None:
    df = _small_platform_comparison()
    import pytest

    with pytest.raises(ValueError, match="not found"):
        plot_phase_diagram(df, "nonexistent_factor", "guild", out_path="unused.png")


def test_plot_phase_diagram_single_value_axis(tmp_path: Path) -> None:
    """A factor axis with only one observed level renders a 1-wide/1-tall grid."""
    df = _small_platform_comparison()
    df = df.loc[df["factor_traversability"] == "low"].reset_index(drop=True)
    out_path = tmp_path / "single_axis.png"

    result = plot_phase_diagram(df, "factor_traversability", "factor_guild", out_path=out_path)

    assert result == out_path
    assert out_path.stat().st_size > 0


def test_plot_phase_diagram_multiple_rows_per_cell_takes_mode(tmp_path: Path) -> None:
    """Duplicate (x, y) combinations collapse via the mode of best_platform."""
    df = pd.DataFrame(
        [
            {"factor_a": "x1", "factor_b": "y1", "best_platform": "static"},
            {"factor_a": "x1", "factor_b": "y1", "best_platform": "static"},
            {"factor_a": "x1", "factor_b": "y1", "best_platform": "uav"},
            {"factor_a": "x2", "factor_b": "y1", "best_platform": "ugv"},
        ]
    )
    out_path = tmp_path / "collapsed.png"

    result = plot_phase_diagram(df, "factor_a", "factor_b", out_path=out_path)

    assert result == out_path
    assert out_path.stat().st_size > 0


def test_plot_phase_diagram_missing_best_platform_column_raises() -> None:
    df = pd.DataFrame([{"factor_a": "x1", "factor_b": "y1"}])
    import pytest

    with pytest.raises(ValueError, match="best_platform"):
        plot_phase_diagram(df, "factor_a", "factor_b", out_path="unused.png")


# ---------------------------------------------------------------------------
# plot_pareto_front
# ---------------------------------------------------------------------------


def _pareto_input_df() -> pd.DataFrame:
    return pd.DataFrame(
        [
            {"id": "A", "cost": 1.0, "error": 4.0},
            {"id": "B", "cost": 2.0, "error": 2.0},
            {"id": "C", "cost": 4.0, "error": 1.0},
            {"id": "D", "cost": 3.0, "error": 3.0},
            {"id": "E", "cost": 5.0, "error": 5.0},
        ]
    )


def test_plot_pareto_front_writes_nonempty_png(tmp_path: Path) -> None:
    df = _pareto_input_df()
    out_path = tmp_path / "pareto.png"

    result = plot_pareto_front(
        df,
        objectives=["cost", "error"],
        minimize=[True, True],
        out_path=out_path,
        label_col="id",
    )

    assert result == out_path
    assert out_path.is_file()
    assert out_path.stat().st_size > 0


def test_plot_pareto_front_without_label_col(tmp_path: Path) -> None:
    df = _pareto_input_df()
    out_path = tmp_path / "pareto_nolabel.png"

    result = plot_pareto_front(
        df, objectives=["cost", "error"], minimize={"cost": True, "error": True}, out_path=out_path
    )

    assert result == out_path
    assert out_path.stat().st_size > 0


def test_plot_pareto_front_requires_exactly_two_objectives() -> None:
    df = _pareto_input_df()
    import pytest

    with pytest.raises(ValueError, match="exactly 2 objectives"):
        plot_pareto_front(df, objectives=["cost"], minimize=[True], out_path="unused.png")

    with pytest.raises(ValueError, match="exactly 2 objectives"):
        plot_pareto_front(
            df,
            objectives=["cost", "error", "extra"],
            minimize=[True, True, True],
            out_path="unused.png",
        )


# ---------------------------------------------------------------------------
# CLI: plot-phase-diagram
# ---------------------------------------------------------------------------


def test_cli_plot_phase_diagram_writes_default_figure(tmp_path: Path) -> None:
    output_dir = tmp_path / "exp"
    output_dir.mkdir()
    _small_platform_comparison().to_parquet(output_dir / "platform_comparison.parquet", index=False)

    runner = CliRunner()
    result = runner.invoke(main, ["plot-phase-diagram", str(output_dir)])

    assert result.exit_code == 0, result.output
    default_out = output_dir / "figures" / "phase_diagram.png"
    assert default_out.is_file()
    assert default_out.stat().st_size > 0
    assert str(default_out) in result.output


def test_cli_plot_phase_diagram_explicit_factors_and_out(tmp_path: Path) -> None:
    output_dir = tmp_path / "exp"
    output_dir.mkdir()
    _small_platform_comparison().to_parquet(output_dir / "platform_comparison.parquet", index=False)
    custom_out = tmp_path / "custom" / "diagram.png"

    runner = CliRunner()
    result = runner.invoke(
        main,
        [
            "plot-phase-diagram",
            str(output_dir),
            "--factor-x",
            "traversability",
            "--factor-y",
            "guild",
            "-o",
            str(custom_out),
        ],
    )

    assert result.exit_code == 0, result.output
    assert custom_out.is_file()
    assert custom_out.stat().st_size > 0


def test_cli_plot_phase_diagram_missing_parquet_fails_cleanly(tmp_path: Path) -> None:
    empty_dir = tmp_path / "not_an_experiment"
    empty_dir.mkdir()

    runner = CliRunner()
    result = runner.invoke(main, ["plot-phase-diagram", str(empty_dir)])

    assert result.exit_code != 0
    assert "ERROR" in result.output


def test_cli_plot_phase_diagram_missing_dir_fails_cleanly(tmp_path: Path) -> None:
    missing_dir = tmp_path / "does_not_exist_at_all"

    runner = CliRunner()
    result = runner.invoke(main, ["plot-phase-diagram", str(missing_dir)])

    assert result.exit_code != 0
    assert "ERROR" in result.output


def test_cli_plot_phase_diagram_too_few_factor_columns_fails_cleanly(tmp_path: Path) -> None:
    output_dir = tmp_path / "exp"
    output_dir.mkdir()
    # Only one factor_* column present -> cannot auto-select 2.
    pd.DataFrame(
        [{"factor_traversability": "low", "best_platform": "static", "best_value": 0.9}]
    ).to_parquet(output_dir / "platform_comparison.parquet", index=False)

    runner = CliRunner()
    result = runner.invoke(main, ["plot-phase-diagram", str(output_dir)])

    assert result.exit_code != 0
    assert "ERROR" in result.output


# ---------------------------------------------------------------------------
# Regression: pre-existing CLI behavior untouched
# ---------------------------------------------------------------------------


def test_version_option_still_works() -> None:
    runner = CliRunner()
    result = runner.invoke(main, ["--version"])

    assert result.exit_code == 0
    assert __version__ in result.output


# ---------------------------------------------------------------------------
# matplotlib must not be imported eagerly
# ---------------------------------------------------------------------------


def test_visualization_package_import_does_not_eagerly_import_matplotlib() -> None:
    """`import forest_acoustics.visualization` alone must not pull in matplotlib.

    Run in a fresh subprocess so this is independent of whatever other tests
    in this same pytest session may have already imported matplotlib into
    `sys.modules`.
    """
    script = (
        "import sys\n"
        "import forest_acoustics.visualization\n"
        "assert 'matplotlib' not in sys.modules, "
        "'matplotlib was imported eagerly at package-import time'\n"
        "print('OK')\n"
    )
    result = subprocess.run(
        [sys.executable, "-c", script],
        cwd=_REPO_ROOT,
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    assert "OK" in result.stdout


def test_forest_acoustics_top_level_import_does_not_eagerly_import_matplotlib() -> None:
    script = (
        "import sys\n"
        "import forest_acoustics\n"
        "assert 'matplotlib' not in sys.modules, "
        "'matplotlib was imported eagerly by the top-level package'\n"
        "print('OK')\n"
    )
    result = subprocess.run(
        [sys.executable, "-c", script],
        cwd=_REPO_ROOT,
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    assert "OK" in result.stdout
