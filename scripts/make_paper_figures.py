"""Render the manuscript figures from the corrected (v2) results.

    python scripts/make_paper_figures.py --results results/corrected_v2 --output figures/generated
    python scripts/make_paper_figures.py --only fig02 fig04 --formats pdf png

Reads only the parquet tables already written by the experiment runner and the
comparison script; writes only into ``--output``. Nothing under ``results/``,
``configs/`` or ``src/`` is touched.

Every figure also emits the values it plotted (``data/<stem>.csv``) and a
section in ``README.md`` recording its sources, the factors held fixed, any
factors pooled and why, and what was excluded. A figure whose tier is missing is
skipped with a message rather than aborting the run, so the pipeline works
against a partial tree and against the future 100-replication outputs without
modification.
"""

from __future__ import annotations

import argparse
import sys
import traceback
from datetime import UTC, datetime
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "scripts"))

from figures import (  # noqa: E402
    fig02_platform_preference,
    fig03_duration_attrition,
    fig04_traversability,
    fig05_ugv_payload_ablation,
    figS1_disturbance_mechanisms,
    figS2_winner_transitions,
    figS3_propagation,
    figS4_occupancy_diagnostic,
    figS5_vertical_strata,
)
from figures.data import FigureContext, FigureData  # noqa: E402
from figures.style import FORMATS, apply_style  # noqa: E402

#: Ordered so the README reads main text first, then supporting information.
BUILDERS = {
    "fig02": fig02_platform_preference.build,
    "fig03": fig03_duration_attrition.build,
    "fig04": fig04_traversability.build,
    "fig05": fig05_ugv_payload_ablation.build,
    "figS1": figS1_disturbance_mechanisms.build,
    "figS2": figS2_winner_transitions.build,
    "figS3": figS3_propagation.build,
    "figS4": figS4_occupancy_diagnostic.build,
    "figS5": figS5_vertical_strata.build,
}


def _readme(results: list[FigureData], ctx: FigureContext, skipped: list[tuple[str, str]]) -> Path:
    lines = [
        "# Generated manuscript figures",
        "",
        f"Source results: `{ctx.results_dir}`  ",
        f"Generated: {datetime.now(UTC).strftime('%Y-%m-%d %H:%M UTC')}  ",
        f"Command: `python scripts/make_paper_figures.py --results {ctx.results_dir} "
        f"--output {ctx.output_dir}`",
        "",
        "Regenerate with the same command; figures are deterministic given the",
        f"results tree and `--seed {ctx.seed}` (bootstrap resampling only).",
        "",
        "## Metric policy",
        "",
        "Platform-selection figures use only `support_richness_recall`,",
        "`rare_species_detection_probability`, `false_absence_rate`, `source_recall`",
        "and the absolute per-stratum recalls / false-absence rates.",
        "",
        "`occupancy_map_rmse`, `support_occupancy_rmse`, the subset-scoped",
        "`richness_recall`, `vertical_guild_bias` and `localization_capability_proxy_m`",
        "are diagnostics only and appear solely in labelled supplementary figures.",
        "This is enforced in code (`scripts/figures/data.py::assert_headline`), not by",
        "convention, and it is deliberately stricter than the `headline_metric` column",
        "in `analysis/*_comparison.parquet`.",
        "",
        "## Uncertainty",
        "",
        "Intervals are 95% percentile bootstrap intervals resampling `truth_id`",
        "*blocks*, not rows: every platform in a comparison group observed the same",
        "latent truth per replication, and resampling blocks preserves that pairing.",
        f"Bootstrap draws: {ctx.n_boot}; seed: {ctx.seed}.",
        "",
        "## Grouping",
        "",
        "All grouping uses `factor_platform` (the manifest identity), never the engine",
        "`platform` column, which reports `ugv_array` as `ugv`.",
        "",
        "Infeasible replications are excluded from metric means (they carry no metric",
        "values) but are always retained in infeasibility denominators, and every",
        "exclusion is reported below.",
        "",
        "---",
        "",
    ]

    for result in results:
        lines.append(f"## {result.stem} — {result.title}")
        lines.append("")
        for note in result.notes:
            lines.append(f"- {note}")
        written = ", ".join(f"`{p.name}`" for p in result.paths)
        lines.append(f"- files: {written}")
        if not result.table.empty:
            lines.append(f"- plotted values: `data/{result.stem}.csv` ({len(result.table)} rows)")
        lines.append("")

    if skipped:
        lines.extend(["## Skipped", ""])
        lines.extend(f"- `{name}`: {reason}" for name, reason in skipped)
        lines.append("")

    path = ctx.output_dir / "README.md"
    path.write_text("\n".join(lines), encoding="utf-8")
    return path


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", default="results/corrected_v2", type=Path)
    parser.add_argument("--output", default="figures/generated", type=Path)
    parser.add_argument("--only", nargs="*", default=None, choices=sorted(BUILDERS))
    parser.add_argument("--formats", nargs="*", default=list(FORMATS))
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--n-boot", type=int, default=2000)
    args = parser.parse_args()

    if not args.results.exists():
        print(f"ERROR: results directory not found: {args.results}", file=sys.stderr)
        return 2

    ctx = FigureContext(
        results_dir=args.results,
        output_dir=args.output,
        formats=tuple(args.formats),
        seed=args.seed,
        n_boot=args.n_boot,
        repo_root=REPO_ROOT,
    )
    ctx.output_dir.mkdir(parents=True, exist_ok=True)
    apply_style()

    selected = args.only or list(BUILDERS)
    built: list[FigureData] = []
    skipped: list[tuple[str, str]] = []

    for name in selected:
        try:
            result = BUILDERS[name](ctx)
        except Exception as exc:  # noqa: BLE001 - one bad figure must not stop the rest
            print(f"  {name}: FAILED — {exc}", file=sys.stderr)
            traceback.print_exc()
            skipped.append((name, f"failed: {exc}"))
            continue
        if result is None:
            print(f"  {name}: skipped (required results not present)")
            skipped.append((name, "required results not present"))
            continue
        result.write_table(ctx)
        built.append(result)
        print(f"  {name}: {', '.join(p.name for p in result.paths)}")

    readme = _readme(built, ctx, skipped)
    print(f"\n{len(built)} figures written to {ctx.output_dir}; provenance in {readme}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
