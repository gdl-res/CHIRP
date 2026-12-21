"""Quality-control assertions for the platform-sensitivity program.

Two kinds of check live here.

*Pre-flight* checks run against the manifests alone, before any simulation, and
exist because the program's compute saving rests on a fragile property: a sweep
manifest borrows its comparator platforms from a reference manifest by joining
on ``truth_id``. That join is silent when it fails -- a manifest edited with its
own master seed, or a different replication count, produces a disjoint truth set
and yields an empty comparison rather than an error. Catching that before a
multi-hour batch, not after, is the whole point.

*Post-hoc* checks run against the written replication tables and pin the
properties the analysis depends on: that paired platforms really did observe one
truth, that swept parameters really did reach the observation model, and that no
reported mean has an unknown denominator.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING

import yaml

from forest_acoustics.config.models import ExperimentManifest
from forest_acoustics.experiments.matrix import generate_scenarios

if TYPE_CHECKING:
    import pandas as pd

__all__ = [
    "CheckResult",
    "check_manifest_family",
    "check_no_duplicate_platform_rows",
    "check_paired_truth_within_groups",
    "check_platform_column_is_the_manifest_identity",
    "check_no_accidental_pooling",
    "check_swept_parameter_reached_model",
    "check_swept_categorical_reached_model",
    "check_swept_parameter_is_monotonic",
    "check_ugv_array_distinct_from_ugv",
    "check_every_varied_factor_is_a_cell_column",
    "check_denominators_present",
    "check_failures_are_not_infeasibility",
    "load_manifest",
]

#: The manifest identity to group on. The engine's `platform` column reports
#: `ugv_array` as `ugv`, so grouping on it silently merges two platforms.
PLATFORM_COL = "factor_platform"


@dataclass
class CheckResult:
    """The outcome of one quality-control check."""

    name: str
    passed: bool
    detail: str
    context: dict[str, object] = field(default_factory=dict)

    def __str__(self) -> str:
        return f"[{'PASS' if self.passed else 'FAIL'}] {self.name}: {self.detail}"


def load_manifest(path: str | Path) -> ExperimentManifest:
    with open(path, encoding="utf-8") as f:
        return ExperimentManifest.model_validate(yaml.safe_load(f))


def check_manifest_family(
    sweep_paths: list[str | Path], reference_path: str | Path
) -> list[CheckResult]:
    """Pre-flight: can every sweep in this family be joined to its reference?

    Checks the three things that break a join, in the order they bite:
    the master seed, the replication count, and the set of latent-truth digests
    the manifests will generate. The digest check is the real one -- the first
    two are the usual *causes* of a digest mismatch, reported separately so the
    failure names its own fix.
    """
    reference = load_manifest(reference_path)
    ref_digests = {cell.truth_digest for cell in generate_scenarios(reference)}
    ref_name = Path(reference_path).name
    results: list[CheckResult] = []

    for path in sweep_paths:
        sweep = load_manifest(path)
        name = Path(path).name

        results.append(
            CheckResult(
                "master_seed matches reference",
                sweep.master_seed == reference.master_seed,
                f"{name} seed={sweep.master_seed}, {ref_name} seed={reference.master_seed}",
                {"manifest": name},
            )
        )
        results.append(
            CheckResult(
                "replications match reference",
                sweep.replications == reference.replications,
                f"{name} n={sweep.replications}, {ref_name} n={reference.replications}",
                {"manifest": name},
            )
        )

        digests = {cell.truth_digest for cell in generate_scenarios(sweep)}
        missing = digests - ref_digests
        results.append(
            CheckResult(
                "sweep truth digests are covered by the reference",
                not missing,
                (
                    f"{name}: all {len(digests)} digests present in {ref_name}"
                    if not missing
                    else f"{name}: {len(missing)} of {len(digests)} digests absent from {ref_name}"
                ),
                {"manifest": name, "n_missing": len(missing)},
            )
        )
    return results


def check_paired_truth_within_groups(frame: pd.DataFrame) -> CheckResult:
    """Post-hoc: every platform in a comparison group observed one truth.

    A comparison group is the scenario cell with the platform factor removed,
    so all its rows are by construction meant to share a latent truth. If they
    do not, the paired design is broken and every paired difference in that
    group is a comparison of two different worlds.
    """
    if "comparison_group_id" not in frame or "truth_id" not in frame:
        return CheckResult(
            "paired truth within comparison groups",
            False,
            "frame lacks comparison_group_id or truth_id",
        )
    per_group = frame.groupby(["comparison_group_id", "replication_id"])["truth_id"].nunique()
    bad = int((per_group > 1).sum())
    return CheckResult(
        "paired truth within comparison groups",
        bad == 0,
        f"{len(per_group)} group-replications checked, {bad} with more than one truth_id",
        {"n_groups": int(len(per_group)), "n_bad": bad},
    )


def check_no_duplicate_platform_rows(
    frame: pd.DataFrame, *, extra_keys: list[str] | None = None
) -> CheckResult:
    """Post-hoc: one row per (truth, platform, factor level).

    Concatenating a sweep with its reference is exactly the operation that can
    introduce a duplicate -- if the reference's nominal cell is also present in
    the sweep, the platform appears twice against one truth and any mean over
    it is silently weighted. This must be checked before pairing, not after.
    """
    keys = ["truth_id", PLATFORM_COL, *(extra_keys or [])]
    missing = [k for k in keys if k not in frame]
    if missing:
        return CheckResult("no duplicate platform rows", False, f"frame lacks {missing}")
    counts = frame.groupby(keys, dropna=False).size()
    duplicated = int((counts > 1).sum())
    return CheckResult(
        "no duplicate platform rows",
        duplicated == 0,
        f"{len(counts)} keys checked, {duplicated} appearing more than once",
        {"n_keys": int(len(counts)), "n_duplicated": duplicated},
    )


def check_swept_parameter_reached_model(
    frame: pd.DataFrame, *, factor_column: str, realized_column: str, expected: dict[str, float]
) -> CheckResult:
    """Post-hoc: the requested factor level is what the platform actually used.

    `expected` maps each factor level to the value the platform should report
    in `realized_column`. A sweep whose parameter never reached the observation
    model looks exactly like a sweep whose parameter has no effect, and the
    difference between those two is the difference between a bug and a finding.
    """
    for column in (factor_column, realized_column):
        if column not in frame:
            return CheckResult(
                f"{factor_column} reaches {realized_column}",
                False,
                f"frame lacks {column}",
            )
    observed = frame.groupby(factor_column)[realized_column].agg(["min", "max"])
    mismatches = {
        level: (float(row["min"]), float(row["max"]))
        for level, row in observed.iterrows()
        if level in expected
        and not (
            abs(row["min"] - expected[level]) < 1e-9 and abs(row["max"] - expected[level]) < 1e-9
        )
    }
    unseen = sorted(set(expected) - set(observed.index))
    passed = not mismatches and not unseen
    detail = (
        f"{len(expected)} levels verified against {realized_column}"
        if passed
        else f"mismatched={mismatches or '{}'} missing={unseen}"
    )
    return CheckResult(
        f"{factor_column} reaches {realized_column}",
        passed,
        detail,
        {"n_levels": len(expected), "n_mismatched": len(mismatches)},
    )


def check_platform_column_is_the_manifest_identity(frame: pd.DataFrame) -> CheckResult:
    """Positive control that `factor_platform` and `platform` really do differ.

    Every grouping in this programme uses `factor_platform`, because the engine's
    `platform` column reports `ugv_array` as `ugv` and grouping on it would
    silently merge two platforms into one. Asserting that the distinction is
    real -- rather than assuming it -- is what makes the convention worth
    following: if the two columns ever agreed everywhere, the convention would
    be untested and a later refactor could quietly drop it.
    """
    if PLATFORM_COL not in frame or "platform" not in frame:
        return CheckResult(
            "factor_platform is the manifest identity, not the engine column",
            False,
            f"frame lacks {PLATFORM_COL} or platform",
        )
    array_rows = frame[frame[PLATFORM_COL] == "ugv_array"]
    if array_rows.empty:
        return CheckResult(
            "factor_platform is the manifest identity, not the engine column",
            True,
            "no ugv_array rows present, so the columns cannot disagree here",
        )
    engine = set(array_rows["platform"].unique())
    return CheckResult(
        "factor_platform is the manifest identity, not the engine column",
        engine == {"ugv"},
        (
            f"{len(array_rows)} ugv_array rows all report engine platform 'ugv', "
            "so grouping on the engine column would have merged them with the UGV"
            if engine == {"ugv"}
            else f"ugv_array rows report engine platform {sorted(engine)}"
        ),
        {"n_rows": int(len(array_rows))},
    )


def check_no_accidental_pooling(
    table: pd.DataFrame, *, cell_columns: Sequence[str], expected_cells: int
) -> CheckResult:
    """The summarized table has one group per scenario cell, no more and no less.

    An accidental pool shows up as *fewer* distinct cells than the factor grid
    defines -- the giveaway being a row count that does not match the
    combinatorial expectation. Counting is the only way to see it: a pooled mean
    looks exactly like an unpooled one.
    """
    missing = [column for column in cell_columns if column not in table.columns]
    if missing:
        return CheckResult("no accidental pooling", False, f"table lacks {missing}")
    observed = int(table.groupby(list(cell_columns), dropna=False).ngroups)
    return CheckResult(
        "no accidental pooling",
        observed == expected_cells,
        f"{observed} distinct scenario cells against {expected_cells} expected "
        f"from {list(cell_columns)}",
        {"observed": observed, "expected": expected_cells},
    )


def check_swept_categorical_reached_model(
    frame: pd.DataFrame, *, factor_column: str, realized_column: str, expected: dict[str, str]
) -> CheckResult:
    """The categorical counterpart of `check_swept_parameter_reached_model`.

    Route policy and station placement are names, not numbers, so the numeric
    check cannot verify them. The failure it guards against is the same and was
    real: `resolved_policy` read the platform YAML and ignored per-manifest
    overrides, so a sweep over three route policies recorded one constant value
    for all of them.
    """
    for column in (factor_column, realized_column):
        if column not in frame:
            return CheckResult(
                f"{factor_column} reaches {realized_column}", False, f"frame lacks {column}"
            )
    observed = frame.groupby(factor_column)[realized_column].agg(lambda s: sorted(set(s)))
    mismatches = {
        level: values
        for level, values in observed.items()
        if level in expected and values != [expected[level]]
    }
    unseen = sorted(set(expected) - set(observed.index))
    passed = not mismatches and not unseen
    return CheckResult(
        f"{factor_column} reaches {realized_column}",
        passed,
        f"{len(expected)} levels verified against {realized_column}"
        if passed
        else f"mismatched={mismatches or '{}'} missing={unseen}",
        {"n_levels": len(expected), "n_mismatched": len(mismatches)},
    )


def check_swept_parameter_is_monotonic(
    frame: pd.DataFrame, *, factor_column: str, realized_column: str, order: Sequence[str]
) -> CheckResult:
    """The realized value rises with the requested level, and levels stay distinct.

    For parameters the model transforms before use -- waypoint counts are scaled
    by survey area and then capped by endurance -- the exact realized value is
    not predictable from the manifest, so equality would be false precision.
    Monotone and distinct is the strongest honest assertion: it still catches a
    sweep that never reached the model, which would show every level identical.
    """
    for column in (factor_column, realized_column):
        if column not in frame:
            return CheckResult(
                f"{factor_column} moves {realized_column}", False, f"frame lacks {column}"
            )
    means = frame.groupby(factor_column)[realized_column].mean()
    present = [level for level in order if level in means.index]
    values = [float(means[level]) for level in present]
    monotone = all(a < b for a, b in zip(values, values[1:], strict=False))
    distinct = len(set(values)) == len(values)
    passed = bool(monotone and distinct and len(present) == len(order))
    return CheckResult(
        f"{factor_column} moves {realized_column}",
        passed,
        f"{dict(zip(present, [round(v, 3) for v in values], strict=True))}"
        + ("" if passed else "  -- not strictly increasing or not distinct"),
        {"n_levels": len(present)},
    )


def check_ugv_array_distinct_from_ugv(frame: pd.DataFrame) -> CheckResult:
    """The two UGV arms must survive as separate platforms.

    They differ only in payload, and the engine reports both as `ugv`, so a
    grouping mistake merges them into a single arm whose mean is the average of
    a bare vehicle and an array-equipped one. That would look like a plausible
    result rather than like an error.
    """
    if PLATFORM_COL not in frame:
        return CheckResult("ugv array is not merged into ugv", False, f"frame lacks {PLATFORM_COL}")
    counts = frame[PLATFORM_COL].value_counts()
    have_both = {"ugv", "ugv_array"} <= set(counts.index)
    if not have_both:
        return CheckResult(
            "ugv array is not merged into ugv",
            True,
            f"vacuous: arms present are {sorted(counts.index)}",
        )
    n_ugv, n_array = int(counts["ugv"]), int(counts["ugv_array"])
    return CheckResult(
        "ugv array is not merged into ugv",
        n_ugv > 0 and n_array > 0,
        f"ugv={n_ugv} rows, ugv_array={n_array} rows, kept separate",
    )


def check_every_varied_factor_is_a_cell_column(
    frame: pd.DataFrame, *, cell_columns: Sequence[str], ignore: Sequence[str] = ()
) -> CheckResult:
    """Any factor that varies must appear in the cell key, or it is being pooled.

    `check_no_accidental_pooling` compares the cell count against an expectation
    the caller supplies, so it cannot see a factor omitted from *both* the key
    and the expectation. This looks at the data instead: if a `factor_*` column
    takes more than one value and is not in the key, its levels are being
    averaged together.
    """
    skip = {PLATFORM_COL, *ignore, *cell_columns}
    varying = [
        column
        for column in frame.columns
        if column.startswith("factor_") and column not in skip and frame[column].nunique() > 1
    ]
    return CheckResult(
        "every varied factor is in the cell key",
        not varying,
        "no factor is pooled"
        if not varying
        else f"pooled across {varying} -- their levels are being averaged together",
        {"n_pooled": len(varying)},
    )


def check_denominators_present(frame: pd.DataFrame, *, mean_columns: Sequence[str]) -> CheckResult:
    """Every reported mean has a positive, known denominator beside it.

    The specification asks that plotted means state what they average over.
    Enforcing it on the table means a figure cannot draw a mean whose sample
    size is unknown, rather than relying on the figure layer to remember.
    """
    missing_pairs = []
    for column in mean_columns:
        if column not in frame:
            continue
        denominator = column.replace("mean_", "n_")
        if denominator not in frame:
            missing_pairs.append(f"{column} (no {denominator})")
            continue
        bad = int((frame[denominator].isna() | (frame[denominator] <= 0)).sum())
        if bad:
            missing_pairs.append(f"{column} ({bad} rows with no denominator)")
    return CheckResult(
        "every reported mean has a denominator",
        not missing_pairs,
        "all means carry a positive denominator" if not missing_pairs else f"{missing_pairs}",
    )


def check_failures_are_not_infeasibility(
    frame: pd.DataFrame, failures: pd.DataFrame | None
) -> CheckResult:
    """A software defect and an undeployable platform must stay distinct.

    Pooling them would let a crash be reported as a platform limitation, which
    is the most consequential confusion this data model can suffer: it turns a
    bug into a finding about the world.
    """
    n_failed = 0 if failures is None else len(failures)
    statuses = set(frame["status"].unique()) if "status" in frame else set()
    leaked = "failed" in statuses
    return CheckResult(
        "run failures and operational infeasibility are distinct",
        not leaked,
        f"{n_failed} failed cell(s) in failures.parquet; replication statuses "
        f"{sorted(statuses)}"
        + ("" if not leaked else "  -- a failed run leaked into the replication table"),
        {"n_failed": n_failed},
    )
