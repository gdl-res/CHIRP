"""Closed-loop adaptive refinement of the attrition crossovers.

    python scripts/paper/refine.py --round 1        # propose and write
    python scripts/paper/refine.py --round 1 --dry-run

Reads the measured crossover brackets, bisects the ones still wider than the
target, and writes a manifest holding only the new levels. Exit codes drive the
loop in ``run_paper_v1.sh``:

    0   new manifests written, run them and call again with --round N+1
    3   converged: every bracket is at or below the target
    4   the target cannot be reached within --max-rounds

The sensitivity programme did this by hand: run, read the brackets, edit a list
of midpoints in ``design.py``, regenerate, re-run. That works but is not
reproducible from the repository alone -- the derivation lived in whoever ran
it. Here the proposal is a function of the measured table.

**Converged and "no crossover exists" are different verdicts** and are reported
as such. A grid over which the paired difference never changes sign has no
bracket to narrow, and calling that PASS with the same wording as a located
crossover would report an absence of evidence as a measurement.
"""

from __future__ import annotations

import argparse
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import pandas as pd
import yaml

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "scripts"))

from paper import design  # noqa: E402
from paper.attrition import attrition_table  # noqa: E402

CONFIGS = REPO / "configs" / "experiments"
DATA = REPO / "analysis" / "paper_v1" / "data"

TARGET_WIDTH = 0.025
MAX_NEW_LEVELS = 40

#: The contrast the specification asks about. Static-vs-UGV is the comparison
#: whose crossover the manuscript reports; refining every contrast would spend
#: the budget locating boundaries nobody asked for.
CONTRAST = ("static", "ugv")


def crossover_brackets(table: pd.DataFrame, *, target_width: float = TARGET_WIDTH) -> pd.DataFrame:
    """Every located crossover still wider than `target_width`.

    Covers all four transition kinds, not only the sign change: a threshold
    reported to the reader is a threshold worth resolving.
    """
    kinds = {
        "sign_change": "sign_change_to_next",
        "enters_equivalence": "enters_equivalence_to_next",
        "p_best_50": "p_best_b_crosses_50_to_next",
        "p_best_80": "p_best_b_crosses_80_to_next",
    }
    rows = []
    relevant = table[(table["platform_a"] == CONTRAST[0]) & (table["platform_b"] == CONTRAST[1])]
    for kind, column in kinds.items():
        if column not in relevant.columns:
            continue
        hits = relevant[relevant[column].astype(bool)]
        for _, row in hits.iterrows():
            low = float(row["attrition_rate_per_day"])
            high = (
                float(row["next_attrition_rate"]) if pd.notna(row["next_attrition_rate"]) else low
            )
            # Only the sign change records `next_attrition_rate`; for the other
            # kinds the bracket is to the next grid point, recovered here.
            if high == low:
                same = relevant[
                    (relevant["factor_duration"] == row["factor_duration"])
                    & (relevant["factor_context"] == row["factor_context"])
                    & (relevant["metric"] == row["metric"])
                ].sort_values("attrition_rate_per_day")
                after = same[same["attrition_rate_per_day"] > low]["attrition_rate_per_day"]
                if after.empty:
                    continue
                high = float(after.iloc[0])
            rows.append(
                {
                    "kind": kind,
                    "factor_duration": row["factor_duration"],
                    "factor_context": row["factor_context"],
                    "metric": row["metric"],
                    "low": low,
                    "high": high,
                    "width": high - low,
                }
            )
    if not rows:
        return pd.DataFrame(
            columns=["kind", "factor_duration", "factor_context", "metric", "low", "high", "width"]
        )
    frame = pd.DataFrame(rows).drop_duplicates()
    return frame[frame["width"] > target_width + 1e-9].sort_values("width", ascending=False)


def proposed_levels(
    brackets: pd.DataFrame,
    *,
    existing_rates: Sequence[float],
    target_width: float = TARGET_WIDTH,
    max_new: int = MAX_NEW_LEVELS,
) -> list[float]:
    """Bisection midpoints for every bracket still too wide.

    One midpoint per bracket per round. Bisection halves a bracket each time,
    so a 0.10 screening gap reaches 0.025 in two rounds; proposing the whole
    sub-grid at once would spend replications on intervals a single midpoint
    may already resolve.
    """
    have = {round(float(r), 4) for r in existing_rates}
    proposals: set[float] = set()
    for _, row in brackets.iterrows():
        low, high = float(row["low"]), float(row["high"])
        while high - low > target_width + 1e-9:
            mid = round((low + high) / 2.0, 4)
            if mid in have or mid in proposals:
                break
            proposals.add(mid)
            break
    return sorted(proposals)[:max_new]


def write_refinement_manifest(
    rates: Sequence[float], *, duration: str, round_index: int, dry_run: bool = False
) -> Path | None:
    """A static-only manifest holding just the new attrition levels."""
    if not rates:
        return None
    name = f"paper_a_refine_{duration}_r{round_index}"
    levels = {design.attrition_level_name(rate): design.attrition_level(rate) for rate in rates}
    factors = {
        "platform": ["static"],
        "attrition": list(levels),
        "context": design.CTX_ATTRITION,
        "duration": [duration],
        "disturbance": ["none"],
    }
    doc: dict[str, Any] = {
        "name": name,
        "base_config": design.BASE_CONFIG,
        "output_dir": f"{design.OUTPUT_ROOT}/{name}",
        "replications": design.REPLICATIONS,
        "master_seed": design.STRESS_SEED,
        "factors": factors,
        "levels": {
            "platform": {"static": design.LEVEL_SOURCES["platform"]["static"]},
            "attrition": levels,
            "context": {c: design.LEVEL_SOURCES["context"][c] for c in design.CTX_ATTRITION},
            "duration": {duration: design.LEVEL_SOURCES["duration"][duration]},
            "disturbance": {"none": design.LEVEL_SOURCES["disturbance"]["none"]},
        },
    }
    header = f"""\
# paper_v1 A -- adaptive refinement round {round_index} at {duration}.
#
# Generated by scripts/paper/refine.py from the measured crossover brackets,
# not chosen by hand. Static only, same base config, seed and replication count
# as the screening manifest, so these levels join the same mobile comparators
# on `truth_id` and extend the same continuous axis.
#
# Levels: {", ".join(f"{r:g}" for r in rates)}"""

    path = CONFIGS / f"{name}.yaml"
    if dry_run:
        return path
    with open(path, "w", encoding="utf-8") as f:
        f.write(header + "\n\n")
        yaml.safe_dump(doc, f, sort_keys=False, default_flow_style=False)
    return path


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--round", type=int, required=True, dest="round_index")
    parser.add_argument("--target-width", type=float, default=TARGET_WIDTH)
    parser.add_argument("--max-rounds", type=int, default=3)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    table, checks = attrition_table()
    failed = [c for c in checks if not c.passed]
    for check in failed:
        print(check)
    if table.empty:
        print("no attrition results to refine from")
        return 4

    DATA.mkdir(parents=True, exist_ok=True)
    if not args.dry_run:
        table.to_csv(DATA / "attrition_threshold.csv", index=False)
        print(f"wrote {(DATA / 'attrition_threshold.csv').relative_to(REPO)} ({len(table)} rows)")

    relevant = table[(table["platform_a"] == CONTRAST[0]) & (table["platform_b"] == CONTRAST[1])]
    n_sign = int(relevant["sign_change_to_next"].astype(bool).sum())
    brackets = crossover_brackets(table, target_width=args.target_width)

    print(f"\nStatic-UGV sign changes located: {n_sign}")
    print(f"brackets wider than {args.target_width:g}: {len(brackets)}")

    if n_sign == 0:
        print(
            "\nVERDICT: no Static-UGV sign change exists anywhere in [0, 0.5].\n"
            "That is a different result from 'every crossover is resolved', and is\n"
            "reported as such: there is no boundary to narrow, not a narrow one."
        )
        return 3

    if brackets.empty:
        widest = float(relevant["crossover_bracket_width"].max())
        print(
            f"\nVERDICT: converged. Every located crossover is bracketed to "
            f"{widest:.4g} or finer (target {args.target_width:g})."
        )
        return 3

    if args.round_index > args.max_rounds:
        print(
            f"\nVERDICT: {len(brackets)} bracket(s) still wider than "
            f"{args.target_width:g} after {args.max_rounds} rounds. Reported as a "
            "resolution limit, not as a located threshold."
        )
        return 4

    print("\nwidest remaining brackets:")
    print(brackets.head(8).to_string(index=False))

    existing = sorted(table["attrition_rate_per_day"].dropna().unique())
    written = []
    for duration in design.ATTRITION_DURATIONS:
        subset = brackets[brackets["factor_duration"] == duration]
        rates = proposed_levels(subset, existing_rates=existing, target_width=args.target_width)
        path = write_refinement_manifest(
            rates, duration=duration, round_index=args.round_index, dry_run=args.dry_run
        )
        if path is not None:
            written.append(path)
            print(f"  {path.name}: {len(rates)} new level(s) {[f'{r:g}' for r in rates]}")

    if not written:
        print("\nno new levels to propose (every midpoint already exists)")
        return 3
    print(f"\n{len(written)} manifest(s) {'would be' if args.dry_run else ''} written")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
