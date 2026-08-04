"""Derive Stage-C budget caps from the Stage-B realized-resource distributions.

Why this exists
---------------
`equal_total_cost` and `equal_human_labor` are enforced as hard caps on
*realized* resources. A cap no platform reaches constrains nothing: every
platform runs its native survey and the budget factor becomes a label with no
behaviour behind it. That is what the configured defaults did at pilot scale
(`max_cost = 12000` against a largest realized cost of ~3540).

A cap is informative when it lies strictly between the cheapest and the most
expensive platform's *native* use: then at least one platform must cut effort
and at least one need not, which is what "matched budget" is supposed to mean.
This script reads the uncapped Stage-B rows -- `equal_calendar_time`, where
every platform plans its native survey and resources are only reported -- and
proposes the median across those rows.

The proposal is exploratory and scenario-specific, and is recorded as such in
`configs/experiments/corrected_base.yaml`. It calibrates the *cap*, not the
underlying rate constants, which remain the placeholders they were.

Usage: python scripts/calibrate_budget_caps.py [stage_b_dir]
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

from forest_acoustics.io import read_parquet

DEFAULT_DIR = Path("results/corrected_v2/corrected_b_modules")

#: quantity -> (config field, rounding step)
QUANTITIES = {
    "realized_cost": ("max_cost", 50.0),
    "realized_labor_h": ("max_labor_h", 1.0),
    "realized_recorded_audio_h": ("max_recorded_audio_h", 5.0),
}


def main() -> None:
    directory = Path(sys.argv[1]) if len(sys.argv) > 1 else DEFAULT_DIR
    frame = read_parquet(directory / "replication_metrics.parquet")

    native = frame[frame["factor_budget"] == "equal_calendar_time"]
    if native.empty:
        raise SystemExit(
            "no uncapped (equal_calendar_time) rows: cannot read native resource use"
        )

    print(f"native (uncapped) rows: {len(native)} over {native.scenario_id.nunique()} cells\n")
    for quantity, (field, step) in QUANTITIES.items():
        by_platform = native.groupby("factor_platform")[quantity].agg(
            ["min", "median", "max"]
        )
        overall = float(np.median(native[quantity]))
        proposed = float(np.round(overall / step) * step)

        print(f"{quantity} -> {field}")
        print(by_platform.round(2).to_string())
        spread = by_platform["median"]
        cuts = sorted(spread[spread > proposed].index)
        spared = sorted(spread[spread <= proposed].index)
        print(
            f"  median across platforms = {overall:.2f}; proposed {field} = {proposed:g}"
            f"\n  would cut effort for: {cuts or 'nobody'}"
            f"\n  fits natively for:    {spared or 'nobody'}\n"
        )


if __name__ == "__main__":
    main()
