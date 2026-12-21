"""The paper_v1 reproduction gates against core_v3.

    python scripts/check_paper_v1_reproduction.py            # every pair
    python scripts/check_paper_v1_reproduction.py --only b

Analyses B, C and D reuse the `core_v3` base config, master seed and factor
level *names*, so their cells hash to the same ``scenario_id`` and every metric
should reproduce **bit-identically** under the current code.

That is a much stronger statement than agreement within Monte Carlo error, and
it is the point. The Stage 1-3 changes -- deferring the habitat lookup in the
stratified route policy, honouring platform overrides in ``resolved_policy``,
and recording the realized attenuation -- are all designed to consume no
randomness. Exact equality proves they did not; a tolerance check would pass
even if they had, and would leave every downstream number resting on an
assumption nobody had tested.

Columns that legitimately differ are excluded by name, not by tolerance:

* provenance that identifies the batch rather than the science
  (``scenario_id``, ``seed``, ``manifest``, ``comparison_group_id``);
* ``policy``, which was **wrong** in core_v3 for override-bearing runs and is
  fixed here, so a difference is the intended correction rather than drift;
* columns absent from the older batch, such as
  ``realized_veg_attenuation_db_per_m`` and ``realized_sensor_array_size``,
  which are new reporting rather than changed behaviour.

Exits non-zero if any comparable column differs.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parent.parent

NEW_ROOT = REPO / "results" / "paper_v1"
OLD_ROOT = REPO / "results" / "core_v3"

#: paper_v1 manifest -> the core_v3 batch it must reproduce.
PAIRS: dict[str, tuple[str, str]] = {
    "b": ("paper_b_comparison", "core_b_comparison"),
    "c": ("paper_c_static_mics", "core_c_static_mics"),
    "c_ref": ("paper_c_reference", "core_c_reference"),
    "c_mobile": ("paper_c_mobile_reference", "core_c_mobile_reference"),
    "d": ("paper_d_ugv_opportunity", "core_d_ugv_opportunity"),
    "d_ref": ("paper_d_reference", "core_d_reference"),
}

#: Identifies the batch, not the science.
PROVENANCE = {"scenario_id", "seed", "manifest", "comparison_group_id"}

#: Known-corrected or newly-reported. Listed explicitly so a *silent* change
#: can never hide behind a blanket tolerance.
EXPECTED_TO_DIFFER = {"policy"}


def _equal_where(x: pd.Series, y: pd.Series, mask: pd.Series) -> bool:
    """Whether two numeric series agree exactly on the masked rows."""
    if not mask.any():
        return True
    return bool(np.array_equal(x[mask].to_numpy(), y[mask].to_numpy(), equal_nan=True))


def _load(root: Path, name: str) -> pd.DataFrame | None:
    path = root / name / "replication_metrics.parquet"
    if not path.exists():
        return None
    return pd.read_parquet(path)


def compare(new_name: str, old_name: str) -> tuple[bool, str]:
    new = _load(NEW_ROOT, new_name)
    old = _load(OLD_ROOT, old_name)
    if new is None:
        return False, f"{new_name}: not run yet"
    if old is None:
        return False, f"{old_name}: no core_v3 baseline to compare against"

    key = ["scenario_id", "replication_id", "platform"]
    new_idx = new.set_index(key).sort_index()
    old_idx = old.set_index(key).sort_index()

    shared_rows = new_idx.index.intersection(old_idx.index)
    only_new = len(new_idx.index.difference(old_idx.index))
    only_old = len(old_idx.index.difference(new_idx.index))
    if len(shared_rows) == 0:
        return False, f"{new_name}: no overlapping rows with {old_name}"

    a = new_idx.loc[shared_rows]
    b = old_idx.loc[shared_rows]

    compared = [
        c
        for c in b.columns
        if c in a.columns and c not in PROVENANCE and c not in EXPECTED_TO_DIFFER
    ]
    diffs = []
    newly_reported = []
    for column in compared:
        x, y = b[column], a[column]
        if pd.api.types.is_numeric_dtype(x) and pd.api.types.is_numeric_dtype(y):
            if np.array_equal(x.to_numpy(), y.to_numpy(), equal_nan=True):
                continue
            # A column already in the old schema but never populated -- an
            # adapter that did not report it -- reads as a difference while
            # being new reporting, not changed behaviour. Allow it ONLY where
            # the old value was absent: everywhere the old batch actually
            # recorded a value, the new one must still match it. A blanket
            # exclusion would let a genuine change hide behind the same name.
            was_absent = x.isna()
            gained = was_absent & y.notna()
            if gained.any() and _equal_where(x, y, ~was_absent):
                # Not every previously-absent row need gain a value: an adapter
                # that still does not report the column leaves its rows NaN,
                # which is correct. What must hold is that no row the old batch
                # actually recorded has changed.
                newly_reported.append(f"{column} (+{int(gained.sum())} rows)")
                continue
            diffs.append(column)
        elif not x.astype(str).equals(y.astype(str)):
            diffs.append(column)

    added = sorted(set(a.columns) - set(b.columns))
    detail = (
        f"{new_name}: {len(shared_rows)} rows x {len(compared)} columns compared"
        f"{f', {only_new} rows only in paper_v1' if only_new else ''}"
        f"{f', {only_old} only in core_v3' if only_old else ''}"
        f"{f'; new columns {added}' if added else ''}"
        f"{f'; newly populated {newly_reported}' if newly_reported else ''}"
    )
    if diffs:
        return False, f"{detail}; DIFFERING: {diffs}"
    return True, detail


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--only", nargs="*", default=None, choices=sorted(PAIRS))
    args = parser.parse_args()

    selected = args.only or list(PAIRS)
    failed = 0
    for key in selected:
        new_name, old_name = PAIRS[key]
        ok, detail = compare(new_name, old_name)
        print(f"[{'PASS' if ok else 'FAIL'}] {detail}")
        failed += not ok

    print(f"\n{len(selected) - failed} of {len(selected)} reproduction checks passed")
    if failed:
        print(
            "\nA failure here means the code changes moved random-number consumption.\n"
            "Do not interpret any downstream result until it is understood."
        )
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
