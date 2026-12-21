"""Manuscript-facing names for internal factor levels.

Applied at the table and figure emission boundary only. Analysis tables keep
internal names so joins stay reliable; a reader never sees them.

The guard is token-level rather than substring: ``prop`` must be caught as a
context-family prefix without flagging ``proportion_equivalent``, and ``tier``
without flagging ``multiplier``. A substring test would produce false alarms
often enough that it would be switched off, which is the failure mode worth
designing against.
"""

from __future__ import annotations

import re
from collections.abc import Iterable

import pandas as pd

#: Internal identifiers that must not reach a paper-facing output.
BANNED_TOKENS = frozenset(
    {"t1", "t2", "t3", "t4", "t5", "t6", "prop", "legacy", "corrected", "tier"}
)

PLATFORM_LABELS = {
    "static": "Static",
    "uav": "UAV",
    "ugv": "UGV",
    "ugv_array": "UGV array",
    "ugv_array_phys": "UGV array (physical gain)",
    "ugv_array_opti": "UGV array (optimistic gain)",
    "equivalent": "Practically equivalent",
}

METRIC_LABELS = {
    "support_richness_recall": "Species richness recall",
    "source_recall": "Source recall",
    "rare_species_detection_probability": "Rare-species detection probability",
    "false_absence_rate": "False-absence rate",
}

LEVEL_LABELS: dict[str, dict[str, str]] = {
    "factor_context": {
        "anchor": "Balanced, common calls, small area, accessible",
        "rare_calls": "Balanced, rare calls, small area, accessible",
        "cryptic_hard": "Cryptic, common calls, large area, low access",
        "cryptic_rare_hard": "Cryptic, rare calls, large area, low access",
        "large_area": "Balanced, common calls, large area, accessible",
        "low_access": "Balanced, common calls, small area, low access",
        "anchor_cost": "Accessible landscape, equal total cost",
        "anchor_labor": "Accessible landscape, equal human labour",
        "hard_cost": "Difficult landscape, equal total cost",
        "hard_labor": "Difficult landscape, equal human labour",
        "veg_small_accessible": "Small area, accessible",
        "veg_small_difficult": "Small area, low access",
        "veg_large_accessible": "Large area, accessible",
        "veg_large_difficult": "Large area, low access",
        "stress_low_calibrated": "Low traversability, calibrated resources",
        "stress_low_tight": "Low traversability, tight resources",
        "stress_extreme_calibrated": "Extreme traversability, calibrated resources",
        "stress_extreme_tight": "Extreme traversability, tight resources",
        "stress_small_extreme": "Extreme traversability, short distances",
        "stress_large_high_tight": "Accessible terrain, tight resources",
    },
    "factor_attenuation": {"none": "0 dB/m", "moderate": "0.02 dB/m", "dense": "0.05 dB/m"},
    "factor_duration": {"d1": "1 day", "d7": "7 days", "d30": "30 days"},
    "factor_ugv_waypoints": {"wx1": "1x waypoints", "wx2": "2x waypoints", "wx4": "4x waypoints"},
    "factor_ugv_mast": {"mast2": "2 m mast", "mast5": "5 m mast", "mast10": "10 m mast"},
    "factor_ugv_policy": {
        "coverage": "Coverage routing",
        "random": "Random routing",
        "stratified": "Habitat-stratified routing",
    },
    "factor_backdrop": {"open_large": "2 km landscape", "open_small": "400 m landscape"},
    "factor_community_vertical": {
        "ground_dominated": "Ground-dominated community",
        "balanced": "Balanced community",
        "canopy_dominated": "Canopy-dominated community",
    },
    "factor_static_array": {
        "n1": "1 microphone",
        "n2_phys": "2 microphones (physical gain)",
        "n2_opti": "2 microphones (optimistic gain)",
        "n4_phys": "4 microphones (physical gain)",
        "n4_opti": "4 microphones (optimistic gain)",
    },
    "factor_static_mic_quality": {"nominal": "20 dB self-noise", "matched": "14 dB self-noise"},
    "factor_disturbance": {
        # "none" is the programme-wide baseline: self-noise live, behavioural
        # suppression inert. Deliberately NOT labelled "no disturbance", which
        # would invite a reader to treat it as an undisturbed control.
        "none": "Masking only (baseline)",
        "masking_only": "Acoustic masking only",
        "behaviour_only": "Behavioural disturbance only",
        "both_mechanisms": "Both mechanisms",
    },
    "factor_propagation": {
        "veg0_shared": "No vegetation attenuation",
        "midpoint_veg0p005": "Midpoint, 0.005 dB/m",
        "midpoint_veg0p01": "Midpoint, 0.01 dB/m",
        "midpoint_veg0p02": "Midpoint, 0.02 dB/m",
        "midpoint_veg0p04": "Midpoint, 0.04 dB/m",
        "midpoint_veg0p08": "Midpoint, 0.08 dB/m",
        "path_integrated_veg0p005": "Path-integrated, 0.005 dB/m",
        "path_integrated_veg0p01": "Path-integrated, 0.01 dB/m",
        "path_integrated_veg0p02": "Path-integrated, 0.02 dB/m",
        "path_integrated_veg0p04": "Path-integrated, 0.04 dB/m",
        "path_integrated_veg0p08": "Path-integrated, 0.08 dB/m",
    },
    "factor_ugv_array_gain": {
        "ugv_array_phys": "Physical array gain",
        "ugv_array_opti": "Optimistic array gain",
    },
}

COLUMN_LABELS = {
    "factor_context": "Scenario context",
    "factor_attenuation": "Vegetation attenuation",
    "factor_duration": "Survey window",
    "factor_platform": "Platform",
    "platform_a": "Platform A",
    "platform_b": "Platform B",
    "metric": "Metric",
    "mean_a": "Mean A",
    "mean_b": "Mean B",
    "mean_difference": "Paired difference",
    "ci_low": "95% CI low",
    "ci_high": "95% CI high",
    "probability_a_better": "P(A better)",
    "preferred_platform": "Preferred",
    "practically_equivalent": "Within tolerance",
    "n_pairs": "Paired replications",
    "p_feasible_a": "P(feasible) A",
    "p_feasible_b": "P(feasible) B",
    "equivalence_threshold": "Tolerance",
}


def _tokens(text: str) -> set[str]:
    return set(re.split(r"[^A-Za-z0-9]+", str(text).lower())) - {""}


def check_no_internal_names(frame: pd.DataFrame, *, where: str) -> list[str]:
    """Every banned token found in a column name or string cell.

    Returns the offences rather than raising, so a caller can report all of
    them at once instead of discovering them one run at a time.
    """
    offences: list[str] = []
    for column in frame.columns:
        hits = _tokens(column) & BANNED_TOKENS
        if hits:
            offences.append(f"{where}: column {column!r} contains {sorted(hits)}")
    for column in frame.columns:
        if frame[column].dtype != object:
            continue
        for value in frame[column].dropna().unique():
            hits = _tokens(value) & BANNED_TOKENS
            if hits:
                offences.append(f"{where}: {column}={value!r} contains {sorted(hits)}")
    return offences


def relabel(frame: pd.DataFrame) -> pd.DataFrame:
    """Replace internal level names and column names with manuscript ones."""
    out = frame.copy()
    for column, mapping in LEVEL_LABELS.items():
        if column in out.columns:
            out[column] = out[column].map(lambda v, m=mapping: m.get(v, v))
    for column in ("platform_a", "platform_b", "factor_platform", "preferred_platform"):
        if column in out.columns:
            out[column] = out[column].map(lambda v: PLATFORM_LABELS.get(v, v))
    if "metric" in out.columns:
        out["metric"] = out["metric"].map(lambda v: METRIC_LABELS.get(v, v))
    return out.rename(columns={c: COLUMN_LABELS.get(c, c) for c in out.columns})


def label_map_rows() -> Iterable[dict[str, str]]:
    """The whole mapping, so a reader can audit what was renamed to what."""
    for factor, mapping in LEVEL_LABELS.items():
        for level, label in mapping.items():
            yield {"kind": "level", "key": f"{factor}:{level}", "label": label}
    for level, label in PLATFORM_LABELS.items():
        yield {"kind": "platform", "key": level, "label": label}
    for level, label in METRIC_LABELS.items():
        yield {"kind": "metric", "key": level, "label": label}
    for level, label in COLUMN_LABELS.items():
        yield {"kind": "column", "key": level, "label": label}
