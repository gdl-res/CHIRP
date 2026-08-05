"""Pre-flight validation of the platform-sensitivity manifests.

    python scripts/validate_sensitivity_manifests.py

Runs before any batch, and cheap enough to run after every manifest edit. It
checks three things that a long batch would otherwise discover expensively:

1. every generated scenario is a valid, cross-validated ``RunConfig`` (a factor
   level that violates a schema or cross-field rule fails here, in seconds,
   rather than after hours of other cells have already run);
2. each sweep manifest can actually be joined to its reference -- same master
   seed, same replication count, and a latent-truth digest set the reference
   covers;
3. the swept parameters resolve to the values the design intends, by preparing
   one platform config per level and reading back what the platform would use.

Check 3 is the one worth having: it is the difference between a sweep that
tests a mechanism and a sweep that quietly tests nothing.
"""

from __future__ import annotations

import sys
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "scripts"))

from sensitivity import design  # noqa: E402
from sensitivity.qc import CheckResult, check_manifest_family, load_manifest  # noqa: E402

from forest_acoustics.config.models import (  # noqa: E402
    StaticStationCfg,
    UAVCfg,
    UGVCfg,
)
from forest_acoustics.experiments.matrix import generate_scenarios  # noqa: E402
from forest_acoustics.platforms.budget import prepare_platform_cfg  # noqa: E402

CONFIGS = REPO / "configs" / "experiments"

#: Which reference manifest each sweep borrows its comparators from.
FAMILIES: dict[str, list[str]] = {
    "sens_a1_reference": [
        "sens_a1_uav_noise_dwell",
        "sens_a1_ugv_dwell_payload",
        "sens_a1_static_effort",
        "sens_a1_static_effort_random",
    ],
    "sens_a2_reference_d1": ["sens_a2_attrition_d1", "sens_a2_refine_d1"],
    "sens_a2_reference_d7": ["sens_a2_attrition_d7", "sens_a2_refine_d7"],
    "sens_a2_reference_d30": ["sens_a2_attrition_d30", "sens_a2_refine_d30"],
}

#: Manifests that stand alone: they run every platform themselves.
SELF_CONTAINED = ["sens_a3_propagation", "sens_a4_feasibility_stress"]

PLATFORM_MODELS = {
    "static": (StaticStationCfg, design.STATIC_YAML),
    "uav": (UAVCfg, design.UAV_YAML),
    "ugv": (UGVCfg, design.UGV_YAML),
}


def _scenarios_validate() -> list[CheckResult]:
    """Every cell of every manifest builds a valid RunConfig."""
    results = []
    for path in sorted(CONFIGS.glob("sens_*.yaml")):
        try:
            cells = generate_scenarios(load_manifest(path))
        except Exception as exc:  # noqa: BLE001 -- reported, not raised
            results.append(CheckResult("scenarios validate", False, f"{path.name}: {exc}"))
            continue
        digests = {c.truth_digest for c in cells}
        results.append(
            CheckResult(
                "scenarios validate",
                True,
                f"{path.name}: {len(cells)} cells, {len(digests)} truth blocks",
            )
        )
    return results


def _prepared(platform: str, manifest_name: str, factor: str, level: str):
    """Prepare `platform`'s config as the given factor level would leave it."""
    manifest = load_manifest(CONFIGS / f"{manifest_name}.yaml")
    for cell in generate_scenarios(manifest):
        if cell.factor_levels.get(factor) == level:
            model, path = PLATFORM_MODELS[platform]
            return prepare_platform_cfg(platform, model.from_yaml(path), cell.config)
    raise LookupError(f"no cell with {factor}={level} in {manifest_name}")


def _sweep_values_resolve() -> list[CheckResult]:
    """Each swept level resolves to the value the design intends."""
    results: list[CheckResult] = []

    for offset in design.UAV_NOISE_OFFSETS_DB:
        level = design.level_name("noise", offset)
        cfg = _prepared("uav", "sens_a1_uav_noise_dwell", "uav_noise", level)
        want = design.UAV_NOMINAL_NOISE_DB["hover"] + offset
        results.append(
            CheckResult(
                "uav noise level resolves",
                cfg.self_noise_hover_db == want,
                f"{level}: hover self-noise {cfg.self_noise_hover_db} dB (want {want})",
            )
        )

    for mult in design.DWELL_MULTIPLIERS:
        level = design.level_name("dwell", mult)
        cfg = _prepared("uav", "sens_a1_uav_noise_dwell", "uav_dwell", level)
        want = design.UAV_NOMINAL_DWELL_S * mult
        results.append(
            CheckResult(
                "uav dwell level resolves",
                cfg.dwell_s == want,
                f"{level}: dwell {cfg.dwell_s} s (want {want})",
            )
        )

    for mult in design.DWELL_MULTIPLIERS:
        level = design.level_name("dwell", mult)
        cfg = _prepared("ugv", "sens_a1_ugv_dwell_payload", "ugv_dwell", level)
        want = design.UGV_NOMINAL_DWELL_S * mult
        results.append(
            CheckResult(
                "ugv dwell level resolves",
                cfg.dwell_s == want,
                f"{level}: dwell {cfg.dwell_s} s (want {want})",
            )
        )

    # The payload endpoints are the claims that matter: 0 must be an
    # equal-quality single microphone and 1 must reproduce the nominal array.
    array_yaml = UGVCfg.from_yaml(design.UGV_ARRAY_YAML)
    for weight in design.PAYLOAD_WEIGHTS:
        level = design.level_name("payload", weight)
        cfg = _prepared("ugv", "sens_a1_ugv_dwell_payload", "ugv_payload", level)
        want = design.payload_sensor_override(weight)
        ok = (
            cfg.sensor.self_noise_db == want["sensor"]["self_noise_db"]
            and cfg.sensor.array_gain_db == want["sensor"]["array_gain_db"]
            and cfg.sensor.array_size == want["sensor"]["array_size"]
            and cfg.sensor_quality_gain_per_kg == want["sensor_quality_gain_per_kg"]
            and cfg.payload_mass_kg == array_yaml.payload_mass_kg  # mass held fixed
        )
        results.append(
            CheckResult(
                "ugv payload level resolves",
                ok,
                f"{level}: self-noise {cfg.sensor.self_noise_db} dB, "
                f"array {cfg.sensor.array_size}x{cfg.sensor.array_gain_db} dB, "
                f"quality {cfg.sensor_quality_gain_per_kg} dB/kg, "
                f"mass {cfg.payload_mass_kg} kg",
            )
        )

    at_one = _prepared("ugv", "sens_a1_ugv_dwell_payload", "ugv_payload",
                       design.level_name("payload", 1.0))
    results.append(
        CheckResult(
            "payload weight 1.0 reproduces the nominal array",
            (
                at_one.sensor.self_noise_db == array_yaml.sensor.self_noise_db
                and at_one.sensor.array_size == array_yaml.sensor.array_size
                and at_one.sensor.array_gain_db == array_yaml.sensor.array_gain_db
                and at_one.sensor_quality_gain_per_kg == array_yaml.sensor_quality_gain_per_kg
            ),
            f"self-noise {at_one.sensor.self_noise_db} vs {array_yaml.sensor.self_noise_db}, "
            f"gain {at_one.sensor.array_gain_db} vs {array_yaml.sensor.array_gain_db}",
        )
    )

    for mult in design.STATIC_EFFORT_MULTIPLIERS:
        level = design.level_name("effort", mult)
        cfg = _prepared("static", "sens_a1_static_effort", "static_effort", level)
        want = round(design.STATIC_NOMINAL_STATIONS * mult)
        results.append(
            CheckResult(
                "static effort level resolves",
                cfg.n_stations == want,
                f"{level}: {cfg.n_stations} stations (want {want})",
            )
        )

    for mult in design.STATIC_EFFORT_MULTIPLIERS:
        level = design.level_name("effort", mult)
        cfg = _prepared(
            "static", "sens_a1_static_effort_random", "static_effort_random", level
        )
        want = round(design.STATIC_NOMINAL_STATIONS * mult)
        results.append(
            CheckResult(
                "random-placement effort level resolves",
                cfg.n_stations == want and cfg.placement == "random",
                f"{level}: {cfg.n_stations} stations, placement={cfg.placement}",
            )
        )

    distinct = {round(design.STATIC_NOMINAL_STATIONS * m) for m in design.STATIC_EFFORT_MULTIPLIERS}
    results.append(
        CheckResult(
            "static effort levels are distinct",
            len(distinct) == len(design.STATIC_EFFORT_MULTIPLIERS),
            f"realized station counts {sorted(distinct)}",
        )
    )
    return results


def main() -> int:
    results: list[CheckResult] = []
    results += _scenarios_validate()

    for reference, sweeps in FAMILIES.items():
        results += check_manifest_family(
            [CONFIGS / f"{s}.yaml" for s in sweeps], CONFIGS / f"{reference}.yaml"
        )
    for name in SELF_CONTAINED:
        manifest = load_manifest(CONFIGS / f"{name}.yaml")
        results.append(
            CheckResult(
                "self-contained manifest carries the shared seed",
                manifest.master_seed == design.MASTER_SEED,
                f"{name}: seed={manifest.master_seed}",
            )
        )

    results += _sweep_values_resolve()

    for result in results:
        print(result)
    failed = [r for r in results if not r.passed]
    print(f"\n{len(results) - len(failed)}/{len(results)} checks passed")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
