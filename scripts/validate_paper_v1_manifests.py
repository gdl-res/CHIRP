"""Pre-flight validation of the paper_v1 manifests.

    python scripts/validate_paper_v1_manifests.py

Runs before any batch and is cheap enough to run after every manifest edit. It
checks, in seconds, four things a long batch would otherwise discover
expensively:

1. every generated scenario is a valid, cross-validated ``RunConfig``;
2. each sweep manifest can be joined to its reference -- same master seed, same
   replication count, and a latent-truth digest set the reference covers;
3. the swept parameters resolve to the values the design intends, by preparing
   one platform config per level and reading back what the platform *would* use;
4. the cell counts match ``analysis/paper_v1/analysis_plan.md``.

Check 3 is the one worth having: it is the difference between a sweep that
tests a mechanism and a sweep that quietly tests nothing. Check 4 is the one
that catches a design edit that never reached the plan, or vice versa.

Exits non-zero if any check fails.
"""

from __future__ import annotations

import sys
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "scripts"))

from paper import design  # noqa: E402
from sensitivity.qc import CheckResult, check_manifest_family, load_manifest  # noqa: E402

from forest_acoustics.config.models import StaticStationCfg, UAVCfg, UGVCfg  # noqa: E402
from forest_acoustics.experiments.matrix import generate_scenarios  # noqa: E402
from forest_acoustics.platforms.budget import prepare_platform_cfg  # noqa: E402

CONFIGS = REPO / "configs" / "experiments"

#: Which reference manifest each sweep borrows its comparators from.
FAMILIES: dict[str, list[str]] = {
    "paper_c_reference": ["paper_c_static_mics"],
    "paper_d_reference": ["paper_d_ugv_opportunity"],
    "paper_a_reference_d1": ["paper_a_attrition_d1"],
    "paper_a_reference_d7": ["paper_a_attrition_d7"],
    "paper_a_reference_d30": ["paper_a_attrition_d30"],
}

#: Manifests that stand alone: they run every platform arm themselves.
SELF_CONTAINED = [
    "paper_b_comparison",
    "paper_c_mobile_reference",
    "paper_e_feasibility_stress",
    "paper_f_seed_stability",
    "paper_g_disturbance",
    "paper_h_propagation",
]

#: Expected cell count per manifest, from analysis/paper_v1/analysis_plan.md.
EXPECTED_CELLS: dict[str, int] = {
    "paper_b_comparison": 324,
    "paper_c_static_mics": 160,
    "paper_c_reference": 32,
    "paper_c_mobile_reference": 32,
    "paper_d_ugv_opportunity": 324,
    "paper_d_reference": 24,
    "paper_a_attrition_d1": 36,
    "paper_a_reference_d1": 12,
    "paper_a_attrition_d7": 36,
    "paper_a_reference_d7": 12,
    "paper_a_attrition_d30": 36,
    "paper_a_reference_d30": 12,
    "paper_e_feasibility_stress": 48,
    "paper_f_seed_stability": 324,
    "paper_g_disturbance": 216,
    "paper_h_propagation": 352,
}

PLATFORM_MODELS = {
    "static": (StaticStationCfg, "configs/platforms/static_default.yaml"),
    "uav": (UAVCfg, "configs/platforms/uav_default.yaml"),
    "ugv": (UGVCfg, "configs/platforms/ugv_default.yaml"),
}


def _manifest_paths() -> list[Path]:
    return sorted(CONFIGS.glob("paper_*.yaml"))


def _scenarios_validate() -> list[CheckResult]:
    """Every cell of every manifest builds a valid RunConfig."""
    results = []
    for path in _manifest_paths():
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


def _cell_counts() -> list[CheckResult]:
    """Cell counts match the numbers written in the analysis plan."""
    results = []
    for name, expected in EXPECTED_CELLS.items():
        path = CONFIGS / f"{name}.yaml"
        if not path.exists():
            results.append(CheckResult("cell count matches the plan", False, f"{name}: missing"))
            continue
        got = len(generate_scenarios(load_manifest(path)))
        results.append(
            CheckResult(
                "cell count matches the plan",
                got == expected,
                f"{name}: {got} cells (plan says {expected})",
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

    # --- C: microphone count and per-microphone quality --------------------
    for level, want_size in [
        ("n1", 1),
        ("n2_phys", 2),
        ("n2_opti", 2),
        ("n4_phys", 4),
        ("n4_opti", 4),
    ]:
        cfg = _prepared("static", "paper_c_static_mics", "static_array", level)
        results.append(
            CheckResult(
                "static microphone count resolves",
                int(cfg.sensor.array_size) == want_size,
                f"{level}: array_size {cfg.sensor.array_size} (want {want_size})",
            )
        )

    for level, want_noise in [("nominal", 20.0), ("matched", 14.0)]:
        cfg = _prepared("static", "paper_c_static_mics", "static_mic_quality", level)
        results.append(
            CheckResult(
                "static microphone quality resolves",
                float(cfg.sensor.self_noise_db) == want_noise,
                f"{level}: self_noise {cfg.sensor.self_noise_db} dB (want {want_noise})",
            )
        )

    # --- D: mast height and route policy -----------------------------------
    for level, want_mast in [("mast2", 2.0), ("mast5", 5.0), ("mast10", 10.0)]:
        cfg = _prepared("ugv", "paper_d_ugv_opportunity", "ugv_mast", level)
        results.append(
            CheckResult(
                "ugv mast height resolves",
                float(cfg.mast_height_m) == want_mast,
                f"{level}: mast {cfg.mast_height_m} m (want {want_mast})",
            )
        )

    for level in ("coverage", "random", "stratified"):
        cfg = _prepared("ugv", "paper_d_ugv_opportunity", "ugv_policy", level)
        results.append(
            CheckResult(
                "ugv route policy resolves",
                str(cfg.route_policy) == level,
                f"{level}: route_policy {cfg.route_policy!r}",
            )
        )

    # The waypoint lever is scaled by survey area, so its realized value is not
    # predictable in advance. Monotone and distinct is the honest assertion.
    requested = []
    for level in design.UGV_WAYPOINT_LEVELS:
        cfg = _prepared("ugv", "paper_d_ugv_opportunity", "ugv_waypoints", level)
        requested.append(int(cfg.n_waypoints))
    results.append(
        CheckResult(
            "ugv waypoint levels are distinct and increasing",
            requested == sorted(requested) and len(set(requested)) == len(requested),
            f"requested waypoints {requested}",
        )
    )

    # --- A: attrition ------------------------------------------------------
    for probability in design.ATTRITION_SCREEN:
        level = design.attrition_level_name(probability)
        cfg = _prepared("static", "paper_a_attrition_d1", "attrition", level)
        results.append(
            CheckResult(
                "static attrition level resolves",
                float(cfg.attrition_rate_per_day) == probability,
                f"{level}: {cfg.attrition_rate_per_day}/day (want {probability})",
            )
        )

    # --- G: the disturbance mechanisms -------------------------------------
    for level, want in [
        ("masking_only", (True, 0.0, "legacy_impulse")),
        ("behaviour_only", (False, 0.7, "trajectory_state")),
        ("both_mechanisms", (True, 0.7, "trajectory_state")),
    ]:
        cfg = _run_config("paper_g_disturbance", "disturbance", level)
        got = (
            bool(cfg.disturbance.masking),
            float(cfg.disturbance.suppression_amplitude),
            str(cfg.disturbance.model),
        )
        results.append(
            CheckResult(
                "disturbance mechanism resolves",
                got == want,
                f"{level}: masking={got[0]}, amplitude={got[1]}, model={got[2]!r}",
            )
        )
        # The master switch must stay on in every level: turning it off would
        # also silence platform self-noise, which is a different sensing model
        # rather than a disturbance baseline.
        results.append(
            CheckResult(
                "disturbance master switch stays on",
                bool(cfg.disturbance.enabled),
                f"{level}: enabled={cfg.disturbance.enabled}",
            )
        )

    # --- H: the propagation formulation ------------------------------------
    seen: dict[str, tuple[str, float]] = {}
    for level in design.LEVEL_SOURCES["propagation"]:
        cfg = _run_config("paper_h_propagation", "propagation", level)
        seen[level] = (
            str(cfg.acoustics.vegetation_path_model),
            float(cfg.acoustics.veg_attenuation_db_per_m),
        )
    midpoint = {k: v for k, v in seen.items() if k.startswith("midpoint_")}
    integrated = {k: v for k, v in seen.items() if k.startswith("path_integrated_")}
    results.append(
        CheckResult(
            "propagation formulations are matched on coefficient",
            sorted(v[1] for v in midpoint.values()) == sorted(v[1] for v in integrated.values()),
            f"{len(midpoint)} midpoint vs {len(integrated)} path-integrated levels, "
            f"coefficients {sorted({v[1] for v in seen.values()})}",
        )
    )
    results.append(
        CheckResult(
            "each formulation level selects its own path model",
            all(v[0] == "midpoint_canopy_attenuation" for v in midpoint.values())
            and all(v[0] == "path_integrated_vegetation" for v in integrated.values()),
            "every level resolves to the path model its name claims",
        )
    )
    results.append(
        CheckResult(
            "zero attenuation appears exactly once",
            sum(1 for v in seen.values() if v[1] == 0.0) == 1,
            "the two formulations are identical at zero, so running both would "
            "double a row that must count once",
        )
    )

    return results


def _run_config(manifest_name: str, factor: str, level: str):
    """The resolved RunConfig for the first cell selecting `factor=level`."""
    manifest = load_manifest(CONFIGS / f"{manifest_name}.yaml")
    for cell in generate_scenarios(manifest):
        if cell.factor_levels.get(factor) == level:
            return cell.config
    raise LookupError(f"no cell with {factor}={level} in {manifest_name}")


def _families() -> list[CheckResult]:
    results: list[CheckResult] = []
    for reference, sweeps in FAMILIES.items():
        results.extend(
            check_manifest_family(
                [CONFIGS / f"{s}.yaml" for s in sweeps], CONFIGS / f"{reference}.yaml"
            )
        )
    return results


def _seeds() -> list[CheckResult]:
    """The core analyses must keep the core_v3 seed; the robustness arms must not."""
    results = []
    for name, want, why in [
        ("paper_b_comparison", design.CORE_SEED, "reproduction gate against core_v3"),
        ("paper_c_static_mics", design.CORE_SEED, "reproduction gate against core_v3"),
        ("paper_d_ugv_opportunity", design.CORE_SEED, "shares truths with paper_d_reference"),
        ("paper_f_seed_stability", design.STABILITY_SEED, "must differ, that is its purpose"),
    ]:
        got = load_manifest(CONFIGS / f"{name}.yaml").master_seed
        results.append(
            CheckResult("master seed is the intended one", got == want, f"{name}: {got} -- {why}")
        )
    results.append(
        CheckResult(
            "seed-stability arm does not reuse the core seed",
            load_manifest(CONFIGS / "paper_f_seed_stability.yaml").master_seed != design.CORE_SEED,
            "a repeat at the same seed would test nothing",
        )
    )
    return results


def main() -> int:
    checks: list[CheckResult] = []
    checks += _scenarios_validate()
    checks += _cell_counts()
    checks += _seeds()
    checks += _families()
    checks += _sweep_values_resolve()

    for check in checks:
        print(check)

    failed = [c for c in checks if not c.passed]
    print(f"\n{len(checks) - len(failed)} of {len(checks)} checks passed")
    if failed:
        print(f"\n{len(failed)} FAILED:")
        for check in failed:
            print(f"  {check}")
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
