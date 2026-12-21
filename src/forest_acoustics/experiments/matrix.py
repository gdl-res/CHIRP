"""Scenario-matrix generation: expand an `ExperimentManifest` into cells.

An :class:`~forest_acoustics.config.ExperimentManifest` lists named factors,
each with an ordered set of level names, and a nested override dict for
every (factor, level) pair. :func:`generate_scenarios` takes the Cartesian
product of one level per factor and, for each combination, deep-merges the
selected levels' override dicts -- in factor order (the order the factors
appear in ``manifest.factors``), later factors winning over earlier ones on
a shared key -- onto a copy of the manifest's base config dict. The base
config dict is itself the manifest's ``base_config`` YAML deep-merged over
``configs/defaults/base.yaml``, exactly as
:func:`forest_acoustics.config.loading.load_config` resolves a single
config, but stopping short of constructing a :class:`RunConfig` until after
the per-cell factor overrides have been applied.

This intentionally reuses the existing single-config machinery: each
resulting :class:`~forest_acoustics.config.RunConfig` cell is later executed
by the existing :func:`forest_acoustics.simulation.run_simulation` -- this
module only needs to produce valid, resolved per-cell configs.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from itertools import product
from pathlib import Path
from typing import Any

import yaml

from forest_acoustics.config import (
    DEFAULT_CONFIG_PATH,
    ExperimentManifest,
    RunConfig,
    validate_config,
)
from forest_acoustics.simulation.truth import truth_config_digest

__all__ = [
    "PLATFORM_FACTOR_NAMES",
    "ScenarioCell",
    "assign_priority_ids",
    "factor_code_columns",
    "generate_scenarios",
    "scenario_factor_columns",
]


def _deep_merge(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    """Recursively merge `override` on top of `base`, returning a new dict.

    Mirrors the semantics of
    :func:`forest_acoustics.config.loading._deep_merge` exactly (that helper
    is a private implementation detail of the single-config loader, so this
    is a deliberate, semantics-preserving copy rather than a cross-module
    import of a private name): for keys present in both and both mapping to
    dicts, merge recursively; otherwise the value from `override` wins
    outright.
    """
    merged: dict[str, Any] = dict(base)
    for key, override_value in override.items():
        base_value = merged.get(key)
        if isinstance(base_value, dict) and isinstance(override_value, dict):
            merged[key] = _deep_merge(base_value, override_value)
        else:
            merged[key] = override_value
    return merged


def _load_yaml_mapping(path: str | Path) -> dict[str, Any]:
    with open(path, encoding="utf-8") as f:
        data = yaml.safe_load(f)
    if data is None:
        return {}
    if not isinstance(data, dict):
        raise TypeError(f"expected a YAML mapping at top level of {path}, got {type(data)!r}")
    return data


def _scenario_id(factor_levels: dict[str, str]) -> str:
    """A stable 12-hex-char id derived from `factor_levels`.

    Independent of the input dict's iteration order: the dict is
    JSON-serialized with sorted keys before hashing.
    """
    canonical = json.dumps(factor_levels, sort_keys=True)
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()[:12]


#: Factor names that select *which platform* a cell simulates rather than what
#: the landscape and community are. Cells differing only in these factors form
#: one comparison group and must observe the same latent truth.
PLATFORM_FACTOR_NAMES: frozenset[str] = frozenset({"platform"})


def _comparison_group_id(factor_levels: dict[str, str]) -> str:
    """Stable id shared by every platform sharing one non-platform scenario.

    Corrective plan section 6.3: within a comparison group and replication,
    every platform must observe one identical latent truth. Recording the group
    on each row is what makes the paired analysis (paired differences, bootstrap
    CIs, probability-best) addressable after the fact.
    """
    non_platform = {k: v for k, v in factor_levels.items() if k not in PLATFORM_FACTOR_NAMES}
    canonical = json.dumps(non_platform, sort_keys=True)
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()[:12]


@dataclass
class ScenarioCell:
    """One resolved matrix cell: a factor-level selection and its `RunConfig`.

    Attributes
    ----------
    scenario_id:
        Identity of this cell (all factors, including platform).
    comparison_group_id:
        Identity of the cell's non-platform factor combination. Cells sharing
        this value are the paired set that one latent truth serves.
    truth_digest:
        Hash of the truth-relevant configuration subtrees. Two cells with the
        same digest produce byte-identical latent truth at equal replication
        ids; it is recorded so that pairing can be *verified* in the outputs
        rather than assumed.
    factor_levels:
        The factor-level selection this cell realizes.
    config:
        The fully resolved and validated run configuration.
    """

    scenario_id: str
    factor_levels: dict[str, str]
    config: RunConfig
    comparison_group_id: str = ""
    truth_digest: str = ""


def generate_scenarios(manifest: ExperimentManifest) -> list[ScenarioCell]:
    """Expand `manifest` into one validated `ScenarioCell` per matrix cell.

    Returns cells in deterministic order: the Cartesian product of
    `manifest.factors`, iterating factors in the order they appear in that
    dict and levels in the order listed for each factor.

    Raises:
        ValueError: if any cell's merged configuration fails to construct or
            validate as a :class:`~forest_acoustics.config.RunConfig`; the
            error names the offending `factor_levels` selection rather than
            silently skipping the cell.
    """
    defaults = _load_yaml_mapping(DEFAULT_CONFIG_PATH)
    base_user = _load_yaml_mapping(manifest.base_config)
    base_dict = _deep_merge(defaults, base_user)

    factor_names = list(manifest.factors.keys())
    level_lists = [manifest.factors[name] for name in factor_names]

    cells: list[ScenarioCell] = []
    for combo in product(*level_lists):
        factor_levels = dict(zip(factor_names, combo, strict=True))

        merged = dict(base_dict)
        for factor_name, level_name in zip(factor_names, combo, strict=True):
            override = manifest.levels[factor_name][level_name]
            merged = _deep_merge(merged, override)

        simulation_overrides: dict[str, Any] = dict(merged.get("simulation", {}))
        simulation_overrides["replications"] = manifest.replications
        if manifest.master_seed is not None:
            simulation_overrides["master_seed"] = manifest.master_seed
        merged = {**merged, "simulation": simulation_overrides}

        try:
            cfg = RunConfig.model_validate(merged)
            validate_config(cfg)
        except Exception as exc:
            raise ValueError(
                f"scenario cell with factor_levels={factor_levels!r} (derived from "
                f"manifest {manifest.name!r}) failed to construct/validate as a "
                f"RunConfig: {exc}"
            ) from exc

        cells.append(
            ScenarioCell(
                scenario_id=_scenario_id(factor_levels),
                factor_levels=factor_levels,
                config=cfg,
                comparison_group_id=_comparison_group_id(factor_levels),
                truth_digest=truth_config_digest(cfg),
            )
        )
    return cells


def scenario_factor_columns(cell: ScenarioCell) -> dict[str, str]:
    """Flatten `cell` into `{"factor_<name>": level, ..., "scenario_id": id}`.

    For tagging output rows (e.g. `replication_metrics` / `aggregated_metrics`
    tables) with which matrix cell they came from.
    """
    columns = {f"factor_{name}": level for name, level in cell.factor_levels.items()}
    columns["scenario_id"] = cell.scenario_id
    columns["comparison_group_id"] = cell.comparison_group_id
    return columns


def factor_code_columns(cell: ScenarioCell, code_map: dict[str, dict[str, str]]) -> dict[str, str]:
    """Short factor-code columns for `cell`, e.g. `{"code_platform": "STA", ...}`.

    `code_map` maps ``factor_name -> {level_name -> short_code}`` (the PDF
    codebook, Table 11). A factor absent from `code_map`, or a level absent from
    its sub-mapping, falls back to the raw level string. Used to tag output rows
    with the experiment matrix's human-readable codes.
    """
    columns: dict[str, str] = {}
    for name, level in cell.factor_levels.items():
        code = code_map.get(name, {}).get(level, level)
        columns[f"code_{name}"] = code
    return columns


def assign_priority_ids(
    cells: list[ScenarioCell], prefix: str, factor_order: list[str]
) -> dict[str, str]:
    """Map each cell's ``scenario_id`` to a stable ``"<prefix>-###"`` id.

    The numbering follows the Cartesian nesting of `factor_order` (outermost
    factor first), with each factor's levels ranked by first appearance across
    `cells` (i.e. the manifest's level order). This makes the ids deterministic
    and independent of the input ordering, matching the PDF combination-matrix
    tables (e.g. Table 13's ``P1-001 .. P1-216``). Factors not in `factor_order`
    do not affect the ordering. The numeric field is zero-padded to fit
    ``len(cells)``.
    """
    # Per-factor level order = order of first appearance in `cells`.
    level_rank: dict[str, dict[str, int]] = {name: {} for name in factor_order}
    for cell in cells:
        for name in factor_order:
            level = cell.factor_levels.get(name)
            if level is not None and level not in level_rank[name]:
                level_rank[name][level] = len(level_rank[name])

    def sort_key(cell: ScenarioCell) -> tuple[int, ...]:
        return tuple(
            level_rank[name].get(cell.factor_levels.get(name, ""), -1) for name in factor_order
        )

    ordered = sorted(cells, key=sort_key)
    width = max(3, len(str(len(ordered))))
    return {cell.scenario_id: f"{prefix}-{i + 1:0{width}d}" for i, cell in enumerate(ordered)}
