"""Load, merge, and serialize :class:`~forest_acoustics.config.models.RunConfig`.

Configuration resolution order
-------------------------------
1. ``configs/defaults/base.yaml`` supplies every field's default value.
2. The user-supplied YAML file is deep-merged *over* those defaults: nested
   mappings are merged key-by-key (recursively), and any other value type
   (scalars, lists) supplied by the user replaces the default outright.
3. The merged mapping is validated by constructing a :class:`RunConfig`
   (pydantic field validators run here) and then passed through
   :func:`forest_acoustics.config.validation.validate_config` for
   cross-field checks.

Locating ``base.yaml``
-----------------------
This module resolves the defaults file relative to its own location in the
installed/checked-out source tree: ``<repo_root>/configs/defaults/base.yaml``,
where ``<repo_root>`` is four parents up from this file
(``src/forest_acoustics/config/loading.py`` ->
``src/forest_acoustics/config`` -> ``src/forest_acoustics`` -> ``src`` ->
``<repo_root>``). This works for an editable install (``pip install -e .``)
since the source tree is not copied. It does not attempt to support a
non-editable/wheel install that lacks the ``configs/`` directory; such
packaging is out of scope for this milestone.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml

from .models import RunConfig
from .validation import validate_config

_REPO_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_CONFIG_PATH = _REPO_ROOT / "configs" / "defaults" / "base.yaml"


def deep_merge(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    """Recursively merge `override` on top of `base`, returning a new dict.

    For keys present in both and both mapping to dicts, merge recursively.
    Otherwise the value from `override` wins outright.

    Public because the same semantics are needed when merging
    ``platforms.<p>.overrides`` onto a loaded platform config
    (:func:`forest_acoustics.platforms.budget.prepare_platform_cfg`), and the
    two must not drift apart.
    """
    merged: dict[str, Any] = dict(base)
    for key, override_value in override.items():
        base_value = merged.get(key)
        if isinstance(base_value, dict) and isinstance(override_value, dict):
            merged[key] = deep_merge(base_value, override_value)
        else:
            merged[key] = override_value
    return merged


#: Backwards-compatible private alias for in-module callers.
_deep_merge = deep_merge


def _load_yaml_mapping(path: str | Path) -> dict[str, Any]:
    with open(path, encoding="utf-8") as f:
        data = yaml.safe_load(f)
    if data is None:
        return {}
    if not isinstance(data, dict):
        raise TypeError(f"expected a YAML mapping at top level of {path}, got {type(data)!r}")
    return data


def load_config(
    path: str | Path,
    *,
    defaults_path: str | Path = DEFAULT_CONFIG_PATH,
) -> RunConfig:
    """Load a user config YAML, deep-merge it over the defaults, and validate.

    Args:
        path: path to the user-supplied YAML configuration.
        defaults_path: path to the base defaults YAML (overridable for
            testing); defaults to ``configs/defaults/base.yaml`` resolved
            relative to the repository root.

    Returns:
        A fully-resolved and validated :class:`RunConfig`.

    Raises:
        FileNotFoundError: if either YAML file is missing.
        pydantic.ValidationError: if the merged config fails schema validation.
        forest_acoustics.config.validation.ConfigError: if the merged config
            fails cross-field validation.
    """
    defaults = _load_yaml_mapping(defaults_path)
    user = _load_yaml_mapping(path)
    merged = _deep_merge(defaults, user)
    cfg = RunConfig.model_validate(merged)
    validate_config(cfg)
    return cfg


def resolved_config_dict(cfg: RunConfig) -> dict[str, Any]:
    """Return the fully-resolved configuration as a plain JSON-compatible dict."""
    return cfg.model_dump(mode="json")


def dump_resolved_config(cfg: RunConfig, path: str | Path) -> None:
    """Write the fully-resolved configuration to `path` as deterministic YAML.

    Keys are sorted and flow style is disabled so that repeated calls with an
    unchanged `cfg` produce byte-identical output, satisfying the
    reproducibility requirement that a saved `resolved_config.yaml` be stable
    across runs.
    """
    data = resolved_config_dict(cfg)
    with open(path, "w", encoding="utf-8") as f:
        yaml.safe_dump(data, f, sort_keys=True, default_flow_style=False)
