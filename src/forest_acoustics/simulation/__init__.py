"""Discrete-event simulation engine, state, and checkpointing.

Import-cycle note
-----------------
The lightweight data/support modules (``records``, ``seeds``, ``state``,
``checkpoint``) are imported eagerly -- ``checkpoint`` only depends on the
standard library (``json``, ``os``, ``pathlib``), so it introduces no import
cycle. The heavier ``engine`` and ``survey`` modules are exposed
*lazily* via :pep:`562` ``__getattr__`` because they import the
:mod:`forest_acoustics.acoustics` package, which in turn imports
:mod:`forest_acoustics.simulation.records` -- importing that submodule runs this
package's ``__init__``. Importing ``engine``/``survey`` eagerly here would
therefore create a circular import whenever ``acoustics`` is the first module
imported in a process. Deferring them keeps ``simulation.records`` cheaply
importable by ``acoustics``/``inference``/``metrics`` while still allowing
``from forest_acoustics.simulation import run_simulation`` to work.
"""

from __future__ import annotations

import importlib
from typing import TYPE_CHECKING, Any

from forest_acoustics.simulation.checkpoint import (
    is_completed,
    mark_completed,
    read_completed,
    write_checkpoint,
)
from forest_acoustics.simulation.records import (
    CallSet,
    DetectionHistory,
    DetectionResult,
    MissionLog,
    Route,
    SourcePopulation,
    StationLayout,
    UGVMissionLog,
    Waypoint,
)
from forest_acoustics.simulation.seeds import STREAM_NAMES, SeedManager
from forest_acoustics.simulation.state import RunState

if TYPE_CHECKING:
    from forest_acoustics.simulation.engine import make_run_id, run_simulation
    from forest_acoustics.simulation.survey import (
        SurveyResult,
        build_observation_rows,
        run_static_survey,
    )
    from forest_acoustics.simulation.uav_survey import (
        UAVSurveyResult,
        build_uav_observation_rows,
        run_uav_survey,
    )
    from forest_acoustics.simulation.ugv_survey import (
        UGVSurveyResult,
        build_ugv_observation_rows,
        run_ugv_survey,
    )

#: Names provided lazily to break the ``simulation`` <-> ``acoustics`` import
#: cycle (see module docstring). Maps attribute name -> defining module.
_LAZY_EXPORTS: dict[str, str] = {
    "make_run_id": "forest_acoustics.simulation.engine",
    "run_simulation": "forest_acoustics.simulation.engine",
    "SurveyResult": "forest_acoustics.simulation.survey",
    "build_observation_rows": "forest_acoustics.simulation.survey",
    "run_static_survey": "forest_acoustics.simulation.survey",
    "UAVSurveyResult": "forest_acoustics.simulation.uav_survey",
    "build_uav_observation_rows": "forest_acoustics.simulation.uav_survey",
    "run_uav_survey": "forest_acoustics.simulation.uav_survey",
    "UGVSurveyResult": "forest_acoustics.simulation.ugv_survey",
    "build_ugv_observation_rows": "forest_acoustics.simulation.ugv_survey",
    "run_ugv_survey": "forest_acoustics.simulation.ugv_survey",
}


def __getattr__(name: str) -> Any:
    """Lazily resolve ``engine``/``survey`` exports on first access (PEP 562)."""
    module_path = _LAZY_EXPORTS.get(name)
    if module_path is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    module = importlib.import_module(module_path)
    return getattr(module, name)


def __dir__() -> list[str]:
    return sorted(__all__)


__all__ = [
    "STREAM_NAMES",
    "CallSet",
    "DetectionHistory",
    "DetectionResult",
    "MissionLog",
    "Route",
    "RunState",
    "SeedManager",
    "SourcePopulation",
    "StationLayout",
    "SurveyResult",
    "UAVSurveyResult",
    "UGVMissionLog",
    "UGVSurveyResult",
    "Waypoint",
    "build_observation_rows",
    "build_ugv_observation_rows",
    "build_uav_observation_rows",
    "is_completed",
    "make_run_id",
    "mark_completed",
    "read_completed",
    "run_simulation",
    "run_static_survey",
    "run_ugv_survey",
    "run_uav_survey",
    "write_checkpoint",
]
