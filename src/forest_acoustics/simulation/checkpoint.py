"""Experiment-batch checkpointing: `checkpoint.json` read/write helpers.

A checkpoint records which scenario cells (by `scenario_id`, see
:mod:`forest_acoustics.experiments.matrix`) have *successfully* completed
within an experiment batch's output directory. This is the sole mechanism
the batch executor (:mod:`forest_acoustics.experiments.runner`) uses to
decide, on `resume=True`, which cells to skip -- a cell that raised during
execution must never be marked completed, so a later resume retries it (see
CLAUDE.md, "Simulation engine": "checkpointing", "graceful interruption",
"resumable experiment batches").

File format
-----------
Plain JSON: ``{"completed": [scenario_id, ...]}``, with the list always
written sorted for deterministic, diffable file content -- independent of
insertion order or of the underlying set's iteration order.

Determinism / atomicity
------------------------
Writes are atomic (write to a temporary file in the same directory, then
`os.replace` it over the destination) so a process interrupted mid-write
never leaves `checkpoint.json` truncated or corrupt for a subsequent resume
to read.
"""

from __future__ import annotations

import json
import os
from pathlib import Path

__all__ = ["is_completed", "mark_completed", "read_completed", "write_checkpoint"]

_CHECKPOINT_FILENAME = "checkpoint.json"


def _checkpoint_path(output_dir: str | Path) -> Path:
    return Path(output_dir) / _CHECKPOINT_FILENAME


def read_completed(output_dir: str | Path) -> set[str]:
    """Return the set of completed `scenario_id`s recorded in `checkpoint.json`.

    Returns an empty set if the checkpoint file does not exist under
    `output_dir` (e.g. a fresh, never-started experiment batch).
    """
    path = _checkpoint_path(output_dir)
    if not path.is_file():
        return set()
    with path.open(encoding="utf-8") as f:
        data = json.load(f)
    return set(data.get("completed", []))


def write_checkpoint(output_dir: str | Path, completed: set[str]) -> None:
    """Write `checkpoint.json` under `output_dir`, replacing any existing file.

    `completed` is written as a sorted list for deterministic file content.
    The write is atomic: a temporary file is written first and then moved
    into place with `os.replace`, so a concurrent reader (or a process killed
    mid-write) never observes a partially written file.
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    path = _checkpoint_path(output_dir)
    payload = {"completed": sorted(completed)}

    tmp_path = path.with_suffix(path.suffix + ".tmp")
    with tmp_path.open("w", encoding="utf-8") as f:
        json.dump(payload, f, sort_keys=True, indent=2)
        f.write("\n")
    os.replace(tmp_path, path)


def mark_completed(output_dir: str | Path, scenario_id: str) -> None:
    """Add `scenario_id` to `checkpoint.json` under `output_dir` and persist it.

    Idempotent: marking an already-completed `scenario_id` a second time
    leaves the checkpoint content unchanged (aside from the deterministic
    re-write). Read-modify-write is not safe against concurrent writers to
    the same `output_dir`; the experiment runner calls this from a single
    sequential loop, so no external locking is implemented here.
    """
    completed = read_completed(output_dir)
    completed.add(scenario_id)
    write_checkpoint(output_dir, completed)


def is_completed(output_dir: str | Path, scenario_id: str) -> bool:
    """Whether `scenario_id` is recorded as completed in `checkpoint.json`."""
    return scenario_id in read_completed(output_dir)
