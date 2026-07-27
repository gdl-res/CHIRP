"""Unit tests for `forest_acoustics.simulation.checkpoint`.

Covers `read_completed`, `mark_completed`, `write_checkpoint`, and
`is_completed`: absence handling, persistence, idempotency, and
deterministic (sorted) file content.
"""

from __future__ import annotations

import json
from pathlib import Path

from forest_acoustics.simulation.checkpoint import (
    is_completed,
    mark_completed,
    read_completed,
    write_checkpoint,
)


def test_read_completed_empty_when_absent(tmp_path: Path) -> None:
    assert read_completed(tmp_path) == set()


def test_is_completed_false_when_absent(tmp_path: Path) -> None:
    assert is_completed(tmp_path, "abc123") is False


def test_mark_completed_adds_and_persists(tmp_path: Path) -> None:
    mark_completed(tmp_path, "scenario_a")

    assert read_completed(tmp_path) == {"scenario_a"}
    assert is_completed(tmp_path, "scenario_a") is True
    assert is_completed(tmp_path, "scenario_b") is False
    assert (tmp_path / "checkpoint.json").is_file()


def test_mark_completed_accumulates_across_calls(tmp_path: Path) -> None:
    mark_completed(tmp_path, "scenario_a")
    mark_completed(tmp_path, "scenario_b")

    assert read_completed(tmp_path) == {"scenario_a", "scenario_b"}


def test_mark_completed_is_idempotent(tmp_path: Path) -> None:
    mark_completed(tmp_path, "scenario_a")
    mark_completed(tmp_path, "scenario_a")

    assert read_completed(tmp_path) == {"scenario_a"}
    path = tmp_path / "checkpoint.json"
    data = json.loads(path.read_text(encoding="utf-8"))
    assert data["completed"] == ["scenario_a"]


def test_write_checkpoint_read_completed_round_trip(tmp_path: Path) -> None:
    completed = {"z_scenario", "a_scenario", "m_scenario"}
    write_checkpoint(tmp_path, completed)

    assert read_completed(tmp_path) == completed


def test_write_checkpoint_overwrites_existing_content(tmp_path: Path) -> None:
    write_checkpoint(tmp_path, {"scenario_a", "scenario_b"})
    write_checkpoint(tmp_path, {"scenario_c"})

    assert read_completed(tmp_path) == {"scenario_c"}


def test_checkpoint_file_content_is_deterministic_sorted(tmp_path: Path) -> None:
    write_checkpoint(tmp_path, {"c_scenario", "a_scenario", "b_scenario"})

    path = tmp_path / "checkpoint.json"
    data = json.loads(path.read_text(encoding="utf-8"))
    assert data["completed"] == ["a_scenario", "b_scenario", "c_scenario"]


def test_write_checkpoint_content_independent_of_set_insertion_order(tmp_path: Path) -> None:
    first_dir = tmp_path / "first"
    second_dir = tmp_path / "second"

    ids = ["scenario_x", "scenario_y", "scenario_z"]
    set_a: set[str] = set()
    for scenario_id in ids:
        set_a.add(scenario_id)
    set_b: set[str] = set()
    for scenario_id in reversed(ids):
        set_b.add(scenario_id)

    write_checkpoint(first_dir, set_a)
    write_checkpoint(second_dir, set_b)

    content_a = (first_dir / "checkpoint.json").read_text(encoding="utf-8")
    content_b = (second_dir / "checkpoint.json").read_text(encoding="utf-8")
    assert content_a == content_b


def test_write_checkpoint_creates_output_dir(tmp_path: Path) -> None:
    nested = tmp_path / "does" / "not" / "exist" / "yet"
    write_checkpoint(nested, {"scenario_a"})

    assert read_completed(nested) == {"scenario_a"}
