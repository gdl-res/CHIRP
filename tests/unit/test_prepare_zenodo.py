"""Unit tests for scripts/prepare_zenodo.py (no dependence on real results)."""

from __future__ import annotations

import importlib.util
import json
import sys
import zipfile
from pathlib import Path

import pytest

_SPEC = importlib.util.spec_from_file_location(
    "prepare_zenodo", Path(__file__).resolve().parents[2] / "scripts" / "prepare_zenodo.py"
)
assert _SPEC and _SPEC.loader
pz = importlib.util.module_from_spec(_SPEC)
sys.modules["prepare_zenodo"] = pz
_SPEC.loader.exec_module(pz)


def _entries(tmp_path: Path) -> list[tuple[str, bytes | Path]]:
    f = tmp_path / "data.bin"
    f.write_bytes(b"x" * 5000)
    return [("r/z.txt", b"zzz"), ("r/a.txt", b"aaa"), ("r/data.bin", f)]


def test_zip_is_deterministic(tmp_path: Path) -> None:
    ents = _entries(tmp_path)
    pz.deterministic_zip(ents, tmp_path / "one.zip")
    pz.deterministic_zip(list(reversed(ents)), tmp_path / "two.zip")
    assert (tmp_path / "one.zip").read_bytes() == (tmp_path / "two.zip").read_bytes()


def test_zip_sorted_fixed_metadata_no_dirs(tmp_path: Path) -> None:
    members = pz.deterministic_zip(_entries(tmp_path), tmp_path / "o.zip")
    with zipfile.ZipFile(tmp_path / "o.zip") as zf:
        infos = zf.infolist()
        names = [i.filename for i in infos]
        assert names == sorted(names)
        assert not any(n.endswith("/") for n in names)
        assert all(i.date_time == (1980, 1, 1, 0, 0, 0) for i in infos)
        assert all(i.external_attr == 0o644 << 16 for i in infos)
        assert zf.read("r/data.bin") == b"x" * 5000
    assert [m.member_path for m in members] == names
    assert members[0].size_bytes == 3


def test_duplicate_names_rejected(tmp_path: Path) -> None:
    with pytest.raises(pz.PrepareError):
        pz.deterministic_zip([("a", b"1"), ("a", b"2")], tmp_path / "d.zip")


def test_rewrite_abs_paths() -> None:
    root = Path("/home/someone/repo")
    text = "see /home/someone/repo/figures/x.png and root /home/someone/repo ok"
    out = pz.rewrite_abs_paths(text, root)
    assert out == "see figures/x.png and root . ok"
    assert "/home/someone" not in out


def test_dir_entries_rewrite_and_abs_check(tmp_path: Path) -> None:
    root = tmp_path / "repo"
    base = root / "figs"
    base.mkdir(parents=True)
    (base / "report.txt").write_text(f"file {root}/figs/a.png\n")
    (base / "empty").mkdir()
    ents = dict(pz.dir_entries(base, "figs", root, rewrite=True))
    assert ents["figs/report.txt"] == b"file figs/a.png\n"
    assert list(ents) == ["figs/report.txt"]
    with pytest.raises(pz.PrepareError):
        pz.dir_entries(base, "figs", root, rewrite=False)


def test_exclusions_constant() -> None:
    assert "CLAUDE.md" in pz.SOURCE_EXCLUDE_FILES
    assert "HANDOFF.md" in pz.SOURCE_EXCLUDE_FILES
    assert pz.is_source_excluded(".claude/settings.json")
    assert not pz.is_source_excluded("README.md")
    assert "manuscript_implications.md" in pz.ANALYSIS_EXCLUDE_FILES


def test_placeholder_substitution_and_json() -> None:
    tpl = '{"version": "{{GIT_COMMIT}}", "related": "{{SOURCE_ARCHIVE}}"}'
    out = pz.substitute_placeholders(tpl, {"GIT_COMMIT": "abc123", "SOURCE_ARCHIVE": "s.zip"})
    assert "{{" not in out
    assert json.loads(out) == {"version": "abc123", "related": "s.zip"}


def test_sha256sums_format(tmp_path: Path) -> None:
    (tmp_path / "b.txt").write_bytes(b"b")
    (tmp_path / "a.txt").write_bytes(b"a")
    dest = pz.write_sha256sums(tmp_path)
    lines = dest.read_text().splitlines()
    assert [ln.split("  ")[1] for ln in lines] == ["a.txt", "b.txt"]
    assert len(lines[0].split("  ")[0]) == 64


def test_manuscript_notes_excluded_from_source_anywhere() -> None:
    assert pz.is_source_excluded("analysis/paper_v1/manuscript_implications.md")
    assert pz.is_source_excluded("analysis/platform_sensitivity_v1/manuscript_insertions.tex")
    assert pz.is_source_excluded("docs/manuscript_implications.md")
    assert not pz.is_source_excluded("docs/output_schema.md")


def test_results_and_figures_withheld_from_source() -> None:
    assert pz.is_source_excluded("figures/core_v3/fig_core_comparison.pdf")
    assert pz.is_source_excluded("analysis/platform_sensitivity_v1/results_summary.md")
    assert not pz.is_source_excluded("src/forest_acoustics/cli.py")


def test_scrub_spec_refs_replaces_every_form() -> None:
    text = (
        "Targets CLAUDE.md's list.\n"
        "# see ``CLAUDE.md`` and `CLAUDE.md`.\n"
        "CLAUDE.md lists it. CLAUDE.md again\n"
    )
    out = pz.scrub_spec_refs(text)
    assert "CLAUDE" not in out
    assert "Targets the design specification's list." in out
    assert "# see the design specification and the design specification." in out
    assert "The design specification lists it. The design specification again" in out


def test_find_forbidden(tmp_path: Path) -> None:
    f = tmp_path / "x.bin"
    f.write_bytes(b"\x00abc Anthropic \x01")
    assert pz.find_forbidden("a/x.bin", f)
    assert pz.find_forbidden("a/.claude/y", b"ok")
    assert pz.find_forbidden("a/ok.txt", b"clean text") is None


def test_packaging_tooling_withheld_from_source() -> None:
    assert pz.is_source_excluded("scripts/prepare_zenodo.py")
    assert pz.is_source_excluded("tests/unit/test_prepare_zenodo.py")
