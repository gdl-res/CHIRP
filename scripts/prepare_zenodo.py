#!/usr/bin/env python
"""Stage a Zenodo deposit for the ``paper_v1`` simulation programme.

Produces, under the output directory (default ``dist/zenodo/``):

* ``CHIRP_simulation_results_paper_v1.zip``  (results/paper_v1)
* ``CHIRP_analysis_paper_v1.zip``            (analysis/paper_v1 minus manuscript drafts)
* ``CHIRP_manuscript_figures.zip``           (only the figures the manuscript uses)
* ``CHIRP_source_code_<shortsha>.zip``       (code, configs, docs at HEAD; no results)
* ``README.md`` and ``.zenodo.json``         (from ``docs/zenodo`` templates)
* ``SHA256SUMS.txt`` and ``FILE_INVENTORY.csv``

Archives are byte-reproducible: sorted members, fixed timestamps and permissions, fixed
compression level, and no directory entries. Archive members keep their repository
paths, so unpacking every archive into one directory restores the repository layout.

Assistant-tooling files are withheld, references to them in packaged text are replaced by
a neutral phrase, and staging aborts if any packaged name or byte still mentions them.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import re
import shutil
import subprocess
import sys
from collections.abc import Iterable, Iterator
from pathlib import Path
from typing import NamedTuple

REPO_ROOT = Path(__file__).resolve().parents[1]

RESULTS_ZIP = "CHIRP_simulation_results_paper_v1.zip"
ANALYSIS_ZIP = "CHIRP_analysis_paper_v1.zip"
FIGURES_ZIP = "CHIRP_manuscript_figures.zip"

#: Tracked files / prefixes withheld from the source archive.
SOURCE_EXCLUDE_FILES: frozenset[str] = frozenset(
    {
        "CLAUDE.md",
        "CLAUDE_CHIRP_NEW_EXP.md",
        "HANDOFF.md",
        "claude_code_figure_instructions.md",
        "CORRECTIVE_IMPLEMENTATION_PLAN_REVISED.md",
        # Deposit tooling: it names the withheld files in order to scrub them.
        "scripts/prepare_zenodo.py",
        "tests/unit/test_prepare_zenodo.py",
    }
)
#: Results and figures are deposited in their own archives, restricted to what the
#: manuscript uses; the tracked copies (including superseded programmes) are withheld.
SOURCE_EXCLUDE_PREFIXES: tuple[str, ...] = (".claude/", "analysis/", "figures/")
#: Manuscript-drafting notes, withheld from every archive under any directory.
SOURCE_EXCLUDE_BASENAMES: frozenset[str] = frozenset(
    {"manuscript_implications.md", "manuscript_insertions.tex"}
)

#: Files in analysis/paper_v1 that are manuscript drafts and are not deposited.
ANALYSIS_EXCLUDE_FILES: frozenset[str] = frozenset(
    {"manuscript_implications.md", "manuscript_insertions.tex"}
)

#: Manuscript figure -> (directory under figures/, file stem, plotted-data CSV or None).
#: Figure 1 is a conceptual illustration that is not produced by this repository.
MANUSCRIPT_FIGURES: tuple[tuple[str, str, str, str | None], ...] = (
    (
        "Figure 2",
        "",
        "fig02ab_realization_and_sampling",
        "paper_v2/data/fig01_simulation_schematic.csv",
    ),
    (
        "Figure 3",
        "paper_v2",
        "fig02_static_ugv_duration",
        "paper_v2/data/fig02_static_ugv_duration.csv",
    ),
    (
        "Figure 4",
        "paper_v2",
        "fig04_space_time_allocation",
        "paper_v2/data/fig04_space_time_allocation.csv",
    ),
    (
        "Figure 4",
        "paper_v2",
        "fig04_space_time_allocation_row",
        "paper_v2/data/fig04_space_time_allocation.csv",
    ),
    ("Figure 5", "paper_v2", "fig06_deployability", "paper_v2/data/fig06_deployability.csv"),
    (
        "Figure 6",
        "paper_v2",
        "fig05_masking_behaviour",
        "paper_v2/data/fig05_masking_behaviour.csv",
    ),
    ("Figure 7", "", "chirp_figure08_qualitative_radars", None),
    (
        "Figure C1",
        "paper_v2",
        "figS3_tolerance_sensitivity",
        "paper_v2/data/figS3_tolerance_sensitivity.csv",
    ),
    (
        "Figure D2",
        "paper_v2",
        "figS1_metric_saturation",
        "paper_v2/data/figS1_metric_saturation.csv",
    ),
    ("Figure D3", "paper_v2", "figS5_route_policy", "paper_v2/data/figS5_route_policy.csv"),
    ("Figure D3", "paper_v2", "figS5_route_policy_row", "paper_v2/data/figS5_route_policy.csv"),
    (
        "Figure D4",
        "paper_v2",
        "figS2_attrition_thresholds",
        "paper_v2/data/figS2_attrition_thresholds.csv",
    ),
    (
        "Figure D5",
        "paper_v2",
        "figS7_propagation_robustness",
        "paper_v2/data/figS7_propagation_robustness.csv",
    ),
    (
        "Figure D5",
        "paper_v2",
        "figS7_propagation_robustness_row",
        "paper_v2/data/figS7_propagation_robustness.csv",
    ),
)
#: Provenance files deposited alongside the manuscript figures (paths under figures/).
FIGURE_EXTRAS: tuple[str, ...] = (
    "fig02ab_caption.txt",
    "fig02_simulation_framework_validation.txt",
    "paper_v2/README.md",
    "paper_v2/figure_validation_report.txt",
)
FIGURE_FORMATS: tuple[str, ...] = (".pdf", ".svg", ".png")

#: Byte patterns that must not appear in any packaged member name or content.
FORBIDDEN = re.compile(rb"claude|anthropic", re.IGNORECASE)
SPEC_PHRASE = "the design specification"
_SPEC_REF = re.compile(r"``CLAUDE\.md``|`CLAUDE\.md`|CLAUDE\.md")
#: Fixed rewrites applied before the generic one, for phrasings it would garble.
#: Pointers whose only purpose is to send the reader to the withheld file are dropped.
_SPEC_SPECIAL: tuple[tuple[re.Pattern[str], str], ...] = (
    (
        re.compile(
            r" See `CLAUDE\.md` for the full project specification,"
            r"\s+scientific scope, and milestone plan\."
        ),
        "",
    ),
    (re.compile(r"^- `CLAUDE\.md` — [^\n]*\n", re.MULTILINE), ""),
    (
        re.compile(r"\b([Tt]he) (?:``|`)?CLAUDE\.md(?:``|`)?(?=\s)"),
        r"\1 design specification",
    ),
    (
        re.compile(r"\b(specific|several|a) (?:``|`)?CLAUDE\.md(?:``|`)?(?=\s)"),
        r"\1 design-specification",
    ),
    (
        re.compile(r"(\|\s*)(?:``|`)?CLAUDE\.md(?:``|`)? requirement"),
        r"\1Specification requirement",
    ),
    (re.compile(r"(?:``|`)?CLAUDE\.md(?:``|`)?-"), "specification-"),
)
_LINE_MARKERS = re.compile(r"^[\s#*>/]*$")
_RULE_LINE = re.compile(r"^[\s#]*[-=~]{3,}\s*$")
_OPENS_ITEM = re.compile(r'^\s*(?:[-|]|"""|\'\'\'|#+\s)\s*$')

TEXT_SUFFIXES: frozenset[str] = frozenset(
    {".txt", ".md", ".csv", ".json", ".yaml", ".yml", ".tex", ".svg", ".toml"}
)

ZIP_DATE_TIME = (1980, 1, 1, 0, 0, 0)
ZIP_EXTERNAL_ATTR = 0o644 << 16
ZIP_COMPRESSLEVEL = 9
CHUNK = 1 << 20

Entry = tuple[str, "bytes | Path"]


class Member(NamedTuple):
    """One archive member recorded in the inventory."""

    archive: str
    member_path: str
    size_bytes: int
    sha256: str


class PrepareError(RuntimeError):
    """Raised for any condition that must abort staging."""


# --------------------------------------------------------------------------- pure helpers


def rewrite_abs_paths(text: str, root: Path | str) -> str:
    """Replace absolute ``root`` prefixes in ``text`` with repo-relative paths.

    ``<root>/x`` becomes ``x``; a bare ``<root>`` becomes ``.``.
    """
    root_s = str(root).rstrip("/")
    if not root_s:
        return text
    return text.replace(root_s + "/", "").replace(root_s, ".")


def _opens_sentence(text: str, start: int) -> bool:
    """True if position ``start`` in ``text`` begins a sentence, item or docstring."""
    line_start = text.rfind("\n", 0, start) + 1
    prefix = text[line_start:start]
    if _OPENS_ITEM.match(prefix):
        return True
    if not _LINE_MARKERS.match(prefix):
        tail = prefix.rstrip()
        return tail.endswith((".", "!", "?", '"""', "|"))
    # Only indentation or comment markers precede it: a blank line before it starts a
    # new paragraph; otherwise decide from how the previous line ends.
    before = text[:line_start].rstrip(" \t")
    if before.endswith("\n\n") or not before.strip():
        return True
    prev = before.rstrip()
    prev_line = prev[prev.rfind("\n") + 1 :]
    if _LINE_MARKERS.match(prev_line) or _RULE_LINE.match(prev_line):
        return True
    return prev_line.rstrip().endswith((".", "!", "?", ":", '"""'))


def scrub_spec_refs(text: str) -> str:
    """Replace references to the withheld assistant spec file with a neutral phrase.

    Fixed rewrites in :data:`_SPEC_SPECIAL` handle phrasings a plain substitution
    would garble; every remaining reference becomes :data:`SPEC_PHRASE`, capitalised
    where it opens a sentence, list item, table cell or docstring.
    """
    for pattern, repl in _SPEC_SPECIAL:
        text = pattern.sub(repl, text)

    def _sub(m: re.Match[str]) -> str:
        if _opens_sentence(text, m.start()):
            return SPEC_PHRASE[0].upper() + SPEC_PHRASE[1:]
        return SPEC_PHRASE

    return _SPEC_REF.sub(_sub, text)


def find_forbidden(arcname: str, src: bytes | Path) -> str | None:
    """Return a short description if ``arcname`` or its content matches :data:`FORBIDDEN`."""
    if FORBIDDEN.search(arcname.encode("utf-8")):
        return f"member name {arcname}"
    data = src if isinstance(src, bytes) else src.read_bytes()
    m = FORBIDDEN.search(data)
    if m:
        return f"content of {arcname} at byte {m.start()}"
    return None


def substitute_placeholders(text: str, mapping: dict[str, str]) -> str:
    """Replace literal ``{{KEY}}`` placeholders using ``mapping`` (keys without braces)."""
    for key, value in mapping.items():
        text = text.replace("{{" + key + "}}", value)
    return text


def _iter_chunks(src: bytes | Path) -> Iterator[bytes]:
    if isinstance(src, bytes):
        yield src
        return
    with open(src, "rb") as fh:
        while chunk := fh.read(CHUNK):
            yield chunk


def deterministic_zip(entries: Iterable[Entry], dest: Path) -> list[Member]:
    """Write ``entries`` (arcname, bytes-or-path) to ``dest`` as a reproducible zip.

    Members are sorted by arcname, carry a fixed timestamp and permissions, and are
    compressed at a fixed level. Files are streamed. Returns the member records.
    """
    import zipfile

    ordered = sorted(entries, key=lambda e: e[0])
    names = [n for n, _ in ordered]
    if len(set(names)) != len(names):
        raise PrepareError(f"duplicate archive member names in {dest.name}")
    members: list[Member] = []
    dest.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(dest, "w", zipfile.ZIP_DEFLATED, compresslevel=ZIP_COMPRESSLEVEL) as zf:
        for arcname, src in ordered:
            info = zipfile.ZipInfo(arcname, date_time=ZIP_DATE_TIME)
            info.compress_type = zipfile.ZIP_DEFLATED
            info.external_attr = ZIP_EXTERNAL_ATTR
            info.create_system = 3
            digest = hashlib.sha256()
            size = 0
            with zf.open(info, "w", force_zip64=True) as out:
                for chunk in _iter_chunks(src):
                    out.write(chunk)
                    digest.update(chunk)
                    size += len(chunk)
            members.append(Member(dest.name, arcname, size, digest.hexdigest()))
    return members


def sha256_file(path: Path) -> str:
    """Return the hex SHA-256 of a file, streamed."""
    digest = hashlib.sha256()
    for chunk in _iter_chunks(path):
        digest.update(chunk)
    return digest.hexdigest()


def is_source_excluded(path: str) -> bool:
    """True if a tracked path must not appear in the source archive."""
    return (
        path in SOURCE_EXCLUDE_FILES
        or path.startswith(SOURCE_EXCLUDE_PREFIXES)
        or path.rsplit("/", 1)[-1] in SOURCE_EXCLUDE_BASENAMES
    )


def write_sha256sums(out_dir: Path, name: str = "SHA256SUMS.txt") -> Path:
    """Write a ``sha256sum``-compatible file covering every file in ``out_dir`` but itself."""
    lines = []
    for p in sorted(out_dir.rglob("*")):
        if p.is_file() and p.name != name:
            rel = p.relative_to(out_dir).as_posix()
            lines.append(f"{sha256_file(p)}  {rel}")
    dest = out_dir / name
    dest.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return dest


def write_inventory(members: Iterable[Member], dest: Path) -> None:
    """Write the per-member inventory CSV."""
    with open(dest, "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh, lineterminator="\n")
        w.writerow(["archive", "member_path", "size_bytes", "sha256"])
        for m in members:
            w.writerow([m.archive, m.member_path, m.size_bytes, m.sha256])


# --------------------------------------------------------------------------- entry builders


def _files(base: Path) -> list[Path]:
    """All regular files under ``base`` (empty directories are ignored by construction)."""
    if not base.is_dir():
        raise PrepareError(f"missing input directory: {base}")
    return sorted(p for p in base.rglob("*") if p.is_file())


def _check_no_abs(path: Path, root: Path, arcname: str) -> None:
    if path.suffix.lower() in TEXT_SUFFIXES:
        if str(root).rstrip("/").encode() in path.read_bytes():
            raise PrepareError(f"absolute repo path found in packaged file {arcname}")


def dir_entries(
    base: Path,
    arc_root: str,
    root: Path,
    exclude: frozenset[str] = frozenset(),
    rewrite: bool = False,
) -> list[Entry]:
    """Build zip entries for a directory tree.

    With ``rewrite`` text files are read and absolute paths rewritten; otherwise text files
    are only checked for absolute paths.
    """
    entries: list[Entry] = []
    for p in _files(base):
        rel = p.relative_to(base).as_posix()
        if rel in exclude:
            continue
        arc = f"{arc_root}/{rel}"
        if rewrite and p.suffix.lower() in TEXT_SUFFIXES:
            text = rewrite_abs_paths(p.read_text(encoding="utf-8"), root)
            if str(root).rstrip("/") in text:
                raise PrepareError(f"absolute repo path survives rewrite in {arc}")
            entries.append((arc, text.encode("utf-8")))
        else:
            _check_no_abs(p, root, arc)
            entries.append((arc, p))
    return entries


def figure_entries(repo: Path) -> list[Entry]:
    """Entries for the manuscript figures only, plus a ``FIGURE_MAP.csv`` index.

    Every listed file must exist; a missing figure aborts staging rather than producing
    an incomplete deposit.
    """
    fig_dir = repo / "figures"
    wanted: set[str] = set(FIGURE_EXTRAS)
    rows = ["manuscript_figure,files,plotted_data"]
    for label, sub, stem, data in MANUSCRIPT_FIGURES:
        base = f"{sub}/{stem}" if sub else stem
        files = [base + ext for ext in FIGURE_FORMATS]
        wanted.update(files)
        if data:
            wanted.add(data)
        data_col = f"figures/{data}" if data else "qualitative synthesis; no plotted data"
        rows.append(f'{label},"figures/{base}.{{pdf,svg,png}}",{data_col}')
    entries: list[Entry] = []
    for rel in sorted(wanted):
        path = fig_dir / rel
        if not path.is_file():
            raise PrepareError(f"manuscript figure file missing: figures/{rel}")
        arc = f"figures/{rel}"
        if path.suffix.lower() in TEXT_SUFFIXES:
            text = rewrite_abs_paths(path.read_text(encoding="utf-8"), repo)
            if str(repo).rstrip("/") in text:
                raise PrepareError(f"absolute repo path survives rewrite in {arc}")
            entries.append((arc, text.encode("utf-8")))
        else:
            entries.append((arc, path))
    entries.append(("figures/FIGURE_MAP.csv", ("\n".join(rows) + "\n").encode("utf-8")))
    return entries


def _git(repo: Path, *args: str) -> bytes:
    try:
        return subprocess.run(
            ["git", "-C", str(repo), *args], check=True, capture_output=True
        ).stdout
    except (subprocess.CalledProcessError, FileNotFoundError) as exc:
        raise PrepareError(f"git {' '.join(args)} failed: {exc}") from exc


def git_head(repo: Path) -> tuple[str, str]:
    """Return (full sha, short sha) of HEAD."""
    full = _git(repo, "rev-parse", "HEAD").decode().strip()
    short = _git(repo, "rev-parse", "--short=7", "HEAD").decode().strip()
    return full, short


def is_dirty(repo: Path) -> bool:
    """True if tracked files have uncommitted changes."""
    return bool(_git(repo, "status", "--porcelain", "--untracked-files=no").strip())


def source_entries(repo: Path, arc_root: str) -> list[Entry]:
    """Tracked files at HEAD (from the object store, not the working tree) minus exclusions."""
    listing = _git(repo, "ls-tree", "-r", "-z", "HEAD")
    wanted: list[tuple[str, str]] = []
    for rec in listing.split(b"\0"):
        if not rec:
            continue
        meta, _, path_b = rec.partition(b"\t")
        mode, otype, sha = meta.decode().split()
        path = path_b.decode("utf-8")
        if otype != "blob" or is_source_excluded(path):
            continue
        wanted.append((path, sha))
    proc = subprocess.run(
        ["git", "-C", str(repo), "cat-file", "--batch"],
        input="".join(f"{sha}\n" for _, sha in wanted).encode(),
        check=True,
        capture_output=True,
    )
    buf = proc.stdout
    pos = 0
    entries: list[Entry] = []
    for path, sha in wanted:
        eol = buf.index(b"\n", pos)
        header = buf[pos:eol].split()
        if len(header) != 3 or header[0].decode() != sha:
            raise PrepareError(f"unexpected cat-file output for {path}")
        size = int(header[2])
        start = eol + 1
        data = buf[start : start + size]
        if b"\0" not in data:
            try:
                decoded = data.decode("utf-8")
            except UnicodeDecodeError:
                decoded = None
            if decoded is not None and _SPEC_REF.search(decoded):
                data = scrub_spec_refs(decoded).encode("utf-8")
        if Path(path).suffix.lower() in TEXT_SUFFIXES:
            root_s = str(repo).rstrip("/")
            if root_s.encode() in data:
                text = rewrite_abs_paths(data.decode("utf-8"), repo)
                if root_s in text:
                    raise PrepareError(f"absolute repo path survives rewrite in {path}")
                data = text.encode("utf-8")
        entries.append((f"{arc_root}/{path}", data))
        pos = start + size + 1
    return entries


# --------------------------------------------------------------------------- main flow


def _read_doc(repo: Path, rel: str) -> str:
    p = repo / rel
    if not p.is_file():
        raise PrepareError(f"required document missing: {rel}")
    return p.read_text(encoding="utf-8")


def stage(repo: Path, out: Path, force: bool, allow_dirty: bool) -> list[Member]:
    """Build the full deposit under ``out``. Returns all archive members."""
    repo = repo.resolve()
    if not allow_dirty and is_dirty(repo):
        raise PrepareError(
            "tracked files have uncommitted changes; commit them or pass --allow-dirty"
        )
    # Fail early on missing docs.
    readme = _read_doc(repo, "docs/zenodo/README_dataset.md")
    meta = _read_doc(repo, "docs/zenodo/zenodo_metadata.template.json")

    full, short = git_head(repo)
    source_zip = f"CHIRP_source_code_{short}.zip"

    if out.exists():
        if not force:
            raise PrepareError(f"output directory exists: {out} (use --force to replace it)")
        shutil.rmtree(out)
    out.mkdir(parents=True)

    mapping = {"GIT_COMMIT": full, "SOURCE_ARCHIVE": source_zip}
    (out / "README.md").write_text(substitute_placeholders(readme, mapping), encoding="utf-8")
    meta_text = substitute_placeholders(meta, mapping)
    try:
        json.loads(meta_text)
    except json.JSONDecodeError as exc:
        raise PrepareError(f".zenodo.json is not valid JSON after substitution: {exc}") from exc
    (out / ".zenodo.json").write_text(meta_text, encoding="utf-8")

    jobs: list[tuple[str, list[Entry]]] = [
        (RESULTS_ZIP, dir_entries(repo / "results" / "paper_v1", "results/paper_v1", repo)),
        (
            ANALYSIS_ZIP,
            dir_entries(
                repo / "analysis" / "paper_v1", "analysis/paper_v1", repo, ANALYSIS_EXCLUDE_FILES
            ),
        ),
        (FIGURES_ZIP, figure_entries(repo)),
        (source_zip, source_entries(repo, f"CHIRP-{short}")),
    ]
    for name, entries in jobs:
        for arcname, src in entries:
            hit = find_forbidden(arcname, src)
            if hit:
                raise PrepareError(f"forbidden reference in {name}: {hit}")
    members: list[Member] = []
    for name, entries in jobs:
        members.extend(deterministic_zip(entries, out / name))

    write_inventory(members, out / "FILE_INVENTORY.csv")
    write_sha256sums(out)
    return members


def _summary(out: Path, members: list[Member]) -> str:
    counts: dict[str, int] = {}
    for m in members:
        counts[m.archive] = counts.get(m.archive, 0) + 1
    lines = []
    total = 0
    for p in sorted(out.iterdir()):
        total += p.stat().st_size
        if p.suffix == ".zip":
            lines.append(
                f"{p.name}: {p.stat().st_size / 1e6:.1f} MB, {counts.get(p.name, 0)} members"
            )
    lines.append(f"total: {total / 1e6:.1f} MB in {out}")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    """CLI entry point."""
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--out", type=Path, default=REPO_ROOT / "dist" / "zenodo")
    ap.add_argument("--force", action="store_true", help="wipe an existing output directory")
    ap.add_argument("--allow-dirty", action="store_true", help="allow uncommitted tracked changes")
    args = ap.parse_args(argv)
    try:
        members = stage(REPO_ROOT, args.out.resolve(), args.force, args.allow_dirty)
    except PrepareError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    print(_summary(args.out.resolve(), members))
    return 0


if __name__ == "__main__":
    sys.exit(main())
