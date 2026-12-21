"""CSV and LaTeX emitters for the paper_v1 supporting tables.

Dependency-free LaTeX, mirroring ``make_core_v3_results_doc.py``'s hand-rolled
markdown: no ``tabulate``, no ``DataFrame.to_latex``. The mechanism is small
enough that owning it costs less than depending on someone else's escaping.

``emit`` writes the ``.csv`` and ``.tex`` together and runs the internal-name
guard over both, so a table cannot reach a manuscript carrying an experiment
identifier, and the machine-readable and typeset versions cannot drift apart.
"""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

import pandas as pd

from paper.labels import check_no_internal_names, relabel

_ESCAPES = {
    "\\": r"\textbackslash{}",
    "&": r"\&",
    "%": r"\%",
    "$": r"\$",
    "#": r"\#",
    "_": r"\_",
    "{": r"\{",
    "}": r"\}",
    "~": r"\textasciitilde{}",
    "^": r"\textasciicircum{}",
}


def escape(value: object) -> str:
    """LaTeX-safe rendering of one cell."""
    if value is None or (isinstance(value, float) and pd.isna(value)):
        return "--"
    if isinstance(value, bool):
        return "yes" if value else "no"
    if isinstance(value, float):
        text = f"{value:.4g}"
    else:
        text = str(value)
    return "".join(_ESCAPES.get(char, char) for char in text)


def latex_table(
    frame: pd.DataFrame,
    *,
    caption: str,
    label: str,
    column_format: str | None = None,
    max_rows: int | None = None,
) -> str:
    """A booktabs table. Long tables are truncated with an explicit note.

    Truncation is stated in the caption rather than done silently: a reader who
    cannot see that rows were dropped would take the printed table for the
    whole result, and the full data are one CSV away.
    """
    shown = frame if max_rows is None or len(frame) <= max_rows else frame.head(max_rows)
    truncated = len(shown) < len(frame)
    fmt = column_format or "l" * len(shown.columns)

    lines = [
        r"\begin{table}[htbp]",
        r"\centering",
        r"\small",
        rf"\caption{{{escape(caption)}"
        + (
            rf" First {len(shown)} of {len(frame)} rows; the complete table is in the "
            r"accompanying CSV."
            if truncated
            else ""
        )
        + "}",
        rf"\label{{{label}}}",
        rf"\begin{{tabular}}{{{fmt}}}",
        r"\toprule",
        " & ".join(escape(c) for c in shown.columns) + r" \\",
        r"\midrule",
    ]
    lines.extend(" & ".join(escape(v) for v in row) + r" \\" for row in shown.to_numpy())
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}", ""]
    return "\n".join(lines)


def emit(
    frame: pd.DataFrame,
    *,
    stem: str,
    caption: str,
    out_dir: Path,
    columns: Sequence[str] | None = None,
    max_rows: int | None = 40,
    apply_labels: bool = True,
) -> list[str]:
    """Write ``<stem>.csv`` and ``<stem>.tex``; return any naming offences."""
    out_dir.mkdir(parents=True, exist_ok=True)
    subset = frame[[c for c in columns if c in frame.columns]] if columns else frame
    labelled = relabel(subset) if apply_labels else subset

    labelled.to_csv(out_dir / f"{stem}.csv", index=False)
    (out_dir / f"{stem}.tex").write_text(
        latex_table(labelled, caption=caption, label=f"tab:{stem}", max_rows=max_rows),
        encoding="utf-8",
    )
    print(f"  wrote {stem}.csv / {stem}.tex  ({len(labelled)} rows)")
    return check_no_internal_names(labelled, where=stem)
