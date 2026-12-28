#!/usr/bin/env python3
"""
number_exhibits.py: give every exhibit in MAPPING.csv the number and section it has in the
compiled manuscript, and rewrite the README's list of tables and programs from it.

WHY. LaTeX numbers the exhibits, so moving one table renumbers those after it. A number typed
here goes stale without a warning. MAPPING.csv is therefore keyed on the exhibit's LaTeX label,
which does not change, and this script reads the numbers from the compiler's own .aux files.

WHAT IT CHANGES. In MAPPING.csv the columns `exhibit`, `document` and `section` of the exhibit
rows (labels tab: and fig:). Rows of claims in the text are not touched. An exhibit that is no
longer in the paper or its online appendix is marked "offline appendix" if appendix_offline.tex
holds its label, and "package only" otherwise. In README.md it rewrites the table between the
two markers.

IT STOPS, and writes nothing, if an exhibit of the manuscript has no row in MAPPING.csv.

Usage (after the paper and the online appendix have been compiled with their .aux files kept):
    python 0_verification/number_exhibits.py [compiled_folder]          # rewrite
    python 0_verification/number_exhibits.py [compiled_folder] --check  # compare only; exit 1 if stale
The folder defaults to config.PAPER_DIR.
"""
from __future__ import annotations

import csv
import io
import re
import sys
from pathlib import Path

PACKAGE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PACKAGE))
from config import PAPER_DIR  # noqa: E402

MAPPING, README = PACKAGE / "MAPPING.csv", PACKAGE / "README.md"
BEGIN, END = "<!-- exhibits:begin (written by number_exhibits.py) -->", "<!-- exhibits:end -->"
DOCUMENTS = (("main_3rev", "main", ""), ("appendix", "OA", "OA "))
KIND = {"table": "Table", "figure": "Figure"}


def printed_exhibits(folder: Path) -> dict:
    """label -> (exhibit, document, section), in the order the manuscript prints them.

    A label's line in the .aux file ends with its hyperref anchor ("table.caption.12" or
    "table.A.3"), whose first word says whether it is a table or a figure. The section is the
    last one opened before the label, read from the table-of-contents lines of the same file."""
    found = {}
    for stem, document, prefix in DOCUMENTS:
        aux = folder / f"{stem}.aux"
        if not aux.is_file():
            raise SystemExit(f"{aux} not found: compile {stem}.tex and keep its .aux file.")
        section = ""
        for line in aux.read_text(encoding="utf-8", errors="replace").splitlines():
            m = re.search(r"\\contentsline \{(?:sub)?section\}\{\\numberline \{([^}]*)\}", line)
            if m:
                section = m.group(1)
            m = re.match(r"\\newlabel\{((?:tab|fig):[^}]+)\}\{\{([^}]*)\}", line)
            if m:
                kind = re.search(r"\{(table|figure)[.}]", line)
                word = KIND[kind.group(1)] if kind else ("Table" if m.group(1).startswith("tab") else "Figure")
                found[m.group(1)] = (f"{word} {m.group(2)}", document, section)
    return found


def with_inputs(tex: Path, folder: Path) -> str:
    """A LaTeX file followed by the table files it includes: a table's label often sits in its
    own file. Commented-out lines are dropped, so an exhibit that is switched off is not found."""
    def live(p: Path) -> str:
        return re.sub(r"(?<!\\)%.*", "", p.read_text(encoding="utf-8"))
    text = live(tex)
    for name in re.findall(r"\\input\{([^}]+)\}", text):
        name = name if name.endswith(".tex") else name + ".tex"
        for p in (folder / name, folder / "tables" / name):
            if p.is_file():
                text += live(p)
                break
    return text


def readme_table(rows: list, printed: dict) -> str:
    """The manuscript's exhibits in print order; then, by program, what is built but not printed."""
    by_label = {r["label"]: r for r in rows}
    prefix = {d: p for _, d, p in DOCUMENTS}

    def program(r):
        return "; ".join(f"`{s.strip()}`" for s in r["scripts"].split(";")) if "/" in r["scripts"] else "typed in the manuscript"

    def output(r):
        return ", ".join(f"`{Path(s.strip()).name}`" for s in r["output"].split(";") if s.strip())

    out = ["| Exhibit | Program | Output |", "|---|---|---|"]
    for label, (exhibit, document, _) in printed.items():
        r = by_label[label]
        out.append(f"| {prefix[document]}{exhibit} | {program(r)} | {output(r)} |")
    out += ["", "Built by the package and not printed in the paper or its online appendix:", "",
            "| Where | Program | Output |", "|---|---|---|"]
    for r in rows:
        if r["document"] in ("offline", "none"):
            out.append(f"| {r['exhibit']} | {program(r)} | {output(r)} |")
    return "\n".join(out)


def main() -> int:
    args = [a for a in sys.argv[1:] if a != "--check"]
    folder = Path(args[0]) if args else PAPER_DIR
    printed = printed_exhibits(folder)
    offline = with_inputs(folder / "appendix_offline.tex", folder)

    with open(MAPPING, encoding="utf-8", newline="") as fh:
        reader = csv.DictReader(fh)
        fields, rows = reader.fieldnames, list(reader)
    missing = [l for l in printed if l not in {r["label"] for r in rows}]
    if missing:
        print("in the manuscript but not in MAPPING.csv: " + ", ".join(missing))
        return 1
    for r in rows:
        label = r["label"]
        if label in printed:
            r["exhibit"], r["document"], r["section"] = printed[label]
        elif label.startswith(("tab:", "fig:")):
            if "\\label{" + label + "}" in offline:
                r["exhibit"], r["document"], r["section"] = "offline appendix", "offline", ""
            else:
                r["exhibit"], r["document"], r["section"] = "package only", "none", ""

    buffer = io.StringIO()
    writer = csv.DictWriter(buffer, fields, lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    mapping_new = buffer.getvalue()
    readme_old = README.read_text(encoding="utf-8")
    head, rest = readme_old.split(BEGIN)
    tail = rest.split(END)[1]
    readme_new = f"{head}{BEGIN}\n{readme_table(rows, printed)}\n{END}{tail}"

    stale = [n for n, a, b in (("MAPPING.csv", MAPPING.read_text(encoding="utf-8"), mapping_new),
                               ("README.md", readme_old, readme_new)) if a != b]
    counts = f"{len(printed)} exhibits in the paper and the online appendix"
    if "--check" in sys.argv:
        print(f"{counts}; " + ("stale: " + ", ".join(stale) if stale else "every number is current"))
        return 1 if stale else 0
    MAPPING.write_text(mapping_new, encoding="utf-8")
    README.write_text(readme_new, encoding="utf-8")
    print(f"{counts}; rewritten: {', '.join(stale) or 'nothing'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
