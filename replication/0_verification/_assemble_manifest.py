"""Assemble MANIFEST.csv: the rows for the paper, the rows for the online appendix, and one
identity row for every table that a builder writes and the manuscript inputs.

The table rows are not typed here. They are read from MAPPING.csv, whose exhibit numbers
number_exhibits.py takes from the compiled manuscript, so a renumbered appendix cannot leave a
stale table list behind. A table of the online appendix ("Table A7") with a built file under
output/tables/ gets a row; exhibits that are offline or in the package only do not. Table 1 of
the paper is typed in the manuscript with its columns in the paper's order, so its cells are
number rows in manifest_rows_main.csv instead.

    python 0_verification/_assemble_manifest.py
"""
import csv
import re
from pathlib import Path

HERE = Path(__file__).resolve().parent
PACKAGE = HERE.parent
HDR = ["id", "kind", "document", "where", "statistic", "printed", "source", "locator",
       "transform", "status", "note"]


def exhibit_order(name: str) -> tuple:
    """Sort key: the number of an appendix table."""
    return int(re.fullmatch(r"Table A(\d+)", name).group(1))


rows = []
for f in ("manifest_rows_main.csv", "manifest_rows_oa.csv"):
    rows += list(csv.DictReader(open(HERE / f, newline="", encoding="utf-8")))

tables = []
for r in csv.DictReader(open(PACKAGE / "MAPPING.csv", newline="", encoding="utf-8")):
    built = [p.strip() for p in r["output"].split(";") if p.strip().startswith("output/tables/")]
    if re.fullmatch(r"Table A\d+", r["exhibit"].strip()) and built:
        tables.append((r["exhibit"].strip(), Path(built[0]).name))
for i, (exhibit, name) in enumerate(sorted(tables, key=lambda t: exhibit_order(t[0])), 1):
    rows.append(dict(id=f"T{i:03d}", kind="table", document=f"tables/{name}", where=exhibit,
                     statistic="every number in the generated table", printed="",
                     source=f"output/tables/{name}", locator="", transform="", status="", note=""))

ids = [r["id"] for r in rows]
if len(ids) != len(set(ids)):
    raise SystemExit("duplicate ids in the manifest rows")
with open(PACKAGE / "MANIFEST.csv", "w", newline="", encoding="utf-8") as fh:
    w = csv.DictWriter(fh, fieldnames=HDR)
    w.writeheader()
    w.writerows(rows)
print(f"MANIFEST.csv: {len(rows)} rows, of which {len(tables)} tables")
