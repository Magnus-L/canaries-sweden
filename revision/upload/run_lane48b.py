#!/usr/bin/env python3
"""
run_lane48b.py -- LANE 48b (EL67898R1): is the early field slope a construction break?
Submit this file to BatchClient. Uses lane 48's caches; new SQL is small (2017-18 graduates with
their own-year field where LISA has it; aid percentiles on the old scale).

  117_graduates.py         rerun: A now also reports base cohort 2019; 2017-18 field from own year.
  117_graduates_oldaid.py  the same with the aid percentile on the old SUN scale in every cohort.

EXPORT: output_117/117_summary.txt, grad_slopes.csv
        output_117_oldaid/117_summary_oldaid.txt, grad_slopes_oldaid.csv
  (the other output_117 files may be exported again; NOT logs, NOT *_internal/)
"""
import os
import sys
from pathlib import Path

for v in ("CANARIES_112_OUT", "CANARIES_110_OUT", "CANARIES_82_OUT", "CANARIES_80_OUT", "CANARIES_73_OUT",
          "CANARIES_107_OUT"):
    os.environ[v] = "output_117"
os.environ["CANARIES_RWORK_TAG"] = "_48b"

sys.path.insert(0, str(Path(__file__).resolve().parent))
import _lane  # noqa: E402

STAGES = [
    ("117_graduates.py", "output_117/117_summary.txt", 20),
    ("117_graduates_oldaid.py", "output_117_oldaid/117_summary_oldaid.txt", 20),
]

if __name__ == "__main__":
    _lane.run("48b", STAGES)
