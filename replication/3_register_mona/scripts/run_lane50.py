#!/usr/bin/env python3
"""
run_lane50.py -- LANE 50 (EL67898R1): graduates in the arrivals account on a fixed-width pool.
Submit this file to BatchClient. Reruns 117 only; every pull is cached from lanes 48/48b (no new SQL).

  117_graduates.py   part E now also splits graduates into a pool of fixed width (graduated in t-2
                     or t-1) beside v2's 'graduated by t', whose pool grows each year. Every other
                     part is unchanged and should reproduce lane 48b to the digit.

EXPORT: output_117/117_summary.txt, grad_account.csv
  (NOT logs, NOT output_117_internal/)
"""
import os
import sys
from pathlib import Path

for v in ("CANARIES_112_OUT", "CANARIES_110_OUT", "CANARIES_82_OUT", "CANARIES_80_OUT", "CANARIES_73_OUT",
          "CANARIES_107_OUT"):
    os.environ[v] = "output_117"
os.environ["CANARIES_RWORK_TAG"] = "_50"

sys.path.insert(0, str(Path(__file__).resolve().parent))
import _lane  # noqa: E402

STAGES = [
    ("117_graduates.py", "output_117/117_summary.txt", 45),
]

if __name__ == "__main__":
    _lane.run("50", STAGES)
