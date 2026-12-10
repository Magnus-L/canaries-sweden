#!/usr/bin/env python3
"""
run_lane55a.py -- LANE 55a (EL67898R1, reserve round, 10 Dec 2026): EQUATION (1)
WITH AGES 31-49 AS THE OLDER GROUP. Submit this file to BatchClient.

  120 part P: at 22-25 and then 26-30, four Poisson fits each: the paper's panel
      (gate against Table 1), older 31-49 on E49 (gate against lane 37a), older
      31-69 on E49 (gate against lane 37a), older 50-69 on E49 (new). Both
      comparisons of Table 1 with the clustered covariance.   about 2-4 hours

Reads only September's caches (L_counts_2021-2025, 82's cascade and baseline).
No SQL. Output to output_120a. Runs beside lane 55b (two jobs).
Tested locally in revision/local/test_120_older_reference.py.
EXPORT: output_120a/120_summary.txt, older_reference.csv, vcov_s120_p_*.csv.
(120_log.txt second tier.)
"""
import os
import sys
from pathlib import Path

os.environ["CANARIES_120_OUT"] = "output_120a"
os.environ["CANARIES_120_PARTS"] = "P"
os.environ["CANARIES_RWORK_TAG"] = "_55a"
for v in ("CANARIES_82_OUT", "CANARIES_80_OUT", "CANARIES_73_OUT", "CANARIES_107_OUT"):
    os.environ[v] = "output_120a"

sys.path.insert(0, str(Path(__file__).resolve().parent))
import _lane  # noqa: E402

STAGES = [
    ("120_older_reference.py", "output_120a/120_summary.txt", 180),
]

if __name__ == "__main__":
    _lane.run("55a", STAGES)
