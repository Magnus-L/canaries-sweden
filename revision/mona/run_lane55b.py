#!/usr/bin/env python3
"""
run_lane53b.py -- LANE 53b (EL67898R1, reserve round, 10 Dec 2026): EQUATION (2)
WITH AGES 31-49 AS THE OLDER GROUP. Submit this file to BatchClient.

  120 part S: at 22-25, four Poisson fits on the sex panel: older 31-69 (gate
      against Table 1's female differential), older 31-49, older 31-69 on the
      31-49 employers, older 50-69 on them (new). Women, men and women minus men
      on both comparisons with the clustered covariance.   about 2-4 hours

Reads only September's caches (L_counts_sex_2021-2025, 82's cascade and baseline).
No SQL unless a sex cache is gone (then 67's query, cached). Output to output_120b. Runs beside lane 53a (two jobs).
Tested locally in revision/local/test_120_older_reference.py.
EXPORT: output_120b/120_summary.txt, older_reference_sex.csv, vcov_s120_s_*.csv.
(120_log.txt second tier.)
"""
import os
import sys
from pathlib import Path

os.environ["CANARIES_120_OUT"] = "output_120b"
os.environ["CANARIES_120_PARTS"] = "S"
os.environ["CANARIES_RWORK_TAG"] = "_53b"
for v in ("CANARIES_82_OUT", "CANARIES_80_OUT", "CANARIES_73_OUT", "CANARIES_107_OUT"):
    os.environ[v] = "output_120b"

sys.path.insert(0, str(Path(__file__).resolve().parent))
import _lane  # noqa: E402

STAGES = [
    ("120_older_reference.py", "output_120b/120_summary.txt", 180),
]

if __name__ == "__main__":
    _lane.run("53b", STAGES)
