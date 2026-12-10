#!/usr/bin/env python3
"""
run_lane56.py -- LANE 56 (EL67898R1, reserve round, 10 Dec 2026): THE ELOUNDOU
CLASSIFICATION ON THE LONG COMPARISON. Submit this file to BatchClient.

  121 = script 103 (lane 38d) rerun unchanged, with the tightening term and
      beta_L (later against the months before the rate rise) recorded beside
      tau for every fit: ten fits, the same gates as lane 38d.   about 3-5 hours

Reads only September's caches (L_counts, L_counts_sex, 82's cascade and baseline,
80's industry key) and eloundou_ssyk4.dta at the project root. No SQL.
Output to output_121. Runs beside lanes 55a and 55b (three jobs in all).
Tested locally in revision/local/test_121_eloundou_long.py.
EXPORT: output_121/103_summary.txt, eloundou_classification.csv,
classification_agreement.csv. (Logs and vcov files second tier.)
"""
import os
import sys
from pathlib import Path

os.environ["CANARIES_103_OUT"] = "output_121"
os.environ["CANARIES_RWORK_TAG"] = "_56"
for v in ("CANARIES_82_OUT", "CANARIES_80_OUT", "CANARIES_73_OUT", "CANARIES_107_OUT"):
    os.environ[v] = "output_121"

sys.path.insert(0, str(Path(__file__).resolve().parent))
import _lane  # noqa: E402

STAGES = [
    ("121_eloundou_long.py", "output_121/103_summary.txt", 240),
]

if __name__ == "__main__":
    _lane.run("56", STAGES)
