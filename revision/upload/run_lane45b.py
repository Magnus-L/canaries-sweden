#!/usr/bin/env python3
"""
run_lane45b.py -- LANE 45b, SECOND ROUND (EL67898R1): THE TWO MARGINS OVER THE HEADLINE WINDOW (base September 2022 instead of 2020-21; CANARIES_114_PRE=2022). Otherwise as lane 45: THE TWO MARGINS MADE
SOLID. Submit this file to BatchClient.

  114  rebuilds lane 43's leaving panel and lane 44's arrival panel from
       their caches (no new SQL), checks that every lane 43/44 coefficient
       reproduces, and refits them with errors clustered by employer AND
       by three-digit industry (script 80's key, unresolved employers in
       one residual group); adds leaving and arrivals at exposed against
       other employers for women, men and both.           about 10 min

Reads September's caches (L_counts, L_counts_sex, 82's cascade and
baseline), lanes 43/44's D_*.parquet and I_industry_key.parquet.
Needs 112_destinations.py and 113_arrivals.py in the same folder.
Output to output_114b. Tested locally in revision/local/test_114_margins.py.
EXPORT: output_114b/114_summary.txt, margins.csv. (114_log.txt second tier.)
"""
import os
import sys
from pathlib import Path

for v in ("CANARIES_114_OUT", "CANARIES_113_OUT", "CANARIES_112_OUT", "CANARIES_110_OUT",
          "CANARIES_82_OUT", "CANARIES_80_OUT", "CANARIES_73_OUT", "CANARIES_107_OUT"):
    os.environ[v] = "output_114b"
os.environ["CANARIES_RWORK_TAG"] = "_45b"
os.environ["CANARIES_114_PRE"] = "2022"   # the headline window: September 2022 as the base

sys.path.insert(0, str(Path(__file__).resolve().parent))
import _lane  # noqa: E402

STAGES = [
    ("114_margins.py", "output_114b/114_summary.txt", 30),
]

if __name__ == "__main__":
    _lane.run("45b", STAGES)
