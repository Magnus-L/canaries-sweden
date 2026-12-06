#!/usr/bin/env python3
"""
run_lane48.py -- LANE 48, SECOND ROUND (EL67898R1): THE SWEDISH BENCHMARK.
Submit this file to BatchClient.

  117_graduates.py (v2)  Nordström Skans and Sokolow Romin's graduate design
       rebuilt in our data (post-secondary cohorts 2017-2023; field earnings
       slopes by cohort, split by where the earnings were made; their linear
       probability model for the share of recent graduates at the most
       exposed employers), extended by sex, and the graduates inside our own
       22-25 arrivals account. New SQL: LISA Individ 2015-2023 (graduates,
       student aid), September 2019-2024 employer x education counts, monthly
       AGI January 2019 - June 2025 for the candidate graduates only.
       A failed gate writes no analytical file and returns 1.  about 90-180 min

Reads L_counts caches, I_industry_key.parquet, the education key
(utb_grupp2_sun2020_niva3_inr4_nyckel.dta), eloundou_ssyk4.dta and
daioe_quartiles.dta in input\\. Needs 112_destinations.py (and what it
imports) in the folder. Tested locally: revision/local/test_117_graduates.py.
EXPORT: output_117/117_summary.txt, grad_slopes.csv, grad_q4_lpm.csv,
        grad_q4_series.csv, grad_destinations.csv, grad_account.csv
  NOT output_117/117_log.txt, NOT output_117_internal/ (unblanked).
  (117_schema_check.txt second tier.)
"""
import os
import sys
from pathlib import Path

for v in ("CANARIES_117_OUT", "CANARIES_112_OUT", "CANARIES_110_OUT", "CANARIES_82_OUT",
          "CANARIES_80_OUT", "CANARIES_73_OUT", "CANARIES_107_OUT"):
    os.environ[v] = "output_117"
os.environ["CANARIES_RWORK_TAG"] = "_48"

sys.path.insert(0, str(Path(__file__).resolve().parent))
import _lane  # noqa: E402

STAGES = [
    ("117_graduates.py", "output_117/117_summary.txt", 180),
]

if __name__ == "__main__":
    _lane.run("48", STAGES)
