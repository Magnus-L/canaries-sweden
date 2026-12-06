#!/usr/bin/env python3
"""
run_lane47.py -- LANE 47, SECOND ROUND (EL67898R1): PAY AND OCCUPATIONS, AND
THE ACCOUNT TO MAY 2025. Submit this file to BatchClient.

  116_pay.py (v2, after the ChatGPT review)  pay, employment, employer pay
       level and occupations of the young (21-24 feeder, 22-25, 26-30) a year
       and two years on (September) and 20 and 32 months on (May, to May
       2025), by sex and origin (top, rest, outside), after against before;
       careers inside (pay growth of stayers and movers). New SQL: AGI
       September 2019-2024 and May 2021-2025 for birth years 1989-2002;
       September 2019 employer pay level (aggregated in SQL); LISA Individ
       2019-2023 occupation codes. A failed gate writes no analytical file
       and returns 1.                                      about 40-80 min
  115_stock_account_may.py      lane 46's account, September t -> May t+1,
       t = 2019-2024, ages 22-25 (adds 2024/25). New SQL: AGI May 2020-2025,
       March 2025.                                         about 10-20 min
  115_stock_account_2630_may.py the same for ages 26-30.  about 10-20 min

Reads lane 46's caches (D_sept_*, D_sept_2630_*, D_mar_*), September's
L_counts caches and I_industry_key.parquet. Needs 112_destinations.py and
115_stock_account.py in the same folder (115 as uploaded for this lane).
Tested locally: revision/local/test_116_pay.py, test_115_stock_account.py.
EXPORT, every file name distinct:
  output_116/116_summary.txt, pay_cells.csv, pay_did.csv, pay_cohorts.csv,
             pay_stake.csv, pay_links.csv, occ_coverage.csv
  (NOT output_116/internal_DO_NOT_EXPORT/: read it on the server only)
  output_115_may/115_summary_may.txt, account_may.csv, gap_may.csv,
                 115_summary_2630_may.txt, account_2630_may.csv, gap_2630_may.csv
(116_log.txt, 115_log_may.txt, 115_log_2630_may.txt, *_schema_check*.txt second tier.)
"""
import os
import sys
from pathlib import Path

for v in ("CANARIES_116_OUT", "CANARIES_115_OUT", "CANARIES_112_OUT", "CANARIES_110_OUT",
          "CANARIES_82_OUT", "CANARIES_80_OUT", "CANARIES_73_OUT", "CANARIES_107_OUT"):
    os.environ[v] = "output_116"
os.environ["CANARIES_RWORK_TAG"] = "_47"

sys.path.insert(0, str(Path(__file__).resolve().parent))
import _lane  # noqa: E402

STAGES = [
    ("116_pay.py", "output_116/116_summary.txt", 80),
    ("115_stock_account_may.py", "output_115_may/115_summary_may.txt", 30),
    ("115_stock_account_2630_may.py", "output_115_may/115_summary_2630_may.txt", 30),
]

if __name__ == "__main__":
    _lane.run("47", STAGES)
