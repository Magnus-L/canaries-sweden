#!/usr/bin/env python3
"""
run_lane61.py -- LANE 61 (EL67898R1, reader pass of 21 Dec 2026): TABLE 1 WHEN A
PERSON-MONTH MUST CARRY CASH PAY, AND TABLE 1 BY EMPLOYER SIZE.
Submit this file to BatchClient.

  126 part 0: one SQL pass per year 2021 to June 2025 over the monthly
      declaration tables (counts by employer, month, age band and sex, with
      the number of persons with cash pay and the number without cash pay who
      carry an occupational-pension amount). Cached per year. Two count gates
      against September's L_counts and L_counts_sex.          about 60-90 min
  126 parts P, S: the gate against Table 1, then the same design on paid
      person-months, pooled and by sex at 22-25; head counts by quarter with
      and without the cash-pay rule.                           about 2-3 hours
  126 part C: the 22-25 fits again on the panel ending December 2024 (no
      preliminary month), all records and paid, pooled and by sex.
                                                               about 2 hours
  126 part A: Table 1 at employers under 100 and of 100 or more counted
      persons in 2019, pooled and by sex.                      about 2 hours
  126 part B: the gate and the paid fit at 26-30.              about 1 hour

Output to output_126. Runs beside lane 62 (two jobs).
Tested locally in revision/local/test_126_cash_pay_and_size.py.
EXPORT: output_126/126_summary.txt, cash_pay_and_size.csv,
levels_pay_quarterly.csv, levels_pay_period.csv, size_classes.csv.
(vcov_s126_*.csv and 126_log.txt second tier.)
"""
import os
import sys
from pathlib import Path

os.environ["CANARIES_126_OUT"] = "output_126"
os.environ["CANARIES_126_PARTS"] = "PSCAB"
os.environ["CANARIES_RWORK_TAG"] = "_61"
for v in ("CANARIES_82_OUT", "CANARIES_80_OUT", "CANARIES_73_OUT", "CANARIES_107_OUT"):
    os.environ[v] = "output_126"

sys.path.insert(0, str(Path(__file__).resolve().parent))
import _lane  # noqa: E402

STAGES = [
    ("126_cash_pay_and_size.py", "output_126/126_summary.txt", 560),
]

if __name__ == "__main__":
    _lane.run("61", STAGES)
