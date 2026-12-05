#!/usr/bin/env python3
"""
run_lane42.py -- LANE 42, SECOND ROUND (EL67898R1): WHAT LIES BEHIND THE
2023Q1 STEP IN OLDER EMPLOYMENT AT THE MOST EXPOSED EMPLOYERS.
Submit this file to BatchClient.

  111  head counts by single year of age 45-72, 2021-2024, at the headline
       panel's employers (top quartile, rest) and nationally; a gate against
       September's '50+' band; who carries the step (largest employers,
       merger-like employers) by age group.        about 30-60 min, SQL, no R

Reads September's caches (L_counts_2019-2025, 82's cascade and baseline);
pulls AGI x Individ once per year and caches O_counts_age_<year>.parquet.
Output to output_111. One job; runs beside anything else.
Tested locally in revision/local/test_111_older_step.py.
EXPORT: output_111/111_summary.txt, older_age_quarterly.csv,
older_step_concentration.csv. (111_log.txt second tier.)
"""
import os
import sys
from pathlib import Path

os.environ["CANARIES_111_OUT"] = "output_111"
os.environ["CANARIES_110_OUT"] = "output_111"
os.environ["CANARIES_RWORK_TAG"] = "_42"
for v in ("CANARIES_82_OUT", "CANARIES_80_OUT", "CANARIES_73_OUT",
          "CANARIES_107_OUT"):
    os.environ[v] = "output_111"

sys.path.insert(0, str(Path(__file__).resolve().parent))
import _lane  # noqa: E402

STAGES = [
    ("111_older_step.py", "output_111/111_summary.txt", 60),
]

if __name__ == "__main__":
    _lane.run("42", STAGES)
