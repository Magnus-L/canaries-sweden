#!/usr/bin/env python3
"""
run_lane41c.py -- LANE 41c, SECOND ROUND (EL67898R1): THE FEMALE PATH BY
QUARTER. Submit this file to BatchClient. THIS LANE MAY FAIL, AND THAT IS
ACCEPTABLE: lanes 41a and 41b do not depend on it.

  110 part F, grid quarter
       F  the female path 2019Q1 to 2025Q2 by quarter: one fit, 75 terms,
          about 58 million rows. What Reviewer 1 asks for, and the
          largest fit this project has attempted: by arithmetic it needs
          about 100 GB in R, which is the job ceiling. It starts on two
          threads and retries on one. If it dies, the half-year path of
          lane 41b and September's quarterly path to 2022Q4 stand.
                                                             1.5-4 hours

No gate in this lane (lane 41b carries it, on the same caches). No
fallback either. Reads only September's caches. Output to output_110c.
EXPORT, only if the fit returned: output_110c/110_summary.txt,
female_path_full.csv, female_path_full_vs2019.csv,
vcov_s110_sex_path_quarter_22_25.csv.
"""
import os
import sys
from pathlib import Path

os.environ["CANARIES_110_OUT"] = "output_110c"
os.environ["CANARIES_110_PARTS"] = "F"
os.environ["CANARIES_110_GRIDS"] = "quarter"
os.environ["CANARIES_RWORK_TAG"] = "_41c"
for v in ("CANARIES_82_OUT", "CANARIES_80_OUT", "CANARIES_73_OUT",
          "CANARIES_107_OUT"):
    os.environ[v] = "output_110c"

sys.path.insert(0, str(Path(__file__).resolve().parent))
import _lane  # noqa: E402

STAGES = [
    ("110_second_round.py", "output_110c/110_summary.txt", 240),
]

if __name__ == "__main__":
    _lane.run("41c", STAGES)
