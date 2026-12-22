#!/usr/bin/env python3
"""
run_lane62.py -- LANE 62 (EL67898R1, 22 Dec 2026): HOW LARGE AND HOW PRODUCTIVE
IS THE EMPLOYER THE YOUNG WORK FOR A YEAR LATER, WOMEN AGAINST MEN.
Submit this file to BatchClient.

  127: lane 47's frame (116_pay.py, imported) with two new employer
      properties: size (counted persons aged 22-69, September 2019-2024, six
      small server-side counts) and value added per employee (Serrano, 2019
      accounts, one query). Gates against lane 46's stocks and lane 47's
      exported contrasts. Bootstrap SEs as in lane 47.     about 30-60 minutes

Reads lane 47's caches (D_pay2_*09, D_sept*, D_epay_2019, I_industry_key) and
September's L_counts and cascade for the exposure score; a cache that is gone
is pulled again. Output to output_127. Runs beside lane 61 (two jobs).
Tested locally in revision/local/test_127_destination_employers.py.
EXPORT: output_127/127_summary.txt, dest_did.csv, dest_cells.csv,
dest_cohorts.csv, employers_2019.csv. (127_log.txt second tier.)
"""
import os
import sys
from pathlib import Path

os.environ["CANARIES_127_OUT"] = "output_127"
os.environ["CANARIES_RWORK_TAG"] = "_62"
for v in ("CANARIES_116_OUT", "CANARIES_115_OUT", "CANARIES_112_OUT", "CANARIES_110_OUT",
          "CANARIES_82_OUT", "CANARIES_80_OUT", "CANARIES_73_OUT", "CANARIES_107_OUT"):
    os.environ[v] = "output_127"

sys.path.insert(0, str(Path(__file__).resolve().parent))
import _lane  # noqa: E402

STAGES = [
    ("127_destination_employers.py", "output_127/127_summary.txt", 60),
]

if __name__ == "__main__":
    _lane.run("62", STAGES)
