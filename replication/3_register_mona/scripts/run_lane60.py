#!/usr/bin/env python3
"""
run_lane60.py -- LANE 60 (EL67898R1, 21 Dec 2026): THE GRADUATE DESIGN, WITH THE
RATING THAT INCLUDES THE IT OCCUPATIONS. Submit this file to BatchClient.

  125 = script 117 unchanged (as lane 50 ran it), reading
      eloundou_ssyk4_v2.dta (425 occupations) in place of eloundou_ssyk4.dta
      (394).   about 45 min if the D_*_v2_* caches of lanes 48-50 are still
      in the cache folder; 90-180 min if they were retired (it pulls them).

Reads L_counts caches, I_industry_key.parquet, the education key,
daioe_quartiles.dta and eloundou_ssyk4_v2.dta in the input folder. Needs
117_graduates.py and 112_destinations.py (and what they import) in the
folder, as lanes 48 to 50. Output to output_125.
Tested locally: revision/local/test_123_125_eloundou_v2.py.
EXPORT: output_125/117_summary.txt, grad_slopes.csv, grad_q4_lpm.csv, grad_account.csv
  (grad_q4_series.csv and grad_destinations.csv second tier)
  NOT output_125/117_log.txt, NOT output_125_internal/ (unblanked).
"""
import os
import sys
from pathlib import Path

for v in ("CANARIES_117_OUT", "CANARIES_112_OUT", "CANARIES_110_OUT", "CANARIES_82_OUT",
          "CANARIES_80_OUT", "CANARIES_73_OUT", "CANARIES_107_OUT"):
    os.environ[v] = "output_125"
os.environ["CANARIES_RWORK_TAG"] = "_60"

sys.path.insert(0, str(Path(__file__).resolve().parent))
import _lane  # noqa: E402

STAGES = [
    ("125_graduates_v2.py", "output_125/117_summary.txt", 60),
]

if __name__ == "__main__":
    _lane.run("60", STAGES)
