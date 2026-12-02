#!/usr/bin/env python3
"""
run_lane41a.py -- LANE 41a, SECOND ROUND (EL67898R1): LEVELS, THE POOLED
GATE, THE YOUNG-INCLUSIVE EXPOSURE SCORE AND MONETARY SENSITIVITY.
Submit this file to BatchClient.

  110 parts L G Y M X
       L  quarterly head counts 2019Q1-2025Q2 on the headline panel's
          employers by age band, exposure group and sex (no fit)   ~5 min
       G  Equation (2) at 22-25 must reproduce Table 1 within 0.0005;
          also the later period against the months before the rate
          rise                                                    ~15 min
       Y  the employer score rebuilt from all 2019 workers aged 22-69,
          same employers and floor; two fits (22-25, 26-30)       ~30 min
       M  monetary-policy sensitivity (Zens et al. 2020) beside AI
          exposure in Equation (2): continuous in period steps, with
          a free monthly path, jointly with industry-by-age-by-month
          effects, top quartile, and at 26-30: six fits       ~90-120 min
       X  the sex specification with the same monetary terms       ~30 min
   (L also writes entrants_yearly.csv: the young at employers that
    first appear after 2019; no fit)

Reads only September's caches (L_counts_2019-2025, L_counts_sex_2019-2025,
82's cascade and baseline) and input\zens_ssyk3.dta (uploaded for this
run; without it parts M and X fail and everything else still runs).
No SQL unless L_counts_sex_2019/_2020 are gone.
Output to output_110a. Uses R (ten fits). Runs beside lanes 41b and 41c.
Tested locally in revision/local/test_110_second_round.py.
EXPORT: output_110a/110_summary.txt, levels_quarterly.csv,
levels_periods.csv, gate_pooled.csv, young_exposure.csv,
young_coverage.csv, young_transition.csv, entrants_yearly.csv,
monetary.csv, monetary_sex.csv, monetary_crosstab.csv,
110_cache_inventory.txt. (vcov_s110_*.csv also land there; second tier.)
"""
import os
import sys
from pathlib import Path

os.environ["CANARIES_110_OUT"] = "output_110a"
os.environ["CANARIES_110_PARTS"] = "LGYMX"
os.environ["CANARIES_RWORK_TAG"] = "_41a"      # three lanes run one script: separate R work folders
for v in ("CANARIES_82_OUT", "CANARIES_80_OUT", "CANARIES_73_OUT",
          "CANARIES_107_OUT"):
    os.environ[v] = "output_110a"

sys.path.insert(0, str(Path(__file__).resolve().parent))
import _lane  # noqa: E402

STAGES = [
    ("110_second_round.py", "output_110a/110_summary.txt", 210),
]

if __name__ == "__main__":
    _lane.run("41a", STAGES)
