#!/usr/bin/env python3
"""
run_lane41b.py -- LANE 41b, SECOND ROUND (EL67898R1): THE SEX GATE AND THE
FEMALE PATH BY HALF-YEAR. Submit this file to BatchClient.

  110 parts H F, grid halfyear
       H  the sex specification at 22-25 must reproduce Table 1's female
          differential within 0.0005; also women, men and the
          differential against the months before the rate rise    ~25 min
       F  the female path 2019 to June 2025 by half-year: one fit, 36
          terms, about 58 million rows, the sex specification's own
          fixed effects, started on two threads. If it fails, the
          script falls back by itself to two separate fits, women and
          men (part S, clearly labelled, about 40 min more)    ~60-90 min

Reads only September's caches. No SQL unless L_counts_sex_2019/_2020 are
gone (then about 5 minutes of pulls, cached). Output to output_110b.
Runs beside lanes 41a and 41c.
Tested locally in revision/local/test_110_second_round.py.
EXPORT: output_110b/110_summary.txt, gate_sex.csv,
female_path_halfyear.csv, female_path_halfyear_vs2019.csv,
vcov_s110_sex_path_halfyear_22_25.csv, vcov_s110_sex_gate_22_25.csv
(and sex_separate_path.csv only if the fallback ran).
"""
import os
import sys
from pathlib import Path

os.environ["CANARIES_110_OUT"] = "output_110b"
os.environ["CANARIES_110_PARTS"] = "HF"
os.environ["CANARIES_110_GRIDS"] = "halfyear"
os.environ["CANARIES_RWORK_TAG"] = "_41b"
for v in ("CANARIES_82_OUT", "CANARIES_80_OUT", "CANARIES_73_OUT",
          "CANARIES_107_OUT"):
    os.environ[v] = "output_110b"

sys.path.insert(0, str(Path(__file__).resolve().parent))
import _lane  # noqa: E402

STAGES = [
    ("110_second_round.py", "output_110b/110_summary.txt", 120),
]

if __name__ == "__main__":
    _lane.run("41b", STAGES)
