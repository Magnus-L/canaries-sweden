#!/usr/bin/env python3
"""
run_lane52.py -- LANE 52 (EL67898R1, reserve round): THE SEX SPECIFICATION AT AGES 26-30.
Submit this file to BatchClient.

  110 part H with CANARIES_110_BAND=26-30: Equation (2) of script 110 (the paper's Equation (1)) with the sexes, exactly lane 41b's
      specification, on the 26-30 band. Women, men and their difference, on both comparisons of
      Table 1 (later against interim, later against the months before the rate rise).
      Table 1 has no sex row at 26-30, so there is no gate: the summary says so.   ~30-60 min

Reads only September's caches (L_counts_sex). No SQL unless they are gone. Output to output_110s2630.
Tested locally in revision/local/test_110_second_round.py.
EXPORT: output_110s2630/110_summary.txt, gate_sex.csv. (Logs and vcov files second tier.)
"""
import os
import sys
from pathlib import Path

os.environ["CANARIES_110_OUT"] = "output_110s2630"
os.environ["CANARIES_110_PARTS"] = "H"
os.environ["CANARIES_110_BAND"] = "26-30"
os.environ["CANARIES_RWORK_TAG"] = "_52"
for v in ("CANARIES_82_OUT", "CANARIES_80_OUT", "CANARIES_73_OUT", "CANARIES_107_OUT"):
    os.environ[v] = "output_110s2630"

sys.path.insert(0, str(Path(__file__).resolve().parent))
import _lane  # noqa: E402

STAGES = [
    ("110_second_round.py", "output_110s2630/110_summary.txt", 60),
]

if __name__ == "__main__":
    _lane.run("52", STAGES)
