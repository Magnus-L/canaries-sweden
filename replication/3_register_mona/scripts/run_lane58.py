#!/usr/bin/env python3
"""
run_lane58.py -- LANE 58 (EL67898R1, 21 Dec 2026): TABLE 1'S DESIGN ON THE
ELOUNDOU CLASSIFICATION, WITH THE RATING THAT INCLUDES THE IT OCCUPATIONS.
Submit this file to BatchClient.

  123 = scripts 103 and 121 unchanged, reading eloundou_ssyk4_v2.dta (425
      occupations) in place of eloundou_ssyk4.dta (394): ten fits, the same
      gates as lanes 38d and 56.                              about 2-5 hours

Reads only September's caches (L_counts, L_counts_sex, 82's cascade and
baseline, 80's industry key) and eloundou_ssyk4_v2.dta in the input folder.
No SQL. Output to output_123. Tested locally: revision/local/test_123_125_eloundou_v2.py.
EXPORT: output_123/103_summary.txt, eloundou_classification.csv,
classification_agreement.csv. (Logs and vcov files second tier.)
"""
import os
import sys
from pathlib import Path

os.environ["CANARIES_103_OUT"] = "output_123"
os.environ["CANARIES_RWORK_TAG"] = "_58"
for v in ("CANARIES_82_OUT", "CANARIES_80_OUT", "CANARIES_73_OUT", "CANARIES_107_OUT"):
    os.environ[v] = "output_123"

sys.path.insert(0, str(Path(__file__).resolve().parent))
import _lane  # noqa: E402

STAGES = [
    ("123_eloundou_v2.py", "output_123/103_summary.txt", 240),
]

if __name__ == "__main__":
    _lane.run("58", STAGES)
