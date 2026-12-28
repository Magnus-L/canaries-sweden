#!/usr/bin/env python3
"""
run_lane59.py -- LANE 59 (EL67898R1, 21 Dec 2026): WHICH RANKING PICKS OUT THE
EMPLOYERS THAT REPORT AI USE, WITH THE RATING THAT INCLUDES THE IT OCCUPATIONS.
Submit this file to BatchClient.

  124 = script 108 unchanged, reading eloundou_ssyk4_v2.dta (425 occupations)
      in place of eloundou_ssyk4.dta (394). No R. SQL on the survey tables,
      as lane 39d.                                            about 20-40 min

Reads 82's score caches, L_baseline_2019 and eloundou_ssyk4_v2.dta in the
input folder. Output to output_124. Runs beside lanes 58 and 60 (three jobs).
Tested locally: revision/local/test_123_125_eloundou_v2.py.
EXPORT: output_124/108_summary.txt, adoption_by_index.csv, adoption_counts.csv.
"""
import os
import sys
from pathlib import Path

for v in ("CANARIES_108_OUT", "CANARIES_103_OUT", "CANARIES_82_OUT", "CANARIES_80_OUT",
          "CANARIES_73_OUT"):
    os.environ[v] = "output_124"
os.environ["CANARIES_RWORK_TAG"] = "_59"

sys.path.insert(0, str(Path(__file__).resolve().parent))
import _lane  # noqa: E402

STAGES = [
    ("124_adoption_v2.py", "output_124/108_summary.txt", 40),
]

if __name__ == "__main__":
    _lane.run("59", STAGES)
