#!/usr/bin/env python3
"""
run_lane44.py -- LANE 44, SECOND ROUND (EL67898R1): DID FEWER YOUNG WOMEN
ARRIVE AT EXPOSED EMPLOYERS, AND WHAT JOBS DO THEY HOLD THERE?
Submit this file to BatchClient.

  113  a schema check first (stops in a minute if a column is missing);
       112's September stock of persons aged 22-25 at the headline
       employers, 2019-2024 (cached by lane 43), against their March
       records half a year earlier: who arrived, from another employer or
       from no record; by sex, exposure and education (post-secondary or
       not); one triple difference per outcome; the 2022 stock's
       occupations (Individ_2022).               about 5-20 min, SQL, no R

Reads September's caches (L_counts, L_counts_sex, 82's cascade and
baseline) and lane 43's D_base_*.parquet; pulls AGI March tables and LISA
Individ (occupation 2022, education level), cached as D_*.parquet.
Output to output_113. Needs 112_destinations.py in the same folder.
Tested locally in revision/local/test_113_arrivals.py.
EXPORT: output_113/113_summary.txt, arrivals_counts.csv, arrivals_did.csv,
occ_shares.csv. (113_log.txt, 113_schema_check.txt second tier.)
"""
import os
import sys
from pathlib import Path

os.environ["CANARIES_113_OUT"] = "output_113"
os.environ["CANARIES_112_OUT"] = "output_113"
os.environ["CANARIES_110_OUT"] = "output_113"
os.environ["CANARIES_RWORK_TAG"] = "_44"
for v in ("CANARIES_82_OUT", "CANARIES_80_OUT", "CANARIES_73_OUT",
          "CANARIES_107_OUT"):
    os.environ[v] = "output_113"

sys.path.insert(0, str(Path(__file__).resolve().parent))
import _lane  # noqa: E402

STAGES = [
    ("113_arrivals.py", "output_113/113_summary.txt", 30),
]

if __name__ == "__main__":
    _lane.run("44", STAGES)
