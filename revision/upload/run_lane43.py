#!/usr/bin/env python3
"""
run_lane43.py -- LANE 43, SECOND ROUND (EL67898R1): WHERE DO YOUNG WORKERS AT
EXPOSED EMPLOYERS GO, AND DO YOUNG WOMEN GO SOMEWHERE DIFFERENT?
Submit this file to BatchClient.

  112  a schema check first (stops in a minute if a column is missing);
       persons aged 22-25 at the headline panel's employers in September
       2019-2024, where they are the March after (same employer, another
       employer by exposure, no payroll record, student aid from LISA),
       by sex and exposure; one triple difference per destination.
                                                  about 30-60 min, SQL, no R

Reads September's caches (L_counts, L_counts_sex, 82's cascade and
baseline); pulls AGI September tables and LISA Individ (StudMed), cached
as D_*.parquet. Output to output_112. One job; runs beside anything else.
Tested locally in revision/local/test_112_destinations.py.
EXPORT: output_112/112_summary.txt, destinations_shares.csv,
destinations_did.csv. (112_log.txt, 112_schema_check.txt second tier.)
"""
import os
import sys
from pathlib import Path

os.environ["CANARIES_112_OUT"] = "output_112"
os.environ["CANARIES_110_OUT"] = "output_112"
os.environ["CANARIES_RWORK_TAG"] = "_43"
for v in ("CANARIES_82_OUT", "CANARIES_80_OUT", "CANARIES_73_OUT",
          "CANARIES_107_OUT"):
    os.environ[v] = "output_112"

sys.path.insert(0, str(Path(__file__).resolve().parent))
import _lane  # noqa: E402

STAGES = [
    ("112_destinations.py", "output_112/112_summary.txt", 60),
]

if __name__ == "__main__":
    _lane.run("43", STAGES)
