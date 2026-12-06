#!/usr/bin/env python3
"""
run_lane46.py -- LANE 46, SECOND ROUND (EL67898R1): THE FULL ACCOUNT OF
YOUNG EMPLOYMENT AT THE HEADLINE EMPLOYERS. Submit this file to BatchClient.

  115  a schema check first (stops in a minute if a table is missing);
       September AGI 2019-2024 for persons aged 21-25 (with birth year)
       and March AGI 2020-2024 for the same cohorts (NEW SQL, cached as
       D_sept_*/D_mar_*); every person aged 22-25 whose main job is at a
       headline employer classified into exactly one way of leaving or
       joining the stock, September to September; three gates (pairs vs
       L_counts_sex, stocks vs lane 44, the identity in every cell); the
       gap between the sexes by channel, after vs before September 2022,
       bootstrap SEs by employer and by industry.     about 20-40 min
  115_stock_account_2630.py  the same account for ages 26-30 (pulls ages
       25-30; caches D_sept_2630_*/D_mar_2630_*; gate 2 not applicable).
                                                       about 20-40 min

Reads September's caches (L_counts, L_counts_sex, 82's cascade and
baseline) and I_industry_key.parquet. Needs 112_destinations.py in the
same folder. Output to output_115 and output_115_2630. Tested locally in
revision/local/test_115_stock_account.py.
EXPORT: output_115/115_summary.txt, account.csv, gap.csv, and from output_115_2630/
115_summary_2630.txt, account_2630.csv, gap_2630.csv (distinct names).
(115_log.txt, 115_schema_check.txt second tier.)
"""
import os
import sys
from pathlib import Path

for v in ("CANARIES_115_OUT", "CANARIES_112_OUT", "CANARIES_110_OUT", "CANARIES_82_OUT",
          "CANARIES_80_OUT", "CANARIES_73_OUT", "CANARIES_107_OUT"):
    os.environ[v] = "output_115"
os.environ["CANARIES_RWORK_TAG"] = "_46"

sys.path.insert(0, str(Path(__file__).resolve().parent))
import _lane  # noqa: E402

STAGES = [
    ("115_stock_account.py", "output_115/115_summary.txt", 40),
    ("115_stock_account_2630.py", "output_115_2630/115_summary_2630.txt", 40),
]

if __name__ == "__main__":
    _lane.run("46", STAGES)
