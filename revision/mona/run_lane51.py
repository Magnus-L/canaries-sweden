#!/usr/bin/env python3
"""
run_lane51.py -- LANE 51 (EL67898R1): THE OFFICE CHANNEL, A TEST FIXED BEFORE THE RUN.
Submit this file to BatchClient. Can run at the same time as lane 50 (no shared outputs;
both only read the shared caches).

  119  rebuilds lane 44/45b's arrival panel from the caches (no new SQL), checks that
       lane 45b's top x post (-0.028170) reproduces, then asks whether the fall in young
       arrivals at exposed employers is larger where clerical work (SSYK major group 4) is
       a large part of the employer's 2019 job mix (script 82's cascade, incumbents 31-69).
       Placebos: science/engineering/ICT professionals (SSYK 21, 25) and a fake launch in
       September 2021. Read rule and verdict in the summary.          about 15-30 min

Reads L_counts, L_counts_sex, 82's cascade and baseline, D_base/D_prior/D_edu (lanes 43-45),
I_industry_key.parquet. Needs 112_destinations.py, 113_arrivals.py and 114_margins.py in the
same folder. Output to output_119. Tested locally in revision/local/test_119_office_channel.py.
EXPORT: output_119/119_summary.txt, office_channel.csv, office_cells.csv. (119_log.txt second tier.)
"""
import os
import sys
from pathlib import Path

for v in ("CANARIES_119_OUT", "CANARIES_114_OUT", "CANARIES_113_OUT", "CANARIES_112_OUT",
          "CANARIES_110_OUT", "CANARIES_82_OUT", "CANARIES_80_OUT", "CANARIES_73_OUT",
          "CANARIES_107_OUT"):
    os.environ[v] = "output_119"
os.environ["CANARIES_RWORK_TAG"] = "_51"

sys.path.insert(0, str(Path(__file__).resolve().parent))
import _lane  # noqa: E402

STAGES = [
    ("119_office_channel.py", "output_119/119_summary.txt", 30),
]

if __name__ == "__main__":
    _lane.run("51", STAGES)
