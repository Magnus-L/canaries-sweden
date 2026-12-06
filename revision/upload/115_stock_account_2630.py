#!/usr/bin/env python3
"""115_stock_account_2630.py -- lane 46, stage 2: script 115 for ages 26-30.

Sets the band and the output folder, then runs 115_stock_account.py unchanged.
Its caches are D_sept_2630_* and D_mar_2630_*; output to output_115_2630.
(The lane's staleness check watches THIS file: if 115_stock_account.py is
re-uploaded, re-upload this file too so the stage is not skipped.)
"""
import os
import runpy
from pathlib import Path

os.environ["CANARIES_115_BAND"] = "26-30"
for v in ("CANARIES_115_OUT", "CANARIES_112_OUT", "CANARIES_110_OUT", "CANARIES_82_OUT",
          "CANARIES_80_OUT", "CANARIES_73_OUT", "CANARIES_107_OUT"):
    os.environ[v] = "output_115_2630"
runpy.run_path(str(Path(__file__).resolve().parent / "115_stock_account.py"), run_name="__main__")
