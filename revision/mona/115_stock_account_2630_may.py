#!/usr/bin/env python3
"""115_stock_account_2630_may.py -- lane 47: script 115 for ages 26-30, September t -> May t+1 (t = 2019-2024).

Sets the band, the end month (05) and the output folder, then runs
115_stock_account.py unchanged. New caches: D_may_2630_2020-2025 and
D_mar_2630_2024 (the others are lane 46's). Output to output_115_may, files
with the suffix _2630_may. (The lane's staleness check watches THIS file: if
115_stock_account.py is re-uploaded, re-upload this file too.)
"""
import os
import runpy
from pathlib import Path

os.environ["CANARIES_115_BAND"] = "26-30"
os.environ["CANARIES_115_END"] = "05"
for v in ("CANARIES_115_OUT", "CANARIES_112_OUT", "CANARIES_110_OUT", "CANARIES_82_OUT",
          "CANARIES_80_OUT", "CANARIES_73_OUT", "CANARIES_107_OUT"):
    os.environ[v] = "output_115_may"
runpy.run_path(str(Path(__file__).resolve().parent / "115_stock_account.py"), run_name="__main__")
