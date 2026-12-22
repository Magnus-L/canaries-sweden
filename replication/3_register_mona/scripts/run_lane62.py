#!/usr/bin/env python3
"""
run_lane62.py -- LANE 62 (EL67898R1, 22 Dec 2026): HOW LARGE AND HOW PRODUCTIVE
IS THE EMPLOYER THE YOUNG WORK FOR A YEAR LATER, WOMEN AGAINST MEN.
Submit this file to BatchClient.

  127: lane 47's frame (116_pay.py, imported) with two new employer
      properties: size (counted persons aged 22-69, September 2019-2024, six
      small server-side counts) and value added per employee (Serrano, 2019
      accounts, one query). Gates against lane 46's stocks and lane 47's
      exported contrasts. Bootstrap SEs as in lane 47.     about 30-60 minutes

Reads lane 47's caches (D_pay2_*09, D_sept*, D_epay_2019, I_industry_key) and
September's L_counts and cascade for the exposure score. Its first step
(script 128) checks that they are on the share and pulls again any that is
gone, by the query that made it; nobody has to look before uploading. If
lane 47's export output_116/pay_did.csv is gone, gate 2 says NOT RUN and
the results are still delivered. Output to output_127. Runs beside lane 61 (two jobs).
Tested locally in revision/local/test_127_destination_employers.py.
EXPORT: output_127/127_summary.txt, dest_did.csv, dest_cells.csv,
dest_cohorts.csv, employers_2019.csv. (127_log.txt second tier.)
"""
import os
import sys
from pathlib import Path

os.environ["CANARIES_127_OUT"] = "output_127"
os.environ["CANARIES_RWORK_TAG"] = "_62"
for v in ("CANARIES_116_OUT", "CANARIES_115_OUT", "CANARIES_112_OUT", "CANARIES_110_OUT",
          "CANARIES_82_OUT", "CANARIES_80_OUT", "CANARIES_73_OUT", "CANARIES_107_OUT"):
    os.environ[v] = "output_127"

# What this lane cannot run without. 128 holds the list (every script the
# lane imports and the input file). The question is put HERE, before the
# stage starts, because a stage whose imports are missing dies on its first
# lines and can report nothing. If something was not uploaded the lane says
# so in its log, in words, and stops in a second.
HERE = Path(__file__).resolve().parent
_gone = [f for f in ("128_preflight.py", "_lane.py") if not (HERE / f).exists()]
if not _gone:
    import importlib.util
    _spec = importlib.util.spec_from_file_location("pre128_runner", HERE / "128_preflight.py")
    _pre = importlib.util.module_from_spec(_spec)
    _spec.loader.exec_module(_pre)
    _gone = _pre.missing_files("62")
if _gone:
    import time
    _msg = (f"LANE 62 NOT STARTED {time.strftime('%Y-%m-%d %H:%M')}. Not on the share: " + ", ".join(_gone)
            + ". Upload from /Users/mslk/Documents/Workspace/projects/canaries-sweden/revision/upload/ "
              "to this folder (an input file to its input folder) and submit again. Nothing was pulled."
              "\nfailed: " + ", ".join(_gone) + "\n")
    with open(HERE / "run_lane62_log.txt", "a", encoding="utf-8") as _fh:   # appended, as the lane's log is
        _fh.write(_msg)
    print(_msg)
    raise SystemExit(2)

sys.path.insert(0, str(HERE))
import _lane  # noqa: E402

# A new upload of 128 makes a finished result of this lane stale, exactly as
# a new upload of the stage script does (the lane skips a finished stage).
_lane._DEP_NAMES = tuple(_lane._DEP_NAMES) + ("128_preflight.py",)

STAGES = [
    ("127_destination_employers.py", "output_127/127_summary.txt", 60),
]

if __name__ == "__main__":
    _lane.run("62", STAGES)
