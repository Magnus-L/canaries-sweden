#!/usr/bin/env python3
"""
run_lane61.py -- LANE 61 (EL67898R1, reader pass of 21 Dec 2026): TABLE 1 WHEN A
PERSON-MONTH MUST CARRY CASH PAY, AND TABLE 1 BY EMPLOYER SIZE.
Submit this file to BatchClient.

  126 preflight (script 128): checks that the scripts, the input file and
      September's cache files are on the share. A cache file that is gone is
      pulled again by the query that made it (ten to twenty minutes a file);
      a script that is gone stops the lane at once with the list. Nobody has
      to look into the folders before uploading.              seconds
  126 part 0: one SQL pass per year 2021 to June 2025 over the monthly
      declaration tables (counts by employer, month, age band and sex, with
      the number of persons with cash pay and the number without cash pay who
      carry an occupational-pension amount). Cached per year. Two count gates
      against September's L_counts and L_counts_sex.          about 60-90 min
  126 parts P, S: the gate against Table 1, then the same design on paid
      person-months, pooled and by sex at 22-25; head counts by quarter with
      and without the cash-pay rule.                           about 2-3 hours
  126 part C: the 22-25 fits again on the panel ending December 2024 (no
      preliminary month), all records and paid, pooled and by sex.
                                                               about 2 hours
  126 part A: Table 1 at employers under 100 and of 100 or more counted
      persons in 2019, pooled and by sex.                      about 2 hours
  126 part B: the gate and the paid fit at 26-30.              about 1 hour

Output to output_126. Runs beside lane 62 (two jobs).
Tested locally in revision/local/test_126_cash_pay_and_size.py.
EXPORT: output_126/126_summary.txt, cash_pay_and_size.csv,
levels_pay_quarterly.csv, levels_pay_period.csv, size_classes.csv.
(vcov_s126_*.csv and 126_log.txt second tier.)
"""
import os
import sys
from pathlib import Path

os.environ["CANARIES_126_OUT"] = "output_126"
os.environ["CANARIES_126_PARTS"] = "PSCAB"
os.environ["CANARIES_RWORK_TAG"] = "_61"
for v in ("CANARIES_82_OUT", "CANARIES_80_OUT", "CANARIES_73_OUT", "CANARIES_107_OUT"):
    os.environ[v] = "output_126"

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
    _gone = _pre.missing_files("61")
if _gone:
    import time
    _msg = (f"LANE 61 NOT STARTED {time.strftime('%Y-%m-%d %H:%M')}. Not on the share: " + ", ".join(_gone)
            + ". Upload from /Users/mslk/Documents/Workspace/projects/canaries-sweden/revision/upload/ "
              "to this folder (an input file to its input folder) and submit again. Nothing was pulled."
              "\nfailed: " + ", ".join(_gone) + "\n")
    with open(HERE / "run_lane61_log.txt", "a", encoding="utf-8") as _fh:   # appended, as the lane's log is
        _fh.write(_msg)
    print(_msg)
    raise SystemExit(2)

sys.path.insert(0, str(HERE))
import _lane  # noqa: E402

# A new upload of 128 makes a finished result of this lane stale, exactly as
# a new upload of the stage script does (the lane skips a finished stage).
_lane._DEP_NAMES = tuple(_lane._DEP_NAMES) + ("128_preflight.py",)

STAGES = [
    ("126_cash_pay_and_size.py", "output_126/126_summary.txt", 560),
]

if __name__ == "__main__":
    _lane.run("61", STAGES)
