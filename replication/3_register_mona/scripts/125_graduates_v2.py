#!/usr/bin/env python3
"""
125_graduates_v2.py -- lane 60: the graduate design of Nordstrom Skans and
                       Sokolow Romin in our data, on the Eloundou rating that
                       includes the occupations the first file lacked
                       (eloundou_ssyk4_v2.dta).

======================================================================
  RUNS IN MONA. Output folder output_125 (run_lane60.py sets it), and
  output_125_internal (NOT for export). SQL: none if the D_*_v2_* caches
  of lanes 48 to 50 are still in the cache folder (about 45 minutes);
  if they were retired, 117 pulls them again (90 to 180 minutes).
  Input: eloundou_ssyk4_v2.dta in the input folder.
======================================================================

WHAT IT IS. Script 117 (as lane 50 ran it) loaded as it is and pointed at
the new rating file. The same gates, the same disclosure rules, the same
exports under the same names:
  output_125/117_summary.txt, grad_slopes.csv, grad_q4_lpm.csv,
  grad_q4_series.csv, grad_destinations.csv, grad_account.csv.
Nothing in 117 or 112 is edited.

WHY IT MUST BE RERUN. In this design the Eloundou rating is the exposure
itself: a field of education is scored by the rating of its holders' 2019
occupations, and an employer is "most exposed" by the fields of its staff.
With the first file, holders working in software and ICT occupations
dropped out of their field's average, so the computing fields were scored
from their graduates in other occupations. The appendix table on recent
graduates (the share at the most exposed employers; the slope of earnings
on field exposure) rests on that score.

WHAT SHOULD NOT MOVE. The graduates inside our own arrivals account
(grad_account.csv) use the paper's DAIOE employers, not the rating, and
must come out as in lane 50.

    python 125_graduates_v2.py
"""
import importlib.util
import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
os.environ.setdefault("CANARIES_117_OUT", "output_125")
import eloundou_v2 as v2  # noqa: E402
import mona_common as mc  # noqa: E402

LANE = "LANE 60: SCRIPT 125 = SCRIPT 117 UNCHANGED, ON THE ELOUNDOU RATING WITH THE 2018 SOC STEP"


def _load(fname: str, name: str):
    spec = importlib.util.spec_from_file_location(name, HERE / fname)
    m = importlib.util.module_from_spec(spec)
    sys.modules[name] = m
    spec.loader.exec_module(m)
    return m


s117 = _load("117_graduates.py", "s117")
s117.ELOUNDOU_FILE = v2.FILE                     # 117 reads this name when it runs
_load_eloundou_117 = s117.load_eloundou
_summary_117 = s117.write_summary


def load_eloundou():
    """117's own loader, then the check that it read the new file."""
    d = _load_eloundou_117()
    v2.check_frame(d)
    return d


def write_summary() -> None:
    _summary_117()
    v2.prepend_banner(s117.OUT / f"117_summary{s117.TAG}.txt", LANE)


s117.load_eloundou = load_eloundou
s117.write_summary = write_summary


def main() -> int:
    try:
        v2.check_file(mc.SHARE)
    except BaseException as ex:
        return v2.refuse(s117.OUT, f"117_summary{s117.TAG}.txt", LANE, ex)
    return s117.main()


if __name__ == "__main__":
    raise SystemExit(main())
