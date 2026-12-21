#!/usr/bin/env python3
"""
124_adoption_v2.py -- lane 59: which exposure ranking picks out the employers
                      that report AI use, DAIOE or the Eloundou rating, on the
                      rating that includes the occupations the first file
                      lacked (eloundou_ssyk4_v2.dta).

======================================================================
  RUNS IN MONA. Output folder output_124 (run_lane59.py sets it). SQL:
  the survey tables script 71 reads and one payroll month, exactly as
  108 (lane 39d). No R. Input: eloundou_ssyk4_v2.dta in the input folder.
======================================================================

WHAT IT IS. Script 108 loaded as it is. 108 builds the two employer
classifications through script 103; this wrapper points that 103 at the new
rating file. The same routes, the same gate (the DAIOE gap of 20.87 points
in the 2023 firm survey, which does not depend on the rating), the same
exports under the same names:
  output_124/108_summary.txt, adoption_by_index.csv, adoption_counts.csv.
Nothing in 108, 103 or 71 is edited.

THE DATABASE CONNECTION (added 21 December 2026, after the first run of
lane 59 stopped there). Script 108 is from September and connects with the
ODBC driver string alone. Since November the batch servers refuse that
string with error IM002 (driver not found) and accept the named data source
DSN=P1207. Scripts 112 to 117 already try the string and fall back to the
data source; this wrapper gives 108 the same connection, the lines of 112's
open_conn, and the summary's notes say which route was used. The queries,
the survey tables and the estimates are 108's and 71's, unchanged.

WHY IT MATTERS HERE MORE THAN ELSEWHERE. The first file gave no rating to
software and ICT occupations, the occupations where reported AI use is
highest. The comparison of the two rankings was therefore run against an
Eloundou ranking that could not place IT employers in its top quartile on
the strength of their IT staff.

    python 124_adoption_v2.py
"""
import importlib.util
import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
os.environ.setdefault("CANARIES_108_OUT", "output_124")
import eloundou_v2 as v2  # noqa: E402
import mona_common as mc  # noqa: E402

LANE = "LANE 59: SCRIPT 124 = SCRIPT 108 UNCHANGED, ON THE ELOUNDOU RATING WITH THE 2018 SOC STEP"


def _load(fname: str, name: str):
    spec = importlib.util.spec_from_file_location(name, HERE / fname)
    m = importlib.util.module_from_spec(spec)
    sys.modules[name] = m
    spec.loader.exec_module(m)
    return m


s108 = _load("108_adoption_by_index.py", "s108")
_load_modules_108 = s108.load_modules
_summary_108 = s108.write_summary


def load_modules():
    """108's own loader; the script 103 it returns is pointed at the new
    rating file and its loader is followed by the check that it read it."""
    mods = _load_modules_108()
    s103 = mods[0]
    s103.ELOUNDOU_FILE = v2.FILE
    scores = s103.eloundou_scores

    def eloundou_scores():
        d = scores()
        v2.check_frame(d)
        return d

    s103.eloundou_scores = eloundou_scores
    return mods


def write_summary(t, c) -> None:
    _summary_108(t, c)
    v2.prepend_banner(s108.OUT / "108_summary.txt", LANE)


def open_conn():
    """112's connection, for 108: the driver string first; if the server
    answers IM002 (driver not found), the data source DSN=P1207. Any other
    error is raised as it is. The route taken goes into the summary."""
    try:
        conn = mc.connect()
        s108.NOTES.append("SQL connection: driver string")
        return conn
    except Exception as e:  # noqa: BLE001
        if "IM002" not in str(e):
            raise
        import pyodbc
        conn = pyodbc.connect("DSN=P1207")
        conn.timeout = 3600
        s108.NOTES.append("SQL connection: DSN=P1207 (driver string gave IM002)")
        return conn


s108.load_modules = load_modules
s108.write_summary = write_summary
s108.open_conn = open_conn


def main() -> int:
    try:
        v2.check_file(mc.SHARE)
    except BaseException as ex:
        return v2.refuse(s108.OUT, "108_summary.txt", LANE, ex)
    return s108.main()


if __name__ == "__main__":
    raise SystemExit(main())
