#!/usr/bin/env python3
"""
128_preflight.py -- what lanes 61 and 62 need from earlier trips, checked
                    and, where it can be, rebuilt, before a lane does
                    anything else.

======================================================================
  RUNS IN MONA, called by 126 (lane 61) and 127 (lane 62) as their first
  step. Nobody has to look into the folders before uploading: this file
  does it. It can also be submitted alone (no arguments); it then checks
  for both lanes and writes 128_preflight.txt beside itself.
  NEW SQL only if a cache file is gone: then the query of the script
  that made the file is run again, unchanged.
======================================================================

WHY
Both lanes build on files that earlier trips left in the cache folder:
47L's monthly counts (L_counts_<year>), 67's counts by sex
(L_counts_sex_<year>), 82's occupation file for 2019
(L_baseline_2019_cascade) and, for lane 62, 80's industry key
(I_industry_key). Without this step a missing file would cost
either an hour of pulling before the count gate says so (126), a hard stop
(127, through 110), or, worst, a silent change: 82 ranks employers on a
different floor when the 2019 counts cannot be read. The person who
uploads cannot inspect the share first, so the check lives here.

WHAT IT DOES, in this order
  1. Scripts and input files that cannot be rebuilt (they are uploaded,
     not computed): every one the lane imports is looked for. If one is
     missing the lane stops at once, before any SQL, and the message names
     each missing file and where its copy is on the Mac.
  2. Cache files that can be rebuilt: each is tested (the parquet footer,
     so a truncated file counts as missing). A missing one is pulled again
     through the query of the script that made it (47L's q_counts, 67's
     q_counts_sex, 82's baseline_cascade, 80's industry_key), cached at
     once, and named in
     the lane's summary. A rebuild that fails stops the lane and says
     which file.
  3. The SQL connection of the shared module is given the fallback the
     newer scripts have (driver string, then the P1207 DSN), so that the
     older scripts a lane imports can connect on the batch servers too.

Two lanes started together both come here. Only one rebuilds: it holds a
lock file in the cache folder; the other waits, then finds the files
there. A lock older than eight hours belongs to a job that died and is
ignored.

WHAT A REBUILD MEANS FOR THE RESULTS
A rebuilt count file is today's pull by the paper's own query. Whether it
equals September's is not assumed: the gates of each lane decide. 126's
fits must reproduce Table 1 to 0.0005 and 127 must reproduce lane 46's
stocks and lane 47's contrasts; if the registers have changed since
September those gates miss and nothing is quoted.

EXPORT: nothing of its own. Its lines (file names, numbers of cells,
minutes) go into the summaries of 126 and 127.

    python 128_preflight.py
"""

import importlib.util
import os
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import mona_common as mc  # noqa: E402

COUNT_COLS = ["employer_id", "year_month", "age_group", "n_emp"]
SEX_COLS = ["employer_id", "year_month", "age_group", "gender", "n_emp"]
CASCADE = "L_baseline_2019_cascade.parquet"
INDUSTRY_KEY = "I_industry_key.parquet"

# What each lane imports, directly or through the scripts it calls.
COMMON = ["mona_common.py", "82_occupation_route.py", "61_redated_triple.py",
          "67_gender_on_the_new_design.py", "74_contrast_seasonal.py",
          "78_final_checks.py", "80_industry_key.py",
          "47L_age_baseline_exposure.py", "70_respecifications.py",
          "47j_within_employer_triple.py"]
SCRIPTS = {"61": COMMON + ["r_fepois_multi.R"],
           "62": COMMON + ["116_pay.py", "115_stock_account.py", "112_destinations.py",
                           "110_second_round.py", "73_industry_and_credit.py"]}
INPUTS = ["daioe_quartiles.dta"]          # in the input folder of the share

# The cache files each lane reads. 110 (lane 62) also wants the counts of 2020.
COUNT_YEARS = {"61": [2019, 2021, 2022, 2023, 2024, 2025],
               "62": [2019, 2020, 2021, 2022, 2023, 2024, 2025]}
SEX_YEARS = [2021, 2022, 2023, 2024, 2025]

LOCK_NAME = "_preflight.lock"
STALE_HOURS = 8.0
POLL_SECONDS = 30.0


class PreflightFailed(RuntimeError):
    pass


def cache_dir() -> Path:
    return Path(mc.CACHE_DIR)


def _mod(fname: str, name: str):
    spec = importlib.util.spec_from_file_location(name, HERE / fname)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


# ----------------------------------------------------------------------
# the connection
# ----------------------------------------------------------------------

_DRIVER_CONNECT = None       # mona_common's own connect(), kept when ours is installed


def connect():
    """The driver string fails on the batch servers with IM002 (driver not
    found); the P1207 DSN works there (scripts 112 to 117, 124). Try the
    driver string first, then the DSN."""
    first = _DRIVER_CONNECT or mc.connect
    try:
        return first()
    except Exception as e:  # noqa: BLE001
        if "IM002" not in str(e):
            raise
        import pyodbc
        conn = pyodbc.connect("DSN=P1207")
        conn.timeout = 3600
        return conn


def install_connect() -> None:
    """Every script in this process that calls mona_common.connect() gets
    the fallback. Installed once."""
    global _DRIVER_CONNECT
    if mc.connect is not connect:
        _DRIVER_CONNECT = mc.connect
        mc.connect = connect


# ----------------------------------------------------------------------
# the three rebuilds (each replaceable in the dry run)
# ----------------------------------------------------------------------

def pull_counts(year: int):
    """47L's monthly counts of one year, by the query that made them."""
    l47 = _mod("47L_age_baseline_exposure.py", "l47_for_128")
    conn = mc.connect()
    try:
        return l47.q_counts(year, conn)
    finally:
        try:
            conn.close()
        except Exception:
            pass


def pull_counts_sex(year: int):
    """67's monthly counts by sex of one year, by the query that made them."""
    s67 = _mod("67_gender_on_the_new_design.py", "s67_for_128")
    conn = mc.connect()
    try:
        return s67.q_counts_sex(year, conn)
    finally:
        try:
            conn.close()
        except Exception:
            pass


def build_cascade() -> None:
    """82's occupation file for 2019. 82 reads its cache or pulls and
    caches by itself; calling it here does that before a lane needs it."""
    os.environ.setdefault("CANARIES_82_OUT", str(HERE / "output_126"))
    s82 = _mod("82_occupation_route.py", "s82_for_128")
    s82.baseline_cascade()


def build_industry_key() -> None:
    """80's industry key (one three-digit industry per employer), which 127
    uses for its second standard error. 80 reads its cache or builds and
    caches by itself."""
    for v in ("CANARIES_80_OUT", "CANARIES_73_OUT", "CANARIES_82_OUT"):
        os.environ.setdefault(v, str(HERE / "output_127"))
    s80 = _mod("80_industry_key.py", "s80_for_128")
    s73 = _mod("73_industry_and_credit.py", "s73_for_128")
    s80.industry_key(s73)


def cache_needs(lane: str) -> list:
    """(file name, how to rebuild it, required columns or None)."""
    need = [(f"L_counts_{y}.parquet", ("counts", y), COUNT_COLS) for y in COUNT_YEARS[lane]]
    need += [(f"L_counts_sex_{y}.parquet", ("sex", y), SEX_COLS) for y in SEX_YEARS]
    need += [(CASCADE, ("cascade", None), None)]
    if lane == "62":
        need += [(INDUSTRY_KEY, ("industry", None), None)]
    return need


def rebuild(name: str, how: tuple, cols) -> str:
    """Pull one missing cache file again and return the line for the summary."""
    t = time.time()
    kind, year = how
    if kind in ("cascade", "industry"):
        made = "82" if kind == "cascade" else "80"
        (build_cascade if kind == "cascade" else build_industry_key)()
        if not mc.cache_ok(cache_dir() / name):
            raise PreflightFailed(f"{name} could not be rebuilt by {made}'s own pull")
        return f"{name} REBUILT by {made}'s query ({(time.time() - t) / 60:.1f} min)"
    c = pull_counts(year) if kind == "counts" else pull_counts_sex(year)
    lack = [k for k in cols if k not in c.columns]
    if lack or not len(c):
        raise PreflightFailed(f"the pull for {name} returned {len(c)} rows and lacks {lack}")
    mc.write_cache(c, cache_dir() / name)
    made = "47L" if kind == "counts" else "67"
    return f"{name} REBUILT by {made}'s query: {len(c):,} cells ({(time.time() - t) / 60:.1f} min)"


# ----------------------------------------------------------------------
# the lock
# ----------------------------------------------------------------------

def take_lock() -> Path:
    """One job rebuilds at a time. Returns the lock file once it is ours."""
    lock = cache_dir() / LOCK_NAME
    told = False
    while True:
        try:
            fd = os.open(str(lock), os.O_CREAT | os.O_EXCL | os.O_WRONLY)
            os.write(fd, f"pid {os.getpid()} at {time.strftime('%Y-%m-%d %H:%M')}".encode("ascii"))
            os.close(fd)
            return lock
        except FileExistsError:
            try:
                age_h = (time.time() - lock.stat().st_mtime) / 3600
            except OSError:
                continue                      # it went away between the two calls
            if age_h > STALE_HOURS:
                print(f"  preflight: a lock {age_h:.1f} hours old is left by a job that died; ignored")
                try:
                    lock.unlink()
                except OSError:
                    pass
                continue
            if not told:
                print("  preflight: another job is rebuilding cache files; waiting for it")
                told = True
            time.sleep(POLL_SECONDS)


# ----------------------------------------------------------------------
# the check
# ----------------------------------------------------------------------

def ensure(lane: str) -> list:
    """Check, and where needed rebuild, what the lane reads. Returns the
    lines for the lane's summary; raises PreflightFailed with a message
    that says what to do."""
    install_connect()
    gone = [f for f in SCRIPTS[lane] if not (HERE / f).exists()]
    gone += [f"input\\{f}" for f in INPUTS if not (Path(mc.SHARE) / f).exists()]
    if gone:
        raise PreflightFailed(
            "these files are not on the share and cannot be rebuilt: " + ", ".join(gone)
            + ". Upload them from /Users/mslk/Documents/Workspace/projects/canaries-sweden/"
              "revision/upload/ to the scripts folder (an input file to its input folder) "
              "and submit the lane again; nothing was pulled")
    need = cache_needs(lane)
    missing = [n for n in need if not mc.cache_ok(cache_dir() / n[0])]
    if not missing:
        return [f"all {len(SCRIPTS[lane]) + len(INPUTS)} scripts and inputs and all {len(need)} "
                "cache files of earlier trips are on the share; nothing rebuilt"]
    lines = [f"{len(missing)} of {len(need)} cache files of earlier trips are not on the share: "
             + ", ".join(n[0] for n in missing)]
    lock = take_lock()
    try:
        for name, how, cols in missing:
            if mc.cache_ok(cache_dir() / name):          # the other lane made it while we waited
                lines.append(f"{name} was rebuilt by the other lane meanwhile")
                continue
            print(f"  preflight: rebuilding {name}")
            try:
                lines.append(rebuild(name, how, cols))
            except PreflightFailed:
                raise
            except BaseException as ex:
                raise PreflightFailed(f"{name} is not on the share and its rebuild failed "
                                      f"({type(ex).__name__}: {str(ex)[:200]})") from ex
    finally:
        try:
            lock.unlink()
        except OSError:
            pass
    lines.append("a rebuilt file is today's pull by the paper's own query: the gates below "
                 "decide whether it reproduces September's")
    return lines


def main() -> int:
    out, rc = [f"128 PREFLIGHT {time.strftime('%Y-%m-%d %H:%M')}"], 0
    for lane in ("61", "62"):
        try:
            out += [f"lane {lane}: {x}" for x in ensure(lane)]
        except PreflightFailed as ex:
            out.append(f"lane {lane}: FAILED: {ex}")
            rc = 2
    out.append("FAILED: " + ("none" if rc == 0 else "see the lines above"))
    (HERE / "128_preflight.txt").write_text("\n".join(out) + "\n", encoding="utf-8")
    print("\n".join(out))
    return rc


if __name__ == "__main__":
    raise SystemExit(main())
