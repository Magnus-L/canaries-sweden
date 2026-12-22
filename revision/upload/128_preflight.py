#!/usr/bin/env python3
"""
128_preflight.py -- what lanes 61 and 62 need from earlier trips, checked
                    and, where it can be, rebuilt, before a lane does
                    anything else.

======================================================================
  RUNS IN MONA, called by the runners (run_lane61.py, run_lane62.py)
  and by 126 and 127 as their first step. Nobody has to look into the
  folders before uploading: this file does it. Not submitted by itself.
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
     each missing file and where its copy is on the Mac. The runner asks
     this first (missing_files), before it starts the stage, because a
     stage whose imports are missing dies before it can say anything.
  2. Cache files that can be rebuilt: each is tested (the parquet footer,
     so a truncated file counts as missing). A missing one is pulled again
     through the query of the script that made it (47L's q_counts, 67's
     q_counts_sex, 82's baseline_cascade, 80's industry_key), cached at
     once, and written down in _preflight_rebuilt.txt in the cache folder. Every later
     run of either lane repeats that record in its summary, so a summary
     never says "nothing rebuilt" over a cache that is partly new. A
     rebuild that fails stops the lane and says which file.
  3. The SQL connection of the shared module is given the fallback the
     newer scripts have (driver string, then the P1207 DSN), so that the
     older scripts a lane imports can connect on the batch servers too.

Two lanes started together both come here. Only one rebuilds: it holds a
lock file in the cache folder and touches it every minute; the other
waits, then finds the files there. A lock nobody has touched for fifteen
minutes belongs to a job that died and is ignored. Should two jobs ever
rebuild the same file at once, nothing breaks: each writes the whole file
and renames it into place, and both pulls are the same query.

WHAT A REBUILD MEANS FOR THE RESULTS
A rebuilt file is today's pull by the paper's own query. Whether it equals
September's is not assumed.
  Count and occupation files: the gates of each lane decide. 126's fits
  must reproduce Table 1 to 0.0005 and 127 must reproduce lane 46's stocks
  and lane 47's contrasts. If the registers have changed since September
  those gates miss and nothing is quoted. (The size classes of 126 rest on
  the 2019 counts and have no gate of their own; the same file ranks the
  employers, which the Table 1 gate tests.)
  The industry key (lane 62): no gate tests its content. It enters only
  the second standard error of 127, clustered by industry. 127 therefore
  compares the number of employers in a rebuilt key with the number lane
  47 printed, and says so in a note.

EXPORT: nothing of its own. Its lines (file names, numbers of cells,
minutes) go into the summaries of 126 and 127.
"""

import importlib.util
import os
import sys
import threading
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
try:
    import mona_common as mc  # noqa: E402
except ImportError:           # not uploaded: missing_files() then names it
    mc = None

COUNT_COLS = ["employer_id", "year_month", "age_group", "n_emp"]
SEX_COLS = ["employer_id", "year_month", "age_group", "gender", "n_emp"]
CASCADE = "L_baseline_2019_cascade.parquet"
INDUSTRY_KEY = "I_industry_key.parquet"

# What each lane imports, directly or through the scripts it calls.
COMMON = ["_lane.py", "128_preflight.py", "mona_common.py", "82_occupation_route.py", "61_redated_triple.py",
          "67_gender_on_the_new_design.py", "74_contrast_seasonal.py",
          "78_final_checks.py", "80_industry_key.py",
          "47L_age_baseline_exposure.py", "70_respecifications.py",
          "47j_within_employer_triple.py"]
SCRIPTS = {"61": COMMON + ["126_cash_pay_and_size.py", "r_fepois_multi.R"],
           "62": COMMON + ["127_destination_employers.py", "116_pay.py", "115_stock_account.py", "112_destinations.py",
                           "110_second_round.py", "73_industry_and_credit.py"]}
INPUTS = ["daioe_quartiles.dta"]          # in the input folder of the share

# The cache files each lane reads. 110 (lane 62) also wants the counts of 2020.
COUNT_YEARS = {"61": [2019, 2021, 2022, 2023, 2024, 2025],
               "62": [2019, 2020, 2021, 2022, 2023, 2024, 2025]}
SEX_YEARS = [2021, 2022, 2023, 2024, 2025]

LOCK_NAME = "_preflight.lock"
RECORD_NAME = "_preflight_rebuilt.txt"    # one line per rebuilt file, kept
STALE_MINUTES = 15.0                      # a lock untouched this long is dead
HEARTBEAT_SECONDS = 60.0                  # how often the holder touches it
POLL_SECONDS = 30.0
UPLOAD = "/Users/mslk/Documents/Workspace/projects/canaries-sweden/revision/upload/"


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
LAST_ROUTE = "driver string"  # how the latest connection was in fact made


def connect():
    """The driver string fails on the batch servers with IM002 (driver not
    found); the P1207 DSN works there (scripts 112 to 117, 124). Try the
    driver string first, then the DSN, and remember which one worked so
    that the summaries name the route that was used."""
    global LAST_ROUTE
    first = _DRIVER_CONNECT or mc.connect
    try:
        conn = first()
        LAST_ROUTE = "driver string"
        return conn
    except Exception as e:  # noqa: BLE001
        if "IM002" not in str(e):
            raise
        import pyodbc
        conn = pyodbc.connect("DSN=P1207")
        conn.timeout = 3600
        LAST_ROUTE = "DSN=P1207 (driver string gave IM002)"
        return conn


def install_connect() -> None:
    """Every script in this process that calls mona_common.connect() gets
    the fallback. Installed once."""
    global _DRIVER_CONNECT
    if mc.connect is not connect:
        _DRIVER_CONNECT = mc.connect
        mc.connect = connect


# ----------------------------------------------------------------------
# the four rebuilds (each replaceable in the dry run)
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
        try:
            rows = f"{len(mc.read_cache(cache_dir() / name)):,} rows, "
        except Exception:
            rows = ""
        return f"{name} REBUILT by {made}'s query: {rows}{(time.time() - t) / 60:.1f} min"
    c = pull_counts(year) if kind == "counts" else pull_counts_sex(year)
    lack = [k for k in cols if k not in c.columns]
    if lack or not len(c):
        raise PreflightFailed(f"the pull for {name} returned {len(c)} rows and lacks {lack}")
    mc.write_cache(c, cache_dir() / name)
    if not mc.cache_ok(cache_dir() / name):      # write_cache survives a refused rename
        raise PreflightFailed(f"{name} was pulled but could not be written to the cache folder")
    made = "47L" if kind == "counts" else "67"
    return f"{name} REBUILT by {made}'s query: {len(c):,} cells ({(time.time() - t) / 60:.1f} min)"


# ----------------------------------------------------------------------
# the record of what was rebuilt
# ----------------------------------------------------------------------

def record(lane: str, line: str) -> None:
    """One line per rebuilt file, appended the moment the file is there, so
    that the fact survives a later failure of the same run."""
    try:
        with open(cache_dir() / RECORD_NAME, "a", encoding="ascii", errors="replace") as fh:
            fh.write(f"{time.strftime('%Y-%m-%d %H:%M')} lane {lane}: {line}\n")
    except OSError as ex:
        print(f"  preflight: could not write {RECORD_NAME} ({ex})")


def rebuilt_before() -> list:
    """Every rebuild this share has seen, from the record file."""
    try:
        txt = (cache_dir() / RECORD_NAME).read_text(encoding="ascii", errors="replace")
    except OSError:
        return []
    return [x.strip() for x in txt.splitlines() if x.strip()]


def was_rebuilt(name: str) -> bool:
    return any(f": {name} REBUILT" in x for x in rebuilt_before())


# ----------------------------------------------------------------------
# the lock
# ----------------------------------------------------------------------

def share_now() -> float:
    """The clock of the file share, read from a file written this instant.
    A lock's age is measured against it, never against this server's own
    clock, which need not agree with the share's."""
    p = cache_dir() / f"_preflight_clock.{os.getpid()}.tmp"
    try:
        p.write_bytes(b"")
        now = p.stat().st_mtime
        p.unlink()
        return now
    except OSError:
        return time.time()


class Lock:
    """The lock file, held. A background thread touches it every minute, so
    a waiting job can tell a rebuild in progress from a job that was killed."""

    def __init__(self, path: Path):
        self.path = path
        self._stop = threading.Event()
        self._beat = threading.Thread(target=self._touch, daemon=True)
        self._beat.start()

    def _touch(self) -> None:
        while not self._stop.wait(HEARTBEAT_SECONDS):
            try:
                os.utime(self.path, None)
            except OSError:
                pass

    def release(self) -> None:
        self._stop.set()
        try:
            self.path.unlink()
        except OSError:
            pass


def take_lock() -> tuple:
    """One job rebuilds at a time. Returns (the lock, minutes waited for it)."""
    path = cache_dir() / LOCK_NAME
    t0, told = time.time(), False
    while True:
        try:
            fd = os.open(str(path), os.O_CREAT | os.O_EXCL | os.O_WRONLY)
            os.write(fd, f"pid {os.getpid()} at {time.strftime('%Y-%m-%d %H:%M')}".encode("ascii"))
            os.close(fd)
            return Lock(path), (time.time() - t0) / 60
        except FileExistsError:
            try:
                idle_min = (share_now() - path.stat().st_mtime) / 60
            except OSError:
                continue                      # it went away between the two calls
            if idle_min > STALE_MINUTES:
                print(f"  preflight: a lock untouched for {idle_min:.0f} minutes is left by a job "
                      "that died; ignored")
                try:
                    path.unlink()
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

def missing_files(lane: str, folder: Path = HERE) -> list:
    """The scripts and input files of the lane that are not on the share.
    Needs nothing but the folder, so the runner can ask before any stage
    starts (a stage whose imports are missing cannot report anything)."""
    gone = [f for f in SCRIPTS[lane] if not (Path(folder) / f).exists()]
    if mc is not None:
        gone += [f"input\\{f}" for f in INPUTS if not (Path(mc.SHARE) / f).exists()]
    return gone


def missing_message(gone: list) -> str:
    return ("these files are not on the share and cannot be rebuilt: " + ", ".join(gone)
            + f". Upload them from {UPLOAD} to the scripts folder (an input file to its "
              "input folder) and submit the lane again; nothing was pulled")


def ensure(lane: str) -> list:
    """Check, and where needed rebuild, what the lane reads. Returns the
    lines for the lane's summary; raises PreflightFailed with a message
    that says what to do."""
    gone = missing_files(lane)
    if gone:
        raise PreflightFailed(missing_message(gone))
    install_connect()
    try:
        cache_dir().mkdir(parents=True, exist_ok=True)
    except OSError as ex:
        raise PreflightFailed(f"the cache folder {cache_dir()} cannot be made ({ex})") from ex
    need = cache_needs(lane)
    missing = [n for n in need if not mc.cache_ok(cache_dir() / n[0])]
    lines = []
    if missing:
        lines.append(f"{len(missing)} of {len(need)} cache files of earlier trips are not on the share: "
                     + ", ".join(n[0] for n in missing))
        lock, waited = take_lock()
        if waited >= 1:
            lines.append(f"waited {waited:.0f} minutes while the other lane rebuilt")
        done = []
        try:
            for name, how, cols in missing:
                if mc.cache_ok(cache_dir() / name):      # the other lane made it while we waited
                    lines.append(f"{name} was rebuilt by the other lane meanwhile")
                    continue
                print(f"  preflight: rebuilding {name}")
                try:
                    line = rebuild(name, how, cols)
                except BaseException as ex:
                    why = str(ex) if isinstance(ex, PreflightFailed) \
                        else f"{type(ex).__name__}: {str(ex)[:200]}"
                    kept = (f" Rebuilt before that in this run, and kept: {', '.join(done)}." if done
                            else " Nothing else was rebuilt in this run.")
                    raise PreflightFailed(f"{name} is not on the share and its rebuild failed ({why})."
                                          + kept) from ex
                record(lane, line)
                lines.append(line)
                done.append(name)
        finally:
            lock.release()
    # The 2019 counts rank the employers. 82 would fall back to another
    # floor if it could not read them, so they are read here as 82 reads them.
    if mc.read_cache(cache_dir() / f"L_counts_{COUNT_YEARS[lane][0]}.parquet", require=COUNT_COLS) is None:
        raise PreflightFailed(f"L_counts_{COUNT_YEARS[lane][0]}.parquet is on the share but cannot be read "
                              f"with the columns {COUNT_COLS}")
    before = rebuilt_before()
    if not before:
        return [f"all {len(SCRIPTS[lane]) + len(INPUTS)} scripts and inputs and all {len(need)} "
                "cache files of earlier trips are on the share; nothing rebuilt"]
    if not missing:
        lines.append(f"all {len(SCRIPTS[lane]) + len(INPUTS)} scripts and inputs and all {len(need)} "
                     "cache files are on the share; none rebuilt by this run")
    lines.append(f"REBUILT SINCE SEPTEMBER ({len(before)} files, record {RECORD_NAME}): "
                 + "; ".join(before))
    lines.append("a rebuilt file is today's pull by the paper's own query. Count and occupation "
                 "files are tested by the gates below; the industry key is not (127 compares its "
                 "number of employers with lane 47's)")
    return lines


if __name__ == "__main__":
    print("128_preflight.py is called by run_lane61.py and run_lane62.py; submit one of those.")
