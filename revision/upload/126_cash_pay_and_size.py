#!/usr/bin/env python3
"""
126_cash_pay_and_size.py -- lane 61: Table 1 when a person-month must carry
                            cash pay, and Table 1 by employer size.

======================================================================
  RUNS IN MONA, through run_lane61.py (one job). NEW SQL: one pass per
  year over the monthly declaration tables 2021 to June 2025, joined to
  the 2023, 2021 and 2019 individual registers for birth year and sex,
  exactly as 47L's q_counts and 67's q_counts_sex, with two flags added
  (cash pay; an occupational-pension amount). Cached per year as
  P_counts_pay_sex_<year>.parquet the moment each year returns.
  Reads September's caches for the gates and the size classes:
  L_counts_2021-2025, L_counts_sex_2021-2025, L_counts_2019, and 82's
  cascade and baseline for the exposure score. Its first step (script
  128) checks that they are on the share and pulls again any that is
  not, so nobody has to look before uploading. Up to fourteen Poisson
  fits. About 8 to 10 hours; the first results after about two hours.
======================================================================

WHY (the reader pass of 21 December 2026, its first point; ML 22 December)
The paper's person-month is any person for whom the employer files a
declaration record in the month. Cash pay is not required. Lane 38e
(script 104) showed that some counted person-months at ages 31 to 69
carry no cash pay, most of them an occupational-pension amount, and that
at the most exposed employers the share with cash pay at those ages fell
between 2022 and 2023 while it did not elsewhere. The older step of 2023Q1
at the most exposed employers (lane 42, script 111) may therefore partly
be pension records and not employment. The online appendix bounds what
this does to the SHORT comparison (later against interim). It does not
bound the LONG comparison (later against the months before the rate rise,
column (1) of Table 1), which leans on older growth, and 104's period sums
say the long comparison is the one that can move (the arithmetic is in
notes/source-pointers_2026-12-21.md, section 29). This script re-estimates
Table 1 itself on person-months with cash pay.

The second question (ML, 22 December, after Bonin, Darougheh and Kuchler,
draft of 18 December 2026): in Denmark the whole decline at adopting
firms sits at firms under 100 full-time equivalents. Does Table 1 differ
between employers under 100 and of 100 or more employees?

THE OBJECTS
A counted person-month (the paper's rule): a distinct person with a
declaration record from the employer in the month, birth year known, age
22 to 69. A PAID person-month: the same, with cash pay subject to employer
contributions above zero on at least one of the person's records from that
employer in that month (KONTANT_ERSATTNING_ULAG_AG > 0; the column 104 and
116 ran on). Everything else is the paper's design, taken from the scripts
that produced Table 1 and not rewritten here: 61's skeleton, 67's sex
skeleton, 78's term set, 82's exposure score, the Poisson fit with
employer-by-month, employer-by-age and month-by-age effects, clustered by
employer. beta_L = rb + post (column (1)); tau = post - interim
(column (2)).
Employer size: the employer's mean number of counted persons aged 22 to 69
over the months of 2019 in which it has one (from L_counts_2019), the year
the exposure score is fixed in. It is a head count of persons with a
declaration record, not full-time equivalents and not all employees, so
the cut at 100 is not the Danish cut at 100 full-time equivalents.
Classes: under 100, and 100 or more.

PARTS, in this order (the order is the order of importance)
  0  The pull, then TWO GATES ON THE COUNTS: this run's counted
     person-months must reproduce 47L's L_counts by period and band, and
     67's L_counts_sex by period, band and sex, to 0.01 per cent. A miss
     is a hard stop: the rule reproduced here would not be the paper's.
  P  Pooled, ages 22-25:
       P0  the paper's panel on all records: the gate against Table 1;
       LV  head counts by quarter, exposure group and age group on the
           paper's employers: all records, paid, unpaid with a pension
           amount (levels_pay_quarterly.csv, levels_pay_period.csv);
       C1  the same design on PAID person-months.
  S  By sex, ages 22-25:
       S0  the sex gate against Table 1;
       C1  the same on PAID person-months.
  C  C2, ages 22-25: the fits of P and S again on the panel ending
     December 2024, on all records and on paid ones. The 2025 months come
     from the preliminary tables: their counts were validated against the
     paper's, their pay column was not, and lane 38e's export shows a lower
     share with cash pay in them. C2 shows what C1 owes to those months.
  A  Size, on all records (the paper's rule), ages 22-25:
       pooled under 100, pooled 100 or more; by sex under 100, by sex 100
       or more. The two classes hold different employers, so the standard
       error of a difference between them is the root of the summed
       variances (clusters do not overlap).
  B  Pooled, ages 26-30: the gate and the PAID fit.

READ RULES, FIXED BEFORE THE RUN (printed at the start and in the summary)
  GATES. Counts as above. P0, S0 and the 26-30 gate must reproduce Table 1
  within 0.0005 on coefficient and SE. A miss stops that part.
  RC. At 22-25, a comparison SURVIVES THE CASH-PAY RULE if its estimate on
  paid person-months is negative and distinguishable from zero at five
  percent, and DOES NOT if it is not. Read separately for beta_L and tau,
  pooled and for women minus men. The summary prints the four verdicts
  and, beside each, the estimate on all records. An estimate without a
  standard error gets no verdict.
  C2 is reported beside C1 and no verdict rests on it.
  RA. THE DECLINE IS CONCENTRATED AT SMALL EMPLOYERS if tau at employers
  under 100 is negative and distinguishable from zero at five percent,
  tau at 100 or more is not, and the two differ at five percent. Any other
  pattern is reported cell by cell and settles nothing.
  A missing row is a missing fit, never a zero.

LATE-FAILURE RULE. Each year's pull is cached when it returns, after it
has reproduced 47L's and 67's counts of that year by month, age band and
sex (a pull that counts differently is not kept). Every fit
is guarded, the export is rewritten the moment a row exists, and the
summary after every fit. A gate miss stops its own part only (the count
gates stop everything).

DISCLOSURE. Every exported row is a regression coefficient with its
standard error and numbers of observations and employers, or a sum over
employers with the number of employers beside it. Rows resting on fewer
than five employers are blanked with every statistic. The head-count
tables hold person-months. A count is published only if at least five
employers have such a person in the cell and the count reaches five in at
least one single month (so at least five different persons are in it);
the same two floors are applied to what published counts give by
subtraction within a row. A value blanked in one of the three older age
groups is blanked in all three. The finer table splits the last quarter
of 2022 at December, so that every period is a whole number of its cells,
and the blank cells of a period always number at least two and sum to at
least ten. No identifier leaves the script.

EXPORT (output_126\\)
  126_summary.txt, cash_pay_and_size.csv, levels_pay_quarterly.csv,
  levels_pay_period.csv, size_classes.csv. Second tier: vcov_s126_*.csv,
  126_log.txt.

    python 126_cash_pay_and_size.py
"""

import gc
import os
import sys
import time
import traceback
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import mona_common as mc  # noqa: E402

OUT = HERE / os.environ.get("CANARIES_126_OUT", "output_126")
OUT.mkdir(exist_ok=True)
PARTS = os.environ.get("CANARIES_126_PARTS", "PSCAB").upper()
for _v in ("CANARIES_82_OUT", "CANARIES_80_OUT", "CANARIES_73_OUT",
           "CANARIES_107_OUT"):
    os.environ.setdefault(_v, str(OUT))
CACHE = mc.CACHE_DIR

FLOOR = 5
SIG5 = 1.959963984540054
GATE_TOL = 0.0005                # coefficient and SE against Table 1
COUNT_TOL = 1e-4                 # relative, per period x band (x sex)
YEARS = list(range(2021, 2026))
SIZE_YEAR = 2019
SIZE_CUT = 100.0                 # counted persons aged 22-69 (a head count, not
                                 # full-time equivalents; Bonin et al. cut at 100 FTE)
SIZE_CLASSES = ["under 100", "100 or more"]
POST_FROM = "2024-01"
PANEL_END = "2025-06"
END_DEF = "2024-12"              # the last month of the final (not preliminary) tables
BAND_MAIN = "22-25"
BAND_B = "26-30"
OLDER = ["31-34", "35-40", "41-49", "50+"]
PROBE_TABLE = "Arb_AGIIndivid202101_def"
PAY_COL = "KONTANT_ERSATTNING_ULAG_AG"        # verified: 47L, 104, 116
PENSION_COL = "TJANSTEPENSION"                # found by 104's probe, 26 Sep
COUNT_COLS = ["employer_id", "year_month", "age_group", "n_emp"]
SEX_COLS = ["employer_id", "year_month", "age_group", "gender", "n_emp"]
PAY_COLS = ["employer_id", "year_month", "age_group", "gender",
            "n_emp", "n_pay", "n_nopay_pension"]

# Table 1 of the paper (main_3rev), to six decimals where the lanes that
# made it held them (120's gates, which passed on 11 December 2026).
GATE_P = {"22-25": {"post": (-0.0578, 0.0155), "tau": (-0.0399, 0.0102),
                    "later_vs_reference": (-0.041877, 0.018869)},
          "26-30": {"post": (-0.0482, 0.0104), "tau": (-0.0403, 0.0067),
                    "later_vs_reference": (-0.029849, 0.012305)}}
GATE_S = {"post": (-0.0858, 0.0142), "tau": (-0.0714, 0.0109),
          "later_vs_reference": (-0.091530, 0.016582)}

POST, INTERIM, RB = ("post_x_high_x_young", "interim_x_high_x_young",
                     "rb_x_high_x_young")
FEM = "_x_female"
COMBOS = {"rb": [(RB, 1)], "interim": [(INTERIM, 1)], "post": [(POST, 1)],
          "tau": [(POST, 1), (INTERIM, -1)],
          "later_vs_reference": [(RB, 1), (POST, 1)],
          "interim_vs_reference": [(RB, 1), (INTERIM, 1)]}
WHO = {"young men": lambda t: {t: 1},
       "young women": lambda t: {t: 1, t + FEM: 1},
       "women minus men": lambda t: {t + FEM: 1}}

NOTES: list = []
FAILURES: list = []
ROWS: list = []
GATES: list = []
LEVEL_LINES: list = []
T0 = time.time()
FINISHED = False


class GateFailed(RuntimeError):
    pass


READ_RULES = [
    "READ RULES, FIXED BEFORE THE RUN:",
    "  COUNT GATES. This run's counted person-months reproduce 47L's L_counts",
    "  by period x band and 67's L_counts_sex by period x band x sex within",
    "  0.01 per cent. A miss stops everything.",
    "  FIT GATES. P0, S0 and the 26-30 gate reproduce Table 1 within 0.0005",
    "  (coefficient and SE): beta_L 22-25 -0.0419 (0.0189), 26-30 -0.0298",
    "  (0.0123), women minus men -0.0915 (0.0166); tau 22-25 -0.0399",
    "  (0.0102), 26-30 -0.0403 (0.0067), women minus men -0.0714 (0.0109);",
    "  the later-period coefficient 22-25 -0.0578 (0.0155), 26-30 -0.0482",
    "  (0.0104), women minus men -0.0858 (0.0142). A miss stops that part.",
    "  RC. At 22-25 a comparison SURVIVES THE CASH-PAY RULE if its estimate",
    "  on paid person-months is negative and distinguishable from zero at",
    "  five percent, and DOES NOT if it is not; read for beta_L and tau,",
    "  pooled and women minus men. An estimate without a standard error",
    "  gets no verdict.",
    "  C2. The 2025 declaration tables are preliminary, and only their counts",
    "  have been validated, not their pay column. The 22-25 fits are therefore",
    "  run again on the panel ending December 2024, on all records and on",
    "  paid ones. C2 is reported beside C1 and no verdict rests on it: if the",
    "  paid estimate moves between the two panels by much more than the",
    "  all-records estimate does, read C1 from the panel ending 2024.",
    "  RA. THE DECLINE IS CONCENTRATED AT SMALL EMPLOYERS if tau under 100 is",
    "  negative and distinguishable from zero at five percent, tau at 100 or",
    "  more is not, and the two differ at five percent. Otherwise the cells",
    "  are reported and settle nothing.",
    f"  Rows on fewer than {FLOOR} employers are suppressed with their statistics.",
]


# ----------------------------------------------------------------------
# plumbing (as 104, 110 and 120)
# ----------------------------------------------------------------------

def _mod(fname: str, name: str):
    import importlib.util
    spec = importlib.util.spec_from_file_location(name, HERE / fname)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


# The check of what earlier trips left on the share, and its rebuild where
# a file is gone. Loaded once here so that the dry run can replace its pulls.
pre128 = _mod("128_preflight.py", "pre128")


def drain(mod, tag: str) -> None:
    for n in list(getattr(mod, "NOTES", [])):
        NOTES.append(f"{tag}: {n}")
    for f in list(getattr(mod, "FAILURES", [])):
        FAILURES.append(f"{tag}/{f}")
    for attr in ("NOTES", "FAILURES"):
        if hasattr(mod, attr):
            getattr(mod, attr).clear()


def load_modules():
    s82 = _mod("82_occupation_route.py", "s82")
    s82.OUT = OUT
    s61, s67, s74, s78, s80, l47, l70, j47 = s82.load_modules()
    s78.OUT, s78.CACHE = OUT, CACHE
    if s82.MAIN_LEVEL != "uniform3" or s82.MAIN_ARM != "backward" \
            or s82.FLOOR_MAIN != FLOOR:
        raise RuntimeError("82's primary arm is not the one the paper "
                           "reports; refusing to run.")
    if s78.POST_FROM != POST_FROM:
        raise RuntimeError(f"78's adoption date is {s78.POST_FROM}")
    if list(j47.INCUMBENT_BANDS) != OLDER:
        raise RuntimeError(f"47j's incumbent bands are {j47.INCUMBENT_BANDS}, "
                           f"not {OLDER}")
    return s82, s61, s67, s78, l47, l70, j47


def open_conn():
    """The driver string fails on the batch servers with IM002 (driver not
    found); the P1207 DSN works there (scripts 112 to 117, 124). Try the
    driver string first, fall back to the DSN, and log the route.
    Separated so the local dry run can replace it."""
    try:
        conn = mc.connect()
        NOTES.append("SQL connection: driver string")
        return conn
    except Exception as e:  # noqa: BLE001
        if "IM002" not in str(e):
            raise
        import pyodbc
        conn = pyodbc.connect("DSN=P1207")
        conn.timeout = 3600
        NOTES.append("SQL connection: DSN=P1207 (driver string gave IM002)")
        return conn


def period_of(ym: str) -> str:
    """The four periods of the paper, by month."""
    if ym <= "2022-03":
        return "reference"
    if ym <= "2022-11":
        return "tightening"
    if ym <= "2023-12":
        return "interim"
    return "later"


def tstat(c, s) -> float:
    return float(c / s) if s and s == s and s > 0 else float("nan")


# ----------------------------------------------------------------------
# SQL: 47L's and 67's counts with the two payment flags
# ----------------------------------------------------------------------

def probe_columns(conn) -> set:
    """The columns one declaration table actually has (104's probe). The
    cash-pay column must be there; the pension column is used only if it
    is, and the summary says which."""
    q = ("SELECT COLUMN_NAME FROM INFORMATION_SCHEMA.COLUMNS "
         f"WHERE TABLE_NAME = '{PROBE_TABLE}'")
    cols = set(pd.read_sql(q, conn)["COLUMN_NAME"].astype(str).str.upper())
    if PAY_COL not in cols:
        raise RuntimeError(f"{PROBE_TABLE} has no column {PAY_COL}; the "
                           f"columns found: {sorted(cols)[:40]}")
    return cols


def year_sql(year: int, cols: set) -> str:
    """One year of declarations collapsed to one row per employer, person
    and month (47L's unit: COUNT(DISTINCT person) there, one row here),
    then counted by employer, month, age band and sex, with the number of
    those persons who carry cash pay and the number without cash pay who
    carry an occupational-pension amount. Sex is '1', '2' or '0' when the
    registers hold no sex for the person: 47L counts such persons and 67
    does not, so both gates can be run on this one pull."""
    suffix, max_month = ("_def", 12) if year < 2025 else ("_prel", 6)
    pen = (f"CASE WHEN TRY_CAST(agi.{PENSION_COL} AS FLOAT) > 0 THEN 1 ELSE 0 END"
           if PENSION_COL in cols else "0")
    monthly = "\nUNION ALL\n".join(f"""
        SELECT agi.P1207_LOPNR_PEORGNR AS employer_id,
               agi.PERIOD AS period, agi.P1207_LOPNR_PERSONNR AS person_id,
               COALESCE(TRY_CAST(a.FodelseAr AS INT), TRY_CAST(b.FodelseAr AS INT),
                        TRY_CAST(c.FodelseAr AS INT)) AS fodelse,
               CASE WHEN LTRIM(RTRIM(COALESCE(a.Kon, b.Kon, c.Kon))) IN ('1', '2')
                    THEN LTRIM(RTRIM(COALESCE(a.Kon, b.Kon, c.Kon)))
                    ELSE '0' END AS gender,
               CASE WHEN TRY_CAST(agi.{PAY_COL} AS FLOAT) > 0 THEN 1 ELSE 0 END AS has_pay,
               {pen} AS has_pension
        FROM dbo.Arb_AGIIndivid{year}{m:02d}{suffix} agi
        LEFT JOIN dbo.Individ_2023 a ON agi.P1207_LOPNR_PERSONNR = a.P1207_LopNr_PersonNr
        LEFT JOIN dbo.Individ_2021 b ON agi.P1207_LOPNR_PERSONNR = b.P1207_LopNr_PersonNr
        LEFT JOIN dbo.Individ_2019 c ON agi.P1207_LOPNR_PERSONNR = c.P1207_LopNr_PersonNr
        """ for m in range(1, max_month + 1))
    band = """CASE WHEN age BETWEEN 22 AND 25 THEN '22-25'
                WHEN age BETWEEN 26 AND 30 THEN '26-30'
                WHEN age BETWEEN 31 AND 34 THEN '31-34'
                WHEN age BETWEEN 35 AND 40 THEN '35-40'
                WHEN age BETWEEN 41 AND 49 THEN '41-49'
                WHEN age BETWEEN 50 AND 69 THEN '50+' END"""
    return f"""
    WITH base AS ({monthly}),
    pm AS (
        SELECT employer_id, period, person_id, fodelse, gender,
               MAX(has_pay) AS has_pay, MAX(has_pension) AS has_pension
        FROM base WHERE fodelse IS NOT NULL
        GROUP BY employer_id, period, person_id, fodelse, gender
    ),
    aged AS (
        SELECT employer_id, period, gender, has_pay, has_pension,
               {year} - fodelse AS age
        FROM pm
    )
    SELECT employer_id,
           CONCAT(LEFT(period, 4), '-', RIGHT(period, 2)) AS year_month,
           {band} AS age_group,
           gender,
           COUNT(*) AS n_emp,
           SUM(has_pay) AS n_pay,
           SUM(CASE WHEN has_pay = 0 AND has_pension = 1 THEN 1 ELSE 0 END) AS n_nopay_pension
    FROM aged
    WHERE age BETWEEN 22 AND 69
    GROUP BY employer_id, period, {band}, gender
    """


def pull_year(year: int, conn, cols: set) -> pd.DataFrame:
    """Replaceable in the dry run."""
    return pd.read_sql(year_sql(year, cols), conn)


def relabel(col: pd.Series, f) -> pd.Series:
    """f applied to a column of month (or other) labels through its few
    distinct values: the same result as col.map(f), without touching
    eighty million strings."""
    return col.map({v: f(v) for v in col.unique()})


def load_pay(from_ym: str) -> pd.DataFrame:
    """The pay counts for the panel years, cut to from_ym ... PANEL_END. A
    year already cached is read; a missing year is pulled and cached at
    once, so a failure in a later year or a later part costs that year
    only. The three text keys are held as categories: this frame stays in
    memory while R fits (failure class 6), and as text it would be several
    times larger."""
    out, conn, cols = [], None, None
    try:
        for y in YEARS:
            cf = CACHE / f"P_counts_pay_sex_{y}.parquet"
            c = mc.read_cache(cf, require=PAY_COLS)
            if c is None:
                if conn is None:
                    conn = open_conn()
                    cols = probe_columns(conn)
                    NOTES.append(f"probed {PROBE_TABLE}: cash-pay column {PAY_COL} found; "
                                 f"pension column {PENSION_COL} "
                                 f"{'found' if PENSION_COL in cols else 'NOT FOUND (the counts of unpaid persons with a pension amount are stored as missing)'}")
                t = time.time()
                print(f"  pulling {y}{mc.mem_line(' | ')}")
                c = pull_year(y, conn, cols)[PAY_COLS]
                c["gender"] = c["gender"].astype(str).str.strip()
                for k in ("n_emp", "n_pay"):
                    c[k] = c[k].astype("int64")
                # Without the pension column nothing is known about pension
                # amounts: the count is stored as missing, never as zero, so
                # that a later run reading this cache cannot take it for data.
                c["n_nopay_pension"] = (c["n_nopay_pension"].astype("float64")
                                        if PENSION_COL in cols else np.nan)
                check_year(c, y)        # before caching: a wrong pull is never kept
                mc.write_cache(c, cf)
                NOTES.append(f"pulled and cached P_counts_pay_sex_{y}: {len(c):,} cells, "
                             f"{(time.time() - t) / 60:.1f} min")
                write_summary()
            else:
                print(f"  P_counts_pay_sex_{y}: read from the cache ({len(c):,} cells)")
            c = c[PAY_COLS]
            ym = c["year_month"].astype(str)
            out.append(c[(ym >= from_ym) & (ym <= PANEL_END)])
            del c, ym
    finally:
        if conn is not None:
            try:
                conn.close()
            except Exception:
                pass
    d = pd.concat(out, ignore_index=True)
    del out
    for k in ("year_month", "age_group", "gender"):
        d[k] = d[k].astype(str).str.strip().astype("category")
    gc.collect()
    bad = int((d["n_pay"] > d["n_emp"]).sum())
    if bad:
        raise RuntimeError(f"{bad} cells have more paid than counted persons; "
                           "the pull is not what it says")
    # Said on every run, also one that read every year from the cache.
    no_pen = sorted({str(v)[:4] for v in d.loc[d["n_nopay_pension"].isna(), "year_month"].unique()})
    NOTES.append("unpaid persons with a pension amount: counted in every year of the pull"
                 if not no_pen else
                 f"pension column {PENSION_COL} NOT FOUND when {', '.join(no_pen)} was pulled: the "
                 "counts of unpaid persons with a pension amount are missing there (not zero)")
    return d


def check_year(c: pd.DataFrame, year: int) -> None:
    """One pulled year against 47L's and 67's caches of the same year,
    before the pull is cached: by month and age band, and by month, age
    band and sex. The count gates below judge the whole panel; this check
    keeps a short or wrong pull from being stored and read again by a
    resubmission. A cache that is not on the share is skipped here: the
    count gates then stop the run and say which file is missing."""
    end = PANEL_END if year == YEARS[-1] else f"{year}-12"

    def keyed(d: pd.DataFrame, keys: list) -> pd.Series:
        d = d[d["year_month"].astype(str) <= end]
        return d.groupby([d[k].astype(str).str.strip() for k in keys])["n_emp"].sum()

    for fname, need, keys, part in (
            (f"L_counts_{year}.parquet", COUNT_COLS, ["year_month", "age_group"], c),
            (f"L_counts_sex_{year}.parquet", SEX_COLS, ["year_month", "age_group", "gender"],
             c[c["gender"].isin(["1", "2"])])):
        ref = mc.read_cache(CACHE / fname, require=need)
        if ref is None:
            continue
        # ZF: a reconciliation of two totals, not an outcome: a cell absent from one side is zero there.
        both = pd.concat([keyed(ref, keys).rename("cache"), keyed(part, keys).rename("pull")], axis=1).fillna(0)
        rel = ((both["pull"] - both["cache"]).abs() / both["cache"].clip(lower=1)).max()
        if not len(both) or rel > COUNT_TOL:
            raise GateFailed(f"the pull of {year} does not reproduce {fname} by {', '.join(keys)} "
                             f"(largest relative deviation {rel:.2e}); it was not cached")


def count_gates(pay: pd.DataFrame) -> None:
    """The counted person-months of this pull against the two caches the
    paper's panels are built from. Agreement proves the rule reproduced
    here is the paper's; a miss is a hard stop."""
    def compare(got: pd.Series, ref: pd.Series, label: str) -> None:
        # ZF: a reconciliation, not an outcome: a cell absent from one
        # source is zero in the comparison by definition.
        both = pd.concat([ref.rename("cache"), got.rename("this_run")], axis=1).fillna(0)
        both["rel"] = (both["this_run"] - both["cache"]).abs() / both["cache"].clip(lower=1)
        worst = float(both["rel"].max()) if len(both) else float("nan")
        bad = both[both["rel"] > COUNT_TOL]
        line = (f"COUNT GATE {label}: {len(both)} cells, {int(both['this_run'].sum()):,} "
                f"person-months this run against {int(both['cache'].sum()):,} in the cache, "
                f"largest relative deviation {worst:.2e} against {COUNT_TOL:.0e}: "
                f"{'pass' if not len(bad) and len(both) else 'MISS'}")
        GATES.append(line)
        print(f"  {line}")
        if len(bad) or not len(both):
            for idx, r in bad.head(12).iterrows():
                print(f"    {idx}: cache {int(r['cache']):,}, this run {int(r['this_run']):,}")
            raise GateFailed(line)

    per = relabel(pay["year_month"], period_of).astype(str)
    ref_p, ref_s = [], []
    for y in YEARS:
        c = mc.read_cache(CACHE / f"L_counts_{y}.parquet", require=COUNT_COLS)
        if c is None:
            raise GateFailed(f"L_counts_{y}.parquet is not on the share; the count gate cannot run")
        c = c[c["year_month"].astype(str) <= PANEL_END]
        ref_p.append(c.groupby([c["year_month"].astype(str).map(period_of),
                                c["age_group"].astype(str)])["n_emp"].sum())
        s = mc.read_cache(CACHE / f"L_counts_sex_{y}.parquet", require=SEX_COLS)
        if s is None:
            raise GateFailed(f"L_counts_sex_{y}.parquet is not on the share; the sex count gate cannot run")
        s = s[s["year_month"].astype(str) <= PANEL_END]
        ref_s.append(s.groupby([s["year_month"].astype(str).map(period_of),
                                s["age_group"].astype(str),
                                s["gender"].astype(str).str.strip()])["n_emp"].sum())
    compare(pay.groupby([per, pay["age_group"].astype(str)])["n_emp"].sum(),
            pd.concat(ref_p).groupby(level=[0, 1]).sum(), "pooled (47L's L_counts)")
    known = pay["gender"].isin(["1", "2"])
    compare(pay[known].groupby([per[known], pay.loc[known, "age_group"].astype(str),
                                pay.loc[known, "gender"].astype(str)])["n_emp"].sum(),
            pd.concat(ref_s).groupby(level=[0, 1, 2]).sum(), "by sex (67's L_counts_sex)")
    unknown = int(pay.loc[~pay["gender"].isin(["1", "2"]), "n_emp"].sum())
    NOTES.append(f"counted person-months without a sex in the registers: {unknown:,} "
                 f"({unknown / max(int(pay['n_emp'].sum()), 1):.4%}); in the pooled counts, "
                 "not in the sex counts, as in the paper")


def pooled_counts(pay: pd.DataFrame, value: str, end: str = PANEL_END) -> pd.DataFrame:
    """Employer x month x band counts in the schema 61's skeleton reads.
    Cells whose value is zero are dropped first: an employer 'holds' a band
    under the cash-pay rule only if it has a paid person-month in it.
    `end` is the last month kept (the panel of part C stops in 2024)."""
    d = (pay.groupby(["employer_id", "year_month", "age_group"], observed=True)[value]
         .sum().reset_index().rename(columns={value: "n_emp"}))
    d = d[d["n_emp"] > 0].copy()
    for k in ("year_month", "age_group"):          # the skeleton builders compare text
        d[k] = d[k].astype(str)
    return d[d["year_month"] <= end].copy() if end < PANEL_END else d


def sex_counts(pay: pd.DataFrame, value: str, end: str = PANEL_END) -> pd.DataFrame:
    d = pay[pay["gender"].isin(["1", "2"])]
    d = (d.groupby(["employer_id", "year_month", "age_group", "gender"], observed=True)[value]
         .sum().reset_index().rename(columns={value: "n_emp"}))
    d = d[d["n_emp"] > 0].copy()
    for k in ("year_month", "age_group", "gender"):
        d[k] = d[k].astype(str)
    return d[d["year_month"] <= end].copy() if end < PANEL_END else d


# ----------------------------------------------------------------------
# fits and their rows
# ----------------------------------------------------------------------

def fit(b: pd.DataFrame, tag: str, terms: list, fes: tuple):
    """One Poisson fit; (coefficients by term, clustered vcov or None).
    Both ways a fit fails are caught: R dies (no output) or R writes a
    table whose every coefficient is NA. A failure is recorded and returns
    (None, None): a missing row is a missing fit, never a zero."""
    print(f"    {tag}: {len(b):,} rows, {b['employer_id'].nunique():,} firms, "
          f"{len(terms)} terms{mc.mem_line(' | ')}")
    t = time.time()
    try:
        for stale in (f"_rout_multi_s126_{tag}.csv", f"_rout_multi_s126_{tag}_vcov.csv"):
            try:
                (mc._r_workdir(OUT) / stale).unlink(missing_ok=True)
            except Exception:
                pass
        (OUT / f"vcov_s126_{tag}.csv").unlink(missing_ok=True)
        r = mc.run_fepois_multi(b, OUT, tag=f"s126_{tag}", terms=terms, fes=fes,
                                cluster="employer_id")
    except BaseException as ex:
        print(f"    {tag} FAILED: {type(ex).__name__}: {ex}")
        traceback.print_exc()
        r = pd.DataFrame()
    if not r.empty and ("coef" not in r.columns or r["coef"].isna().all()):
        print(f"    {tag}: R returned no coefficient (every one is NA); read the "
              f"_rerr_ file for {tag}")
        r = pd.DataFrame()
    if r.empty:
        FAILURES.append(f"fit {tag}")
        print(f"    {tag}: FAILED, recorded and skipped")
        return None, None
    g = r.set_index("term")
    v = None
    if "vcov" in r.attrs and Path(r.attrs["vcov"]).exists():
        v = pd.read_csv(r.attrs["vcov"]).set_index("term")
    else:
        NOTES.append(f"{tag}: no covariance file; sums carry no standard error")
    print(f"    {tag}: done in {(time.time() - t) / 60:.1f} min")
    return g, v


def n_obs_of(g) -> int:
    x = g["n_obs"].max() if g is not None and "n_obs" in g.columns else float("nan")
    return int(x) if x == x else -1


def lincomb(g, v, weights: dict) -> tuple:
    """sum(w_i b_i) and its SE from the clustered covariance. A term that is
    not in the fit makes the whole combination missing."""
    if g is None or any(k not in g.index or g.loc[k, "coef"] != g.loc[k, "coef"]
                        for k in weights):
        return np.nan, np.nan
    c = float(sum(w * float(g.loc[k, "coef"]) for k, w in weights.items()))
    if v is None or any(k not in v.index or k not in v.columns for k in weights):
        return c, np.nan
    var = sum(wa * wb * float(v.loc[a, b_]) for a, wa in weights.items()
              for b_, wb in weights.items())
    return c, (float(np.sqrt(var)) if var > 0 else np.nan)


def floored(rows: list) -> pd.DataFrame:
    df = pd.DataFrame(rows)
    if df.empty:
        return df
    small = df["n_firms"] < FLOOR
    if small.any():
        df.loc[small, ["coef", "se", "t", "n_obs", "n_firms"]] = np.nan
    return df


def save() -> None:
    floored(ROWS).to_csv(OUT / "cash_pay_and_size.csv", index=False)


def record(g, v, spec: str, band: str, records: str, size: str, n_firms: int,
           by_sex: bool, gated: bool) -> dict:
    """Every quantity of one fit as rows; returns {(group, quantity): (coef, se)}.
    spec names the step (P0, C1, ...); records is 'all' or 'paid'; size is
    'all', 'under 100' or '100 or more'."""
    out = {}
    if g is None:
        return out
    n_obs = n_obs_of(g)
    groups = WHO if by_sex else {"pooled": lambda t: {t: 1}}
    for name, w in groups.items():
        for qty, combo in COMBOS.items():
            weights: dict = {}
            for term, sign in combo:
                for k, wk in w(term).items():
                    weights[k] = weights.get(k, 0) + sign * wk
            c, s = lincomb(g, v, weights)
            ROWS.append({"spec": spec, "young_band": band, "records": records,
                         "size": size, "group": name, "quantity": qty,
                         "gate": "pending" if gated else "no gate",
                         "coef": c, "se": s, "t": tstat(c, s),
                         "n_obs": n_obs, "n_firms": n_firms})
            out[(name, qty)] = (c, s)
    save()
    return out


def gate(label: str, got: dict, want: dict, spec: str, band: str) -> None:
    """Coefficient AND SE within GATE_TOL on every key; prints the
    arithmetic either way, marks the gated rows pass or MISS in the export,
    and raises GateFailed on a miss."""
    bad = []
    for key, (wc, ws) in want.items():
        c, s = got.get(key, (np.nan, np.nan))
        ok = (c == c and s == s and abs(c - wc) <= GATE_TOL and abs(s - ws) <= GATE_TOL)
        line = (f"{label} {key}: this run {c:+.4f} ({s:.4f}), wanted {wc:+.4f} "
                f"({ws:.4f}), |diff| {abs(c - wc):.4f} and {abs(s - ws):.4f} "
                f"against {GATE_TOL}: {'pass' if ok else 'MISS'}")
        GATES.append(line)
        print(f"  GATE {line}")
        if not ok:
            bad.append(line)
    for r in ROWS:
        if r["spec"] == spec and r["young_band"] == band and r["gate"] == "pending":
            r["gate"] = "MISS" if bad else "pass"
    save()
    if bad:
        raise GateFailed("; ".join(bad))


def guarded(part: str, fn, *a, **kw):
    """Run one piece; a failure is recorded and the lane goes on. A gate
    failure is the exception: it stops the part."""
    try:
        return fn(*a, **kw)
    except GateFailed:
        raise
    except BaseException as ex:
        print(f"  {part} FAILED: {type(ex).__name__}: {ex}")
        traceback.print_exc()
        FAILURES.append(f"{part}: {type(ex).__name__}: {str(ex)[:160]}")
        return None
    finally:
        save()
        write_summary()


# ----------------------------------------------------------------------
# panels
# ----------------------------------------------------------------------

def pooled_panel(counts: pd.DataFrame, band: str, expo, s61, s78, j47):
    skel = s61.build_skeleton(counts, band, j47)
    b = s78.with_exposure(skel, expo)
    del skel
    gc.collect()
    if b.empty:
        raise RuntimeError(f"{band}: the panel is empty")
    return s78.eq2_terms(b)


def sex_panel(counts: pd.DataFrame, expo, s67, s78, j47):
    skel = s67.build_skeleton_sex(counts, BAND_MAIN, j47, "n_emp")
    b = s78.with_exposure(skel, expo)
    del skel
    gc.collect()
    if b.empty:
        raise RuntimeError("the sex panel is empty")
    return s78.gender_eq2_terms(b)


def restrict(b: pd.DataFrame, emp: set) -> pd.DataFrame:
    """A built panel cut to a set of employers. The integer fixed-effect
    keys stay valid: they are unique per employer, month and band."""
    return b[b["employer_id"].isin(emp)].copy()


# ----------------------------------------------------------------------
# LV: head counts with and without the cash-pay rule
# ----------------------------------------------------------------------

VALS = ["n_emp", "n_pay", "n_nopay_pension"]
AGE_GROUPS = {"22-25": ["22-25"], "26-30": ["26-30"],
              "31-49": ["31-34", "35-40", "41-49"], "50-69": ["50+"],
              "31-69": OLDER}


DERIVED = ["unpaid", "other"]     # counted minus paid; that minus unpaid-with-pension
HELP = [f"{p}_{c}" for p in ("mx", "ne") for c in VALS + DERIVED] + DERIVED


def blank_small(t: pd.DataFrame, key: str) -> pd.DataFrame:
    """The disclosure rule of the head-count tables, on one table whose rows
    are key x group x age group. The published counts are person-MONTHS, so
    a floor on the sum would not be a floor on persons: six person-months
    can be two persons for three months. Two floors are therefore applied
    to every count, and to the two differences that published counts give
    by subtraction (counted minus paid, and that minus unpaid-with-pension):
      persons    the count in its largest single month (mx_) is at least
                 FLOOR, so at least that many different persons are in the
                 cell;
      employers  at least FLOOR employers have such a person in the cell
                 (ne_).
    A count that fails either floor is blanked; if a difference fails, one
    of the counts that give it is blanked. A zero is published: it says
    that nobody is in the cell. A hand-made table without the helper
    columns is read as one month (the test uses this)."""
    t = t.copy()
    for c in VALS:
        t[c] = t[c].astype(float)
    if "unpaid" not in t:
        t["unpaid"] = t["n_emp"] - t["n_pay"]
    if "other" not in t:
        t["other"] = t["unpaid"] - t["n_nopay_pension"]

    def small(c: str) -> pd.Series:
        mx = t[f"mx_{c}"] if f"mx_{c}" in t else t[c]
        ne = t[f"ne_{c}"] if f"ne_{c}" in t else t["n_employers"]
        return (t[c] > 0) & ((mx < FLOOR) | ~(ne >= FLOOR))

    thin = ~(t["n_employers"] >= FLOOR)
    hide_pay = small("n_pay") | small("unpaid")
    hide_pen = small("n_nopay_pension") | small("other")
    hide_row = thin | small("n_emp")
    t.loc[hide_pay, "n_pay"] = np.nan
    t.loc[hide_pen, "n_nopay_pension"] = np.nan
    t.loc[hide_row, VALS] = np.nan
    t.loc[thin, "n_employers"] = np.nan
    return same_in_trio(t, key)


def same_in_trio(t: pd.DataFrame, key: str) -> pd.DataFrame:
    """31-69 is the sum of 31-49 and 50-69: a value blanked in one of the
    three is blanked in all three, so that it cannot be had by subtraction."""
    trio = t["age_group"].isin(["31-49", "50-69", "31-69"])
    for c in VALS + ["n_employers"]:
        holes = t[trio & t[c].isna()][[key, "group"]].drop_duplicates()
        if len(holes):
            m = t[[key, "group"]].merge(holes.assign(_h=1), on=[key, "group"], how="left")["_h"].notna().to_numpy()
            t.loc[trio & m, c] = np.nan
    return t


def slice_of(ym: str) -> str:
    """The time cell of the finer head-count table: the calendar quarter,
    except that the last quarter of 2022 is two cells, because the interim
    period starts in December 2022. Every cell then lies inside one period
    and every period is a whole number of cells, so that nothing but a
    published or blanked cell can be had by subtracting one table from the
    other (with whole quarters, December 2022 alone could be)."""
    q = f"{ym[:4]}Q{(int(ym[5:7]) - 1) // 3 + 1}"
    if q == "2022Q4":
        return "2022Q4 (Oct-Nov)" if ym <= "2022-11" else "2022Q4 (Dec)"
    return q


def second_blank(tq: pd.DataFrame, true: pd.DataFrame, period_of_slice: dict) -> pd.DataFrame:
    """Complementary blanking of the finer table. The period table
    publishes the total of each period, so the blank cells of a period are
    known in sum. That sum must rest on at least two cells and be at least
    twice the floor; while it does not, the smallest published cell of the
    period is blanked too. `true` is the same table before any blanking
    (same row order). Repeated with the three-age-group rule until nothing
    changes."""
    t = tq.copy()
    t["_run"] = t["quarter"].map(period_of_slice)
    keys = ["_run", "group", "age_group"]
    for _ in range(200):
        before = int(t[VALS].isna().sum().sum())
        for c in VALS:
            known = true[c].notna()
            blank = t[c].isna() & known
            n_blank = blank.groupby([t[k] for k in keys]).transform("sum")
            s_blank = true[c].where(blank, 0.0).groupby([t[k] for k in keys]).transform("sum")
            short = (n_blank > 0) & ((n_blank < 2) | (s_blank < 2 * FLOOR))
            cand = t[short & t[c].notna()]
            if len(cand):
                t.loc[cand.groupby(keys)[c].idxmin(), c] = np.nan
        t = same_in_trio(t, "quarter")
        if int(t[VALS].isna().sum().sum()) == before:
            break
    return t.drop(columns="_run")


def levels(pay: pd.DataFrame, employers: pd.DataFrame) -> None:
    """Person-months on the paper's employers (the 22-25 panel of Table 1)
    by quarter and by period, exposure group and age group: all counted,
    paid, and unpaid with a pension amount. `employers` holds employer_id
    and high (1 = top quartile). Sums over employers; the number of
    employers with a counted person-month is beside every row."""
    # Collapsed over sex first: the levels are not split by sex. min_count=1:
    # a pension count that is missing (column absent at the pull) stays
    # missing and is never read as zero.
    d = (pay.groupby(["employer_id", "year_month", "age_group"], observed=True)[VALS]
         .sum(min_count=1).reset_index())
    d = d.merge(employers, on="employer_id", how="inner")
    d["year_month"] = d["year_month"].astype(str)
    d["age_group"] = d["age_group"].astype(str)
    d["group"] = np.where(d["high"] == 1, "top", "rest")
    d["quarter"] = relabel(d["year_month"], slice_of)
    d["period"] = relabel(d["year_month"], period_of)
    # January to June of each year: the 2025 tables hold these months only,
    # so the share with cash pay is compared like for like across years.
    d["half"] = relabel(d["year_month"], lambda ym: f"{ym[:4]}H{1 if ym[5:7] <= '06' else 2}")
    d["year"] = relabel(d["year_month"], lambda ym: ym[:4])
    d["unpaid"] = d["n_emp"] - d["n_pay"]
    d["other"] = d["unpaid"] - d["n_nopay_pension"]
    months_in = d.groupby("period")["year_month"].nunique()
    cols = VALS + DERIVED

    def raw(key: str) -> pd.DataFrame:
        """Sums with the helper columns of the two floors, nothing blanked."""
        frames = []
        for ag, bands in AGE_GROUPS.items():
            x = d[d["age_group"].isin(bands)]
            g = x.groupby([key, "group"], observed=True)
            t = g[cols].sum(min_count=1)
            # A sum over months of which some have no pension count would be
            # a partial sum: it is missing instead.
            gap = x["n_nopay_pension"].isna().groupby([x[key], x["group"]]).any()
            t.loc[gap.reindex(t.index).fillna(False).to_numpy(), ["n_nopay_pension", "other"]] = np.nan
            t["n_employers"] = x[x["n_emp"] > 0].groupby([key, "group"], observed=True)["employer_id"].nunique()
            monthly = x.groupby([key, "group", "year_month"], observed=True)[cols].sum(min_count=1)
            mx = monthly.groupby(level=[0, 1]).max()
            for c in cols:
                t[f"mx_{c}"] = mx[c]
                t[f"ne_{c}"] = (x[x[c] > 0].groupby([key, "group"], observed=True)["employer_id"].nunique()
                                .reindex(t.index).fillna(0))     # ZF: a count of employers; none is zero
            t = t.reset_index()
            t.insert(2, "age_group", ag)
            frames.append(t)
        return pd.concat(frames, ignore_index=True)

    def table(key: str) -> pd.DataFrame:
        return blank_small(raw(key), key)

    def finish(t: pd.DataFrame) -> pd.DataFrame:
        t = t.drop(columns=[c for c in HELP if c in t.columns])
        t["share_paid"] = t["n_pay"] / t["n_emp"]
        return t

    true_q = raw("quarter")
    tq0 = blank_small(true_q, "quarter")
    in_period = {slice_of(ym): period_of(ym) for ym in sorted(d["year_month"].unique())}
    tq = second_blank(tq0, true_q, in_period)
    # Blanked values only: a pension count that was never there is not one.
    known = true_q[VALS].notna()
    first = int((tq0[VALS].isna() & known).sum().sum())
    extra = int((tq[VALS].isna() & known).sum().sum()) - first
    NOTES.append(f"quarterly head counts: {first} values blank under the "
                 f"employer and person floors, {extra} more so that none can be had by subtraction "
                 "from the period table")
    finish(tq).to_csv(OUT / "levels_pay_quarterly.csv", index=False)
    tp = finish(table("period"))
    tp["months"] = tp["period"].map(months_in)
    tp.to_csv(OUT / "levels_pay_period.csv", index=False)

    # The summary's arithmetic: the change in mean monthly person-months from
    # the reference to the later period, top minus rest, in log points, on
    # all records and on paid ones. A cell under the floor is NaN and makes
    # its line read n/a.
    LEVEL_LINES.clear()
    ix = tp.set_index(["period", "group", "age_group"])

    def dlog(col: str, grp: str, ag: str, a: str, b: str) -> float:
        try:
            xa = ix.loc[(a, grp, ag), col] / ix.loc[(a, grp, ag), "months"]
            xb = ix.loc[(b, grp, ag), col] / ix.loc[(b, grp, ag), "months"]
            return float(100 * np.log(xa / xb)) if xa > 0 and xb > 0 else float("nan")
        except KeyError:
            return float("nan")

    for a, b, lab in (("later", "reference", "later against reference"),
                      ("later", "interim", "later against interim")):
        LEVEL_LINES.append(f"  {lab}, mean monthly person-months, log points x 100 "
                           "(top | rest | top minus rest):")
        for ag in ("22-25", "31-49", "50-69", "31-69"):
            cells = []
            for col, cl in (("n_emp", "all records"), ("n_pay", "paid")):
                t_, r_ = dlog(col, "top", ag, a, b), dlog(col, "rest", ag, a, b)
                cells.append(f"{cl} {t_:+.2f} | {r_:+.2f} | {t_ - r_:+.2f}")
            LEVEL_LINES.append(f"    {ag:<6} " + "   ".join(cells))

    # Shares from tables that went through the same floors as the exports.
    def share_lines(tab: pd.DataFrame, key: str, keep, ages: tuple) -> None:
        sx = tab.set_index([key, "group", "age_group"])["share_paid"]
        for k in sorted(v for v in tab[key].unique() if keep(v)):
            cells = []
            for ag in ages:
                top, rest = sx.get((k, "top", ag), np.nan), sx.get((k, "rest", ag), np.nan)
                cells.append(f"{ag} {top:.4f} | {rest:.4f} | {top - rest:+.4f}")
            LEVEL_LINES.append(f"    {k}: " + "   ".join(cells))

    LEVEL_LINES.append("  share of counted person-months with cash pay, by year (top | rest | top minus rest):")
    share_lines(finish(table("year")), "year", lambda v: True, ("50-69",))
    LEVEL_LINES.append("  the same share in January to June of each year (2025 is preliminary; a fall in")
    LEVEL_LINES.append("  2025H1 against 2024H1 that differs by group is not season: then read C2):")
    share_lines(finish(table("half")), "half", lambda v: v.endswith("H1"), ("22-25", "31-69"))


# ----------------------------------------------------------------------
# size classes
# ----------------------------------------------------------------------

def size_classes(employers: pd.DataFrame, l47) -> pd.DataFrame:
    """Each employer of the paper's 22-25 panel with its 2019 size class.
    Size is the mean number of counted persons aged 22 to 69 over the
    months of 2019 in which the employer has a counted person-month. A
    month without one is left out of the mean and not read as zero: an
    employer that started in July 2019 is as large as its July-to-December
    head count says. An employer with no 2019 count is 'no 2019 count': it
    is counted, kept out of both classes and never given a size of zero."""
    cf = CACHE / f"L_counts_{SIZE_YEAR}.parquet"
    c = mc.read_cache(cf, require=COUNT_COLS)
    if c is None:
        print(f"  L_counts_{SIZE_YEAR} is not on the share: pulling through 47L's query")
        conn = open_conn()
        try:
            c = l47.q_counts(SIZE_YEAR, conn)[COUNT_COLS]
        finally:
            try:
                conn.close()
            except Exception:
                pass
        mc.write_cache(c, cf)
        NOTES.append(f"pulled and cached L_counts_{SIZE_YEAR}: {len(c):,} cells")
    by_month = c.groupby(["employer_id", "year_month"])["n_emp"].sum()
    size = by_month.groupby(level=0).mean().rename("size_2019")
    del by_month
    e = employers.merge(size, on="employer_id", how="left")
    e["size_class"] = np.where(e["size_2019"].isna(), "no 2019 count",
                               np.where(e["size_2019"] < SIZE_CUT, SIZE_CLASSES[0],
                                        SIZE_CLASSES[1]))
    # min_count=1: a class whose employers have no 2019 count has no total,
    # not a total of zero.
    t = (e.groupby(["size_class", "high"])
         .agg(n_employers=("employer_id", "size"),
              persons_2019=("size_2019", lambda s: s.sum(min_count=1)))
         .reset_index())
    t["group"] = np.where(t["high"] == 1, "top", "rest")
    t = t.drop(columns="high")
    small = t["n_employers"] < FLOOR
    if small.any():
        t.loc[small, ["n_employers", "persons_2019"]] = np.nan
    t.to_csv(OUT / "size_classes.csv", index=False)
    for _, r in t.iterrows():
        NOTES.append(f"size class {r['size_class']}, {r['group']}: "
                     f"{r['n_employers']:,.0f} employers, {r['persons_2019']:,.0f} counted persons aged 22-69 in 2019"
                     if r["n_employers"] == r["n_employers"] else
                     f"size class {r['size_class']}, {r['group']}: under the floor")
    return e[["employer_id", "size_class"]]


# ----------------------------------------------------------------------
# the parts
# ----------------------------------------------------------------------

STATE: dict = {}      # what a later part needs from an earlier one


def part_p(pay, expo, s61, s78, j47, l47) -> None:
    print(f"\n  P0 at {BAND_MAIN}: the paper's panel on all records (the gate)")
    b, terms = pooled_panel(pooled_counts(pay, "n_emp"), BAND_MAIN, expo, s61, s78, j47)
    emp = b[["employer_id", "high"]].drop_duplicates()
    g, v = fit(b, "p_gate_22_25", terms, j47.FES)
    d = record(g, v, "P0", BAND_MAIN, "all", "all", len(emp), False, True)
    gate(f"P0 {BAND_MAIN}", {k: d.get(("pooled", k), (np.nan, np.nan)) for k in GATE_P[BAND_MAIN]},
         GATE_P[BAND_MAIN], "P0", BAND_MAIN)
    STATE["employers"] = emp
    STATE["p_gate"] = True
    write_summary()

    print("\n  LV: head counts on the paper's employers, all records and paid")
    guarded("LV", levels, pay, emp)

    if "A" in PARTS:
        def _classes():
            STATE["classes"] = size_classes(emp, l47)
        guarded("size classes", _classes)
        cl = STATE.get("classes")
        if cl is not None:
            for sc in SIZE_CLASSES:
                def _a(sc=sc):
                    # Rebuilt, not held through the fits of part S: a rebuild
                    # costs minutes and keeps one panel in memory at a time.
                    bb, tt = pooled_panel(pooled_counts(pay, "n_emp"), BAND_MAIN, expo,
                                          s61, s78, j47)
                    bs = restrict(bb, set(cl.loc[cl["size_class"] == sc, "employer_id"]))
                    del bb
                    gc.collect()
                    if bs.empty:
                        raise RuntimeError(f"no employer in size class {sc}")
                    tag = "p_size_" + ("small" if sc == SIZE_CLASSES[0] else "large")
                    g_, v_ = fit(bs, tag, tt, j47.FES)
                    record(g_, v_, "A", BAND_MAIN, "all", sc, int(bs["employer_id"].nunique()),
                           False, False)
                # The size fits run in part A, after the cash-pay fits of P
                # and S: the order of the lane is the order of importance.
                STATE.setdefault("size_jobs", []).append((f"A pooled {sc}", _a))
    del b
    gc.collect()

    print(f"\n  C1 at {BAND_MAIN}: the same design on PAID person-months")
    def _c1():
        bp, tp = pooled_panel(pooled_counts(pay, "n_pay"), BAND_MAIN, expo, s61, s78, j47)
        n = int(bp["employer_id"].nunique())
        NOTES.append(f"C1 {BAND_MAIN}: {n:,} employers hold the young band and an older band "
                     f"on paid person-months, of {len(emp):,} on all records")
        g_, v_ = fit(bp, "p_paid_22_25", tp, j47.FES)
        record(g_, v_, "C1", BAND_MAIN, "paid", "all", n, False, False)
    guarded(f"C1 {BAND_MAIN}", _c1)


def part_s(pay, expo, s67, s78, j47) -> None:
    print(f"\n  S0 at {BAND_MAIN}: the sex panel on all records (the gate)")
    b, terms = sex_panel(sex_counts(pay, "n_emp"), expo, s67, s78, j47)
    n = int(b["employer_id"].nunique())
    g, v = fit(b, "s_gate_22_25", terms, j47.FES)
    d = record(g, v, "S0", BAND_MAIN, "all", "all", n, True, True)
    gate("S0 female differential",
         {k: d.get(("women minus men", k), (np.nan, np.nan)) for k in GATE_S}, GATE_S,
         "S0", BAND_MAIN)
    STATE["s_gate"] = True
    write_summary()
    cl = STATE.get("classes")
    if "A" in PARTS and cl is not None:
        for sc in SIZE_CLASSES:
            def _a(sc=sc):
                # Rebuilt, not held: two sex panels in memory while R fits is
                # the memory failure class, and a rebuild costs minutes.
                bb, tt = sex_panel(sex_counts(pay, "n_emp"), expo, s67, s78, j47)
                bs = restrict(bb, set(cl.loc[cl["size_class"] == sc, "employer_id"]))
                del bb
                gc.collect()
                if bs.empty:
                    raise RuntimeError(f"no employer in size class {sc}")
                tag = "s_size_" + ("small" if sc == SIZE_CLASSES[0] else "large")
                g_, v_ = fit(bs, tag, tt, j47.FES)
                record(g_, v_, "A", BAND_MAIN, "all", sc, int(bs["employer_id"].nunique()),
                       True, False)
            STATE.setdefault("size_jobs", []).append((f"A by sex {sc}", _a))
    del b
    gc.collect()

    print(f"\n  C1 by sex at {BAND_MAIN}: the same design on PAID person-months")
    def _c1():
        bp, tp = sex_panel(sex_counts(pay, "n_pay"), expo, s67, s78, j47)
        n_ = int(bp["employer_id"].nunique())
        g_, v_ = fit(bp, "s_paid_22_25", tp, j47.FES)
        record(g_, v_, "C1", BAND_MAIN, "paid", "all", n_, True, False)
    guarded("C1 by sex", _c1)


def part_c(pay, expo, s61, s67, s78, j47) -> None:
    """C2: the 22-25 fits on the panel ending December 2024, on all records
    and on paid ones, pooled and by sex. The 2025 months come from the
    preliminary tables; their counts were validated against the paper's
    (47L's gates), their pay column was not. If cash pay is reported late in
    the preliminary months, the paid counts of 2025 are too low, and they
    sit in the later period of every C1 fit. C2 shows what C1 owes to them.
    Each fit is guarded: one that fails costs its own rows. A pair runs
    only if the gate of its panel passed in this run: without the gate,
    nothing built the same way is quotable."""
    for key, what in (("p_gate", "pooled"), ("s_gate", "by sex")):
        if not STATE.get(key):
            NOTES.append(f"C2 {what}: not run (the gate of that panel did not pass in this run)")
    for value, records in (("n_emp", "all"), ("n_pay", "paid")):
        if not STATE.get("p_gate"):
            break
        def _pooled(value=value, records=records):
            b, terms = pooled_panel(pooled_counts(pay, value, END_DEF), BAND_MAIN, expo, s61, s78, j47)
            n = int(b["employer_id"].nunique())
            g, v = fit(b, f"p_{records}_to2024", terms, j47.FES)
            record(g, v, "C2", BAND_MAIN, records, "all", n, False, False)
        print(f"\n  C2 at {BAND_MAIN}, {records} records, panel to {END_DEF}")
        guarded(f"C2 pooled {records}", _pooled)
    for value, records in (("n_emp", "all"), ("n_pay", "paid")):
        if not STATE.get("s_gate"):
            break
        def _sex(value=value, records=records):
            b, terms = sex_panel(sex_counts(pay, value, END_DEF), expo, s67, s78, j47)
            n = int(b["employer_id"].nunique())
            g, v = fit(b, f"s_{records}_to2024", terms, j47.FES)
            record(g, v, "C2", BAND_MAIN, records, "all", n, True, False)
        print(f"\n  C2 by sex at {BAND_MAIN}, {records} records, panel to {END_DEF}")
        guarded(f"C2 by sex {records}", _sex)


def part_a() -> None:
    jobs = STATE.get("size_jobs", [])
    if not jobs:
        NOTES.append("part A: no size fit was prepared (part P did not reach the size classes)")
        return
    for label, fn in jobs:
        print(f"\n  {label}")
        guarded(label, fn)


def part_b(pay, expo, s61, s78, j47) -> None:
    print(f"\n  B0 at {BAND_B}: the paper's panel on all records (the gate)")
    b, terms = pooled_panel(pooled_counts(pay, "n_emp"), BAND_B, expo, s61, s78, j47)
    n = int(b["employer_id"].nunique())
    g, v = fit(b, "p_gate_26_30", terms, j47.FES)
    del b
    gc.collect()
    d = record(g, v, "P0", BAND_B, "all", "all", n, False, True)
    gate(f"P0 {BAND_B}", {k: d.get(("pooled", k), (np.nan, np.nan)) for k in GATE_P[BAND_B]},
         GATE_P[BAND_B], "P0", BAND_B)
    write_summary()

    print(f"\n  C1 at {BAND_B}: the same design on PAID person-months")
    def _c1():
        bp, tp = pooled_panel(pooled_counts(pay, "n_pay"), BAND_B, expo, s61, s78, j47)
        n_ = int(bp["employer_id"].nunique())
        g_, v_ = fit(bp, "p_paid_26_30", tp, j47.FES)
        record(g_, v_, "C1", BAND_B, "paid", "all", n_, False, False)
    guarded(f"C1 {BAND_B}", _c1)


# ----------------------------------------------------------------------
# summary
# ----------------------------------------------------------------------

def pct(c) -> str:
    return f"{100 * (np.exp(c) - 1):+.1f}%" if c == c else "n/a"


def fmt(c, s) -> str:
    if c != c:
        return "missing"
    return f"{c:+.4f} ({s:.4f}) {pct(c)}" if s == s else f"{c:+.4f} (no SE) {pct(c)}"


def sig_neg(c, s) -> bool:
    return c == c and s == s and s > 0 and c / s < -SIG5


def rc_verdict(c, s) -> str:
    """The RC line of one paid estimate. No standard error, no verdict."""
    if s != s:
        return "no verdict (the estimate has no standard error)"
    return ("SURVIVES the cash-pay rule" if sig_neg(c, s) else
            "DOES NOT SURVIVE the cash-pay rule (not negative and distinguishable "
            "from zero at five percent)")


def get(spec, band, records, size, group, q) -> tuple:
    for r in floored(ROWS).to_dict("records"):
        if (r["spec"], r["young_band"], r["records"], r["size"], r["group"],
                r["quantity"]) == (spec, band, records, size, group, q):
            if r["gate"] == "MISS":
                return np.nan, np.nan
            return r["coef"], r["se"]
    return np.nan, np.nan


def write_summary() -> None:
    L = ["=" * 70, f"126: CASH PAY AND EMPLOYER SIZE (LANE 61), parts {PARTS} -> {OUT.name}",
         f"  {'FINISHED' if FINISHED else 'IN PROGRESS'} after "
         f"{(time.time() - T0) / 60:.1f} min", "=" * 70, ""]
    if not FINISHED:
        # The lane runner reads this file as "the stage is done" unless it
        # carries a FAILED line. A job killed in the middle of a fit must
        # therefore leave one at the top, or a resubmission would skip it.
        L += ["FAILED: run not finished (this line goes when the run ends; if you",
              "read it after the job has stopped, the job was killed)", ""]
    L += READ_RULES + ["", "GATES:"] + [f"  {x}" for x in GATES] + [""]

    QS = (("later_vs_reference", "beta_L (later vs months before the rate rise)"),
          ("tau", "tau (later vs interim)"))
    L += ["C. THE CASH-PAY RULE: all records (the paper) | paid person-months"]
    for band, spec0 in ((BAND_MAIN, "P0"), (BAND_B, "P0")):
        for q, ql in QS:
            a, p = get(spec0, band, "all", "all", "pooled", q), get("C1", band, "paid", "all", "pooled", q)
            L.append(f"  {band} pooled  {ql:<46} {fmt(*a):<30} | {fmt(*p)}")
            if band == BAND_MAIN and p[0] == p[0]:
                L.append(f"      RC: {ql.split(' (')[0]} pooled " + rc_verdict(*p))
    for grp in ("young women", "young men", "women minus men"):
        for q, ql in QS:
            a, p = get("S0", BAND_MAIN, "all", "all", grp, q), get("C1", BAND_MAIN, "paid", "all", grp, q)
            L.append(f"  {BAND_MAIN} {grp:<16} {ql:<38} {fmt(*a):<30} | {fmt(*p)}")
            if grp == "women minus men" and p[0] == p[0]:
                L.append(f"      RC: {ql.split(' (')[0]} women minus men " + rc_verdict(*p))
    L += ["", f"C2. THE SAME FITS ON THE PANEL ENDING {END_DEF} (no preliminary month): "
              "all records | paid person-months"]
    for grp in ("pooled", "young women", "young men", "women minus men"):
        for q, ql in QS:
            a, p = get("C2", BAND_MAIN, "all", "all", grp, q), get("C2", BAND_MAIN, "paid", "all", grp, q)
            L.append(f"  {BAND_MAIN} {grp:<16} {ql:<46} {fmt(*a):<30} | {fmt(*p)}")
    L += ["", "LV. HEAD COUNTS ON THE PAPER'S EMPLOYERS (22-25 panel):"] + (LEVEL_LINES or ["  not yet"]) + [""]

    L += [f"A. EMPLOYER SIZE IN {SIZE_YEAR} (mean monthly head count of counted persons aged 22-69,",
          f"   not full-time equivalents; all records): under {SIZE_CUT:.0f} | {SIZE_CUT:.0f} or more | difference (SE)"]
    verdict_done = False
    for grp in ("pooled", "young women", "young men", "women minus men"):
        for q, ql in QS:
            s_ = get("A", BAND_MAIN, "all", SIZE_CLASSES[0], grp, q)
            l_ = get("A", BAND_MAIN, "all", SIZE_CLASSES[1], grp, q)
            if s_[0] == s_[0] and l_[0] == l_[0] and s_[1] == s_[1] and l_[1] == l_[1]:
                dd, ds = s_[0] - l_[0], float(np.sqrt(s_[1] ** 2 + l_[1] ** 2))
                diff = f"{dd:+.4f} ({ds:.4f})"
            else:
                dd = ds = np.nan
                diff = "missing"
            L.append(f"  {grp:<16} {ql.split(' (')[0]:<7} {fmt(*s_):<30} | {fmt(*l_):<30} | {diff}")
            if grp == "pooled" and q == "tau" and dd == dd:
                verdict_done = True
                conc = sig_neg(*s_) and not sig_neg(*l_) and abs(dd / ds) > SIG5
                L.append("      RA: " + ("THE DECLINE IS CONCENTRATED AT SMALL EMPLOYERS" if conc else
                                         "the three conditions of the rule are not all met; the cells settle nothing"))
    if not verdict_done:
        L.append("      RA: not yet (a size fit is missing)")
    L += ["", "NOTES:"] + [f"  {n}" for n in NOTES] + [""]
    L += ["FAILED: " + ("; ".join(FAILURES) if FAILURES else "none")]
    (OUT / "126_summary.txt").write_text("\n".join(L) + "\n", encoding="utf-8")


def main() -> int:
    global T0, FINISHED
    FINISHED = False
    for x in (NOTES, FAILURES, ROWS, GATES, LEVEL_LINES):
        x.clear()
    STATE.clear()
    mc.Tee(OUT / "126_log.txt")
    # No table of an earlier run may sit beside a new summary: a part that
    # stops at its gate would otherwise leave the old one in place.
    for stale in ("cash_pay_and_size.csv", "levels_pay_quarterly.csv",
                  "levels_pay_period.csv", "size_classes.csv"):
        (OUT / stale).unlink(missing_ok=True)
    for stale in OUT.glob("vcov_s126_*.csv"):
        stale.unlink(missing_ok=True)
    T0 = time.time()
    print("=" * 70)
    print(f"126: CASH PAY AND EMPLOYER SIZE, parts {PARTS} -> {OUT.name}")
    print("=" * 70)
    print("\n".join(READ_RULES))
    print(mc.mem_line("  "))
    rc = 0
    write_summary()
    try:
        # Before anything else: are the scripts, the input file and the cache
        # files of earlier trips on the share? A missing cache file is pulled
        # again by the query that made it; a missing script stops the lane
        # here, in seconds, with the list of what to upload.
        print("\n  PREFLIGHT (128): what this lane needs from earlier trips")
        for line in pre128.ensure("61"):
            NOTES.append(f"preflight: {line}")
            print(f"  {line}")
        write_summary()
        s82, s61, s67, s78, l47, l70, j47 = load_modules()
        built = s82.build_exposure(l47, l70, j47, audit=False)
        drain(s82, "82")
        if s82.BASIS != "person-months":
            # 82 falls back to the November head count when the 2019 monthly
            # counts cannot be read. That is another ranking than the paper's.
            raise RuntimeError(f"82 ranked employers on '{s82.BASIS}', not on the person-months "
                               "of 2019 the paper uses; refusing to run")
        expo = built["exposure"]
        del built
        gc.collect()
        print(f"  score: {len(expo):,} employers, "
              f"{int((expo['fq'] == 4).sum()):,} in the top quartile")

        print("\n  PART 0: the pull and the count gates")
        pay = load_pay(s61.PANEL_FROM)
        last = max(map(str, pay["year_month"].unique()))
        if last < PANEL_END:
            raise RuntimeError(f"the pay counts end {last}, not {PANEL_END}")
        print(f"  pay counts: {len(pay):,} cells, "
              f"{min(map(str, pay['year_month'].unique()))} to {last}{mc.mem_line(' | ')}")
        count_gates(pay)
        write_summary()

        for part, fn in (("P", lambda: part_p(pay, expo, s61, s78, j47, l47)),
                         ("S", lambda: part_s(pay, expo, s67, s78, j47)),
                         ("C", lambda: part_c(pay, expo, s61, s67, s78, j47)),
                         ("A", part_a),
                         ("B", lambda: part_b(pay, expo, s61, s78, j47))):
            if part not in PARTS:
                continue
            try:
                fn()
            except GateFailed as ex:
                msg = f"PART {part}: A GATE FAILED; nothing after it in part {part} ran. {ex}"
                print(f"\n  {msg}")
                FAILURES.append(msg)
                rc = 2
            except BaseException as ex:
                print(f"\n  PART {part} STOPPED: {type(ex).__name__}: {ex}")
                traceback.print_exc()
                FAILURES.append(f"part {part} stopped: {type(ex).__name__}: {str(ex)[:200]}")
                rc = rc or 1
            save()
            write_summary()
        for m in (s78, s67, s61, j47):
            drain(m, getattr(m, "__name__", "mod"))
    except pre128.PreflightFailed as ex:
        msg = f"PREFLIGHT: {ex}"
        print(f"\n  {msg}")
        FAILURES.append(msg)
        rc = 2
    except GateFailed as ex:
        msg = f"A COUNT GATE FAILED; nothing is quotable and no fit ran. {ex}"
        print(f"\n  {msg}")
        FAILURES.append(msg)
        rc = 2
    except BaseException as ex:
        print(f"\n  126 STOPPED: {type(ex).__name__}: {ex}")
        traceback.print_exc()
        FAILURES.append(f"stopped: {type(ex).__name__}: {str(ex)[:200]}")
        rc = rc or 1
    FINISHED = True
    save()
    write_summary()
    print("\n" + (OUT / "126_summary.txt").read_text(encoding="utf-8"))
    if FAILURES and rc == 0:
        rc = 1
    mc.runlog("126_cash_pay_and_size", rc, (time.time() - T0) / 60)
    print(f"126 done, exit {rc}.")
    return rc


if __name__ == "__main__":
    raise SystemExit(main())
