#!/usr/bin/env python3
"""
116_pay.py -- lane 47, second round (EL67898R1): what happened to the pay,
              employment, employers and occupations of the young after
              September 2022. Version 2 (after the ChatGPT review of 6 Dec
              2026, notes/chatgpt-code-review-lane47_2026-12-06.md; review
              finding ids in brackets).

======================================================================
  RUNS IN MONA. New SQL: September AGI 2019-2024 and May AGI 2021-2025
  (May 2025 preliminary): person, employer, cash pay, birth year, sex, for
  persons born 1989-2003; September 2019 AGI aggregated by employer for
  workers aged 31-49 (employer pay level); LISA Individ 2019-2023 (four-
  digit SSYK and its year). Caches D_pay2_*, D_epay_2019, D_occ_*.
  Reuses lane 46's September caches for the stocks. Writes output_116/.
  Budget: 40-80 min.
======================================================================

QUESTION (the PI, 6 Dec 2026). Lane 46 found that, relative to young men,
fewer young women moved to the most exposed employers after September 2022,
and that their employment at the sample employers did not fall relative to
men's. Did the women who did not get in lose anything: pay, employment, a
well-paying employer, a well-paid occupation? And are careers inside the
most exposed employers better, so that not getting in matters?

WHAT THIS CAN AND CANNOT SAY [B1]. The women whose entry was prevented are
not identified. The script describes the later outcomes of the populations
they come from (the feeder populations: those starting at other headline
employers, 'rest', and at employers outside the headline set, 'outside'),
women against men, after September 2022 against before. A null result for
these broad populations does not show that the women who did not get in
lost nothing; it bounds the average loss in the population they came from.

POPULATIONS. Persons with a main job (112's rule: the employer on the
person's largest pay record) in September t = 2019 ... 2023, in three age
bands: 21-24 (the feeder of next year's 22-25 stock: it holds the 21-year-
olds who age into it [B1]), 22-25 and 26-30. Origin group: the employer's:
top (most exposed headline employer), rest (other headline employer),
outside (no exposure score, or no older workers). Top plus rest, ages 22-25
and 26-30, is lane 46's stock (gate 1). Persons not employed in September t
are not in any population (they are part of 115's 'new_*_none' channels).
Each person is followed wherever they go.

OUTCOMES at four horizons: h1 = September t+1, h2 = September t+2,
m2 = May t+2, m3 = May t+3 (May: the last month before summer jobs and
holiday pay; the data end in June 2025; 2025 is preliminary). m2x is m2
without any 2025 outcome [B9]. Pay is cash pay summed over all employers in
the month; all statements concern these snapshot months, not earnings
cumulated over the months between [B7].
  payrel_*  PRINCIPAL [B4, B6]: pay in the outcome month (zeros kept, capped at
            the month's 99th percentile among persons aged 22-30) divided by
            the mean of the same over the whole band-cohort population. Common
            wage growth and prices cancel: 1.00 = the cohort's average. A
            single cell moves when other groups' pay moves (the average is
            shared): read payrel through the women - men contrasts.
  emp_*     pay > 0 in the outcome month.
  abvfl_*   pay at least the month's floor (a quarter of the median pay of
            persons aged 22-30 with pay that month [B5]); with emp, it shows
            how many fall to marginal pay.
  dlog_*    log pay growth from September t, persons at or above the floor at
            both dates (a selected sample: read with payrel and abvfl [B4]).
  dlog50_*  the same with twice the floor, as a check (no hours meaning [B5]).
  at_top_*  main job in the outcome month at a most exposed headline employer.
  epay_*    the employer pay level of the main job in the outcome month: the
            employer's mean log September-2019 cash pay among its workers aged
            31-49 with pay at least 10,000 SEK (employers with fewer than five
            such workers: missing). A fixed ladder of employers: did the young
            land at better- or worse-paying employers? (ML, 6 Dec 2026)
            Defined only for those employed in the outcome month at an
            employer with a pay level: a selected sample like dlog; read it
            with emp_* (audit F6). n_old counts pay records, not distinct
            workers (rarely different, see the A3 diagnostic).
  From LISA (codes refer to November; counted only if observed that year),
  November t -> November t+1 [A4, B8]:
  occ_pay_h1  change in the occupation's age-and-sex-standardised earnings
            rank: the mean, over persons born 1989-2002 with a 2019 code, of log
            September-2019 pay minus the mean for their age and sex; 20+
            persons. A young-worker earnings ranking, not a wage rate.
  office_h1   in one of the four spotlight office occupations, AMONG those
            with a current code at t+1 (conditional; coverage is reported).
  same_occ_h1 the same four-digit code at both dates (both codes current).

WINDOWS [B2]. Before: outcome month September 2022 or earlier. After: the
origin is September 2022 or later (t >= 2022), so every after trajectory
lies wholly after the cut:
  h1  before t 2019-2021, after t 2022-2023
  h2  before 2019-2020,  after 2022          (indicative [B3])
  m2  before 2019-2020,  after 2022-2023     (m2x: after 2022 only)
  m3  before 2019,       after 2022          (indicative: one cohort each)
  occupation: before Nov 2019->20, Nov 2020->21; after Nov 2022->23.
A window's value is the plain average of its cohorts' means; every cohort's
own means are exported too (pay_cohorts.csv) [B3, B10].

CONTRASTS (after minus before), each with Poisson-bootstrap SEs over origin
employers and over three-digit industries (script 80's key: the whole firm
register): the change for each sex and origin; women - men at top, rest and
outside; top - rest for both sexes (equal sex weights [B10]); and the
origin-group triple difference (women top - women rest) - (men top - men
rest). The latter has the paper's algebraic form but a different population:
it is NOT the paper's estimate and NOT the cost of prevented entry [B1].

PRIMARY FAMILY AND READ RULE, FIXED BEFORE THE RUN [B13]. Women - men among
those starting at rest and at outside, for payrel_h1, emp_h1, epay_h1 and
dlog_h1, in the three bands: 24 tests. p-values use the larger of the two
SEs; Holm's step-down at 5 per cent over the 24. The summary gives each a
95 per cent interval (larger SE). Everything else is exploratory. A
contrast that does not reject is not evidence of no loss: read its interval.
If a primary contrast is suppressed, Holm runs over the remaining ones (the
summary notes how many); a missing SE leaves p on the other SE.
DEPENDENCE (B12). The same person can appear in several cohorts and in both
the 21-24 and 22-25 bands; the bootstrap resamples origin employers (or
industries) within a cohort-band, not persons, so it does not capture a
person's repeated outcomes across cohorts.

CAREERS INSIDE [ML, B11]. pay_stake.csv: one-year pay growth (dlog_h1) by
origin and where the main job is a year on (same employer; a top employer;
elsewhere), by sex and window, cohort means averaged with equal weights.
Selected groups: associations, not what a blocked entrant would have earned.

GATES (a miss is a FAILURE: the run ends with return code 1 and writes no
analytical file [A2])
  0. the industry key is readable and one row per employer (checked first [A6]).
  1. the 22-25 and 26-30 stocks reproduce lane 46's n_start, 40 cells.
  2. for every person in every population, September-t pay and number of
     records in the new pull equal lane 46's caches, person by person [A1].
  3. occupation coverage reported by cohort x sex x origin, at t, at t+1,
     both, both with index (occ_coverage.csv); zero in any headline cell
     blanks the OCCUPATION outcomes of that cohort in that band and is
     noted (lane 47 run 2: 26-30, cohorts 2021-22, had none; it no longer
     blocks the pay results, which do not use occupation) [A4].
  4. link rate [B9]: the share of each population with any record in each
     outcome month, by sex x origin (pay_links.csv); a 2025 link rate under
     0.8 times the mean of the earlier cohorts' rates at the same horizon is
     a FAILURE.
Diagnostics (not gates) [A3, A5]: person-employer pairs with more than one
record; persons whose main employer would change if pay were summed per
employer first; the baseline share with pay > 0, mean age and payrel by cell.

DISCLOSURE [C1-C5]. A cell mean needs at least 10 persons in every cohort
it averages and, for a 0/1 variable, at least 5 with and 5 without the
outcome in every cohort; every contrast built on a blanked cell is blanked
with its SEs; a pooled mean needs both sexes' cells. Counts are exported only
for whole populations (persons per sex x origin x cohort), never for the
subsets a variable is defined on. The stake breakdown counts distinct
persons and is withheld as a whole if any destination fails. No hints for
blanked values. Every count printed in the summary goes through a formatter
(1-4 -> 'fewer than 5'). Unblanked values stay INSIDE MONA in
output_116/internal_DO_NOT_EXPORT/ for the authors to read there.

RUNNER NOTE. 116 imports 115_stock_account.py and 112_destinations.py; the
lane's staleness check watches 116_pay.py and mona_common.py only, so if 115
or 112 is re-uploaded, re-upload 116_pay.py too.

EXPORT: output_116/116_summary.txt, pay_cells.csv, pay_did.csv,
pay_cohorts.csv, pay_stake.csv, pay_links.csv, occ_coverage.csv
(116_log.txt, 116_schema_check.txt second tier). Every CSV and the summary
carry the run id.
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

OUT = HERE / os.environ.get("CANARIES_116_OUT", "output_116")
OUT.mkdir(parents=True, exist_ok=True)
CACHE = mc.CACHE_DIR
RUN_ID = time.strftime("116-%Y%m%d-%H%M%S")
# (band, analysis ages, the 115 pull band whose September caches hold them, cache tag)
BANDS = (("21-24", 21, 24, 22, 25, ""), ("22-25", 22, 25, 22, 25, ""), ("26-30", 26, 30, 26, 30, "_2630"))
GATE1_BANDS = ("22-25", "26-30")
COHORTS = (2019, 2020, 2021, 2022, 2023)
PAY_DATES = [(y, "09") for y in (2019, 2020, 2021, 2022, 2023, 2024)] + \
            [(y, "05") for y in (2021, 2022, 2023, 2024, 2025)]       # 2025 is preliminary
HZ = {"h1": (1, "09"), "h2": (2, "09"), "m2": (2, "05"), "m2x": (2, "05"), "m3": (3, "05")}
NO_2025 = {"m2x"}
CUT = (2022, "09")
OCC_YEARS = (2019, 2020, 2021, 2022, 2023)          # LISA Individ ends in 2023
LAST_OCC = max(OCC_YEARS)
BORN = (1989, 2003)        # t-30 ... t-21 for t = 2019 ... 2023; 2003 keeps 22-year-olds in May 2025's floor (audit F2)
REF_AGES = (22, 30)                                  # floors and caps: persons of these ages that month
EPAY_AGES, EPAY_FLOOR, EPAY_MIN = (31, 49), 10000, 5
OFFICE = {"4111", "4119", "4222", "4225"}
P_COLS = ["person_id", "employer_id", "pay", "birth_year", "female"]
O_COLS = ["person_id", "ssyk4", "ssyk_year"]
E_COLS = ["employer_id", "n_old", "mean_lp"]
KEY_FILE = "I_industry_key.parquet"
N_BOOT = int(os.environ.get("CANARIES_116_BOOT", "500"))
SEED = 116
MIN_N = 10
LINK_FLOOR = 0.8
PAY_VARS = ("payrel", "emp", "abvfl", "dlog", "dlog50", "at_top", "epay")
OCC_VARS = ("occ_pay_h1", "office_h1", "same_occ_h1")
BINARY = ("emp", "abvfl", "at", "office", "same")      # first word of the 0/1 variables
VNAMES = [f"{v}_{hz}" for hz in HZ for v in PAY_VARS] + list(OCC_VARS)
PRIMARY_VARS = ("payrel_h1", "emp_h1", "epay_h1", "dlog_h1")
PRIMARY_CONTRASTS = ("women-men rest", "women-men outside")
CONTRASTS = ["women top", "women rest", "women outside", "men top", "men rest", "men outside",
             "women-men top", "women-men rest", "women-men outside", "top-rest both", "origin triple"]
COHORT_VARS = ("payrel_h1", "emp_h1", "epay_h1", "dlog_h1", "at_top_h1", "payrel_m2", "emp_m2")
BASE_VARS = ("base_emp", "base_age", "base_payrel", "base_epay")

# lane 46's n_start (account.csv of output_115 and output_115_2630): gate 1
EXPECT_STOCK = {
    ('22-25', 2019, 'women', 'top'): 27754, ('22-25', 2019, 'women', 'rest'): 133499, ('22-25', 2019, 'men', 'top'): 31107,
    ('22-25', 2019, 'men', 'rest'): 139259, ('22-25', 2020, 'women', 'top'): 25254, ('22-25', 2020, 'women', 'rest'): 123083,
    ('22-25', 2020, 'men', 'top'): 27611, ('22-25', 2020, 'men', 'rest'): 130183, ('22-25', 2021, 'women', 'top'): 26975,
    ('22-25', 2021, 'women', 'rest'): 124127, ('22-25', 2021, 'men', 'top'): 29170, ('22-25', 2021, 'men', 'rest'): 137728,
    ('22-25', 2022, 'women', 'top'): 28276, ('22-25', 2022, 'women', 'rest'): 123731, ('22-25', 2022, 'men', 'top'): 31337,
    ('22-25', 2022, 'men', 'rest'): 139669, ('22-25', 2023, 'women', 'top'): 27632, ('22-25', 2023, 'women', 'rest'): 122621,
    ('22-25', 2023, 'men', 'top'): 31194, ('22-25', 2023, 'men', 'rest'): 136073, ('26-30', 2019, 'women', 'top'): 61157,
    ('26-30', 2019, 'women', 'rest'): 188144, ('26-30', 2019, 'men', 'top'): 70500, ('26-30', 2019, 'men', 'rest'): 200350,
    ('26-30', 2020, 'women', 'top'): 60858, ('26-30', 2020, 'women', 'rest'): 183288, ('26-30', 2020, 'men', 'top'): 69535,
    ('26-30', 2020, 'men', 'rest'): 194285, ('26-30', 2021, 'women', 'top'): 62713, ('26-30', 2021, 'women', 'rest'): 178779,
    ('26-30', 2021, 'men', 'top'): 70569, ('26-30', 2021, 'men', 'rest'): 190444, ('26-30', 2022, 'women', 'top'): 65041,
    ('26-30', 2022, 'women', 'rest'): 173077, ('26-30', 2022, 'men', 'top'): 71305, ('26-30', 2022, 'men', 'rest'): 181220,
    ('26-30', 2023, 'women', 'top'): 62533, ('26-30', 2023, 'women', 'rest'): 164312, ('26-30', 2023, 'men', 'top'): 68726,
    ('26-30', 2023, 'men', 'rest'): 169244,
}

NOTES: list = []
OCC_BLANKED: list = []
FAILURES: list = []
DONE: list = []
SUMMARY: dict = {}
T0 = time.time()
SEX = {1: "women", 0: "men"}
GRP = {1: "top", 0: "rest", 2: "outside"}
OUTSIDE = 2
GROUPS = (1, 0, OUTSIDE)


def _mod(fname: str, name: str):
    import importlib.util
    spec = importlib.util.spec_from_file_location(name, HERE / fname)
    m = importlib.util.module_from_spec(spec)
    sys.modules[name] = m
    spec.loader.exec_module(m)
    return m


s115 = _mod("115_stock_account.py", "s115_for_116")
s112 = s115.s112
s115.NOTES = s112.NOTES = NOTES


def set_pull_band(lo: int, hi: int, tag: str) -> None:
    """115 reads its band from module globals at call time; the cached September pulls hold
    ages lo-1 ... hi (so the 22-25 caches also hold the 21-year-olds of the feeder band)."""
    s115.BAND, s115.AGE_LO, s115.AGE_HI, s115.AGE_MIN, s115.TAG = f"{lo}-{hi}", lo, hi, lo - 1, tag


def fn(n) -> str:
    """A count for an exported text: 1-4 never printed [C5]."""
    n = int(n)
    return "fewer than 5" if 0 < n < 5 else f"{n:,}"


# ----------------------------------------------------------------------
# SQL
# ----------------------------------------------------------------------

def q_pay(date: tuple, conn) -> pd.DataFrame:
    """Every record of the month date = (year, "MM") for persons born BORN, with birth year and
    sex (112's rules)."""
    q = f"""SELECT agi.P1207_LOPNR_PERSONNR AS person_id,
               agi.P1207_LOPNR_PEORGNR AS employer_id,
               COALESCE(TRY_CAST(agi.KONTANT_ERSATTNING_ULAG_AG AS BIGINT), 0) AS pay,
               {s112.FODELSE} AS birth_year,
               CASE WHEN {s112.KON} = '2' THEN 1 ELSE 0 END AS female
        FROM {s112.agi(date[0], date[1])} agi {s112.DEMO}
        WHERE {s112.FODELSE} BETWEEN {BORN[0]} AND {BORN[1]}
          AND agi.P1207_LOPNR_PEORGNR IS NOT NULL
          AND {s112.KON} IN ('1', '2')"""
    return pd.read_sql(q, conn)


def q_epay(y: int, conn) -> pd.DataFrame:
    """Per employer: workers aged 31-49 in September y with pay of at least EPAY_FLOOR, and their
    mean log pay. Aggregated on the server; kept internal (never exported)."""
    # SQL Server may evaluate LOG before the WHERE filter (lane 47 failed on it: 'invalid floating
    # point operation'); the CASE makes the log safe whatever the evaluation order.
    q = f"""SELECT x.employer_id,
               SUM(CASE WHEN x.pay >= {EPAY_FLOOR} THEN 1 ELSE 0 END) AS n_old,
               AVG(CASE WHEN x.pay >= {EPAY_FLOOR} THEN LOG(CAST(x.pay AS FLOAT)) END) AS mean_lp
        FROM (SELECT agi.P1207_LOPNR_PEORGNR AS employer_id,
                     TRY_CAST(agi.KONTANT_ERSATTNING_ULAG_AG AS BIGINT) AS pay
              FROM {s112.agi(y)} agi {s112.DEMO}
              WHERE {y} - {s112.FODELSE} BETWEEN {EPAY_AGES[0]} AND {EPAY_AGES[1]}
                AND agi.P1207_LOPNR_PEORGNR IS NOT NULL) x
        GROUP BY x.employer_id
        HAVING SUM(CASE WHEN x.pay >= {EPAY_FLOOR} THEN 1 ELSE 0 END) > 0"""
    return pd.read_sql(q, conn)


def q_occ(y: int, conn) -> pd.DataFrame:
    """Four-digit SSYK and the year it was observed, LISA Individ_y, birth years BORN
    (two years of margin either side: Individ's own birth year can differ from 112's)."""
    q = f"""SELECT i.P1207_LopNr_PersonNr AS person_id,
               LTRIM(RTRIM(i.Ssyk4_2012_J16)) AS ssyk4,
               LTRIM(RTRIM(i.SsykAr_J16)) AS ssyk_year
        FROM dbo.Individ_{y} i
        WHERE TRY_CAST(i.FodelseAr AS INT) BETWEEN {BORN[0] - 2} AND {BORN[1] + 2}
          AND i.Ssyk4_2012_J16 IS NOT NULL"""
    return pd.read_sql(q, conn)


def schema_check(conn) -> None:
    agi_cols = "P1207_LOPNR_PERSONNR, P1207_LOPNR_PEORGNR, KONTANT_ERSATTNING_ULAG_AG"
    checks = [(s112.agi(y, m), agi_cols) for y, m in PAY_DATES] + \
             [(f"dbo.Individ_{y}", "P1207_LopNr_PersonNr, FodelseAr, Kon, Ssyk4_2012_J16, SsykAr_J16")
              for y in OCC_YEARS]
    bad = []
    for tbl, c in checks:
        try:
            pd.read_sql(f"SELECT TOP 0 {c} FROM {tbl}", conn)
        except Exception as ex:
            bad.append(f"{tbl} ({c}): {type(ex).__name__}: {str(ex)[:160]}")
    (OUT / "116_schema_check.txt").write_text(
        "\n".join([f"{len(checks)} table checks"] + (bad or ["all present"])) + "\n", encoding="utf-8")
    if bad:
        raise RuntimeError("schema check failed: " + " | ".join(bad))
    print(f"  schema check: {len(checks)} tables, all columns present")


def pulled(kind: str, y, f_, cols: list, text: tuple, conn_box: list, floats: tuple = ()) -> pd.DataFrame:
    """Cache-first pull. y is a year or a (year, "MM") month. Numeric columns to int64 (floats
    kept as float); text columns (SSYK) kept as text."""
    name = f"{y[0]}{y[1]}" if isinstance(y, tuple) else str(y)
    f = CACHE / f"D_{kind}_{name}.parquet"
    c = mc.read_cache(f, require=cols) if mc.cache_ok(f) else None
    if c is not None:
        return c[cols]
    if not conn_box:
        conn_box.append(s112.open_conn())
        schema_check(conn_box[0])
        DONE.append("schema")
    s = time.time()
    c = f_(y, conn_box[0])
    for col in cols:
        if col in text:
            c[col] = c[col].astype("string").str.strip()
        elif col in floats:
            c[col] = pd.to_numeric(c[col], errors="coerce").astype("float64")
        else:
            # ZF: type coercion of a count or key, not a panel fill: the key is filtered IS NOT NULL or n > 0 and a null count means no record on this row.
            c[col] = pd.to_numeric(c[col], errors="coerce").fillna(0).astype("int64")
    mc.write_cache(c[cols], f)
    print(f"  {kind} {name}: {len(c):,} rows in {(time.time() - s) / 60:.1f} min, cached")
    return c[cols]


def preflight_key() -> None:
    """Gate 0 [A6]: the industry key is there and one row per employer, before any pull."""
    key = mc.read_cache(CACHE / KEY_FILE, require=["employer_id", "ind3"])
    if key is None:
        raise RuntimeError(f"gate 0: {KEY_FILE} is not on the share (script 80 builds it)")
    dup = int(key["employer_id"].astype(str).duplicated().sum())
    if dup:
        FAILURES.append(f"gate 0: {fn(dup)} employers appear twice in {KEY_FILE}")
    SUMMARY["gate0"] = [f"{KEY_FILE}: {len(key):,} employers, {fn(dup) if dup else 'no'} duplicates"]


# ----------------------------------------------------------------------
# months, employers, occupations
# ----------------------------------------------------------------------

def month_frames(P: dict, top: pd.Series) -> dict:
    """Per month: each person's total pay, main employer and its group; the floor and the cap
    from persons aged 22-30 that month [B5]; diagnostics on records [A3]."""
    F = {"tot": {}, "memp": {}, "mtop": {}, "cap": {}, "floor": {}}
    for s, p in P.items():
        tot = p.groupby("person_id")["pay"].sum()
        mj = s112.main_job(p).set_index("person_id")["employer_id"]
        F["tot"][s], F["memp"][s] = tot, mj
        # ZF: persons in the cohort: the zero is the stated outcome (not at a top employer, no prior student aid, not employed), not a missing value.
        F["mtop"][s] = mj.map(top).fillna(0).astype(int)
        by = p.drop_duplicates("person_id").set_index("person_id")["birth_year"]
        age = s[0] - by.reindex(tot.index)
        ref = tot[age.between(*REF_AGES) & (tot > 0)]
        F["cap"][s] = float(ref.quantile(0.99)) if len(ref) else np.inf
        F["floor"][s] = 0.25 * float(ref.median()) if len(ref) else 1.0
        if s[1] == "09":                                    # audit A3: one record per person-employer?
            multi = p.duplicated(["person_id", "employer_id"], keep=False)
            by_emp = (p.groupby(["person_id", "employer_id"])["pay"].sum().reset_index())
            mj2 = s112.main_job(by_emp).set_index("person_id")["employer_id"]
            diff = float((mj2.reindex(mj.index) != mj).mean())
            NOTES.append(f"Sept {s[0]}: {100 * multi.mean():.2f} per cent of records share a person and an "
                         f"employer with another record; main employer changes for {100 * diff:.2f} per cent "
                         "of persons if pay is summed per employer first (A3; definition kept)")
    NOTES.append("floor (a quarter of the median pay of persons aged 22-30 with pay, SEK): "
                 + ", ".join(f"{y}-{m} {F['floor'][(y, m)]:,.0f}" for y, m in sorted(F["floor"])))
    return F


def employer_pay(E: pd.DataFrame) -> pd.Series:
    """Employer pay level: mean log pay of workers aged 31-49 in September 2019 (5+ workers)."""
    e = E[E["n_old"] >= EPAY_MIN]
    NOTES.append(f"employer pay level: {len(e):,} employers with {EPAY_MIN}+ workers aged "
                 f"{EPAY_AGES[0]}-{EPAY_AGES[1]} at {EPAY_FLOOR:,}+ SEK in September 2019")
    return e.set_index("employer_id")["mean_lp"].astype(float)


def occupations(O: dict, P19: pd.DataFrame) -> tuple:
    """Current codes per LISA year (conflicting current codes counted [A4]) and the age-and-sex-
    standardised occupation earnings rank from September 2019 [B8]."""
    occ = {}
    for y, o in O.items():
        yr = pd.to_numeric(o["ssyk_year"], errors="coerce")
        cur = o[(yr == y) & o["ssyk4"].str.fullmatch(r"\d{4}").fillna(False)]
        top_y = yr.value_counts(normalize=True, dropna=False).head(4)
        NOTES.append(f"occupation {y}: {100 * len(cur) / max(len(o), 1):.1f} per cent of coded rows are current "
                     f"(SsykAr = {y}); SsykAr shares: " + ", ".join(f"{k}: {100 * v:.1f}" for k, v in top_y.items()))
        conflict = cur.groupby("person_id")["ssyk4"].nunique()
        n_conf = int((conflict > 1).sum())
        if n_conf:
            NOTES.append(f"occupation {y}: {fn(n_conf)} persons with two different current codes "
                         "(the first is kept)")
        occ[y] = cur.drop_duplicates("person_id").set_index("person_id")["ssyk4"].astype(str)
    tot = P19.groupby("person_id")["pay"].sum()
    who = P19.drop_duplicates("person_id").set_index("person_id")[["birth_year", "female"]]
    x = who.reindex(tot.index).assign(lp=np.log(tot.where(tot > 0)))
    x = x[x["lp"].notna()].copy()
    x["age"] = 2019 - x["birth_year"]
    x["res"] = x["lp"] - x.groupby(["age", "female"])["lp"].transform("mean")
    j = x[["res"]].join(occ[2019].rename("ssyk4"), how="inner")
    g = j.groupby("ssyk4")["res"].agg(["mean", "size"])
    idx = g.loc[g["size"] >= 20, "mean"]
    NOTES.append(f"occupation earnings rank: {len(idx)} four-digit occupations with 20+ persons in 2019 "
                 f"({int((g['size'] < 20).sum())} smaller left out); age-and-sex standardised")
    return occ, idx


# ----------------------------------------------------------------------
# persons and outcomes
# ----------------------------------------------------------------------

def outcomes(t: int, st: pd.DataFrame, F: dict, epay: pd.Series, occ: dict, idx: pd.Series) -> pd.DataFrame:
    """One row per member of the population of cohort t with every outcome (NaN where undefined)."""
    d = st.set_index("person_id")
    s0 = (t, "09")
    # ZF: persons in the cohort: the zero is the stated outcome (not at a top employer, no prior student aid, not employed), not a missing value.
    p0 = F["tot"][s0].reindex(d.index).fillna(0)
    c0 = np.minimum(p0, F["cap"][s0])
    d["base_emp"] = (p0 > 0).astype(float)
    d["base_age"] = d["age"].astype(float)
    d["base_payrel"] = c0 / c0.mean() if c0.mean() > 0 else np.nan
    d["base_epay"] = d["employer_id"].map(epay)
    for hz, (dy, mm) in HZ.items():
        s = (t + dy, mm)
        if s not in F["tot"] or (hz in NO_2025 and s[0] == 2025):
            for v in PAY_VARS:
                d[f"{v}_{hz}"] = np.nan
            d[f"link_{hz}"] = np.nan
            continue
        tot = F["tot"][s]
        # ZF: persons in the September cohort: no pay record a year later is zero pay. A person who died or emigrated also gets zero (finding 3; bounded at 0.07 points on public statistics, internal ledger 12 Dec 2026).
        p1 = tot.reindex(d.index).fillna(0)
        c1 = np.minimum(p1, F["cap"][s])
        d[f"link_{hz}"] = d.index.isin(tot.index).astype(float)
        d[f"payrel_{hz}"] = c1 / c1.mean() if c1.mean() > 0 else np.nan
        d[f"emp_{hz}"] = (p1 > 0).astype(float)
        d[f"abvfl_{hz}"] = (p1 >= F["floor"][s]).astype(float)
        for nm, k in (("dlog", 1), ("dlog50", 2)):
            ok = (p0 >= max(k * F["floor"][s0], 1)) & (p1 >= max(k * F["floor"][s], 1))
            d[f"{nm}_{hz}"] = np.where(ok, np.log(p1.where(ok, 1)) - np.log(p0.where(ok, 1)), np.nan)
        # ZF: persons in the cohort: the zero is the stated outcome (not at a top employer, no prior student aid, not employed), not a missing value.
        d[f"at_top_{hz}"] = F["mtop"][s].reindex(d.index).fillna(0).astype(float)
        d[f"epay_{hz}"] = F["memp"][s].reindex(d.index).map(epay)
    s1 = (t + 1, "09")
    d["stayed_h1"] = ((F["memp"][s1].reindex(d.index) == d["employer_id"]).astype(float)
                      if s1 in F["memp"] else np.nan)
    if t + 1 <= LAST_OCC:
        o0, o1 = occ[t].reindex(d.index), occ[t + 1].reindex(d.index)
        i0, i1 = o0.map(idx), o1.map(idx)
        d["occ_pay_h1"] = i1 - i0
        d["office_h1"] = np.where(o1.notna(), o1.isin(OFFICE).astype(float), np.nan)
        d["same_occ_h1"] = np.where(o0.notna() & o1.notna(), (o0 == o1).astype(float), np.nan)
        d["cov_t"], d["cov_t1"] = o0.notna().astype(float), o1.notna().astype(float)
        d["cov_both"] = (o0.notna() & o1.notna()).astype(float)
        d["cov_index"] = (i0.notna() & i1.notna()).astype(float)
    else:
        for v in OCC_VARS + ("cov_t", "cov_t1", "cov_both", "cov_index"):
            d[v] = np.nan
    d["t"] = t
    return d.reset_index()


def windows(var: str) -> tuple:
    """Cohorts before (outcome month September 2022 or earlier) and after (origin September 2022
    or later: wholly post-cut trajectories [B2])."""
    if var in OCC_VARS or var.startswith("cov_"):      # November t -> November t+1 [A4/F1]
        pre = tuple(t for t in COHORTS if (t + 1, "11") <= CUT)
        post = tuple(t for t in COHORTS if (t, "11") > CUT and t + 1 <= LAST_OCC)
        return pre, post
    if var.startswith("base_"):
        return tuple(t for t in COHORTS if t < CUT[0]), tuple(t for t in COHORTS if t >= CUT[0])
    hz = var.rsplit("_", 1)[1]
    dy, mm = HZ[hz]
    dates = set(PAY_DATES)
    ok = lambda t: (t + dy, mm) in dates and not (hz in NO_2025 and t + dy == 2025)   # noqa: E731
    pre = tuple(t for t in COHORTS if (t + dy, mm) <= CUT and ok(t))
    post = tuple(t for t in COHORTS if t >= CUT[0] and ok(t))
    return pre, post


# ----------------------------------------------------------------------
# cells, contrasts, bootstrap
# ----------------------------------------------------------------------

BOOT_VARS = [f"{v}_{hz}" for hz in HZ for v in ("payrel", "emp", "epay", "dlog")] + \
    ["at_top_h1", "abvfl_h1", "dlog50_h1"] + list(OCC_VARS)


def employer_matrix(D: pd.DataFrame) -> pd.DataFrame:
    """Origin employers x columns 't|female|var|S' (sum) and '...|N' (non-missing count), float32
    (sums of shares and counts up to a few hundred thousand are exact enough)."""
    g = D.groupby(["employer_id", "t", "female"])[BOOT_VARS].agg(["sum", "count"])
    g.columns = [f"{v}|{'S' if s == 'sum' else 'N'}" for v, s in g.columns]
    # ZF: a sum or tabulation with explicit denominators: an absent employer-year adds zero to numerator and denominator alike.
    g = g.unstack(["t", "female"], fill_value=0)
    g.columns = [f"{t}|{f}|{vs}" for vs, t, f in g.columns]
    cols = [f"{t}|{f}|{v}|{lab}" for v in BOOT_VARS for t in COHORTS for f in (0, 1) for lab in ("S", "N")]
    # ZF: a sum or tabulation with explicit denominators: an absent employer-year adds zero to numerator and denominator alike.
    return g.reindex(columns=cols, fill_value=0).astype(np.float32)


def contrasts(at, ar, ao, cols: list, safe: bool = True) -> dict:
    """Window means per cell and the eleven contrasts from aggregated sums (one vector per origin
    group; leading axes = draws). safe=True applies the disclosure rules (fewer than MIN_N persons
    in a cohort, or for 0/1 fewer than 5 with or without the outcome, gives NaN); pooled sexes take
    equal weights and need both cells [B10]."""
    ix = {c: i for i, c in enumerate(cols)}
    out = {}
    for v in BOOT_VARS:
        pre, post = windows(v)
        binary = v.split("_")[0] in BINARY

        def m(a, f, ts):
            if not ts:
                return np.full(a.shape[:-1], np.nan)
            vals = []
            for t in ts:
                S = a[..., ix[f"{t}|{f}|{v}|S"]].astype(np.float64)
                N = a[..., ix[f"{t}|{f}|{v}|N"]].astype(np.float64)
                ok = N > 0
                if safe:
                    ok = ok & (N >= MIN_N)
                    if binary:
                        ok = ok & (S >= 5) & (N - S >= 5)
                vals.append(np.where(ok, S / np.where(N > 0, N, 1), np.nan))
            return np.mean(vals, axis=0)

        ch = {}
        for g, a in zip(GROUPS, (at, ar, ao)):
            for f in (1, 0):
                b, af = m(a, f, pre), m(a, f, post)
                out[(v, "before", SEX[f], GRP[g])], out[(v, "after", SEX[f], GRP[g])] = b, af
                ch[(f, g)] = af - b
            ch[("both", g)] = 0.5 * (ch[(1, g)] + ch[(0, g)])
        for g in GROUPS:
            out[(v, f"women {GRP[g]}")], out[(v, f"men {GRP[g]}")] = ch[(1, g)], ch[(0, g)]
            out[(v, f"women-men {GRP[g]}")] = ch[(1, g)] - ch[(0, g)]
        out[(v, "top-rest both")] = ch[("both", 1)] - ch[("both", 0)]
        out[(v, "origin triple")] = (ch[(1, 1)] - ch[(1, 0)]) - (ch[(0, 1)] - ch[(0, 0)])
    return out


def bootstrap(X: np.ndarray, grp: np.ndarray, clusters: np.ndarray, cols: list, label: str) -> tuple:
    """SDs of every contrast over Poisson draws of clusters, on unblanked values; and the share of
    finite draws [B12]. Rows of X are employers (or industry x group blocks)."""
    rng = np.random.default_rng(SEED)
    masks = [grp == g for g in GROUPS]
    Xg = [X[mk] for mk in masks]
    codes, gi = np.unique(clusters, return_inverse=True)
    gis = [gi[mk] for mk in masks]
    reps = {}
    for start in range(0, N_BOOT, 50):
        b = min(50, N_BOOT - start)
        w = rng.poisson(1.0, size=(b, len(codes))).astype(np.float32)
        parts = [w[:, gg] @ xx for gg, xx in zip(gis, Xg)]
        for k, v in contrasts(*parts, cols, safe=False).items():
            if len(k) == 2:
                reps.setdefault(k, []).append(v)
    NOTES.append(f"bootstrap by {label}: {N_BOOT} Poisson draws over {len(codes):,} clusters")
    sd, fin = {}, {}
    for k, v in reps.items():
        a = np.concatenate(v)
        fin[k] = float(np.isfinite(a).mean())
        sd[k] = float(np.nanstd(a, ddof=1)) if np.isfinite(a).sum() > 1 else np.nan
    low = sum(1 for x in fin.values() if x < 0.99)
    if low:
        NOTES.append(f"bootstrap by {label}: {low} contrasts had under 99 per cent finite draws")
    return sd, fin


def cell_ok(x: pd.Series, binary: bool) -> bool:
    if len(x) < MIN_N:
        return False
    if binary:
        k = float(x.sum())
        return min(k, len(x) - k) >= 5
    return True


def cells_table(band: str, D: pd.DataFrame) -> tuple:
    """Window means per sex x origin (no subset counts exported [C3])."""
    rows = []
    for v in VNAMES + list(BASE_VARS):
        pre, post = windows(v)
        binary = v.split("_")[0] in BINARY or v == "base_emp"
        for w, ts in (("before", pre), ("after", post)):
            for f in (1, 0):
                for g in GROUPS:
                    x = D[(D.female == f) & (D.grp == g)]
                    per = [x.loc[x.t == t, v].dropna() for t in ts]
                    ok = bool(ts) and all(cell_ok(p, binary) for p in per)
                    full = float(np.mean([p.mean() for p in per])) if (ts and all(len(p) for p in per)) else np.nan
                    rows.append({"band": band, "var": v, "window": w, "cohorts": " ".join(map(str, ts)),
                                 "sex": SEX[f], "group": GRP[g], "mean": full if ok else np.nan,
                                 "mean_full": full, "n_full": int(sum(len(p) for p in per))})
    full = pd.DataFrame(rows)
    return full.drop(columns=["mean_full", "n_full"]), full


def cohort_table(band: str, D: pd.DataFrame) -> tuple:
    """Every cohort's own means [B3, B10], and the persons in each population cell."""
    rows = []
    for t in COHORTS:
        for f in (1, 0):
            for g in GROUPS:
                x = D[(D.t == t) & (D.female == f) & (D.grp == g)]
                n = len(x)
                rows.append({"band": band, "t": t, "sex": SEX[f], "group": GRP[g], "var": "n_persons",
                             "mean": float(n) if (n == 0 or n >= 5) else np.nan, "mean_full": float(n)})
                for v in COHORT_VARS + BASE_VARS:
                    y = x[v].dropna()
                    binary = v.split("_")[0] in BINARY or v == "base_emp"
                    full = float(y.mean()) if len(y) else np.nan
                    rows.append({"band": band, "t": t, "sex": SEX[f], "group": GRP[g], "var": v,
                                 "mean": full if cell_ok(y, binary) else np.nan, "mean_full": full})
    full = pd.DataFrame(rows)
    return full.drop(columns="mean_full"), full


def share_table(band: str, D: pd.DataFrame, vars_: list, by_cohort_hz: bool) -> tuple:
    """Shares per cohort x sex x origin for 0/1 diagnostics (links, occupation coverage)."""
    rows = []
    for v in vars_:
        for t in COHORTS:
            for f in (1, 0):
                for g in GROUPS:
                    y = D.loc[(D.t == t) & (D.female == f) & (D.grp == g), v].dropna()
                    if not len(y):
                        continue
                    full = float(y.mean())
                    rows.append({"band": band, "var": v, "t": t, "sex": SEX[f], "group": GRP[g],
                                 "share": full if cell_ok(y, True) else np.nan, "share_full": full})
    full = pd.DataFrame(rows)
    return (full.drop(columns="share_full") if len(full) else full), full


def stake_table(band: str, D: pd.DataFrame) -> tuple:
    """Careers inside and the move premium [ML, B11]: dlog_h1 by origin and destination a year on,
    cohort means averaged with equal weights. A (window, origin, sex) breakdown is withheld as a whole
    if any destination has fewer than MIN_N persons in any cohort [C1, C2]."""
    x = D[D["dlog_h1"].notna()].copy()
    x["dest"] = np.select([x["stayed_h1"] == 1, x["at_top_h1"] == 1], ["same employer", "moved to top"],
                          default="elsewhere")
    pre, post = windows("dlog_h1")
    rows = []
    for w, ts in (("before", pre), ("after", post)):
        for g in GROUPS:
            for f in (1, 0):
                block, ok_all = [], True
                for dest in ("same employer", "moved to top", "elsewhere"):
                    per = [x.loc[(x.t == t) & (x.female == f) & (x.grp == g) & (x.dest == dest), "dlog_h1"]
                           for t in ts]
                    ok = bool(ts) and all(p.size >= MIN_N for p in per)
                    ok_all &= ok
                    full = float(np.mean([p.mean() for p in per])) if (ts and all(p.size for p in per)) else np.nan
                    block.append({"band": band, "window": w, "origin": GRP[g], "sex": SEX[f], "dest": dest,
                                  "mean_dlog_h1": full})
                for r in block:
                    r["mean_full"] = r["mean_dlog_h1"]
                    if not ok_all:
                        r["mean_dlog_h1"] = np.nan
                rows += block
    full = pd.DataFrame(rows)
    return full.drop(columns="mean_full"), full


def holm(df: pd.DataFrame) -> pd.DataFrame:
    """Holm's step-down at 5 per cent over the primary family; p from the larger SE [B13]."""
    from math import erf, sqrt
    d = df.copy()
    d["se_max"] = d[["se_employer", "se_industry"]].max(axis=1)
    z = (d["value"] / d["se_max"]).abs()
    d["p"] = [2 * (1 - 0.5 * (1 + erf(v / sqrt(2)))) if np.isfinite(v) else np.nan for v in z]
    d["ci_lo"], d["ci_hi"] = d["value"] - 1.96 * d["se_max"], d["value"] + 1.96 * d["se_max"]
    d["primary"] = d["var"].isin(PRIMARY_VARS) & d["contrast"].isin(PRIMARY_CONTRASTS)
    fam = d[d["primary"] & d["p"].notna()].sort_values("p")
    m, reject, stop = len(fam), {}, False
    for i, (k, r) in enumerate(fam.iterrows()):
        rej = (not stop) and r["p"] <= 0.05 / (m - i)
        stop = stop or not rej
        reject[k] = rej
    d["holm_reject"] = [reject.get(k, False) if d.loc[k, "primary"] else np.nan for k in d.index]
    NOTES.append(f"primary family: {m} contrasts with a value (of {int(d['primary'].sum())}); "
                 f"Holm rejects {sum(reject.values())}")
    return d


# ----------------------------------------------------------------------
# summary
# ----------------------------------------------------------------------

def scale(v: str) -> tuple:
    if v.startswith("payrel") or v == "base_payrel":
        return 100.0, "per cent of the cohort's average pay"
    if v.split("_")[0] in BINARY:
        return 100.0, "percentage points"
    return 100.0, "log points"


SHOW = ["payrel_h1", "emp_h1", "epay_h1", "dlog_h1", "abvfl_h1", "at_top_h1", "occ_pay_h1",
        "office_h1", "payrel_h2", "payrel_m2", "payrel_m2x", "payrel_m3", "emp_m3", "epay_m3"]


def write_summary() -> None:
    L = ["116: PAY, EMPLOYMENT, EMPLOYERS AND OCCUPATIONS OF THE YOUNG AFTER SEPTEMBER 2022 (lane 47, v2)",
         "=" * 78, "", f"Run id: {RUN_ID}", f"Parts finished: {' '.join(DONE) or 'none yet'}",
         f"Minutes so far: {(time.time() - T0) / 60:.1f}", ""]
    for key, title in (("gate0", "GATE 0 (industry key, checked first):"),
                       ("gate1", "GATE 1 (22-25 and 26-30 stocks reproduce lane 46's n_start, 40 cells):"),
                       ("gate2", "GATE 2 (person by person: September-t pay and records, new pull vs lane 46's caches):"),
                       ("gate4", "GATE 4 (link rate of 2025 outcomes vs earlier cohorts, same horizon):")):
        if key in SUMMARY:
            L += [title] + [f"  {x}" for x in SUMMARY[key]] + [""]
    if "did" in SUMMARY and not FAILURES:          # audit F1: no results leave after a failed gate
        d = SUMMARY["did"]
        p = d[d["primary"] == True]  # noqa: E712
        L += ["PRIMARY FAMILY (fixed before the run): women - men, after minus before, among those starting",
              "at rest and outside; 95 per cent interval and p from the larger SE; Holm at 5 per cent over all.",
              "  payrel: per cent of the cohort's average pay; emp: percentage points; epay, dlog: log points x 100.",
              f"  {'band':<6} {'variable':<10} {'contrast':<18} {'value':>8} {'95% interval':>18} {'p':>7}  Holm"]
        for _, r in p.iterrows():
            if np.isfinite(r["value"]):
                L.append(f"  {r['band']:<6} {r['var']:<10} {r['contrast']:<18} {100 * r['value']:>+8.2f} "
                         f"[{100 * r['ci_lo']:>+7.2f},{100 * r['ci_hi']:>+7.2f}] {r['p']:>7.3f}  "
                         f"{'REJECTS' if r['holm_reject'] == True else ''}")  # noqa: E712
            else:
                L.append(f"  {r['band']:<6} {r['var']:<10} {r['contrast']:<18} {'suppressed':>8}")
        L += [""]
        for band, *_ in BANDS:
            g = d[(d.band == band) & d["var"].isin(SHOW)]
            if not len(g):
                continue
            L += [f"AGES {band}, EXPLORATORY: after minus before ('differs' = |t| >= 1.96 under both SEs)",
                  f"  {'variable':<11} {'contrast':<18} {'value':>8} {'SE emp':>7} {'[SE ind]':>9}  differs?"]
            for _, r in g.iterrows():
                fm = lambda v, w: f"{100 * v:>+{w}.2f}" if np.isfinite(v) else " " * (w - 1) + "."  # noqa: E731
                dif = ""
                if np.isfinite(r["value"]) and r["se_employer"] > 0 and r["se_industry"] > 0:
                    dif = "YES" if (abs(r["value"] / r["se_employer"]) >= 1.96
                                    and abs(r["value"] / r["se_industry"]) >= 1.96) else ""
                L.append(f"  {r['var']:<11} {r['contrast']:<18} {fm(r['value'], 8)} "
                         f"{fm(r['se_employer'], 7).replace('+', ' ')} [{fm(r['se_industry'], 7).replace('+', ' ')}]  {dif}")
            L += [""]
    if "stake" in SUMMARY and not FAILURES:
        s = SUMMARY["stake"]
        L += ["CAREERS INSIDE: one-year pay growth (log points x 100) by origin and where the main job is a year",
              "on; cohort means, equal weights; selected groups (associations). '.' = withheld as a whole."]
        for (band, w, o, sx), b in s.groupby(["band", "window", "origin", "sex"], sort=False):
            vals = "  ".join(f"{r['dest']}: " + (f"{100 * r['mean_dlog_h1']:+.1f}" if np.isfinite(r["mean_dlog_h1"]) else ".")
                             for _, r in b.iterrows())
            L.append(f"  {band:<6} {w:<7} {o:<8} {sx:<6} {vals}")
        L += [""]
    L += ["HOW TO READ IT",
          "  The primary family asks whether young women who started where the missing entrants came from",
          "  (rest, outside) fared worse afterwards than young men who started there. The populations are",
          "  broad: a small or null average does not show that the women who did not get in lost nothing;",
          "  read the intervals. 'origin triple' has the paper's form but not its population. h2 and m3",
          "  rest on one or two cohorts per window. Pay is measured in snapshot months only. The same",
          "  person can appear in several cohorts and in both the 21-24 and 22-25 bands; the bootstrap",
          "  resamples employers, not persons. epay, like dlog, covers only those employed then.", ""]
    if NOTES:
        L += ["NOTES:"] + [f"  {s115.small(n)}" for n in NOTES] + [""]
    fails = list(FAILURES)
    if "finished" not in SUMMARY:
        fails.append("run not finished (if the job has stopped, it was killed)")
    if FAILURES:
        fails.append("NO ANALYTICAL FILE WRITTEN (a gate failed); return code 1")
    L += ["FAILED: " + ("; ".join(fails) if fails else "none")]
    (OUT / "116_summary.txt").write_text("\n".join(L) + "\n", encoding="utf-8")


# ----------------------------------------------------------------------
# main
# ----------------------------------------------------------------------

def gate2(t: int, ids: set, s0: pd.DataFrame, P: pd.DataFrame) -> tuple:
    """Person by person: pay total and number of records equal in both pulls [A1]."""
    a = s0[s0.person_id.isin(ids)].groupby("person_id")["pay"].agg(["sum", "count"])
    b = P[P.person_id.isin(ids)].groupby("person_id")["pay"].agg(["sum", "count"])
    j = a.join(b, how="outer", lsuffix="_old", rsuffix="_new")
    bad = int((j.isna().any(axis=1) | (j["sum_old"] != j["sum_new"]) | (j["count_old"] != j["count_new"])).sum())
    return bad, len(j)


def main() -> int:
    global T0
    T0 = time.time()
    mc.Tee(OUT / "116_log.txt")
    print("=" * 70)
    print(f"116 v2: PAY, EMPLOYERS AND OCCUPATIONS -> {OUT.name} (run {RUN_ID})")
    print("=" * 70)
    write_summary()
    rc, conn_box = 0, []
    exports, internal = {}, {}
    for fname in ("pay_cells.csv", "pay_did.csv", "pay_cohorts.csv", "pay_stake.csv", "pay_links.csv",
                  "occ_coverage.csv"):
        (OUT / fname).unlink(missing_ok=True)            # [A2] no stale file beside a new summary
    try:
        preflight_key()
        DONE.append("gate0")
        fq_head, _, _ = s112.employers_and_groups()
        top = (fq_head == 4).astype(int)
        DONE.append("employers")
        P = {s: pulled("pay2", s, q_pay, P_COLS, (), conn_box) for s in PAY_DATES}
        E = pulled("epay", 2019, q_epay, E_COLS, (), conn_box, floats=("mean_lp",))
        O = {y: pulled("occ", y, q_occ, O_COLS, ("ssyk4", "ssyk_year"), conn_box) for y in OCC_YEARS}
        DONE.append("pulls")
        write_summary()
        F = month_frames(P, top)
        epay = employer_pay(E)
        occ, idx = occupations(O, P[(2019, "09")])
        del O, E
        for s in [s for s in P if s[1] != "09"]:
            del P[s]
        gc.collect()
        g1, g2, g4 = [], [], []
        for band, lo, hi, plo, phi, tag in BANDS:
            set_pull_band(plo, phi, tag)
            D = []
            for t in COHORTS:
                s0 = s115.pulled("sept", t, s115.q_sept, s115.S_COLS, conn_box)
                m0 = s115.main_jobs(s0, t)
                st = m0[m0["age"].between(lo, hi)][["person_id", "employer_id", "female", "age"]].copy()
                st["grp"] = st["employer_id"].map(top).fillna(OUTSIDE).astype(int)
                NOTES.append(f"{band} {t}: {fn((st.grp == OUTSIDE).sum())} persons start outside the headline "
                             f"set ({100 * (st.grp == OUTSIDE).mean():.1f} per cent)")
                if band in GATE1_BANDS:
                    for f in (1, 0):
                        for g in (1, 0):
                            got = int(((st.female == f) & (st.grp == g)).sum())
                            exp = EXPECT_STOCK.get((band, t, SEX[f], GRP[g]))
                            if got != exp:
                                FAILURES.append(f"gate 1 {band} {t} {SEX[f]} {GRP[g]}: {fn(got)} vs lane 46 {exp}")
                            g1.append(f"{band} {t} {SEX[f]:<5} {GRP[g]:<4} {got:,} vs {exp:,} "
                                      f"{'ok' if got == exp else 'MISS'}")
                bad, n = gate2(t, set(st["person_id"]), s0, P[(t, "09")])
                if bad:
                    FAILURES.append(f"gate 2 {band} {t}: {fn(bad)} of {fn(n)} persons differ between the pulls")
                g2.append(f"{band} {t}: {n:,} persons, {'all equal' if not bad else fn(bad) + ' DIFFER'}")
                d = outcomes(t, st, F, epay, occ, idx)
                num = [c for c in d.columns if c not in ("person_id", "employer_id", "female", "grp", "t")]
                d[num] = d[num].astype(np.float32)
                D.append(d)
                del s0, m0, st
                gc.collect()
            D = pd.concat(D, ignore_index=True)
            # gate 3 (revised after lane 47 run 2): a headline cell with no current occupation code in
            # November t or t+1 blanks the OCCUPATION outcomes of that cohort in this band (noted); it no
            # longer blocks the pay results, which do not use occupation.
            for t in sorted(D["t"].unique()):
                x = D[(D.t == t) & (D.grp != OUTSIDE)]
                if x["cov_t"].isna().all():
                    continue
                cov = x.groupby(["female", "grp"])[["cov_t", "cov_t1"]].mean()
                # ZF: a label or covariate, not a count: zero is the stated category for rows the rule does not apply to.
                if (cov.fillna(0) == 0).any().any():
                    D.loc[D.t == t, list(OCC_VARS)] = np.nan
                    OCC_BLANKED.append(f"{band} {t}")
                    NOTES.append(f"gate 3: {band} cohort {t}: a headline cell has no current occupation code in "
                                 f"November {t} or {t + 1}; occupation outcomes blanked for that cohort "
                                 f"(coverage cov_t {100 * x['cov_t'].mean():.1f}, cov_t1 {100 * x['cov_t1'].mean():.1f} per cent)")
            for hz in ("m2", "m3"):                      # gate 4: 2025 outcomes link [B9]
                dy = HZ[hz][0]
                t25 = 2025 - dy
                if t25 in COHORTS:
                    r25 = float(D.loc[D.t == t25, f"link_{hz}"].mean())
                    early = [float(D.loc[D.t == t, f"link_{hz}"].mean()) for t in COHORTS
                             if t < t25 and D.loc[D.t == t, f"link_{hz}"].notna().any()]
                    ref = float(np.mean(early)) if early else np.nan
                    ok = not (np.isfinite(ref) and r25 < LINK_FLOOR * ref)
                    if not ok:
                        FAILURES.append(f"gate 4 {band} {hz}: 2025 link rate {r25:.3f} vs {ref:.3f} earlier")
                    g4.append(f"{band} {hz} (cohort {t25}, May 2025): {r25:.3f} vs earlier {ref:.3f} "
                              f"{'ok' if ok else 'MISS'}")
            SUMMARY["gate1"], SUMMARY["gate2"], SUMMARY["gate4"] = g1, g2, g4
            for name, fnc in (("cells", lambda: cells_table(band, D)), ("cohorts", lambda: cohort_table(band, D)),
                              ("links", lambda: share_table(band, D, [f"link_{hz}" for hz in HZ], True)),
                              ("occ_coverage", lambda: share_table(band, D, ["cov_t", "cov_t1", "cov_both",
                                                                             "cov_index"], True)),
                              ("stake", lambda: stake_table(band, D))):
                safe, full = fnc()
                exports.setdefault(name, []).append(safe)
                internal.setdefault(name, []).append(full)
            M = employer_matrix(D)
            cols = list(M.columns)
            grp_e = M.index.map(top).to_series().fillna(OUTSIDE).astype(int).to_numpy()
            X = M.to_numpy()
            sums = [X[grp_e == g].sum(axis=0) for g in GROUPS]
            point = contrasts(*sums, cols)
            raw = contrasts(*sums, cols, safe=False)
            sd_e, fin_e = bootstrap(X, grp_e, M.index.to_numpy(), cols, f"employer ({band})")
            ind = np.asarray(s115.industry_groups(M.index))
            Xi = pd.DataFrame(X).groupby([ind, grp_e]).sum()          # industry x group blocks [A6]
            sd_i, fin_i = bootstrap(Xi.to_numpy(np.float32), Xi.index.get_level_values(1).to_numpy(),
                                    Xi.index.get_level_values(0).to_numpy(), cols, f"industry ({band})")
            rows = [{"band": band, "var": v, "contrast": k, "value": float(point[(v, k)]),
                     "se_employer": sd_e[(v, k)], "se_industry": sd_i[(v, k)],
                     "value_full": float(raw[(v, k)]), "finite_emp": fin_e[(v, k)], "finite_ind": fin_i[(v, k)]}
                    for v in BOOT_VARS for k in CONTRASTS]
            exports.setdefault("did", []).append(pd.DataFrame(rows))
            DONE.append(f"band_{band}")
            write_summary()
            del D, M, X, Xi
            gc.collect()
        did = holm(pd.concat(exports["did"], ignore_index=True))
        internal["did"] = [did]
        safe = did.drop(columns=["value_full"]).copy()
        safe.loc[safe["value"].isna(), ["se_employer", "se_industry", "se_max", "p", "ci_lo", "ci_hi",
                                        "finite_emp", "finite_ind"]] = np.nan              # audit F3
        exports["did"] = [safe]
        SUMMARY["did"] = safe
        SUMMARY["stake"] = pd.concat(exports["stake"], ignore_index=True)
        idir = OUT / "internal_DO_NOT_EXPORT"
        idir.mkdir(exist_ok=True)
        for name, parts in internal.items():
            pd.concat(parts, ignore_index=True).assign(run_id=RUN_ID).to_csv(idir / f"{name}_full.csv", index=False)
        (idir / "README.txt").write_text(
            f"Unblanked values of 116 (lane 47, run {RUN_ID}). For the authors to read on the server.\n"
            "NOT FOR EXPORT: some values rest on fewer than 5 persons.\n", encoding="utf-8")
        NOTES.append("unblanked values kept inside MONA in output_116/internal_DO_NOT_EXPORT/ (not for export)")
        if FAILURES:
            rc = 1                                       # [A2] no analytical export after a failed gate
        else:
            names = {"cells": "pay_cells.csv", "did": "pay_did.csv", "cohorts": "pay_cohorts.csv",
                     "stake": "pay_stake.csv", "links": "pay_links.csv", "occ_coverage": "occ_coverage.csv"}
            for name, fname in names.items():
                pd.concat(exports[name], ignore_index=True).assign(run_id=RUN_ID).to_csv(OUT / fname, index=False)
        SUMMARY["finished"] = True
    except BaseException as ex:
        print(f"FAILED: {type(ex).__name__}: {ex}")
        traceback.print_exc()
        FAILURES.append(f"{type(ex).__name__}: {s115.small(str(ex)[:200])}")
        rc = 1
    for c in conn_box:
        try:
            c.close()
        except Exception:
            pass
    write_summary()
    print(f"116 finished in {(time.time() - T0) / 60:.1f} min, rc={rc}")
    return rc


if __name__ == "__main__":
    sys.exit(main())
