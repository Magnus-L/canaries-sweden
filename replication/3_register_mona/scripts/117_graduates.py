#!/usr/bin/env python3
"""
117_graduates.py (v2) -- lane 48, second round (EL67898R1): the Swedish
                    benchmark. Nordström Skans and Sokolow Romin's (SSR)
                    graduate design rebuilt in our data, then extended by sex,
                    by where the graduates earn, and inside our own 22-25
                    arrivals account (script 115).

======================================================================
  RUNS IN MONA. New SQL: LISA Individ 2015-2023 for post-secondary
  graduation cohorts 2017-2023 (graduation year, level, field, student
  aid, sex, birth year); September 2019-2024 main jobs with the holders'
  education, aggregated by employer (yearly employer classification);
  monthly AGI January 2019 - June 2025 for the candidate graduates only.
  Caches D_*_v2_* (v1 caches are never read). Writes output_117/ and, for
  the unblanked tables, output_117_internal/ (NOT for export).
  Budget: 90-180 minutes (78 monthly pulls, six September workforce pulls).
======================================================================

WHY (ML, 6 Dec 2026). SSR (working paper of 29 Sep 2026; Tillväxtanalys
2026:17) find, with newer data than ours: (1) earnings 1.5-2.5 years after
graduation fell about 5 per cent per year since 2023 more in the most
AI-exposed fields than in the least; (2) the share of recent graduates
working at the most exposed quartile of firms fell 8 pp since January 2023,
net of education group and age, "although employment is not falling". We
must say how our results relate to theirs. This script rebuilds both on one
population and adds what only person-level follow-up gives: sex; where the
earnings of graduates are made (by employer category, month by month); the
exact split of SSR's field slope into those categories; and how many of the
arrivals in our own 22-25 account are graduates.

v2 (6 Dec 2026) implements the ChatGPT review of v1 as triaged in
notes/chatgpt-code-review-lane48_2026-12-06.md (IDs in brackets below).

WHAT IS THEIRS AND WHAT DIFFERS (stated, not hidden)
  Graduates: post-secondary graduation in year g (LISA ExamAr = g; level 5-7
    on the one-digit old SUN scale, as script 113); student aid in g below
    the 40th percentile of aid recipients at the same level [2.4: the level
    is the modern SUN2020 first digit for g >= 2019, where LISA carries it,
    the old scale for 2017-18]; some aid in g-1 or g-2; under 35 at the
    outcome. A graduate whose level has no threshold is DROPPED, never
    waived; more than 1 per cent such is a gate-1 failure [1.6]. Not
    replicated: their exclusion of 'partial completion' categories (their
    code list could not be confirmed; stated) [2.5]. Cohorts 2017-2023
    (theirs to 2024: our LISA ends in 2023). A person with two degrees in
    2017-2023 is in both cohorts, as in theirs.
  Field: SCB's utbildningsgrupp via Erik Engberg's SUN2020 key (105 groups;
    theirs 97). For g < 2019 the field is read from Individ_2019 (a 2017-18
    graduate with a further degree by 2019 gets that degree's field) [2.7].
    Codes are canonicalised (text, trimmed, '.0' dropped, digits zero-padded
    to 3 and 4 characters) before every join [1.3]; a field needs 20+
    occupation-coded holders in 2019 for an exposure. Gate 1 fails if under
    70 per cent of a cohort x sex has a field exposure [1.2].
  Field exposure: Eloundou beta averaged over the 2019 occupations of the
    field's holders (all ages), as theirs; DAIOE beside it (ours).
  Employers [2.1, 2.2, 1.1, 1.2]: classified each year from the September
    workforce (main jobs paying 5,000 SEK or more; education from
    Individ_min(year, 2023)); a month uses the classification of the latest
    September at or before it (January-August 2019 use September 2019).
    Categories: SSR-Q4 (private, 6+ such workers, at least half of them
    with a field exposure, and workforce exposure above the 2019 cutoff),
    other private (the rest of that eligible set), excluded sectors (SNI
    64-66, 68, 84-88, 92, as their appendix), small private (under 6),
    unclassified (no industry code, under half coded, or not in that
    September's workforce). The cutoff is the employment-weighted 75th
    percentile of eligible 2019 employers' exposure, a number, fixed after
    2019 [2.2]; employers at the cutoff are not in Q4. Theirs reclassify
    each period; ours yearly. Sensitivities: the 2019 classification frozen
    (v1's), and unknown-industry employers treated as private.
  Employment [2.6]: a month in which the HIGHEST-PAYING job pays 5,000 SEK
    or more (their text); 6,000 SEK is run through every analysis as the
    check (A: employment and earnings if employed; B; C), not only employment. Theirs index 5,000 SEK in January
    2019 to contractual wage growth; ours fixed.
  Window: 12 months from July g+1 to June g+2, as theirs. Base cohort 2018.
    Cohort 2017 is used only for the monthly series. Earnings nominal SEK;
    the field outcome is the per-cent change (ratio minus one), as theirs.

OUTPUTS (aggregates only; no field-level table leaves the server)
  A. Field slopes (theirs, Fig. 4.7): for each cohort g = 2019-2023 the
     weighted regression across fields (10+ graduates in g and in 2018) of
     the per-cent change in mean window earnings (zeros kept) on field
     exposure; employment 4+ months (5,000 and 6,000); earnings if employed.
     Women and men on the COMMON field set, and the women-men slope directly
     (difference regression, HC1 and a field bootstrap) [3.5]. The earnings
     slope split EXACTLY into contributions by employer category, summed
     month by month over the window (the parts add to the slope) [3.4, 3.2].
     Unidentified slopes are NaN, never a crash [1.5].
  B. Graduate share at exposed employers (theirs, Fig. 4.8), monthly January
     2019 - June 2025, among graduates of cohort year(m)-2 employed at an
     eligible private employer. PRIMARY: their linear probability model
     (month dummies, field fixed effects, quadratic in exact age), estimated
     exactly from month x field x age cells, coefficient relative to January
     2023 with heteroskedasticity-robust SE; all, women, men, women-men
     [2.3]; graduates without a field form their own 'none' group. Variants: 6,000 SEK; 2019 classification frozen; unknown
     industry as private; our headline top as a share of all employed.
     Raw and directly standardised shares as sensitivity.
  C. Where graduates are in June g+2 (accounting, not a flow) [3.3, 3.6]:
     SSR-Q4, other private, excluded sector, small private, unclassified,
     employed below the threshold, no pay; and mean window earnings made at
     each employer category (all graduates, zeros kept: the unconditional
     split, primary) and mean window earnings by June destination
     (conditional, descriptive only). Women and men, cohorts before
     (2018-2020) and after (2022-2023), women-men change, bootstrap SE over
     fields.
  E. Graduates inside our 22-25 arrivals account [3.1]: script 115's
     classification (main job = its single highest record, any pay; headline employers; top quartile;
     ages 22-25) applied to the 2017-2023 graduation candidates, September t
     to September t+1 and to May t+1, by sex, by whether the person had
     graduated by year t; joining and leaving components and stocks. Divided
     offline by the exported 115 account, it gives the share of the
     from-rest / aged-in shortfall that is graduates. Column 'scheme':
     'by_t' (earliest degree by t, or later) and, from lane 50, 'recent', a
     pool of fixed width: a degree (any, not only the earliest) in t-2 or
     t-1; else in t; else only before t-2 (graduates_later rows only under
     by_t). The by_t pool grows each year; the recent pool does not.

GATES (a miss is a FAILURE: return code 1, no analytical file; the run goes
on to the end so every pull is cached and the internal tables are written)
  0. inputs: industry key, education key (hash), Eloundou scores.
  1. each cohort 2018-2023 has 1,000+ graduates; aid thresholds for 99+ per
     cent; 70+ per cent of each cohort x sex has a field exposure.
  2. link: half of each cohort has a payroll record in its window.
  3. SSR-Q4 holds 15-35 per cent of eligible 2019 workers.

DISCLOSURE [4.1-4.7]. Shares need 10+ persons and 5+ with and without, and
are published only when the cell passes for women AND men (in C no 'all' share is
published; in B's raw and standardised series 'all' is shown where both sexes pass); a destination failing anywhere is merged into
'combined_small' before anything is computed, so complements reveal nothing;
shares rounded to 3 decimals, SEK to the nearest 100, counts to the nearest
10 (cells under 10 blank). Slopes rest on fields with 10+ graduates per sex.
No employer counts anywhere in text; the log prints counts only through the
formatter; the log is not for export. Unblanked tables go to
output_117_internal/, outside the export folder.

EXPORT: output_117/117_summary.txt, grad_slopes.csv, grad_q4_lpm.csv,
grad_q4_series.csv, grad_destinations.csv, grad_account.csv. Every file
carries the run id. NOT 117_log.txt, NOT output_117_internal/.
"""
import gc
import hashlib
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

OUT = HERE / os.environ.get("CANARIES_117_OUT", "output_117")
OUT.mkdir(parents=True, exist_ok=True)
CACHE = mc.CACHE_DIR
VERSION = "v2"                                     # in every cache name [1.7]
RUN_ID = time.strftime("117-%Y%m%d-%H%M%S")
COHORTS = (2017, 2018, 2019, 2020, 2021, 2022, 2023)
EARN_COHORTS = (2018, 2019, 2020, 2021, 2022, 2023)
BASE_COHORT = 2018
BEFORE, AFTER = (2018, 2019, 2020), (2022, 2023)
MONTHS = [(y, m) for y in range(2019, 2026) for m in range(1, 13) if (y, m) <= (2025, 6)]
CLASS_YEARS = (2019, 2020, 2021, 2022, 2023, 2024)
REF_MONTH = (2023, 1)
AID_SCALE = os.environ.get("CANARIES_117_AIDSCALE", "modern")   # 'old': the aid percentile on the old SUN scale
BASES = (2018, 2019)
TAG = "_oldaid" if AID_SCALE == "old" else ""                    # distinct export names (lane 46 lesson)                                             # A's base cohort: theirs (2018) and the check (2019)
THRESH, THRESH_CHECK = 5000, 6000
THRS = {"5": THRESH, "6": THRESH_CHECK}
AGE_MAX = 34                                       # under 35 at the outcome
P40 = 0.40
MIN_EMP_SIZE = 6
MIN_CODED = 0.5                                    # share of an employer's workers with a field exposure
MIN_FIELD_COVER = 0.70
MAX_NO_THRESHOLD = 0.01
NONPRIVATE_2D = {"64", "65", "66", "68", "84", "85", "86", "87", "88", "92"}
KEY_FILE = "I_industry_key.parquet"
EDU_KEY = mc.SHARE + r"\utb_grupp2_sun2020_niva3_inr4_nyckel.dta"
EDU_KEY_SHA256 = "c760361ba21554951a0744ee00de2f02f22f2e021b87f0863d9ece049e786637"
ELOUNDOU_FILE, ELOUNDOU_COL = "eloundou_ssyk4.dta", "eloundou_score"
MIN_N, MIN_FIELD = 10, 10
N_BOOT = int(os.environ.get("CANARIES_117_BOOT", "300"))
SEED = 117
CATS = ("q4", "oth", "excl", "small", "uncl")
CAT_LABEL = {"q4": "ssr_q4", "oth": "other_private", "excl": "excluded_sector",
             "small": "small_private", "uncl": "unclassified"}
DESTS = tuple(CAT_LABEL[c] for c in CATS) + ("below_threshold", "no_pay")
AGE_BANDS = ((15, 25), (26, 29), (30, 34))         # standardisation cells (sensitivity only)
ACC_LO, ACC_HI = 22, 25                            # script 115's band

NOTES: list = []
FAILURES: list = []
DONE: list = []
SUMMARY: dict = {}
T0 = time.time()
SEX = {1: "women", 0: "men"}


def _mod(fname: str, name: str):
    import importlib.util
    spec = importlib.util.spec_from_file_location(name, HERE / fname)
    m = importlib.util.module_from_spec(spec)
    sys.modules[name] = m
    spec.loader.exec_module(m)
    return m


s112 = _mod("112_destinations.py", "s112_for_117")
s112.NOTES = NOTES


def fn(n) -> str:
    """A count for text: nearest 10, and 'fewer than 10' below that [4.4]."""
    n = int(n)
    return "fewer than 10" if 0 < n < 10 else f"{int(round(n, -1)):,}"


def r10(n: float) -> float:
    return float(round(n, -1)) if n >= MIN_N else np.nan


def internal_dir() -> Path:
    d = OUT.parent / f"{OUT.name}_internal"                  # outside the export folder [4.7]
    d.mkdir(parents=True, exist_ok=True)
    return d


# ----------------------------------------------------------------------
# canonicalisers [1.3, 1.4]
# ----------------------------------------------------------------------

def norm_code(s: pd.Series, width: int = 0) -> pd.Series:
    """Codes as trimmed lower-case text without a trailing '.0'; digit-only codes zero-padded."""
    out = s.astype("string").str.strip().str.lower().str.replace(r"\.0$", "", regex=True)
    out = out.where(out.notna() & ~out.isin(["", "nan", "<na>", "none"]), other=pd.NA)
    if width:
        dig = out.str.fullmatch(r"\d+").fillna(False).astype(bool)
        out = out.where(~dig, out.str.zfill(width))
    return out


def norm_id(x) -> pd.Index:
    """Employer ids as text without a trailing '.0', so ints and strings join."""
    return pd.Index(pd.Series(x).astype(str).str.strip().str.replace(r"\.0$", "", regex=True))


# ----------------------------------------------------------------------
# inputs (gate 0)
# ----------------------------------------------------------------------

def load_edu_key() -> pd.DataFrame:
    p = Path(EDU_KEY)
    if not p.exists():
        raise RuntimeError(f"gate 0: education key not on the share ({p.name})")
    got = hashlib.sha256(p.read_bytes()).hexdigest()
    if got != EDU_KEY_SHA256:
        raise RuntimeError(f"gate 0: education key hash {got[:16]}... is not the delivered key")
    k = pd.read_stata(str(p), convert_categoricals=False).rename(
        columns={"sun2020niva_3_kod": "niva", "sun2020inr_4_kod": "inr", "utb_grupp2": "grp"})
    k["niva"], k["inr"] = norm_code(k["niva"], 3), norm_code(k["inr"], 4)
    k["grp"] = norm_code(k["grp"])
    k = k.dropna(subset=["niva", "inr", "grp"])
    if k.duplicated(["niva", "inr"]).any():
        raise RuntimeError("gate 0: education key not unique on niva x inr")
    return k[["niva", "inr", "grp"]]


def load_eloundou() -> pd.DataFrame:
    p = Path(mc.SHARE) / ELOUNDOU_FILE
    if not p.exists():
        raise RuntimeError(f"gate 0: {ELOUNDOU_FILE} not on the share")
    d = pd.read_stata(str(p), convert_categoricals=False)
    d["ssyk4"] = norm_code(d["ssyk4"], 4)
    d = d.rename(columns={ELOUNDOU_COL: "elo"})[["ssyk4", "elo"]].dropna().drop_duplicates("ssyk4")
    if not 300 <= len(d) <= 500:
        raise RuntimeError(f"gate 0: {ELOUNDOU_FILE} has {len(d)} codes")
    return d


def load_daioe() -> pd.DataFrame:
    d = (pd.read_stata(mc.DAIOE_PATH, convert_categoricals=False) if mc.DAIOE_PATH.endswith(".dta")
         else pd.read_csv(mc.DAIOE_PATH))
    d["ssyk4"] = norm_code(d["ssyk4"], 4)
    return d.rename(columns={"pctl_rank_genai": "daioe"})[["ssyk4", "daioe"]].dropna().drop_duplicates("ssyk4")


def load_industry() -> pd.Series:
    """Employer id (text) -> 3-digit industry code (text, zero-padded)."""
    key = mc.read_cache(CACHE / KEY_FILE, require=["employer_id", "ind3"])
    if key is None:
        raise RuntimeError(f"gate 0: {KEY_FILE} not on the share")
    ids = norm_id(key["employer_id"])                    # script 80 writes ids as text (audit F1)
    s = pd.Series(norm_code(key["ind3"], 3).to_numpy(), index=ids)
    dup = s.index.duplicated()
    if dup.any():                                        # v2 audit F5: counted, first code kept
        NOTES.append(f"industry key: {100 * dup.mean():.3f} per cent of rows repeat an id (first code kept)")
    return s[~dup]


def two_digit(ids: pd.Index, ind: pd.Series) -> pd.Series:
    """2-digit industry of each employer id (any id type); NA where the key has none [1.1]."""
    v = ind.reindex(norm_id(ids)).to_numpy()
    return pd.Series(v, index=ids, dtype="string").str.slice(0, 2)


# ----------------------------------------------------------------------
# SQL
# ----------------------------------------------------------------------

def lvl(y: int) -> str:
    return "Sun2000niva_old" if y <= 2018 else "Sun2020Niva_Old"


def plev(g: int, a: str = "") -> str:
    """The level that partitions the aid percentile: modern SUN2020 first digit from 2019 [2.4];
    with CANARIES_117_AIDSCALE=old the old one-digit scale in every year (no break at 2019)."""
    p = f"{a}." if a else ""
    if AID_SCALE == "old":
        return f"LEFT(LTRIM({p}{lvl(g)}), 1)"
    return f"LEFT(LTRIM({p}Sun2020Niva), 1)" if g >= 2019 else f"LEFT(LTRIM({p}{lvl(g)}), 1)"


FIELD_YEAR: dict = {}


def field_year(g: int, conn) -> int:
    """The LISA year the field is read from: the graduation year itself where Individ_g carries
    SUN 2020 inriktning, else 2019 (lane 48 run 2: a 2018 base read in 2019 may break the slope)."""
    if g >= 2019:
        return g
    try:
        pd.read_sql(f"SELECT TOP 0 Sun2020Niva, Sun2020Inr FROM dbo.Individ_{g}", conn)
        return g
    except Exception:                                               # noqa: BLE001
        return 2019


def cand_cte() -> str:
    """Candidate graduates: highest education completed in g at post-secondary level, g in COHORTS."""
    parts = [f"""SELECT P1207_LopNr_PersonNr AS person_id FROM dbo.Individ_{g}
                 WHERE TRY_CAST(ExamAr AS INT) = {g} AND LEFT(LTRIM({lvl(g)}), 1) IN ('5','6','7')"""
             for g in COHORTS]
    return "cand AS (SELECT DISTINCT person_id FROM (" + " UNION ALL ".join(parts) + ") u)"


def q_grad(g: int, conn) -> pd.DataFrame:
    """Cohort g: graduation, levels, sex, birth year, student aid in g; field from Individ_max(g,2019)."""
    fy = field_year(g, conn)
    q = f"""SELECT i.P1207_LopNr_PersonNr AS person_id, {fy} AS field_year,
               LEFT(LTRIM(i.{lvl(g)}), 1) AS level, {plev(g, 'i')} AS plevel,
               CASE WHEN LTRIM(RTRIM(i.Kon)) = '2' THEN 1 ELSE 0 END AS female,
               TRY_CAST(i.FodelseAr AS INT) AS birth_year,
               COALESCE(TRY_CAST(i.StudMed AS BIGINT), 0) AS aid_g,
               LTRIM(RTRIM(f.Sun2020Niva)) AS niva, LTRIM(RTRIM(f.Sun2020Inr)) AS inr
        FROM dbo.Individ_{g} i
        LEFT JOIN dbo.Individ_{fy} f ON f.P1207_LopNr_PersonNr = i.P1207_LopNr_PersonNr
        WHERE TRY_CAST(i.ExamAr AS INT) = {g} AND LEFT(LTRIM(i.{lvl(g)}), 1) IN ('5','6','7')
          AND LTRIM(RTRIM(i.Kon)) IN ('1','2')"""
    return pd.read_sql(q, conn)


def q_aid(y: int, conn) -> pd.DataFrame:
    """Student aid in year y for every candidate graduate."""
    q = f"""WITH {cand_cte()}
        SELECT i.P1207_LopNr_PersonNr AS person_id, COALESCE(TRY_CAST(i.StudMed AS BIGINT), 0) AS aid
        FROM dbo.Individ_{y} i JOIN cand c ON c.person_id = i.P1207_LopNr_PersonNr"""
    return pd.read_sql(q, conn)


def q_p40(g: int, conn) -> pd.DataFrame:
    """The 40th percentile of student aid among recipients at each level in g (post-secondary on the
    old scale; partitioned by the modern level from 2019)."""
    q = f"""SELECT DISTINCT {plev(g)} AS plevel,
               PERCENTILE_CONT({P40}) WITHIN GROUP (ORDER BY TRY_CAST(StudMed AS FLOAT))
                   OVER (PARTITION BY {plev(g)}) AS p40
        FROM dbo.Individ_{g}
        WHERE TRY_CAST(StudMed AS FLOAT) > 0 AND LEFT(LTRIM({lvl(g)}), 1) IN ('5','6','7')"""
    return pd.read_sql(q, conn)


TEMP = {"ok": None}


def ensure_cand(conn) -> bool:
    """The candidate list as a session temporary table, built once: the 78 monthly pulls then join it
    instead of rescanning seven Individ years each time. Falls back to the CTE if not allowed."""
    if TEMP["ok"] is None:
        try:
            cur = conn.cursor()
            cur.execute(f"""IF OBJECT_ID('tempdb..#cand') IS NULL
                BEGIN WITH {cand_cte()} SELECT person_id INTO #cand FROM cand END""")
            conn.commit()
            TEMP["ok"] = True
            NOTES.append("monthly pulls join a session temporary table of candidates")
        except Exception as ex:                                     # noqa: BLE001
            TEMP["ok"] = False
            NOTES.append(f"temporary table not available ({type(ex).__name__}); monthly pulls use the CTE")
    return TEMP["ok"]


def q_month(ym: tuple, conn) -> pd.DataFrame:
    """Every payroll record of a candidate graduate in month ym."""
    src = f"{s112.agi(ym[0], f'{ym[1]:02d}')} agi"
    if ensure_cand(conn):
        q = f"""SELECT agi.P1207_LOPNR_PERSONNR AS person_id, agi.P1207_LOPNR_PEORGNR AS employer_id,
                   COALESCE(TRY_CAST(agi.KONTANT_ERSATTNING_ULAG_AG AS BIGINT), 0) AS pay
            FROM {src} JOIN #cand c ON c.person_id = agi.P1207_LOPNR_PERSONNR
            WHERE agi.P1207_LOPNR_PEORGNR IS NOT NULL"""
    else:
        q = f"""WITH {cand_cte()}
            SELECT agi.P1207_LOPNR_PERSONNR AS person_id, agi.P1207_LOPNR_PEORGNR AS employer_id,
                   COALESCE(TRY_CAST(agi.KONTANT_ERSATTNING_ULAG_AG AS BIGINT), 0) AS pay
            FROM {src} JOIN cand c ON c.person_id = agi.P1207_LOPNR_PERSONNR
            WHERE agi.P1207_LOPNR_PEORGNR IS NOT NULL"""
    return pd.read_sql(q, conn)


def q_empedu(y: int, conn) -> pd.DataFrame:
    """September-y main jobs paying THRESH or more, counted by employer x education cell (education
    from Individ_min(y, 2023)) [2.1]."""
    iy = min(y, 2023)
    q = f"""WITH r AS (
            SELECT agi.P1207_LOPNR_PERSONNR AS person_id, agi.P1207_LOPNR_PEORGNR AS employer_id,
                   COALESCE(TRY_CAST(agi.KONTANT_ERSATTNING_ULAG_AG AS BIGINT), 0) AS pay
            FROM {s112.agi(y, "09")} agi WHERE agi.P1207_LOPNR_PEORGNR IS NOT NULL),
        tot AS (SELECT person_id, employer_id, SUM(pay) AS pay FROM r GROUP BY person_id, employer_id),
        mj AS (SELECT person_id, employer_id, pay,
                      ROW_NUMBER() OVER (PARTITION BY person_id ORDER BY pay DESC, employer_id) AS rn
               FROM tot)
        SELECT mj.employer_id, LTRIM(RTRIM(i.Sun2020Niva)) AS niva, LTRIM(RTRIM(i.Sun2020Inr)) AS inr,
               COUNT(*) AS n
        FROM mj LEFT JOIN dbo.Individ_{iy} i ON i.P1207_LopNr_PersonNr = mj.person_id
        WHERE mj.rn = 1 AND mj.pay >= {THRESH}
        GROUP BY mj.employer_id, LTRIM(RTRIM(i.Sun2020Niva)), LTRIM(RTRIM(i.Sun2020Inr))"""
    return pd.read_sql(q, conn)


def q_weights(conn) -> pd.DataFrame:
    """Persons per (niva, inr, ssyk4) in Individ 2019 with an occupation (script 47's pull)."""
    q = """SELECT LTRIM(RTRIM(Sun2020Niva)) AS niva, LTRIM(RTRIM(Sun2020Inr)) AS inr,
               RIGHT('0000' + CAST(Ssyk4_2012_J16 AS VARCHAR(4)), 4) AS ssyk4, COUNT(*) AS n
        FROM dbo.Individ_2019
        WHERE Sun2020Niva IS NOT NULL AND LTRIM(Sun2020Niva) <> ''
          AND Sun2020Inr IS NOT NULL AND LTRIM(Sun2020Inr) <> ''
          AND Ssyk4_2012_J16 IS NOT NULL AND LTRIM(Ssyk4_2012_J16) <> ''
        GROUP BY LTRIM(RTRIM(Sun2020Niva)), LTRIM(RTRIM(Sun2020Inr)), Ssyk4_2012_J16"""
    return pd.read_sql(q, conn)


def schema_check(conn) -> None:
    """Every table and column the run will read, months included [1.8]."""
    checks = [(f"dbo.Individ_{y}", f"P1207_LopNr_PersonNr, ExamAr, {lvl(y)}, Kon, FodelseAr, StudMed")
              for y in range(2015, 2024)] + \
             [(f"dbo.Individ_{y}", "Sun2020Niva, Sun2020Inr, Ssyk4_2012_J16") for y in range(2019, 2024)] + \
             [(s112.agi(y, f"{m:02d}"), "P1207_LOPNR_PERSONNR, P1207_LOPNR_PEORGNR, KONTANT_ERSATTNING_ULAG_AG")
              for (y, m) in MONTHS]
    bad = []
    for tbl, c in checks:
        try:
            pd.read_sql(f"SELECT TOP 0 {c} FROM {tbl}", conn)
        except Exception as ex:
            bad.append(f"{tbl} ({c}): {type(ex).__name__}: {str(ex)[:160]}")
    (OUT / "117_schema_check.txt").write_text(
        "\n".join([f"run {RUN_ID}: {len(checks)} table checks"] + (bad or ["all present"])) + "\n",
        encoding="utf-8")
    if bad:
        raise RuntimeError("schema check failed: " + " | ".join(bad[:3]))


def load_grads(conn_box: list) -> dict:
    """Cohorts 2019+ from the v2 cache; 2017-18 re-pulled with the field from their own year where LISA
    has it ('gradf'). With the old aid scale, plevel is replaced by the old level for every cohort."""
    G = {}
    for g in COHORTS:
        kind = "grad" if g >= 2019 else "gradf"
        G[g] = pulled(kind, g, q_grad, conn_box, text=("level", "plevel", "niva", "inr"), floats=("birth_year",))
        if "field_year" in G[g].columns:
            NOTES.append(f"cohort {g}: field read from LISA {int(G[g]['field_year'].iloc[0]) if len(G[g]) else '?'}")
        if AID_SCALE == "old":
            G[g] = G[g].assign(plevel=G[g]["level"])
    if AID_SCALE == "old":
        NOTES.append("aid percentile on the OLD one-digit SUN scale in every cohort (sensitivity run)")
    return G


ID_COLS = ("person_id", "employer_id")
REQUIRE = {"grad": ["person_id", "level", "plevel", "female", "birth_year", "aid_g", "niva", "inr"],
           "gradf": ["person_id", "field_year", "level", "plevel", "female", "birth_year", "aid_g", "niva", "inr"],
           "gp40old": ["plevel", "p40"],
           "gaid": ["person_id", "aid"], "gp40": ["plevel", "p40"],
           "gmon": ["person_id", "employer_id", "pay"], "empedu": ["employer_id", "niva", "inr", "n"],
           "gw": ["niva", "inr", "ssyk4", "n"]}


def pulled(kind: str, key, f_, conn_box: list, text: tuple = (), floats: tuple = ()) -> pd.DataFrame:
    """Cache-first pull. The cache name carries the definition version and the cache is validated
    against the columns this version reads [1.7]. Ids that do not parse are dropped and counted,
    never set to 0 [1.4]."""
    name = f"{key[0]}{key[1]:02d}" if isinstance(key, tuple) else str(key)
    f = CACHE / f"D_{kind}_{VERSION}_{name}.parquet"
    c = mc.read_cache(f, require=REQUIRE.get(kind)) if mc.cache_ok(f) else None
    if c is not None:
        return c
    if not conn_box:
        conn_box.append(s112.open_conn())
        schema_check(conn_box[0])
        DONE.append("schema")
    s = time.time()
    c = f_(key, conn_box[0]) if key is not None else f_(conn_box[0])
    bad = pd.Series(False, index=c.index)
    for col in c.columns:
        if col in ID_COLS:
            v = pd.to_numeric(c[col], errors="coerce")
            bad |= v.isna() | (v != np.floor(v))
            c[col] = v
        elif col in text:
            c[col] = c[col].astype("string").str.strip()
        elif col in floats:
            c[col] = pd.to_numeric(c[col], errors="coerce").astype("float64")
        else:
            # ZF: type coercion of a count or key, not a panel fill: the key is filtered IS NOT NULL or n > 0 and a null count means no record on this row.
            c[col] = pd.to_numeric(c[col], errors="coerce").fillna(0).astype("int64")
    if bad.any():
        NOTES.append(f"{kind} {name}: {fn(bad.sum())} rows with a malformed id dropped")
    c = c[~bad].copy()
    for col in ID_COLS:
        if col in c.columns:
            c[col] = c[col].astype("int64")
    mc.write_cache(c, f)
    print(f"  {kind} {name}: {fn(len(c))} rows in {(time.time() - s) / 60:.1f} min, cached")
    return c


# ----------------------------------------------------------------------
# construction: field exposure, employer classes, graduates
# ----------------------------------------------------------------------

def field_exposure(w: pd.DataFrame, key: pd.DataFrame, elo: pd.DataFrame, daioe: pd.DataFrame) -> pd.DataFrame:
    """Per utbildningsgrupp: holders' 2019 occupations weighted by count, Eloundou and DAIOE."""
    w = w.assign(niva=norm_code(w["niva"], 3), inr=norm_code(w["inr"], 4), ssyk4=norm_code(w["ssyk4"], 4))
    m = w.merge(key, on=["niva", "inr"], how="inner")
    NOTES.append(f"field exposure: {100 * m['n'].sum() / max(w['n'].sum(), 1):.1f} per cent of coded 2019 "
                 f"holders matched to an education group")
    out = []
    for nm, sc in (("elo", elo), ("daioe", daioe)):
        x = m.merge(sc, on="ssyk4", how="inner")
        num = (x[nm] * x["n"]).groupby(x["grp"]).sum()
        den = x.groupby("grp")["n"].sum()
        out.append(pd.DataFrame({nm: num / den, f"n_{nm}": den}))
    f = pd.concat(out, axis=1)
    f = f[f["n_elo"] >= 20]
    NOTES.append(f"field exposure: {len(f)} education groups with 20+ coded holders in 2019; "
                 f"Eloundou-DAIOE correlation across fields {f['elo'].corr(f['daioe']):.2f}")
    return f[["elo", "daioe"]]


def employer_classes(E: pd.DataFrame, year: int, key: pd.DataFrame, fx_: pd.DataFrame, ind: pd.Series,
                     cutoff: float = None) -> dict:
    """SSR-style employer classes from the September-`year` workforce [2.1, 2.2, 1.1, 1.2].
    cutoff None (2019): set it at the employment-weighted 75th percentile of eligible exposure."""
    E = E.assign(niva=norm_code(E["niva"], 3), inr=norm_code(E["inr"], 4))
    m = E.merge(key, on=["niva", "inr"], how="left").merge(fx_[["elo"]], left_on="grp", right_index=True,
                                                           how="left")
    size = m.groupby("employer_id")["n"].sum()
    mm = m[m["elo"].notna()]
    # ZF: a sum or tabulation with explicit denominators: an absent employer-year adds zero to numerator and denominator alike.
    coded = mm.groupby("employer_id")["n"].sum().reindex(size.index).fillna(0)
    expo = ((mm["elo"] * mm["n"]).groupby(mm["employer_id"]).sum()
            / mm.groupby("employer_id")["n"].sum()).reindex(size.index)
    d2 = two_digit(size.index, ind)
    known = d2.notna().to_numpy()
    public = known & d2.isin(NONPRIVATE_2D).fillna(False).to_numpy()
    privk = known & ~public
    ok = ((coded / size) >= MIN_CODED).to_numpy()
    big = (size >= MIN_EMP_SIZE).to_numpy()
    elig, elig_u = privk & big & ok, ~known & big & ok
    if cutoff is None:
        e = pd.DataFrame({"size": size[elig], "expo": expo[elig]}).sort_values("expo", kind="mergesort")
        if not len(e):
            raise RuntimeError("gate 3: no eligible employers in September 2019")
        cum = e["size"].cumsum() / e["size"].sum()
        cutoff = float(e["expo"][(cum >= 0.75).to_numpy()].iloc[0])
    above = (expo > cutoff).fillna(False).to_numpy()
    cat = pd.Series("uncl", index=size.index)
    cat[elig] = "oth"
    cat[elig & above] = "q4"
    cat[public] = "excl"
    cat[privk & ~big] = "small"
    W = float(size.sum())
    share = float(size[elig & above].sum() / max(size[elig].sum(), 1))
    return {"cat": cat, "elig": set(size.index[elig]), "q4": set(size.index[elig & above]),
            "eligu": set(size.index[elig_u]), "q4u": set(size.index[elig_u & above]), "cutoff": cutoff,
            "share": share, "unknown_ind": float(size[~known].sum() / W),
            "worker_shares": {c: float(size[(cat == c).to_numpy()].sum() / W) for c in CATS},
            "size": size}


def all_classes(Es: dict, key, fx_, ind, head_top: set) -> dict:
    CL = {2019: employer_classes(Es[2019], 2019, key, fx_, ind)}
    c0 = CL[2019]["cutoff"]
    for y in CLASS_YEARS[1:]:
        CL[y] = employer_classes(Es[y], y, key, fx_, ind, cutoff=c0)
    a = CL[2019]
    ws = a["worker_shares"]
    sz = a["size"]
    q4w = sz[sz.index.isin(a["q4"])]
    at_top = float(q4w[q4w.index.isin(head_top)].sum() / max(q4w.sum(), 1))
    SUMMARY["gate3"] = [
        f"SSR-Q4 holds {100 * a['share']:.1f} per cent of eligible September-2019 workers (cutoff "
        f"{c0:.3f} Eloundou, fixed after 2019)",
        "September-2019 workers (main jobs 5,000+) by category, per cent: "
        + ", ".join(f"{CAT_LABEL[c]} {100 * ws[c]:.1f}" for c in CATS)
        + f"; of which no industry code {100 * a['unknown_ind']:.1f}",
        "SSR-Q4 share of eligible workers by year at the 2019 cutoff: "
        + ", ".join(f"{y} {100 * CL[y]['share']:.1f}" for y in CLASS_YEARS),
        f"share of SSR-Q4 2019 workers at our headline top employers: {100 * at_top:.1f} per cent"]
    if not 0.15 <= a["share"] <= 0.35:
        FAILURES.append(f"gate 3: SSR-Q4 holds {100 * a['share']:.1f} per cent of eligible workers")
    for c in CL.values():
        del c["size"]
    return CL


def dedup_aid(a: pd.DataFrame, y: int) -> pd.DataFrame:
    """One row per person: Individ_y can carry a person twice (lane 48 run 1 stopped on it); the larger
    aid is kept, which only matters for the 'some aid in g-1 or g-2' rule (aid > 0)."""
    d = int(a["person_id"].duplicated().sum())
    if d:
        NOTES.append(f"student aid {y}: {fn(d)} duplicate person rows (largest aid kept)")
        a = a.groupby("person_id", as_index=False)["aid"].max()
    return a


def class_year(y: int, m: int) -> int:
    return min(max(y if m >= 9 else y - 1, CLASS_YEARS[0]), CLASS_YEARS[-1])


def graduates(G: dict, A: dict, P40s: dict, key: pd.DataFrame, fx_: pd.DataFrame) -> tuple:
    """Cohorts after SSR's student-aid rules (one row per graduate and cohort), and every candidate
    once (earliest cohort) for the arrivals account."""
    rows, g1 = [], []
    for g in COHORTS:
        d = G[g].drop_duplicates("person_id").copy()
        if len(d) < len(G[g]):
            NOTES.append(f"cohort {g}: {fn(len(G[g]) - len(d))} duplicate candidate rows dropped")
        n0 = len(d)
        p = P40s[g].assign(plevel=lambda x: norm_code(x["plevel"])).dropna(subset=["plevel", "p40"])
        p40 = p.drop_duplicates("plevel").set_index("plevel")["p40"]
        d["plevel"] = norm_code(d["plevel"])
        thr = d["plevel"].map(p40).astype("float64")
        miss = thr.isna()
        if miss.mean() > MAX_NO_THRESHOLD:
            FAILURES.append(f"gate 1: cohort {g}: {100 * miss.mean():.1f} per cent of candidates have no aid "
                            f"threshold for their level")
        d = d[~miss.to_numpy() & (d["aid_g"] < thr).to_numpy()]
        # ZF: persons in the cohort: the zero is the stated outcome (not at a top employer, no prior student aid, not employed), not a missing value.
        prior = (A[g - 1].set_index("person_id")["aid"].reindex(d["person_id"]).fillna(0).to_numpy() > 0) | \
                (A[g - 2].set_index("person_id")["aid"].reindex(d["person_id"]).fillna(0).to_numpy() > 0)  # ZF: as the line above
        d = d[prior]
        d = d[d["birth_year"].notna() & ((g + 2 - d["birth_year"]) <= AGE_MAX)]
        d = d.assign(niva=norm_code(d["niva"], 3), inr=norm_code(d["inr"], 4)).merge(key, on=["niva", "inr"],
                                                                                    how="left")
        d = d.merge(fx_, left_on="grp", right_index=True, how="left")
        d["g"] = g
        cov = {f: float(d.loc[d["female"] == f, "elo"].notna().mean()) if (d["female"] == f).any() else 0.0
               for f in (1, 0)}
        g1.append(f"cohort {g}: {fn(n0)} candidates, {fn(len(d))} after the aid and age rules; with a field "
                  f"exposure: women {100 * cov[1]:.1f}, men {100 * cov[0]:.1f} per cent")
        if g in EARN_COHORTS and len(d) < 1000:
            FAILURES.append(f"gate 1: cohort {g} has {fn(len(d))} graduates")
        if g in EARN_COHORTS and min(cov.values()) < MIN_FIELD_COVER:
            FAILURES.append(f"gate 1: cohort {g}: field exposure for under {100 * MIN_FIELD_COVER:.0f} per cent "
                            f"of one sex")
        rows.append(d[["person_id", "g", "female", "birth_year", "grp", "elo", "daioe"]])
    SUMMARY["gate1"] = g1
    cand = (pd.concat([G[g][["person_id", "female", "birth_year"]].assign(g=g) for g in COHORTS])
            .sort_values(["person_id", "g"]).drop_duplicates("person_id").set_index("person_id"))
    return pd.concat(rows, ignore_index=True), cand


# ----------------------------------------------------------------------
# the months, streamed once
# ----------------------------------------------------------------------

def window(g: int) -> list:
    return [(g + 1, m) for m in range(7, 13)] + [(g + 2, m) for m in range(1, 7)]


def month_person(P: pd.DataFrame) -> tuple:
    """Per person: total pay, the main employer (highest-paying; ties: lowest id, as the SQL) and its
    pay; and the person x employer pay table."""
    by = P.groupby(["person_id", "employer_id"], as_index=False)["pay"].sum()
    tot = by.groupby("person_id")["pay"].sum()
    mj = (by.sort_values(["person_id", "pay", "employer_id"], ascending=[True, False, True])
          .drop_duplicates("person_id").set_index("person_id"))
    return pd.DataFrame({"tot": tot, "emp": mj["employer_id"].reindex(tot.index),
                         "mpay": mj["pay"].reindex(tot.index)}), by


def series_cells(d: pd.DataFrame, x: pd.DataFrame, cl: dict, cf: dict, top: set, y: int) -> pd.DataFrame:
    """B: month cells (sex x field x exact age) of the counts every LPM variant needs."""
    emp_id = x["emp"]
    # ZF: persons in the cohort: the zero is the stated outcome (not at a top employer, no prior student aid, not employed), not a missing value.
    mpay = x["mpay"].fillna(0)
    cat = emp_id.map(cl["cat"])
    catf = emp_id.map(cf["cat"])
    priv, q4 = cat.isin(["q4", "oth"]), cat.eq("q4")
    privu, q4u = priv | emp_id.isin(cl["eligu"]), q4 | emp_id.isin(cl["q4u"])
    privf, q4f = catf.isin(["q4", "oth"]), catf.eq("q4")
    tp = emp_id.isin(top)
    e5, e6 = mpay >= THRESH, mpay >= THRESH_CHECK
    cell = pd.DataFrame({"female": d["female"], "grp": d["grp"].astype("string").fillna("none"),
                         "age": (y - d["birth_year"]).astype(int), "n": 1,
                         "emp5": e5, "priv5": e5 & priv, "q45": e5 & q4, "top5": e5 & tp,
                         "emp6": e6, "priv6": e6 & priv, "q46": e6 & q4,
                         "privu5": e5 & privu, "q4u5": e5 & q4u, "privf5": e5 & privf, "q4f5": e5 & q4f})
    return cell.groupby(["female", "grp", "age"]).sum().reset_index()


def stream(months_iter, Gr: pd.DataFrame, cand: pd.DataFrame, CL: dict, top: set) -> tuple:
    """One pass over the months: B's cells; each graduate's window earnings (total and by employer
    category), employed months, link and June destinations; the candidates' main jobs and pairs in
    May and September (E)."""
    by_c = {g: Gr[Gr.g == g].set_index("person_id") for g in COHORTS}
    cols = ["earn"] + [f"e_{c}" for c in CATS] + ["m5", "m6", "link"]
    acc = {g: pd.DataFrame(0.0, index=by_c[g].index, columns=cols) for g in EARN_COHORTS}
    dest = {}
    series, J, PAIRS = [], {}, {}
    for (y, m), P in months_iter:
        mp, by = month_person(P)
        cl, cf = CL[class_year(y, m)], CL[CLASS_YEARS[0]]
        if y - 2 in by_c:                                  # B: cohort year(m) - 2
            d = by_c[y - 2]
            series.append(series_cells(d, mp.reindex(d.index), cl, cf, top, y).assign(y=y, m=m, cohort=y - 2))
        live = [g for g in EARN_COHORTS if (y, m) in window(g)]
        if live:
            by["cat"] = by["employer_id"].map(cl["cat"]).fillna("uncl")
            # ZF: a sum or tabulation with explicit denominators: an absent employer-year adds zero to numerator and denominator alike.
            pc = by.pivot_table(index="person_id", columns="cat", values="pay", aggfunc="sum", fill_value=0)
            # ZF: a sum or tabulation with explicit denominators: an absent employer-year adds zero to numerator and denominator alike.
            pc = pc.reindex(columns=list(CATS), fill_value=0)
        for g in live:
            a = acc[g]
            x = mp.reindex(a.index)
            # ZF: graduates in the cohort over their window months, all inside the loaded months: no record is zero earnings (finding 4, as 116).
            a["earn"] += x["tot"].fillna(0)
            # ZF: as the line above (finding 4).
            p_ = pc.reindex(a.index).fillna(0)
            for c in CATS:
                a[f"e_{c}"] += p_[c].to_numpy()
            a["m5"] += (x["mpay"] >= THRESH).astype(float)
            a["m6"] += (x["mpay"] >= THRESH_CHECK).astype(float)
            a["link"] = np.maximum(a["link"], x["tot"].notna().astype(float))
            if (y, m) == (g + 2, 6):
                lab = x["emp"].map(cl["cat"]).fillna("uncl").map(CAT_LABEL)
                has = x["tot"].notna()
                dest[g] = {k: pd.Series(np.where(x["mpay"] >= thr, lab, np.where(has, "below_threshold", "no_pay")),
                                        index=a.index) for k, thr in THRS.items()}
        if m in (5, 9):                                    # E: the account's stock months
            raw = P[P["person_id"].isin(cand.index)]
            J[(y, m)] = s112.main_job(raw).set_index("person_id")["employer_id"]   # 115's rule (audit F1)
            PAIRS[(y, m)] = pd.MultiIndex.from_frame(raw[["person_id", "employer_id"]].drop_duplicates())
        del P, mp, by
        gc.collect()
    out = []
    for g in EARN_COHORTS:
        d = by_c[g].join(acc[g])
        for k in THRS:
            d[f"dest{k}"] = dest[g][k] if g in dest else pd.NA
        d["emp4"] = (d["m5"] >= 4).astype(float)
        d["emp4_6"] = (d["m6"] >= 4).astype(float)
        d["g"] = g
        out.append(d.reset_index())
    return pd.concat(out, ignore_index=True), pd.concat(series, ignore_index=True), J, PAIRS


# ----------------------------------------------------------------------
# A. field slopes (SSR Fig. 4.7), common fields, sex difference, exact split
# ----------------------------------------------------------------------

def wls_hc1(x: np.ndarray, y: np.ndarray, w: np.ndarray) -> tuple:
    """Weighted slope of y on x with HC1 SE; NaN when not identified [1.5]."""
    x, y, w = (np.asarray(v, dtype=float) for v in (x, y, w))
    ok = np.isfinite(x) & np.isfinite(y) & np.isfinite(w) & (w > 0)
    x, y, w = x[ok], y[ok], w[ok]
    if len(x) < 5 or np.ptp(x) == 0:
        return np.nan, np.nan
    X = np.column_stack([np.ones_like(x), x])
    XtW = X.T * w
    A = XtW @ X
    if np.linalg.cond(A) > 1e12:
        return np.nan, np.nan
    inv = np.linalg.inv(A)
    b = inv @ (XtW @ y)
    e = y - X @ b
    meat = (X.T * (w * e) ** 2) @ X
    n, k = len(y), 2
    V = inv @ meat @ inv * n / max(n - k, 1)
    return float(b[1]), float(np.sqrt(V[1, 1]))


OUTCOMES = ("earn", "emp4", "emp4_6", "earn_c", "earn_c6") + tuple(f"earn_from_{c}" for c in CATS)


def field_stats(d: pd.DataFrame) -> pd.DataFrame:
    g = d.groupby("grp")
    s = pd.DataFrame({"n": g.size(), "earn": g["earn"].mean(), "emp4": g["emp4"].mean(),
                      "emp4_6": g["emp4_6"].mean()})
    for c in CATS:
        s[f"e_{c}"] = g[f"e_{c}"].mean()
    e = d[d["emp4"] == 1].groupby("grp")
    s["n_e"], s["earn_c"] = e.size(), e["earn"].mean()
    e6 = d[d["emp4_6"] == 1].groupby("grp")
    s["n_e6"], s["earn_c6"] = e6.size(), e6["earn"].mean()
    return s


def field_y(b: pd.DataFrame, c: pd.DataFrame, out_: str) -> pd.Series:
    """The field outcome: per-cent change (earnings), pp change (employment), and the exact
    contribution of employer category k to the per-cent change: (E_gk - E_bk) / E_b [3.4]."""
    if out_ in ("earn", "earn_c", "earn_c6"):
        return (c[out_] / b[out_].where(b[out_] > 0) - 1)
    if out_.startswith("earn_from_"):
        k = out_[len("earn_from_"):]
        return (c[f"e_{k}"] - b[f"e_{k}"]) / b["earn"].where(b["earn"] > 0)
    return c[out_] - b[out_]


def slopes(D: pd.DataFrame, fx_: pd.DataFrame) -> pd.DataFrame:
    return pd.concat([slopes_base(D, fx_, b) for b in BASES], ignore_index=True)


def slopes_base(D: pd.DataFrame, fx_: pd.DataFrame, base: int) -> pd.DataFrame:
    rows = []
    d0 = D[D["grp"].notna()]
    rng = np.random.default_rng(SEED)
    for g in [c for c in EARN_COHORTS if c > base]:
        st = {s: (field_stats(d0[(d0.g == base) & sel]), field_stats(d0[(d0.g == g) & sel]))
              for s, sel in (("all", d0["female"] >= 0), ("women", d0["female"] == 1), ("men", d0["female"] == 0))}
        ok = {s: st[s][0]["n"].ge(MIN_FIELD).reindex(fx_.index, fill_value=False)
              & st[s][1]["n"].ge(MIN_FIELD).reindex(fx_.index, fill_value=False) for s in st}
        okc = {(s, v): st[s][0][v].ge(MIN_FIELD).reindex(fx_.index, fill_value=False)
               & st[s][1][v].ge(MIN_FIELD).reindex(fx_.index, fill_value=False) for s in st for v in ("n_e", "n_e6")}
        common = ok["women"] & ok["men"]                                      # [3.5]
        for out_ in OUTCOMES:
            ys = {s: field_y(st[s][0], st[s][1], out_).reindex(fx_.index) for s in st}
            ne = {"earn_c": "n_e", "earn_c6": "n_e6"}.get(out_)
            for ex in ("elo", "daioe"):
                x = fx_[ex]
                for s in ("all", "women", "men", "women-men"):
                    if s == "all":
                        sel = ok["all"] & (okc[("all", ne)] if ne else True)
                        y, w = ys["all"], st["all"][1]["n"].reindex(fx_.index)
                        wb = st["all"][0]["n"].reindex(fx_.index)
                    else:
                        sel = (common & okc[("women", ne)] & okc[("men", ne)]) if ne else common
                        w = st["all"][1]["n"].reindex(fx_.index)
                        wb = st["all"][0]["n"].reindex(fx_.index)
                        y = ys["women"] - ys["men"] if s == "women-men" else ys[s]
                        if s != "women-men":
                            w = st[s][1]["n"].reindex(fx_.index)
                            wb = st[s][0]["n"].reindex(fx_.index)
                    sel = sel & y.notna() & x.notna()
                    xv, yv, wv = x[sel].to_numpy(float), y[sel].to_numpy(float), w[sel].to_numpy(float)
                    b, se = wls_hc1(xv, yv, wv)
                    seb = np.nan
                    if s == "women-men" and np.isfinite(b):                   # field bootstrap
                        reps = [wls_hc1(xv, yv, wv * rng.poisson(1.0, len(xv)))[0] for _ in range(N_BOOT)]
                        seb = float(np.nanstd(reps, ddof=1))
                    wbv = wb[sel].to_numpy(float)
                    sd = (float(np.sqrt(np.average((xv - np.average(xv, weights=wbv)) ** 2, weights=wbv)))
                          if len(xv) and wbv.sum() > 0 else np.nan)
                    rows.append({"base": base, "sample": s, "outcome": out_, "exposure": ex, "cohort": g,
                                 "outcome_year": g + 2,
                                 "slope": b, "se": se, "se_field_boot": seb, "fields": int(sel.sum()),
                                 "field_set": "own" if s == "all" else "common", "slope_x_sd": b * sd})
    r = pd.DataFrame(rows)
    k = r[r.outcome.str.startswith("earn_from_")].groupby(["sample", "exposure", "cohort"])["slope"].sum()
    t = r[r.outcome == "earn"].set_index(["sample", "exposure", "cohort"])["slope"]
    gap = (k - t).abs().max()
    NOTES.append(f"A (base {base}): the employer-category parts add to the earnings slope (largest gap {gap:.1e})")
    return r


# ----------------------------------------------------------------------
# B. SSR's linear probability model, estimated exactly from cells [2.3]
# ----------------------------------------------------------------------

def lpm(c: pd.DataFrame, ycol: str, ncol: str) -> pd.DataFrame:
    """Individual-level OLS of 1{y} on month dummies (January 2023 the base), field fixed effects
    and a quadratic in exact age, among the ncol persons; computed from cell sums (regressors are
    constant within a month x field x age cell, so this IS the individual regression). SE robust
    (HC1), the individual residuals summed within cells exactly (binary outcome)."""
    c = c[c[ncol] > 0]
    ym = list(zip(c["y"], c["m"]))
    months = sorted(set(ym))
    if REF_MONTH not in months:
        return pd.DataFrame()
    mcols = [mm for mm in months if mm != REF_MONTH]
    mix = {mm: i for i, mm in enumerate(mcols)}
    groups = sorted(c["grp"].astype(str).unique())
    gix = {g: len(mcols) + i for i, g in enumerate(groups)}
    K = len(mcols) + len(groups) + 2
    ia, ia2 = K - 2, K - 1
    cm = np.array([mix.get(t, -1) for t in ym])
    cg = c["grp"].astype(str).map(gix).to_numpy()
    a = (c["age"].to_numpy(float) - 27.0) / 5.0
    a2 = a ** 2
    n = c[ncol].to_numpy(float)
    k = c[ycol].to_numpy(float)

    def gram(wt):
        G = np.zeros((K, K))
        hm = cm >= 0
        np.add.at(G, (cm[hm], cm[hm]), wt[hm])
        np.add.at(G, (cg, cg), wt)
        np.add.at(G, (cm[hm], cg[hm]), wt[hm])
        np.add.at(G, (cg[hm], cm[hm]), wt[hm])
        for col, v in ((ia, a), (ia2, a2)):
            np.add.at(G[:, col], cm[hm], (wt * v)[hm])
            np.add.at(G[:, col], cg, wt * v)
            np.add.at(G[col, :], cm[hm], (wt * v)[hm])
            np.add.at(G[col, :], cg, wt * v)
        G[ia, ia], G[ia2, ia2] = (wt * a * a).sum(), (wt * a2 * a2).sum()
        G[ia, ia2] = G[ia2, ia] = (wt * a * a2).sum()
        return G

    def xt(v):
        r = np.zeros(K)
        hm = cm >= 0
        np.add.at(r, cm[hm], v[hm])
        np.add.at(r, cg, v)
        r[ia], r[ia2] = (v * a).sum(), (v * a2).sum()
        return r

    XtX = gram(n)
    if np.linalg.cond(XtX) > 1e13:
        return pd.DataFrame()
    inv = np.linalg.inv(XtX)
    b = inv @ xt(k)
    f = np.where(cm >= 0, b[np.maximum(cm, 0)], 0.0) + b[cg] + b[ia] * a + b[ia2] * a2
    s = k * (1 - f) ** 2 + (n - k) * f ** 2
    N = n.sum()
    V = inv @ gram(s) @ inv * N / max(N - K, 1)
    tot = c.assign(_k=k, _n=n).groupby(["y", "m"])[["_k", "_n"]].sum()
    rows = [{"y": REF_MONTH[0], "m": REF_MONTH[1], "coef": 0.0, "se": 0.0}]
    rows += [{"y": t[0], "m": t[1], "coef": float(b[i]), "se": float(np.sqrt(V[i, i]))} for t, i in mix.items()]
    r = pd.DataFrame(rows).sort_values(["y", "m"]).reset_index(drop=True)
    tt = tot.reindex(list(zip(r["y"], r["m"])))
    r["ok"] = ((tt["_n"] >= MIN_N) & (tt["_k"] >= 5) & (tt["_n"] - tt["_k"] >= 5)).to_numpy()
    r["share_raw"] = (tt["_k"] / tt["_n"]).to_numpy()
    return r


LPM_VARIANTS = (("main", "q45", "priv5"), ("thr6000", "q46", "priv6"), ("frozen2019", "q4f5", "privf5"),
                ("unknown_ind_private", "q4u5", "privu5"), ("headline_top_of_employed", "top5", "emp5"))


def q4_lpm(S: pd.DataFrame) -> pd.DataFrame:
    out = []
    for var, yc, nc in LPM_VARIANTS:
        res = {}
        for s, sel in (("all", S["female"] >= 0), ("women", S["female"] == 1), ("men", S["female"] == 0)):
            c = S[sel].groupby(["y", "m", "grp", "age"])[[yc, nc]].sum().reset_index()
            res[s] = lpm(c, yc, nc)
        if any(len(v) == 0 for v in res.values()):
            NOTES.append(f"B: LPM variant {var} not identified")
            continue
        key = ["y", "m"]
        w, m_ = res["women"].set_index(key), res["men"].set_index(key)
        both = (w["ok"] & m_["ok"]).reindex(res["all"].set_index(key).index).fillna(False)
        for s in ("all", "women", "men"):
            r = res[s].set_index(key)
            ok = (r["ok"] & both).to_numpy()
            out.append(pd.DataFrame({"variant": var, "sample": s, "y": r.index.get_level_values(0),
                                     "m": r.index.get_level_values(1),
                                     "coef_rel_jan2023": np.where(ok, r["coef"].round(4), np.nan),
                                     "se": np.where(ok, r["se"].round(4), np.nan),
                                     "coef_full": r["coef"].to_numpy()}))
        d = (w["coef"] - m_["coef"]).reindex(both.index)
        sd = np.sqrt(w["se"] ** 2 + m_["se"] ** 2).reindex(both.index)
        out.append(pd.DataFrame({"variant": var, "sample": "women-men", "y": both.index.get_level_values(0),
                                 "m": both.index.get_level_values(1),
                                 "coef_rel_jan2023": np.where(both, d.round(4), np.nan),
                                 "se": np.where(both, sd.round(4), np.nan), "coef_full": d.to_numpy()}))
    return pd.DataFrame(pd.concat(out, ignore_index=True)) if out else pd.DataFrame()


def q4_series(S: pd.DataFrame) -> pd.DataFrame:
    """Raw and directly standardised SSR-Q4 shares (sensitivity to the LPM); published only where
    women and men both pass; 3 decimals [4.1]."""
    S = S.assign(ab=pd.cut(S["age"], [b[0] - 1 for b in AGE_BANDS] + [AGE_BANDS[-1][1]], labels=False))
    res = {}
    for sample, sel in (("all", S["female"] >= 0), ("women", S["female"] == 1), ("men", S["female"] == 0)):
        s = S[sel]
        cells = s.groupby(["grp", "ab"])["priv5"].sum()
        w = cells / cells.sum()
        rows = []
        for (y, m), x in s.groupby(["y", "m"]):
            P, K = x["priv5"].sum(), x["q45"].sum()
            c = x.groupby(["grp", "ab"])[["priv5", "q45"]].sum()
            c = c[c["priv5"] > 0]
            # ZF: a sum or tabulation with explicit denominators: an absent employer-year adds zero to numerator and denominator alike.
            wc = w.reindex(c.index).fillna(0)
            std = float((wc * c["q45"] / c["priv5"]).sum() / wc.sum()) if wc.sum() > 0 else np.nan
            rows.append({"y": int(y), "m": int(m), "cohort": int(x["cohort"].iloc[0]),
                         "ok": P >= MIN_N and min(K, P - K) >= 5, "raw": K / P if P else np.nan, "std": std})
        res[sample] = pd.DataFrame(rows).set_index(["y", "m"])
    both = res["women"]["ok"] & res["men"]["ok"]
    out = []
    for sample, r in res.items():
        ok = (r["ok"] & both.reindex(r.index).fillna(False)).to_numpy()
        x = pd.DataFrame({"sample": sample, "y": r.index.get_level_values(0), "m": r.index.get_level_values(1),
                          "cohort": r["cohort"].to_numpy(),
                          "share_q4_raw": np.where(ok, r["raw"].round(3), np.nan),
                          "share_q4_std": np.where(ok, r["std"].round(3), np.nan),
                          "share_q4_raw_full": r["raw"].to_numpy(), "share_q4_std_full": r["std"].to_numpy()})
        for col in ("share_q4_raw", "share_q4_std"):
            ref = x.loc[(x.y == REF_MONTH[0]) & (x.m == REF_MONTH[1]), col]
            x[f"{col}_rel_jan2023"] = (x[col] - (ref.iloc[0] if len(ref) else np.nan)).round(3)
        out.append(x)
    return pd.concat(out, ignore_index=True)


# ----------------------------------------------------------------------
# C. destinations (accounting) and earnings by employer category, by sex
# ----------------------------------------------------------------------

def merge_small(D: pd.DataFrame, col: str) -> dict:
    """Destinations failing the share rule in any cohort x sex are merged into 'combined_small'
    (with the smallest passing ones until it passes), so no complement reveals a cell [4.2, 4.3]."""
    d = D[D.g.isin(BEFORE + AFTER) & D[col].notna()]
    # ZF: a sum or tabulation with explicit denominators: an absent employer-year adds zero to numerator and denominator alike.
    cnt = d.groupby(["g", "female", col]).size().unstack(col, fill_value=0).reindex(columns=list(DESTS), fill_value=0)
    N = cnt.sum(axis=1)

    def fails(v):
        return bool(((N < MIN_N) | (v < 5) | (N - v < 5)).any())

    bad = [k for k in DESTS if fails(cnt[k])]
    if bad:
        good = sorted([k for k in DESTS if k not in bad], key=lambda k: cnt[k].sum())
        while fails(cnt[bad].sum(axis=1)) and good:
            bad.append(good.pop(0))
    return {k: ("combined_small" if k in bad else k) for k in DESTS}


def dest_matrix(D: pd.DataFrame, col: str, mp: dict) -> tuple:
    d = D[D.g.isin(BEFORE + AFTER) & D[col].notna()].copy()
    d["grp"] = d["grp"].astype("string").fillna("none")
    d["k"] = d[col].map(mp)
    labs = sorted(set(mp.values()), key=lambda k: list(DESTS).index(k) if k in DESTS else 99)
    a = d.groupby(["grp", "g", "female", "k"]).agg(n=("earn", "size"), s=("earn", "sum")).reset_index()
    parts = []
    for x in ("n", "s"):
        p = a.pivot_table(index="grp", columns=["g", "female", "k"], values=x, aggfunc="sum")
        p.columns = [f"{g}|{f}|{k}|{x}" for g, f, k in p.columns]
        parts.append(p)
    e = d.groupby(["grp", "g", "female"])[[f"e_{c}" for c in CATS]].sum()
    e = e.unstack(["g", "female"])
    e.columns = [f"{g}|{f}|{c[2:]}|e" for c, g, f in e.columns]
    # ZF: a sum or tabulation with explicit denominators: an absent employer-year adds zero to numerator and denominator alike.
    M = pd.concat(parts + [e], axis=1).fillna(0.0)
    cols = ([f"{g}|{f}|{k}|{x}" for g in BEFORE + AFTER for f in (0, 1) for k in labs for x in ("n", "s")]
            + [f"{g}|{f}|{c}|e" for g in BEFORE + AFTER for f in (0, 1) for c in CATS])
    # ZF: a sum or tabulation with explicit denominators: an absent employer-year adds zero to numerator and denominator alike.
    return M.reindex(columns=cols, fill_value=0.0), labs


def dest_stats(v: np.ndarray, cols: list, labs: list, safe: bool = True) -> dict:
    ix = {c: i for i, c in enumerate(cols)}
    out = {}

    def col(name):
        return v[..., ix[name]]

    def win(f, ts, k, what):
        vals = []
        for g in ts:
            N = sum(col(f"{g}|{f}|{kk}|n") for kk in labs)
            if what == "share":
                n = col(f"{g}|{f}|{k}|n")
                ok = (N >= MIN_N) & (n >= 5) & (N - n >= 5) if safe else N > 0
                vals.append(np.where(ok, n / np.where(N > 0, N, 1), np.nan))
            elif what == "mean_earn_if_dest":
                n, s = col(f"{g}|{f}|{k}|n"), col(f"{g}|{f}|{k}|s")
                ok = (n >= MIN_N) if safe else n > 0
                vals.append(np.where(ok, s / np.where(n > 0, n, 1), np.nan))
            else:                                               # earn_from: unconditional, all graduates
                e = col(f"{g}|{f}|{k}|e")
                ok = (N >= MIN_N) if safe else N > 0
                vals.append(np.where(ok, e / np.where(N > 0, N, 1), np.nan))
        return np.mean(vals, axis=0)

    for what, keys in (("share", labs), ("mean_earn_if_dest", labs), ("earn_from", CATS)):
        for k in keys:
            ch = {}
            for f in (1, 0):
                b, a = win(f, BEFORE, k, what), win(f, AFTER, k, what)
                out[(what, k, SEX[f], "before")], out[(what, k, SEX[f], "after")] = b, a
                ch[f] = a - b
                out[(what, k, SEX[f], "change")] = ch[f]
            out[(what, k, "women-men", "change")] = ch[1] - ch[0]
    return out


def destinations(D: pd.DataFrame) -> pd.DataFrame:
    rows = []
    rng = np.random.default_rng(SEED)
    for thr in THRS:
        mp = merge_small(D, f"dest{thr}")
        if any(v == "combined_small" for v in mp.values()):
            NOTES.append(f"C ({thr},000 SEK): merged into combined_small for disclosure: "
                         + ", ".join(k for k, v in mp.items() if v == "combined_small"))
        M, labs = dest_matrix(D, f"dest{thr}", mp)
        cols = list(M.columns)
        X = M.to_numpy(np.float64)
        point = dest_stats(X.sum(axis=0), cols, labs)
        raw = dest_stats(X.sum(axis=0), cols, labs, safe=False)
        reps = {}
        for b0 in range(0, N_BOOT, 50):                                        # [1.8]
            w = rng.poisson(1.0, size=(min(50, N_BOOT - b0), X.shape[0])).astype(np.float64)
            for k, v in dest_stats(w @ X, cols, labs, safe=False).items():
                reps.setdefault(k, []).append(np.atleast_1d(v))
        for k in point:
            r = np.concatenate(reps[k])
            joint = bool(np.isfinite(point[(k[0], k[1], "women", k[3])])
                         and np.isfinite(point[(k[0], k[1], "men", k[3])]))         # both sexes [4.1]
            val = float(point[k]) if joint else np.nan
            sc = 3 if k[0] == "share" else -2
            rows.append({"threshold": int(THRS[thr]), "stat": k[0], "dest": k[1], "sex": k[2], "window": k[3],
                         "value": round(val, sc) if np.isfinite(val) else np.nan,
                         "se_field_boot": (round(float(np.nanstd(r, ddof=1)), sc) if np.isfinite(val) else np.nan),
                         "value_full": float(raw[k])})
    NOTES.append(f"C: bootstrap over education groups, {N_BOOT} Poisson draws")
    return pd.DataFrame(rows)


# ----------------------------------------------------------------------
# E. graduates inside script 115's 22-25 account [3.1]
# ----------------------------------------------------------------------

def grad_account(J: dict, PAIRS: dict, cand: pd.DataFrame, head: set, top: set,
                 allg: pd.DataFrame = None) -> pd.DataFrame:
    """115's components for the 2017-2023 graduation candidates: stocks at headline employers aged
    22-25 (main job by 115's rule: the single highest record, any pay) in September t and at the end (September t+1, or May t+1), and the
    joining and leaving components of the change, by sex, top, and graduated by year t or later."""
    rows = []
    if allg is None:                                   # every (person, cohort), not only the earliest
        allg = cand.reset_index()[["person_id", "g"]]
    for end, ts, em in (("sep", range(2019, 2024), 9), ("may", range(2019, 2025), 5)):
        for t in ts:
            if (t, 9) not in J or (t + 1, em) not in J:
                continue
            # 'recent' scheme (audit F4): classified by ANY degree, in this order: a degree in t-2 or
            # t-1; else a degree in t; else only degrees before t-2. Those with no degree by t are left
            # out of this scheme (they are by_t's graduates_later rows; audit F5: not written twice).
            r12 = set(allg.loc[allg["g"].between(t - 2, t - 1), "person_id"])
            rt = set(allg.loc[allg["g"] == t, "person_id"])
            e0, e1 = J[(t, 9)], J[(t + 1, em)]
            p0, p1 = PAIRS[(t, 9)], PAIRS[(t + 1, em)]
            age0 = t - cand["birth_year"]
            age1 = t + 1 - cand["birth_year"]
            ix0 = e0.index[e0.isin(head) & age0.reindex(e0.index).between(ACC_LO, ACC_HI)]
            ix1 = e1.index[e1.isin(head) & age1.reindex(e1.index).between(ACC_LO, ACC_HI)]
            L = pd.DataFrame({"emp": e0[ix0], "emp1": e1.reindex(ix0)}, index=ix0)
            aged = (age0.reindex(ix0) == ACC_HI).to_numpy()
            stay = ~aged & (L["emp1"] == L["emp"]).to_numpy()
            toh = ~aged & ~stay & L["emp1"].isin(head).to_numpy()
            tot_ = toh & L["emp1"].isin(top).to_numpy()
            kept = pd.MultiIndex.from_arrays([ix0, L["emp"].to_numpy()]).isin(p1)
            has1 = L["emp1"].notna().to_numpy()
            L["comp"] = np.select([aged, stay, tot_, toh, kept, has1], ["aged_out", "stay", "to_top", "to_rest",
                                                                         "demoted", "left_job"], default="left_none")
            N = pd.DataFrame({"emp": e1[ix1], "emp0": e0.reindex(ix1)}, index=ix1)
            young = (age1.reindex(ix1) == ACC_LO).to_numpy()
            stay = ~young & (N["emp0"] == N["emp"]).to_numpy()
            frh = ~young & ~stay & N["emp0"].isin(head).to_numpy()
            frt = frh & N["emp0"].isin(top).to_numpy()
            was = pd.MultiIndex.from_arrays([ix1, N["emp"].to_numpy()]).isin(p0)
            has0 = N["emp0"].notna().to_numpy()
            N["comp"] = np.select([young, stay, frt, frh, was, has0], ["aged_in", "stay", "from_top", "from_rest",
                                                                       "promoted", "new_job"], default="new_none")
            for side, X in (("leaving", L), ("joining", N), ("stock_start", L.assign(comp="stock")),
                            ("stock_end", N.assign(comp="stock"))):
                X = X.join(cand[["female", "g"]])
                X["top"] = X["emp"].isin(top).astype(int)
                # scheme 'by_t' (v2): graduated by t (earliest degree) or later. The by-t pool grows with
                # t (more cohorts behind it each year), so its share of the account drifts. Scheme
                # 'recent' adds a pool of fixed width: a degree in t-2 or t-1 (two cohorts in every
                # year t = 2019-24, since the data hold cohorts 2017-23), by any degree (see above).
                pid = X.index.to_series()
                schemes = {"by_t": np.where(X["g"] <= t, "graduated_by_t", "graduates_later"),
                           "recent": np.select([X["g"] > t, pid.isin(r12).to_numpy(), pid.isin(rt).to_numpy()],
                                               ["graduates_later", "graduated_t1_t2", "graduated_t"],
                                               default="graduated_before_t2")}
                for sch, stv in schemes.items():
                    X["status"] = stv
                    Y = X[X["status"] != "graduates_later"] if sch == "recent" else X
                    c = Y.groupby(["female", "top", "status", "comp"]).size()
                    thin = {k[:3] for k, n in c.items() if 0 < n < MIN_N}      # 115's whole-row rule (audit F6)
                    for (f, tp, st, cp), n in c.items():
                        rows.append({"end": end, "t": t, "sex": SEX[int(f)], "top": int(tp), "scheme": sch,
                                     "status": st, "side": side, "comp": cp,
                                     "n": np.nan if (f, tp, st) in thin else r10(n), "n_full": int(n)})
    return pd.DataFrame(rows)


# ----------------------------------------------------------------------
# summary and main
# ----------------------------------------------------------------------

def _pick(df, **kw):
    x = df
    for k, v in kw.items():
        x = x[x[k] == v]
    return x


def write_summary() -> None:
    L = ["117 (v2): THE SWEDISH BENCHMARK - SSR's GRADUATE DESIGN IN OUR DATA, BY SEX (lane 48)", "=" * 78, "",
         f"Run id: {RUN_ID}", f"Parts finished: {' '.join(DONE) or 'none yet'}",
         f"Minutes so far: {(time.time() - T0) / 60:.1f}", ""]
    for key, title in (("gate0", "GATE 0 (inputs):"), ("gate1", "GATE 1 (graduate cohorts after SSR's rules):"),
                       ("gate2", "GATE 2 (share of each cohort with a payroll record in its window):"),
                       ("gate3", "GATE 3 (SSR-style employers):")):
        if key in SUMMARY:
            L += [title] + [f"  {x}" for x in SUMMARY[key]] + [""]
    if not FAILURES and "slopes" in SUMMARY:
        s = SUMMARY["slopes"]
        L += ["A. FIELD SLOPES (SSR Fig. 4.7): change from the 2018 cohort regressed on field exposure",
              "   (Eloundou), weighted by graduates; per cent (earnings) or pp (employment 4+ months) per unit;",
              "   x SD = slope times the graduate-weighted SD of exposure. SE HC1 [field bootstrap].",
              "   women, men and women-men on the common field set.",
              f"  {'sample':<10} {'outcome':<8} {'year':>5} {'slope':>8} {'(SE)':>8} {'x SD':>7} {'fields':>6}"]
        for _, r in s[(s.exposure == "elo") & s.outcome.isin(["earn", "emp4"]) & (s["base"] == BASES[0])].iterrows():
            if np.isfinite(r["slope"]):
                bt = f" [{100 * r['se_field_boot']:.1f}]" if np.isfinite(r["se_field_boot"]) else ""
                L.append(f"  {r['sample']:<10} {r['outcome']:<8} {r['outcome_year']:>5} {100 * r['slope']:>+8.1f} "
                         f"({100 * r['se']:>6.1f}){bt} {100 * r['slope_x_sd']:>+7.1f} {r['fields']:>6}")
        L += [f"  CHECK, base cohort {BASES[1]} (the first cohort with the modern aid scale and its own-year field):"]
        for _, r in s[(s.exposure == "elo") & s.outcome.isin(["earn", "emp4"]) & (s["base"] == BASES[1])
                      & s["sample"].isin(["all", "women", "men"])].iterrows():
            if np.isfinite(r["slope"]):
                L.append(f"  {r['sample']:<10} {r['outcome']:<8} {r['outcome_year']:>5} {100 * r['slope']:>+8.1f} "
                         f"({100 * r['se']:>6.1f}) {100 * r['slope_x_sd']:>+7.1f} {r['fields']:>6}")
        L += ["  The earnings slope split exactly by where the earnings were made (all graduates, pp per unit):"]
        for g in (2022, 2023):
            x = _pick(s, exposure="elo", sample="all", cohort=g, base=BASES[0])
            parts = [f"{CAT_LABEL[c]} {100 * x.loc[x.outcome == f'earn_from_{c}', 'slope'].iloc[0]:+.1f}"
                     for c in CATS if len(x[x.outcome == f"earn_from_{c}"])]
            L.append(f"   outcome year {g + 2}: " + ", ".join(parts))
        L += [""]
    if not FAILURES and "lpm" in SUMMARY and len(SUMMARY["lpm"]):
        r = SUMMARY["lpm"]
        L += ["B. SHARE AT SSR-Q4 EMPLOYERS AMONG RECENT GRADUATES (cohort year-2) AT ELIGIBLE PRIVATE EMPLOYERS",
              "   (SSR Fig. 4.8): their linear probability model (month dummies, field fixed effects, quadratic",
              "   in age), pp relative to January 2023 (SE). SSR: about -8 pp by 2025."]
        for var in ("main", "thr6000", "frozen2019", "unknown_ind_private", "headline_top_of_employed"):
            for sample in ("all", "women", "men", "women-men"):
                x = _pick(r, variant=var, sample=sample)
                last = x[np.isfinite(x["coef_rel_jan2023"])].tail(1)
                yr = x[(x.y == 2024) & np.isfinite(x["coef_rel_jan2023"])]
                if len(last):
                    q = last.iloc[0]
                    L.append(f"  {var:<25} {sample:<10} {int(q['y'])}-{int(q['m']):02d}: "
                             f"{100 * q['coef_rel_jan2023']:+.1f} ({100 * q['se']:.1f}); 2024 mean "
                             f"{100 * yr['coef_rel_jan2023'].mean():+.1f}")
        if "series" in SUMMARY:
            j = _pick(SUMMARY["series"], sample="all", y=2023, m=1)
            if len(j) and np.isfinite(j["share_q4_raw"].iloc[0]):
                L.append(f"  raw SSR-Q4 share, all, January 2023: {100 * j['share_q4_raw'].iloc[0]:.1f} per cent "
                         f"(SSR: about 60)")
        L += [""]
    if not FAILURES and "dest" in SUMMARY:
        d = SUMMARY["dest"]
        L += ["C. JUNE g+2 DESTINATIONS (accounting) AND WINDOW EARNINGS BY WHERE THEY WERE MADE, 5,000 SEK:",
              "   cohorts 2018-20 (before) vs 2022-23 (after); women-men change (SE, bootstrap over fields)."]
        for _, x in d[(d["threshold"] == THRESH) & (d["sex"] == "women-men") & (d["window"] == "change")
                      & d["stat"].isin(["share", "earn_from"])].iterrows():
            sc = 100.0 if x["stat"] == "share" else 1.0
            u = "pp" if x["stat"] == "share" else "SEK"
            v = (f"{sc * x['value']:+.1f} {u} ({sc * x['se_field_boot']:.1f})" if np.isfinite(x["value"])
                 else "suppressed")
            L.append(f"  {x['stat']:<10} {x['dest']:<17} {v}")
        L += [""]
    if not FAILURES and "account" in SUMMARY:
        a = SUMMARY["account"]
        L += ["E. GRADUATES (2017-2023 candidates) IN OUR 22-25 ACCOUNT, joining at TOP employers, September to May,",
              "   graduated by t; nearest 10 (divide offline by the 115 May account):"]
        x = a[(a["end"] == "may") & (a["side"] == "joining") & (a["top"] == 1) & (a["status"] == "graduated_by_t")]
        for (t, sx), y in x.groupby(["t", "sex"]):
            parts = ", ".join(f"{c} {int(v):,}" if np.isfinite(v) else f"{c} <10"
                              for c, v in zip(y["comp"], y["n"]))
            L.append(f"  {t}/{str(t + 1)[2:]} {sx:<6} {parts}")
        L += ["   fixed-width pool: graduated in t-2 or t-1 (same comps):"]
        x = a[(a["end"] == "may") & (a["side"] == "joining") & (a["top"] == 1) & (a["status"] == "graduated_t1_t2")]
        for (t, sx), y in x.groupby(["t", "sex"]):
            parts = ", ".join(f"{c} {int(v):,}" if np.isfinite(v) else f"{c} <10"
                              for c, v in zip(y["comp"], y["n"]))
            L.append(f"  {t}/{str(t + 1)[2:]} {sx:<6} {parts}")
        L += [""]
    L += ["HOW TO READ IT",
          "  A and B rebuild SSR's two results on our data (one cohort fewer). C and E are what only following",
          "  people allows: where graduates not at exposed employers are and what they earn, and how much",
          "  of our arrivals shortfall is graduates. Descriptive, like SSR's.", ""]
    if NOTES:
        L += ["NOTES:"] + [f"  {n}" for n in NOTES] + [""]
    fails = list(FAILURES)
    if "finished" not in SUMMARY:
        fails.append("run not finished (if the job has stopped, it was killed)")
    if FAILURES:
        fails.append("NO ANALYTICAL FILE WRITTEN (a gate failed); return code 1")
    L += ["FAILED: " + ("; ".join(fails) if fails else "none")]
    (OUT / f"117_summary{TAG}.txt").write_text("\n".join(L) + "\n", encoding="utf-8")


EXPORTS = {k: f"{v}{TAG}.csv" for k, v in (("slopes", "grad_slopes"), ("lpm", "grad_q4_lpm"),
                                           ("series", "grad_q4_series"), ("dest", "grad_destinations"),
                                           ("account", "grad_account"))}


def export(df: pd.DataFrame, path: Path) -> None:
    """Atomic: a temporary name, then a rename [1.8]."""
    tmp = path.with_name(path.name + ".tmp")
    df.to_csv(tmp, index=False)
    os.replace(tmp, path)


def main() -> int:
    global T0
    T0 = time.time()
    mc.Tee(OUT / "117_log.txt")
    print("=" * 70)
    print(f"117 v2: SSR BENCHMARK -> {OUT.name} (run {RUN_ID}); the log is NOT for export")
    print("=" * 70)
    for f in list(EXPORTS.values()) + ["grad_reconcile.csv"]:       # v1's file too (audit F4)
        (OUT / f).unlink(missing_ok=True)
    old = OUT / "internal_DO_NOT_EXPORT"                         # v1's place, inside the export folder
    if old.exists():
        for f in old.glob("*"):
            f.unlink()
        old.rmdir()
    write_summary()
    rc, conn_box = 0, []
    try:
        key, elo, daioe, ind = load_edu_key(), load_eloundou(), load_daioe(), load_industry()
        SUMMARY["gate0"] = [f"education key ok ({len(key):,} cells); Eloundou {len(elo)} codes; DAIOE {len(daioe)} "
                            f"codes; industry key present"]
        DONE.append("gate0")
        fq_head, _, _ = s112.employers_and_groups()
        head, head_top = set(fq_head.index), set(fq_head.index[fq_head == 4])
        DONE.append("headline_set")
        W = pulled("gw", 2019, lambda k, c: q_weights(c), conn_box, text=("niva", "inr", "ssyk4"))
        Es = {y: pulled("empedu", y, q_empedu, conn_box, text=("niva", "inr")) for y in CLASS_YEARS}
        G = load_grads(conn_box)
        A = {y: dedup_aid(pulled("gaid", y, q_aid, conn_box), y) for y in range(min(COHORTS) - 2, max(COHORTS) + 1)}
        P40s = {g: pulled("gp40old" if AID_SCALE == "old" else "gp40", g, q_p40, conn_box, text=("plevel",),
                          floats=("p40",)) for g in COHORTS}
        DONE.append("register_pulls")
        write_summary()
        fx_ = field_exposure(W, key, elo, daioe)
        CL = all_classes(Es, key, fx_, ind, head_top)
        Gr, cand = graduates(G, A, P40s, key, fx_)
        allg = pd.concat([G[g][["person_id"]].assign(g=g) for g in COHORTS]).drop_duplicates()
        del W, Es, G, A
        gc.collect()
        write_summary()
        months = ((ym, pulled("gmon", ym, q_month, conn_box)) for ym in MONTHS)
        D, S, J, PAIRS = stream(months, Gr, cand, CL, head_top)
        DONE.append("months")
        g2 = []
        for g in EARN_COHORTS:
            lk = float(D.loc[D.g == g, "link"].mean())
            g2.append(f"cohort {g}: {100 * lk:.1f} per cent linked")
            if lk < 0.5:
                FAILURES.append(f"gate 2: cohort {g} linked {100 * lk:.1f} per cent")
        SUMMARY["gate2"] = g2
        res = {}
        for k, f_ in (("slopes", lambda: slopes(D, fx_)), ("lpm", lambda: q4_lpm(S)), ("series", lambda: q4_series(S)),
                      ("dest", lambda: destinations(D)),
                      ("account", lambda: grad_account(J, PAIRS, cand, head, head_top, allg))):
            try:                                                     # one failed part loses only itself
                res[k] = f_()
            except Exception as ex:                                  # noqa: BLE001
                traceback.print_exc()
                FAILURES.append(f"part {k}: {type(ex).__name__}: {str(ex)[:160]}")
        SUMMARY.update(res)
        for f in (1, 0):
            for g in EARN_COHORTS:
                NOTES.append(f"graduates, cohort {g}, {SEX[f]}: {fn((D.g == g).mul(D.female == f).sum())}")
        idir = internal_dir()
        for k, df in res.items():
            export(df.assign(run_id=RUN_ID), idir / f"{k}_full.csv")
        export(S.groupby(["y", "m", "female"]).sum(numeric_only=True).reset_index().assign(run_id=RUN_ID),
               idir / "series_cells_by_sex.csv")
        (idir / "README.txt").write_text(f"Unblanked values of 117 (run {RUN_ID}). NOT FOR EXPORT.\n", encoding="utf-8")
        DONE.append("analysis")
        if FAILURES:
            rc = 1
        else:
            for k, fname in EXPORTS.items():
                df = res[k]
                df = df.drop(columns=[c for c in df.columns if c.endswith("_full")])
                export(df.assign(run_id=RUN_ID), OUT / fname)
        SUMMARY["finished"] = True
    except BaseException as ex:
        print(f"FAILED: {type(ex).__name__}: {ex}")
        traceback.print_exc()
        FAILURES.append(f"{type(ex).__name__}: {str(ex)[:200]}")
        rc = 1
    for c in conn_box:
        try:
            c.close()
        except Exception:
            pass
    write_summary()
    print(f"117 finished in {(time.time() - T0) / 60:.1f} min, rc={rc}")
    return rc


if __name__ == "__main__":
    sys.exit(main())
