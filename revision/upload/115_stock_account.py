#!/usr/bin/env python3
"""
115_stock_account.py -- lane 46, second round (EL67898R1): the full account
                        of young employment at the headline employers.

======================================================================
  RUNS IN MONA. New SQL: September AGI 2019-2024 for persons aged 21 to 25
  (with birth year) and March AGI 2020-2024 for the same birth cohorts;
  cached as D_sept_*.parquet and D_mar_*.parquet. No fit beyond a
  bootstrap of sums. Writes output_115/. Budget: 20 to 40 minutes.
======================================================================

QUESTION (ML, 6 Dec 2026). Young women at the most exposed employers fell
by about 10 per cent from September 2022 to September 2024, against about
1 per cent at other employers, while young men fell alike at both (lane 44
counts). Lanes 43 to 45 measured two half-year flows (leaving Sept -> Mar,
arriving Mar -> Sep) and found no difference between the sexes in either.
Half of each year's movements and all ageing were outside them. This script
accounts for ALL of the change, so that the channel cannot be missed.

THE ACCOUNT. For each transition from September t to September t+1
(t = 2019 ... 2023), every person aged 22 to 25 whose MAIN job (the
employer paying most; 112's rule) is at a headline employer is in the stock
of the cell (sex, most exposed or other) of that employer. Age is the year
minus the birth year (67's rule), so a person ages exactly one year per
transition. Each person in the September-t stock leaves the cell in exactly
one way or stays; each person in the September-(t+1) stock joins in exactly
one way or stayed:

  leaving the stock (enters the account with a minus)
    aged_out          aged 25 in t (26 in t+1), wherever they are
    to_top / to_rest  main job in t+1 at ANOTHER headline employer
    demoted           main job in t+1 elsewhere (not headline), but still a
                      record at the employer in September t+1 (audit F1)
    left_h1_job       gone from the employer by March (no record there in
                      March t+1); in t+1 the main job is elsewhere
    left_h1_none      as above; no September t+1 record at all
    left_h2_job       still there in March, gone by September; main job elsewhere
    left_h2_none      as above; no September t+1 record at all
  joining the stock (plus)
    aged_in_incumb    aged 22 in t+1 and already had a record at the same
                      employer in September t (at 21)
    aged_in_new_h1    aged 22 in t+1, new to the employer, there by March
    aged_in_new_h2    aged 22 in t+1, new to the employer after March
    from_top/from_rest  aged 23-25; main job in t at ANOTHER headline employer
    promoted          aged 23-25; a record at the employer in September t,
                      main job then elsewhere (not headline) (audit F1)
    new_h1_job        aged 23-25; new; there by March; in t a main job elsewhere
    new_h1_none       as above; no September t record at all
    new_h2_job        aged 23-25; new; arrived after March; main job elsewhere in t
    new_h2_none       as above; no September t record at all
  stayers (same employer as main job in both Septembers) cancel.

  IDENTITY, exact by construction and checked for every cell and year:
    N(t+1) - N(t) = sum(joining) - sum(leaving);
  and all moves balance: sum over cells of to_* equals sum of from_*.
  Within-half spells (leave and return between two observations) are
  invisible at this frequency, as in lanes 43-45.

WHAT IS REPORTED. For each component k, its contribution to the growth of
each cell, c_k = (+/-) count_k / N(t), and the gap between the sexes,
  G_k = (women top - women rest) - (men top - men rest),
averaged over the transitions AFTER (2022->23, 2023->24: the headline
window from September 2022) and BEFORE (2019->20, 2020->21, 2021->22).
Summed over k, G_k is exactly the gap in growth rates, so the table says
which channel carries the fall of young women at exposed employers and
whether that channel moved after 2022. Standard errors: Poisson bootstrap
(500 draws) of employers, and of three-digit industries (script 80's key,
unresolved employers in one residual group).

GATES
  1. September pairs aged 22-25 at headline employers reproduce L_counts_sex
     (as in 112): validates the new pull against the panel.
  2. The stock (main job at a headline employer, 22-25) reproduces lane
     44's n_stock in all 24 cells exactly.
  3. The identity holds exactly in every cell and transition; moves balance.
  A miss is a FAILURE line; no result below it is to be used.

READ RULE, FIXED BEFORE THE RUN. A component "carries" the change if its
after-minus-before gap has |t| >= 1.96 under both bootstraps. The account
itself is exact and descriptive; the bootstrap says which parts are
distinguishable from year-to-year noise across employers and industries.

DISCLOSURE. account.csv: counts by transition, sex, group and component.
Any component count of 1 to 4 in a (transition, sex, group) row blanks every
component of that row (the parts add up, so one cell could be recovered).
gap.csv: contributions and bootstrap SEs only. No identifiers.

THE SEPTEMBER-TO-MAY VARIANT (CANARIES_115_END=05; lane 47, stages 2-3).
The September account stops at September 2024; the headline panel runs to
June 2025. This variant ends each transition in May t+1 instead (September
t -> May t+1, t = 2019 ... 2024), so the window gains 2024/25. May is the
last month before summer jobs (112 chose March for the same reason), and
every year is compared over the same calendar months, so a stable seasonal
pattern is held fixed (a changing one is not). It is an EIGHT-MONTH account:
contributions are per September-May transition, not per year. March
still splits the halves (h1 = Sept -> Mar, h2 = Mar -> May). AFTER =
2022/23, 2023/24, 2024/25; BEFORE as above. Gate 1 also checks the May pull
against L_counts_sex; gate 2 checks the September start stocks against lane
46 (2019-2023) and lane 44 / lane 46 (2024). Files carry the suffix _may.

EXPORT: output_115/115_summary.txt, account.csv, gap.csv (ages 26-30 add the suffix _2630 to every file name, the May variant _may, so the exports never collide).
(115_log.txt, 115_schema_check.txt second tier.)
"""
import gc
import os
import re
import sys
import time
import traceback
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import mona_common as mc  # noqa: E402

OUT = HERE / os.environ.get("CANARIES_115_OUT", "output_115")
OUT.mkdir(parents=True, exist_ok=True)
CACHE = mc.CACHE_DIR
SEPT_YEARS = (2019, 2020, 2021, 2022, 2023, 2024)
# END MONTH: 09 (September t -> September t+1, default) or 05 (September t -> May t+1)
END = os.environ.get("CANARIES_115_END", "09")
if END not in ("09", "05"):
    raise SystemExit(f"CANARIES_115_END must be 09 or 05, not {END}")
TRANS = (2019, 2020, 2021, 2022, 2023) if END == "09" else (2019, 2020, 2021, 2022, 2023, 2024)
AFTER, BEFORE = ((2022, 2023) if END == "09" else (2022, 2023, 2024)), (2019, 2020, 2021)
END_LABEL = {"09": "Sep", "05": "May"}[END]
# AGE BAND: 22-25 (default) or 26-30 (CANARIES_115_BAND=26-30; lane 46 runs both). The pulls take
# one year below the band (the entrants' age in t). Caches carry the band in their name.
BAND = os.environ.get("CANARIES_115_BAND", "22-25")
AGE_LO, AGE_HI = (int(x) for x in BAND.split("-"))
AGE_MIN = AGE_LO - 1
TAG = "" if BAND == "22-25" else "_" + BAND.replace("-", "")     # caches
OTAG = TAG + ("" if END == "09" else "_may")                      # output files
S_COLS = ["person_id", "employer_id", "pay", "female", "birth_year"]
M_COLS = ["person_id", "employer_id"]
KEY_FILE = "I_industry_key.parquet"
UNRESOLVED = "unresolved"
N_BOOT = int(os.environ.get("CANARIES_115_BOOT", "500"))
SEED = 115

LEAVE = ["aged_out", "to_top", "to_rest", "demoted", "left_h1_job", "left_h1_none",
         "left_h2_job", "left_h2_none"]
JOIN = ["aged_in_incumb", "aged_in_new_h1", "aged_in_new_h2", "from_top", "from_rest", "promoted",
        "new_h1_job", "new_h1_none", "new_h2_job", "new_h2_none"]
COMPS = LEAVE + JOIN
SIGN = {k: -1 for k in LEAVE} | {k: 1 for k in JOIN}

# lane 44's n_stock (arrivals_counts.csv, edu = all): gate 2
EXPECT_STOCK = {
    (2019, 'men', 'rest'): 139259, (2019, 'men', 'top'): 31107, (2019, 'women', 'rest'): 133499,
    (2019, 'women', 'top'): 27754, (2020, 'men', 'rest'): 130183, (2020, 'men', 'top'): 27611,
    (2020, 'women', 'rest'): 123083, (2020, 'women', 'top'): 25254, (2021, 'men', 'rest'): 137728,
    (2021, 'men', 'top'): 29170, (2021, 'women', 'rest'): 124127, (2021, 'women', 'top'): 26975,
    (2022, 'men', 'rest'): 139669, (2022, 'men', 'top'): 31337, (2022, 'women', 'rest'): 123731,
    (2022, 'women', 'top'): 28276, (2023, 'men', 'rest'): 136073, (2023, 'men', 'top'): 31194,
    (2023, 'women', 'rest'): 122621, (2023, 'women', 'top'): 27632, (2024, 'men', 'rest'): 129589,
    (2024, 'men', 'top'): 29032, (2024, 'women', 'rest'): 122931, (2024, 'women', 'top'): 25440}

# the September start stocks, for the May variant's gate 2: lane 46's n_start
# (output_115 and output_115_2630 account.csv, 2019-2023) and for 2024 lane 44's
# n_stock (22-25) and lane 46's n_end of 2023 -> 2024 (26-30)
EXPECT_START = {
    ('22-25', 2019, 'women', 'top'): 27754, ('22-25', 2019, 'women', 'rest'): 133499, ('22-25', 2019, 'men', 'top'): 31107,
    ('22-25', 2019, 'men', 'rest'): 139259, ('22-25', 2020, 'women', 'top'): 25254, ('22-25', 2020, 'women', 'rest'): 123083,
    ('22-25', 2020, 'men', 'top'): 27611, ('22-25', 2020, 'men', 'rest'): 130183, ('22-25', 2021, 'women', 'top'): 26975,
    ('22-25', 2021, 'women', 'rest'): 124127, ('22-25', 2021, 'men', 'top'): 29170, ('22-25', 2021, 'men', 'rest'): 137728,
    ('22-25', 2022, 'women', 'top'): 28276, ('22-25', 2022, 'women', 'rest'): 123731, ('22-25', 2022, 'men', 'top'): 31337,
    ('22-25', 2022, 'men', 'rest'): 139669, ('22-25', 2023, 'women', 'top'): 27632, ('22-25', 2023, 'women', 'rest'): 122621,
    ('22-25', 2023, 'men', 'top'): 31194, ('22-25', 2023, 'men', 'rest'): 136073,
    ('22-25', 2024, 'women', 'top'): 25440, ('22-25', 2024, 'women', 'rest'): 122931, ('22-25', 2024, 'men', 'top'): 29032,
    ('22-25', 2024, 'men', 'rest'): 129589,
    ('26-30', 2019, 'women', 'top'): 61157,
    ('26-30', 2019, 'women', 'rest'): 188144, ('26-30', 2019, 'men', 'top'): 70500, ('26-30', 2019, 'men', 'rest'): 200350,
    ('26-30', 2020, 'women', 'top'): 60858, ('26-30', 2020, 'women', 'rest'): 183288, ('26-30', 2020, 'men', 'top'): 69535,
    ('26-30', 2020, 'men', 'rest'): 194285, ('26-30', 2021, 'women', 'top'): 62713, ('26-30', 2021, 'women', 'rest'): 178779,
    ('26-30', 2021, 'men', 'top'): 70569, ('26-30', 2021, 'men', 'rest'): 190444, ('26-30', 2022, 'women', 'top'): 65041,
    ('26-30', 2022, 'women', 'rest'): 173077, ('26-30', 2022, 'men', 'top'): 71305, ('26-30', 2022, 'men', 'rest'): 181220,
    ('26-30', 2023, 'women', 'top'): 62533, ('26-30', 2023, 'women', 'rest'): 164312, ('26-30', 2023, 'men', 'top'): 68726,
    ('26-30', 2023, 'men', 'rest'): 169244,
    ('26-30', 2024, 'women', 'top'): 57876, ('26-30', 2024, 'women', 'rest'): 155040, ('26-30', 2024, 'men', 'top'): 63839,
    ('26-30', 2024, 'men', 'rest'): 159194,
}

NOTES: list = []
FAILURES: list = []
DONE: list = []
SUMMARY: dict = {}
BLANKED: set = set()    # transitions with a blanked account row: their gap values are suppressed (audit F2)
T0 = time.time()


def _mod(fname: str, name: str):
    import importlib.util
    spec = importlib.util.spec_from_file_location(name, HERE / fname)
    m = importlib.util.module_from_spec(spec)
    sys.modules[name] = m
    spec.loader.exec_module(m)
    return m


s112 = _mod("112_destinations.py", "s112_for_115")
s112.OUT, s112.NOTES = OUT, NOTES


# ----------------------------------------------------------------------
# SQL (112's joins and birth-year rule; ages widened to 21-25)
# ----------------------------------------------------------------------

def q_sept(t: int, conn) -> pd.DataFrame:
    """Every September-t record of persons aged AGE_MIN-AGE_HI in t, with sex and birth year."""
    q = f"""SELECT agi.P1207_LOPNR_PERSONNR AS person_id,
               agi.P1207_LOPNR_PEORGNR AS employer_id,
               COALESCE(TRY_CAST(agi.KONTANT_ERSATTNING_ULAG_AG AS BIGINT), 0) AS pay,
               CASE WHEN {s112.KON} = '2' THEN 1 ELSE 0 END AS female,
               {s112.FODELSE} AS birth_year
        FROM {s112.agi(t)} agi {s112.DEMO}
        WHERE {t} - {s112.FODELSE} BETWEEN {AGE_MIN} AND {AGE_HI}
          AND agi.P1207_LOPNR_PEORGNR IS NOT NULL
          AND {s112.KON} IN ('1', '2')"""
    return pd.read_sql(q, conn)


def q_may(y: int, conn) -> pd.DataFrame:
    """Every May-y record of persons aged AGE_LO-AGE_HI in y (the end stock of t = y-1), with
    sex and birth year (the May variant)."""
    q = f"""SELECT agi.P1207_LOPNR_PERSONNR AS person_id,
               agi.P1207_LOPNR_PEORGNR AS employer_id,
               COALESCE(TRY_CAST(agi.KONTANT_ERSATTNING_ULAG_AG AS BIGINT), 0) AS pay,
               CASE WHEN {s112.KON} = '2' THEN 1 ELSE 0 END AS female,
               {s112.FODELSE} AS birth_year
        FROM {s112.agi(y, "05")} agi {s112.DEMO}
        WHERE {y} - {s112.FODELSE} BETWEEN {AGE_LO} AND {AGE_HI}
          AND agi.P1207_LOPNR_PEORGNR IS NOT NULL
          AND {s112.KON} IN ('1', '2')"""
    return pd.read_sql(q, conn)


def may_gate(y: int, b: pd.DataFrame, fq_head: pd.Series) -> tuple:
    """Gate 1 for the May pull: pairs at headline employers vs L_counts_sex of May y."""
    c = mc.read_cache(CACHE / f"L_counts_sex_{y}.parquet",
                      require=["employer_id", "year_month", "age_group", "n_emp"])
    if c is None:
        raise RuntimeError(f"L_counts_sex_{y} unreadable")
    n = c[(c["year_month"].astype(str) == f"{y}-05") & (c["age_group"].astype(str) == BAND)
          & c["employer_id"].isin(fq_head.index)]["n_emp"].sum()
    got = b[b["employer_id"].isin(fq_head.index)][["person_id", "employer_id"]].drop_duplicates().shape[0]
    rel = abs(got - n) / max(n, 1)
    return rel, f"May {y}: pairs {got:,} vs cache {int(n):,} (gap {rel:.5f})"


def q_mar(t: int, conn) -> pd.DataFrame:
    """Every March-(t+1) record of persons aged AGE_MIN-AGE_HI in t (the cohorts of both stocks)."""
    q = f"""SELECT agi.P1207_LOPNR_PERSONNR AS person_id,
               agi.P1207_LOPNR_PEORGNR AS employer_id
        FROM {s112.agi(t + 1, "03")} agi {s112.DEMO}
        WHERE {t} - {s112.FODELSE} BETWEEN {AGE_MIN} AND {AGE_HI}
          AND agi.P1207_LOPNR_PEORGNR IS NOT NULL"""
    return pd.read_sql(q, conn)


def schema_check(conn) -> None:
    cols = "P1207_LOPNR_PERSONNR, P1207_LOPNR_PEORGNR, KONTANT_ERSATTNING_ULAG_AG"
    checks = [(s112.agi(t), cols) for t in SEPT_YEARS] + \
             [(s112.agi(t + 1, "03"), cols) for t in TRANS] + \
             ([(s112.agi(t + 1, "05"), cols) for t in TRANS] if END == "05" else []) + \
             [(f"dbo.Individ_{y}", "P1207_LopNr_PersonNr, FodelseAr, Kon") for y in (2019, 2021, 2023)]
    bad = []
    for tbl, c in checks:
        try:
            pd.read_sql(f"SELECT TOP 0 {c} FROM {tbl}", conn)
        except Exception as ex:
            bad.append(f"{tbl} ({c}): {type(ex).__name__}: {str(ex)[:160]}")
    (OUT / f"115_schema_check{OTAG}.txt").write_text(
        "\n".join([f"{len(checks)} table checks"] + (bad or ["all present"])) + "\n", encoding="utf-8")
    if bad:
        raise RuntimeError("schema check failed: " + " | ".join(bad))
    print(f"  schema check: {len(checks)} tables, all columns present")


def pulled(kind: str, t: int, fn, cols, conn_box) -> pd.DataFrame:
    f = CACHE / f"D_{kind}{TAG}_{t}.parquet"
    c = mc.read_cache(f, require=cols) if mc.cache_ok(f) else None
    if c is not None:
        return c[cols]
    if not conn_box:
        conn_box.append(s112.open_conn())
        schema_check(conn_box[0])
        DONE.append("schema")
    s = time.time()
    c = fn(t, conn_box[0])
    for col in cols:
        # ZF: type coercion of a count or key, not a panel fill: the key is filtered IS NOT NULL or n > 0 and a null count means no record on this row.
        c[col] = pd.to_numeric(c[col], errors="coerce").fillna(0).astype("int64")
    mc.write_cache(c[cols], f)
    print(f"  {kind} {t}: {len(c):,} rows in {(time.time() - s) / 60:.1f} min, cached")
    return c[cols]


# ----------------------------------------------------------------------
# the account
# ----------------------------------------------------------------------

def main_jobs(s: pd.DataFrame, t: int) -> pd.DataFrame:
    """One row per person: main job (112's rule), sex, age in t."""
    m = s112.main_job(s)[["person_id", "employer_id", "female", "birth_year"]].copy()
    m["age"] = t - m["birth_year"]
    return m


def pairs(df: pd.DataFrame) -> pd.MultiIndex:
    return pd.MultiIndex.from_frame(df[["person_id", "employer_id"]].drop_duplicates())


def account(t: int, s0: pd.DataFrame, s1: pd.DataFrame, mar: pd.DataFrame, top: pd.Series) -> tuple:
    """Classify every stock member of September t and t+1. Returns (exits, entries):
    person-level frames with the cell's employer, sex and component."""
    head = top.index
    m0, m1 = main_jobs(s0, t), main_jobs(s1, t + 1)
    st0 = m0[m0["age"].between(AGE_LO, AGE_HI) & m0["employer_id"].isin(head)].copy()
    st1 = m1[m1["age"].between(AGE_LO, AGE_HI) & m1["employer_id"].isin(head)].copy()
    mp = pairs(mar)
    sp0, sp1 = pairs(s0), pairs(s1)

    # leaving: the September-t stock
    e = st0.merge(m1[["person_id", "employer_id"]].rename(columns={"employer_id": "emp1"}),
                  on="person_id", how="left")
    in_mar = pd.MultiIndex.from_frame(e[["person_id", "employer_id"]]).isin(mp)
    aged = e["age"] == AGE_HI
    stay = ~aged & (e["emp1"] == e["employer_id"])
    to_head = ~aged & ~stay & e["emp1"].isin(head)
    to_top = to_head & e["emp1"].map(top).eq(1)
    has1 = e["emp1"].notna()
    kept = pd.MultiIndex.from_frame(e[["person_id", "employer_id"]]).isin(sp1)
    e["comp"] = np.select(
        [aged, stay, to_top, to_head, kept,
         ~in_mar & has1, ~in_mar & ~has1, in_mar & has1, in_mar & ~has1],
        ["aged_out", "stay", "to_top", "to_rest", "demoted",
         "left_h1_job", "left_h1_none", "left_h2_job", "left_h2_none"], default="ERROR")

    # joining: the September-(t+1) stock
    n = st1.merge(m0[["person_id", "employer_id"]].rename(columns={"employer_id": "emp0"}),
                  on="person_id", how="left")
    in_mar = pd.MultiIndex.from_frame(n[["person_id", "employer_id"]]).isin(mp)
    was_here = pd.MultiIndex.from_frame(n[["person_id", "employer_id"]]).isin(sp0)
    young = n["age"] == AGE_LO
    stay = ~young & (n["emp0"] == n["employer_id"])
    fr_head = ~young & ~stay & n["emp0"].isin(head)
    fr_top = fr_head & n["emp0"].map(top).eq(1)
    has0 = n["emp0"].notna()
    n["comp"] = np.select(
        [young & was_here, young & in_mar, young, stay, fr_top, fr_head, was_here,
         in_mar & has0, in_mar & ~has0, ~in_mar & has0, ~in_mar & ~has0],
        ["aged_in_incumb", "aged_in_new_h1", "aged_in_new_h2", "stay", "from_top", "from_rest",
         "promoted", "new_h1_job", "new_h1_none", "new_h2_job", "new_h2_none"], default="ERROR")
    for x, side in ((e, "leaving"), (n, "joining")):
        if (x["comp"] == "ERROR").any():
            FAILURES.append(f"{t}: {fn((x['comp'] == 'ERROR').sum())} {side} rows unclassified")
        x["top"] = x["employer_id"].map(top).astype(int)
        x["t"] = t
    return e[["employer_id", "female", "top", "t", "comp"]], n[["employer_id", "female", "top", "t", "comp"]], \
        st0[["employer_id", "female"]].assign(top=lambda d: d["employer_id"].map(top).astype(int)), \
        st1[["employer_id", "female"]].assign(top=lambda d: d["employer_id"].map(top).astype(int))


def check_identity(t, e, n, st0, st1) -> list:
    """Gate 3: N(t+1) - N(t) = joining - leaving in every cell; stays and moves balance."""
    lines = []
    for f in (0, 1):
        for g in (0, 1):
            c0 = int(((st0.female == f) & (st0.top == g)).sum())
            c1 = int(((st1.female == f) & (st1.top == g)).sum())
            ee, nn = e[(e.female == f) & (e.top == g)], n[(n.female == f) & (n.top == g)]
            out = int((ee.comp != "stay").sum())
            inn = int((nn.comp != "stay").sum())
            ok = (c1 - c0 == inn - out) and int((ee.comp == "stay").sum()) == int((nn.comp == "stay").sum())
            if not ok:
                FAILURES.append(f"identity {t} sex {f} top {g}: N {fn(c0)}->{fn(c1)}, joining {fn(inn)}, leaving {fn(out)}")
            lines.append((t, f, g, c0, c1, ok))
    moves_out = int(e.comp.isin(["to_top", "to_rest"]).sum())
    moves_in = int(n.comp.isin(["from_top", "from_rest"]).sum())
    if moves_out != moves_in:
        FAILURES.append(f"moves {t}: {fn(moves_out)} out of headline employers vs {fn(moves_in)} in")
    return lines


# ----------------------------------------------------------------------
# counts, gap and bootstrap
# ----------------------------------------------------------------------

SEX = {1: "women", 0: "men"}
GRP = {1: "top", 0: "rest"}


def employer_matrix(E: pd.DataFrame, N: pd.DataFrame, ST0: pd.DataFrame):
    """Employers x columns (t, sex, comp) plus (t, sex, 'N0'): counts at the
    employer whose cell the person leaves (exits) or joins (entries)."""
    x = pd.concat([E[E.comp != "stay"], N[N.comp != "stay"]], ignore_index=True)
    x = x.assign(col=x["t"].astype(str) + "|" + x["female"].astype(str) + "|" + x["comp"])
    s = ST0.assign(col=ST0["t"].astype(str) + "|" + ST0["female"].astype(str) + "|N0")
    z = pd.concat([x[["employer_id", "col"]], s[["employer_id", "col"]]])
    # ZF: a sum or tabulation with explicit denominators: an absent employer-year adds zero to numerator and denominator alike.
    M = z.groupby(["employer_id", "col"]).size().unstack(fill_value=0)
    cols = [f"{t}|{f}|{k}" for t in TRANS for f in (0, 1) for k in COMPS + ["N0"]]
    # ZF: a sum or tabulation with explicit denominators: an absent employer-year adds zero to numerator and denominator alike.
    M = M.reindex(columns=cols, fill_value=0)
    return M


def gaps(agg_top: np.ndarray, agg_rest: np.ndarray, cols: list) -> dict:
    """From aggregated count vectors (one per group), the contributions and gaps.
    Returns {(window, comp): G} plus per-transition {(t, comp): G}."""
    idx = {c: i for i, c in enumerate(cols)}

    def contrib(v, t, f, k):
        n0 = v[..., idx[f"{t}|{f}|N0"]]
        return SIGN[k] * v[..., idx[f"{t}|{f}|{k}"]] / np.where(n0 > 0, n0, np.nan)

    out = {}
    for k in COMPS:
        per_t = {}
        for t in TRANS:
            per_t[t] = (contrib(agg_top, t, 1, k) - contrib(agg_rest, t, 1, k)) - \
                       (contrib(agg_top, t, 0, k) - contrib(agg_rest, t, 0, k))
            out[(t, k)] = per_t[t]
        out[("after", k)] = np.mean([per_t[t] for t in AFTER], axis=0)
        out[("before", k)] = np.mean([per_t[t] for t in BEFORE], axis=0)
        out[("diff", k)] = out[("after", k)] - out[("before", k)]
    for w in ("after", "before", "diff"):
        out[(w, "TOTAL")] = np.sum([out[(w, k)] for k in COMPS], axis=0)
    for t in TRANS:
        out[(t, "TOTAL")] = np.sum([out[(t, k)] for k in COMPS], axis=0)
    return out


def bootstrap(M: pd.DataFrame, top: pd.Series, groups: np.ndarray, label: str) -> dict:
    """Poisson bootstrap over clusters (employers or industries). Returns SDs."""
    rng = np.random.default_rng(SEED)
    X = M.to_numpy(dtype=np.float64)
    is_top = M.index.map(top).to_numpy() == 1
    g_codes, g_idx = np.unique(groups, return_inverse=True)
    reps = {}
    chunk = 50
    for start in range(0, N_BOOT, chunk):
        b = min(chunk, N_BOOT - start)
        w = rng.poisson(1.0, size=(b, len(g_codes))).astype(np.float64)[:, g_idx]
        at = w[:, is_top] @ X[is_top]
        ar = w[:, ~is_top] @ X[~is_top]
        for key, v in gaps(at, ar, list(M.columns)).items():
            reps.setdefault(key, []).append(v)
    sd = {k: float(np.nanstd(np.concatenate(v), ddof=1)) for k, v in reps.items()}
    NOTES.append(f"bootstrap by {label}: {N_BOOT} Poisson draws over {len(g_codes):,} clusters")
    return sd


def industry_groups(employers: pd.Index) -> np.ndarray:
    key = mc.read_cache(CACHE / KEY_FILE, require=["employer_id", "ind3"])
    if key is None:
        raise RuntimeError(f"{KEY_FILE} is not on the share (script 80 builds it)")
    norm = lambda x: pd.Series(x).astype(str).str.strip().str.replace(r"\.0$", "", regex=True)  # noqa: E731
    kmap = dict(zip(norm(key["employer_id"]), key["ind3"].astype(str)))
    ind = norm(employers).map(kmap).fillna(UNRESOLVED)
    ind = ind.where(~ind.isin(["", "nan", "None"]), UNRESOLVED)
    n_un = int((ind == UNRESOLVED).sum())
    shown = f"{n_un:,}" if (n_un == 0 or n_un >= 5) else "fewer than 5"
    NOTES.append(f"industry: {ind.nunique()} groups incl. the residual; {shown} of {len(ind):,} "
                 "employers unresolved, pooled in ONE residual group")
    return pd.factorize(ind)[0]


def counts_table(E, N, ST0, ST1) -> pd.DataFrame:
    rows = []
    for t in TRANS:
        for f in (1, 0):
            for g in (1, 0):
                sel = lambda d: d[(d.t == t) & (d.female == f) & (d.top == g)]  # noqa: E731
                ee, nn = sel(E), sel(N)
                r = {"transition": f"Sep {t} -> {END_LABEL} {t + 1}", "t": t, "sex": SEX[f], "group": GRP[g],
                     "n_start": int(((ST0.t == t) & (ST0.female == f) & (ST0.top == g)).sum()),
                     "n_end": int(((ST1.t == t) & (ST1.female == f) & (ST1.top == g)).sum()),
                     "stay": int((ee.comp == "stay").sum())}
                for k in LEAVE:
                    r[k] = int((ee.comp == k).sum())
                for k in JOIN:
                    r[k] = int((nn.comp == k).sum())
                rows.append(r)
    a = pd.DataFrame(rows)
    num = ["n_start", "n_end", "stay"] + COMPS
    thin = ((a[num] > 0) & (a[num] < 5)).any(axis=1)
    if thin.any():
        a.loc[thin, num] = np.nan
        NOTES.append(f"{int(thin.sum())} account rows blanked (a count of 1-4)")
    return a


# ----------------------------------------------------------------------
# summary
# ----------------------------------------------------------------------

def fn(n) -> str:
    """A count for an exported text: 1-4 never printed (ChatGPT review C5)."""
    n = int(n)
    return "fewer than 5" if 0 < n < 5 else f"{n:,}"


def small(note: str) -> str:
    return re.sub(r"(?<![\d.,])([1-4]) (duplicated|employers|persons)", r"fewer than 5 \2", note)


def write_summary() -> None:
    L = [f"115: THE FULL ACCOUNT OF YOUNG EMPLOYMENT ({BAND}) AT THE HEADLINE EMPLOYERS, "
         f"SEPTEMBER TO {END_LABEL.upper()} (lane {'46' if END == '09' else '47'})",
         "=" * 78, "", f"Parts finished: {' '.join(DONE) or 'none yet'}",
         f"Minutes so far: {(time.time() - T0) / 60:.1f}", ""]
    for key, title in (("gate1", f"GATE 1 (Sept pairs aged {BAND} at headline employers vs L_counts_sex):"),
                       ("gate2", "GATE 2 (stock reproduces lane 44's n_stock, 24 cells; ages 22-25 only):"
                        if END == "09" else "GATE 2 (September start stocks reproduce lanes 44/46, 24 cells):"),
                       ("gate3", f"GATE 3 (identity N(end) - N(Sept) = joining - leaving, every cell; moves balance):")):
        if key in SUMMARY:
            L += [title] + [f"  {x}" for x in SUMMARY[key]] + [""]
    if "account" in SUMMARY and not FAILURES:
        a = SUMMARY["account"]
        L += ["THE ACCOUNT, women at the most exposed employers (counts; leaving -, joining +):"]
        w = a[(a.sex == "women") & (a.group == "top")]
        L.append("  component        " + " ".join(f"{t}->{t + 1 - 2000:02d}".rjust(8) for t in TRANS))
        for k in ["n_start"] + COMPS + ["n_end"]:
            L.append(f"  {k:<16} " + " ".join(f"{v:>8,.0f}" if pd.notna(v) else "       ." for v in w[k]))
        L += [""]
    if "gap" in SUMMARY and not FAILURES:
        g = SUMMARY["gap"]
        L += ["THE GAP BY CHANNEL: contribution to growth, (women top - women rest) - (men top - men rest),",
              f"  per cent of the start stock per transition (Sept -> {END_LABEL}); after = "
              f"{', '.join(f'{t}->{t + 1 - 2000:02d}' for t in AFTER)}, before = "
              f"{', '.join(f'{t}->{t + 1 - 2000:02d}' for t in BEFORE)};",
              "  SE: bootstrap by employer [by industry]. The rows sum to TOTAL exactly.",
              f"  {'component':<16} {'after':>8} {'before':>8} {'diff':>8}  {'SE emp':>7} {'[SE ind]':>9}  carries?"]
        for _, r in g.iterrows():
            car = ""
            if r["component"] != "TOTAL" and np.isfinite(r["diff"]) and np.isfinite(r["se_diff_employer"]) \
                    and r["se_diff_employer"] > 0:
                ok = abs(r["diff"] / r["se_diff_employer"]) >= 1.96 and abs(r["diff"] / r["se_diff_industry"]) >= 1.96
                car = "YES" if ok else ""
            fm = lambda v, w=8: f"{100 * v:>+{w}.2f}" if np.isfinite(v) else " " * (w - 1) + "."  # noqa: E731
            L.append(f"  {r['component']:<16} {fm(r['after'])} {fm(r['before'])} {fm(r['diff'])}  "
                     f"{fm(r['se_diff_employer'], 7).replace('+', ' ')} "
                     f"[{fm(r['se_diff_industry'], 7).replace('+', ' ')}]  {car}")
        L += ["", "  per transition (point values, per cent):",
              "  " + f"{'component':<16}" + "".join(f"{t}->{t + 1 - 2000:02d}".rjust(9) for t in TRANS)]
        pt = SUMMARY["per_t"]
        for k in COMPS + ["TOTAL"]:
            L.append(f"  {k:<16}" + "".join(f"{100 * pt[(t, k)]:>+9.2f}" if np.isfinite(pt[(t, k)])
                                            else "        ." for t in TRANS))
        L += ["", "HOW TO READ IT",
              "  TOTAL 'after' is the gap in growth of young women vs young men at exposed vs other",
              f"  employers per {'year (September to September)' if END == '09' else 'September-May transition (eight months, not a year)'}"
              " since September 2022; each row is the part of it that one channel",
              "  carries. 'diff' compares with the three transitions before. A channel 'carries' the",
              "  change if its diff is distinguishable from zero under both bootstraps (read rule).", ""]
    if NOTES:
        L += ["NOTES:"] + [f"  {small(n)}" for n in NOTES] + [""]
    fails = list(FAILURES)
    if "finished" not in SUMMARY:
        fails.append("run not finished (if the job has stopped, it was killed)")
    if FAILURES:
        fails.append("NO ACCOUNT OR GAP FILE WRITTEN (a gate failed); return code 1")
    L += ["FAILED: " + ("; ".join(fails) if fails else "none")]
    (OUT / f"115_summary{OTAG}.txt").write_text("\n".join(L) + "\n", encoding="utf-8")


def main() -> int:
    global T0
    T0 = time.time()
    mc.Tee(OUT / f"115_log{OTAG}.txt")
    print("=" * 70)
    print(f"115: STOCK ACCOUNT -> {OUT.name}")
    print("=" * 70)
    write_summary()
    rc, conn_box = 0, []
    for stale in (OUT / f"account{OTAG}.csv", OUT / f"gap{OTAG}.csv"):
        stale.unlink(missing_ok=True)                    # A2: no old file beside a new summary
    try:
        fq_head, fq_all, sexc = s112.employers_and_groups()
        top = (fq_head == 4).astype(int)
        s112.AGE_LO, s112.AGE_HI = AGE_LO, AGE_HI          # gate 1 reads the band's L_counts_sex rows
        DONE.append("employers")
        sept, g1 = {}, []
        for t in SEPT_YEARS:
            s = pulled("sept", t, q_sept, S_COLS, conn_box)
            sept[t] = s
            b = s[(t - s["birth_year"]).between(AGE_LO, AGE_HI)]  # the band, as L_counts_sex counts it
            rel, line = s112.gate_line(t, b, fq_head, sexc)
            g1.append(line)
            if rel > 0.001:
                FAILURES.append(f"gate 1 {t}: Sept pairs miss the L_counts cache by {rel:.4f}")
        ends = {}
        if END == "05":
            for t in TRANS:
                s = pulled("may", t + 1, q_may, S_COLS, conn_box)
                ends[t + 1] = s
                rel, line = may_gate(t + 1, s[(t + 1 - s["birth_year"]).between(AGE_LO, AGE_HI)], fq_head)
                g1.append(line)
                if rel > 0.001:
                    FAILURES.append(f"gate 1 May {t + 1}: May pairs miss the L_counts cache by {rel:.4f}")
        else:
            ends = {t + 1: sept[t + 1] for t in TRANS}
        SUMMARY["gate1"] = g1
        del sexc
        DONE.append("sept")
        write_summary()
        E, N, ST0, ST1, g3 = [], [], [], [], []
        for t in TRANS:
            mar = pulled("mar", t, q_mar, M_COLS, conn_box)
            e, n, st0, st1 = account(t, sept[t], ends[t + 1], mar, top)
            for l3 in check_identity(t, e, n, st0, st1):
                g3.append(f"{l3[0]}->{l3[0] + 1} {SEX[l3[1]]:<5} {GRP[l3[2]]:<4} N {l3[3]:,} -> {l3[4]:,}  "
                          f"{'ok' if l3[5] else 'MISS'}")
            E.append(e)
            N.append(n)
            ST0.append(st0.assign(t=t))
            ST1.append(st1.assign(t=t))
            del mar
            gc.collect()
        E, N = pd.concat(E, ignore_index=True), pd.concat(N, ignore_index=True)
        ST0, ST1 = pd.concat(ST0, ignore_index=True), pd.concat(ST1, ignore_index=True)
        SUMMARY["gate3"] = g3
        g2 = []
        if END == "05":
            for (bd, y, sx, grp), exp in EXPECT_START.items():
                if bd != BAND:
                    continue
                f, gg = int(sx == "women"), int(grp == "top")
                got = int(((ST0.t == y) & (ST0.female == f) & (ST0.top == gg)).sum())
                if got != exp:
                    FAILURES.append(f"gate 2 {y} {sx} {grp}: Sept stock {fn(got)} vs lanes 44/46 {exp:,}")
                g2.append(f"{y} {sx:<5} {grp:<4} {got:,} vs {exp:,} {'ok' if got == exp else 'MISS'}")
        elif BAND != "22-25":
            g2.append(f"not applicable to ages {BAND} (lane 44 counted 22-25 only); gates 1 and 3 apply")
        for (y, sx, grp), exp in (EXPECT_STOCK.items() if (BAND == "22-25" and END == "09") else []):
            f, gg = int(sx == "women"), int(grp == "top")
            if y in TRANS:
                got = int(((ST0.t == y) & (ST0.female == f) & (ST0.top == gg)).sum())
            else:
                got = int(((ST1.t == y - 1) & (ST1.female == f) & (ST1.top == gg)).sum())
            if got != exp:
                FAILURES.append(f"gate 2 {y} {sx} {grp}: stock {fn(got)} vs lane 44 {exp:,}")
            g2.append(f"{y} {sx:<5} {grp:<4} {got:,} vs {exp:,} {'ok' if got == exp else 'MISS'}")
        SUMMARY["gate2"] = g2
        DONE.append("account")
        a = counts_table(E, N, ST0, ST1)
        BLANKED.update(int(x) for x in a.loc[a["n_start"].isna(), "t"].unique())
        SUMMARY["account"] = a
        write_summary()

        M = employer_matrix(E, N, ST0)
        is_top = M.index.map(top).to_numpy() == 1
        X = M.to_numpy(dtype=np.float64)
        point = gaps(X[is_top].sum(axis=0), X[~is_top].sum(axis=0), list(M.columns))
        SUMMARY["per_t"] = {k: (np.nan if k[0] in BLANKED else float(v))
                            for k, v in point.items() if isinstance(k[0], int)}
        sd_e = bootstrap(M, top, M.index.to_numpy(), "employer")
        DONE.append("boot_employer")
        sd_i = bootstrap(M, top, industry_groups(M.index), "industry")
        DONE.append("boot_industry")
        hide = {"after": bool(BLANKED & set(AFTER)), "before": bool(BLANKED & set(BEFORE))}
        hide["diff"] = hide["after"] or hide["before"]
        if BLANKED:
            NOTES.append(f"gap values suppressed for windows containing transitions {sorted(BLANKED)} "
                         "(a blanked account row could otherwise be recovered)")
        rows = []
        for k in COMPS + ["TOTAL"]:
            rows.append({"component": k, "sign": SIGN.get(k, 0),
                         "after": float(point[("after", k)]), "before": float(point[("before", k)]),
                         "diff": float(point[("diff", k)]),
                         "se_after_employer": sd_e[("after", k)], "se_diff_employer": sd_e[("diff", k)],
                         "se_after_industry": sd_i[("after", k)], "se_diff_industry": sd_i[("diff", k)]})
        g = pd.DataFrame(rows)
        for w in ("after", "before", "diff"):
            if hide[w]:
                g[[c for c in g.columns if c == w or c.startswith(f"se_{w}_")]] = np.nan
        SUMMARY["gap"] = g
        DONE.append("gap")
        if FAILURES:                                     # ChatGPT review A2: no export after a failed gate
            rc = 1
        else:
            a.drop(columns="t").to_csv(OUT / f"account{OTAG}.csv", index=False)
            g.to_csv(OUT / f"gap{OTAG}.csv", index=False)
        SUMMARY["finished"] = True
    except BaseException as ex:
        print(f"FAILED: {type(ex).__name__}: {ex}")
        traceback.print_exc()
        FAILURES.append(f"{type(ex).__name__}: {small(str(ex)[:200])}")
        rc = 1
    for c in conn_box:
        try:
            c.close()
        except Exception:
            pass
    write_summary()
    print(f"115 finished in {(time.time() - T0) / 60:.1f} min, rc={rc}")
    return rc


if __name__ == "__main__":
    sys.exit(main())
