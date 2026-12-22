#!/usr/bin/env python3
"""
127_destination_employers.py -- lane 62: how large and how productive is the
                                employer the young work for a year later,
                                women against men, after September 2022.

======================================================================
  RUNS IN MONA, through run_lane62.py (one job). Reuses lane 47's frame
  (116_pay.py, imported, not copied) and its caches: D_pay2_<year>09
  (September records of persons born 1989-2003), D_sept* (lane 46's
  stocks), D_epay_2019, I_industry_key. A cache that is no longer on the
  share is pulled again by 116's own query.
  NEW SQL, both small and aggregated on the server:
    D_esize_<year>09   per employer, the number of counted persons aged
                       22-69 in September 2019 ... 2024 (six queries);
    D_serrano_2019     Serrano_Serrano_<date> at accounting year 2019:
                       value added, employees, value added per employee
                       (one query; the columns are checked first).
  No Poisson fit. Budget: 30-60 min.
======================================================================

QUESTION (ML, 22 December 2026, after Bonin, Darougheh and Kuchler's draft
of 18 December, where the employment decline at adopting firms sits at
firms under 100 full-time equivalents). Lane 46 found that, relative to
young men, fewer young women moved to the most exposed employers after
September 2022. Lane 47 found that the PAY LEVEL of the employer they
worked for a year later did not fall relative to men's. This script asks
the same for two other properties of that employer: its SIZE and its VALUE
ADDED PER EMPLOYEE. Where the young end up may matter for how they meet
the technology later.

POPULATIONS, WINDOWS, CONTRASTS, STANDARD ERRORS: 116's, unchanged (read
its docstring). Persons with a main job in September t = 2019 ... 2023, in
three bands (21-24, 22-25, 26-30), by the origin employer's group (top,
rest, outside), followed to September t+1. Before: t = 2019-2021. After:
t = 2022-2023. A window's value is the plain average of its cohorts'
means. Contrasts are after minus before; SEs are Poisson bootstraps over
origin employers and over three-digit industries.

EMPLOYER PROPERTIES
  size      the number of counted persons aged 22-69 at the employer in
            the month (the paper's counting rule: a declaration record,
            birth year known). Two versions: in the outcome month itself
            (September t+1), and frozen in September 2019 (a fixed ladder,
            like 116's employer pay level; missing for an employer with no
            counted person in September 2019, and NEVER zero).
  accounts  the employer has a 2019 row in Serrano with a value added per
            employee. Serrano holds limited companies: municipalities,
            regions, state agencies and sole traders have no row. Lane 73
            matched most of the paper's employers on the balance sheet;
            the share of PERSONS covered is lower because the public
            sector is large. A person at an employer without
            accounts has NO productivity value; nothing is filled in.
  value added per employee: Serrano's own ratio (ny_foradlvpanst); where it
            is missing and value added and employees are there, their
            ratio, but only if the two are shown to be in the same unit
            (median of their ratio between 0.8 and 1.25 over the firms
            that have both, more than ten of them). 2019, frozen: a fixed
            ladder of employers.

OUTCOMES in September t+1 (and the same at the origin employer in t, as
base_*). All are defined only for persons with a main employer that month;
read them beside emp_h1 (116's: pay above zero that month).
  lsize_h1    log size of the main employer, that month
  big_h1      that size is 100 or more (0/1)
  lsize19_h1  log September-2019 size of the main employer (fixed ladder)
  hasacc_h1   the main employer has accounts (0/1)
  lvapw_h1    log value added per employee, 2019 (employers with accounts
              and a positive value)
  vahigh_h1   value added per employee above the employment-weighted median
              across employers with accounts, 2019 (0/1; among persons at
              an employer with accounts)
  epay_h1, emp_h1   116's, recomputed here for the gate.

GATES (a miss means no analytical file for that band)
  0. the industry key is readable (116's gate 0).
  1. the 22-25 and 26-30 stocks reproduce lane 46's n_start (116's gate 1).
  2. women minus men on epay_h1 and emp_h1, among rest and outside starters,
     reproduce lane 47's exported values within 0.000002 in every band. They
     are read from output_116\\pay_did.csv on the share, where lane 47 wrote
     them. The frame is then lane 47's. If that file is gone the gate is
     reported as NOT RUN and the results are still delivered.
  3. coverage, said out loud before it is accepted: the size of the main
     employer in the outcome month must be known for at least 99 per cent
     of persons with a main employer (every such employer has at least the
     person's own record, unless the person is under 22 that month); and
     at least 50 per cent of the paper's employers must have accounts
     (lane 73 matched well above that). Less is a key problem, not a thin
     sample.

PRIMARY FAMILY AND READ RULE, FIXED BEFORE THE RUN. Women minus men, after
minus before, among those starting at rest and at outside, for lsize_h1
and lvapw_h1, in the three bands: 12 tests. Holm's step-down is taken over
the tests that have a value (the summary states how many): if the accounts
are not read or a band misses a gate the family is smaller, and the
rejections are then read against the 12 by hand. p from the larger of the
two SEs; Holm's step-down at 5 per cent. A positive value says that, relative
to young men from the same origin group, young women were a year later at
larger (more productive) employers than before September 2022. Everything
else is exploratory. A contrast that does not reject is not evidence of no
change: read its interval. The populations are 116's broad ones: this is a
description of where the two sexes work, not the effect of anything.

LATE-FAILURE RULE. Every pull is cached when it returns. Each band runs in
its own guard; the exports are rewritten after every band; the summary
after every step. If the accounts cannot be read, the size results are
still delivered and the productivity rows are missing, with the reason.

PREFLIGHT. The first step (script 128) checks that the scripts, the input
file and the cache files of earlier trips this lane reads are on the share
(47L's counts 2019-2025, 67's counts by sex, 82's occupation file, 80's
industry key) and pulls again any that is gone, by the query that made it.
A script that is gone stops the lane at once with the list of what to
upload (the runner asks before this script starts, since this script
cannot start without them). A rebuilt count or occupation file is tested
by gates 1 and 2. A rebuilt industry key is tested by no gate: it enters
only the industry-clustered standard error, and a note compares its
number of employers with the number in lane 47's summary.

DISCLOSURE (116's rules). A cell mean needs at least 10 persons in every
cohort it averages and, for a 0/1 variable, at least 5 with and 5 without
in every cohort; a contrast built on a blanked cell is blanked with its
SEs. Added here: a mean of an employer property (size, value added, pay
level) also needs five distinct employers behind it, and a variable with a
cell that has the persons but not the employers has every contrast of
that band blanked. Counts are exported only for whole populations (persons per sex x
origin x cohort, the numbers lane 47 already exported). The employer table
is three rows (top, rest, outside) of employment-weighted means over
thousands of employers each, with the number of employers; a row under 5
employers is blanked. No employer or person identifier leaves the script.
The firm-level caches (D_esize_*, D_serrano_2019) stay in the cache folder
and are NOT for export.

EXPORT (output_127\\): 127_summary.txt, dest_did.csv, dest_cells.csv,
dest_cohorts.csv, employers_2019.csv. Second tier: 127_log.txt.

    python 127_destination_employers.py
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

OUT = HERE / os.environ.get("CANARIES_127_OUT", "output_127")
OUT.mkdir(parents=True, exist_ok=True)
# 116, 115, 112 and 110 create their output folder when imported: point them here.
for _v in ("CANARIES_116_OUT", "CANARIES_115_OUT", "CANARIES_112_OUT", "CANARIES_110_OUT",
           "CANARIES_82_OUT", "CANARIES_80_OUT", "CANARIES_73_OUT", "CANARIES_107_OUT"):
    os.environ.setdefault(_v, str(OUT))
CACHE = mc.CACHE_DIR
RUN_ID = time.strftime("127-%Y%m%d-%H%M%S")

SIZE_AGES = (22, 69)
BIG = 100                                  # counted persons aged 22-69 in the month (a head count;
                                           # the Danish cut is 100 full-time equivalents)
EMP_FLOOR = 5                              # distinct employers behind a published employer property
ACC_YEAR = 2019
SERRANO_LIKE = "Serrano[_]Serrano[_]%"
SERRANO_COLS = {"key": "P1207_Lopnr_ORGNR", "year": "ser_year", "vapw": "ny_foradlvpanst",
                "va": "rr04c_foradlv", "n_acc": "bslov_antanst"}   # verified catalogue, 21 Sep 2026
S_COLS = ["employer_id", "n_all"]
A_COLS = ["employer_id", "vapw", "va", "n_acc"]
MIN_SIZE_COVER = 0.99
MIN_ACC_MATCH = 0.50
GATE_TOL = 2e-6

DEST_VARS = ("lsize_h1", "big_h1", "lsize19_h1", "hasacc_h1", "lvapw_h1", "vahigh_h1")
GATE_VARS = ("epay_h1", "emp_h1")
BOOT_VARS = list(DEST_VARS + GATE_VARS)
BASE_VARS = ("base_lsize", "base_big", "base_lsize19", "base_hasacc", "base_lvapw", "base_vahigh",
             "base_age")
BINARY_VARS = {"big_h1", "hasacc_h1", "vahigh_h1", "emp_h1", "base_big", "base_hasacc", "base_vahigh"}
PRIMARY_VARS = ("lsize_h1", "lvapw_h1")
PRIMARY_CONTRASTS = ("women-men rest", "women-men outside")

# Gate 2 reads lane 47's own export where lane 47 wrote it. No register number
# is typed into this script (the code repository is public).
LANE47_DID = HERE / "output_116" / "pay_did.csv"
GATE_KEYS = [(v, k) for v in GATE_VARS for k in PRIMARY_CONTRASTS]

FAILURES: list = []
DONE: list = []
SUMMARY: dict = {}
T0 = time.time()

READ_RULES = [
    "READ RULES, FIXED BEFORE THE RUN:",
    "  PRIMARY FAMILY: women minus men, after minus before, among those starting at",
    "  rest and at outside, for lsize_h1 (log size of the employer a year later) and",
    "  lvapw_h1 (its log value added per employee, 2019), three bands: 12 tests.",
    "  p from the larger of the two SEs; Holm at 5 per cent. Positive = relative to",
    "  young men, young women were a year later at larger (more productive)",
    "  employers than before September 2022. The rest is exploratory.",
    "  GATES: lane 46's stocks; lane 47's women-minus-men contrasts on epay_h1 and",
    "  emp_h1 within 0.000002; size known for 99 per cent of persons with a main",
    "  employer; accounts for at least half of the paper's employers.",
    "  A blanked value is a cell under the disclosure floor or a missing input,",
    "  never a zero.",
]


def _mod(fname: str, name: str):
    import importlib.util
    spec = importlib.util.spec_from_file_location(name, HERE / fname)
    m = importlib.util.module_from_spec(spec)
    sys.modules[name] = m
    spec.loader.exec_module(m)
    return m


# 116 is lane 47's script. It is imported so that the populations, the main-job
# rule, the windows, the contrasts and the bootstrap are literally the same code.
s116 = _mod("116_pay.py", "s116_for_127")
# The check of what earlier trips left on the share, and its rebuild where a
# file is gone. Loaded once here so that the dry run can replace its pulls.
pre128 = _mod("128_preflight.py", "pre128_for_127")
s115, s112 = s116.s115, s116.s112
NOTES = s116.NOTES                         # 116, 115 and 112 all write their notes here
fn = s116.fn


def configure() -> None:
    """Narrow 116 to what this script uses: September records only, the one-year
    horizon, no occupation data; and hand it this script's variable lists."""
    s116.OUT, s116.CACHE = OUT, CACHE
    s116.PAY_DATES = [(y, "09") for y in range(2019, 2025)]
    s116.OCC_YEARS = ()
    s116.HZ = {"h1": (1, "09")}
    s116.NO_2025 = set()
    s116.BOOT_VARS = BOOT_VARS
    s116.BINARY = ("emp", "big", "hasacc", "vahigh")       # first word of the 0/1 variables
    s116.PRIMARY_VARS, s116.PRIMARY_CONTRASTS = PRIMARY_VARS, PRIMARY_CONTRASTS


# ----------------------------------------------------------------------
# SQL (both aggregated on the server; no person row comes back)
# ----------------------------------------------------------------------

def q_esize(date: tuple, conn) -> pd.DataFrame:
    """Per employer: counted persons aged 22-69 in the month (the paper's rule;
    birth year and the joins are 112's)."""
    y, m = date
    q = f"""SELECT x.employer_id, COUNT(DISTINCT x.person_id) AS n_all
        FROM (SELECT agi.P1207_LOPNR_PEORGNR AS employer_id,
                     agi.P1207_LOPNR_PERSONNR AS person_id
              FROM {s112.agi(y, m)} agi {s112.DEMO}
              WHERE {y} - {s112.FODELSE} BETWEEN {SIZE_AGES[0]} AND {SIZE_AGES[1]}
                AND agi.P1207_LOPNR_PEORGNR IS NOT NULL) x
        GROUP BY x.employer_id"""
    return pd.read_sql(q, conn)


def serrano_table(conn) -> str:
    """The Serrano firm table and a check that the five columns exist under the
    names of the verified catalogue. The error names what was found."""
    t = pd.read_sql("SELECT TABLE_NAME FROM INFORMATION_SCHEMA.TABLES "
                    f"WHERE TABLE_NAME LIKE '{SERRANO_LIKE}'", conn)["TABLE_NAME"].astype(str)
    if not len(t):
        raise RuntimeError("no table named Serrano_Serrano_<date> in the database")
    tab = sorted(t)[-1]
    cols = set(pd.read_sql("SELECT COLUMN_NAME FROM INFORMATION_SCHEMA.COLUMNS "
                           f"WHERE TABLE_NAME = '{tab}'", conn)["COLUMN_NAME"].astype(str))
    lower = {c.lower(): c for c in cols}
    missing = [c for c in SERRANO_COLS.values() if c.lower() not in lower]
    if missing:
        near = sorted(c for c in cols if any(k in c.lower() for k in ("foradl", "antanst", "orgnr", "year")))
        raise RuntimeError(f"{tab} lacks {missing}; similar columns there: {near}")
    NOTES.append(f"accounts: {tab}, columns {', '.join(SERRANO_COLS.values())} all present "
                 f"({len(t)} Serrano_Serrano table(s) in the database)")
    return tab


def q_serrano(year: int, conn) -> pd.DataFrame:
    """One row per firm-year at accounting year `year`: value added per employee,
    value added, employees."""
    tab = serrano_table(conn)
    c = SERRANO_COLS
    q = (f"SELECT [{c['key']}] AS employer_id, [{c['vapw']}] AS vapw, [{c['va']}] AS va, "
         f"[{c['n_acc']}] AS n_acc FROM dbo.[{tab}] WHERE [{c['year']}] = {year} "
         f"AND [{c['key']}] IS NOT NULL")
    return pd.read_sql(q, conn)


# ----------------------------------------------------------------------
# employer properties
# ----------------------------------------------------------------------

def load_sizes(conn_box: list) -> dict:
    """{(year, '09'): size by employer}. An employer absent from a month has no
    counted person aged 22-69 that month: it is absent here too, not zero."""
    out = {}
    for d in s116.PAY_DATES:
        c = s116.pulled("esize", d, q_esize, S_COLS, (), conn_box)
        c = c[c["n_all"] > 0]
        if c["employer_id"].duplicated().any():
            raise RuntimeError(f"employer size {d}: an employer appears twice")
        out[d] = c.set_index("employer_id")["n_all"].astype(float)
        NOTES.append(f"employer size, September {d[0]}: {len(c):,} employers with a counted person "
                     f"aged {SIZE_AGES[0]}-{SIZE_AGES[1]}; {int((c['n_all'] >= BIG).sum()):,} with {BIG} or more")
    return out


def load_accounts(conn_box: list, size19: pd.Series):
    """Employer properties from the 2019 accounts: a frame indexed by employer
    with vapw (value added per employee), lvapw (its log where positive) and
    vahigh (above the employment-weighted median). None, with the reason
    recorded, if the accounts cannot be read: the size results do not depend
    on them."""
    try:
        f = CACHE / f"D_serrano_{ACC_YEAR}.parquet"
        a = mc.read_cache(f, require=A_COLS) if mc.cache_ok(f) else None
        if a is None:
            if not conn_box:
                conn_box.append(s112.open_conn())
            t = time.time()
            a = q_serrano(ACC_YEAR, conn_box[0])[A_COLS]
            # Both sides of the join are int64: 116's caches hold the employer
            # key as int64 and Serrano's is an int (failure class 3).
            a["employer_id"] = pd.to_numeric(a["employer_id"], errors="coerce")
            a = a[a["employer_id"].notna()].copy()
            a["employer_id"] = a["employer_id"].astype("int64")
            for c in ("vapw", "va", "n_acc"):
                a[c] = pd.to_numeric(a[c], errors="coerce").astype("float64")
            mc.write_cache(a, f)
            print(f"  accounts {ACC_YEAR}: {len(a):,} rows in {(time.time() - t) / 60:.1f} min, cached")
        n_raw = len(a)
        if not n_raw:
            raise RuntimeError(f"no Serrano row at accounting year {ACC_YEAR}")
        # A firm with two rows in the year (two financial years ending in it):
        # the row with more employees is kept, and the number is reported.
        a = a.sort_values(["employer_id", "n_acc"], ascending=[True, False], na_position="last")
        dup = int(a["employer_id"].duplicated().sum())
        a = a.drop_duplicates("employer_id").set_index("employer_id")
        own = a["vapw"]
        ratio = (a["va"] / a["n_acc"]).where(a["n_acc"] > 0)
        both = own.notna() & ratio.notna() & (own > 0) & (ratio > 0)
        corr = float(np.corrcoef(np.log(own[both]), np.log(ratio[both]))[0, 1]) if both.sum() > 10 else np.nan
        # A correlation of logs is blind to a constant factor (SEK against
        # thousand SEK, say). The median of the two routes' ratio is not: the
        # fallback is used only if the two are in the same unit, and a firm
        # without Serrano's own ratio is otherwise left without a value.
        unit = float((own[both] / ratio[both]).median()) if both.sum() > 10 else np.nan
        same_unit = unit == unit and 0.8 <= unit <= 1.25
        why_not = ("" if same_unit else
                   ", NOT USED: ten or fewer firms have both, so the unit cannot be checked" if unit != unit else
                   ", NOT USED: the two routes are not in the same unit")
        a["vapw"] = own.where(own.notna(), ratio) if same_unit else own
        a = a[np.isfinite(a["vapw"])].copy()
        NOTES.append(f"accounts {ACC_YEAR}: {n_raw:,} rows, {fn(dup) if dup else 'no'} second rows of a firm "
                     f"dropped, {len(a):,} firms with a value added per employee "
                     f"({int(own.notna().sum()):,} from Serrano's own ratio, the rest value added over "
                     f"employees{why_not}); "
                     f"log correlation of the two where both exist {corr:.3f}, median of their ratio {unit:.3f}; "
                     f"{100 * float((a['vapw'] <= 0).mean()):.1f} per cent not positive (no log, counted as not high)")
        a["lvapw"] = np.log(a["vapw"].where(a["vapw"] > 0))
        # Employment-weighted median: half of the workers at employers with accounts
        # (September 2019 head counts) work above it.
        w = size19.reindex(a.index)
        k = a[w.notna()].assign(w=w[w.notna()]).sort_values("vapw")
        if not len(k):
            raise RuntimeError("no employer of September 2019 has accounts: the key does not match")
        cut = float(k["vapw"].iloc[int(np.searchsorted(k["w"].cumsum().to_numpy(), 0.5 * k["w"].sum()))])
        a["vahigh"] = (a["vapw"] > cut).astype(float)
        SUMMARY["va_cut_ok"] = True
        NOTES.append(f"accounts: {len(k):,} of {len(size19):,} employers of September 2019 have accounts "
                     f"({100 * len(k) / max(len(size19), 1):.1f} per cent), holding "
                     f"{100 * float(k['w'].sum() / size19.sum()):.1f} per cent of counted persons")
        return a[["vapw", "lvapw", "vahigh"]]
    except BaseException as ex:
        print(f"  ACCOUNTS FAILED: {type(ex).__name__}: {ex}")
        traceback.print_exc()
        FAILURES.append(f"accounts not read ({type(ex).__name__}: {s115.small(str(ex)[:220])}); "
                        "size results delivered, productivity rows missing")
        return None


def employer_table(sizes: dict, acc, fq_head: pd.Series) -> pd.DataFrame:
    """The employers of September 2019 by group, weighted by their counted
    persons: how the most exposed differ from the rest in size and value
    added per employee."""
    s = sizes[(2019, "09")]
    e = pd.DataFrame({"size": s})
    q = fq_head.reindex(e.index)
    e["group"] = np.where(q == 4, "top", np.where(q.notna(), "rest", "outside"))
    e["has"] = e.index.isin(acc.index).astype(float) if acc is not None else np.nan
    e["lvapw"] = acc["lvapw"].reindex(e.index) if acc is not None else np.nan
    e["vahigh"] = acc["vahigh"].reindex(e.index) if acc is not None else np.nan
    rows = []
    for g, x in e.groupby("group"):
        w = x["size"]
        pos = x["lvapw"].notna()
        hv = x["vahigh"].notna()
        r = {"group": g, "n_employers": len(x), "counted_persons": float(w.sum()),
             "mean_log_size_weighted": float(np.average(np.log(w), weights=w)),
             f"share_persons_at_{BIG}plus": float(w[w >= BIG].sum() / w.sum()),
             "share_persons_with_accounts": float((w * x["has"]).sum() / w.sum()) if acc is not None else np.nan,
             "n_employers_with_accounts": int(x["has"].sum()) if acc is not None else np.nan,
             "mean_log_vapw_weighted": float(np.average(x.loc[pos, "lvapw"], weights=w[pos])) if pos.any() else np.nan,
             "share_persons_vahigh": float((w[hv] * x.loc[hv, "vahigh"]).sum() / w[hv].sum()) if hv.any() else np.nan}
        if r["n_employers"] < 5 or (acc is not None and r["n_employers_with_accounts"] < 5):
            r = {k: (v if k == "group" else np.nan) for k, v in r.items()}
        rows.append(r)
    t = pd.DataFrame(rows)
    head_missing = int((~fq_head.index.isin(e.index)).sum())
    NOTES.append(f"employer table: {fn(head_missing) if head_missing else 'no'} of the paper's {len(fq_head):,} "
                 "employers had no counted person in September 2019 (not in the table)")
    return t.assign(run_id=RUN_ID)


# ----------------------------------------------------------------------
# persons and outcomes
# ----------------------------------------------------------------------

def employer_props(emp: pd.Series, size_now: pd.Series, size19: pd.Series, acc, prefix: str,
                   suffix: str) -> dict:
    """The properties of each person's employer `emp` (NaN: no main employer).
    Every value is missing where the property is not known; none is filled."""
    has_emp = emp.notna()
    sz = emp.map(size_now)
    out = {f"{prefix}lsize{suffix}": np.log(sz.where(sz > 0)),
           f"{prefix}big{suffix}": (sz >= BIG).astype(float).where(sz.notna()),
           f"{prefix}lsize19{suffix}": np.log(emp.map(size19).where(lambda v: v > 0))}
    if acc is None:
        for v in ("hasacc", "lvapw", "vahigh"):
            out[f"{prefix}{v}{suffix}"] = pd.Series(np.nan, index=emp.index)
    else:
        out[f"{prefix}hasacc{suffix}"] = emp.isin(acc.index).astype(float).where(has_emp)
        out[f"{prefix}lvapw{suffix}"] = emp.map(acc["lvapw"])
        out[f"{prefix}vahigh{suffix}"] = emp.map(acc["vahigh"])
    return out


def outcomes(t: int, st: pd.DataFrame, F: dict, epay: pd.Series, sizes: dict, acc) -> pd.DataFrame:
    """One row per member of the population of cohort t (116's population) with
    the properties of the origin employer in September t and of the main
    employer in September t+1."""
    d = st.set_index("person_id")
    s0, s1 = (t, "09"), (t + 1, "09")
    size19 = sizes[(2019, "09")]
    d["base_age"] = d["age"].astype(float)
    for k, v in employer_props(d["employer_id"], sizes[s0], size19, acc, "base_", "").items():
        d[k] = v
    # emp_h1 and epay_h1: 116's own lines, for the gate against lane 47
    tot = F["tot"][s1]
    # ZF: persons in the September cohort: no pay record a year later is zero pay (116's rule, kept for the gate).
    p1 = tot.reindex(d.index).fillna(0)
    d["emp_h1"] = (p1 > 0).astype(float)
    me = F["memp"][s1].reindex(d.index)
    d["epay_h1"] = me.map(epay)
    for k, v in employer_props(me, sizes[s1], size19, acc, "", "_h1").items():
        d[k] = v
    d["has_main_h1"] = me.notna().astype(float)
    d["memp_h1"] = me              # for the employer floor of the tables; never exported
    d["t"] = t
    return d.reset_index()


def is_binary(v: str) -> bool:
    return v in BINARY_VARS


PERSONAL = {"emp_h1", "base_age"}      # the person's own outcome, not an employer's property


def employers_ok(x: pd.DataFrame, v: str) -> bool:
    """A mean of an employer property (size, value added, pay level) is
    published only if at least five distinct employers stand behind it: the
    person floor alone would let a cell of many persons at one employer
    publish that employer's own figure."""
    if v in PERSONAL:
        return True
    col = "employer_id" if v.startswith("base_") else "memp_h1"
    return int(x.loc[x[v].notna(), col].nunique()) >= EMP_FLOOR


def thin_vars(D: pd.DataFrame) -> list:
    """The outcomes with at least one cohort x sex x origin cell that has
    enough persons to be published and fewer than five employers behind it."""
    return sorted(v for v in BOOT_VARS
                  if any(s116.cell_ok(x[v].dropna(), is_binary(v)) and not employers_ok(x, v)
                         for _, x in D.groupby(["t", "female", "grp"])))


def cells_table(band: str, D: pd.DataFrame) -> pd.DataFrame:
    """Window means per sex x origin (116's disclosure rule for persons, and
    the employer floor above; no subset counts)."""
    rows = []
    for v in BOOT_VARS + list(BASE_VARS):
        pre, post = s116.windows(v)
        for w, ts in (("before", pre), ("after", post)):
            for f in (1, 0):
                for g in s116.GROUPS:
                    x = D[(D.female == f) & (D.grp == g)]
                    per = [x.loc[x.t == t, v].dropna() for t in ts]
                    ok = (bool(ts) and all(s116.cell_ok(p, is_binary(v)) for p in per)
                          and all(employers_ok(x[x.t == t], v) for t in ts))
                    rows.append({"band": band, "var": v, "window": w, "cohorts": " ".join(map(str, ts)),
                                 "sex": s116.SEX[f], "group": s116.GRP[g],
                                 "mean": float(np.mean([p.mean() for p in per])) if ok else np.nan})
    return pd.DataFrame(rows)


def cohort_table(band: str, D: pd.DataFrame) -> pd.DataFrame:
    """Every cohort's own means, and the persons in each population cell (the
    whole populations lane 47 already exported)."""
    rows = []
    for t in s116.COHORTS:
        for f in (1, 0):
            for g in s116.GROUPS:
                x = D[(D.t == t) & (D.female == f) & (D.grp == g)]
                n = len(x)
                rows.append({"band": band, "t": t, "sex": s116.SEX[f], "group": s116.GRP[g],
                             "var": "n_persons", "mean": float(n) if (n == 0 or n >= 5) else np.nan})
                for v in BOOT_VARS + list(BASE_VARS):
                    y = x[v].dropna()
                    rows.append({"band": band, "t": t, "sex": s116.SEX[f], "group": s116.GRP[g], "var": v,
                                 "mean": float(y.mean()) if (s116.cell_ok(y, is_binary(v))
                                                             and employers_ok(x, v)) else np.nan})
    return pd.DataFrame(rows)


# ----------------------------------------------------------------------
# one band
# ----------------------------------------------------------------------

class GateFailed(RuntimeError):
    pass


def lane47_values():
    """{(band, variable, contrast): value} from lane 47's export, or None if the
    file is not there. Replaceable in the dry run."""
    if not LANE47_DID.exists():
        return None
    d = pd.read_csv(LANE47_DID)
    d = d[d["var"].isin(GATE_VARS) & d["contrast"].isin(PRIMARY_CONTRASTS)]
    return {(r["band"], r["var"], r["contrast"]): float(r["value"]) for _, r in d.iterrows()}


def run_band(band, lo, hi, plo, phi, tag, P, F, epay, sizes, acc, top, conn_box) -> dict:
    """Everything for one age band; returns its tables or raises. The gates of
    the band are checked before any table is returned."""
    s116.set_pull_band(plo, phi, tag)
    D, g1, bad = [], [], []
    for t in s116.COHORTS:
        s0 = s115.pulled("sept", t, s115.q_sept, s115.S_COLS, conn_box)
        m0 = s115.main_jobs(s0, t)
        st = m0[m0["age"].between(lo, hi)][["person_id", "employer_id", "female", "age"]].copy()
        st["grp"] = st["employer_id"].map(top).fillna(s116.OUTSIDE).astype(int)
        if band in s116.GATE1_BANDS:
            for f in (1, 0):
                for g in (1, 0):
                    got = int(((st.female == f) & (st.grp == g)).sum())
                    exp = s116.EXPECT_STOCK.get((band, t, s116.SEX[f], s116.GRP[g]))
                    if got != exp:
                        bad.append(f"gate 1 {band} {t} {s116.SEX[f]} {s116.GRP[g]}: {fn(got)} vs lane 46 {exp}")
                    g1.append(got == exp)
        d = outcomes(t, st, F, epay, sizes, acc)
        # memp_h1 is an identifier: as float32 two large ids could become one.
        num = [c for c in d.columns if c not in ("person_id", "employer_id", "memp_h1", "female", "grp", "t")]
        d[num] = d[num].astype(np.float32)
        D.append(d)
        del s0, m0, st
        gc.collect()
    D = pd.concat(D, ignore_index=True)
    lines = [f"gate 1 {band}: " + (f"{sum(g1)} of {len(g1)} stock cells equal lane 46's" if g1
                                   else "not a gated band (21-24 is not one of lane 46's stocks)")]

    # gate 3a: the size of the main employer a year later is known
    has = D["has_main_h1"] == 1
    cover = float(D.loc[has, "lsize_h1"].notna().mean()) if has.any() else float("nan")
    lines.append(f"gate 3 {band}: size known for {100 * cover:.2f} per cent of persons with a main employer "
                 f"in September t+1 (floor {100 * MIN_SIZE_COVER:.0f}): "
                 f"{'pass' if cover >= MIN_SIZE_COVER else 'MISS'}")
    if not cover >= MIN_SIZE_COVER:
        bad.append(lines[-1])
    for v, lab in (("lsize19_h1", "a September-2019 size"), ("hasacc_h1", "accounts")):
        for f in (1, 0):
            x = D.loc[has & (D.female == f), v]
            sh = float(x.notna().mean()) if v == "lsize19_h1" else float(x.mean())
            NOTES.append(f"{band}, {s116.SEX[f]}: {100 * sh:.1f} per cent of those with a main employer in "
                         f"September t+1 are at an employer with {lab}")

    M = s116.employer_matrix(D)
    cols = list(M.columns)
    grp_e = M.index.map(top).to_series().fillna(s116.OUTSIDE).astype(int).to_numpy()
    X = M.to_numpy()
    sums = [X[grp_e == g].sum(axis=0) for g in s116.GROUPS]
    point = s116.contrasts(*sums, cols)

    # gate 2: lane 47's contrasts on the two variables both scripts compute
    want47 = lane47_values()
    if want47 is None:
        lines.append(f"gate 2 {band}: NOT RUN ({LANE47_DID.parent.name}/{LANE47_DID.name} is not on the "
                     "share); the frame is 116's code and gate 1 passed, but lane 47's numbers were not reproduced")
    else:
        worst = 0.0
        for v, k in GATE_KEYS:
            want = want47.get((band, v, k), float("nan"))
            got = float(point[(v, k)])
            dev = abs(got - want) if (np.isfinite(got) and np.isfinite(want)) else float("inf")
            worst = max(worst, dev)
            if not dev <= GATE_TOL:
                bad.append(f"gate 2 {band} {v} {k}: this run {got:+.8f}, lane 47 {want:+.8f}")
        lines.append(f"gate 2 {band}: four contrasts against lane 47, largest deviation {worst:.2e} "
                     f"(tolerance {GATE_TOL:.0e}): {'pass' if worst <= GATE_TOL else 'MISS'}")
    SUMMARY.setdefault("gates", []).extend(lines)
    if bad:
        raise GateFailed("; ".join(bad))

    sd_e, fin_e = s116.bootstrap(X, grp_e, M.index.to_numpy(), cols, f"employer ({band})")
    ind = np.asarray(s115.industry_groups(M.index))
    Xi = pd.DataFrame(X).groupby([ind, grp_e]).sum()
    sd_i, fin_i = s116.bootstrap(Xi.to_numpy(np.float32), Xi.index.get_level_values(1).to_numpy(),
                                 Xi.index.get_level_values(0).to_numpy(), cols, f"industry ({band})")
    did = pd.DataFrame([{"band": band, "var": v, "contrast": k, "value": float(point[(v, k)]),
                         "se_employer": sd_e[(v, k)], "se_industry": sd_i[(v, k)],
                         "finite_emp": fin_e[(v, k)], "finite_ind": fin_i[(v, k)]}
                        for v in BOOT_VARS for k in s116.CONTRASTS])
    # The employer floor reaches the contrasts too: a window mean blanked
    # for resting on fewer than five employers could otherwise be had from
    # the other window and the published contrast. A variable with such a
    # cell in this band has all its contrasts blanked (with their SEs, in
    # write_exports).
    thin = thin_vars(D)
    if thin:
        did.loc[did["var"].isin(thin), "value"] = np.nan
        NOTES.append(f"{band}: contrasts of {', '.join(thin)} blanked: a cell rests on fewer than "
                     f"{EMP_FLOOR} employers")
    out = {"did": did, "cells": cells_table(band, D), "cohorts": cohort_table(band, D)}
    del D, M, X, Xi
    gc.collect()
    return out


# ----------------------------------------------------------------------
# exports and summary
# ----------------------------------------------------------------------

def write_exports(parts: dict) -> None:
    """Rewritten after every band: what is finished is on disk."""
    if not parts.get("did"):
        return
    did = s116.holm(pd.concat(parts["did"], ignore_index=True))
    blank = did["value"].isna()
    did.loc[blank, ["se_employer", "se_industry", "se_max", "p", "ci_lo", "ci_hi",
                    "finite_emp", "finite_ind"]] = np.nan
    did.assign(run_id=RUN_ID).to_csv(OUT / "dest_did.csv", index=False)
    SUMMARY["did"] = did
    for name, fname in (("cells", "dest_cells.csv"), ("cohorts", "dest_cohorts.csv")):
        pd.concat(parts[name], ignore_index=True).assign(run_id=RUN_ID).to_csv(OUT / fname, index=False)
    SUMMARY["cells"] = pd.concat(parts["cells"], ignore_index=True)


UNIT = {"lsize_h1": "log points x 100", "lsize19_h1": "log points x 100", "lvapw_h1": "log points x 100",
        "epay_h1": "log points x 100", "big_h1": "percentage points", "hasacc_h1": "percentage points",
        "vahigh_h1": "percentage points", "emp_h1": "percentage points"}


LANE47_SUMMARY = HERE / "output_116" / "116_summary.txt"


def key_note(n_now: int) -> str:
    """If the industry key was rebuilt by the preflight, no gate tests its
    content. The one comparison at hand: the number of employers lane 47
    printed for September's key against the number in the key read now."""
    try:
        m = re.search(r"I_industry_key\.parquet: ([\d,]+) employers",
                      LANE47_SUMMARY.read_text(encoding="utf-8", errors="replace"))
    except OSError:
        m = None
    if m is None:
        return ("the industry key was REBUILT by the preflight and lane 47's summary is not on the "
                "share to compare with: the industry-clustered standard errors rest on a key "
                "nobody has compared with September's")
    n47 = int(m.group(1).replace(",", ""))
    same = "the same number" if n47 == n_now else "DIFFERENT"
    return (f"the industry key was REBUILT by the preflight: {n_now:,} employers now, {n47:,} in "
            f"lane 47's summary ({same}). It enters only the industry-clustered standard error")


def route_note() -> None:
    """112 notes 'driver string' whenever the shared connect() returns. With
    128's fallback inside that call the route may have been the DSN; the
    note then names the route that was in fact used."""
    if pre128.LAST_ROUTE.startswith("DSN"):
        NOTES[:] = [n.replace("SQL connection: driver string", f"SQL connection: {pre128.LAST_ROUTE}")
                    for n in NOTES]


def write_summary() -> None:
    route_note()
    L = ["127: SIZE AND VALUE ADDED PER EMPLOYEE OF THE EMPLOYER A YEAR LATER (lane 62)",
         "=" * 78, "", f"Run id: {RUN_ID}", f"Parts finished: {' '.join(DONE) or 'none yet'}",
         f"Minutes so far: {(time.time() - T0) / 60:.1f}", ""]
    L += READ_RULES + [""]
    if "gates" in SUMMARY:
        L += ["GATES:"] + [f"  {x}" for x in SUMMARY["gates"]] + [""]
    if "employers" in SUMMARY:
        e = SUMMARY["employers"]
        L += ["THE EMPLOYERS OF SEPTEMBER 2019, weighted by counted persons aged 22-69:",
              f"  {'group':<8} {'employers':>10} {'mean log size':>14} {f'at {BIG}+':>8} {'accounts':>9} "
              f"{'mean log VA/emp':>16} {'VA high':>8}"]
        for _, r in e.iterrows():
            num = lambda v, p=3: f"{v:.{p}f}" if v == v else "."        # noqa: E731
            L.append(f"  {r['group']:<8} {num(r['n_employers'], 0):>10} {num(r['mean_log_size_weighted']):>14} "
                     f"{num(r[f'share_persons_at_{BIG}plus']):>8} {num(r['share_persons_with_accounts']):>9} "
                     f"{num(r['mean_log_vapw_weighted']):>16} {num(r['share_persons_vahigh']):>8}")
        L += [""]
    if "did" in SUMMARY:
        d = SUMMARY["did"]
        p = d[d["primary"] == True]  # noqa: E712
        L += ["PRIMARY FAMILY: women minus men, after minus before (log points x 100); 95 per cent",
              "interval and p from the larger SE; Holm at 5 per cent over the family.",
              f"  {'band':<6} {'variable':<10} {'contrast':<18} {'value':>8} {'95% interval':>18} {'p':>7}  Holm"]
        for _, r in p.iterrows():
            if np.isfinite(r["value"]) and np.isfinite(r["se_max"]):
                L.append(f"  {r['band']:<6} {r['var']:<10} {r['contrast']:<18} {100 * r['value']:>+8.2f} "
                         f"[{100 * r['ci_lo']:>+7.2f},{100 * r['ci_hi']:>+7.2f}] {r['p']:>7.3f}  "
                         f"{'REJECTS' if r['holm_reject'] == True else ''}")  # noqa: E712
            else:
                L.append(f"  {r['band']:<6} {r['var']:<10} {r['contrast']:<18} {'missing':>8}")
        L += [""]
        for band in d["band"].unique():
            g = d[(d.band == band) & d["contrast"].isin(["women-men top", "women-men rest", "women-men outside",
                                                           "origin triple"])]
            L += [f"AGES {band}: women minus men, after minus before, every variable "
                  "('differs' = |t| >= 1.96 under both SEs)",
                  f"  {'variable':<11} {'contrast':<18} {'value':>8} {'SE emp':>7} {'[SE ind]':>9}  unit"]
            for _, r in g.iterrows():
                fm = lambda v, w: f"{100 * v:>+{w}.2f}" if np.isfinite(v) else " " * (w - 1) + "."   # noqa: E731
                dif = ""
                if np.isfinite(r["value"]) and r["se_employer"] > 0 and r["se_industry"] > 0:
                    dif = "  differs" if (abs(r["value"] / r["se_employer"]) >= 1.96
                                          and abs(r["value"] / r["se_industry"]) >= 1.96) else ""
                L.append(f"  {r['var']:<11} {r['contrast']:<18} {fm(r['value'], 8)} "
                         f"{fm(r['se_employer'], 7).replace('+', ' ')} [{fm(r['se_industry'], 7).replace('+', ' ')}]  "
                         f"{UNIT[r['var']]}{dif}")
            L += [""]
    if "cells" in SUMMARY:
        c = SUMMARY["cells"]
        L += ["LEVELS, ages 22-25, before | after (mean over the window's cohorts):"]
        for v in ("lsize_h1", "big_h1", "hasacc_h1", "lvapw_h1", "vahigh_h1"):
            for g in ("top", "rest", "outside"):
                cellv = {}
                for sx in ("women", "men"):
                    for w in ("before", "after"):
                        x = c[(c.band == "22-25") & (c["var"] == v) & (c.sex == sx) & (c.group == g) & (c.window == w)]
                        cellv[(sx, w)] = float(x["mean"].iloc[0]) if len(x) else np.nan
                f3 = lambda v_: f"{v_:.3f}" if v_ == v_ else "."      # noqa: E731
                L.append(f"  {v:<10} {g:<8} women {f3(cellv[('women', 'before')])} | {f3(cellv[('women', 'after')])}"
                         f"   men {f3(cellv[('men', 'before')])} | {f3(cellv[('men', 'after')])}")
        L += [""]
    L += ["HOW TO READ IT",
          "  Every outcome is a property of the employer a person works for in September t+1, and is",
          "  defined only for those with a main employer then (read emp_h1 beside it). lvapw and vahigh",
          "  cover only employers with 2019 accounts in Serrano (limited companies; no public sector):",
          "  hasacc_h1 says how many that is, by sex. The populations are lane 47's broad ones: a",
          "  description of where the two sexes work, not the effect of anything.", ""]
    if NOTES:
        L += ["NOTES:"] + [f"  {s115.small(n)}" for n in NOTES] + [""]
    fails = list(FAILURES)
    if "finished" not in SUMMARY:
        fails.append("run not finished (if the job has stopped, it was killed)")
    L += ["FAILED: " + ("; ".join(fails) if fails else "none")]
    (OUT / "127_summary.txt").write_text("\n".join(L) + "\n", encoding="utf-8")


# ----------------------------------------------------------------------
# main
# ----------------------------------------------------------------------

def main() -> int:
    global T0
    T0 = time.time()
    for x in (FAILURES, DONE, NOTES):
        x.clear()
    SUMMARY.clear()
    s116.FAILURES.clear()
    configure()
    mc.Tee(OUT / "127_log.txt")
    print("=" * 70)
    print(f"127: SIZE AND PRODUCTIVITY OF THE EMPLOYER A YEAR LATER -> {OUT.name} (run {RUN_ID})")
    print("=" * 70)
    print("\n".join(READ_RULES))
    for fname in ("dest_did.csv", "dest_cells.csv", "dest_cohorts.csv", "employers_2019.csv"):
        (OUT / fname).unlink(missing_ok=True)             # no stale file beside a new summary
    write_summary()
    rc, conn_box, parts = 0, [], {}
    try:
        # Before anything else: the scripts, the input file and the cache files
        # of earlier trips. A missing cache file is pulled again by the query
        # that made it; a missing script stops the lane here with the list.
        for line in pre128.ensure("62"):
            NOTES.append(f"preflight: {line}")
            print(f"  preflight: {line}")
        write_summary()
        s116.preflight_key()
        FAILURES.extend(s116.FAILURES)
        s116.FAILURES.clear()
        SUMMARY["gates"] = list(s116.SUMMARY.get("gate0", []))
        if pre128.was_rebuilt(pre128.INDUSTRY_KEY):
            n_key = len(mc.read_cache(CACHE / pre128.INDUSTRY_KEY, require=["employer_id"]))
            NOTES.append(key_note(n_key))
        DONE.append("gate0")
        fq_head, _, _ = s112.employers_and_groups()
        top = (fq_head == 4).astype(int)
        DONE.append("employers")
        P = {s: s116.pulled("pay2", s, s116.q_pay, s116.P_COLS, (), conn_box) for s in s116.PAY_DATES}
        E = s116.pulled("epay", 2019, s116.q_epay, s116.E_COLS, (), conn_box, floats=("mean_lp",))
        sizes = load_sizes(conn_box)
        DONE.append("pulls")
        write_summary()
        acc = load_accounts(conn_box, sizes[(2019, "09")])
        DONE.append("accounts" if acc is not None else "accounts_FAILED")
        if acc is not None:
            share = float(fq_head.index.isin(acc.index).mean())
            line = (f"gate 3: {100 * share:.1f} per cent of the paper's {len(fq_head):,} employers have "
                    f"{ACC_YEAR} accounts (floor {100 * MIN_ACC_MATCH:.0f}): "
                    f"{'pass' if share >= MIN_ACC_MATCH else 'MISS'}")
            SUMMARY["gates"].append(line)
            if share < MIN_ACC_MATCH:
                FAILURES.append(line + " -- a key problem, not a thin sample; productivity rows withheld")
                acc = None
        try:
            et = employer_table(sizes, acc, fq_head)
            et.to_csv(OUT / "employers_2019.csv", index=False)
            SUMMARY["employers"] = et
        except BaseException as ex:
            traceback.print_exc()
            FAILURES.append(f"employer table: {type(ex).__name__}: {str(ex)[:160]}")
        write_summary()
        F = s116.month_frames(P, top)
        epay = s116.employer_pay(E)
        del E
        gc.collect()
        for band, lo, hi, plo, phi, tag in s116.BANDS:
            try:
                res = run_band(band, lo, hi, plo, phi, tag, P, F, epay, sizes, acc, top, conn_box)
                for k, v in res.items():
                    parts.setdefault(k, []).append(v)
                DONE.append(f"band_{band}")
            except GateFailed as ex:
                FAILURES.append(f"band {band}: A GATE FAILED, no result for this band. {ex}")
                rc = 2
            except BaseException as ex:
                print(f"  band {band} FAILED: {type(ex).__name__}: {ex}")
                traceback.print_exc()
                FAILURES.append(f"band {band}: {type(ex).__name__}: {s115.small(str(ex)[:200])}")
                rc = rc or 1
            try:
                write_exports(parts)
            except BaseException as ex:
                traceback.print_exc()
                FAILURES.append(f"export after band {band}: {type(ex).__name__}: {str(ex)[:160]}")
            write_summary()
        SUMMARY["finished"] = True
    except pre128.PreflightFailed as ex:
        print(f"PREFLIGHT: {ex}")
        FAILURES.append(f"PREFLIGHT: {ex}")          # in full: it lists what to upload
        rc = 2
    except BaseException as ex:
        print(f"FAILED: {type(ex).__name__}: {ex}")
        traceback.print_exc()
        FAILURES.append(f"{type(ex).__name__}: {s115.small(str(ex)[:200])}")
        rc = rc or 1
    for c in conn_box:
        try:
            c.close()
        except Exception:
            pass
    if FAILURES and rc == 0:
        rc = 1
    write_summary()
    print("\n" + (OUT / "127_summary.txt").read_text(encoding="utf-8"))
    mc.runlog("127_destination_employers", rc, (time.time() - T0) / 60)
    print(f"127 finished in {(time.time() - T0) / 60:.1f} min, rc={rc}")
    return rc


if __name__ == "__main__":
    sys.exit(main())
