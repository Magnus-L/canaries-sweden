#!/usr/bin/env python3
"""
122_levels_2019_entry.py -- lane 57:   do the head counts indexed on 2019
                            count the entry of new employers as growth?

======================================================================
  RUNS IN MONA. Submit THIS FILE to BatchClient (no lane runner).
  NO SQL is expected: every input is a cache from September, the ones
  lane 41a read (L_counts_2019-2025, L_counts_sex_2019-2025, 82's
  cascade and baseline). No fit, no R. Minutes, not hours.
  Output folder: output_122, created beside this file.
======================================================================

THE QUESTION (zero-fill screen of 11 December 2026, finding 1)
Figure 1 and the appendix levels table show head counts on the 104,217
employers of Table 1, HELD FIXED, and read them against 2019. Those
employers are the ones with incumbents in November 2019, so some of them
were founded DURING 2019. In a sum, an employer that does not exist yet
contributes nothing: the 2019 base is then too small, and "against 2019"
counts the employer's arrival as growth. The estimates of Table 1 and
Figure 2 are not touched: their employer-by-month effects absorb every
employer-month without employment. This script measures how much the descriptive numbers move.

WHAT EACH ROW IS. One employer, one month, one age band (and sex), as
the caches hold them: a row exists only where the employer declared at
least one worker of that band in that month. Nothing is filled. The
population at risk of a head count is "the employer files declarations
in that month".

THE TWO SETS
  all         the employers of Table 1 (lane 41a's set, rebuilt the same way);
  present     those of them with at least one declared worker aged 22 to
              69 (the ages the caches hold) in JANUARY 2019: employers
              that were already there when the series begins. Export
              suffix _jan19. (Not the paper's "incumbents", which are
              workers.)
  entrants    the rest: first seen later in 2019.
The split uses presence in the first month of the data, before anything
the paper studies. A seasonal employer with nobody on the payroll in
January 2019 is counted as an entrant, so the set of employers present
is, if anything, too narrow. The script reports the month in which entrants
first appear: a spike in February would point to late filing in the
first month of the register, an even spread to genuine entry.

WHAT IS COMPUTED (no fit)
  quarterly person-months 2019Q1 to 2025Q2 and mean monthly head counts
  in the paper's periods plus 2019 and 2020, for both sets, by age band
  (22-25, 26-30, 31-49, 50-69, 31-69), exposure group (each quartile, top
  quartile, the rest) and, at 22-25 and 26-30, sex. The summary prints
  the appendix table's three panels and the Figure 1 index for both sets.

GATES (printed with their arithmetic; a miss gives exit code 2, and the
tables are still written, each row carrying the verdict in a column)
  A  the "all" set holds 104,217 employers (Table 1);
  B  the "all" cells equal lane 41a's export, output_110a\\levels_periods.csv
     and levels_quarterly.csv: every cell of this run found there and
     equal (skipped, and said so, if those files are no longer on the
     share; the files' dates are printed);
  C  the "all" set reproduces six published entries of the appendix
     levels table to one decimal.

READ RULE, FIXED BEFORE THE RUN. Both sets are reported side by side and
the script gives no verdict. The numbers of the main text that compare
periods from 2021 on are reported for both sets as well, as a check: all
employers exist by then, so the two sets differ there only in which
employers they hold.

DISCLOSURE. Nothing holds an employer identifier. Every cell resting on
1 to 4 employers is suppressed with its employer count. The _jan19 and
"all" values together give the entrants' by subtraction, so a _jan19
cell is ALSO suppressed when the entrant cell behind it rests on 1 to 4
employers, and then every cell that could rebuild it by adding up (the
other sexes, the bands that sum to 31-69, the quartiles that sum to the
rest, the quarters that sum to a period or to two adjoining periods) is
suppressed too. The "all" values are the ones already exported on
4 December.

SQL. None is expected. One exception, inherited from 110: if the caches
L_counts_sex_2019 or _2020 have been retired, 110's loader pulls them
again and caches them, as lane 41a would; the summary then says so.

LATE-FAILURE RULE. Each step runs in its own guard, every file is
written when its rows exist, and the summary is rewritten after every
step.

EXPORT (output_122): 122_summary.txt, levels_2019entry_periods.csv,
levels_2019entry_quarterly.csv, entrants_first_month.csv.
(122_log.txt and 110_cache_inventory.txt second tier.)

    python 122_levels_2019_entry.py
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
OUT = HERE / os.environ.get("CANARIES_122_OUT", "output_122")
OUT.mkdir(exist_ok=True)
# 110 is imported for its loaders and its definition of the headline set. It
# reads these when it is imported, so they are set first: it must write its
# cache inventory here and never into lane 41a's folders.
os.environ["CANARIES_110_OUT"] = str(OUT)
os.environ["CANARIES_110_PARTS"] = "L"
os.environ.setdefault("CANARIES_RWORK_TAG", "_57")
import mona_common as mc  # noqa: E402

FLOOR = 5
BASE_MONTH = "2019-01"
N_TABLE1 = 104_217                       # employers of Table 1 (published)
LANE41A = HERE / "output_110a"           # the December export, for gate B
# Appendix levels table as it stands in the online appendix (published):
# (later period, earlier period, band, group) -> per cent change.
PUBLISHED = {("interim", "2019", "31-69", "top"): 14.0,
             ("interim", "2019", "31-69", "rest"): 3.0,
             ("interim", "2019", "22-25", "top"): 2.1,
             ("interim", "2019", "22-25", "rest"): -3.7,
             ("later", "reference", "31-69", "top"): 7.7,
             ("later", "reference", "31-69", "rest"): 1.8}
PUB_TOL = 0.0501
YOUNG = ["22-25", "26-30"]               # the bands reported by sex
BANDS = ["22-25", "26-30", "31-49", "50-69", "31-69"]
GROUPS = ["Q1", "Q2", "Q3", "Q4", "top", "rest"]
PANELS = [("A. Later period against interim period", "later", "interim"),
          ("B. Later period against the months before the rate rise", "later", "reference"),
          ("C. Interim period against 2019", "interim", "2019")]
FIG1 = [("22-25", "all"), ("31-69", "all"), ("22-25", "women"), ("22-25", "men")]
KEYS = ["time", "band", "group", "gender"]

NOTES: list = []
FAILURES: list = []
GATES: list = []
SUMMARY: dict = {}
T0 = time.time()

READ_RULES = [
    "READ RULE, FIXED BEFORE THE RUN:",
    "  Both sets (all employers of Table 1; those with a declared worker aged 22 to",
    "  69 in January 2019) are reported side by side. No verdict. A missing cell",
    "  is a suppressed cell,",
    "  never a zero.",
    f"  Gates: A {N_TABLE1:,} employers; B lane 41a's export cell by cell; C six",
    "  published entries of the appendix levels table to one decimal.",
]


def _mod(fname: str, name: str):
    import importlib.util
    spec = importlib.util.spec_from_file_location(name, HERE / fname)
    m = importlib.util.module_from_spec(spec)
    sys.modules[name] = m
    spec.loader.exec_module(m)
    return m


# ----------------------------------------------------------------------
# the two sets
# ----------------------------------------------------------------------

def present_in_base(counts: pd.DataFrame, employers: set) -> set:
    """Employers of the headline set with at least one declared worker, in
    any age band the cache holds, in January 2019."""
    jan = counts[(counts["year_month"].astype(str) == BASE_MONTH) & (counts["n_emp"] > 0)]
    return set(jan["employer_id"].unique()) & employers


def hide_small(col: pd.Series) -> pd.Series:
    """Blank the counts of 1 to 4 in a column whose TOTAL is printed
    elsewhere. The total minus the shown counts gives the sum of the
    blanked ones, so the smallest shown count is blanked as well until that
    sum is at least the floor (or nothing is left to show)."""
    total = float(col.sum(skipna=True))
    col = col.where(~((col > 0) & (col < FLOOR))).astype(float)
    while col.notna().any() and 0 < total - float(col.sum(skipna=True)) < FLOOR:
        col.loc[col.idxmin()] = np.nan
    return col


def first_month(counts: pd.DataFrame, entrants: set, fq: pd.Series) -> pd.DataFrame:
    """In which month of 2019 do the entrants first appear? Employer counts,
    top quartile and the rest, floored. One row per month; an employer of
    the headline set that never appears in 2019 is counted as 'not in 2019'
    (none is expected: the score needs incumbents in November 2019)."""
    c = counts[counts["employer_id"].isin(entrants) & (counts["n_emp"] > 0)]
    c = pd.DataFrame({"employer_id": c["employer_id"].to_numpy(),
                      "ym": c["year_month"].astype(str).to_numpy()})
    first = c[c["ym"].str.slice(0, 4) == "2019"].groupby("employer_id")["ym"].min()
    f = pd.DataFrame({"employer_id": sorted(entrants)})
    f["first_month"] = f["employer_id"].map(first)
    f["first_month"] = f["first_month"].where(f["first_month"].notna(), "not in 2019")
    f["group"] = np.where(f["employer_id"].map(fq) == 4, "top", "rest")
    t = (f.groupby(["first_month", "group"])["employer_id"].nunique()
         .unstack("group").reindex(columns=["top", "rest"]))
    # a month in which no entrant of a group first appears is left missing
    for g_ in ("top", "rest"):
        t[g_] = hide_small(t[g_])
    t = t.reset_index().rename(columns={"top": "n_employers_top", "rest": "n_employers_rest"})
    t.to_csv(OUT / "entrants_first_month.csv", index=False)
    return t


# ----------------------------------------------------------------------
# the cells, one pass, both sets
# ----------------------------------------------------------------------

def cells(s110, counts: pd.DataFrame, sexc, fq: pd.Series, employers: set,
          inc: set) -> tuple:
    """
    Person-months and employer counts per cell, split by whether the
    employer was present in January 2019. As 110's `levels` (same filters, same band
    map, same quarter and period labels), with one more key. ECONOMIC
    POINT: the cells add over employers, so 'all' is the sum of the two
    sets and the entrants' cell is the difference. Returns the unsuppressed
    (quarterly, periods) frames and the number of months in each period;
    they are never written as they are.
    """
    qparts, eparts = [], []
    months = {name: set() for name, _, _ in s110.PERIODS}
    for src, sexed in ((counts, False), (sexc, True)):
        if src is None:
            continue
        yr = src["year_month"].astype(str).str.slice(0, 4)
        for y in sorted(yr.unique()):
            d = src[(yr == y) & src["employer_id"].isin(employers)
                    & src["age_group"].astype(str).isin(s110.LEVEL_BANDS)]
            if d.empty:
                continue
            d = pd.DataFrame({
                "employer_id": d["employer_id"].to_numpy(),
                "ym": d["year_month"].astype(str).to_numpy(),
                "band": d["age_group"].astype(str).map(s110.LEVEL_BANDS).to_numpy(),
                "gender": (d["gender"].astype(str).str.strip()
                           .map({"1": "men", "2": "women"}).to_numpy()
                           if sexed else "all"),
                "n_emp": d["n_emp"].to_numpy()})
            d["fq"] = d["employer_id"].map(fq)
            d = d[d["fq"].notna() & d["gender"].notna()]
            if sexed:                        # by sex at the young bands only
                d = d[d["band"].isin(YOUNG)]
            d["inc"] = np.where(d["employer_id"].isin(inc), "inc", "ent")
            d["quarter"] = s110.quarter_label(d["ym"])
            d["period"] = ""
            for name, lo, hi in s110.PERIODS:
                m = (d["ym"] >= lo) & (d["ym"] <= hi)
                d.loc[m, "period"] = name
                if not sexed:
                    months[name] |= set(d.loc[m, "ym"].unique())
            for frame in (d, d[d["band"].isin(["31-49", "50-69"])].assign(band="31-69")):
                if frame.empty:
                    continue
                qparts.append(
                    frame.groupby(["quarter", "band", "gender", "fq", "inc"], observed=True)
                    .agg(n_emp=("n_emp", "sum"), n_employers=("employer_id", "nunique"))
                    .reset_index())
                w = frame[frame["period"] != ""]
                eparts.append(
                    w.groupby(["employer_id", "period", "band", "gender", "fq", "inc"],
                              observed=True)["n_emp"].sum().reset_index())
            del d
            gc.collect()
    if not qparts:
        raise RuntimeError("no counts on the headline panel's employers")
    q = pd.concat(qparts, ignore_index=True).rename(columns={"quarter": "time"})
    e = (pd.concat(eparts, ignore_index=True)
         .groupby(["employer_id", "period", "band", "gender", "fq", "inc"], observed=True)
         ["n_emp"].sum().reset_index())
    p = (e.groupby(["period", "band", "gender", "fq", "inc"], observed=True)
         .agg(n_emp=("n_emp", "sum"), n_employers=("employer_id", "nunique"))
         .reset_index().rename(columns={"period": "time"}))
    del e
    gc.collect()
    return q, p, {k: len(v) for k, v in months.items()}


def to_groups(c: pd.DataFrame) -> pd.DataFrame:
    """From cells by quartile and set to one row per (time, band, group,
    sex) with the 'all', January-2019 and entrant values side by side. An
    employer has one quartile and is in one set, so both counts add."""
    c = c.copy()
    c["group"] = "Q" + c["fq"].astype(int).astype(str)
    c = pd.concat([c, c.assign(group=np.where(c["fq"] == 4, "top", "rest"))],
                  ignore_index=True)
    g = c.groupby(KEYS + ["inc"], observed=True)[["n_emp", "n_employers"]].sum()
    # ZF: sums over the employers present in a cell, not a panel fill. A cell
    # with no January-2019 (or no entrant) employer holds zero person-months and
    # zero employers of that set, which is what the sum over an empty set is.
    w = g.unstack("inc", fill_value=0)
    out = pd.DataFrame(index=w.index)
    for col in ("n_emp", "n_employers"):
        a = w[col]
        # ZF: as above: a set with no employer in any cell contributes zero
        out[f"{col}_jan19"] = a["inc"] if "inc" in a.columns else 0
        out[f"{col}_entrants"] = a["ent"] if "ent" in a.columns else 0
        out[f"{col}_all"] = out[f"{col}_jan19"] + out[f"{col}_entrants"]
    return out.reset_index()


# ----------------------------------------------------------------------
# disclosure
# ----------------------------------------------------------------------

def families(t: pd.DataFrame, aligned: dict) -> list:
    """Sets of row positions whose values add up to one another, so that one
    suppressed member could be rebuilt from the rest: the sexes of a cell,
    the bands that sum to 31-69, the quartiles that sum to the rest, the
    top quartile under its two names, and the quarters of a period (or of
    adjoining periods) made of whole quarters. `aligned` maps such periods
    to their quarters."""
    pos = {tuple(r): i for i, r in enumerate(t[KEYS].itertuples(index=False, name=None))}
    fams = []

    def add(keys):
        m = [pos[k] for k in keys if k in pos]
        if len(m) > 1:
            fams.append(m)

    for (time_, band, group, gender) in pos:
        if gender == "all":
            add([(time_, band, group, s) for s in ("all", "men", "women")])
        if band == "31-69":
            add([(time_, b, group, gender) for b in ("31-49", "50-69", "31-69")])
        if group == "rest":
            add([(time_, band, g_, gender) for g_ in ("Q1", "Q2", "Q3", "rest")])
        if group == "top":
            add([(time_, band, g_, gender) for g_ in ("Q4", "top")])
        for names, qs in aligned.items():
            if time_ == names[0]:
                add([(x, band, group, gender) for x in list(names) + qs])
    return fams


def suppress(t: pd.DataFrame, aligned: dict) -> pd.DataFrame:
    """Apply the floor. 'all': as lane 41a did (the count and the value of a
    cell under the floor). January-2019 set: a cell is blanked when its own
    OR the entrant cell rests on 1 to 4 employers, and then, to a fixed
    point, every family that holds a blanked cell is blanked whole."""
    t = t.reset_index(drop=True).copy()
    small_all = (t["n_employers_all"] > 0) & (t["n_employers_all"] < FLOOR)
    hide = (small_all
            | ((t["n_employers_jan19"] > 0) & (t["n_employers_jan19"] < FLOOR))
            | ((t["n_employers_entrants"] > 0) & (t["n_employers_entrants"] < FLOOR))).to_numpy().copy()
    primary = int(hide.sum())
    fams = families(t, aligned)
    changed = True
    while changed:
        changed = False
        for m in fams:
            if hide[m].any() and not hide[m].all():
                hide[m] = True
                changed = True
    for col in ("n_emp_all", "n_employers_all", "n_emp_jan19", "n_employers_jan19",
                "n_emp_entrants", "n_employers_entrants"):
        t[col] = t[col].astype(float)
    t.loc[small_all, ["n_emp_all", "n_employers_all"]] = np.nan
    t.loc[hide, ["n_emp_jan19", "n_employers_jan19", "n_emp_entrants", "n_employers_entrants"]] = np.nan
    if primary:
        NOTES.append(f"{primary} cells under the floor of {FLOOR} employers; "
                     f"{int(hide.sum())} January-2019 cells suppressed with the "
                     f"cells that would rebuild them")
    # the entrants' person-months are never exported: the two published
    # columns give them wherever both are shown, and nowhere else
    return t.drop(columns=["n_emp_entrants"])


def aligned_periods(s110, quarters: list) -> dict:
    """Every shortest run of adjoining periods that is made of whole
    quarters, as (period, ...) -> those quarters. A period that is whole
    quarters on its own is a run of one; the tightening and interim periods
    (April 2022 to December 2023) are whole quarters only together."""
    out, run = {}, []
    for name, lo, hi in s110.PERIODS:
        run.append((name, lo, hi))
        ms = [f"{y}-{m:02d}" for _, a, b_ in run for y in range(int(a[:4]), int(b_[:4]) + 1)
              for m in range(1, 13) if a <= f"{y}-{m:02d}" <= b_]
        lab = s110.quarter_label(pd.Series(ms))
        if len(set(ms)) == len(ms) and bool((lab.value_counts() == 3).all()):
            qs = sorted(set(lab))
            if all(q_ in quarters for q_ in qs):
                out[tuple(n_ for n_, _, _ in run)] = qs
            run = []
    return out


def build_tables(s110, q: pd.DataFrame, p: pd.DataFrame, n_months: dict) -> tuple:
    """Group, suppress jointly (quarters and periods share families) and
    write the two exports."""
    tq, tp = to_groups(q), to_groups(p)
    tq["kind"], tp["kind"] = "quarter", "period"
    both = pd.concat([tq, tp], ignore_index=True)
    aligned = aligned_periods(s110, sorted(tq["time"].unique()))
    both = suppress(both, aligned)
    tq = (both[both["kind"] == "quarter"].drop(columns="kind")
          .rename(columns={"time": "quarter"})
          .sort_values(["gender", "band", "group", "quarter"]).reset_index(drop=True))
    tq.to_csv(OUT / "levels_2019entry_quarterly.csv", index=False)
    tp = both[both["kind"] == "period"].drop(columns="kind").rename(columns={"time": "period"})
    span = {name: (lo, hi) for name, lo, hi in s110.PERIODS}
    order = {name: i for i, (name, _, _) in enumerate(s110.PERIODS)}
    tp["from"] = tp["period"].map(lambda k: span[k][0])
    tp["to"] = tp["period"].map(lambda k: span[k][1])
    tp["n_months"] = tp["period"].map(n_months)
    for s_ in ("all", "jan19"):
        tp[f"mean_monthly_{s_}"] = tp[f"n_emp_{s_}"] / tp["n_months"].clip(lower=1)
    tp = (tp.assign(_o=tp["period"].map(order))
          .sort_values(["gender", "band", "group", "_o"]).drop(columns="_o"))
    tp = tp[["period", "from", "to", "n_months", "band", "group", "gender",
             "n_emp_all", "mean_monthly_all", "n_employers_all",
             "n_emp_jan19", "mean_monthly_jan19", "n_employers_jan19",
             "n_employers_entrants"]].reset_index(drop=True)
    tp.to_csv(OUT / "levels_2019entry_periods.csv", index=False)
    print(f"  {len(tq)} quarterly cells and {len(tp)} period cells written; "
          f"whole-quarter periods: {', '.join('+'.join(k) for k in aligned) or 'none'}")
    return tq, tp


# ----------------------------------------------------------------------
# gates
# ----------------------------------------------------------------------

def pct(tp: pd.DataFrame, s_: str, a: str, b_: str, band: str, group: str,
        gender: str = "all") -> float:
    x = tp.set_index(["period", "band", "group", "gender"])[f"mean_monthly_{s_}"]
    try:
        return 100 * (float(x[(a, band, group, gender)]) / float(x[(b_, band, group, gender)]) - 1)
    except (KeyError, ZeroDivisionError, ValueError):
        return float("nan")


def gate_a(n_all: int) -> bool:
    ok = n_all == N_TABLE1
    GATES.append(f"A  employers in the 'all' set: this run {n_all:,}, Table 1 "
                 f"{N_TABLE1:,}: {'PASS' if ok else 'MISS'}")
    return ok


def gate_b(tq: pd.DataFrame, tp: pd.DataFrame) -> bool:
    """Cell by cell against lane 41a's export, where both hold a value."""
    ok = True
    for name, mine, key in (("levels_periods.csv", tp, "period"),
                            ("levels_quarterly.csv", tq, "quarter")):
        f = LANE41A / name
        if not f.exists():
            GATES.append(f"B  {name}: not on the share ({f}); SKIPPED, gate C stands in")
            continue
        old = pd.read_csv(f)
        k = [key, "band", "group", "gender"]
        if old.duplicated(k).any() or mine.duplicated(k).any():
            GATES.append(f"B  {name}: duplicate cells in one of the files: MISS")
            ok = False
            continue
        have = mine[mine["n_emp_all"].notna()]
        m = have.merge(old, on=k, how="inner")
        m = m[m["n_emp"].notna()]
        d_emp = float((m["n_emp_all"] - m["n_emp"]).abs().max()) if len(m) else float("nan")
        d_n = float((m["n_employers_all"] - m["n_employers"]).abs().max()) if len(m) else float("nan")
        good = len(m) == len(have) and len(m) > 0 and d_emp < 0.5 and d_n < 0.5
        ok &= good
        when = time.strftime("%Y-%m-%d %H:%M", time.localtime(f.stat().st_mtime))
        GATES.append(f"B  {name} (file of {when}): {len(m)} of this run's {len(have)} "
                     f"cells found and compared, largest difference "
                     f"{d_emp:.1f} person-months and {d_n:.0f} employers: "
                     f"{'PASS' if good else 'MISS'}")
    return ok


def gate_c(tp: pd.DataFrame) -> bool:
    ok = True
    for (a, b_, band, group), want in PUBLISHED.items():
        got = pct(tp, "all", a, b_, band, group)
        good = got == got and abs(got - want) <= PUB_TOL
        ok &= good
        GATES.append(f"C  {a} against {b_}, {band}, {group}: this run {got:+.2f}, "
                     f"published {want:+.1f}, tolerance {PUB_TOL:.2f}: "
                     f"{'PASS' if good else 'MISS'}")
    return ok


# ----------------------------------------------------------------------
# summary
# ----------------------------------------------------------------------

def panel_lines(tp: pd.DataFrame) -> list:
    L = []
    rows = [(b_, "all") for b_ in BANDS]
    rows[1:1] = [("22-25", "women"), ("22-25", "men")]
    rows[4:4] = [("26-30", "women"), ("26-30", "men")]
    for title, a, b_ in PANELS:
        L += [f"  {title}: per cent change in mean monthly head count,",
              "  all employers / employers present in January 2019",
              "    " + " " * 14 + "".join(f"{g_:>16}" for g_ in ("Q1", "Q2", "Q3", "Q4 = top", "rest"))]
        for band, gender in rows:
            vals = []
            for g_ in ("Q1", "Q2", "Q3", "top", "rest"):
                x, y = pct(tp, "all", a, b_, band, g_, gender), pct(tp, "jan19", a, b_, band, g_, gender)
                vals.append(f"{x:+7.1f} /{y:+6.1f}".replace("nan", "  .").rjust(16))
            L.append(f"    {band + ('' if gender == 'all' else ' ' + gender):<14}" + "".join(vals))
        L.append("")
    return L


def index_lines(tq: pd.DataFrame) -> list:
    """Figure 1: each quarter as an index of the same quarter of 2019."""
    L = ["  FIGURE 1, index (same quarter of 2019 = 100), all / present in January 2019:",
         "    panel            group   2023Q1          2023Q4          2025Q2    largest gap (quarter)"]
    for band, gender in FIG1:
        for g_ in ("top", "rest"):
            d = tq[(tq["band"] == band) & (tq["gender"] == gender) & (tq["group"] == g_)].copy()
            d["qtr"] = d["quarter"].str.slice(4)
            base = d[d["quarter"].str.slice(0, 4) == "2019"].set_index("qtr")
            idx = {}
            for s_ in ("all", "jan19"):
                idx[s_] = 100 * d.set_index("quarter")[f"n_emp_{s_}"] / d["qtr"].map(base[f"n_emp_{s_}"]).to_numpy()
            gap = (idx["all"] - idx["jan19"]).dropna()
            cells_ = []
            for qq in ("2023Q1", "2023Q4", "2025Q2"):
                a_, i_ = idx["all"].get(qq, np.nan), idx["jan19"].get(qq, np.nan)
                cells_.append(f"{a_:6.1f} /{i_:6.1f}".replace("nan", "  ."))
            big = f"{gap.abs().max():.1f} ({gap.abs().idxmax()})" if len(gap) else "."
            L.append(f"    {band + ('' if gender == 'all' else ' ' + gender):<16} {g_:<5} "
                     + "   ".join(cells_) + f"   {big}")
    return L + [""]


def write_summary(finished: bool = False) -> None:
    L = ["122: HEAD COUNTS ON THE EMPLOYERS OF TABLE 1, WITH AND WITHOUT THE",
         "     EMPLOYERS THAT ENTER DURING 2019 (lane 57)", "=" * 66, ""]
    if "sets" in SUMMARY:
        s_ = SUMMARY["sets"]
        L += [f"SETS. all {s_['all']:,} employers; present in {BASE_MONTH} (a declared "
              f"worker aged 22 to 69) {s_['inc']:,}; entrants {s_['ent']:,} "
              f"({100 * s_['ent'] / max(s_['all'], 1):.1f} per cent)",
              f"  top quartile: {s_['inc_top']:,} present, {s_['ent_top']:,} entrants; "
              f"rest: {s_['inc_rest']:,} and {s_['ent_rest']:,}", ""]
    if "first" in SUMMARY:
        L += ["ENTRANTS BY THE MONTH THEY FIRST APPEAR (employers; top | rest; "
              "blank = under the floor or none):"]
        for _, r in SUMMARY["first"].iterrows():
            a_, b_ = r["n_employers_top"], r["n_employers_rest"]
            L.append(f"    {r['first_month']:<12} "
                     f"{(f'{int(a_):,}' if a_ == a_ else '.'):>8} | "
                     f"{(f'{int(b_):,}' if b_ == b_ else '.'):>8}")
        L.append("")
    if "tables" in SUMMARY:
        tq, tp = SUMMARY["tables"]
        L += ["THE APPENDIX LEVELS TABLE, BOTH SETS"] + panel_lines(tp)
        L += index_lines(tq)
    if GATES:
        L += ["GATES"] + ["  " + g_ for g_ in GATES] + [""]
    L += READ_RULES + [""]
    if NOTES:
        L += ["NOTES"] + ["  " + n_ for n_ in NOTES] + [""]
    L += ["FAILED: " + ("none" if not FAILURES else "")] + ["  " + f for f in FAILURES]
    L += ["", ("run finished" if finished else "RUN NOT FINISHED: this is an interim summary")
          + f", {(time.time() - T0) / 60:.1f} min"]
    (OUT / "122_summary.txt").write_text("\n".join(L) + "\n", encoding="utf-8")


def guarded(step: str, fn):
    try:
        return fn()
    except BaseException as ex:
        print(f"  STEP {step} FAILED: {type(ex).__name__}: {ex}")
        traceback.print_exc()
        FAILURES.append(f"step {step}: {type(ex).__name__}: {str(ex)[:160]}")
        return None
    finally:
        write_summary()


# ----------------------------------------------------------------------
# main
# ----------------------------------------------------------------------

def main() -> int:
    global T0
    mc.Tee(OUT / "122_log.txt")
    T0 = time.time()
    print("=" * 70)
    print(f"122: LEVELS WITH AND WITHOUT THE 2019 ENTRANTS -> {OUT.name}")
    print("=" * 70)
    print("\n".join(READ_RULES))
    print(mc.mem_line("  "))
    rc = 0
    try:
        s110 = _mod("110_second_round.py", "s110")
        s110.OUT, s110.CACHE = OUT, mc.CACHE_DIR
        s110.inventory()
        s82, s61, s67, s78, l47, l70, j47 = s110.load_modules()
        expo = s82.build_exposure(l47, l70, j47, audit=False)["exposure"]
        s110.drain(s82, "82")
        NOTES.extend(s110.NOTES)
        fq = expo.set_index("employer_id")["fq"]
        counts = s110.load_counts("L_counts", list(s110.EARLY_YEARS) + list(s61.PANEL_YEARS),
                                  s110.COUNT_COLS)
        if counts is None:
            raise RuntimeError("L_counts_2019-2025 unreadable")
        counts = s110.clip_window(counts)
        counts21 = counts[counts["year_month"].astype(str) >= s61.PANEL_FROM]
        skel = s61.build_skeleton(counts21, getattr(s110, "BAND", "22-25"), j47)
        employers = set(s78.with_exposure(skel, expo)["employer_id"].unique())
        del skel, counts21
        gc.collect()
        ok = gate_a(len(employers))

        inc = present_in_base(counts, employers)
        ent = employers - inc
        top = set(fq.index[fq == 4])
        SUMMARY["sets"] = {"all": len(employers), "inc": len(inc), "ent": len(ent),
                           "inc_top": len(inc & top), "ent_top": len(ent & top),
                           "inc_rest": len(inc - top), "ent_rest": len(ent - top)}
        if any(0 < SUMMARY["sets"][k] < FLOOR for k in SUMMARY["sets"]):
            raise RuntimeError("a set rests on fewer than five employers; nothing is written")
        write_summary()

        def _first():
            SUMMARY["first"] = first_month(counts, ent, fq)
        guarded("first month", _first)

        sex_all = guarded("sex counts", lambda: s110.sex_counts_all(s61, s67))
        if sex_all is None:
            NOTES.append("NO sex counts: both sexes only")

        def _tables():
            q, p, n_months = cells(s110, counts, sex_all, fq, employers, inc)
            SUMMARY["tables"] = build_tables(s110, q, p, n_months)
        guarded("tables", _tables)

        NOTES.extend(n_ for n_ in s110.NOTES if n_ not in NOTES)   # a pull, if one was made
        if "tables" in SUMMARY:
            tq, tp = SUMMARY["tables"]
            ok &= gate_b(tq, tp)
            ok &= gate_c(tp)
            # the verdict travels with the rows: a file exported alone shows it
            verdict = "all gates pass" if ok else "A GATE MISSED: see 122_summary.txt"
            tq.assign(gates=verdict).to_csv(OUT / "levels_2019entry_quarterly.csv", index=False)
            tp.assign(gates=verdict).to_csv(OUT / "levels_2019entry_periods.csv", index=False)
        if "tables" not in SUMMARY:
            GATES.append("B, C  not run: the tables step failed")
        if not ok:
            FAILURES.append("A GATE MISSED: the 'all' set is not lane 41a's; read "
                            "the January-2019 columns only after that is explained")
            rc = 2
    except BaseException as ex:
        print(f"\n  122 STOPPED: {type(ex).__name__}: {ex}")
        traceback.print_exc()
        FAILURES.append(f"stopped: {type(ex).__name__}: {str(ex)[:200]}")
        rc = 1
    write_summary(finished=True)
    print("\n" + (OUT / "122_summary.txt").read_text(encoding="utf-8"))
    if FAILURES and rc == 0:
        rc = 1
    mc.runlog("122_levels_2019_entry", rc, (time.time() - T0) / 60)
    print(f"122 done, exit {rc}.")
    return rc


if __name__ == "__main__":
    raise SystemExit(main())
