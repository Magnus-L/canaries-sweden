#!/usr/bin/env python3
"""
111_older_step.py -- lane 42: what lies behind the step in older employment
                     at the most exposed employers in 2023Q1.

======================================================================
  RUNS IN MONA, through run_lane42.py. ONE SQL PULL PER YEAR, 2021 to
  2024 (AGI monthly tables joined to Individ for birth year, exactly as
  script 67 does, without sex), cached as O_counts_age_<year>.parquet so
  a late failure loses nothing. No fits, no R. About 30 to 60 minutes.
======================================================================

WHY
Lane 41a's levels (levels_quarterly.csv) show older employment at the
headline panel's most exposed employers stepping up in 2023Q1 alone. The
step sits in ages 50 to 69 (year-on-year growth jumps and stays up) and is
absent at 31 to 49. The pooled young-to-older ratio leans on that older
growth, so the paper must say what the step is. Two candidates:

  (a) A PENSION REFORM. On 1 January 2023 the employment-protection (LAS)
      age rose from 68 to 69 and the earliest age for the public pension
      from 62 to 63. Signature: the step is concentrated at the oldest
      single ages (62 and up, above all 66 to 69), appears nationally as
      well, is spread over many employers, and is small at 50 to 61.
  (b) REORGANISATION. Mergers or new employer numbers move whole
      workforces onto a few large exposed employers. Signature: the step
      appears at every age from 45 up, is carried by a handful of
      employers, and by employers whose total head count jumps.

WHAT IT DOES
  0  Cache inventory and stop, as 110 (reuses 110's checks).
  1  The headline panel's employers and exposure groups exactly as 110's
     part L (82's primary score, 61's skeleton at 22-25, 78's exposure).
  2  For 2021 to 2024: head counts by employer, month and SINGLE year of
     age 45 to 72 (age = calendar year minus birth year, the paper's rule).
  3  GATE (reconciliation): the single ages 50 to 69 summed at the
     headline employers must reproduce September's '50+' band in the
     L_counts cache, by quarter and exposure group. A miss is printed with
     its arithmetic and flagged; the tables are still written, marked.
  4  older_age_quarterly.csv: person-months per quarter, single age,
     group (top quartile, rest, and all employers in Sweden).
  5  older_step_concentration.csv: for age groups 31-49, 45-49, 50-61,
     62-65, 66-69, 50-69 and 70-72, at top and rest, the change between
     two quarters (year-on-year 2021Q1->2022Q1, 2022Q1->2023Q1,
     2023Q1->2024Q1; quarter-on-quarter 2021Q4->2022Q1, 2022Q4->2023Q1,
     2023Q4->2024Q1): total change, per cent, employers up and down, the
     share carried by the 5, 10, 25 and 100 largest contributors, growth
     without the 25 largest, and the share from merger-like employers
     (total head count 22-69 up by more than half, or zero before).

DISCLOSURE
Every row sums over employers; rows resting on fewer than five employers
are blanked with every value that would reveal them. The largest-
contributor shares start at five employers. No employer identifier leaves
the script.

EXPORT (output_111\\): 111_summary.txt, older_age_quarterly.csv,
older_step_concentration.csv. Second tier: 111_log.txt.

    python 111_older_step.py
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

OUT = HERE / os.environ.get("CANARIES_111_OUT", "output_111")
OUT.mkdir(exist_ok=True)
CACHE = mc.CACHE_DIR
YEARS = (2021, 2022, 2023, 2024)
AGE_MIN, AGE_MAX = 45, 72
FLOOR = 5
AGE_COLS = ["employer_id", "year_month", "age", "n_emp"]
COUNT_COLS = ["employer_id", "year_month", "age_group", "n_emp"]

# The age groups compared. 31-49 comes from the L_counts cache (its bands);
# the rest from the single-age pull.
SUBBANDS = {"45-49": (45, 49), "50-61": (50, 61), "62-65": (62, 65),
            "66-69": (66, 69), "70-72": (70, 72)}
COMPOSITE = {"50-69": ["50-61", "62-65", "66-69"]}
CACHE_31_49 = ["31-34", "35-40", "41-49"]
PAIRS = [("2021Q1", "2022Q1", "year-on-year, before (placebo)"),
         ("2022Q1", "2023Q1", "year-on-year, across the step"),
         ("2023Q1", "2024Q1", "year-on-year, after"),
         ("2021Q4", "2022Q1", "quarter-on-quarter, a year before"),
         ("2022Q4", "2023Q1", "quarter-on-quarter, the step"),
         ("2023Q4", "2024Q1", "quarter-on-quarter, a year after")]
KEYQ = sorted({q for a, b, _ in PAIRS for q in (a, b)})
TOPN = (5, 10, 25, 100)
MERGER_GROWTH = 1.5

NOTES: list = []
FAILURES: list = []
DONE: list = []
SUMMARY: dict = {}
T0 = time.time()


# ----------------------------------------------------------------------
# plumbing: 110 is loaded as a module so that the employers and groups
# are 110's own, not a second copy of its logic
# ----------------------------------------------------------------------

def _mod(fname: str, name: str):
    import importlib.util
    spec = importlib.util.spec_from_file_location(name, HERE / fname)
    m = importlib.util.module_from_spec(spec)
    sys.modules[name] = m
    spec.loader.exec_module(m)
    return m


def load_110():
    s110 = _mod("110_second_round.py", "s110_for_111")
    s110.OUT, s110.CACHE = OUT, CACHE
    return s110


def open_conn():
    """Separated so the local dry run can replace it."""
    return mc.connect()


def q_ages(year: int, conn) -> pd.DataFrame:
    """
    Head counts by employer, month and single year of age, 45 to 72.
    The FROM, the joins and the birth-year rule are script 67's
    (q_counts_sex), which ran on MONA in September; only the age CASE is
    replaced by the age itself and sex is dropped.
    """
    suffix, max_month = ("_def", 12) if year < 2025 else ("_prel", 6)
    monthly = "\nUNION ALL\n".join(f"""
        SELECT agi.P1207_LOPNR_PEORGNR AS employer_id,
               agi.PERIOD AS period, agi.P1207_LOPNR_PERSONNR AS person_id,
               COALESCE(TRY_CAST(a.FodelseAr AS INT), TRY_CAST(b.FodelseAr AS INT),
                        TRY_CAST(c.FodelseAr AS INT)) AS fodelse
        FROM dbo.Arb_AGIIndivid{year}{m:02d}{suffix} agi
        LEFT JOIN dbo.Individ_2023 a ON agi.P1207_LOPNR_PERSONNR = a.P1207_LopNr_PersonNr
        LEFT JOIN dbo.Individ_2021 b ON agi.P1207_LOPNR_PERSONNR = b.P1207_LopNr_PersonNr
        LEFT JOIN dbo.Individ_2019 c ON agi.P1207_LOPNR_PERSONNR = c.P1207_LopNr_PersonNr
        """ for m in range(1, max_month + 1))
    q = f"""
    WITH base AS ({monthly})
    SELECT employer_id,
           CONCAT(LEFT(period, 4), '-', RIGHT(period, 2)) AS year_month,
           {year} - fodelse AS age,
           COUNT(DISTINCT person_id) AS n_emp
    FROM base
    WHERE fodelse IS NOT NULL
      AND {year} - fodelse BETWEEN {AGE_MIN} AND {AGE_MAX}
    GROUP BY employer_id, period, {year} - fodelse
    """
    return pd.read_sql(q, conn)


def pull_ages(year: int, conn) -> pd.DataFrame:
    """Replaceable in the dry run."""
    return q_ages(year, conn)


def ages_for(year: int, conn_box: list) -> pd.DataFrame:
    """The cached pull for one year, or the pull itself, cached at once."""
    f = CACHE / f"O_counts_age_{year}.parquet"
    c = mc.read_cache(f, require=AGE_COLS) if mc.cache_ok(f) else None
    if c is not None:
        print(f"  {year}: cached ({len(c):,} rows)")
        return c[AGE_COLS]
    if not conn_box:
        conn_box.append(open_conn())
    t = time.time()
    c = pull_ages(year, conn_box[0])
    c["age"] = pd.to_numeric(c["age"], errors="coerce").astype("Int64")
    c["n_emp"] = pd.to_numeric(c["n_emp"], errors="coerce").astype("int64")
    c["year_month"] = c["year_month"].astype(str)
    mc.write_cache(c[AGE_COLS], f)
    print(f"  {year}: pulled {len(c):,} rows in {(time.time() - t) / 60:.1f} min, cached")
    return c[AGE_COLS]


def quarter_of(ym: pd.Series) -> pd.Series:
    q = ((ym.str.slice(5, 7).astype(int) - 1) // 3) + 1
    return ym.str.slice(0, 4) + "Q" + q.astype(str)


def subband_of(age: pd.Series) -> pd.Series:
    out = pd.Series(pd.NA, index=age.index, dtype="object")
    for name, (lo, hi) in SUBBANDS.items():
        out[(age >= lo) & (age <= hi)] = name
    return out


def blank_small(df: pd.DataFrame, col: str, cols: list) -> pd.DataFrame:
    small = df[col].notna() & (df[col] > 0) & (df[col] < FLOOR)
    if small.any():
        df = df.copy()
        df.loc[small, [col] + [c for c in cols if c in df.columns]] = np.nan
        NOTES.append(f"{int(small.sum())} rows under {FLOOR} employers blanked")
    return df


# ----------------------------------------------------------------------
# 1-2: employers, groups, and the reduced pull
# ----------------------------------------------------------------------

def headline_employers(s110):
    """110's part L, verbatim in effect: returns (fq by employer, set)."""
    s82, s61, s67, s78, l47, l70, j47 = s110.load_modules()
    built = s82.build_exposure(l47, l70, j47, audit=False)
    expo = built["exposure"]
    counts = s110.load_counts("L_counts", list(s110.EARLY_YEARS) + list(s61.PANEL_YEARS),
                              COUNT_COLS)
    if counts is None:
        raise RuntimeError("L_counts_2019-2025 unreadable")
    counts = s110.clip_window(counts)
    counts21 = counts[counts["year_month"].astype(str) >= s61.PANEL_FROM]
    skel = s61.build_skeleton(counts21, s110.BAND, j47)
    employers = set(s78.with_exposure(skel, expo)["employer_id"].unique())
    del skel, counts21, built
    gc.collect()
    fq = expo.set_index("employer_id")["fq"]
    fq = fq[fq.index.isin(employers)]
    print(f"  headline employers: {len(employers):,}, of which "
          f"{int((fq == 4).sum()):,} in the top quartile")
    return fq, employers, counts


def reduce_year(d: pd.DataFrame, fq: pd.Series) -> tuple:
    """One year of the pull -> (national by quarter and age, headline by
    quarter, age and group, headline employer x key quarter x subband)."""
    d = d[d["age"].notna()].copy()
    d["age"] = d["age"].astype(int)
    d["quarter"] = quarter_of(d["year_month"].astype(str))
    nat = (d.groupby(["quarter", "age"])
           .agg(n_emp=("n_emp", "sum"), n_employers=("employer_id", "nunique"))
           .reset_index().assign(group="all employers"))
    h = d[d["employer_id"].isin(fq.index)].copy()
    h["group"] = np.where(h["employer_id"].map(fq) == 4, "top", "rest")
    byage = (h.groupby(["quarter", "age", "group"])
             .agg(n_emp=("n_emp", "sum"), n_employers=("employer_id", "nunique"))
             .reset_index())
    k = h[h["quarter"].isin(KEYQ)].copy()
    k["band"] = subband_of(k["age"])
    k = k[k["band"].notna()]
    emp = (k.groupby(["employer_id", "group", "quarter", "band"])["n_emp"]
           .sum().reset_index())
    return nat, byage, emp


def cache_side(counts: pd.DataFrame, fq: pd.Series) -> tuple:
    """From September's L_counts at the headline employers: (a) the '50+'
    band by quarter and group, for the gate; (b) employer x key quarter for
    31-49; (c) employer x key quarter total 22-69, for the merger flag."""
    c = counts[counts["employer_id"].isin(fq.index)].copy()
    c["quarter"] = quarter_of(c["year_month"].astype(str))
    c = c[c["quarter"].str.slice(0, 4).astype(int).isin(YEARS)]
    c["group"] = np.where(c["employer_id"].map(fq) == 4, "top", "rest")
    ag = c["age_group"].astype(str)
    gate = (c[ag == "50+"].groupby(["quarter", "group"])["n_emp"].sum()
            .rename("cache_50_69").reset_index())
    k = c[c["quarter"].isin(KEYQ)]
    kag = k["age_group"].astype(str)
    e31 = (k[kag.isin(CACHE_31_49)].groupby(["employer_id", "group", "quarter"])["n_emp"]
           .sum().reset_index().assign(band="31-49"))
    tot = (k[kag.isin(["22-25", "26-30"] + CACHE_31_49 + ["50+"])]
           .groupby(["employer_id", "quarter"])["n_emp"].sum().rename("total"))
    return gate, e31, tot


# ----------------------------------------------------------------------
# 3: the gate
# ----------------------------------------------------------------------

def gate(byage: pd.DataFrame, gate_cache: pd.DataFrame) -> str:
    s = (byage[(byage["age"] >= 50) & (byage["age"] <= 69)]
         .groupby(["quarter", "group"])["n_emp"].sum().rename("pull_50_69").reset_index())
    m = gate_cache.merge(s, on=["quarter", "group"], how="outer").fillna(0)
    m["rel"] = (m["pull_50_69"] - m["cache_50_69"]).abs() / m["cache_50_69"].clip(lower=1)
    worst = m.sort_values("rel").iloc[-1]
    line = (f"GATE 50-69: single ages vs the '50+' band of L_counts, {len(m)} quarter x group "
            f"cells, largest relative gap {worst['rel']:.5f} ({worst['quarter']}, "
            f"{worst['group']}: {int(worst['pull_50_69']):,} against "
            f"{int(worst['cache_50_69']):,})")
    print("  " + line)
    if worst["rel"] > 0.001:
        FAILURES.append("gate: the pull does not reproduce the 50+ band within 0.1 per cent; "
                        "read the tables as approximate")
        line += "  ** MISS **"
    else:
        line += "  passed"
    return line


# ----------------------------------------------------------------------
# 5: concentration
# ----------------------------------------------------------------------

def concentration(emp: pd.DataFrame, tot: pd.Series) -> pd.DataFrame:
    rows = []
    bands = list(SUBBANDS) + ["31-49"] + list(COMPOSITE)
    for band in bands:
        parts = COMPOSITE.get(band, [band])
        b = (emp[emp["band"].isin(parts)]
             .groupby(["employer_id", "group", "quarter"])["n_emp"].sum().reset_index())
        for grp in ("top", "rest"):
            g = b[b["group"] == grp].pivot_table(index="employer_id", columns="quarter",
                                                 values="n_emp", aggfunc="sum", fill_value=0)
            for q0, q1, what in PAIRS:
                if q0 not in g.columns or q1 not in g.columns:
                    continue
                a0, a1 = g[q0], g[q1]
                keep = (a0 > 0) | (a1 > 0)
                a0, a1 = a0[keep], a1[keep]
                delta = a1 - a0
                total, base = float(delta.sum()), float(a0.sum())
                r = {"band": band, "group": grp, "from": q0, "to": q1, "comparison": what,
                     "n_employers": int(keep.sum()), "base": base, "change": total,
                     "pct": 100 * total / base if base else np.nan,
                     "n_up": int((delta > 0).sum()), "n_down": int((delta < 0).sum())}
                ranked = delta.sort_values(ascending=False)
                for n in TOPN:
                    r[f"share_top{n}"] = (float(ranked.head(n).sum()) / total
                                          if total and len(ranked) >= FLOOR else np.nan)
                top25 = ranked.head(25).index
                rb = base - float(a0[top25].sum())
                r["pct_without_top25"] = (100 * (total - float(ranked.head(25).sum())) / rb
                                          if rb > 0 else np.nan)
                t0 = tot.xs(q0, level="quarter").reindex(delta.index).fillna(0)
                t1 = tot.xs(q1, level="quarter").reindex(delta.index).fillna(0)
                merger = (t0 == 0) | (t1 > MERGER_GROWTH * t0)
                r["n_mergerlike"] = int(merger.sum())
                r["share_mergerlike"] = (float(delta[merger].sum()) / total
                                         if total and merger.sum() >= FLOOR else np.nan)
                rows.append(r)
    out = pd.DataFrame(rows)
    out = blank_small(out, "n_employers", ["base", "change", "pct", "n_up", "n_down",
                                           "pct_without_top25", "n_mergerlike",
                                           "share_mergerlike"]
                      + [f"share_top{n}" for n in TOPN])
    for c in ("n_up", "n_down", "n_mergerlike"):
        small = out[c].notna() & (out[c] > 0) & (out[c] < FLOOR)
        out.loc[small, c] = np.nan
        if c == "n_mergerlike":
            out.loc[small, "share_mergerlike"] = np.nan
    return out


# ----------------------------------------------------------------------
# summary
# ----------------------------------------------------------------------

def write_summary() -> None:
    L = ["111: THE STEP IN OLDER EMPLOYMENT AT EXPOSED EMPLOYERS, 2023Q1 (lane 42)",
         "=" * 70, "", f"Parts finished: {' '.join(DONE) or 'none yet'}",
         f"Minutes so far: {(time.time() - T0) / 60:.1f}", ""]
    if "gate" in SUMMARY:
        L += [SUMMARY["gate"], ""]
    if "conc" in SUMMARY:
        c = SUMMARY["conc"]
        L += ["GROWTH BY AGE GROUP (per cent; top quartile | rest), year-on-year:",
              f"  {'age':<7}{'2021Q1->22Q1':>22}{'2022Q1->23Q1':>22}{'2023Q1->24Q1':>22}"]
        for band in list(SUBBANDS) + ["31-49", "50-69"]:
            cells = []
            for q0, q1 in (("2021Q1", "2022Q1"), ("2022Q1", "2023Q1"), ("2023Q1", "2024Q1")):
                v = c[(c["band"] == band) & (c["from"] == q0) & (c["to"] == q1)].set_index("group")["pct"]
                cells.append(" | ".join(f"{v.get(g, np.nan):+6.1f}" for g in ("top", "rest")))
            L.append(f"  {band:<7}" + "".join(f"{x:>22}" for x in cells))
        L += ["", "WHO CARRIES THE STEP, top quartile, 2022Q1 -> 2023Q1 (year-on-year):",
              f"  {'age':<7}{'change':>10}{'top5':>7}{'top25':>7}{'top100':>8}"
              f"{'pct w/o top25':>15}{'merger-like':>13}"]
        for band in list(SUBBANDS) + ["31-49", "50-69"]:
            r = c[(c["band"] == band) & (c["group"] == "top") & (c["from"] == "2022Q1")
                  & (c["to"] == "2023Q1")]
            if r.empty:
                continue
            r = r.iloc[0]
            L.append(f"  {band:<7}{r['change']:>10,.0f}{r['share_top5']:>7.2f}"
                     f"{r['share_top25']:>7.2f}{r['share_top100']:>8.2f}"
                     f"{r['pct_without_top25']:>+15.1f}{r['share_mergerlike']:>13.2f}")
        L += ["", "HOW TO READ IT",
              "  Pension reform (LAS age 69, earliest pension 63, both 1 Jan 2023): the",
              "  2022Q1->23Q1 jump sits at 62-65 and 66-69, also at 'all employers' in",
              "  older_age_quarterly.csv, with low top-5/top-25 shares and little at",
              "  50-61 or 45-49.",
              "  Reorganisation: the jump appears at every age group including 45-49 and",
              "  31-49, the top-5/top-25 shares are large, growth without the top 25 is",
              "  ordinary, and merger-like employers carry much of it.",
              "  'pct w/o top25' selects on the change itself and so runs low: compare it",
              "  with the same column for 2021Q1->2022Q1 in older_step_concentration.csv.", ""]
    if NOTES:
        L += ["NOTES:"] + [f"  {n}" for n in NOTES] + [""]
    # one FAILED line: _lane.py reads the first one to decide whether to rerun
    fails = list(FAILURES)
    if "finished" not in SUMMARY:
        fails.append("run not finished (if the job has stopped, it was killed)")
    L += ["FAILED: " + ("; ".join(fails) if fails else "none")]
    (OUT / "111_summary.txt").write_text("\n".join(L) + "\n", encoding="utf-8")


def main() -> int:
    global T0
    T0 = time.time()
    mc.Tee(OUT / "111_log.txt")
    print("=" * 70)
    print(f"111: THE OLDER STEP -> {OUT.name}")
    print("=" * 70)
    write_summary()
    rc = 0
    try:
        s110 = load_110()
        s110.inventory()
        fq, employers, counts = headline_employers(s110)
        DONE.append("employers")
        gate_cache, e31, tot = cache_side(counts, fq)
        del counts
        gc.collect()

        nats, byages, emps, conn_box = [], [], [e31], []
        for y in YEARS:
            d = ages_for(y, conn_box)
            have = d["employer_id"].isin(fq.index)
            if y == 2022:
                hit = fq.index.isin(set(d["employer_id"].unique())).mean()
                print(f"  headline employers present in the 2022 pull: {hit:.3f}")
                if hit < 0.9:
                    raise RuntimeError(f"only {hit:.3f} of the headline employers are in "
                                       "the pull: employer_id dtype or source differs")
            nat, byage, emp = reduce_year(d, fq)
            nats.append(nat); byages.append(byage); emps.append(emp)
            print(f"  {y}: {int(have.sum()):,} rows at headline employers; {mc.mem_line()}")
            del d
            gc.collect()
        for c in conn_box:
            try:
                c.close()
            except Exception:
                pass
        DONE.append("pull")

        byage = pd.concat(byages, ignore_index=True)
        SUMMARY["gate"] = gate(byage, gate_cache)
        DONE.append("gate")
        write_summary()

        q = pd.concat([pd.concat(nats, ignore_index=True), byage], ignore_index=True)
        q = blank_small(q, "n_employers", ["n_emp"])
        q = q[["quarter", "age", "group", "n_emp", "n_employers"]].sort_values(
            ["group", "age", "quarter"])
        q.to_csv(OUT / "older_age_quarterly.csv", index=False)
        DONE.append("by-age")
        write_summary()

        emp = pd.concat(emps, ignore_index=True)
        conc = concentration(emp, tot)
        conc.to_csv(OUT / "older_step_concentration.csv", index=False)
        SUMMARY["conc"] = conc
        DONE.append("concentration")
        SUMMARY["finished"] = True
    except BaseException as ex:
        print(f"FAILED: {type(ex).__name__}: {ex}")
        traceback.print_exc()
        FAILURES.append(f"{type(ex).__name__}: {str(ex)[:200]}")
        rc = 1
    write_summary()
    print(f"111 finished in {(time.time() - T0) / 60:.1f} min, rc={rc}")
    return rc


if __name__ == "__main__":
    sys.exit(main())
