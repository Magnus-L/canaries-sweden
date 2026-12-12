#!/usr/bin/env python3
"""
110_second_round.py -- lanes 41a and 41b: what the second-round letter
                       (EL67898R1, 2 December 2026) asks for that the
                       September exports do not already hold.

======================================================================
  RUNS IN MONA. Parts are chosen with CANARIES_110_PARTS and the output
  folder with CANARIES_110_OUT; the two lane runners set both:
    run_lane41a.py  parts L G Y M X -> output_110a (levels, gate, young-
                                                   inclusive exposure,
                                                   monetary sensitivity)
    run_lane41b.py  parts H F    -> output_110b   (sex gate, the female
                                                   path by half-year)
    run_lane41c.py  part  F      -> output_110c   (the female path by
                                                   quarter; may not fit
                                                   in memory)
  NO SQL is expected: every input is a cache from September (47L's
  L_counts_2019-2025, 67's and 107's L_counts_sex_2019-2025, 82's
  cascade and baseline). If L_counts_sex_2019 or _2020 has been retired
  the script pulls it through 67's query, as 107 did, and caches it.
======================================================================

WHAT THE LETTER ASKS AND WHAT ALREADY EXISTS
The editor and both reviewers ask for (1) young and older employment
shown separately, with the pre-period, on the headline sample; (2) the
quarterly path from 2019Q1 with the same outcome and fixed effects as
the headline, for the pooled estimate AND the female differential;
(3) the comparison against the months before the rate rise beside the
headline; (4) the employer ranking and the headline when younger workers
enter the 2019 exposure score.

Already exported and NOT refitted here: the pooled quarterly path from
2019Q1 with its covariance (lane 32, script 86), the quarterly head
counts at 22-25 and 31-69 (lane 39c, script 107), the female path to
2022Q4 (107) and the window table (script 83). This script adds:

  L  LEVELS (no fit). Quarterly head counts 2019Q1 to 2025Q2 on the
     headline panel's employers, by age band (22-25, 26-30, 31-49, 50-69
     and 31-69), exposure group (top quartile, rest, and each quartile)
     and sex; and mean monthly head counts in the paper's four periods
     plus 2019 and 2020. Answers E1, R1.3, R2.2.
  G  THE POOLED GATE. Equation (2) at 22-25 must reproduce Table 1
     within 0.0005. The same fit gives the later period against the
     months before the rate rise (rb + post) with its standard error.
  Y  EXPOSURE WITH THE YOUNG INCLUDED. The employer score rebuilt from
     ALL 2019 workers aged 22 to 69, on the same employers and the same
     floor; code coverage by age, the rank correlation, the quartile
     transition table, and Equation (2) at 22-25 and 26-30. Answers R1.5.
  M  MONETARY-POLICY SENSITIVITY BESIDE AI EXPOSURE (Reviewer 1). The
     occupation-level responses of Zens, Böck and Zörner (2020), shared
     by the authors, mapped to SSYK three-digit on the Mac
     (zens_ssyk3.dta in the input folder) and averaged over each
     employer's 2019 incumbents exactly as the exposure score is. Entered
     beside exposure in Equation (2), in order of importance: the
     continuous score in period steps; the same with a free monthly
     path; both controls together (industry-by-age-by-month effects with
     and without the score); the top-quartile indicator; 26-30.
  X  The sex specification with the same monetary terms on all three
     term sets.
  E  WHERE THE YOUNG WORK (a co-author's question; no fit). Yearly
     person-months at scored employers, at unscored employers of 2019 and
     at employers that first appear after 2019.
  H  THE SEX GATE. The sex specification must reproduce Table 1's female
     differential within 0.0005; the same fit gives women, men and the
     differential on both comparisons.
  F  THE FEMALE PATH FROM 2019 TO JUNE 2025, on one panel, three term
     sets per period (High x Young, High x Female, High x Young x
     Female), employer-by-month, employer-by-age-and-sex and
     month-by-age-and-sex effects: the sex specification's own. Fitted
     twice: by HALF-YEAR first (36 terms, a size this project has
     fitted before), then by QUARTER (75 terms, the largest fit the
     project has attempted, and what Reviewer 1 asks for). Contrasts
     against the same part of 2019 are computed here with the full
     covariance. Part S runs only if NEITHER fit returns.
  S  FALLBACK ONLY. The plain path fitted for women and for men
     separately. Not the triple difference: each sex has its own
     employer-by-month effects. Labelled as such in every export.

READ RULES, FIXED BEFORE THE RUN (printed at the start and in the summary)
  G, H. A gate miss is a hard stop for that lane; nothing after it runs.
  L.  Counts as they are; a cell resting on fewer than five employers is
      suppressed. No statement about displacement follows from them.
  Y.  Reported side by side with the published estimate; no verdict.
  F.  The path is a picture; the pre-2021 quarters are reported whatever
      they show. A missing row is a missing fit, never a zero.

LATE-FAILURE RULE. Every part runs in its own guard, every export is
written the moment its rows exist, and the summary is written after
every part, so a failure late in the lane loses that part only.

EXPORT (per lane folder)
  110a: levels_quarterly.csv, levels_periods.csv, entrants_yearly.csv,
        monetary.csv, monetary_sex.csv, monetary_crosstab.csv, gate_pooled.csv,
        young_exposure.csv, young_coverage.csv, young_transition.csv,
        vcov_s110_*.csv, 110_cache_inventory.txt, 110_summary.txt
  110b: gate_sex.csv, female_path_halfyear.csv,
        female_path_halfyear_vs2019.csv, female_path_full.csv,
        female_path_full_vs2019.csv, vcov_s110_sex_gate_22_25.csv,
        vcov_s110_sex_path_halfyear_22_25.csv,
        vcov_s110_sex_path_quarter_22_25.csv,
        (fallback: sex_separate_path.csv), 110_summary.txt
  110s2630 (lane 52, CANARIES_110_BAND=26-30, part H only): gate_sex.csv,
        vcov_s110_sex_gate_26_30.csv, 110_summary.txt
  Nothing holds an employer identifier; every employer count is floored.

IN THE PAPER
New Figure 1 (levels), new Figure 2 panel (b) (female path), Table 1
(second column), one sentence and an appendix table on the young-
inclusive score; response to E1, E2, R1.1, R1.2, R1.3, R1.5, R2.1, R2.2.

    python 110_second_round.py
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

OUT = HERE / os.environ.get("CANARIES_110_OUT", "output_110")
OUT.mkdir(exist_ok=True)
PARTS = os.environ.get("CANARIES_110_PARTS", "LGYMXHF").upper()
# Which time grids part F fits. The lanes set one each, so that the quarter
# grid, which may not fit in memory, can fail or be resubmitted without
# touching the half-year result.
GRIDS = [g for g in os.environ.get("CANARIES_110_GRIDS", "halfyear,quarter").split(",") if g]
PATH_THREADS = 2        # the two path fits start low: each thread holds a copy
for _v in ("CANARIES_82_OUT", "CANARIES_80_OUT", "CANARIES_73_OUT",
           "CANARIES_107_OUT"):
    os.environ.setdefault(_v, str(OUT))
CACHE = mc.CACHE_DIR

FLOOR = 5
BAND = os.environ.get("CANARIES_110_BAND", "22-25")
# Lane 52 (ML, 6 Dec 2026): the sex specification at 26-30 (part H only). Table 1 has no sex row
# at 26-30, so there is no published value to gate against: part H then reports and does not gate,
# and every other part refuses to run on another band (their gates are 22-25 values).
BAND_TAG = BAND.replace("-", "_")
if BAND != "22-25" and set(PARTS) - {"H"}:
    raise SystemExit(f"CANARIES_110_BAND={BAND}: only part H may run on another band")
BANDS_Y = ["22-25", "26-30"]
POST_FROM = "2024-01"
EXTENDED_FROM = "2019-01"
PANEL_END = "2025-06"                       # the window is NOT extended
REF_QUARTER = "2022Q1"
BASE_YEAR_Q = "2019"                        # same-quarter contrasts read against it
EARLY_YEARS = (2019, 2020)
COUNT_COLS = ["employer_id", "year_month", "age_group", "n_emp"]
SEX_COLS = ["employer_id", "year_month", "age_group", "gender", "n_emp"]
OLDER = ["31-34", "35-40", "41-49", "50+"]
LEVEL_BANDS = {"22-25": "22-25", "26-30": "26-30", "31-34": "31-49",
               "35-40": "31-49", "41-49": "31-49", "50+": "50-69"}
# The paper's periods, plus the two years before the panel of Equation (2).
PERIODS = [("2019", "2019-01", "2019-12"), ("2020", "2020-01", "2020-12"),
           ("reference", "2021-01", "2022-03"), ("tightening", "2022-04", "2022-11"),
           ("interim", "2022-12", "2023-12"), ("later", "2024-01", "2025-06")]

# Table 1 as submitted (EL67898R1), the gates.
GATE = {"post": (-0.0578, 0.0155), "tau": (-0.0399, 0.0102)}
SEX_GATE = {"post": (-0.0858, 0.0142), "tau": (-0.0714, 0.0109)}
GATE_TOL = 0.0005
WINDOW_PUBLISHED = (-0.042, 0.019)          # Table A14, for the summary only
# The monetary-sensitivity score (Zens, Böck and Zörner 2020), built on the Mac
# by revision/local/l69_zens_scores.py from numbers the authors shared with us
# and uploaded to the project's input folder. The hash is checked before use.
ZENS_FILE = "zens_ssyk3.dta"
ZENS_SHA256 = "fd496620499c2740aa79b63f7d20c7c18f97a78aee562b3cece35f3345d06d94"
ZENS_MAIN, ZENS_ALT = "zens_chol_cum8", "zens_sign_cum8"
PERIOD_TERMS = ("rb", "interim", "post")
POST, INTERIM, RB = ("post_x_high_x_young", "interim_x_high_x_young",
                     "rb_x_high_x_young")

S80 = None              # script 80, kept for the industry key (part M)
NOTES: list = []
FAILURES: list = []
DONE_PARTS: list = []
SUMMARY: dict = {}
T0 = time.time()
FINISHED = False        # the summary is the lane's done-marker: see write_summary

READ_RULES = [
    "READ RULES, FIXED BEFORE THE RUN:",
    "  G, H. The gate must reproduce Table 1 within 0.0005 on coefficient and",
    "  SE (pooled: later -0.0578 (0.0155), tau -0.0399 (0.0102); female",
    "  differential: -0.0858 (0.0142), tau -0.0714 (0.0109)). A miss is a hard",
    "  stop for the lane. (Lane 52, part H at 26-30: no published sex row; reported, not gated.)",
    f"  L. Head counts as they are; cells under {FLOOR} employers suppressed. No",
    "  statement about displacement follows from head counts.",
    "  Y. The young-inclusive score is reported beside the published one, on",
    "  the same employers; no verdict beyond the numbers.",
    "  F. The path is a picture. The quarters before 2021 are reported",
    "  whatever they show. A missing row is a missing fit, never a zero.",
    "  S. Fallback only, and NOT the triple difference.",
]


# ----------------------------------------------------------------------
# plumbing (as 105 and 107)
# ----------------------------------------------------------------------

def _mod(fname: str, name: str):
    import importlib.util
    spec = importlib.util.spec_from_file_location(name, HERE / fname)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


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
    if s78.POST_FROM != POST_FROM or s78.REF_QUARTER != REF_QUARTER:
        raise RuntimeError(f"78 has adoption {s78.POST_FROM} and reference "
                           f"quarter {s78.REF_QUARTER}; this script names "
                           f"{POST_FROM} and {REF_QUARTER}")
    if list(j47.INCUMBENT_BANDS) != OLDER:
        raise RuntimeError(f"47j's incumbent bands are {j47.INCUMBENT_BANDS}")
    global S80
    S80 = s80
    return s82, s61, s67, s78, l47, l70, j47


def open_conn():
    """Separated so the local dry run can replace it."""
    return mc.connect()


def pull_sex(year: int, conn, s67) -> pd.DataFrame:
    """67's sex-counts query for one year; replaceable in the dry run."""
    return s67.q_counts_sex(year, conn)


def tstat(c, s) -> float:
    return float(c / s) if s and s == s and s > 0 else float("nan")


def quarter_label(ym: pd.Series) -> pd.Series:
    q = ((ym.str.slice(5, 7).astype(int) - 1) // 3) + 1
    return ym.str.slice(0, 4) + "Q" + q.astype(str)


def load_counts(prefix: str, years, require):
    out = []
    for y in years:
        c = mc.read_cache(CACHE / f"{prefix}_{y}.parquet", require=require)
        if c is None:
            return None
        out.append(c[require])
    return pd.concat(out, ignore_index=True)


def clip_window(c: pd.DataFrame) -> pd.DataFrame:
    """The window is January 2019 to June 2025 and is not extended, even
    if later months have been delivered since September."""
    ym = c["year_month"].astype(str)
    return c[(ym >= EXTENDED_FROM) & (ym <= PANEL_END)]


def fit(b: pd.DataFrame, tag: str, terms: list, fes: tuple, nthreads: int = 0):
    """One Poisson fit; (coefficients indexed by term, covariance or None).
    A failure is recorded and returns (None, None).

    TWO WAYS A FIT FAILS, AND BOTH ARE CAUGHT. R may die (no output file),
    or R may catch its own error, for instance "cannot allocate vector",
    and write a table with one row per term and every coefficient NA. The
    second looks like a result, so it is tested for by name."""
    print(f"    {tag}: {len(b):,} rows, {b['employer_id'].nunique():,} firms, "
          f"{len(terms)} terms{mc.mem_line(' | ')}")
    t = time.time()
    try:
        # a result file left by an earlier, crashed run must not be read as
        # this run's
        try:
            (mc._r_workdir(OUT) / f"_rout_multi_s110_{tag}.csv").unlink(missing_ok=True)
        except Exception:
            pass
        r = mc.run_fepois_multi(b, OUT, tag=f"s110_{tag}", terms=terms, fes=fes,
                                nthreads=nthreads)
    except BaseException as ex:
        print(f"    {tag} FAILED: {type(ex).__name__}: {ex}")
        traceback.print_exc()
        r = pd.DataFrame()
    if not r.empty and ("coef" not in r.columns or r["coef"].isna().all()):
        why = ""
        for c in ("status", "error", "message"):
            if c in r.columns and r[c].notna().any():
                why = str(r[c].dropna().iloc[0])[:200]
                break
        print(f"    {tag}: R returned no coefficient (every one is NA). {why}")
        print(f"    read the _rerr_ file for {tag}: it holds R's own message")
        r = pd.DataFrame()
    if r.empty:
        FAILURES.append(f"fit {tag}")
        print(f"    {tag}: FAILED, recorded and skipped")
        return None, None
    g = r.set_index("term")
    v = None
    if "vcov" in r.attrs and Path(r.attrs["vcov"]).exists():
        v = pd.read_csv(r.attrs["vcov"]).set_index("term")
    missing = [x for x in terms if x not in g.index or g.loc[x, "coef"] != g.loc[x, "coef"]]
    if missing:
        NOTES.append(f"{tag}: {len(missing)} terms absent from the fit "
                     f"({', '.join(missing[:4])})")
    print(f"    {tag}: done in {(time.time() - t) / 60:.1f} min")
    return g, v


def n_obs_of(g) -> int:
    x = g["n_obs"].max() if g is not None and "n_obs" in g.columns else float("nan")
    return int(x) if x == x else -1


def lincomb(g, v, weights: dict) -> tuple:
    """sum(w_i * b_i) and its standard error from the clustered covariance.
    A term that is not in the fit makes the whole combination missing: a
    partial sum would be a different quantity under the same name."""
    if g is None or any(k not in g.index or g.loc[k, "coef"] != g.loc[k, "coef"]
                        for k in weights):
        return np.nan, np.nan
    c = float(sum(w * float(g.loc[k, "coef"]) for k, w in weights.items()))
    if v is None or any(k not in v.index or k not in v.columns for k in weights):
        return c, np.nan
    var = sum(wa * wb * float(v.loc[a, b_]) for a, wa in weights.items()
              for b_, wb in weights.items())
    return c, (float(np.sqrt(var)) if var > 0 else np.nan)


def gate_check(label: str, got: dict, want: dict) -> list:
    bad = []
    for key in ("post", "tau"):
        c, s = got[key]
        wc, ws = want[key]
        if not (c == c and s == s and abs(c - wc) <= GATE_TOL
                and abs(s - ws) <= GATE_TOL):
            bad.append(f"{label} {key}: this run {c:+.4f} ({s:.4f}), Table 1 "
                       f"{wc:+.4f} ({ws:.4f}), tolerance {GATE_TOL}")
    return bad


class GateFailed(RuntimeError):
    pass


def floor_firms(df: pd.DataFrame, col: str, blank: list) -> pd.DataFrame:
    """Suppress rows resting on 1 to 4 employers: the count AND every value
    that would reveal the cell."""
    if df.empty or col not in df.columns:
        return df
    small = (df[col] > 0) & (df[col] < FLOOR)
    if small.any():
        df = df.copy()
        df.loc[small, [col] + [c for c in blank if c in df.columns]] = np.nan
        NOTES.append(f"{int(small.sum())} rows under the floor of {FLOOR} "
                     f"employers suppressed")
    return df


# ----------------------------------------------------------------------
# step 0: what is on the share
# ----------------------------------------------------------------------

def inventory() -> None:
    """Names and sizes of the cache files, so the state of the share is on
    record before anything is read. File names only; no data."""
    lines, total = [], 0.0
    try:
        for p in sorted(CACHE.glob("*")):
            if p.is_file():
                mb = p.stat().st_size / 1e6
                total += mb
                lines.append(f"{mb:10.1f} MB  {p.name}")
    except OSError as ex:
        lines.append(f"cache folder unreadable: {ex}")
    head = [f"CACHE INVENTORY {time.strftime('%Y-%m-%d %H:%M')}",
            f"{CACHE}", f"{len(lines)} files, {total / 1000:.2f} GB", ""]
    (OUT / "110_cache_inventory.txt").write_text("\n".join(head + lines) + "\n",
                                                 encoding="utf-8")
    print(f"  cache: {len(lines)} files, {total / 1000:.2f} GB "
          f"(110_cache_inventory.txt)")
    need = [f"L_counts_{y}.parquet" for y in range(2019, 2026)]
    need += [f"L_counts_sex_{y}.parquet" for y in range(2021, 2026)]
    need += ["L_baseline_2019_cascade.parquet"]
    gone = [n for n in need if not (CACHE / n).exists()]
    if gone:
        raise RuntimeError("caches missing from the share: " + ", ".join(gone)
                           + ". The September round's caches have been "
                             "retired; rebuild with 47L, 67 and 82 first.")


def sex_counts_all(s61, s67) -> pd.DataFrame:
    """L_counts_sex_2019 to 2025. The two early years are read if cached
    and pulled through 67's query and cached if not (as 107 did)."""
    out = []
    for y in EARLY_YEARS:
        cf = CACHE / f"L_counts_sex_{y}.parquet"
        c = mc.read_cache(cf, require=SEX_COLS)
        if c is None:
            print(f"  L_counts_sex_{y} is not on the share: pulling through "
                  f"67's query")
            t = time.time()
            conn = open_conn()
            try:
                c = pull_sex(y, conn, s67)
            finally:
                try:
                    conn.close()
                except Exception:
                    pass
            c = c[SEX_COLS]
            mc.write_cache(c, cf)
            NOTES.append(f"pulled and cached L_counts_sex_{y}: {len(c):,} "
                         f"cells, {(time.time() - t) / 60:.1f} min")
        out.append(c[SEX_COLS])
    main = load_counts("L_counts_sex", s61.PANEL_YEARS, SEX_COLS)
    if main is None:
        raise RuntimeError("L_counts_sex_2021-2025 unreadable")
    out.append(main)
    return clip_window(pd.concat(out, ignore_index=True))


# ----------------------------------------------------------------------
# L: levels
# ----------------------------------------------------------------------

def _groups(g: pd.DataFrame, by: list) -> pd.DataFrame:
    """From cells by quartile to the reported groups: each quartile, the top
    quartile and the rest. An employer has ONE quartile, so employer counts
    add across quartiles (they do NOT add across age bands, which is why the
    pooled older band is counted separately and never summed)."""
    g = g.copy()
    g["group"] = "Q" + g["fq"].astype(int).astype(str)
    tr = g.assign(group=np.where(g["fq"] == 4, "top", "rest"))
    out = pd.concat([g, tr], ignore_index=True)
    return (out.groupby(by + ["group"], observed=True)[["n_emp", "n_employers"]]
            .sum().reset_index())


def levels(counts: pd.DataFrame, sexc, expo: pd.DataFrame,
           employers: set) -> tuple:
    """
    Head counts on the headline panel's employers. ECONOMIC POINT: the
    ratio in Equation (2) can fall because the young fall, because the
    older rise, or both; these sums show which, by exposure group, from
    2019. They are descriptive: thousands of employers per cell, no fit.

    MEMORY. The work is done one calendar year at a time and reduced at
    once: quarterly cells straight to group level, period cells to one row
    per employer, band and sex (an employer must be counted once in a
    period that spans two years). Nothing employer-by-month is held for
    more than one year.

    Returns (quarterly, periods). n_emp is person-months in the quarter;
    mean_monthly is the mean monthly head count in the period.
    """
    fq = expo.set_index("employer_id")["fq"]
    qparts, eparts, months = [], [], {name: set() for name, _, _ in PERIODS}
    for src, sexed in ((counts, False), (sexc, True)):
        if src is None:
            continue
        yr = src["year_month"].astype(str).str.slice(0, 4)
        for y in sorted(yr.unique()):
            d = src[(yr == y) & src["employer_id"].isin(employers)
                    & src["age_group"].astype(str).isin(LEVEL_BANDS)]
            if d.empty:
                continue
            d = pd.DataFrame({
                "employer_id": d["employer_id"].to_numpy(),
                "ym": d["year_month"].astype(str).to_numpy(),
                "band": d["age_group"].astype(str).map(LEVEL_BANDS).to_numpy(),
                "gender": (d["gender"].astype(str).str.strip()
                           .map({"1": "men", "2": "women"}).to_numpy()
                           if sexed else "all"),
                "n_emp": d["n_emp"].to_numpy()})
            d["fq"] = d["employer_id"].map(fq)
            d = d[d["fq"].notna() & d["gender"].notna()]
            d["quarter"] = quarter_label(d["ym"])
            d["period"] = ""
            for name, lo, hi in PERIODS:
                m = (d["ym"] >= lo) & (d["ym"] <= hi)
                d.loc[m, "period"] = name
                if not sexed:
                    months[name] |= set(d.loc[m, "ym"].unique())
            # the fine bands, and the pooled older band counted on its own
            for frame in (d, d[d["band"].isin(["31-49", "50-69"])].assign(band="31-69")):
                if frame.empty:
                    continue
                qparts.append(
                    frame.groupby(["quarter", "band", "gender", "fq"], observed=True)
                    .agg(n_emp=("n_emp", "sum"), n_employers=("employer_id", "nunique"))
                    .reset_index())
                w = frame[frame["period"] != ""]
                eparts.append(
                    w.groupby(["employer_id", "period", "band", "gender", "fq"],
                              observed=True)["n_emp"].sum().reset_index())
            del d
            gc.collect()
    if not qparts:
        raise RuntimeError("no counts on the headline panel's employers")
    q = _groups(pd.concat(qparts, ignore_index=True), ["quarter", "band", "gender"])
    q = floor_firms(q, "n_employers", ["n_emp"])
    q = q[["quarter", "band", "group", "gender", "n_emp", "n_employers"]]
    q = q.sort_values(["gender", "band", "group", "quarter"]).reset_index(drop=True)
    q.to_csv(OUT / "levels_quarterly.csv", index=False)

    e = (pd.concat(eparts, ignore_index=True)
         .groupby(["employer_id", "period", "band", "gender", "fq"], observed=True)
         ["n_emp"].sum().reset_index())
    g = (e.groupby(["period", "band", "gender", "fq"], observed=True)
         .agg(n_emp=("n_emp", "sum"), n_employers=("employer_id", "nunique"))
         .reset_index())
    del e
    gc.collect()
    p = _groups(g, ["period", "band", "gender"])
    span = {name: (lo, hi) for name, lo, hi in PERIODS}
    p["from"] = p["period"].map(lambda k: span[k][0])
    p["to"] = p["period"].map(lambda k: span[k][1])
    p["n_months"] = p["period"].map(lambda k: len(months[k]))
    p["mean_monthly"] = p["n_emp"] / p["n_months"].clip(lower=1)
    p = floor_firms(p, "n_employers", ["n_emp", "mean_monthly"])
    order = {name: i for i, (name, _, _) in enumerate(PERIODS)}
    p = (p.assign(_o=p["period"].map(order))
         .sort_values(["gender", "band", "group", "_o"]).drop(columns="_o"))
    p = p[["period", "from", "to", "n_months", "band", "group", "gender",
           "n_emp", "mean_monthly", "n_employers"]].reset_index(drop=True)
    p.to_csv(OUT / "levels_periods.csv", index=False)
    print(f"  L: {len(q)} quarterly cells and {len(p)} period cells written")
    return q, p


def level_lines(p: pd.DataFrame) -> list:
    """Later against interim, and later against reference, per cent change
    in mean monthly head count, top quartile | rest, both sexes."""
    L = []
    s = p[p["gender"] == "all"].set_index(["period", "band", "group"])["mean_monthly"]
    for a, b_ in (("later", "interim"), ("later", "reference"), ("interim", "2019")):
        L.append(f"  {a} against {b_}, per cent change in mean monthly head count (top | rest):")
        for band in ("22-25", "26-30", "31-49", "50-69", "31-69"):
            vals = []
            for grp in ("top", "rest"):
                try:
                    x, y = float(s[(a, band, grp)]), float(s[(b_, band, grp)])
                    vals.append(f"{100 * (x / y - 1):+6.1f}")
                except (KeyError, ZeroDivisionError, ValueError):
                    vals.append("   n/a")
            L.append(f"    {band:<6} {vals[0]} | {vals[1]}")
    return L


# ----------------------------------------------------------------------
# G: the pooled gate, and the window beside it
# ----------------------------------------------------------------------

def eq2_fit(counts, expo, band, tag, s61, s78, j47) -> tuple:
    """Equation (2) on the stock at one young band; (rows, n_firms)."""
    skel = s61.build_skeleton(counts, band, j47)
    if skel.empty:
        raise RuntimeError(f"the panel at {band} is empty")
    b = s78.with_exposure(skel, expo)
    del skel
    gc.collect()
    if b.empty:
        raise RuntimeError(f"no exposure on the panel at {band}")
    months = sorted(b["year_month"].astype(str).unique())
    if months[0] > "2021-01" or months[-1] < PANEL_END:
        raise RuntimeError(f"the panel runs {months[0]} to {months[-1]} and "
                           f"cannot carry Equation (2)'s periods")
    n = int(b["employer_id"].nunique())
    b, terms = s78.eq2_terms(b)
    g, v = fit(b, tag, terms, j47.FES)
    del b
    gc.collect()
    if g is None:
        return [], n
    n_obs = n_obs_of(g)
    rows = []
    for name, w in (("post", {POST: 1}), ("interim", {INTERIM: 1}),
                    ("rb", {RB: 1}), ("tau", {POST: 1, INTERIM: -1}),
                    ("later_vs_reference", {RB: 1, POST: 1}),
                    ("interim_vs_reference", {RB: 1, INTERIM: 1})):
        c, s = lincomb(g, v, w)
        rows.append({"young_band": band, "quantity": name, "coef": c, "se": s,
                     "t": tstat(c, s), "n_obs": n_obs, "n_firms": n})
    return rows, n


def pooled_gate(counts21, expo, s61, s78, j47) -> list:
    print(f"\n  G. THE POOLED GATE at {BAND}:")
    rows, _ = eq2_fit(counts21, expo, BAND, "gate_22_25", s61, s78, j47)
    for r in rows:
        r["score"] = "published (incumbents 31-69)"
    pd.DataFrame(rows).to_csv(OUT / "gate_pooled.csv", index=False)
    if not rows:
        raise GateFailed("the pooled gate fit did not return")
    d = {r["quantity"]: (r["coef"], r["se"]) for r in rows}
    bad = gate_check(BAND, {"post": d["post"], "tau": d["tau"]}, GATE)
    if bad:
        raise GateFailed("; ".join(bad))
    print(f"  THE POOLED GATE PASSES: tau {d['tau'][0]:+.4f} ({d['tau'][1]:.4f}); "
          f"later against the months before the rate rise "
          f"{d['later_vs_reference'][0]:+.4f} ({d['later_vs_reference'][1]:.4f}), "
          f"published {WINDOW_PUBLISHED[0]:+.3f} ({WINDOW_PUBLISHED[1]:.3f})")
    return rows


# ----------------------------------------------------------------------
# Y: the exposure score with the young included
# ----------------------------------------------------------------------

def young_inclusive(built: dict, s82) -> tuple:
    """
    The employer score from ALL 2019 workers aged 22 to 69, everything
    else as published. ECONOMIC POINT: Reviewer 1 notes the published
    score reads an employer through its older workforce, whose occupations
    may differ from its young workers'. Holding the employers, the floor
    and the quartile weights fixed, this changes one thing: whose 2019
    occupations enter the mean.

    The cascade cache already holds every age band (47L's population is
    22 to 69), so no pull is needed. The three-digit book is the
    published one and is not rebuilt.

    Returns (score on the common employers, coverage table, transition
    table, facts for the summary).
    """
    casc, daioe, book = built["casc"], built["daioe"], built["book"]
    main, nfloor = built["exposure"], built["nfloor"]
    b = casc.copy()
    b["source_year"] = b["source_year"].astype(str)
    # ZF: type coercion of a count or key, not a panel fill: the key is filtered IS NOT NULL or n > 0 and a null count means no record on this row.
    b["n"] = pd.to_numeric(b["n"], errors="coerce").fillna(0).astype(int)
    b = b[(b["n"] > 0) & b["age_group"].notna()
          & b["age_group"].astype(str).isin(list(LEVEL_BANDS))]
    allw = s82.classify_codes(b, daioe, book)
    del b
    gc.collect()

    # code coverage by age band, national (the reason the published score
    # stops at 31: how much worse are the young coded?)
    years = [str(y) for y in s82.ARM_YEARS[s82.MAIN_ARM]]
    usable = (allw["has3"] == 1) & allw["source_year"].isin(years)
    cov = (allw.assign(n_scored=allw["n"] * usable,
                       n_2019=allw["n"] * (usable & (allw["source_year"] == "2019")))
           .groupby(allw["age_group"].astype(str))
           .agg(n_workers=("n", "sum"), n_scored=("n_scored", "sum"),
                n_scored_2019=("n_2019", "sum")).reset_index())
    cov["share_scored"] = cov["n_scored"] / cov["n_workers"].clip(lower=1)
    cov["share_scored_from_2019"] = cov["n_scored_2019"] / cov["n_workers"].clip(lower=1)
    cov.to_csv(OUT / "young_coverage.csv", index=False)

    common = set(main["employer_id"])
    y = s82.occ_route_exposure(allw[allw["employer_id"].isin(common)], nfloor)
    drain(s82, "82")
    lost = common - set(y["employer_id"])
    if lost:
        raise RuntimeError(f"{len(lost):,} published employers are not scored "
                           f"with the young included, which cannot happen "
                           f"when the incumbents are a subset of all workers")
    m = main[["employer_id", "fq", "mix", "n"]].merge(
        y[["employer_id", "fq", "mix"]], on="employer_id", suffixes=("_pub", "_all"))
    rho = float(m["mix_pub"].rank().corr(m["mix_all"].rank()))
    tr = (m.groupby(["fq_pub", "fq_all"], observed=True)
          .agg(n_employers=("employer_id", "nunique"), incumbent_months=("n", "sum"))
          .reset_index())
    tr["share_of_incumbent_months"] = tr["incumbent_months"] / tr["incumbent_months"].sum()
    if ((tr["n_employers"] > 0) & (tr["n_employers"] < FLOOR)).any():
        # A blanked cell in a four-by-four table is recoverable from the row
        # and column totals, so the whole table is collapsed instead.
        m2 = m.assign(fq_pub=np.where(m["fq_pub"] == 4, "top", "rest"),
                      fq_all=np.where(m["fq_all"] == 4, "top", "rest"))
        tr = (m2.groupby(["fq_pub", "fq_all"], observed=True)
              .agg(n_employers=("employer_id", "nunique"), incumbent_months=("n", "sum"))
              .reset_index())
        tr["share_of_incumbent_months"] = tr["incumbent_months"] / tr["incumbent_months"].sum()
        NOTES.append("Y: a quartile-by-quartile cell rested on fewer than five "
                     "employers, so the transition table is top quartile against rest")
        tr = floor_firms(tr, "n_employers", ["incumbent_months", "share_of_incumbent_months"])
    tr.to_csv(OUT / "young_transition.csv", index=False)
    top_pub, top_all = m["fq_pub"] == 4, m["fq_all"] == 4
    facts = {"n_employers": len(m), "spearman": rho,
             "same_quartile": float((m["fq_pub"] == m["fq_all"]).mean()),
             "top_stays_top": float((top_pub & top_all).sum() / max(top_pub.sum(), 1)),
             "top_all_new": float((top_all & ~top_pub).sum() / max(top_all.sum(), 1)),
             "n_top_pub": int(top_pub.sum()), "n_top_all": int(top_all.sum())}
    print(f"  Y: {len(m):,} employers scored both ways; Spearman {rho:.3f}; "
          f"{facts['same_quartile']:.1%} in the same quartile; "
          f"{facts['top_stays_top']:.1%} of the published top quartile stays top")
    return y, cov, tr, facts


def part_y(counts21, built, gate_rows, s61, s78, s82, j47) -> tuple:
    print("\n  Y. THE EXPOSURE SCORE WITH THE YOUNG INCLUDED:")
    y, cov, tr, facts = young_inclusive(built, s82)
    rows = [dict(r) for r in gate_rows]             # the published score at 22-25
    for band in BANDS_Y:
        try:
            got, _ = eq2_fit(counts21, y, band, f"young_incl_{band.replace('-', '_')}",
                             s61, s78, j47)
        except BaseException as ex:
            print(f"    {band} FAILED: {type(ex).__name__}: {ex}")
            traceback.print_exc()
            FAILURES.append(f"Y/{band}")
            got = []
        for r in got:
            r["score"] = "all 2019 workers 22-69"
        rows += got
        pd.DataFrame(rows).to_csv(OUT / "young_exposure.csv", index=False)
    return rows, cov, facts


# ----------------------------------------------------------------------
# M, X: monetary-policy sensitivity beside AI exposure (Reviewer 1)
# ----------------------------------------------------------------------

def wquartile(values: np.ndarray, weights: np.ndarray) -> np.ndarray:
    """Quartile 1 to 4 with cut points weighted as 82 weights them, so the
    top quartile holds a quarter of incumbent employment."""
    o = np.argsort(values, kind="stable")
    v, w = values[o], weights[o]
    cum = np.cumsum(w) / w.sum()
    cuts = [float(v[np.searchsorted(cum, q, side="left")]) for q in (0.25, 0.5, 0.75)]
    return np.searchsorted(np.asarray(cuts), values, side="right") + 1


def monetary_score(built: dict, s82) -> tuple:
    """
    The employer's monetary-policy sensitivity, built exactly as its AI
    exposure: the head-count-weighted mean, over its incumbents aged 31 to
    69 in November 2019, of a score attached to their three-digit
    occupation. The score is the two-year cumulative response of the
    occupation group's unemployment rate to a monetary tightening in Zens,
    Böck and Zörner (2020), the measure Brynjolfsson et al. use.

    ECONOMIC POINT. If the young-to-older ratio fell at AI-exposed employers
    because those employers are the ones a rate rise hits, with a lag, then
    an employer's monetary sensitivity should take the effect when it enters
    beside exposure, interacted with age and period in the same way. It is a
    coarse proxy (US, 32 groups, all ages) and a null does not clear
    monetary policy; the paper says so.

    Returns (employer table with fq, mq, mhigh, mhigh_alt, mz; facts).
    """
    import hashlib
    path = Path(mc.SHARE) / ZENS_FILE
    if not path.exists():
        raise RuntimeError(f"{path} is not on the share: upload {ZENS_FILE} to the "
                           f"project's input folder")
    sha = hashlib.sha256(path.read_bytes()).hexdigest()
    if ZENS_SHA256 and sha != ZENS_SHA256:
        raise RuntimeError(f"{ZENS_FILE} has SHA-256 {sha[:16]}..., not the file "
                           f"this script was written for ({ZENS_SHA256[:16]}...)")
    z = pd.read_stata(path)
    z["ssyk3"] = z["ssyk3"].astype(str).str.strip().str.zfill(3)
    for c in (ZENS_MAIN, ZENS_ALT):
        if c not in z.columns or z[c].isna().any():
            raise RuntimeError(f"{ZENS_FILE}: column {c} missing or incomplete")
    if z["ssyk3"].duplicated().any():
        raise RuntimeError(f"{ZENS_FILE}: a three-digit code appears twice")
    expo, inc = built["exposure"], built["inc"]
    years = [str(y) for y in s82.ARM_YEARS[s82.MAIN_ARM]]
    u = inc[inc["source_year"].astype(str).isin(years) & (inc["has3"] == 1)]
    tot = u.groupby("employer_id", observed=True)["n"].sum().rename("n_inc")
    u = u.merge(z[["ssyk3", ZENS_MAIN, ZENS_ALT]], on="ssyk3", how="inner")
    if u.empty:
        raise RuntimeError("no incumbent occupation matches the sensitivity file")
    g = (u.assign(a=u[ZENS_MAIN] * u["n"], b=u[ZENS_ALT] * u["n"])
         .groupby("employer_id", observed=True)
         .agg(a=("a", "sum"), b=("b", "sum"), n_m=("n", "sum")).reset_index())
    # Rounded so that employers with the same occupational mix get the same
    # score to the last digit: a ratio of sums differs in the sixteenth
    # decimal with the order of summation, and a quartile cut must not fall
    # between two such values.
    g["m"], g["m_alt"] = (g["a"] / g["n_m"]).round(10), (g["b"] / g["n_m"]).round(10)
    e = expo[["employer_id", "fq", "mix", "n", "n_nov"]].merge(
        g[["employer_id", "m", "m_alt", "n_m"]], on="employer_id", how="inner")
    e = e.merge(tot, on="employer_id", how="left")
    w = e["n"].to_numpy(float)
    e["mq"] = wquartile(e["m"].to_numpy(float), w)
    e["mhigh"] = (e["mq"] == 4).astype(int)
    e["mhigh_alt"] = (wquartile(e["m_alt"].to_numpy(float), w) == 4).astype(int)
    mu = float(np.average(e["m"], weights=w))
    sd = float(np.sqrt(np.average((e["m"] - mu) ** 2, weights=w)))
    e["mz"] = (e["m"] - mu) / sd
    top = e["fq"] == 4
    facts = {"n_scored": len(e), "n_exposure": len(expo),
             # of ALL the employer's November 2019 incumbents, coded or not
             "coverage": float((e["n_m"] / e["n_nov"].clip(lower=1)).median()),
             # ties in the score can push more than a quarter above the cut
             "share_top_m": float(e.loc[e["mhigh"] == 1, "n"].sum() / e["n"].sum()),
             "spearman": float(e["mix"].rank().corr(e["m"].rank())),
             "pearson_weighted": float(np.cov(e["mix"], e["m"], aweights=w)[0, 1]
                                       / np.sqrt(np.cov(e["mix"], e["mix"], aweights=w)[0, 1]
                                                 * np.cov(e["m"], e["m"], aweights=w)[0, 1])),
             "top_ai_also_top_m": float((top & (e["mhigh"] == 1)).sum() / max(top.sum(), 1)),
             "mean_m_top_ai": float(np.average(e.loc[top, "m"], weights=e.loc[top, "n"])),
             "mean_m_rest": float(np.average(e.loc[~top, "m"], weights=e.loc[~top, "n"])),
             "alt_agrees": float((e["mhigh"] == e["mhigh_alt"]).mean())}
    x = (e.assign(ai=np.where(top, "top", "rest"), m_=np.where(e["mhigh"] == 1, "top", "rest"))
         .groupby(["ai", "m_"]).agg(n_employers=("employer_id", "nunique"),
                                    incumbent_months=("n", "sum")).reset_index()
         .rename(columns={"ai": "ai_exposure", "m_": "monetary_sensitivity"}))
    x = floor_firms(x, "n_employers", ["incumbent_months"])
    x.to_csv(OUT / "monetary_crosstab.csv", index=False)
    print(f"  M: {len(e):,} of {len(expo):,} scored employers carry a monetary score; "
          f"Spearman with AI exposure {facts['spearman']:+.3f}; "
          f"{facts['top_ai_also_top_m']:.1%} of the top AI quartile is also top monetary")
    return e[["employer_id", "fq", "mq", "mhigh", "mhigh_alt", "mz"]], facts


M_QUANT = (("post", {"post": 1}), ("interim", {"interim": 1}), ("rb", {"rb": 1}),
           ("tau", {"post": 1, "interim": -1}), ("later_vs_reference", {"rb": 1, "post": 1}))


def eq2_with_monetary(counts21, ms, band, mcol, tag, s61, s78, j47) -> list:
    """Equation (2) with a second indicator: every period and calendar term
    once for AI exposure and once for monetary sensitivity (78's own
    two-indicator form, used before for the skill cut)."""
    skel = s61.build_skeleton(counts21, band, j47)
    b = skel.merge(ms[["employer_id", "fq", mcol]], on="employer_id", how="inner")
    del skel
    gc.collect()
    if b.empty:
        raise RuntimeError(f"no monetary score on the panel at {band}")
    b["high"] = (b["fq"] == 4).astype(int)
    n = int(b["employer_id"].nunique())
    b, t1 = s78.eq2_terms(b)
    b, t2 = s78.eq2_terms(b, high_col=mcol, suffix="_m")
    g, v = fit(b, tag, t1 + t2, j47.FES)
    del b
    gc.collect()
    if g is None:
        return []
    rows = []
    for who, sfx in (("AI exposure", ""), ("monetary sensitivity", "_m")):
        for name, w in M_QUANT:
            c, s = lincomb(g, v, {f"{k}_x_high{sfx}_x_young": wk for k, wk in w.items()})
            rows.append({"young_band": band, "monetary_measure": mcol, "indicator": who,
                         "quantity": name, "coef": c, "se": s, "t": tstat(c, s),
                         "n_obs": n_obs_of(g), "n_firms": n})
    return rows


def eq2_monthly_monetary(counts21, ms, band, s61, s78, j47) -> list:
    """
    Equation (2) for AI exposure, with the monetary score entered FLEXIBLY:
    the continuous score x Young x one indicator per month (January 2021
    omitted). ECONOMIC POINT: monetary transmission is gradual, and the
    Riksbank went on raising its rate until September 2023, so three period
    steps are a restrictive shape for it. Here the monetary score may take
    any path over the 54 months; what is left for AI exposure is what that
    path cannot absorb. The monetary score is a nuisance control in this
    fit, so it enters continuously and without its own seasonal terms
    (the monthly slopes span them).

    The monetary contrast reported is the mean monthly slope over the later
    period minus the mean over the interim period, the analogue of tau.
    """
    skel = s61.build_skeleton(counts21, band, j47)
    b = skel.merge(ms[["employer_id", "fq", "mz"]], on="employer_id", how="inner")
    del skel
    gc.collect()
    if b.empty:
        raise RuntimeError(f"no monetary score on the panel at {band}")
    b["high"] = (b["fq"] == 4).astype(int)
    n = int(b["employer_id"].nunique())
    b, t1 = s78.eq2_terms(b)
    ym = b["year_month"].astype(str)
    months = sorted(ym.unique())
    my = (b["mz"] * b["young"]).astype("float32")
    t2 = []
    for m_ in months[1:]:
        col = f"mm_{m_.replace('-', '_')}_x_mz_x_young"
        b[col] = np.where(ym == m_, my, np.float32(0.0)).astype("float32")
        t2.append(col)
    g, v = fit(b, f"monetary_monthly_{band.replace('-', '_')}", t1 + t2, j47.FES)
    del b
    gc.collect()
    if g is None:
        return []
    rows = []
    for name, w in M_QUANT:
        c, s = lincomb(g, v, {f"{k}_x_high_x_young": wk for k, wk in w.items()})
        rows.append({"young_band": band, "monetary_measure": "mz_monthly",
                     "indicator": "AI exposure", "quantity": name, "coef": c, "se": s,
                     "t": tstat(c, s), "n_obs": n_obs_of(g), "n_firms": n})
    col = lambda m_: f"mm_{m_.replace('-', '_')}_x_mz_x_young"           # noqa: E731
    later = [m_ for m_ in months[1:] if m_ >= POST_FROM]
    interim = [m_ for m_ in months[1:] if mc.CHATGPT_YM <= m_ < POST_FROM]
    tight = [m_ for m_ in months[1:] if mc.RIKSBANK_YM <= m_ < mc.CHATGPT_YM]
    for name, pos, neg in (("tau", later, interim), ("later_vs_reference", later, []),
                           ("interim", interim, []), ("rb", tight, [])):
        w = {col(m_): 1.0 / len(pos) for m_ in pos}
        for m_ in neg:
            w[col(m_)] = w.get(col(m_), 0.0) - 1.0 / len(neg)
        c, s = lincomb(g, v, w)
        rows.append({"young_band": band, "monetary_measure": "mz_monthly",
                     "indicator": "monetary sensitivity", "quantity": name, "coef": c,
                     "se": s, "t": tstat(c, s), "n_obs": n_obs_of(g), "n_firms": n})
    return rows


def eq2_industry_monetary(counts21, ms, band, s61, s78, j47) -> list:
    """
    The two controls TOGETHER: three-digit industry by age band by month
    effects (script 80's specification, which the paper already reports)
    with and without the continuous monetary terms, on the same employers.
    ECONOMIC POINT: each control alone leaving the estimate in place does
    not show that both together do; and the monetary score may largely be
    industry. Holding the industry effects fixed, the movement from the
    first fit to the second is what the monetary score adds.

    Reads the industry key from the cache ONLY; it is not rebuilt here.
    """
    key_file = CACHE / "I_industry_key.parquet"
    key = mc.read_cache(key_file, require=["employer_id", "ind3", "source"])
    if key is None:
        raise RuntimeError("I_industry_key.parquet is not on the share; the joint "
                           "industry specification is skipped (no SQL in this run)")
    s73 = _mod("73_industry_and_credit.py", "s73")
    kmap = dict(zip(s73.norm_id(key["employer_id"]), key["ind3"].astype(str)))
    skel = s61.build_skeleton(counts21, band, j47)
    b = skel.merge(ms[["employer_id", "fq", "mz"]], on="employer_id", how="inner")
    del skel
    gc.collect()
    emp_u = b["employer_id"].drop_duplicates()
    code = s73.norm_id(emp_u).map(kmap)
    lut = pd.Series(pd.factorize(code)[0], index=emp_u.to_numpy())
    b["ind_code"] = b["employer_id"].map(lut).astype("int64")
    n_all = int(len(emp_u))
    b = b[b["ind_code"] >= 0].copy()
    if b.empty:
        raise RuntimeError("no employer on the panel carries an industry code")
    n = int(b["employer_id"].nunique())
    NOTES.append(f"M/industry {band}: {n:,} of {n_all:,} employers carry a three-digit "
                 f"industry code and form the sample of both fits; "
                 f"{int(b['ind_code'].nunique()):,} industries")
    b["high"] = (b["fq"] == 4).astype(int)
    ic = b["ind_code"].to_numpy(dtype="int64")
    ac = pd.factorize(b["age_group"], sort=False)[0].astype("int64")
    tc = pd.factorize(b["year_month"], sort=False)[0].astype("int64")
    b["fe_ind_age_t"] = (ic * (int(ac.max()) + 1) + ac) * (int(tc.max()) + 1) + tc
    # month-by-age is nested in industry-by-age-by-month and is dropped, as
    # scripts 73, 78, 79 and 80 drop it: the same model with one effect fewer
    fes = tuple(f for f in j47.FES if f != "fe_t_age") + ("fe_ind_age_t",)
    b, t1 = s78.eq2_terms(b)
    b, t2 = s78.eq2_terms(b, high_col="mz", suffix="_m")
    rows, tag = [], band.replace("-", "_")
    for label, terms in (("industry_fe", t1), ("industry_fe_mz", t1 + t2)):
        g, v = fit(b, f"monetary_{label}_{tag}", terms, fes)
        if g is None:
            continue
        for who, sfx in (("AI exposure", ""), ("monetary sensitivity", "_m")):
            if sfx and label == "industry_fe":
                continue
            for name, w in M_QUANT:
                c, s = lincomb(g, v, {f"{k}_x_high{sfx}_x_young": wk for k, wk in w.items()})
                rows.append({"young_band": band, "monetary_measure": label, "indicator": who,
                             "quantity": name, "coef": c, "se": s, "t": tstat(c, s),
                             "n_obs": n_obs_of(g), "n_firms": n})
    return rows


def part_m(counts21, built, gate_rows, s61, s78, s82, j47) -> tuple:
    print("\n  M. MONETARY-POLICY SENSITIVITY BESIDE AI EXPOSURE:")
    ms, facts = monetary_score(built, s82)
    rows = []
    # the baseline on the SAME employers: the gate's fit if every scored
    # employer has a monetary score, a refit on the common employers if not
    if facts["n_scored"] == facts["n_exposure"] and gate_rows:
        for r in gate_rows:
            rows.append({"young_band": r["young_band"], "monetary_measure": "none",
                         "indicator": "AI exposure", **{k: r[k] for k in
                         ("quantity", "coef", "se", "t", "n_obs", "n_firms")}})
        NOTES.append("M: every scored employer has a monetary score, so the baseline "
                     "is the gate's fit")
    else:
        NOTES.append(f"M: {facts['n_exposure'] - facts['n_scored']:,} scored employers have "
                     f"no monetary score; the baseline is refitted on the common employers")
        try:
            base, _ = eq2_fit(counts21, ms, BAND, "monetary_base_22_25", s61, s78, j47)
            for r in base:
                rows.append({"young_band": r["young_band"], "monetary_measure": "none",
                             "indicator": "AI exposure", **{k: r[k] for k in
                             ("quantity", "coef", "se", "t", "n_obs", "n_firms")}})
        except BaseException as ex:
            print(f"    baseline FAILED: {type(ex).__name__}: {ex}")
            FAILURES.append("M/baseline")
    # In order of importance, so that a lane cut short has the main one:
    # the continuous score in period steps (primary), the same with a free
    # monthly path, both controls together, then the top-quartile indicator.
    jobs = [("mz", lambda: eq2_with_monetary(counts21, ms, BAND, "mz", "monetary_mz_22_25",
                                             s61, s78, j47)),
            ("mz_monthly", lambda: eq2_monthly_monetary(counts21, ms, BAND, s61, s78, j47)),
            ("industry", lambda: eq2_industry_monetary(counts21, ms, BAND, s61, s78, j47)),
            ("mhigh", lambda: eq2_with_monetary(counts21, ms, BAND, "mhigh",
                                                "monetary_mhigh_22_25", s61, s78, j47)),
            ("mz 26-30", lambda: eq2_with_monetary(counts21, ms, "26-30", "mz",
                                                   "monetary_mz_26_30", s61, s78, j47))]
    for label, job in jobs:
        try:
            rows += job()
        except BaseException as ex:
            print(f"    {label} FAILED: {type(ex).__name__}: {ex}")
            traceback.print_exc()
            FAILURES.append(f"M/{label}: {str(ex)[:120]}")
        pd.DataFrame(rows).to_csv(OUT / "monetary.csv", index=False)
    return rows, facts, ms


def part_x(sexc21, ms, s67, s78, j47) -> list:
    """The sex specification with monetary sensitivity beside exposure:
    every period and calendar term on the three term sets, twice. The
    monetary score enters continuously (standardised), as in the primary
    pooled fit."""
    print("\n  X. THE FEMALE DIFFERENTIAL WITH MONETARY SENSITIVITY IN:")
    skel = s67.build_skeleton_sex(sexc21, BAND, j47, "n_emp")
    b = skel.merge(ms[["employer_id", "fq", "mz"]], on="employer_id", how="inner")
    del skel
    gc.collect()
    if b.empty:
        raise RuntimeError("no monetary score on the sex panel")
    b["high"] = (b["fq"] == 4).astype(int)
    n = int(b["employer_id"].nunique())
    b, t1 = s78.gender_eq2_terms(b)
    ym = b["year_month"].astype(str)
    q = ((ym.str.slice(5, 7).astype(int) - 1) // 3) + 1
    post_any = ym >= mc.CHATGPT_YM
    periods = {"rb": (ym >= mc.RIKSBANK_YM), "interim": post_any & (ym < POST_FROM),
               "post": ym >= POST_FROM, "q1": q == 1, "q2": q == 2, "q3": q == 3}
    my, mf = b["mz"] * b["young"], b["mz"] * b["female"]
    t2 = []
    for k, ind in periods.items():
        ind = ind.astype(int)
        for name, x in ((f"{k}_x_high_m_x_young", my), (f"{k}_x_high_m_x_female", mf),
                        (f"{k}_x_high_m_x_young_x_female", my * b["female"])):
            b[name] = (ind * x).astype("float32")      # the score is continuous
            t2.append(name)
    g, v = fit(b, "sex_monetary_22_25", t1 + t2, j47.FES)
    del b
    gc.collect()
    if g is None:
        return []
    rows = []
    for who, sfx in (("AI exposure", ""), ("monetary sensitivity", "_m")):
        for grp, add in (("young men", [""]), ("young women", ["", "_x_female"]),
                         ("women minus men", ["_x_female"])):
            for name, w in M_QUANT:
                weights = {f"{k}_x_high{sfx}_x_young{a}": wk for k, wk in w.items() for a in add}
                c, s = lincomb(g, v, weights)
                rows.append({"indicator": who, "group": grp, "quantity": name, "coef": c,
                             "se": s, "t": tstat(c, s), "n_obs": n_obs_of(g), "n_firms": n})
    pd.DataFrame(rows).to_csv(OUT / "monetary_sex.csv", index=False)
    return rows


# ----------------------------------------------------------------------
# E: where the young work, employers of 2019 against later entrants
# ----------------------------------------------------------------------

def entrants(counts: pd.DataFrame, expo: pd.DataFrame) -> pd.DataFrame:
    """
    Yearly person-months of the young and the older at (a) the employers the
    design scores, by quartile, (b) employers present in 2019 that it does
    not score, and (c) employers that first appear after 2019. "First
    appear" means: an organisation number with no worker aged 22 to 69 in
    any month of 2019. A re-registered employer therefore counts as an
    entrant, so the entrant share is an upper bound on true entry.

    ECONOMIC POINT (a co-author's question). The design follows employers
    that existed in 2019. If young workers increasingly start at employers
    founded later, a fall in the young at old employers is partly a move,
    not a loss. This shows how large that margin is. It cannot say how
    AI-exposed the entrants are: they have no 2019 workforce to score.
    """
    fq = expo.set_index("employer_id")["fq"]
    yr = counts["year_month"].astype(str).str.slice(0, 4)
    in2019 = set(counts.loc[yr == "2019", "employer_id"].unique())
    parts = []
    for y in sorted(yr.unique()):
        d = counts[(yr == y) & counts["age_group"].astype(str).isin(LEVEL_BANDS)]
        band = d["age_group"].astype(str).map(LEVEL_BANDS).replace(
            {"31-49": "31-69", "50-69": "31-69"})
        q_ = d["employer_id"].map(fq)
        # ZF: a label or covariate, not a count: zero is the stated category for rows the rule does not apply to.
        cls = np.where(q_.notna(), "scored Q" + q_.fillna(0).astype(int).astype(str),
                       np.where(d["employer_id"].isin(in2019), "in 2019, not scored",
                                "entered after 2019"))
        g = (pd.DataFrame({"employer_id": d["employer_id"].to_numpy(), "band": band.to_numpy(),
                           "employer_class": cls, "n_emp": d["n_emp"].to_numpy()})
             .groupby(["band", "employer_class"], observed=True)
             .agg(n_emp=("n_emp", "sum"), n_employers=("employer_id", "nunique")).reset_index())
        g["year"] = y
        g["n_months"] = d["year_month"].astype(str).nunique()
        parts.append(g)
    out = pd.concat(parts, ignore_index=True)
    out["share_of_band"] = out["n_emp"] / out.groupby(["year", "band"])["n_emp"].transform("sum")
    out = floor_firms(out, "n_employers", ["n_emp", "share_of_band"])
    out = out[["year", "n_months", "band", "employer_class", "n_emp", "share_of_band",
               "n_employers"]].sort_values(["band", "employer_class", "year"])
    out.to_csv(OUT / "entrants_yearly.csv", index=False)
    return out


# ----------------------------------------------------------------------
# H: the sex gate, and women, men and the differential on both comparisons
# ----------------------------------------------------------------------

def sex_gate(sexc21, expo, s67, s78, j47) -> list:
    print(f"\n  H. THE SEX {'GATE' if BAND == '22-25' else 'SPECIFICATION'} at {BAND}:")
    skel = s67.build_skeleton_sex(sexc21, BAND, j47, "n_emp")
    b = s78.with_exposure(skel, expo)
    del skel
    gc.collect()
    if b.empty:
        raise GateFailed("the sex gate's panel is empty")
    n = int(b["employer_id"].nunique())
    b, terms = s78.gender_eq2_terms(b)
    g, v = fit(b, f"sex_gate_{BAND_TAG}", terms, j47.FES)
    del b
    gc.collect()
    if g is None:
        raise GateFailed("the sex gate fit did not return")
    n_obs = n_obs_of(g)
    F = "_x_female"
    who = {"young men": lambda t: {t: 1},
           "young women": lambda t: {t: 1, t + F: 1},
           "women minus men": lambda t: {t + F: 1}}
    rows = []
    for name, w in who.items():
        for qty, combo in (("post", [(POST, 1)]), ("interim", [(INTERIM, 1)]),
                           ("tau", [(POST, 1), (INTERIM, -1)]),
                           ("later_vs_reference", [(RB, 1), (POST, 1)])):
            weights = {}
            for term, sign in combo:
                for k, wk in w(term).items():
                    weights[k] = weights.get(k, 0) + sign * wk
            c, s = lincomb(g, v, weights)
            rows.append({"group": name, "quantity": qty, "coef": c, "se": s,
                         "t": tstat(c, s), "n_obs": n_obs, "n_firms": n})
    pd.DataFrame(rows).to_csv(OUT / "gate_sex.csv", index=False)
    d = {(r["group"], r["quantity"]): (r["coef"], r["se"]) for r in rows}
    if BAND != "22-25":
        NOTES.append(f"part H at {BAND}: no published sex row to gate against; reported, not gated")
        print(f"  SEX SPECIFICATION at {BAND}: differential tau "
              f"{d[('women minus men', 'tau')][0]:+.4f} ({d[('women minus men', 'tau')][1]:.4f})")
        return rows
    bad = gate_check("female differential",
                     {"post": d[("women minus men", "post")],
                      "tau": d[("women minus men", "tau")]}, SEX_GATE)
    if bad:
        raise GateFailed("; ".join(bad))
    print(f"  THE SEX GATE PASSES: differential tau "
          f"{d[('women minus men', 'tau')][0]:+.4f} "
          f"({d[('women minus men', 'tau')][1]:.4f})")
    return rows


# ----------------------------------------------------------------------
# F: the female path from 2019Q1 to 2025Q2
# ----------------------------------------------------------------------

def three(b: pd.DataFrame, name: str, ind: pd.Series) -> list:
    """ind x High x Young, x High x Female, x High x Young x Female (107's).
    Stored as one-byte integers: seventy-five eight-byte columns on a panel
    of this size would be tens of gigabytes before R has read a row."""
    hy = b["high"] * b["young"]
    b[f"{name}_x_high_x_young"] = (ind * hy).astype("int8")
    b[f"{name}_x_high_x_female"] = (ind * b["high"] * b["female"]).astype("int8")
    b[f"{name}_x_high_x_young_x_female"] = (ind * hy * b["female"]).astype("int8")
    return [f"{name}_x_high_x_young", f"{name}_x_high_x_female",
            f"{name}_x_high_x_young_x_female"]


SETS = {"hy": "_x_high_x_young", "hf": "_x_high_x_female",
        "hyf": "_x_high_x_young_x_female"}
# The two time grids of the path. Each has its own omitted period and both
# read against the same part of the base year, 2019.
FREQS = {"halfyear": ("2022H1", "female_path_halfyear"),
         "quarter": (REF_QUARTER, "female_path_full")}


def period_label(ym: pd.Series, freq: str) -> pd.Series:
    mo = ym.str.slice(5, 7).astype(int)
    if freq == "halfyear":
        return ym.str.slice(0, 4) + "H" + ((mo - 1) // 6 + 1).astype(str)
    return ym.str.slice(0, 4) + "Q" + ((mo - 1) // 3 + 1).astype(str)


def vs_base_year(g, v, labels: list, suffix: str, ref: str = REF_QUARTER) -> list:
    """
    Each period against the SAME part of the base year: b(yQq) - b(2019Qq)
    (or half-years), with its standard error from the full covariance.
    ECONOMIC POINT: the ratio has a calendar cycle that differs by
    exposure; differencing like periods removes it without a seasonal
    model, which is what both reviewers suggest. The omitted period has a
    coefficient of zero and no variance.
    """
    out = []
    for lab in labels:
        if lab[:4] == BASE_YEAR_Q:
            continue
        base = BASE_YEAR_Q + lab[4:]
        w = {}
        for x, sign in ((lab, 1.0), (base, -1.0)):
            if x != ref:
                w[f"pq_{x}{suffix}"] = sign
        if not w:
            continue
        c, s = lincomb(g, v, w)
        out.append({"quarter": lab, "against": base, "coef": c, "se": s,
                    "t": tstat(c, s)})
    return out


def sex_panel_full(sex_all, expo, s67, s78, j47) -> pd.DataFrame:
    skel = s67.build_skeleton_sex(sex_all, BAND, j47, "n_emp")
    b = s78.with_exposure(skel, expo)
    del skel
    gc.collect()
    if b.empty:
        raise RuntimeError("the full sex panel is empty")
    months = sorted(b["year_month"].astype(str).unique())
    if months[0] != EXTENDED_FROM or months[-1] != PANEL_END:
        raise RuntimeError(f"the full sex panel runs {months[0]} to {months[-1]}, "
                           f"not {EXTENDED_FROM} to {PANEL_END}")
    NOTES.append(f"F: sex panel {months[0]} to {months[-1]} ({len(months)} months), "
                 f"{b['employer_id'].nunique():,} employers, {len(b):,} rows")
    return b


def female_path(b: pd.DataFrame, j47, freq: str) -> tuple:
    """
    The path of the sex specification on one time grid. `halfyear` is
    fitted first: 36 terms on about 58 million rows is within what this
    project has fitted before. `quarter` (75 terms) is what Reviewer 1
    asks for and is attempted second; if it dies, the half-year path and
    September's quarterly path to 2022Q4 (script 107) stand.
    """
    ref, stem = FREQS[freq]
    print(f"\n  F. THE FEMALE PATH by {freq}, {EXTENDED_FROM} to {PANEL_END}, "
          f"{ref} omitted:")
    n = int(b["employer_id"].nunique())
    lab = period_label(b["year_month"].astype(str), freq)
    labels = sorted(lab.unique())
    if ref not in labels:
        raise RuntimeError(f"{ref} is not in the panel")
    terms = []
    for x in labels:
        if x != ref:
            terms += three(b, f"pq_{x}", (lab == x).astype(int))
    del lab
    try:
        g, v = fit(b, f"sex_path_{freq}_22_25", terms, j47.FES, nthreads=PATH_THREADS)
    finally:
        b.drop(columns=terms, inplace=True)
        gc.collect()
    if g is None:
        return [], [], n
    n_obs = n_obs_of(g)
    path, contrast = [], []
    for key, suffix in SETS.items():
        for x in labels:
            t_ = f"pq_{x}{suffix}"
            if x == ref:
                path.append({"quarter": x, "term": key, "coef": 0.0, "se": 0.0,
                             "n_obs": 0, "n_firms": n, "status": "reference"})
            elif t_ in g.index:
                path.append({"quarter": x, "term": key,
                             "coef": float(g.loc[t_, "coef"]), "se": float(g.loc[t_, "se"]),
                             "n_obs": n_obs, "n_firms": n,
                             "status": str(g.loc[t_].get("status", "ok"))})
        for r in vs_base_year(g, v, labels, suffix, ref):
            contrast.append({"term": key, **r, "n_firms": n})
    pd.DataFrame(path).to_csv(OUT / f"{stem}.csv", index=False)
    pd.DataFrame(contrast).to_csv(OUT / f"{stem}_vs2019.csv", index=False)
    return path, contrast, n


def sex_separate(sex_all, expo, s78, j47) -> list:
    """FALLBACK. The plain pooled path fitted on women alone and on men
    alone. Each sex then has its own employer-by-month effects, so the
    difference of the two is NOT the triple difference of part F."""
    print("\n  S. FALLBACK: the path for women and for men separately:")
    rows = []
    for code, name in (("2", "women"), ("1", "men")):
        try:
            src = sex_all[sex_all["gender"].astype(str).str.strip() == code]
            src = (src.groupby(["employer_id", "year_month", "age_group"],
                               observed=True)["n_emp"].sum().reset_index())
            skel = s78.build_skeleton_bands(src, [BAND] + OLDER, BAND, j47,
                                            EXTENDED_FROM)
            del src
            b = s78.with_exposure(skel, expo)
            del skel
            gc.collect()
            n = int(b["employer_id"].nunique())
            b, terms = s78.plain_path_terms(b)
            g, v = fit(b, f"sex_separate_{name}_22_25", terms, j47.FES)
            del b
            gc.collect()
            if g is None:
                continue
            quarters = sorted({t_.removeprefix("pq_").split("_x_high")[0]
                               for t_ in terms} | {REF_QUARTER})
            for t_ in terms:
                if t_ in g.index:
                    rows.append({"sex": name, "kind": "path",
                                 "quarter": t_.removeprefix("pq_").split("_x_high")[0],
                                 "against": REF_QUARTER, "coef": float(g.loc[t_, "coef"]),
                                 "se": float(g.loc[t_, "se"]), "n_firms": n})
            for r in vs_base_year(g, v, quarters, SETS["hy"]):
                rows.append({"sex": name, "kind": "vs_2019", **{k: r[k] for k in
                             ("quarter", "against", "coef", "se")}, "n_firms": n})
            pd.DataFrame(rows).to_csv(OUT / "sex_separate_path.csv", index=False)
        except BaseException as ex:
            print(f"    {name} FAILED: {type(ex).__name__}: {ex}")
            traceback.print_exc()
            FAILURES.append(f"S/{name}")
    return rows


# ----------------------------------------------------------------------
# summary (rewritten after every part)
# ----------------------------------------------------------------------

def fmt(c, s) -> str:
    return f"{c:+.4f} ({s:.4f})" if c == c and s == s else \
        (f"{c:+.4f} (no SE)" if c == c else "NO FIT")


def write_summary() -> None:
    L = ["110: THE SECOND ROUND (EL67898R1), LANES 41a, 41b, 41c AND 52" + (f" (band {BAND})" if BAND != "22-25" else ""), "=" * 60, "",
         f"Parts requested: {' '.join(PARTS)}"
         + (f" (grids {', '.join(GRIDS)})" if "F" in PARTS else "") + "; parts finished: "
         f"{' '.join(DONE_PARTS) or 'none yet'}", ""]
    if "gate" in SUMMARY:
        d = {r["quantity"]: (r["coef"], r["se"]) for r in SUMMARY["gate"]}
        L += ["G. THE POOLED GATE at 22-25 (Equation (2), published score):",
              f"  later step {fmt(*d['post'])}; tau {fmt(*d['tau'])}   "
              f"Table 1: {GATE['post'][0]:+.4f} ({GATE['post'][1]:.4f}); "
              f"{GATE['tau'][0]:+.4f} ({GATE['tau'][1]:.4f})",
              f"  later against the months before the rate rise "
              f"{fmt(*d['later_vs_reference'])}   published "
              f"{WINDOW_PUBLISHED[0]:+.3f} ({WINDOW_PUBLISHED[1]:.3f})",
              f"  interim against the same months {fmt(*d['interim_vs_reference'])}", ""]
    if "levels" in SUMMARY:
        L += ["L. LEVELS on the headline panel's employers (levels_periods.csv,",
              "   levels_quarterly.csv):"] + level_lines(SUMMARY["levels"]) + [""]
    if "young" in SUMMARY:
        rows, cov, f = SUMMARY["young"]
        L += ["Y. THE EXPOSURE SCORE WITH THE YOUNG INCLUDED (same employers, same floor):",
              f"  {f['n_employers']:,} employers; Spearman rank correlation of the two "
              f"scores {f['spearman']:.3f}; {f['same_quartile']:.1%} in the same quartile",
              f"  {f['top_stays_top']:.1%} of the published top quartile stays in the top "
              f"quartile; {f['top_all_new']:.1%} of the new top quartile is new to it",
              "  share of 2019 workers with a usable code, by age band:"]
        for _, r in cov.iterrows():
            L.append(f"    {r['age_group']:<6} {r['share_scored']:.1%} "
                     f"(from the 2019 register itself {r['share_scored_from_2019']:.1%})")
        for band in BANDS_Y:
            for score in ("published (incumbents 31-69)", "all 2019 workers 22-69"):
                d = {r["quantity"]: (r["coef"], r["se"]) for r in rows
                     if r["young_band"] == band and r.get("score") == score}
                if d:
                    L.append(f"  {band} {score:<30} tau {fmt(*d['tau'])}; later against "
                             f"reference {fmt(*d['later_vs_reference'])}")
        L.append("  (26-30 on the published score is Table 1's -0.040 (0.007); same panel.)")
        L.append("")
    if "entrants" in SUMMARY:
        E = SUMMARY["entrants"]
        L += ["E. WHERE THE YOUNG WORK: share of each band's person-months at employers",
              "   that first appear after 2019 (entrants_yearly.csv):"]
        for band in ("22-25", "26-30", "31-69"):
            x = E[(E.band == band) & (E.employer_class == "entered after 2019")].sort_values("year")
            L.append(f"   {band:<6} " + "  ".join(f"{r.year} {r.share_of_band:.1%}" for r in x.itertuples()
                                                 if r.share_of_band == r.share_of_band))
        L.append("")
    if "monetary" in SUMMARY:
        rows, f = SUMMARY["monetary"]
        L += ["M. MONETARY-POLICY SENSITIVITY (Zens et al. 2020) BESIDE AI EXPOSURE:",
              f"  {f['n_scored']:,} of {f['n_exposure']:,} scored employers carry the score "
              f"(median {f['coverage']:.1%} of incumbents covered)",
              f"  correlation with AI exposure across employers: Spearman {f['spearman']:+.3f}, "
              f"employment-weighted Pearson {f['pearson_weighted']:+.3f}",
              f"  mean sensitivity, top AI quartile {f['mean_m_top_ai']:+.3f} against the rest "
              f"{f['mean_m_rest']:+.3f}; {f['top_ai_also_top_m']:.1%} of the top AI quartile is "
              f"also in the top monetary quartile",
              f"  the sign-restriction score puts {f['alt_agrees']:.1%} of employers on the same "
              f"side of the top-quartile cut",
              f"  the top monetary quartile holds {f['share_top_m']:.1%} of incumbent employment "
              f"(a quarter by construction, more if employers tie at the cut)",
              "  26-30 with AI exposure alone is Table 1's -0.040 (0.007); same panel and employers."]
        R = pd.DataFrame(rows)
        lab = {"none": "AI exposure alone", "mz": "with monetary, continuous (per SD), period steps",
               "mz_monthly": "with monetary, continuous, free monthly path",
               "industry_fe": "industry x age x month effects, AI alone",
               "industry_fe_mz": "industry x age x month effects, with monetary",
               "mhigh": "with monetary top quartile"}
        for band in BANDS_Y:
            for mcol in ("none", "mz", "mz_monthly", "industry_fe", "industry_fe_mz", "mhigh"):
                for who in ("AI exposure", "monetary sensitivity"):
                    d = {r.quantity: (r.coef, r.se) for r in R.itertuples()
                         if r.young_band == band and r.monetary_measure == mcol and r.indicator == who}
                    if d:
                        L.append(f"  {band} {lab[mcol]:<48} {who:<21} tau {fmt(*d['tau'])}; "
                                 f"later vs reference {fmt(*d['later_vs_reference'])}; "
                                 f"tightening {fmt(*d['rb'])}")
        L += ["  The monetary 'tau' is its later-minus-interim contrast, the analogue of the headline.",
              "  Read the industry rows against each other: same employers, same effects.",
              "  A coarse proxy (US, 32 occupation groups, all ages, not age-specific): an unchanged",
              "  AI estimate shows robustness to THIS measure, not that monetary policy is excluded.",
              "  The two- and three-year scores rank the 32 groups almost identically (0.99), so a",
              "  longer horizon would add no independent information and is not fitted.", ""]
    if "monetary_sex" in SUMMARY and SUMMARY["monetary_sex"]:
        R = pd.DataFrame(SUMMARY["monetary_sex"])
        L += ["X. THE SEX SPECIFICATION WITH MONETARY SENSITIVITY IN (monetary_sex.csv):"]
        for who in ("AI exposure", "monetary sensitivity"):
            for grp in ("young women", "young men", "women minus men"):
                d = {r.quantity: (r.coef, r.se) for r in R.itertuples()
                     if r.indicator == who and r.group == grp}
                L.append(f"  {who:<21} {grp:<16} tau {fmt(*d['tau'])}; later vs reference "
                         f"{fmt(*d['later_vs_reference'])}")
        L.append("")
    if "sexgate" in SUMMARY:
        d = {(r["group"], r["quantity"]): (r["coef"], r["se"]) for r in SUMMARY["sexgate"]}
        L += [f"H. THE SEX {'GATE' if BAND == '22-25' else 'SPECIFICATION'} at {BAND} (gate_sex.csv):"]
        for grp in ("young women", "young men", "women minus men"):
            L.append(f"  {grp:<16} tau {fmt(*d[(grp, 'tau')])}; later against the months "
                     f"before the rate rise {fmt(*d[(grp, 'later_vs_reference')])}")
        L.append("")
    for freq, (ref, stem) in FREQS.items():
        if f"fpath_{freq}" not in SUMMARY:
            continue
        path, contrast, n = SUMMARY[f"fpath_{freq}"]
        L += [f"F. THE FEMALE PATH by {freq}, {n:,} employers. Each period against the",
              f"   SAME part of {BASE_YEAR_Q} ({stem}_vs2019.csv); the plain path with",
              f"   {ref} omitted is in {stem}.csv."]
        if contrast:
            C = pd.DataFrame(contrast)
            L.append("   period    women minus men      young men (High x Young)")
            for qq in sorted(C["quarter"].unique()):
                a = C[(C.quarter == qq) & (C.term == "hyf")]
                m_ = C[(C.quarter == qq) & (C.term == "hy")]
                if len(a) and len(m_):
                    L.append(f"   {qq}    {fmt(float(a.coef.iloc[0]), float(a.se.iloc[0])):<20} "
                             f"{fmt(float(m_.coef.iloc[0]), float(m_.se.iloc[0]))}")
        else:
            L.append("   NO FIT (not a null)")
        L.append("")
    if "sexsep" in SUMMARY and SUMMARY["sexsep"]:
        S_ = pd.DataFrame(SUMMARY["sexsep"])
        S_ = S_[S_["kind"] == "vs_2019"]
        L += ["S. FALLBACK: young against older colleagues, women and men fitted",
              f"   SEPARATELY, each quarter against the same quarter of {BASE_YEAR_Q}.",
              "   NOT the triple difference. (sex_separate_path.csv)",
              "   quarter   women                 men"]
        for qq in sorted(S_["quarter"].unique()):
            w = S_[(S_.quarter == qq) & (S_.sex == "women")]
            m_ = S_[(S_.quarter == qq) & (S_.sex == "men")]
            L.append(f"   {qq}    "
                     f"{fmt(float(w.coef.iloc[0]), float(w.se.iloc[0])) if len(w) else 'NO FIT':<20} "
                     f"{fmt(float(m_.coef.iloc[0]), float(m_.se.iloc[0])) if len(m_) else 'NO FIT'}")
        L.append("")
    if NOTES:
        L += ["NOTES:"] + [f"  {n}" for n in NOTES] + [""]
    if FAILURES:
        L += ["FAILED: " + " | ".join(FAILURES),
              "A missing row is a missing fit, never a zero.", ""]
    if not FINISHED:
        # The lane runner reads this file as "the stage is done" unless it
        # carries a FAILED line. A job killed in the middle of a fit must
        # therefore leave one, or a resubmission would skip the stage.
        L += ["FAILED: run not finished (this line goes when the run ends; if you",
              "read it after the job has stopped, the job was killed)", ""]
    L += READ_RULES + ["", f"Runtime {(time.time() - T0) / 60:.1f} min. " + mc.mem_line("")]
    (OUT / "110_summary.txt").write_text("\n".join(L) + "\n", encoding="utf-8")


# ----------------------------------------------------------------------
# main
# ----------------------------------------------------------------------

def guarded(part: str, fn, *a, **kw):
    """Run one part; a failure is recorded and the rest of the lane goes
    on. A gate failure is the exception: it stops the lane."""
    try:
        out = fn(*a, **kw)
        DONE_PARTS.append(part)
        return out
    except GateFailed:
        raise
    except BaseException as ex:
        print(f"  PART {part} FAILED: {type(ex).__name__}: {ex}")
        traceback.print_exc()
        FAILURES.append(f"part {part}: {type(ex).__name__}: {str(ex)[:160]}")
        return None
    finally:
        write_summary()


def main() -> int:
    global T0, FINISHED
    FINISHED = False
    mc.Tee(OUT / "110_log.txt")
    T0 = time.time()
    print("=" * 70)
    print(f"110: THE SECOND ROUND, parts {PARTS} -> {OUT.name}")
    print("=" * 70)
    print("\n".join(READ_RULES))
    print(mc.mem_line("  "))
    rc = 0
    try:
        inventory()
        s82, s61, s67, s78, l47, l70, j47 = load_modules()
        built = s82.build_exposure(l47, l70, j47, audit=False)
        drain(s82, "82")
        expo = built["exposure"]
        print(f"  score: {len(expo):,} employers, "
              f"{int((expo['fq'] == 4).sum()):,} in the top quartile")
        counts = counts21 = None
        if set(PARTS) & set("LGYMX"):
            counts = load_counts("L_counts", list(EARLY_YEARS) + list(s61.PANEL_YEARS),
                                 COUNT_COLS)
            if counts is None:
                raise RuntimeError("L_counts_2019-2025 unreadable")
            counts = clip_window(counts)
            counts21 = counts[counts["year_month"].astype(str) >= s61.PANEL_FROM]
        write_summary()

        sex_all = None
        if set(PARTS) & set("LHFX"):
            sex_all = guarded("sex counts", sex_counts_all, s61, s67)

        if "L" in PARTS:
            def _levels():
                skel = s61.build_skeleton(counts21, BAND, j47)
                employers = set(s78.with_exposure(skel, expo)["employer_id"].unique())
                del skel
                gc.collect()
                NOTES.append(f"L: counts on the {len(employers):,} employers of the "
                             f"headline panel at {BAND}"
                             + ("" if sex_all is not None else
                                "; NO sex counts, so both sexes only"))
                q, p = levels(counts, sex_all, expo, employers)
                SUMMARY["levels"] = p
            guarded("L", _levels)

            def _entrants():
                SUMMARY["entrants"] = entrants(counts, expo)
            guarded("E", _entrants)

        gate_rows = None
        if set(PARTS) & set("GYM"):
            gate_rows = pooled_gate(counts21, expo, s61, s78, j47)
            SUMMARY["gate"] = gate_rows
            DONE_PARTS.append("G")
            write_summary()

        if "Y" in PARTS:
            def _young():
                rows, cov, facts = part_y(counts21, built, gate_rows, s61, s78, s82, j47)
                SUMMARY["young"] = (rows, cov, facts)
            guarded("Y", _young)

        ms = None
        if "M" in PARTS or "X" in PARTS:
            def _monetary():
                rows, facts, ms_ = part_m(counts21, built, gate_rows, s61, s78, s82, j47)
                SUMMARY["monetary"] = (rows, facts)
                return ms_
            if "M" in PARTS:
                ms = guarded("M", _monetary)
            else:
                ms = guarded("M score", lambda: monetary_score(built, s82)[0])
        if "X" in PARTS and (ms is None or sex_all is None):
            FAILURES.append("part X not run: "
                            + ("no monetary score" if ms is None else "no sex counts"))
        if "X" in PARTS and ms is not None and sex_all is not None:
            def _msex():
                sx21 = sex_all[sex_all["year_month"].astype(str) >= s61.PANEL_FROM]
                SUMMARY["monetary_sex"] = part_x(sx21, ms, s67, s78, j47)
            guarded("X", _msex)

        # released by rebinding, not by `del`: the part functions above close
        # over these names, and a deleted name in an enclosing scope is an
        # error waiting for whoever next reorders the parts
        counts = counts21 = None
        gc.collect()

        if "H" in PARTS:
            if sex_all is None:
                raise GateFailed("the sex counts could not be read")
            sexc21 = sex_all[sex_all["year_month"].astype(str) >= s61.PANEL_FROM]
            SUMMARY["sexgate"] = sex_gate(sexc21, expo, s67, s78, j47)
            DONE_PARTS.append("H")
            del sexc21
            gc.collect()
            write_summary()

        if "F" in PARTS:
            bad = [g_ for g_ in GRIDS if g_ not in FREQS]
            if bad:
                raise RuntimeError(f"unknown grid(s) {bad}; the grids are {list(FREQS)}")
            panel = guarded("F panel", sex_panel_full, sex_all, expo, s67, s78, j47) \
                if sex_all is not None else None
            # the counts are not needed while the path is fitted; they are read
            # again, from the cache, only if the fallback has to run
            sex_all = None
            gc.collect()
            if panel is not None:
                for freq in GRIDS:
                    def _fpath(freq=freq):
                        SUMMARY[f"fpath_{freq}"] = female_path(panel, j47, freq)
                    guarded(f"F/{freq}", _fpath)
                del panel
                gc.collect()
            got = [SUMMARY.get(f"fpath_{f}") for f in GRIDS]
            if not any(g_ and g_[0] for g_ in got) and "halfyear" in GRIDS:
                NOTES.append("no female path returned, so the fallback S ran")
                def _sep():
                    again = sex_counts_all(s61, s67)
                    SUMMARY["sexsep"] = sex_separate(again, expo, s78, j47)
                guarded("S", _sep)
        if "S" in PARTS and "sexsep" not in SUMMARY and sex_all is not None:
            def _sep2():
                SUMMARY["sexsep"] = sex_separate(sex_all, expo, s78, j47)
            guarded("S", _sep2)
    except GateFailed as ex:
        msg = f"A GATE FAILED. Nothing after it in this lane ran. {ex}"
        print(f"\n  {msg}")
        FAILURES.append(msg)
        rc = 2
    except BaseException as ex:
        print(f"\n  110 STOPPED: {type(ex).__name__}: {ex}")
        traceback.print_exc()
        FAILURES.append(f"stopped: {type(ex).__name__}: {str(ex)[:200]}")
        rc = 1
    FINISHED = True
    write_summary()
    print("\n" + (OUT / "110_summary.txt").read_text(encoding="utf-8"))
    if FAILURES and rc == 0:
        rc = 1
    mc.runlog("110_second_round", rc, (time.time() - T0) / 60)
    print(f"110 done, exit {rc}.")
    return rc


if __name__ == "__main__":
    raise SystemExit(main())
