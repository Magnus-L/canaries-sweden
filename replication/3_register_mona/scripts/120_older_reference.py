#!/usr/bin/env python3
"""
120_older_reference.py -- lane 55: both comparisons of Table 1 with ages
                          31-49 as the older group, pooled and by sex.

======================================================================
  RUNS IN MONA. Parts with CANARIES_120_PARTS (P pooled, S by sex) and
  the output folder with CANARIES_120_OUT; the two lane runners set both:
    run_lane55a.py  part P -> output_120a  (Equation (1), 22-25 and 26-30)
    run_lane55b.py  part S -> output_120b  (Equation (2), 22-25)
  NO SQL is expected: the inputs are September's caches (47L's
  L_counts_2021-2025, 67's L_counts_sex_2021-2025, 82's cascade and
  baseline). A missing sex cache is pulled through 67's query and cached,
  as script 110 does; a missing pooled cache stops the lane.
======================================================================

THE QUESTION (co-author meeting, 10 December 2026)
The paper now leads with the long comparison: the later period (January
2024 to June 2025) against the months before the rate rise (January 2021
to March 2022), beta_L in the paper's notation. Its older group is ALL
colleagues aged 31 to 69. Head counts show older employment at the most
exposed employers stepping up in 2023Q1, and the step sits at ages 50 and
over (OA Table A14). With 31-49 as the older group the descriptive long
comparison falls from -4.6 to -0.8 percentage points. Lane 37a (script 95)
already fitted the SHORT comparison (tau = beta_L - beta_I) against 31-49
on the common sample E49 (OA Table A41, Panel A), but its covariance stayed
on the share, so beta_L against 31-49 has a point estimate and no standard
error, and the sex specification against 31-49 was never fitted. This
script fits both, on both comparisons, with the clustered covariance.

THE OBJECTS
beta_L = rb + post and tau = post - interim, in the cumulative term set
of script 78's eq2_terms: rb from April 2022, interim from December 2022
to December 2023, post from January 2024, three calendar-quarter terms,
each x High x Young; Poisson with employer-by-month, employer-by-age and
month-by-age effects, clustered by employer; exposure the top quartile of
the employer's 2019 occupation mix (script 82's reported arm, built from
2019 incumbents aged 31-69 and NOT changed here: only the comparison group
changes). Standard errors of sums from the covariance of the same fit.

THE OLDER GROUPS AND THE SAMPLES
  31-69   the paper's (31-34, 35-40, 41-49, 50+), on the paper's panel
          ("full") and on E49;
  31-49   31-34, 35-40, 41-49; its own panel IS E49 (the employers that
          hold the young band and at least one band 31-49);
  50-69   the six-band cache's 50+ (ages 50-69) alone, on the employers of
          E49 that also hold 50-69 ("E49 with 50-69"; its count is printed).
On E49 the 31-69 and 31-49 fits differ in the older group and nothing
else, exactly as in lane 37a.

PART P (pooled, Equation (1)), for 22-25 and then 26-30:
  P0  the gate: the paper's panel, older 31-69, must reproduce Table 1;
  P1  older 31-49 on E49; tau must reproduce lane 37a;
  P2  older 31-69 on E49; tau must reproduce lane 37a;
  P3  older 50-69 on E49 with 50-69 (new; no gate).
PART S (by sex, Equation (2)), at 22-25 only, on the sex panel whose fixed
effects are employer by month, employer by age-and-sex and month by
age-and-sex (script 67's skeleton, script 78's term set):
  S0  the sex gate: older 31-69 must reproduce Table 1's female differential;
  S1  older 31-49 (its employers define E49S);
  S2  older 31-69 on E49S;
  S3  older 50-69 on E49S with 50-69 (new; no gate).
  Women, men and women minus men on beta_L, beta_I, tau and the reference
  step, each with its standard error from the covariance.

READ RULES, FIXED BEFORE THE RUN (printed at the start and in the summary)
  GATES. P0 and S0 must reproduce the published fits within 0.0005 on
  coefficient and SE: beta_L and tau (Table 1's two columns) and the later
  step from the tightening months; P1 and P2 must reproduce lane 37a's E49
  tau within 0.0005. A miss stops that part; the export marks the gated
  rows pass or MISS (column "gate"), and nothing marked MISS is quoted.
  RP. THE LONG COMPARISON RESTS ON THE OLDEST WORKERS if, at 22-25, beta_L
  against 31-69 is negative and distinguishable from zero at five percent
  and beta_L against 31-49 is not. If both are, it does not. The summary
  prints which, and the share of the E49 31-69 beta_L that 31-49 keeps.
  RS. THE DIFFERENCE BETWEEN YOUNG WOMEN AND YOUNG MEN DOES NOT REST ON THE
  OLDEST WORKERS if women minus men is negative and distinguishable from
  zero at five percent against 31-49 on BOTH comparisons (beta_L and tau).
  Every other cell is reported and settles nothing. A missing row is a
  missing fit, never a zero.

LATE-FAILURE RULE. Every fit is guarded, every export is rewritten the
moment its rows exist, and the summary is rewritten after every fit, so a
failure late in the lane loses that fit only. A gate miss stops its part.

EXPORT (per lane folder)
  120a: older_reference.csv, vcov_s120_p_*.csv, 120_summary.txt
  120b: older_reference_sex.csv, vcov_s120_s_*.csv, 120_summary.txt
  (120_log.txt second tier.) Nothing holds an employer identifier; every
  row rests on at least five employers (floored with its statistics).

IN THE PAPER
Table 1's note or Section 3 (one sentence on the long comparison against
31-49), OA Table A41 Panel A (beta_L beside tau), the young-women
paragraph's robustness, and the response to the editor and Reviewer 1 on
the older group.

    python 120_older_reference.py
"""

import gc
import os
import sys
import time
import traceback
from contextlib import contextmanager
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import mona_common as mc  # noqa: E402

OUT = HERE / os.environ.get("CANARIES_120_OUT", "output_120")
OUT.mkdir(exist_ok=True)
PARTS = os.environ.get("CANARIES_120_PARTS", "PS").upper()
for _v in ("CANARIES_82_OUT", "CANARIES_80_OUT", "CANARIES_73_OUT",
           "CANARIES_107_OUT"):
    os.environ.setdefault(_v, str(OUT))
CACHE = mc.CACHE_DIR

FLOOR = 5
SIG5 = 1.959963984540054
GATE_TOL = 0.0005
BANDS_P = ["22-25", "26-30"]
BAND_S = "22-25"
POST_FROM = "2024-01"
PANEL_END = "2025-06"                     # the window is NOT extended
COUNT_COLS = ["employer_id", "year_month", "age_group", "n_emp"]
SEX_COLS = ["employer_id", "year_month", "age_group", "gender", "n_emp"]
OLDER = {"31-69": ["31-34", "35-40", "41-49", "50+"],
         "31-49": ["31-34", "35-40", "41-49"],
         "50-69": ["50+"]}

# The P0 and S0 gates. "post" is the later step from the tightening months
# (beta_L - beta_R; Table 1 of the R1 submission, OA Table A27); "tau" is
# beta_L - beta_I and "later_vs_reference" is beta_L, the two columns of
# Table 1 in main_2rev (lane 41a young_exposure.csv / gate_pooled.csv and
# lane 41b gate_sex.csv, which hold them to six decimals).
GATE_P = {"22-25": {"post": (-0.0578, 0.0155), "tau": (-0.0399, 0.0102),
                    "later_vs_reference": (-0.041877, 0.018869)},
          "26-30": {"post": (-0.0482, 0.0104), "tau": (-0.0403, 0.0067),
                    "later_vs_reference": (-0.029849, 0.012305)}}
GATE_S = {"post": (-0.0858, 0.0142), "tau": (-0.0714, 0.0109),
          "later_vs_reference": (-0.091530, 0.016582)}
# Lane 37a (script 95), pension_reference.csv, sample E49: the P1 and P2 gates.
GATE_E49 = {("22-25", "31-49"): (-0.032548, 0.010083),
            ("22-25", "31-69"): (-0.040471, 0.010309),
            ("26-30", "31-49"): (-0.030805, 0.006239),
            ("26-30", "31-69"): (-0.040662, 0.006785)}
E49_FIRMS = {"22-25": 98_508, "26-30": 112_114}

POST, INTERIM, RB = ("post_x_high_x_young", "interim_x_high_x_young",
                     "rb_x_high_x_young")
FEM = "_x_female"
# Pooled quantities as weights on the fitted terms.
QTY_P = {"rb": {RB: 1}, "interim": {INTERIM: 1}, "post": {POST: 1},
         "tau": {POST: 1, INTERIM: -1},
         "later_vs_reference": {RB: 1, POST: 1},
         "interim_vs_reference": {RB: 1, INTERIM: 1}}

NOTES: list = []
FAILURES: list = []
ROWS_P: list = []
ROWS_S: list = []
GATES: list = []          # printed arithmetic of every gate, pass or miss
T0 = time.time()
FINISHED = False


class GateFailed(RuntimeError):
    pass


READ_RULES = [
    "READ RULES, FIXED BEFORE THE RUN:",
    "  GATES. P0 and S0 reproduce the published fits within 0.0005 (coef and",
    "  SE): beta_L (Table 1, column 1) 22-25 -0.0419 (0.0189), 26-30 -0.0298",
    "  (0.0123), women minus men -0.0915 (0.0166); tau (column 2) 22-25",
    "  -0.0399 (0.0102), 26-30 -0.0403 (0.0067), women minus men -0.0714",
    "  (0.0109); and the later step from the tightening months (beta_L -",
    "  beta_R, OA Table A27) -0.0578 (0.0155), -0.0482 (0.0104), -0.0858",
    "  (0.0142). P1 and P2 reproduce lane 37a's E49",
    "  tau: 22-25 31-49 -0.0325 (0.0101), 31-69 -0.0405 (0.0103); 26-30",
    "  31-49 -0.0308 (0.0062), 31-69 -0.0407 (0.0068). A miss stops the part.",
    "  RP. On E49 at 22-25: the long comparison RESTS ON THE OLDEST WORKERS",
    "  if beta_L against 31-69 is negative and distinguishable from zero at",
    "  five percent and against 31-49 it is not; it DOES NOT if both are;",
    "  any other pattern settles nothing.",
    "  RS. The difference between young women and young men does not rest",
    "  on the oldest workers if women minus men against 31-49 is negative",
    "  and distinguishable from zero at five percent on beta_L AND on tau.",
    f"  Rows on fewer than {FLOOR} employers are suppressed with their statistics.",
]


# ----------------------------------------------------------------------
# plumbing (as 95 and 110)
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
    if s78.POST_FROM != POST_FROM:
        raise RuntimeError(f"78's adoption date is {s78.POST_FROM}")
    if list(j47.INCUMBENT_BANDS) != OLDER["31-69"]:
        raise RuntimeError(f"47j's incumbent bands are {j47.INCUMBENT_BANDS}, "
                           f"not {OLDER['31-69']}")
    return s82, s61, s67, s78, l47, l70, j47


def open_conn():
    """Separated so the local dry run can replace it."""
    return mc.connect()


def pull_sex(year: int, conn, s67) -> pd.DataFrame:
    """67's sex-counts query for one year; replaceable in the dry run."""
    return s67.q_counts_sex(year, conn)


@contextmanager
def older_bands(j47, bands: list):
    """Script 67's sex skeleton reads its older bands from 47j's
    INCUMBENT_BANDS at call time and takes no band argument. This swaps
    them for the length of one build and ALWAYS restores them, so that no
    later build in the lane (and no gate) can see the substitute."""
    saved = list(j47.INCUMBENT_BANDS)
    j47.INCUMBENT_BANDS = list(bands)
    try:
        yield
    finally:
        j47.INCUMBENT_BANDS = saved


def tstat(c, s) -> float:
    return float(c / s) if s and s == s and s > 0 else float("nan")


def clip_window(c: pd.DataFrame, from_ym: str) -> pd.DataFrame:
    ym = c["year_month"].astype(str)
    return c[(ym >= from_ym) & (ym <= PANEL_END)]


def load_pooled(years) -> pd.DataFrame:
    out = []
    for y in years:
        c = mc.read_cache(CACHE / f"L_counts_{y}.parquet", require=COUNT_COLS)
        if c is None:
            raise RuntimeError(f"L_counts_{y}.parquet is not on the share; this "
                               f"lane performs no SQL for the pooled counts")
        out.append(c[COUNT_COLS])
    return pd.concat(out, ignore_index=True)


def load_sex(years, s67) -> pd.DataFrame:
    """L_counts_sex for the panel years; a missing year is pulled through
    67's query and cached (as 110 does for 2019 and 2020)."""
    out = []
    for y in years:
        cf = CACHE / f"L_counts_sex_{y}.parquet"
        c = mc.read_cache(cf, require=SEX_COLS)
        if c is None:
            print(f"  L_counts_sex_{y} is not on the share: pulling through 67's query")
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
            NOTES.append(f"pulled and cached L_counts_sex_{y}: {len(c):,} cells, "
                         f"{(time.time() - t) / 60:.1f} min")
        out.append(c[SEX_COLS])
    return pd.concat(out, ignore_index=True)


def fit(b: pd.DataFrame, tag: str, terms: list, fes: tuple):
    """One Poisson fit; (coefficients by term, clustered vcov or None).
    Both ways a fit fails are caught: R dies (no output) or R writes a
    table whose every coefficient is NA. A failure is recorded and returns
    (None, None): a missing row is a missing fit, never a zero."""
    print(f"    {tag}: {len(b):,} rows, {b['employer_id'].nunique():,} firms, "
          f"{len(terms)} terms{mc.mem_line(' | ')}")
    t = time.time()
    try:
        # results AND covariance left by an earlier, crashed run must not be
        # read as this run's (R writes the covariance only if vcov() succeeds)
        for stale in (f"_rout_multi_s120_{tag}.csv", f"_rout_multi_s120_{tag}_vcov.csv"):
            try:
                (mc._r_workdir(OUT) / stale).unlink(missing_ok=True)
            except Exception:
                pass
        (OUT / f"vcov_s120_{tag}.csv").unlink(missing_ok=True)
        r = mc.run_fepois_multi(b, OUT, tag=f"s120_{tag}", terms=terms, fes=fes,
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
    if "P" in PARTS:
        floored(ROWS_P).to_csv(OUT / "older_reference.csv", index=False)
    if "S" in PARTS:
        floored(ROWS_S).to_csv(OUT / "older_reference_sex.csv", index=False)


def gate(label: str, got: dict, want: dict, rows: list = None, step: str = None,
         band: str = None) -> None:
    """Coefficient AND SE within GATE_TOL on every key; prints the
    arithmetic either way and raises GateFailed on a miss. The rows of the
    gated fit (rows, step, band) are marked pass or MISS in the export, so
    the CSV alone shows which rows may be quoted."""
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
    if rows is not None:
        for r in rows:
            if r["step"] == step and (band is None or r["young_band"] == band):
                r["gate"] = "MISS" if bad else "pass"
        save()
    if bad:
        raise GateFailed("; ".join(bad))


# ----------------------------------------------------------------------
# PART P: the pooled equation
# ----------------------------------------------------------------------

def record_p(g, v, step, sample, band, older, n_firms) -> dict:
    """Every pooled quantity of one fit; returns {quantity: (coef, se)}."""
    out = {}
    if g is None:
        return out
    n_obs = n_obs_of(g)
    for q, w in QTY_P.items():
        c, s = lincomb(g, v, w)
        ROWS_P.append({"step": step, "sample": sample, "young_band": band,
                       "older": older, "gate": "no gate" if step == "P3" else "pending",
                       "quantity": q, "coef": c, "se": s,
                       "t": tstat(c, s), "n_obs": n_obs, "n_firms": n_firms})
        out[q] = (c, s)
    save()
    return out


def restrict(b: pd.DataFrame, emp: set) -> pd.DataFrame:
    """A built panel cut to a set of employers. The integer fixed-effect
    keys stay valid: they are unique per employer, month and band."""
    return b[b["employer_id"].isin(emp)].copy()


def part_p(counts21, expo, s61, s78, j47) -> None:
    for band in BANDS_P:
        tag = band.replace("-", "_")
        print(f"\n  P0 at {band}: the paper's panel, older 31-69 (the gate)")
        skel = s61.build_skeleton(counts21, band, j47)
        b69 = s78.with_exposure(skel, expo)
        del skel
        gc.collect()
        if b69.empty:
            raise GateFailed(f"{band}: the paper's panel is empty")
        b69, terms = s78.eq2_terms(b69)
        g, v = fit(b69, f"p_gate_{tag}", terms, j47.FES)
        d = record_p(g, v, "P0", "full", band, "31-69", int(b69["employer_id"].nunique()))
        gate(f"P0 {band}", d, GATE_P[band], ROWS_P, "P0", band)
        write_summary()

        print(f"\n  P1 at {band}: older 31-49 (its panel is E49)")
        sk = s78.build_skeleton_bands(counts21, [band] + OLDER["31-49"], band, j47,
                                      s61.PANEL_FROM)
        bb = s78.with_exposure(sk, expo)
        del sk
        gc.collect()
        if bb.empty:
            raise GateFailed(f"{band}: the 31-49 panel is empty")
        bb, terms49 = s78.eq2_terms(bb)
        e49 = set(bb["employer_id"].unique())
        if len(e49) != E49_FIRMS[band]:
            NOTES.append(f"P1 {band}: E49 holds {len(e49):,} employers, lane 37a "
                         f"{E49_FIRMS[band]:,}")
        g, v = fit(bb, f"p_r49_{tag}", terms49, j47.FES)
        del bb
        gc.collect()
        d = record_p(g, v, "P1", "E49", band, "31-49", len(e49))
        gate(f"P1 {band} 31-49 on E49", {"tau": d.get("tau", (np.nan, np.nan))},
             {"tau": GATE_E49[(band, "31-49")]}, ROWS_P, "P1", band)
        write_summary()

        print(f"\n  P2 at {band}: older 31-69 on E49")
        bc = restrict(b69, e49)
        del b69
        gc.collect()
        g, v = fit(bc, f"p_r69_e49_{tag}", terms, j47.FES)
        d = record_p(g, v, "P2", "E49", band, "31-69", int(bc["employer_id"].nunique()))
        del bc
        gc.collect()
        gate(f"P2 {band} 31-69 on E49", {"tau": d.get("tau", (np.nan, np.nan))},
             {"tau": GATE_E49[(band, "31-69")]}, ROWS_P, "P2", band)
        write_summary()

        print(f"\n  P3 at {band}: older 50-69 on E49 (new, no gate)")
        def _p3():
            sk = s78.build_skeleton_bands(counts21, [band] + OLDER["50-69"], band, j47,
                                          s61.PANEL_FROM)
            b50 = restrict(s78.with_exposure(sk, expo), e49)
            del sk
            gc.collect()
            if b50.empty:
                raise RuntimeError("the 50-69 panel on E49 is empty")
            b50, t50 = s78.eq2_terms(b50)
            n = int(b50["employer_id"].nunique())
            NOTES.append(f"P3 {band}: {n:,} of E49's {len(e49):,} employers hold 50-69")
            g_, v_ = fit(b50, f"p_r50_e49_{tag}", t50, j47.FES)
            record_p(g_, v_, "P3", "E49 with 50-69", band, "50-69", n)
        guarded(f"P3 {band}", _p3)
        write_summary()


# ----------------------------------------------------------------------
# PART S: the sex equation at 22-25
# ----------------------------------------------------------------------

def record_s(g, v, step, sample, older, n_firms) -> dict:
    """Women, men and women minus men on every comparison; returns
    {(group, quantity): (coef, se)}."""
    out = {}
    if g is None:
        return out
    n_obs = n_obs_of(g)
    who = {"young men": lambda t: {t: 1},
           "young women": lambda t: {t: 1, t + FEM: 1},
           "women minus men": lambda t: {t + FEM: 1}}
    combos = {"rb": [(RB, 1)], "interim": [(INTERIM, 1)], "post": [(POST, 1)],
              "tau": [(POST, 1), (INTERIM, -1)],
              "later_vs_reference": [(RB, 1), (POST, 1)],
              "interim_vs_reference": [(RB, 1), (INTERIM, 1)]}
    for name, w in who.items():
        for qty, combo in combos.items():
            weights: dict = {}
            for term, sign in combo:
                for k, wk in w(term).items():
                    weights[k] = weights.get(k, 0) + sign * wk
            c, s = lincomb(g, v, weights)
            ROWS_S.append({"step": step, "sample": sample, "young_band": BAND_S,
                           "older": older, "gate": "pending" if step == "S0" else "no gate",
                           "group": name, "quantity": qty,
                           "coef": c, "se": s, "t": tstat(c, s),
                           "n_obs": n_obs, "n_firms": n_firms})
            out[(name, qty)] = (c, s)
    save()
    return out


def sex_panel(sexc21, older: str, expo, s67, s78, j47) -> pd.DataFrame:
    with older_bands(j47, OLDER[older]):
        skel = s67.build_skeleton_sex(sexc21, BAND_S, j47, "n_emp")
    if list(j47.INCUMBENT_BANDS) != OLDER["31-69"]:
        raise RuntimeError("47j's incumbent bands were not restored")
    b = s78.with_exposure(skel, expo)
    del skel
    gc.collect()
    return b


def part_s(sexc21, expo, s67, s78, j47) -> None:
    print(f"\n  S0 at {BAND_S}: the sex panel, older 31-69 (the gate)")
    b = sex_panel(sexc21, "31-69", expo, s67, s78, j47)
    if b.empty:
        raise GateFailed("the sex panel is empty")
    b, terms = s78.gender_eq2_terms(b)
    n = int(b["employer_id"].nunique())
    g, v = fit(b, "s_gate_22_25", terms, j47.FES)
    del b
    gc.collect()
    d = record_s(g, v, "S0", "full", "31-69", n)
    gate("S0 female differential",
         {k: d.get(("women minus men", k), (np.nan, np.nan)) for k in GATE_S}, GATE_S,
         ROWS_S, "S0")
    write_summary()

    print(f"\n  S1 at {BAND_S}: older 31-49 (its employers are E49S)")
    b = sex_panel(sexc21, "31-49", expo, s67, s78, j47)
    if b.empty:
        raise RuntimeError("the 31-49 sex panel is empty")
    b, terms49 = s78.gender_eq2_terms(b)
    e49s = set(b["employer_id"].unique())
    g, v = fit(b, "s_r49_22_25", terms49, j47.FES)
    del b
    gc.collect()
    record_s(g, v, "S1", "E49S", "31-49", len(e49s))
    write_summary()

    # The 31-69 panel is rebuilt rather than held through S1: two sex panels
    # in memory while R fits is the class-4 failure (memory), and a rebuild
    # costs minutes against a fit's half hour.
    def _s2():
        b2 = restrict(sex_panel(sexc21, "31-69", expo, s67, s78, j47), e49s)
        b2, t2 = s78.gender_eq2_terms(b2)
        n2 = int(b2["employer_id"].nunique())
        g2, v2 = fit(b2, "s_r69_e49_22_25", t2, j47.FES)
        del b2
        gc.collect()
        record_s(g2, v2, "S2", "E49S", "31-69", n2)
    print(f"\n  S2 at {BAND_S}: older 31-69 on E49S")
    guarded("S2", _s2)
    write_summary()

    def _s3():
        b3 = restrict(sex_panel(sexc21, "50-69", expo, s67, s78, j47), e49s)
        if b3.empty:
            raise RuntimeError("the 50-69 sex panel on E49S is empty")
        b3, t3 = s78.gender_eq2_terms(b3)
        n3 = int(b3["employer_id"].nunique())
        NOTES.append(f"S3: {n3:,} of E49S's {len(e49s):,} employers hold 50-69")
        g3, v3 = fit(b3, "s_r50_e49_22_25", t3, j47.FES)
        del b3
        gc.collect()
        record_s(g3, v3, "S3", "E49S with 50-69", "50-69", n3)
    print(f"\n  S3 at {BAND_S}: older 50-69 on E49S (new, no gate)")
    guarded("S3", _s3)
    write_summary()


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


def getp(step, band, older, q):
    for r in floored(ROWS_P).to_dict("records"):
        if (r["step"], r["young_band"], r["older"], r["quantity"]) == (step, band, older, q):
            return r["coef"], r["se"]
    return np.nan, np.nan


def gets(step, older, group, q):
    for r in floored(ROWS_S).to_dict("records"):
        if (r["step"], r["older"], r["group"], r["quantity"]) == (step, older, group, q):
            return r["coef"], r["se"]
    return np.nan, np.nan


def write_summary() -> None:
    L = ["=" * 70, f"120: THE OLDER GROUP, parts {PARTS} -> {OUT.name}",
         f"  {'FINISHED' if FINISHED else 'IN PROGRESS'} after "
         f"{(time.time() - T0) / 60:.1f} min", "=" * 70, ""]
    if not FINISHED:
        # The lane runner reads this file as "the stage is done" unless it
        # carries a FAILED line (the first one it finds). A job killed in the
        # middle of a fit must therefore leave one at the top, or a
        # resubmission would skip the stage (as in 110).
        L += ["FAILED: run not finished (this line goes when the run ends; if you",
              "read it after the job has stopped, the job was killed)", ""]
    L += READ_RULES + ["", "GATES:"] + [f"  {x}" for x in GATES] + [""]
    if "P" in PARTS:
        L += ["P. EQUATION (1): beta_L (later vs months before the rate rise) | tau (later vs interim)"]
        for band in BANDS_P:
            for step, older, lab in (("P0", "31-69", "paper's panel, 31-69"),
                                     ("P2", "31-69", "E49, 31-69"),
                                     ("P1", "31-49", "E49, 31-49"),
                                     ("P3", "50-69", "E49 with 50-69, 50-69")):
                bl = getp(step, band, older, "later_vs_reference")
                ta = getp(step, band, older, "tau")
                L.append(f"  {band} {lab:<24} beta_L {fmt(*bl):<30} tau {fmt(*ta)}")
        b69 = getp("P2", "22-25", "31-69", "later_vs_reference")
        b49 = getp("P1", "22-25", "31-49", "later_vs_reference")
        if b69[0] == b69[0] and b49[0] == b49[0]:
            verdict = ("RP: THE LONG COMPARISON RESTS ON THE OLDEST WORKERS (E49)"
                       if sig_neg(*b69) and not sig_neg(*b49) else
                       "RP: the long comparison does not rest on the oldest workers (E49)"
                       if sig_neg(*b69) and sig_neg(*b49) else
                       "RP: neither condition of the rule is met; the cells settle nothing")
            share = b49[0] / b69[0] if b69[0] else np.nan
            L += [f"  {verdict}", f"  31-49 keeps {share:.0%} of the E49 31-69 beta_L at 22-25"]
        L.append("")
    if "S" in PARTS:
        L += ["S. EQUATION (2) at 22-25: women | men | women minus men"]
        for step, older, lab in (("S0", "31-69", "paper's panel, 31-69"),
                                 ("S2", "31-69", "E49S, 31-69"),
                                 ("S1", "31-49", "E49S, 31-49"),
                                 ("S3", "50-69", "E49S with 50-69, 50-69")):
            for q, ql in (("later_vs_reference", "beta_L"), ("tau", "tau")):
                cells = [fmt(*gets(step, older, grp, q))
                         for grp in ("young women", "young men", "women minus men")]
                L.append(f"  {lab:<24} {ql:<6} " + " | ".join(cells))
        dl = gets("S1", "31-49", "women minus men", "later_vs_reference")
        dt = gets("S1", "31-49", "women minus men", "tau")
        if dl[0] == dl[0] and dt[0] == dt[0]:
            L.append("  RS: the difference does NOT rest on the oldest workers"
                     if sig_neg(*dl) and sig_neg(*dt) else
                     "  RS: against 31-49 the difference is not negative and "
                     "distinguishable from zero on both comparisons; see the cells")
        L.append("")
    L += ["NOTES:"] + [f"  {n}" for n in NOTES] + [""]
    L += ["FAILED: " + ("; ".join(FAILURES) if FAILURES else "none")]
    (OUT / "120_summary.txt").write_text("\n".join(L) + "\n", encoding="utf-8")


def guarded(part: str, fn, *a, **kw):
    """Run one optional piece; a failure is recorded and the lane goes on.
    A gate failure is the exception: it stops the part."""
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


def main() -> int:
    global T0, FINISHED
    FINISHED = False
    mc.Tee(OUT / "120_log.txt")
    T0 = time.time()
    print("=" * 70)
    print(f"120: THE OLDER GROUP, parts {PARTS} -> {OUT.name}")
    print("=" * 70)
    print("\n".join(READ_RULES))
    print(mc.mem_line("  "))
    rc = 0
    try:
        s82, s61, s67, s78, l47, l70, j47 = load_modules()
        built = s82.build_exposure(l47, l70, j47, audit=False)
        drain(s82, "82")
        expo = built["exposure"]
        del built
        gc.collect()
        print(f"  score: {len(expo):,} employers, "
              f"{int((expo['fq'] == 4).sum()):,} in the top quartile")
        write_summary()
        if "P" in PARTS:
            try:
                counts21 = clip_window(load_pooled(s61.PANEL_YEARS), s61.PANEL_FROM)
                last = str(counts21["year_month"].max())
                if last < PANEL_END:
                    raise RuntimeError(f"the pooled counts end {last}, not {PANEL_END}")
                print(f"  pooled counts: {len(counts21):,} cells, "
                      f"{counts21['year_month'].min()} to {last}")
                part_p(counts21, expo, s61, s78, j47)
            except GateFailed as ex:
                msg = f"PART P: A GATE FAILED; nothing after it in part P ran. {ex}"
                print(f"\n  {msg}")
                FAILURES.append(msg)
                rc = 2
            counts21 = None
            gc.collect()
        if "S" in PARTS:
            try:
                sexc21 = clip_window(load_sex(s61.PANEL_YEARS, s67), s61.PANEL_FROM)
                print(f"  sex counts: {len(sexc21):,} cells, "
                      f"{sexc21['year_month'].min()} to {sexc21['year_month'].max()}")
                part_s(sexc21, expo, s67, s78, j47)
            except GateFailed as ex:
                msg = f"PART S: A GATE FAILED; nothing after it in part S ran. {ex}"
                print(f"\n  {msg}")
                FAILURES.append(msg)
                rc = 2
        for m in (s78, s67, s61, j47):
            drain(m, getattr(m, "__name__", "mod"))
    except BaseException as ex:
        print(f"\n  120 STOPPED: {type(ex).__name__}: {ex}")
        traceback.print_exc()
        FAILURES.append(f"stopped: {type(ex).__name__}: {str(ex)[:200]}")
        rc = rc or 1
    FINISHED = True
    save()
    write_summary()
    print("\n" + (OUT / "120_summary.txt").read_text(encoding="utf-8"))
    if FAILURES and rc == 0:
        rc = 1
    mc.runlog("120_older_reference", rc, (time.time() - T0) / 60)
    print(f"120 done, exit {rc}.")
    return rc


if __name__ == "__main__":
    raise SystemExit(main())
