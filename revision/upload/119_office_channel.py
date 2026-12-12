#!/usr/bin/env python3
"""
119_office_channel.py -- lane 51 (EL67898R1): is the fall in young arrivals at
                         exposed employers carried by OFFICE work? A test fixed
                         before the run, with two placebos.

======================================================================
  RUNS IN MONA. NO NEW SQL when lanes 44/45 and script 82 have run: the
  arrival panel is rebuilt from 112/113's caches (D_base, D_prior, D_edu)
  through their own functions, the industry key is I_industry_key.parquet
  (script 80), and the employer's 2019 occupation mix is script 82's
  cascade cache L_baseline_2019_cascade.parquet. A missing cache is pulled
  again through the owning script's own code. Writes output_119/.
  Budget: about 15-30 minutes.
======================================================================

WHY
Lane 45b: over the headline window, young people's arrivals at exposed
(top-quartile) employers fell by 2.8 points (both sexes, |t| 3.8 under
industry clustering) while leaving did not change. Lane 47 (exploratory)
showed fewer young women in office-support jobs at exposed employers. If
generative AI is behind the fall, it should be concentrated where the work
it does best, clerical and office support, is a large part of the job mix.

WHY THIS DESIGN AND NOT THE YOUNG PERSON'S OWN OCCUPATION
A young entrant's occupation code is the weakest thing in the registers: it
comes once a year from LISA, lags new hires and is often missing for the
young (script 116's gate 3 found a whole cohort without current codes).
AGI has no occupation at all. And education tracks finer than the paper's
five broad groups are not used in the paper (agreed with Skans and Sokolow
Romin). So the occupation enters only as a fixed, pre-launch property of the
EMPLOYER, measured on workers whose codes are reliable:

  office intensity = share of the employer's 2019 incumbents (aged 31-69,
  November 2019 declarations) whose occupation is SSYK 2012 major group 4
  (clerical support), among incumbents with a three-digit code. Source:
  script 82's backward cascade (2019, else 2018, ..., 2015; no post-2019
  code: the cache also holds 2020-21 codes, which are dropped here). Employers with fewer than 5 coded incumbents get no value and
  drop out of the fits that use it (the number is reported).

  high office = above the median, the median taken over young person-years
  in each fit sample (window H, W2, fake and R1 each take their own), so
  about half the young are in high-office employers. If fewer than 25 per
  cent are strictly above (a mass of ties at the median), the ties count as
  high. A split covering under 20 or over 80 per cent of person-years is
  degenerate: it is noted, and if it is one the verdict reads (office or
  stem in window H, office in the fake window) there is no verdict.
  Only codes from 2019 back to 2015 count (82's reported backward arm); an
  incumbent coded only in 2020-21 counts as uncoded. Employers absent from
  the November 2019 declarations also have no value.

The arrival outcome is 113's: the person, aged 22-25 with a September main
job at a headline employer, had no record there in March (no code needed).

DESIGN, FIXED BEFORE THE RUN (do not add specifications after seeing results)
  Window H (primary, the headline window as in lane 45b): pre = September
  2022, post = September 2023 and 2024.

  PRIMARY (one number, expected sign NEGATIVE):
    arrived ~ top * post * office_hi + female * post + female * top,
    both sexes; the coefficient on top x post x office_hi, SE clustered by
    employer and by three-digit industry (114's key and residual rule).

  SECONDARY (reported, not read as tests):
    S1 women only, S2 men only: arrived ~ top * post * office_hi
    S3 the sex difference: arrived ~ female * top * post * office_hi, term
       female x top x post x office_hi
    S4 continuous office share (standardised over employers in the sample)
    S5 window W2: pre = 2020, 2021 (the paper's second column)
    R1 only employers with 80 per cent or more of incumbents coded
    and top x post in the primary model (how much of the fall is left at
       low-office exposed employers).

  PLACEBO A (another exposed occupation group, expected ZERO): the primary
    specification with stem_hi in place of office_hi, stem = SSYK 21 and
    25 (science and engineering, and ICT professionals), same median rule.
    And both in one model (horse race), both terms reported.
  PLACEBO B (a fake launch, expected ZERO): the primary specification with
    pre = September 2021, post = September 2022.

  GATE: top x post in 114's 'both' specification on window H must reproduce
  lane 45b's exported -0.028169819267242 within 5e-5 (same panel, same
  model). A miss is a FAILURE line and nothing below it is to be used.

READ RULE, FIXED BEFORE THE RUN
  The office channel is TESTED (may be stated as a finding) only if
    (a) PRIMARY < 0 with |t| >= 1.96 under employer AND industry clustering,
    (b) PLACEBO A (stem_hi alone) has |t| < 1.96 under industry clustering,
    (c) PLACEBO B (fake date) has |t| < 1.96 under industry clustering.
  If (a) fails: NOT SUPPORTED, the clerical reading is dropped from the paper.
  If (a) holds but (b) or (c) fails: NOT ESTABLISHED, stays exploratory.

DISCLOSURE: office_channel.csv holds coefficients, standard errors, pre-
period means and counts of person-years, employers and clusters (all far
above 5). The descriptive table holds employer and person counts and mean
shares by top x office_hi x period; any cell with fewer than 5 employers or 50
person-years is blanked whole. Counts of 1-4 in notes print as 'fewer than 5'.
No identifiers leave the script.

EXPORT: output_119/119_summary.txt, office_channel.csv, office_cells.csv.
(119_log.txt second tier; never the cache.)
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

OUT = HERE / os.environ.get("CANARIES_119_OUT", "output_119")
OUT.mkdir(parents=True, exist_ok=True)
CACHE = mc.CACHE_DIR
CASC_FILE = "L_baseline_2019_cascade.parquet"
CASC_COLS = ["employer_id", "age_group", "ssyk3", "source_year", "n"]
BACKWARD = ("2019", "2018", "2017", "2016", "2015")     # 82's reported arm: no code after 2019
INCUMBENT_BANDS = ("31-34", "35-40", "41-49", "50+")      # 47j's incumbents, 31-69
OFFICE = ("4",)                                          # SSYK 2012 major group 4
STEM = ("21", "25")                                      # science/engineering and ICT professionals
MIN_CODED = 5
FULL_CODED = 0.80
GATE_45B = -0.028169819267242
GATE_TOL = 5e-5
WINDOWS = {"H": ((2022,), (2023, 2024)), "W2": ((2020, 2021), (2023, 2024)),
           "fake": ((2021,), (2022,))}
FLOOR_EMP, FLOOR_PERS = 5, 50

NOTES: list = []
FAILURES: list = []
DONE: list = []
ROWS: list = []
SPLITS: dict = {}
SUMMARY: dict = {}
T0 = time.time()


def _mod(fname: str, name: str):
    import importlib.util
    spec = importlib.util.spec_from_file_location(name, HERE / fname)
    m = importlib.util.module_from_spec(spec)
    sys.modules[name] = m
    spec.loader.exec_module(m)
    return m


s114 = _mod("114_margins.py", "s114_for_119")
s113, s112 = s114.s113, s114.s112
for m in (s112, s113, s114):
    m.OUT, m.NOTES = OUT, NOTES


# ----------------------------------------------------------------------
# inputs
# ----------------------------------------------------------------------

def arrival_panel(conn_box) -> pd.DataFrame:
    """113's arrival panel for every base year, from the caches (114's loop, arrivals only)."""
    fq_head, _, sexc = s112.employers_and_groups()
    parts, gates = [], []
    for t in s113.YEARS:
        base = s112.pulled("base", t, s112.q_base, s112.B_COLS, conn_box)
        rel, line = s112.gate_line(t, base, fq_head, sexc)
        gates.append(line)
        if rel > 0.001:
            FAILURES.append(f"gate {t}: base pairs miss the L_counts cache by {rel:.4f}")
        prior = s112.pulled("prior", t, s113.q_prior, s113.P_COLS, conn_box)
        edu = s113.pulled_text("edu", t, s113.q_edu, s113.EDU_COLS, conn_box)
        parts.append(s113.arrivals(t, base, prior, fq_head, edu))
        del base, prior, edu
        gc.collect()
    SUMMARY["gate1"] = gates
    return pd.concat(parts, ignore_index=True)


def cascade() -> pd.DataFrame:
    c = mc.read_cache(CACHE / CASC_FILE, require=CASC_COLS)
    if c is None:
        NOTES.append(f"{CASC_FILE} not cached: built through script 82's own baseline_cascade()")
        s82 = _mod("82_occupation_route.py", "s82_for_119")
        c = s82.baseline_cascade()
    return c[CASC_COLS]


def employer_mix(c: pd.DataFrame) -> pd.DataFrame:
    """Per employer: incumbents (31-69, Nov 2019), coded share, office and stem shares among coded."""
    c = c[c["age_group"].astype(str).isin(INCUMBENT_BANDS)].copy()
    # ZF: type coercion of a count or key, not a panel fill: the key is filtered IS NOT NULL or n > 0 and a null count means no record on this row.
    c["n"] = pd.to_numeric(c["n"], errors="coerce").fillna(0)
    code = c["ssyk3"].astype(str).str.strip()
    code = code.where(~code.str.fullmatch(r"\d{1,2}").fillna(False), code.str.zfill(3))   # 82's zero-padding
    fwd = ~c["source_year"].astype(str).str.strip().isin(BACKWARD)
    NOTES.append(f"employer mix: {100 * c.loc[fwd, 'n'].sum() / max(c['n'].sum(), 1):.1f}% of incumbent persons "
                 f"have a code only from 2020-21 or none; counted as uncoded (backward arm only, audit F1)")
    coded = code.str.fullmatch(r"\d{3}").fillna(False) & ~fwd
    c["n_coded"] = c["n"].where(coded, 0)
    c["n_office"] = c["n"].where(coded & code.str.startswith(OFFICE), 0)
    c["n_stem"] = c["n"].where(coded & code.str.startswith(STEM), 0)
    e = c.groupby("employer_id")[["n", "n_coded", "n_office", "n_stem"]].sum()
    ok = e["n_coded"] >= MIN_CODED
    e["coded_share"] = e["n_coded"] / e["n"].where(e["n"] > 0)
    e["office_share"] = (e["n_office"] / e["n_coded"]).where(ok)
    e["stem_share"] = (e["n_stem"] / e["n_coded"]).where(ok)
    e.index = s114.norm_id(e.index.to_series()).to_numpy()
    return e[["n", "coded_share", "office_share", "stem_share"]]


def attach(a: pd.DataFrame, mix: pd.DataFrame) -> pd.DataFrame:
    k = s114.norm_id(a["employer_id"])
    for col in ("coded_share", "office_share", "stem_share"):
        a[col] = k.map(mix[col]).to_numpy()
    return a


def wmedian(v: pd.Series) -> float:
    """Median over person-years (each row is one young person-year)."""
    return float(v.median())


def add_split(d: pd.DataFrame, tag: str) -> pd.DataFrame:
    """office_hi / stem_hi above the person-year median of the fit sample; continuous z by employer."""
    d = d[d["office_share"].notna()].copy()
    for s in ("office", "stem"):
        med = wmedian(d[f"{s}_share"])
        hi = d[f"{s}_share"] > med
        if hi.mean() < 0.25:            # a mass of ties at the median: count the ties as high
            hi = d[f"{s}_share"] >= med
        d[f"{s}_hi"] = hi.astype(int)
        SPLITS[f"{tag}:{s}"] = float(hi.mean())
        if not 0.2 <= hi.mean() <= 0.8:
            NOTES.append(f"{tag}: {s}_hi covers {100 * hi.mean():.0f}% of person-years: split degenerate, "
                         f"its terms are not read")
        emp = d.drop_duplicates("employer_id")[f"{s}_share"]
        d[f"{s}_z"] = (d[f"{s}_share"] - emp.mean()) / emp.std()
    return d


def window(a: pd.DataFrame, w: str) -> pd.DataFrame:
    pre, post = WINDOWS[w]
    d = a[a["t"].isin(pre + post)].copy()
    d["post"] = d["t"].isin(post).astype(int)
    return d


# ----------------------------------------------------------------------
# fits
# ----------------------------------------------------------------------

def fit(d, tag, sample, formula, terms, window_name) -> None:
    import statsmodels.formula.api as smf
    d = d.assign(y=d["arrived"].astype(float))
    if d["employer_id"].nunique() < 50:
        (FAILURES if tag in READ_SPECS else NOTES).append(
            f"fit {tag}: only {d['employer_id'].nunique()} employers in the sample, not estimated")
        return
    try:
        mod = smf.ols(formula, data=d)
        me = mod.fit(cov_type="cluster", cov_kwds={"groups": d["employer_id"].astype("int64").to_numpy()})
        mi = mod.fit(cov_type="cluster", cov_kwds={"groups": d["ind_code"].astype("int64").to_numpy()})
    except Exception as ex:                                            # noqa: BLE001
        (FAILURES if tag in READ_SPECS else NOTES).append(f"fit {tag}: {type(ex).__name__}: {str(ex)[:120]}")
        return
    for term in terms:
        ROWS.append({"spec": tag, "window": window_name, "sample": sample, "term": term.replace(":", "_x_"),
                     "coef": float(me.params[term]), "se_employer": float(me.bse[term]),
                     "se_industry": float(mi.bse[term]), "n_person_years": int(me.nobs),
                     "n_employers": int(d["employer_id"].nunique()),
                     "n_industry_clusters": int(d["ind_code"].nunique()),
                     "mean_outcome_pre": float(d.loc[d["post"] == 0, "y"].mean())})
        r = ROWS[-1]
        print(f"  {tag:<14} {sample:<6} {r['term']:<30} {r['coef']:+.4f} "
              f"(emp {r['se_employer']:.4f}, ind {r['se_industry']:.4f})")
    pd.DataFrame(ROWS).to_csv(OUT / "office_channel.csv", index=False)  # a late failure loses nothing


BOTH = "+ female * post + female * top"
READ_SPECS = {"gate_45b", "PRIMARY", "PLACEBO_A", "PLACEBO_B"}   # a failure here is a FAILURE; elsewhere a NOTE
TTO = "top:post:office_hi"


def run_fits(a: pd.DataFrame) -> None:
    # gate: 114's 'both' spec on window H, the full arrival panel (not only employers with a mix)
    h_all = window(a, "H")
    fit(h_all, "gate_45b", "both", "y ~ top * post + female * post + female:top", ["top:post"], "H")
    if not ROWS:
        FAILURES.append("gate 45b: the gate fit did not run; nothing fitted")
        return
    if abs(ROWS[-1]["coef"] - GATE_45B) > GATE_TOL:
        FAILURES.append(f"gate 45b: top x post {ROWS[-1]['coef']:+.6f} does not reproduce {GATE_45B:+.6f}")
        return
    h = add_split(h_all, "H")
    SUMMARY["coverage"] = (len(h), len(h_all), h["employer_id"].nunique(), h_all["employer_id"].nunique())
    fit(h, "baseline_mix", "both", "y ~ top * post" + BOTH, ["top:post"], "H")
    fit(h, "PRIMARY", "both", "y ~ top * post * office_hi" + BOTH, [TTO, "top:post"], "H")
    fit(h[h.female == 1], "S1", "women", "y ~ top * post * office_hi", [TTO], "H")
    fit(h[h.female == 0], "S2", "men", "y ~ top * post * office_hi", [TTO], "H")
    fit(h, "S3", "all", "y ~ female * top * post * office_hi", ["female:top:post:office_hi"], "H")
    fit(h, "S4", "both", "y ~ top * post * office_z" + BOTH, ["top:post:office_z"], "H")
    fit(add_split(window(a, "W2"), "W2"), "S5", "both", "y ~ top * post * office_hi" + BOTH, [TTO], "W2")
    r1 = add_split(h_all[h_all["coded_share"] >= FULL_CODED], "R1")
    fit(r1, "R1", "both", "y ~ top * post * office_hi" + BOTH, [TTO], "H")
    fit(h, "PLACEBO_A", "both", "y ~ top * post * stem_hi" + BOTH, ["top:post:stem_hi"], "H")
    fit(h, "PLACEBO_A_race", "both", "y ~ top * post * office_hi + top * post * stem_hi" + BOTH,
        [TTO, "top:post:stem_hi"], "H")
    fit(add_split(window(a, "fake"), "fake"), "PLACEBO_B", "both", "y ~ top * post * office_hi" + BOTH, [TTO], "fake")


def cells(a: pd.DataFrame) -> pd.DataFrame:
    """Descriptives on window H: young person-years, employers and arrival rates by top x office_hi x period."""
    h = add_split(window(a, "H"), "cells")
    g = h.groupby(["top", "office_hi", "post"]).agg(
        n_person_years=("arrived", "size"), n_employers=("employer_id", "nunique"),
        arrival_rate=("arrived", "mean"), share_women=("female", "mean"),
        office_share_mean=("office_share", "mean"), stem_share_mean=("stem_share", "mean"),
        coded_share_mean=("coded_share", "mean")).reset_index()
    small = (g["n_employers"] < FLOOR_EMP) | (g["n_person_years"] < FLOOR_PERS)
    g.loc[small, [c for c in g.columns if c not in ("top", "office_hi", "post")]] = np.nan
    for c in ("arrival_rate", "share_women", "office_share_mean", "stem_share_mean", "coded_share_mean"):
        g[c] = g[c].round(4)
    return g


# ----------------------------------------------------------------------
# summary
# ----------------------------------------------------------------------

def _row(spec, term):
    r = [x for x in ROWS if x["spec"] == spec and x["term"] == term.replace(":", "_x_")]
    return r[0] if r else None


def verdict() -> list:
    p, pa, pb = _row("PRIMARY", TTO), _row("PLACEBO_A", "top:post:stem_hi"), _row("PLACEBO_B", TTO)
    if p is None or pa is None or pb is None:
        return ["  not all three numbers were estimated: no verdict"]
    if min(p["se_employer"], p["se_industry"], pa["se_industry"], pb["se_industry"]) <= 0:
        return ["  a standard error is zero (a term is not identified): no verdict"]
    bad = [k for k in ("H:office", "H:stem", "fake:office") if not 0.2 <= SPLITS.get(k, -1) <= 0.8]
    if bad:
        return [f"  a split the verdict reads is degenerate ({', '.join(bad)}): no verdict"]
    a = p["coef"] < 0 and p["coef"] / p["se_employer"] <= -1.96 and p["coef"] / p["se_industry"] <= -1.96
    b = abs(pa["coef"] / pa["se_industry"]) < 1.96
    c = abs(pb["coef"] / pb["se_industry"]) < 1.96
    v = "TESTED" if (a and b and c) else ("NOT SUPPORTED" if not a else "NOT ESTABLISHED")
    return [f"  (a) primary negative, both clusterings: {'YES' if a else 'NO'} "
            f"(t employer {p['coef'] / p['se_employer']:+.2f}, industry {p['coef'] / p['se_industry']:+.2f})",
            f"  (b) placebo A (stem) flat: {'YES' if b else 'NO'} (t industry {pa['coef'] / pa['se_industry']:+.2f})",
            f"  (c) placebo B (fake launch Sept 2021) flat: {'YES' if c else 'NO'} "
            f"(t industry {pb['coef'] / pb['se_industry']:+.2f})",
            f"  OFFICE CHANNEL: {v}"]


def write_summary() -> None:
    L = ["119: THE OFFICE CHANNEL IN YOUNG ARRIVALS AT EXPOSED EMPLOYERS (lane 51)", "=" * 72, "",
         f"Parts finished: {' '.join(DONE) or 'none yet'}",
         f"Minutes so far: {(time.time() - T0) / 60:.1f}", ""]
    if "gate1" in SUMMARY:
        L += ["GATE 1 (person-employer pairs at headline employers vs L_counts_sex, September):"] + \
             [f"  {x}" for x in SUMMARY["gate1"]] + [""]
    if "mix" in SUMMARY:
        L += ["EMPLOYER MIX (2019 incumbents 31-69, script 82's backward cascade):", f"  {SUMMARY['mix']}", ""]
    if "coverage" in SUMMARY:
        n, n0, e, e0 = SUMMARY["coverage"]
        L += [f"FIT SAMPLE (window H): {n:,} of {n0:,} young person-years and {e:,} of {e0:,} employers have "
              f"an office share ({MIN_CODED}+ coded incumbents in the November 2019 declarations)", ""]
    if "ind" in SUMMARY:
        L += [f"INDUSTRY: {SUMMARY['ind']}", ""]
    if ROWS:
        L += ["THE NUMBERS: arrived (new at the employer since March), linear probability;",
              "  coef (SE employer) [SE industry]; H = pre Sept 2022, post 2023-24; W2 = pre 2020-21;",
              "  fake = pre 2021, post 2022"]
        for r in ROWS:
            L.append(f"  {r['spec']:<14} {r['window']:<4} {r['sample']:<6} {r['term']:<30} {r['coef']:+.4f} "
                     f"({r['se_employer']:.4f}) [{r['se_industry']:.4f}]  mean before {r['mean_outcome_pre']:.3f}")
        L += ["", "VERDICT (read rule fixed in the docstring before the run):"] + verdict() + [""]
    if "cells" in SUMMARY:
        L += ["CELLS (window H): top, office_hi, post: person-years, employers, arrival rate, office share"]
        for _, r in SUMMARY["cells"].iterrows():
            L.append(f"  top {int(r['top'])} office_hi {int(r['office_hi'])} post {int(r['post'])}: "
                     + ("withheld" if pd.isna(r["n_person_years"]) else
                        f"{r['n_person_years']:,.0f} person-years, {r['n_employers']:,.0f} employers, "
                        f"arrival {r['arrival_rate']:.3f}, office {r['office_share_mean']:.3f}"))
        L += [""]
    L += ["HOW TO READ IT",
          "  top x post x office_hi < 0: the fall in young arrivals at exposed employers is larger where",
          "  clerical work is a large part of the 2019 job mix. The occupation is the employer's, fixed",
          "  before the launch and measured on older workers; no young person's code is used.", ""]
    if NOTES:
        L += ["NOTES:"] + [f"  {s114.small(n)}" for n in NOTES] + [""]
    fails = list(FAILURES)
    if "finished" not in SUMMARY:
        fails.append("run not finished (if the job has stopped, it was killed)")
    L += ["FAILED: " + ("; ".join(fails) if fails else "none")]
    (OUT / "119_summary.txt").write_text("\n".join(L) + "\n", encoding="utf-8")


def main() -> int:
    global T0
    T0 = time.time()
    SPLITS.clear()
    mc.Tee(OUT / "119_log.txt")
    print("=" * 70)
    print(f"119: OFFICE CHANNEL -> {OUT.name}")
    print("=" * 70)
    write_summary()
    rc, conn_box = 0, []
    try:
        missing = [f"D_{k}_{t}" for t in s113.YEARS for k in ("base", "prior", "edu")
                   if not mc.cache_ok(CACHE / f"D_{k}_{t}.parquet")]
        if missing:
            NOTES.append(f"{len(missing)} caches missing ({', '.join(missing[:6])}): pulled again")
            conn_box.append(s112.open_conn())
            s112.schema_check(conn_box[0])
            s113.schema_check(conn_box[0])
        DONE.append("caches")
        a = arrival_panel(conn_box)
        DONE.append("panel")
        mix = employer_mix(cascade())
        SUMMARY["mix"] = (f"{len(mix):,} employers; {int(mix['office_share'].notna().sum()):,} with "
                          f"{MIN_CODED}+ coded incumbents; incumbent-weighted coded share "
                          f"{(mix['coded_share'] * mix['n']).sum() / mix['n'].sum():.3f}; mean office share "
                          f"{mix['office_share'].mean():.3f}, stem share {mix['stem_share'].mean():.3f}")
        a = attach(a, mix)
        code, n_ind, n_unres, n_emp = s114.industry_codes(a["employer_id"])
        a["ind_code"] = a["employer_id"].map(code).astype("int64")
        SUMMARY["ind"] = (f"{n_ind} groups incl. the residual; "
                          f"{n_unres:,} of {n_emp:,} employers unresolved, pooled in ONE residual group"
                          if (n_unres == 0 or n_unres >= 5) else
                          f"{n_ind} groups incl. the residual; fewer than 5 employers unresolved")
        DONE.append("mix")
        write_summary()
        run_fits(a)
        DONE.append("fits")
        if FAILURES:
            raise RuntimeError("a gate or fit failed: no cells written")
        c = cells(a)
        c.to_csv(OUT / "office_cells.csv", index=False)
        SUMMARY["cells"] = c
        SUMMARY["finished"] = True
        if FAILURES:
            rc = 1
    except BaseException as ex:
        print(f"FAILED: {type(ex).__name__}: {ex}")
        traceback.print_exc()
        FAILURES.append(f"{type(ex).__name__}: {str(ex)[:200]}")
        rc = 1
    for c_ in conn_box:
        try:
            c_.close()
        except Exception:
            pass
    write_summary()
    print(f"119 finished in {(time.time() - T0) / 60:.1f} min, rc={rc}")
    return rc


if __name__ == "__main__":
    sys.exit(main())
