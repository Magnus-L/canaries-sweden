#!/usr/bin/env python3
"""
114_margins.py -- lane 45, second round (EL67898R1): the two margins made
                  solid. Industry-clustered errors for lanes 43 and 44, and
                  leaving and arrivals at exposed employers for each sex.

======================================================================
  RUNS IN MONA. NO NEW SQL when lanes 43 and 44 have run: every pull is
  read from their caches (D_base, D_out, D_study, D_prior, D_edu) and the
  industry key from I_industry_key.parquet (script 80). A missing cache
  is pulled again through 112/113's own queries. Writes output_114/.
  Budget: about 10 minutes.
======================================================================

QUESTION (ML, 5 Dec 2026). The revision states two things about the
margins, and both must hold under the paper's own standard, which reports
every headline estimate with errors clustered by employer AND by
three-digit industry:
  (1) the young as a whole leave exposed employers somewhat more, and
      this is common to both sexes;
  (2) what sets young women apart is that fewer of them arrive.
Lanes 43 and 44 clustered by employer only, and fitted only the triple
difference women x top x post.

WHAT IT DOES
  A. Rebuilds lane 43's destination panel and lane 44's arrival panel from
     the caches, through 112's and 113's own functions (no logic copied).
  B. GATE: refits the triple differences and requires every coefficient to
     reproduce the exported lane 43 and 44 values within 5e-5. Same data,
     same model, so only the covariance may move. A miss is a FAILURE line
     and the numbers below it are not to be used.
  C. For left (lane 43) and arrived (lane 44), and their parts, four fits:
       female x top x post          (all)    -- the sex gap
       top x post                   (women)  -- women at exposed vs other employers
       top x post                   (men)    -- men at exposed vs other employers
       top x post, sex x post and sex x top terms (both) -- the young as a whole
     each with errors clustered by employer and by three-digit industry.
     Industry: script 80's cascade key; an employer the key cannot resolve
     joins ONE residual group (80's rule), never a cluster of its own, and
     the size of that group is reported.

READ RULE, FIXED BEFORE THE RUN
  (2) holds if 'arrived', female x top x post, has |t| >= 1.96 under the
      industry clustering as well as the employer clustering.
  (1) may be stated as a finding only if 'left', top x post (both), is
      positive with |t| >= 1.96 under both clusterings, and the women and
      men rows do not differ (the triple difference on 'left' stays within
      two industry SEs of zero). Otherwise the paper keeps the current
      wording: imprecise, and no different between the sexes.
  Note: 'left' is leaving the September employer by the next March, per
  person; the first revision's separations were monthly counts relative
  to older colleagues. The older comparison is l75 (raw totals), not here.

DISCLOSURE: margins.csv holds only coefficients, standard errors,
pre-period means and counts of person-years, employers and clusters. In
114_summary.txt any count of 1-4 in a note (for example 113's duplicated
ids) is printed as 'fewer than 5', and so is the unresolved-employer
count. No identifiers, no cells.

EXPORT: output_114/114_summary.txt, margins.csv. (114_log.txt second tier.)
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

OUT = HERE / os.environ.get("CANARIES_114_OUT", "output_114")
OUT.mkdir(parents=True, exist_ok=True)
CACHE = mc.CACHE_DIR
KEY_FILE = "I_industry_key.parquet"
UNRESOLVED = "unresolved"     # script 80: ONE residual group, never a cluster each
GATE_TOL = 5e-5
# WINDOW: lanes 43/44 compared 2023-24 with 2020-21 (the paper's second column). Lane 45b sets
# CANARIES_114_PRE=2022 to compare with September 2022 instead, the window of the headline estimate.
# The coefficient gate against the lane 43/44 exports then does not apply and is switched off.
_pre = os.environ.get("CANARIES_114_PRE", "")
PRE = tuple(int(x) for x in _pre.split(",") if x.strip()) or (2020, 2021)
POST = (2023, 2024)
GATE_ON = PRE == (2020, 2021)

# the exported lane 43 and 44 coefficients (female x top x post, employer clustering)
EXPECT = {
    ("dest", "left", "all"): 0.0031617697160364827,
    ("dest", "none", "all"): 0.007533336068230798,
    ("dest", "other_top", "all"): -0.0004296044382964874,
    ("dest", "other_rest", "all"): -0.004685636422782708,
    ("dest", "other_unsc", "all"): 0.0007436745088847269,
    ("arr", "arrived", "all"): -0.02426142407120453,
    ("arr", "from_other", "all"): -0.006659112854070955,
    ("arr", "from_none", "all"): -0.01760231121713378,
    ("arr", "arrived", "postsec"): -0.014005932511056878,
    ("arr", "arrived", "no_postsec"): -0.014644885110704444,
}
SPLIT = {("dest", "left"), ("dest", "none"), ("arr", "arrived"), ("arr", "from_other"),
         ("arr", "from_none")}

NOTES: list = []
FAILURES: list = []
DONE: list = []
ROWS: list = []
SUMMARY: dict = {}
T0 = time.time()


def _mod(fname: str, name: str):
    import importlib.util
    spec = importlib.util.spec_from_file_location(name, HERE / fname)
    m = importlib.util.module_from_spec(spec)
    sys.modules[name] = m
    spec.loader.exec_module(m)
    return m


s113 = _mod("113_arrivals.py", "s113_for_114")
s112 = s113.s112                       # one instance of 112, the one 113 uses
for m in (s112, s113):
    m.OUT, m.NOTES = OUT, NOTES        # their notes land in this summary


def norm_id(x) -> pd.Series:
    """Script 73's canonical id spelling, used on both sides of the key join."""
    v = pd.Series(x).astype(str).str.strip()
    return v.str.replace(r"\.0$", "", regex=True)


def industry_codes(employers: pd.Series) -> tuple:
    """employer_id -> integer industry code; unresolved employers share one code."""
    key = mc.read_cache(CACHE / KEY_FILE, require=["employer_id", "ind3"])
    if key is None:
        raise RuntimeError(f"{KEY_FILE} is not on the share (script 80 builds it); "
                           "no industry clustering possible, nothing rebuilt here")
    kmap = dict(zip(norm_id(key["employer_id"]), key["ind3"].astype(str)))
    emp = pd.Series(employers.unique())
    ind = norm_id(emp).map(kmap).fillna(UNRESOLVED)
    ind = ind.where(~ind.isin(["", "nan", "None"]), UNRESOLVED)
    code = pd.Series(pd.factorize(ind)[0], index=emp.to_numpy())
    n_unres = int((ind == UNRESOLVED).sum())
    return code, int(ind.nunique()), n_unres, len(emp)


# ----------------------------------------------------------------------
# panels
# ----------------------------------------------------------------------

def panels(conn_box):
    fq_head, fq_all, sexc = s112.employers_and_groups()
    DONE.append("employers")
    dest, arr, gates = [], [], []
    for t in s113.YEARS:
        base = s112.pulled("base", t, s112.q_base, s112.B_COLS, conn_box)
        rel, line = s112.gate_line(t, base, fq_head, sexc)
        gates.append(line)
        print("  gate " + line)
        if rel > 0.001:
            FAILURES.append(f"gate {t}: base pairs miss the L_counts cache by {rel:.4f}")
        out = s112.pulled("out", t, s112.q_outcome, s112.O_COLS, conn_box)
        study = (s112.pulled("study", t, s112.q_study, s112.S_COLS, conn_box)
                 if t + 1 <= s112.LISA_LAST else None)
        dest.append(s112.destinations(t, base, out, study, fq_head, fq_all))
        del out, study
        prior = s112.pulled("prior", t, s113.q_prior, s113.P_COLS, conn_box)
        edu = s113.pulled_text("edu", t, s113.q_edu, s113.EDU_COLS, conn_box)
        arr.append(s113.arrivals(t, base, prior, fq_head, edu))
        del base, prior, edu
        gc.collect()
    SUMMARY["gate"] = gates
    d = pd.concat(dest, ignore_index=True)
    a = pd.concat(arr, ignore_index=True)
    keep = list(PRE) + list(POST)
    d = d[d["t"].isin(keep)].copy()
    a = a[a["t"].isin(keep)].copy()
    d["post"] = d["t"].isin(POST).astype(int)
    a["post"] = a["t"].isin(POST).astype(int)
    d["left"] = (d["dest"] != "same").astype(float)
    d["none"] = d["dest"].isin(["none", "none_study", "none_other"]).astype(float)
    for k in ("other_top", "other_rest", "other_unsc"):
        d[k] = (d["dest"] == k).astype(float)
    return d, a


# ----------------------------------------------------------------------
# fits
# ----------------------------------------------------------------------

def fit(d: pd.DataFrame, y: str, formula: str, term: str) -> dict:
    import statsmodels.formula.api as smf
    d = d.assign(y=d[y].astype(float))
    mod = smf.ols(formula, data=d)
    me = mod.fit(cov_type="cluster", cov_kwds={"groups": d["employer_id"].astype("int64").to_numpy()})
    mi = mod.fit(cov_type="cluster", cov_kwds={"groups": d["ind_code"].astype("int64").to_numpy()})
    return {"coef": float(me.params[term]), "se_employer": float(me.bse[term]),
            "se_industry": float(mi.bse[term]), "n_person_years": int(me.nobs),
            "n_employers": int(d["employer_id"].nunique()),
            "n_industry_clusters": int(d["ind_code"].nunique()),
            "mean_outcome_pre": float(d.loc[d["post"] == 0, "y"].mean())}


def run_fits(d: pd.DataFrame, a: pd.DataFrame) -> None:
    specs = []
    for (src, y, e) in EXPECT:
        specs.append((src, y, e, "all", "y ~ female * top * post", "female:top:post"))
    for (src, y) in sorted(SPLIT):
        specs.append((src, y, "all", "women", "y ~ top * post", "top:post"))
        specs.append((src, y, "all", "men", "y ~ top * post", "top:post"))
        specs.append((src, y, "all", "both", "y ~ top * post + female * post + female:top", "top:post"))
    for src, y, e, sex, formula, term in specs:
        p = d if src == "dest" else a
        if e != "all":
            p = p[p["edu"] == e]
        if sex == "women":
            p = p[p["female"] == 1]
        elif sex == "men":
            p = p[p["female"] == 0]
        try:
            r = fit(p, y, formula, term)
        except Exception as ex:
            FAILURES.append(f"fit {src}/{y}/{e}/{sex}: {type(ex).__name__}: {str(ex)[:120]}")
            continue
        r = {"panel": "lane43_leaving" if src == "dest" else "lane44_arrivals", "outcome": y,
             "edu": e, "sample": sex, "term": term.replace(":", "_x_"), **r}
        if sex == "all" and GATE_ON:
            exp = EXPECT[(src, y, e)]
            r["gate_coef_expected"] = exp
            if abs(r["coef"] - exp) > GATE_TOL:
                FAILURES.append(f"gate {y}/{e}: coefficient {r['coef']:+.5f} does not reproduce "
                                f"the exported {exp:+.5f}")
        ROWS.append(r)
        pd.DataFrame(ROWS).to_csv(OUT / "margins.csv", index=False)   # a late failure loses nothing
        print(f"  {r['panel']:<16} {y:<11} {e:<10} {sex:<6} {r['coef']:+.4f} "
              f"(emp {r['se_employer']:.4f}, ind {r['se_industry']:.4f})")


# ----------------------------------------------------------------------
# summary
# ----------------------------------------------------------------------

def verdicts() -> list:
    m = pd.DataFrame(ROWS)
    if m.empty:
        return []

    def row(panel, y, sample):
        r = m[(m["panel"] == panel) & (m["outcome"] == y) & (m["edu"] == "all") & (m["sample"] == sample)]
        return None if r.empty else r.iloc[0]

    L = []
    a = row("lane44_arrivals", "arrived", "all")
    if a is not None:
        ok = a.coef < 0 and a.coef / a.se_industry <= -1.96 and a.coef / a.se_employer <= -1.96
        L.append(f"  (2) fewer young women arrive: {'HOLDS' if ok else 'DOES NOT HOLD'} under both "
                 f"clusterings (t employer {a.coef / a.se_employer:+.2f}, industry {a.coef / a.se_industry:+.2f})")
    b, g = row("lane43_leaving", "left", "both"), row("lane43_leaving", "left", "all")
    if b is not None and g is not None:
        ok1 = b.coef > 0 and b.coef / b.se_industry >= 1.96 and b.coef / b.se_employer >= 1.96
        ok2 = abs(g.coef) <= 2 * g.se_industry
        L.append(f"  (1) the young leave exposed employers more, alike for both sexes: "
                 f"{'A FINDING' if (ok1 and ok2) else 'NOT ESTABLISHED, keep the imprecise wording'} "
                 f"(both sexes {b.coef:+.4f}, t employer {b.coef / b.se_employer:+.2f}, industry {b.coef / b.se_industry:+.2f})")
        L.append(f"      common to both sexes: {'YES' if ok2 else 'NO'} "
                 f"(women minus men {g.coef:+.4f}, industry SE {g.se_industry:.4f})")
    return L


def small(note: str) -> str:
    """Disclosure: a count of 1-4 at the start of a note's number phrase becomes 'fewer than 5'."""
    return re.sub(r"(?<![\d.,])([1-4]) (duplicated|employers|persons)", r"fewer than 5 \2", note)


def write_summary() -> None:
    L = ["114: THE TWO MARGINS, INDUSTRY CLUSTERING AND EACH SEX (lane 45)", "=" * 72, "",
         f"Parts finished: {' '.join(DONE) or 'none yet'}",
         f"Minutes so far: {(time.time() - T0) / 60:.1f}", ""]
    if "gate" in SUMMARY:
        L += ["GATE 1 (person-employer pairs at headline employers vs L_counts_sex, September):"] + \
             [f"  {x}" for x in SUMMARY["gate"]] + [""]
    if "ind" in SUMMARY:
        L += [f"INDUSTRY: {SUMMARY['ind']}", ""]
    if ROWS:
        L += ["THE NUMBERS: linear probability; SE clustered by employer / by three-digit industry",
              f"  pre {PRE}, post {POST}{'' if GATE_ON else ' (gate 2 off: not the lane 43/44 window)'}; 'all' = women x top x post (gate 2: must reproduce",
              "  lanes 43/44); women / men = top x post within the sex; both = top x post with sex x post and sex x top"]
        for r in ROWS:
            L.append(f"  {r['panel']:<16} {r['outcome']:<11} {r['edu']:<10} {r['sample']:<6} "
                     f"{r['coef']:+.4f} ({r['se_employer']:.4f}) [{r['se_industry']:.4f}]   "
                     f"mean before {r['mean_outcome_pre']:.3f}")
        L += ["", "VERDICTS (read rule fixed in the docstring before the run):"] + verdicts() + [""]
    if NOTES:
        L += ["NOTES:"] + [f"  {small(n)}" for n in NOTES] + [""]
    fails = list(FAILURES)
    if "finished" not in SUMMARY:
        fails.append("run not finished (if the job has stopped, it was killed)")
    L += ["FAILED: " + ("; ".join(fails) if fails else "none")]
    (OUT / "114_summary.txt").write_text("\n".join(L) + "\n", encoding="utf-8")


def main() -> int:
    global T0
    T0 = time.time()
    mc.Tee(OUT / "114_log.txt")
    print("=" * 70)
    print(f"114: MARGINS -> {OUT.name}")
    print("=" * 70)
    write_summary()
    rc, conn_box = 0, []          # a connection opens only if a cache is missing
    try:
        missing = [f"D_{k}_{t}" for t in s113.YEARS for k in ("base", "out", "prior", "edu")
                   + (("study",) if t + 1 <= s112.LISA_LAST else ())
                   if not mc.cache_ok(CACHE / f"D_{k}_{t}.parquet")]
        if missing:
            NOTES.append(f"{len(missing)} caches missing ({', '.join(missing[:6])}...): pulled again")
            conn_box.append(s112.open_conn())
            s112.schema_check(conn_box[0])     # stops in a minute if a column is missing
            s113.schema_check(conn_box[0])
        DONE.append("caches")
        d, a = panels(conn_box)
        DONE.append("panels")
        code, n_ind, n_unres, n_emp = industry_codes(pd.concat([d["employer_id"], a["employer_id"]]))
        d["ind_code"] = d["employer_id"].map(code).astype("int64")
        a["ind_code"] = a["employer_id"].map(code).astype("int64")
        shown = f"{n_unres:,}" if (n_unres == 0 or n_unres >= 5) else "fewer than 5"
        SUMMARY["ind"] = (f"{n_ind} groups incl. the residual; {shown} of {n_emp:,} employers "
                          f"unresolved and pooled in ONE residual group "
                          f"({100 * n_unres / max(n_emp, 1):.1f}%)" if shown != "fewer than 5" else "")
        DONE.append("industry")
        write_summary()
        run_fits(d, a)
        DONE.append("fits")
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
    print(f"114 finished in {(time.time() - T0) / 60:.1f} min, rc={rc}")
    return rc


if __name__ == "__main__":
    sys.exit(main())
