#!/usr/bin/env python3
"""
test_114_margins.py -- the dry run of script 114 (lane 45).

THE MECHANISM PLANTED. 107's grid of 240 employers (tier 3 the top
quartile), 60 persons aged 22-25 per employer each September 2019-2024,
half women. From base year 2022 on:
  LEAVING: at TOP employers, BOTH sexes leave by March 6 points more often
           (half of all leavers, extra ones included, have a record at another employer). No sex difference.
  ARRIVING: at TOP employers, WOMEN are 10 points less often new arrivals
           since March (more incumbents). Men unchanged.
Employers sit in 23 industries (by employer id); 12 employers are missing
from the industry key and must share ONE residual group.

WHAT IS CHECKED
  the coefficients reproduce 112's and 113's own did() on the same world
  (the gate) and a perturbed expected value is caught;
  leaving: women x top x post about 0; top x post about +0.06 for women,
  men and both; arrivals: women x top x post about -0.10, women's top x
  post about -0.10, men's about 0;
  23 + 1 industry clusters (one residual), 12 unresolved employers reported;
  industry and employer SEs differ; the verdict lines read the plants;
  no identifier in margins.csv; no SQL; summary ends 'FAILED: none'.

    python3 revision/local/test_114_margins.py
"""
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import _fixtures_trip37 as fx  # noqa: E402

mc, TMP = fx.sandbox("114", ("CANARIES_114_OUT", "CANARIES_113_OUT", "CANARIES_112_OUT",
                             "CANARIES_110_OUT", "CANARIES_107_OUT"))
s114 = fx.load("114_margins.py", "s114")
s113, s112 = s114.s113, s114.s112
for m in (s114, s113, s112):
    m.OUT, m.CACHE = TMP / "out", mc.CACHE_DIR
check = fx.Check()
SHARE = Path(mc.SHARE)
rng = np.random.default_rng(int(os.environ.get("TEST_SEED", "114")))

EMPS = list(range(1, 241))
tier = lambda e: e % 4                                          # noqa: E731
size = lambda e: 4.2 if tier(e) == 3 else 1 + (e // 4) % 5     # noqa: E731
fx.install_score(mc, EMPS, tier, size, SHARE)
TOP = {e for e in EMPS if tier(e) == 3}
MONTHS = [f"{y}-{m:02d}" for y in range(2019, 2026) for m in range(1, 13 if y < 2025 else 7)]
UNRES = set(EMPS[::20])                                          # 12 employers without a code

NPER = 60
BASE, OUT, STUDY, PRIOR, EDU = {}, {}, {}, {}, {}
pid = 0
for t in range(2019, 2025):
    rb, ro, rs, rp, re_ = [], [], [], [], []
    for e in EMPS:
        shock = rng.normal(0, 0.03)          # an employer-year shock, so clustering matters
        for k in range(NPER):
            pid += 1
            f = k % 2
            rb.append((pid, e, 20000, f))
            re_.append((pid, "6" if rng.random() < 0.4 else "4"))
            post = t >= 2022
            p_stay = 0.65 + shock - (0.06 if (post and e in TOP) else 0.0)
            if rng.random() < p_stay:
                ro.append((pid, e, 21000))
            elif rng.random() < 0.5:
                ro.append((pid, EMPS[(e + 3) % 240], 21000))
            rs.append((pid, 0))
            p_inc = 0.60 + shock + (0.10 if (post and e in TOP and f == 1) else 0.0)
            if rng.random() < p_inc:
                rp.append((pid, e, 19000))
            elif rng.random() < 0.6:
                rp.append((pid, EMPS[(e + 7) % 240], 19000))
    BASE[t] = pd.DataFrame(rb, columns=s112.B_COLS)
    OUT[t] = pd.DataFrame(ro, columns=s112.O_COLS)
    STUDY[t] = pd.DataFrame(rs, columns=s112.S_COLS)
    PRIOR[t] = pd.DataFrame(rp, columns=s113.P_COLS)
    EDU[t] = pd.DataFrame(re_, columns=s113.EDU_COLS)

LAM = {"22-25": 8, "26-30": 9, "31-34": 7, "35-40": 8, "41-49": 10, "50+": 12}
Eb, Bb, Mb = np.meshgrid(EMPS, list(LAM), MONTHS, indexing="ij")
o = pd.DataFrame({"employer_id": Eb.ravel(), "age_group": Bb.ravel(), "year_month": Mb.ravel()})
o["n_emp"] = fx.poisson_same_noise(o["age_group"].map(LAM).to_numpy(float)
                                   * o["employer_id"].map(size).to_numpy(float), 115)
SX = o.assign(gender="1")
for y in range(2019, 2026):
    o[o.year_month.str.slice(0, 4) == str(y)].to_parquet(mc.CACHE_DIR / f"L_counts_{y}.parquet", index=False)
    sx = SX[SX.year_month.str.slice(0, 4) == str(y)].copy()
    if y in BASE:
        sx = sx[~((sx.year_month == f"{y}-09") & (sx.age_group == "22-25"))]
        add = (BASE[y].groupby(["employer_id", "female"]).size().rename("n_emp").reset_index()
               .assign(age_group="22-25", year_month=f"{y}-09",
                       gender=lambda d: np.where(d.female == 1, "2", "1")))
        sx = pd.concat([sx, add[["employer_id", "year_month", "age_group", "n_emp", "gender"]]])
    sx.to_parquet(mc.CACHE_DIR / f"L_counts_sex_{y}.parquet", index=False)
key = pd.DataFrame({"employer_id": [e for e in EMPS if e not in UNRES]})
key["ind3"] = (key["employer_id"] % 23 + 100).astype(str)
N_CLUST = key["ind3"].nunique() + 1                              # real groups + the residual
key["source"] = "Ftg_2019"
key.to_parquet(mc.CACHE_DIR / s114.KEY_FILE, index=False)

s112.open_conn = lambda: (_ for _ in ()).throw(RuntimeError("no SQL in the test world"))
s112.q_base = lambda t, c: BASE[t].copy()
s112.q_outcome = lambda t, c: OUT[t].copy()
s112.q_study = lambda t, c: STUDY[t].copy()
s113.q_prior = lambda t, c: PRIOR[t].copy()
s113.q_edu = lambda t, c: EDU[t].copy()
for name, frames, cols in (("base", BASE, s112.B_COLS), ("out", OUT, s112.O_COLS),
                           ("study", STUDY, s112.S_COLS), ("prior", PRIOR, s113.P_COLS)):
    for t, df in frames.items():
        mc.write_cache(df[cols], mc.CACHE_DIR / f"D_{name}_{t}.parquet")   # caches as lanes 43/44 left them
for t, df in EDU.items():
    mc.write_cache(df.astype({"niva": "string"}), mc.CACHE_DIR / f"D_edu_{t}.parquet")

# --- the gate's expected values: 112's and 113's own did() on the same world
d, a = s114.panels([])
s112.DID_OUTCOMES = ["left", "other_top", "other_rest", "other_unsc", "none"]
e43 = s112.did(d.assign(study_any=np.nan)).set_index("outcome")["coef"]
e44 = s113.did(a).set_index(["outcome", "edu"])["coef"]
s114.EXPECT = {k: float(e43[k[1]] if k[0] == "dest" else e44[(k[1], k[2])]) for k in s114.EXPECT}


def reset():
    for x in (s114.NOTES, s114.FAILURES, s114.DONE, s114.ROWS):
        x.clear()
    s114.SUMMARY.clear()


reset()
rc = s114.main()
summ = (TMP / "out" / "114_summary.txt").read_text()
check("main() returns 0", rc == 0, f"rc={rc}")
check("summary ends FAILED: none", summ.strip().splitlines()[-1] == "FAILED: none", summ.strip().splitlines()[-1][:200])
m = pd.read_csv(TMP / "out" / "margins.csv")
check("every gate row reproduces 112/113's did()",
      ((m.loc[m["sample"] == "all", "coef"] - m.loc[m["sample"] == "all", "gate_coef_expected"]).abs() < 1e-9).all())
g = lambda p, y, s: m[(m.panel == p) & (m.outcome == y) & (m.edu == "all") & (m["sample"] == s)].iloc[0]  # noqa: E731
near = lambda r, v: abs(r.coef - v) < 2.5 * r.se_industry + 0.01                                       # noqa: E731
for p, y, s, v in (("lane43_leaving", "left", "all", 0.0), ("lane43_leaving", "left", "both", 0.06),
                   ("lane43_leaving", "left", "women", 0.06), ("lane43_leaving", "left", "men", 0.06),
                   ("lane44_arrivals", "arrived", "all", -0.10), ("lane44_arrivals", "arrived", "women", -0.10),
                   ("lane44_arrivals", "arrived", "men", 0.0)):
    r = g(p, y, s)
    check(f"{y} {s} reads {v:+.2f}", near(r, v), f"{r.coef:+.3f} [{r.se_industry:.3f}]")
check(f"{N_CLUST} industry clusters (real groups + one residual)", (m.n_industry_clusters == N_CLUST).all(), str(m.n_industry_clusters.unique()))
check("12 unresolved employers reported", "12 of 240 employers unresolved" in summ)
check("industry SE differs from employer SE", (m.se_industry - m.se_employer).abs().max() > 1e-4)
check("verdict (2) holds", "(2) fewer young women arrive: HOLDS" in summ)
check("verdict (1) a finding", "(1) the young leave exposed employers more, alike for both sexes: A FINDING" in summ)
check("verdict common to both sexes", "common to both sexes: YES" in summ)
check("disclosure: a duplicated-id count of 1-4 is printed as 'fewer than 5'",
      s114.small("education 2019: 4 duplicated person ids") == "education 2019: fewer than 5 duplicated person ids"
      and s114.small("education 2021: 12 duplicated person ids") == "education 2021: 12 duplicated person ids")
w_, m_, b_ = (g("lane43_leaving", "left", s) for s in ("women", "men", "both"))
check("'both' lies between the women and men rows (audit F6)",
      min(w_.coef, m_.coef) - 0.005 <= b_.coef <= max(w_.coef, m_.coef) + 0.005, f"{b_.coef:+.3f}")
check("no identifier in margins.csv", not ({"person_id", "employer_id"} & set(m.columns)))
print(summ)

# lane 45b: the window override (base 2022) runs with the coefficient gate off
s114.PRE, s114.GATE_ON = (2022,), False
reset()
rc = s114.main()
summ = (TMP / "out" / "114_summary.txt").read_text()
check("window run (pre 2022): returns 0 and ends FAILED: none", rc == 0 and summ.strip().splitlines()[-1] == "FAILED: none")
check("window run says the gate is off", "gate 2 off" in summ)
m2 = pd.read_csv(TMP / "out" / "margins.csv")
r = m2[(m2.outcome == "arrived") & (m2.edu == "all") & (m2["sample"] == "all")].iloc[0]
check("window run reads 0 (the plant is already on in 2022, the new base)", abs(r.coef) < 2.5 * r.se_industry + 0.01, f"{r.coef:+.3f} [{r.se_industry:.3f}]")
s114.PRE, s114.GATE_ON = (2020, 2021), True

# a wrong expected value must be caught
s114.EXPECT[("arr", "arrived", "all")] += 0.001
reset()
s114.main()
summ = (TMP / "out" / "114_summary.txt").read_text()
check("a coefficient that does not reproduce is a FAILURE", "gate arrived/all" in summ.splitlines()[-1],
      summ.splitlines()[-1][:160])
# a missing industry key stops the run with a clear line, after the panels
(mc.CACHE_DIR / s114.KEY_FILE).unlink()
reset()
rc = s114.main()
summ = (TMP / "out" / "114_summary.txt").read_text()
check("a missing industry key is a FAILURE naming the file", rc == 1 and s114.KEY_FILE in summ.splitlines()[-1])
check.done()
