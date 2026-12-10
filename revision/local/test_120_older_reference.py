#!/usr/bin/env python3
"""
test_120_older_reference.py -- the dry run of script 120 (lanes 55a, 55b).

THE MECHANISMS PLANTED. 240 employers on the four DAIOE tiers (tier 3 the
top quartile), six age bands, two sexes, January 2021 to June 2025, plus
one month (July 2025) that must NOT be used.
  FALL    young (22-25) at top employers fall by log 0.85 from January 2024;
  FALL_F  young WOMEN there fall by log 0.88 more;
  OLD50   ages 50-69 at top employers RISE by log 1.25 from December 2022
          (the first interim month), so the older step moves beta_L and
          leaves tau alone: the shape of the 2023Q1 step in Sweden.
  Twelve employers (ids 1-12) have no one aged 31-49 and eight others
  (ids 13-20) no one aged 50-69, so E49 and "E49 with 50-69" are proper
  subsets and the restriction is tested.

WHAT IS CHECKED
  P0  the gate STOPS against Table 1 (the world is not Sweden) and passes
      against its own numbers; it is the paper's panel (all employers that
      hold the young band and any older band);
  P1  older 31-49: E49 drops exactly employers 1-12; tau reads the hand
      triple difference; beta_L reads the planted pooled fall (no older
      step in 31-49); the gate against lane 37a stops on a wrong value;
  P2  older 31-69 on E49: the same employers as P1;
  P3  older 50-69 on E49 with 50-69: drops 13-20 as well; beta_L is the
      31-49 value minus the planted older rise; tau unchanged (within SE);
  S   the sex gate stops and passes as P0; women minus men reads FALL_F on
      both comparisons against every older group; young men's beta_L
      against 50-69 carries the older rise; the 31-49 sex panel holds no
      50+ cell and 47j's bands are restored, also after an exception;
  a fit that returns all-NA coefficients is a failure; an interim summary
  carries a FAILED line; main() for both lanes end to end: exit 0, the
  exports on disk, no identifier, the read-rule verdicts printed; nothing
  after June 2025 is used.

    python3 revision/local/test_120_older_reference.py
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import _fixtures_trip37 as fx  # noqa: E402

mc, TMP = fx.sandbox("120", ("CANARIES_120_OUT", "CANARIES_107_OUT"))
s120 = fx.load("120_older_reference.py", "s120")
s120.OUT = TMP / "out"
s120.CACHE = mc.CACHE_DIR
check = fx.Check()
SHARE = Path(mc.SHARE)
_stdout = sys.stdout

EMPS = list(range(1, 241))
tier = lambda e: e % 4                                          # noqa: E731
size = lambda e: 4.2 if tier(e) == 3 else 1 + (e // 4) % 5     # noqa: E731
fx.install_score(mc, EMPS, tier, size, SHARE)
HIGH = {e for e in EMPS if tier(e) == 3}
NO3149 = set(range(1, 13))
NO50 = set(range(13, 21))
FALL, FALL_F, OLD50 = float(np.log(0.85)), float(np.log(0.88)), float(np.log(1.25))
MONTHS = [f"{y}-{m:02d}" for y in range(2021, 2026) for m in range(1, 13 if y < 2025 else 8)]
LAM = {"22-25": 8, "26-30": 9, "31-34": 7, "35-40": 8, "41-49": 10, "50+": 12}
B3149 = ["31-34", "35-40", "41-49"]

E, Bd, S, M = np.meshgrid(EMPS, list(LAM), ["1", "2"], MONTHS, indexing="ij")
d = pd.DataFrame({"employer_id": E.ravel(), "age_group": Bd.ravel(),
                  "gender": S.ravel(), "year_month": M.ravel()})
lam = (d["age_group"].map(LAM) * d["employer_id"].map(size)).to_numpy(float)
hi = d["employer_id"].isin(HIGH).to_numpy()
y22 = (d["age_group"] == "22-25").to_numpy()
o50 = (d["age_group"] == "50+").to_numpy()
fem = (d["gender"] == "2").to_numpy()
later = d["year_month"].to_numpy() >= "2024-01"
from_int = d["year_month"].to_numpy() >= "2022-12"
lam = (lam * np.exp(FALL * (hi & y22 & later)) * np.exp(FALL_F * (hi & y22 & fem & later))
       * np.exp(OLD50 * (hi & o50 & from_int)))
SX = d.assign(n_emp=fx.poisson_same_noise(lam, 120))
SX = SX[~(SX["employer_id"].isin(NO3149) & SX["age_group"].isin(B3149))
        & ~(SX["employer_id"].isin(NO50) & (SX["age_group"] == "50+"))]
ST = SX.groupby(["employer_id", "year_month", "age_group"])["n_emp"].sum().reset_index()
STIN = ST[ST["year_month"] <= "2025-06"]
for y in range(2021, 2026):
    ST[ST["year_month"].str.slice(0, 4) == str(y)].to_parquet(
        mc.CACHE_DIR / f"L_counts_{y}.parquet", index=False)
    SX[SX["year_month"].str.slice(0, 4) == str(y)].to_parquet(
        mc.CACHE_DIR / f"L_counts_sex_{y}.parquet", index=False)


def reset() -> None:
    for x in (s120.NOTES, s120.FAILURES, s120.ROWS_P, s120.ROWS_S, s120.GATES):
        x.clear()


s82, s61, s67, s78, l47, l70, j47 = s120.load_modules()
for m_ in (s82, s61, s67, s78, l47, l70, j47):
    m_.OUT, m_.CACHE = s120.OUT, mc.CACHE_DIR
EXPO = s82.build_exposure(l47, l70, j47, audit=False)["exposure"]
check("the planted tier is the top quartile", set(EXPO.loc[EXPO["fq"] == 4, "employer_id"]) == HIGH)

counts21 = s120.clip_window(s120.load_pooled(s61.PANEL_YEARS), s61.PANEL_FROM)
check("the pooled window is January 2021 to June 2025 although July is cached",
      counts21["year_month"].min() == "2021-01" and counts21["year_month"].max() == "2025-06")
sexc21 = s120.clip_window(s120.load_sex(s61.PANEL_YEARS, s67), s61.PANEL_FROM)
check("the sex counts are read without a pull and clipped the same way",
      sexc21["year_month"].max() == "2025-06" and not s120.NOTES)


def rows_p():
    return pd.DataFrame(s120.ROWS_P).set_index(["step", "young_band", "older", "quantity"])


def rows_s():
    return pd.DataFrame(s120.ROWS_S).set_index(["step", "older", "group", "quantity"])


# ---- P: gates, first against Table 1, then against the world ----------
reset()
s120.BANDS_P = ["22-25"]
try:
    s120.part_p(counts21, EXPO, s61, s78, j47)
    stopped = False
except s120.GateFailed:
    stopped = True
check("P0: the gate STOPS against Table 1, and before any other fit",
      stopped and set(pd.DataFrame(s120.ROWS_P)["step"]) == {"P0"})
R = rows_p()
check("P0: the export marks the missed gate's rows MISS",
      set(pd.DataFrame(s120.ROWS_P)["gate"]) == {"MISS"})
s120.GATE_P = {"22-25": {k: tuple(R.loc[("P0", "22-25", "31-69", k), ["coef", "se"]]) for k in ("post", "tau", "later_vs_reference")}}
check("P0: the gate prints its arithmetic and says MISS", any("MISS" in g_ for g_ in s120.GATES))

reset()
try:
    s120.part_p(counts21, EXPO, s61, s78, j47)
    stopped = False
except s120.GateFailed:
    stopped = True
R = rows_p()
check("P1: with P0 passing, a wrong lane-37a value stops the part after P1",
      stopped and set(pd.DataFrame(s120.ROWS_P)["step"]) == {"P0", "P1"})
s120.GATE_E49[("22-25", "31-49")] = tuple(R.loc[("P1", "22-25", "31-49", "tau"), ["coef", "se"]])

reset()
try:
    s120.part_p(counts21, EXPO, s61, s78, j47)
    stopped = False
except s120.GateFailed:
    stopped = True
R = rows_p()
check("P2: a wrong lane-37a value stops the part after P2", stopped and "P3" not in set(pd.DataFrame(s120.ROWS_P)["step"]))
s120.GATE_E49[("22-25", "31-69")] = tuple(R.loc[("P2", "22-25", "31-69", "tau"), ["coef", "se"]])

reset()
s120.part_p(counts21, EXPO, s61, s78, j47)
R = pd.DataFrame(s120.ROWS_P)
Ri = rows_p()
check("P: the gate column: P0, P1, P2 pass; P3 no gate",
      dict(R.groupby("step")["gate"].agg(lambda s: "/".join(sorted(set(s)))))
      == {"P0": "pass", "P1": "pass", "P2": "pass", "P3": "no gate"})
check("P: all four steps ran and every gate passed",
      set(R["step"]) == {"P0", "P1", "P2", "P3"} and not s120.FAILURES
      and all("pass" in g_ for g_ in s120.GATES), "; ".join(s120.FAILURES))
nf = R.groupby("step")["n_firms"].first()
check("P: the samples: P0 all 240; E49 drops employers 1-12; 50-69 drops 13-20 too",
      nf["P0"] == 240 and nf["P1"] == 228 and nf["P2"] == 228 and nf["P3"] == 220, dict(nf))


def val(step, older, q):
    return tuple(Ri.loc[(step, "22-25", older, q), ["coef", "se"]])


bl49, ta49 = val("P1", "31-49", "later_vs_reference"), val("P1", "31-49", "tau")
bl69, bl50 = val("P2", "31-69", "later_vs_reference"), val("P3", "50-69", "later_vs_reference")
ta50 = val("P3", "50-69", "tau")
E49 = set(EMPS) - NO3149
h_tau49 = fx.triple_diff(STIN[(STIN.year_month >= "2021-01") & STIN.employer_id.isin(E49)],
                         HIGH, ["22-25"], B3149)
pooled_fall = FALL + float(np.log((1 + np.exp(FALL_F)) / 2))
print(f"  31-49: beta_L {bl49[0]:+.4f} ({bl49[1]:.4f}), tau {ta49[0]:+.4f} (hand {h_tau49:+.4f}); "
      f"31-69 beta_L {bl69[0]:+.4f}; 50-69 beta_L {bl50[0]:+.4f}, tau {ta50[0]:+.4f}; planted pooled fall {pooled_fall:+.4f}")
check("P1: tau against 31-49 reads the hand triple difference (within 0.04)", abs(ta49[0] - h_tau49) < 0.04)
check("P1: beta_L against 31-49 reads the planted pooled fall (no older step there; 3 SE + 0.03)",
      abs(bl49[0] - pooled_fall) < 3 * bl49[1] + 0.03)
check("P3: beta_L against 50-69 is the 31-49 value minus the planted older rise (within 0.05)",
      abs((bl50[0] - bl49[0]) + OLD50) < 0.05)
check("P2: beta_L against 31-69 lies between the 31-49 and the 50-69 values", bl50[0] < bl69[0] < bl49[0])
check("P3: tau against 50-69 is the tau against 31-49 (the older step precedes the interim; within 0.03)",
      abs(ta50[0] - ta49[0]) < 0.03)
check("P: beta_L = rb + post and tau = post - interim, each with an SE",
      all(abs(Ri.loc[(s_, "22-25", o_, "later_vs_reference"), "coef"]
              - Ri.loc[(s_, "22-25", o_, "rb"), "coef"] - Ri.loc[(s_, "22-25", o_, "post"), "coef"]) < 1e-12
          and abs(Ri.loc[(s_, "22-25", o_, "tau"), "coef"]
                  - Ri.loc[(s_, "22-25", o_, "post"), "coef"] + Ri.loc[(s_, "22-25", o_, "interim"), "coef"]) < 1e-12
          and Ri.loc[(s_, "22-25", o_, "tau"), "se"] > 0
          for s_, o_ in (("P0", "31-69"), ("P1", "31-49"), ("P2", "31-69"), ("P3", "50-69"))))
check("P: the covariance of every fit is on disk under this script's names",
      all((s120.OUT / f"vcov_s120_{t_}_22_25.csv").exists()
          for t_ in ("p_gate", "p_r49", "p_r69_e49", "p_r50_e49")))

# ---- P at 26-30 (the second band: its gate keys, tags and E49 count) ----
s120.BANDS_P = ["26-30"]
s120.GATE_P["26-30"] = fx.load("120_older_reference.py", "s120_fresh").GATE_P["26-30"]   # the shipped values
for step_ in ("P0", "P1", "P2"):
    reset()
    try:
        s120.part_p(counts21, EXPO, s61, s78, j47)
        stopped = False
    except s120.GateFailed:
        stopped = True
    R26 = rows_p()
    if step_ == "P0":
        s120.GATE_P["26-30"] = {k: tuple(R26.loc[("P0", "26-30", "31-69", k), ["coef", "se"]])
                                for k in ("post", "tau", "later_vs_reference")}
    else:
        o_ = "31-49" if step_ == "P1" else "31-69"
        s120.GATE_E49[("26-30", o_)] = tuple(R26.loc[(step_, "26-30", o_, "tau"), ["coef", "se"]])
    check(f"P 26-30: the gate after {step_} stops against the shipped value", stopped)
reset()
s120.E49_FIRMS["26-30"] = 228
s120.part_p(counts21, EXPO, s61, s78, j47)
R26 = pd.DataFrame(s120.ROWS_P)
check("P 26-30: four steps, every gate passed, the planted world reads no fall at 26-30 against 31-49",
      set(R26["step"]) == {"P0", "P1", "P2", "P3"} and not s120.FAILURES
      and abs(rows_p().loc[("P1", "26-30", "31-49", "later_vs_reference"), "coef"])
      < 3 * rows_p().loc[("P1", "26-30", "31-49", "later_vs_reference"), "se"] + 0.02)
check("P 26-30: the covariances are on disk under the 26-30 tags",
      all((s120.OUT / f"vcov_s120_{t_}_26_30.csv").exists() for t_ in ("p_gate", "p_r49", "p_r69_e49", "p_r50_e49")))
s120.BANDS_P = ["22-25", "26-30"]

# ---- S ----------------------------------------------------------------
reset()
try:
    s120.part_s(sexc21, EXPO, s67, s78, j47)
    stopped = False
except s120.GateFailed:
    stopped = True
check("S0: the sex gate STOPS against Table 1, before any other fit",
      stopped and set(pd.DataFrame(s120.ROWS_S)["step"]) == {"S0"})
Q = rows_s()
s120.GATE_S = {k: tuple(Q.loc[("S0", "31-69", "women minus men", k), ["coef", "se"]]) for k in ("post", "tau", "later_vs_reference")}
check("47j's older bands are restored after the gate", list(j47.INCUMBENT_BANDS) == s120.OLDER["31-69"])

reset()
s120.part_s(sexc21, EXPO, s67, s78, j47)
Q = rows_s()
QS = pd.DataFrame(s120.ROWS_S)
check("S: all four steps ran and the gate passed",
      set(QS["step"]) == {"S0", "S1", "S2", "S3"} and not s120.FAILURES, "; ".join(s120.FAILURES))
nfs = QS.groupby("step")["n_firms"].first()
check("S: the samples: S0 240; E49S drops 1-12; 50-69 drops 13-20 too",
      nfs["S0"] == 240 and nfs["S1"] == 228 and nfs["S2"] == 228 and nfs["S3"] == 220, dict(nfs))
for step, older in (("S1", "31-49"), ("S2", "31-69"), ("S3", "50-69")):
    for q in ("later_vs_reference", "tau"):
        c, s = Q.loc[(step, older, "women minus men", q), ["coef", "se"]]
        check(f"S: women minus men, {q}, older {older}, reads the planted female fall (3 SE + 0.02)",
              abs(c - FALL_F) < 3 * s + 0.02, f"{c:+.4f} ({s:.4f}) planted {FALL_F:+.4f}")
m49 = Q.loc[("S1", "31-49", "young men", "later_vs_reference"), "coef"]
m50 = Q.loc[("S3", "50-69", "young men", "later_vs_reference"), "coef"]
check("S: young men's beta_L against 50-69 carries the older rise (31-49 value minus it, within 0.05)",
      abs((m50 - m49) + OLD50) < 0.05, f"{m49:+.4f} vs {m50:+.4f}")
check("S: young women = young men + the differential on every row",
      all(abs(Q.loc[(s_, o_, "young women", q_), "coef"] - Q.loc[(s_, o_, "young men", q_), "coef"]
              - Q.loc[(s_, o_, "women minus men", q_), "coef"]) < 1e-12
          for s_, o_ in (("S0", "31-69"), ("S1", "31-49")) for q_ in ("later_vs_reference", "tau")))
p49 = s120.sex_panel(sexc21, "31-49", EXPO, s67, s78, j47)
check("S: the 31-49 sex panel holds no 50+ cell, and 47j's bands are restored",
      "50+" not in set(p49["age_group"]) and list(j47.INCUMBENT_BANDS) == s120.OLDER["31-69"])
del p49
try:
    with s120.older_bands(j47, ["41-49"]):
        raise ValueError("planted")
except ValueError:
    pass
check("older_bands restores 47j's bands after an exception", list(j47.INCUMBENT_BANDS) == s120.OLDER["31-69"])

# ---- failures ----------------------------------------------------------
reset()
real_multi = mc.run_fepois_multi
mc.run_fepois_multi = lambda *a, **k: pd.DataFrame({"term": k["terms"], "coef": np.nan, "se": np.nan,
                                                    "n_obs": np.nan, "status": "Error: cannot allocate vector"})
g_, v_ = s120.fit(counts21.head(50).assign(employer_id=1), "nan_table", ["x"], ("a",))
mc.run_fepois_multi = real_multi
check("an R table whose coefficients are all NA is recorded as a failed fit",
      g_ is None and v_ is None and any("nan_table" in f_ for f_ in s120.FAILURES))
reset()
s120.FINISHED = False
s120.PARTS = "PS"
s120.write_summary()
check("an interim summary carries a FAILED line at the top, so a killed job is re-run",
      (s120.OUT / "120_summary.txt").read_text().find("FAILED: run not finished") != -1)

# ---- main(), both lanes ------------------------------------------------
print("\n--- main(), lane 55a (P) ---")
reset()
s120.PARTS = "P"
rc = s120.main()
sys.stdout = _stdout
summ = (s120.OUT / "120_summary.txt").read_text()
check("lane 55a: exit 0, the summary prints part P, the RP verdict and FAILED: none",
      rc == 0 and "P. EQUATION (1)" in summ and "RP:" in summ and "FAILED: none" in summ
      and "run not finished" not in summ, f"rc {rc}; {s120.FAILURES}")
print("\n--- main(), lane 55b (S) ---")
reset()
s120.PARTS = "S"
rc = s120.main()
sys.stdout = _stdout
summ = (s120.OUT / "120_summary.txt").read_text()
check("lane 55b: exit 0, the summary prints part S, the RS verdict and FAILED: none",
      rc == 0 and "S. EQUATION (2)" in summ and "RS:" in summ and "FAILED: none" in summ, f"rc {rc}; {s120.FAILURES}")
print(summ)
for n_ in ("older_reference.csv", "older_reference_sex.csv"):
    df = pd.read_csv(s120.OUT / n_)
    check(f"{n_}: on disk, no identifier, every row on at least five employers",
          "employer_id" not in df.columns and bool((df["n_firms"] >= 5).all()))
check.done()
