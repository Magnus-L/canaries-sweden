#!/usr/bin/env python3
"""
test_110_second_round.py -- the dry run of script 110 (lanes 41a and 41b).

THE MECHANISM PLANTED. 107's grid: 240 employers, four DAIOE tiers (tier 3
the top quartile), six age bands, two sexes, January 2019 to June 2025.
Young workers (22-25) at top employers fall by FALL from January 2024 and
young women there by FALL_F more; nothing else moves. One extra month,
July 2025, is planted in the caches to prove the window is NOT extended.

WHAT IS CHECKED
  0  a retired cache stops the run before anything is read;
  L  the levels reproduce the world's sums exactly, per band (also the
     pooled 31-69 and the 50-69 band), per group (top, rest, quartile),
     per sex, quarterly and by the paper's periods; nothing after 2025Q2;
  G  the pooled gate STOPS against Table 1 (the world is not Sweden) and
     passes against its own numbers; tau reads the hand triple difference;
  Y  with the same occupation at every age the young-inclusive score is the
     published one (Spearman 1, the same tau); when the young of some
     employers hold another occupation the scores part;
  H  the sex gate, and women, men and the differential;
  F  the path on both grids, half-years (12 x 3 terms, 11 contrasts) and
     quarters (25 x 3 terms, 22 contrasts), each against the same part of
     2019, the planted female fall read from 2024 and nothing before it;
  S  the fallback runs when BOTH path fits fail, and only then;
  main() for both lanes end to end, with no SQL when the caches exist and
  one cached pull when the early sex counts are gone.

    python3 revision/local/test_110_second_round.py
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import _fixtures_trip37 as fx  # noqa: E402

mc, TMP = fx.sandbox("110", ("CANARIES_110_OUT", "CANARIES_107_OUT"))
s110 = fx.load("110_second_round.py", "s110")
s110.OUT = TMP / "out"
s110.CACHE = mc.CACHE_DIR
check = fx.Check()
SHARE = Path(mc.SHARE)

EMPS = list(range(1, 241))
tier = lambda e: e % 4                                          # noqa: E731
size = lambda e: 4.2 if tier(e) == 3 else 1 + (e // 4) % 5     # noqa: E731
fx.install_score(mc, EMPS, tier, size, SHARE)
HIGH = {e for e in EMPS if tier(e) == 3}
FALL, FALL_F = float(np.log(0.85)), float(np.log(0.88))
MONTHS = [f"{y}-{m:02d}" for y in range(2019, 2026) for m in range(1, 13 if y < 2025 else 8)]
LAM = {"22-25": 8, "26-30": 9, "31-34": 7, "35-40": 8, "41-49": 10, "50+": 12}
OLD = ["31-34", "35-40", "41-49", "50+"]

E, Bd, S, M = np.meshgrid(EMPS, list(LAM), ["1", "2"], MONTHS, indexing="ij")
d = pd.DataFrame({"employer_id": E.ravel(), "age_group": Bd.ravel(),
                  "gender": S.ravel(), "year_month": M.ravel()})
lam = (d["age_group"].map(LAM) * d["employer_id"].map(size)).to_numpy(float)
hi = d["employer_id"].isin(HIGH).to_numpy()
y22 = (d["age_group"] == "22-25").to_numpy()
fem = (d["gender"] == "2").to_numpy()
later = d["year_month"].to_numpy() >= "2024-01"
lam = lam * np.exp(FALL * (hi & y22 & later)) * np.exp(FALL_F * (hi & y22 & fem & later))
SX = d.assign(n_emp=fx.poisson_same_noise(lam, 110))
ST = SX.groupby(["employer_id", "year_month", "age_group"])["n_emp"].sum().reset_index()
IN = SX[SX["year_month"] <= "2025-06"]          # what the script may use
STIN = ST[ST["year_month"] <= "2025-06"]


def install(early_sex: bool = True) -> None:
    for y in range(2019, 2026):
        ST[ST["year_month"].str.slice(0, 4) == str(y)].to_parquet(
            mc.CACHE_DIR / f"L_counts_{y}.parquet", index=False)
        f = mc.CACHE_DIR / f"L_counts_sex_{y}.parquet"
        if y >= 2021 or early_sex:
            SX[SX["year_month"].str.slice(0, 4) == str(y)].to_parquet(f, index=False)
        else:
            f.unlink(missing_ok=True)


def reset() -> None:
    s110.NOTES.clear(); s110.FAILURES.clear(); s110.DONE_PARTS.clear()
    s110.SUMMARY.clear()


PULLS = []


def fake_pull(year, conn, s67):
    PULLS.append(year)
    return SX[SX["year_month"].str.slice(0, 4) == str(year)][s110.SEX_COLS].copy()


s110.open_conn = lambda: object()
s110.pull_sex = fake_pull
install()

# ---- 0: a retired cache stops the run --------------------------------
(mc.CACHE_DIR / "L_counts_2020.parquet").rename(mc.CACHE_DIR / "hold.parquet")
try:
    s110.inventory()
    stopped = False
except RuntimeError as ex:
    stopped = "L_counts_2020" in str(ex)
(mc.CACHE_DIR / "hold.parquet").rename(mc.CACHE_DIR / "L_counts_2020.parquet")
check("0: a retired cache stops the run and is named", stopped)
s110.inventory()
check("0: the inventory is written and holds no data",
      (s110.OUT / "110_cache_inventory.txt").exists()
      and "L_counts_2019.parquet" in (s110.OUT / "110_cache_inventory.txt").read_text())

s82, s61, s67, s78, l47, l70, j47 = s110.load_modules()
for m_ in (s82, s61, s67, s78, l47, l70, j47):
    m_.OUT, m_.CACHE = s110.OUT, mc.CACHE_DIR
BUILT = s82.build_exposure(l47, l70, j47, audit=False)
EXPO = BUILT["exposure"]
check("the planted tier is the top quartile", set(EXPO.loc[EXPO["fq"] == 4, "employer_id"]) == HIGH)
FQ = dict(zip(EXPO["employer_id"], EXPO["fq"]))

counts = s110.clip_window(s110.load_counts("L_counts", [2019, 2020] + s61.PANEL_YEARS, s110.COUNT_COLS))
check("the window is clipped at June 2025 although July is cached",
      counts["year_month"].max() == "2025-06" and (ST["year_month"] == "2025-07").any())
counts21 = counts[counts["year_month"] >= s61.PANEL_FROM]
sex_all = s110.sex_counts_all(s61, s67)
check("the sex counts are read from the caches without a pull", PULLS == [] and sex_all["year_month"].max() == "2025-06")

# ---- L ----------------------------------------------------------------
skel = s61.build_skeleton(counts21, "22-25", j47)
employers = set(s78.with_exposure(skel, EXPO)["employer_id"].unique())
q, p = s110.levels(counts, sex_all, EXPO, employers)
BANDMAP = {"22-25": ["22-25"], "26-30": ["26-30"], "31-49": ["31-34", "35-40", "41-49"],
           "50-69": ["50+"], "31-69": OLD}


def members(group):
    if group == "top":
        return {e for e in employers if FQ[e] == 4}
    if group == "rest":
        return {e for e in employers if FQ[e] != 4}
    return {e for e in employers if FQ[e] == int(group[1])}


def hand(band, group, gender, lo, hi_):
    src = STIN if gender == "all" else IN[IN["gender"] == ("2" if gender == "women" else "1")]
    x = src[src["employer_id"].isin(members(group)) & src["age_group"].isin(BANDMAP[band])
            & (src["year_month"] >= lo) & (src["year_month"] <= hi_)]
    return float(x["n_emp"].sum())


def qcell(quarter, band, group, gender):
    return float(q[(q.quarter == quarter) & (q.band == band) & (q.group == group) & (q.gender == gender)]["n_emp"].iloc[0])


QM = {"Q1": ("01", "03"), "Q2": ("04", "06"), "Q3": ("07", "09"), "Q4": ("10", "12")}
cells = [("2019Q1", "22-25", "top", "all"), ("2020Q3", "31-69", "rest", "all"), ("2024Q2", "50-69", "Q4", "women"),
         ("2025Q2", "31-49", "Q1", "men"), ("2022Q4", "26-30", "Q2", "all"), ("2023Q1", "22-25", "rest", "women")]
check("L: the quarterly levels reproduce the world exactly (six cells: bands, groups, sexes)",
      all(abs(qcell(qq, b_, g_, s_) - hand(b_, g_, s_, f"{qq[:4]}-{QM[qq[4:]][0]}", f"{qq[:4]}-{QM[qq[4:]][1]}")) < 1e-9
          for qq, b_, g_, s_ in cells))
check("L: top plus rest equals the four quartiles, and 31-49 plus 50-69 equals 31-69",
      abs(qcell("2021Q2", "22-25", "top", "all") + qcell("2021Q2", "22-25", "rest", "all")
          - sum(qcell("2021Q2", "22-25", f"Q{k}", "all") for k in (1, 2, 3, 4))) < 1e-9
      and abs(qcell("2021Q2", "31-49", "top", "all") + qcell("2021Q2", "50-69", "top", "all")
              - qcell("2021Q2", "31-69", "top", "all")) < 1e-9)
check("L: 26 quarters, 2019Q1 to 2025Q2, nothing after",
      sorted(q["quarter"].unique())[0] == "2019Q1" and sorted(q["quarter"].unique())[-1] == "2025Q2"
      and q["quarter"].nunique() == 26)
pl = p[(p.period == "later") & (p.band == "22-25") & (p.group == "top") & (p.gender == "all")].iloc[0]
check("L: the later period's mean monthly head count is the sum over eighteen months divided by eighteen",
      pl["n_months"] == 18 and abs(pl["mean_monthly"] - hand("22-25", "top", "all", "2024-01", "2025-06") / 18) < 1e-9)
check("L: six periods, no identifier, no cell under the floor",
      set(p["period"]) == {"2019", "2020", "reference", "tightening", "interim", "later"}
      and "employer_id" not in q.columns and "employer_id" not in p.columns
      and bool((q["n_employers"] >= 5).all()) and bool((p["n_employers"] >= 5).all()))
ll = s110.level_lines(p)
check("L: the summary lines print the planted fall of the young at top employers",
      any("22-25" in x and "-1" in x.split("|")[0] for x in ll[1:6]), ll[1] if len(ll) > 1 else "")

# ---- G ----------------------------------------------------------------
try:
    s110.pooled_gate(counts21, EXPO, s61, s78, j47)
    stopped = False
except s110.GateFailed:
    stopped = True
check("G: the pooled gate STOPS against Table 1", stopped)
G0 = pd.read_csv(s110.OUT / "gate_pooled.csv").set_index("quantity")
W = {"post": (G0.loc["post", "coef"], G0.loc["post", "se"]), "tau": (G0.loc["tau", "coef"], G0.loc["tau", "se"])}
s110.GATE = W
reset()
gate_rows = s110.pooled_gate(counts21, EXPO, s61, s78, j47)
gd = {r["quantity"]: (r["coef"], r["se"]) for r in gate_rows}
h_tau = fx.triple_diff(STIN[STIN["year_month"] >= "2021-01"], HIGH, ["22-25"], OLD)
print(f"  tau {gd['tau'][0]:+.4f} ({gd['tau'][1]:.4f}), hand {h_tau:+.4f}; later against reference "
      f"{gd['later_vs_reference'][0]:+.4f} ({gd['later_vs_reference'][1]:.4f})")
check("G: tau reads the hand triple difference (within 0.04) and the planted fall (within 3 SE)",
      abs(gd["tau"][0] - h_tau) < 0.04 and abs(gd["tau"][0] - (FALL + FALL_F / 2)) < 3 * gd["tau"][1] + 0.03)
check("G: later against reference = rb + post, with a standard error from the covariance",
      abs(gd["later_vs_reference"][0] - (gd["rb"][0] + gd["post"][0])) < 1e-9 and gd["later_vs_reference"][1] > 0)

# ---- Y ----------------------------------------------------------------
reset()
rows, cov, facts = s110.part_y(counts21, BUILT, gate_rows, s61, s78, s82, j47)
yd = {(r["young_band"], r["score"], r["quantity"]): r["coef"] for r in rows}
check("Y: with one occupation per employer the two scores agree (Spearman 1, same quartiles)",
      abs(facts["spearman"] - 1) < 1e-9 and facts["same_quartile"] == 1.0 and facts["top_stays_top"] == 1.0,
      f"{facts}")
check("Y: and the young-inclusive tau at 22-25 is the gate's",
      abs(yd[("22-25", "all 2019 workers 22-69", "tau")] - gd["tau"][0]) < 1e-6)
check("Y: both bands are fitted on the young-inclusive score and the published row is kept beside them",
      ("26-30", "all 2019 workers 22-69", "tau") in yd and ("22-25", "published (incumbents 31-69)", "tau") in yd)
check("Y: coverage is reported for all six age bands, each below one (one uncoded worker per cell)",
      len(cov) == 6 and bool((cov["share_scored"] < 1).all()) and bool((cov["share_scored"] > 0.8).all()))
# a world where the young of some non-top employers hold the top occupation
casc = pd.read_parquet(mc.CACHE_DIR / "L_baseline_2019_cascade.parquet")
top_code = fx.tier_codes(SHARE)[3]
movers = [e for e in EMPS if tier(e) == 2][:30]
mask = casc["employer_id"].isin(movers) & casc["age_group"].isin(["22-25", "26-30"]) & (casc["ssyk4"] != "____")
casc2 = casc.copy()
casc2.loc[mask, "ssyk4"] = top_code
casc2.loc[mask, "ssyk3"] = top_code[:3]
B2 = dict(BUILT, casc=casc2)
y2, cov2, tr2, f2 = s110.young_inclusive(B2, s82)
m2 = EXPO[["employer_id", "mix"]].merge(y2[["employer_id", "mix"]], on="employer_id", suffixes=("_p", "_a"))
moved = m2[m2["employer_id"].isin(movers)]
check("Y: when the young hold a more exposed occupation the score of exactly those employers rises",
      bool((moved["mix_a"] > moved["mix_p"]).all())
      and bool(np.allclose(m2[~m2["employer_id"].isin(movers)]["mix_a"], m2[~m2["employer_id"].isin(movers)]["mix_p"]))
      and f2["spearman"] < 1)
check("Y: the transition table carries no identifier and no cell under the floor",
      "employer_id" not in tr2.columns and bool(((tr2["n_employers"].isna()) | (tr2["n_employers"] >= 5)).all()))

# ---- H ----------------------------------------------------------------
sexc21 = sex_all[sex_all["year_month"] >= s61.PANEL_FROM]
try:
    s110.sex_gate(sexc21, EXPO, s67, s78, j47)
    stopped = False
except s110.GateFailed:
    stopped = True
check("H: the sex gate STOPS against Table 1", stopped)
H0 = pd.read_csv(s110.OUT / "gate_sex.csv").set_index(["group", "quantity"])
s110.SEX_GATE = {"post": tuple(H0.loc[("women minus men", "post"), ["coef", "se"]]),
                 "tau": tuple(H0.loc[("women minus men", "tau"), ["coef", "se"]])}
reset()
hrows = s110.sex_gate(sexc21, EXPO, s67, s78, j47)
hd = {(r["group"], r["quantity"]): (r["coef"], r["se"]) for r in hrows}
print(f"  women {hd[('young women', 'tau')][0]:+.4f}, men {hd[('young men', 'tau')][0]:+.4f}, "
      f"differential {hd[('women minus men', 'tau')][0]:+.4f} ({hd[('women minus men', 'tau')][1]:.4f})")
check("H: women = men + differential, and the differential reads the planted female fall (within 3 SE)",
      abs(hd[("young women", "tau")][0] - hd[("young men", "tau")][0] - hd[("women minus men", "tau")][0]) < 1e-9
      and abs(hd[("women minus men", "tau")][0] - FALL_F) < 3 * hd[("women minus men", "tau")][1] + 0.02)

# lane 52: the same specification at 26-30 reports without a gate (no published sex row there)
_keep = (s110.BAND, s110.BAND_TAG, s110.SEX_GATE)
s110.BAND, s110.BAND_TAG = "26-30", "26_30"
s110.SEX_GATE = {"post": (9.9, 9.9), "tau": (9.9, 9.9)}          # a gate that would fail if it were applied
reset()
try:
    h26 = s110.sex_gate(sexc21, EXPO, s67, s78, j47)
    ok26 = True
except s110.GateFailed:
    ok26, h26 = False, []
d26 = {(r["group"], r["quantity"]): (r["coef"], r["se"]) for r in h26}
check("H at 26-30 (lane 52): runs without the 22-25 gate and says so in the notes",
      ok26 and any("no published sex row" in n for n in s110.NOTES))
check("H at 26-30: the differential reads no planted fall (the plant is at 22-25 only)",
      ok26 and abs(d26[("women minus men", "tau")][0]) < 3 * d26[("women minus men", "tau")][1] + 0.02,
      f"{d26.get(('women minus men', 'tau'), (float('nan'),))[0]:+.4f}")
s110.BAND, s110.BAND_TAG, s110.SEX_GATE = _keep
check("H: every group carries both comparisons with standard errors",
      all(hd[(g_, q_)][1] > 0 for g_ in ("young women", "young men", "women minus men")
          for q_ in ("tau", "later_vs_reference")))

# ---- F ----------------------------------------------------------------
reset()
panel = s110.sex_panel_full(sex_all, EXPO, s67, s78, j47)
cols0 = set(panel.columns)
hp, hc, n = s110.female_path(panel, j47, "halfyear")
HP, HC = pd.DataFrame(hp), pd.DataFrame(hc)
check("F: half-years: 12 x 3 term sets plus 3 reference rows; 11 contrasts per set against 2019",
      len(HP) == 12 * 3 + 3 and all((HC["term"] == k).sum() == 11 for k in ("hy", "hf", "hyf")),
      f"{len(HP)} path, {len(HC)} contrasts")
check("F: the panel is handed back without the term columns, ready for the next grid",
      set(panel.columns) == cols0)
hf_ = HC[HC.term == "hyf"].set_index("quarter")
print(f"  half-year female differential against 2019: from 2024 {hf_[hf_.index >= '2024H1']['coef'].mean():+.4f} "
      f"(planted {FALL_F:+.4f}); before {hf_[hf_.index < '2024H1']['coef'].mean():+.4f}")
check("F: half-years read the planted female fall from 2024 (within 0.05) and nothing before (within 0.04)",
      abs(hf_[hf_.index >= "2024H1"]["coef"].mean() - FALL_F) < 0.05
      and abs(hf_[hf_.index < "2024H1"]["coef"].mean()) < 0.04
      and bool((HC["quarter"].str[4:] == HC["against"].str[4:]).all()))
path, contrast, n = s110.female_path(panel, j47, "quarter")
P, C = pd.DataFrame(path), pd.DataFrame(contrast)
check("F: quarters: 25 x 3 term sets plus 3 reference rows; 22 contrasts per set against 2019",
      len(P) == 25 * 3 + 3 and set(P["term"]) == {"hy", "hf", "hyf"}
      and all((C["term"] == k).sum() == 22 for k in ("hy", "hf", "hyf")), f"{len(P)} path, {len(C)} contrasts")
check("F: every contrast reads against the same calendar quarter of 2019",
      bool((C["quarter"].str[4:] == C["against"].str[4:]).all()) and bool((C["against"].str[:4] == "2019").all()))
f = C[C.term == "hyf"].set_index("quarter")
late, early = f[f.index >= "2024Q1"], f[f.index < "2024Q1"]
print(f"  quarterly female differential against 2019: mean from 2024 {late['coef'].mean():+.4f} (planted {FALL_F:+.4f}); "
      f"mean before {early['coef'].mean():+.4f}; largest |t| before {early['t'].abs().max():.2f}")
check("F: the planted female fall is read from 2024 (mean within 0.05) and nothing before it (mean within 0.04)",
      abs(late["coef"].mean() - FALL_F) < 0.05 and abs(early["coef"].mean()) < 0.04)
check("F: the reference quarter enters the contrasts as zero (2022Q1 against 2019Q1 = minus the 2019Q1 coefficient)",
      abs(float(f.loc["2022Q1", "coef"]) + float(P[(P.term == "hyf") & (P.quarter == "2019Q1")]["coef"].iloc[0])) < 1e-9)
check("F: the two grids agree: the mean of a year's quarterly contrasts is near its half-year contrasts (within 0.02)",
      abs(f[f.index.str[:4] == "2024"]["coef"].mean() - hf_[hf_.index.str[:4] == "2024"]["coef"].mean()) < 0.02)
check("F: both covariances are exported under this script's names",
      (s110.OUT / "vcov_s110_sex_path_quarter_22_25.csv").exists()
      and (s110.OUT / "vcov_s110_sex_path_halfyear_22_25.csv").exists())
del panel

# ---- a fit that R "finished" with every coefficient NA is a failure ----
reset()
real_multi = mc.run_fepois_multi
mc.run_fepois_multi = lambda *a, **k: pd.DataFrame({"term": k["terms"], "coef": np.nan, "se": np.nan,
                                                    "n_obs": np.nan, "status": "Error: cannot allocate vector"})
g_, v_ = s110.fit(counts21.head(50).assign(employer_id=1), "nan_table", ["x"], ("a",))
mc.run_fepois_multi = real_multi
check("an R table whose coefficients are all NA is recorded as a failed fit, not a result",
      g_ is None and v_ is None and any("nan_table" in f_ for f_ in s110.FAILURES))
reset()
s110.FINISHED = False
s110.write_summary()
check("an interim summary carries a FAILED line, so a killed job is re-run and not skipped",
      "FAILED: run not finished" in (s110.OUT / "110_summary.txt").read_text())

# ---- S: only when F fails --------------------------------------------
reset()
srows = s110.sex_separate(sex_all, EXPO, s78, j47)
Sd = pd.DataFrame(srows)
sv = Sd[Sd.kind == "vs_2019"]
w24 = sv[(sv.sex == "women") & (sv.quarter >= "2024Q1")]["coef"].mean()
m24 = sv[(sv.sex == "men") & (sv.quarter >= "2024Q1")]["coef"].mean()
print(f"  separate fits from 2024 against 2019: women {w24:+.4f} (planted {FALL + FALL_F:+.4f}), men {m24:+.4f} (planted {FALL:+.4f})")
check("S: the separate fits read each sex's planted fall (within 0.06)",
      abs(w24 - (FALL + FALL_F)) < 0.06 and abs(m24 - FALL) < 0.06)

# ---- main(), lane a, caches present ----------------------------------
print("\n--- main(), lane 41a (L G Y) ---")
reset(); PULLS.clear()
s110.PARTS = "LGY"
_stdout = sys.stdout
rc = s110.main()
sys.stdout = _stdout
summ = (s110.OUT / "110_summary.txt").read_text()
check("lane a: main() returns 0 with no SQL", rc == 0 and PULLS == [], f"rc {rc}; {s110.FAILURES}")
check("lane a: the summary prints G, L and Y and no failure",
      "G. THE POOLED GATE" in summ and "L. LEVELS" in summ and "Y. THE EXPOSURE SCORE" in summ
      and "FAILED" not in summ and "H. THE SEX GATE" not in summ and "run not finished" not in summ)
check("lane a: every export is on disk",
      all((s110.OUT / n_).exists() for n_ in ("levels_quarterly.csv", "levels_periods.csv", "gate_pooled.csv",
                                             "young_exposure.csv", "young_coverage.csv", "young_transition.csv")))

# ---- main(), lane b, early sex caches retired, the full fit failing ----
print("\n--- main(), lane 41b (H F), early sex caches gone, the full fit made to fail ---")
install(early_sex=False)
reset(); PULLS.clear()
s110.PARTS = "HF"
real_fit = s110.fit


def failing_fit(b, tag, terms, fes, nthreads=0):
    if tag.startswith("sex_path_"):
        s110.FAILURES.append(f"fit {tag}")
        return None, None
    return real_fit(b, tag, terms, fes, nthreads)


s110.fit = failing_fit
rc = s110.main()
sys.stdout = _stdout
summ = (s110.OUT / "110_summary.txt").read_text()
check("lane b: the early sex counts are pulled once each and cached",
      sorted(PULLS) == [2019, 2020] and all((mc.CACHE_DIR / f"L_counts_sex_{y}.parquet").exists() for y in (2019, 2020)))
check("lane b: both failed path fits are reported (exit 1), the gate still printed, and the fallback ran",
      rc == 1 and "H. THE SEX GATE" in summ and "S. FALLBACK" in summ and "FAILED: " in summ
      and "NOT the triple difference" in summ and (s110.OUT / "sex_separate_path.csv").exists())

print("\n--- main(), lane 41b again, the full fit working, caches now present ---")
s110.fit = real_fit
reset(); PULLS.clear()
(s110.OUT / "sex_separate_path.csv").unlink()
rc = s110.main()
sys.stdout = _stdout
summ = (s110.OUT / "110_summary.txt").read_text()
check("lane b: main() returns 0, reads the caches, prints H and F, and does NOT run the fallback",
      rc == 0 and PULLS == [] and "F. THE FEMALE PATH by halfyear" in summ and "F. THE FEMALE PATH by quarter" in summ and "S. FALLBACK" not in summ
      and not (s110.OUT / "sex_separate_path.csv").exists() and "FAILED" not in summ, f"rc {rc}; {s110.FAILURES}")
outs = [pd.read_csv(s110.OUT / n_) for n_ in ("gate_sex.csv", "female_path_full.csv", "female_path_full_vs2019.csv",
                                                    "female_path_halfyear.csv", "female_path_halfyear_vs2019.csv")]
check("lane b: no identifier in any export",
      not any(c in f_.columns for f_ in outs for c in ("employer_id", "fe_emp_t", "fq")))

# ---- M, X, E: a world with a monetary effect at OTHER employers ----------
print("\n=== the monetary world: young at tier-1 and tier-2 employers fall from April 2022; six entrants ===")
import hashlib
MF = float(np.log(0.90))
codes = fx.tier_codes(SHARE)
zf = pd.DataFrame({"ssyk3": [codes[k][:3] for k in range(4)],
                   "zens_chol_cum8": [0.2, 0.9, 0.9, 0.3], "zens_sign_cum8": [1.0, 3.9, 3.9, 1.5],
                   "zens_chol_max": [0.05, 0.16, 0.16, 0.06]})
# Tiers 1 and 2 share the highest score: one tier alone holds under a quarter of
# incumbent employment, and the employment-weighted top quartile must hold a quarter.
zf.to_stata(SHARE / "zens_ssyk3.dta", write_index=False, version=118)
MON = {e for e in EMPS if tier(e) in (1, 2)}
lam_m = lam * np.exp(MF * (d["employer_id"].isin(MON).to_numpy() & y22 & (d["year_month"].to_numpy() >= "2022-04")))
SXM = d.assign(n_emp=fx.poisson_same_noise(lam_m, 110))
NEW = list(range(1001, 1007))                               # six employers born in 2021
En, Bn, Sn, Mn = np.meshgrid(NEW, list(LAM), ["1", "2"], [m for m in MONTHS if m >= "2021-01"], indexing="ij")
newc = pd.DataFrame({"employer_id": En.ravel(), "age_group": Bn.ravel(), "gender": Sn.ravel(),
                     "year_month": Mn.ravel()})
newc["n_emp"] = np.where(newc["age_group"] == "22-25", 9, 2)
SXM = pd.concat([SXM, newc], ignore_index=True)
STM = SXM.groupby(["employer_id", "year_month", "age_group"])["n_emp"].sum().reset_index()
for y in range(2019, 2026):
    STM[STM["year_month"].str.slice(0, 4) == str(y)].to_parquet(mc.CACHE_DIR / f"L_counts_{y}.parquet", index=False)
    SXM[SXM["year_month"].str.slice(0, 4) == str(y)].to_parquet(mc.CACHE_DIR / f"L_counts_sex_{y}.parquet", index=False)
pd.DataFrame({"employer_id": EMPS + NEW,
              "ind3": ["100" if (e * 7) % 3 == 0 else "200" for e in EMPS + NEW],
              "source": "Ftg_2019"}).to_parquet(mc.CACHE_DIR / "I_industry_key.parquet", index=False)
reset()
countsM = s110.clip_window(s110.load_counts("L_counts", [2019, 2020] + s61.PANEL_YEARS, s110.COUNT_COLS))
countsM21 = countsM[countsM["year_month"] >= s61.PANEL_FROM]
s110.ZENS_SHA256 = "0" * 64
try:
    s110.monetary_score(BUILT, s82)
    refused = False
except RuntimeError as ex:
    refused = "SHA-256" in str(ex)
check("M: a sensitivity file with another hash is refused before it is read", refused)
s110.ZENS_SHA256 = hashlib.sha256((SHARE / "zens_ssyk3.dta").read_bytes()).hexdigest()
grows, _ = s110.eq2_fit(countsM21, EXPO, "22-25", "gateM_22_25", s61, s78, j47)
for r in grows:
    r["score"] = "published (incumbents 31-69)"
gM = {r["quantity"]: (r["coef"], r["se"]) for r in grows}
mrows, mf, ms = s110.part_m(countsM21, BUILT, grows, s61, s78, s82, j47)
check("M: the top monetary quartile is the planted tier, and none of it is top AI",
      set(ms.loc[ms["mhigh"] == 1, "employer_id"]) == MON and mf["top_ai_also_top_m"] == 0.0
      and mf["n_scored"] == mf["n_exposure"] == 240)
MR = pd.DataFrame(mrows)
def mq(band, mcol, who, qty):
    r = MR[(MR.young_band == band) & (MR.monetary_measure == mcol) & (MR.indicator == who) & (MR.quantity == qty)]
    return float(r["coef"].iloc[0]), float(r["se"].iloc[0])
print(f"  monetary tightening term {mq('22-25', 'mhigh', 'monetary sensitivity', 'rb')[0]:+.4f} (planted {MF:+.4f}); "
      f"monetary tau {mq('22-25', 'mhigh', 'monetary sensitivity', 'tau')[0]:+.4f}; "
      f"AI tau with it {mq('22-25', 'mhigh', 'AI exposure', 'tau')[0]:+.4f}, alone {gM['tau'][0]:+.4f}")
check("M: the monetary indicator reads the planted fall at the tightening (within 3 SE) and no later step",
      abs(mq("22-25", "mhigh", "monetary sensitivity", "rb")[0] - MF) < 3 * mq("22-25", "mhigh", "monetary sensitivity", "rb")[1] + 0.02
      and abs(mq("22-25", "mhigh", "monetary sensitivity", "tau")[0]) < 3 * mq("22-25", "mhigh", "monetary sensitivity", "tau")[1])
check("M: the AI estimate is unmoved by an effect that sits at other employers (within 0.01)",
      abs(mq("22-25", "mhigh", "AI exposure", "tau")[0] - gM["tau"][0]) < 0.01)
check("M: the baseline is the gate's fit, and every specification is in the export",
      abs(mq("22-25", "none", "AI exposure", "tau")[0] - gM["tau"][0]) < 1e-12
      and {(a, b_) for a, b_ in zip(MR.young_band, MR.monetary_measure)}
      == {("22-25", "none"), ("22-25", "mz"), ("22-25", "mz_monthly"), ("22-25", "industry_fe"),
          ("22-25", "industry_fe_mz"), ("22-25", "mhigh"), ("26-30", "mz")}
      and not s110.FAILURES, "; ".join(s110.FAILURES))
mt, mr = mq("22-25", "mz_monthly", "monetary sensitivity", "tau"), mq("22-25", "mz_monthly", "monetary sensitivity", "rb")
print(f"  free monthly path: monetary later-minus-interim {mt[0]:+.4f} ({mt[1]:.4f}); mean slope in the tightening months "
      f"{mr[0]:+.4f} ({mr[1]:.4f}); AI tau {mq('22-25', 'mz_monthly', 'AI exposure', 'tau')[0]:+.4f}")
check("M: with a free monthly path the monetary score takes the planted fall from April 2022 (negative, beyond 2 SE), "
      "shows no later step (3 SE), and the AI estimate is unmoved (within 0.01)",
      mr[0] < -2 * mr[1] and abs(mt[0]) < 3 * mt[1]
      and abs(mq("22-25", "mz_monthly", "AI exposure", "tau")[0] - gM["tau"][0]) < 0.01)
check("M: under industry-by-age-by-month effects the AI estimate with and without the monetary score agree "
      "(within 0.01), on the same employers",
      abs(mq("22-25", "industry_fe_mz", "AI exposure", "tau")[0] - mq("22-25", "industry_fe", "AI exposure", "tau")[0]) < 0.01
      and MR[MR.monetary_measure == "industry_fe"]["n_firms"].iloc[0] == MR[MR.monetary_measure == "industry_fe_mz"]["n_firms"].iloc[0]
      and MR[(MR.monetary_measure == "industry_fe") & (MR.indicator == "monetary sensitivity")].empty)
check("M: the continuous score reads the same sign at the tightening",
      mq("22-25", "mz", "monetary sensitivity", "rb")[0] < 0)
sexM = s110.sex_counts_all(s61, s67)
xrows = s110.part_x(sexM[sexM["year_month"] >= s61.PANEL_FROM], ms, s67, s78, j47)
XR = pd.DataFrame(xrows).set_index(["indicator", "group", "quantity"])
check("X: thirty rows; the AI differential reads the planted female fall and the monetary one nothing (3 SE)",
      len(xrows) == 30
      and abs(XR.loc[("AI exposure", "women minus men", "tau"), "coef"] - FALL_F)
      < 3 * XR.loc[("AI exposure", "women minus men", "tau"), "se"] + 0.02
      and abs(XR.loc[("monetary sensitivity", "women minus men", "tau"), "coef"])
      < 3 * XR.loc[("monetary sensitivity", "women minus men", "tau"), "se"])
ent = s110.entrants(countsM, EXPO)
e25 = ent[(ent.band == "22-25") & (ent.employer_class == "entered after 2019") & (ent.year == "2023")].iloc[0]
hand_new = float(STM[(STM.employer_id.isin(NEW)) & (STM.age_group == "22-25") & (STM.year_month.str[:4] == "2023")]["n_emp"].sum())
hand_all = float(STM[(STM.age_group == "22-25") & (STM.year_month.str[:4] == "2023")]["n_emp"].sum())
check("E: the entrants' share of young person-months is the hand share, and no entrant appears in 2019 or 2020",
      abs(e25["n_emp"] - hand_new) < 1e-9 and abs(e25["share_of_band"] - hand_new / hand_all) < 1e-12
      and e25["n_employers"] == 6
      and ent[(ent.employer_class == "entered after 2019") & (ent.year.isin(["2019", "2020"]))].empty)
check("E: scored employers are split by quartile, bands are 22-25, 26-30 and 31-69, nothing under the floor",
      {"scored Q1", "scored Q4"} <= set(ent["employer_class"]) and set(ent["band"]) == {"22-25", "26-30", "31-69"}
      and bool((ent["n_employers"] >= 5).all()) and "employer_id" not in ent.columns)

print("\n--- main(), lane 41a in full (L G Y M X) on the monetary world ---")
reset(); PULLS.clear()
s110.PARTS, s110.GRIDS = "LGYMX", ["halfyear", "quarter"]
s110.GATE = {"post": gM["post"], "tau": gM["tau"]}
rc = s110.main()
sys.stdout = _stdout
summ = (s110.OUT / "110_summary.txt").read_text()
check("lane a in full: main() returns 0 and the summary prints L, E, G, Y, M and X",
      rc == 0 and all(k in summ for k in ("L. LEVELS", "E. WHERE THE YOUNG WORK", "G. THE POOLED GATE",
                                          "Y. THE EXPOSURE SCORE", "M. MONETARY-POLICY SENSITIVITY",
                                          "X. THE SEX SPECIFICATION"))
      and "FAILED" not in summ, f"rc {rc}; {s110.FAILURES}")
check("lane a in full: the monetary exports are on disk and carry no identifier",
      all((s110.OUT / n_).exists() for n_ in ("monetary.csv", "monetary_sex.csv", "monetary_crosstab.csv", "entrants_yearly.csv"))
      and not any("employer_id" in pd.read_csv(s110.OUT / n_).columns
                  for n_ in ("monetary.csv", "monetary_sex.csv", "monetary_crosstab.csv", "entrants_yearly.csv")))
(SHARE / "zens_ssyk3.dta").rename(SHARE / "zens_hold.dta")
reset()
s110.PARTS = "GM"
rc = s110.main()
sys.stdout = _stdout
summ = (s110.OUT / "110_summary.txt").read_text()
(SHARE / "zens_hold.dta").rename(SHARE / "zens_ssyk3.dta")
check("a missing sensitivity file fails part M alone: the gate still prints and the exit is 1",
      rc == 1 and "G. THE POOLED GATE" in summ and "part M" in summ and "upload zens_ssyk3.dta" in summ)

print("\n--- main(), lane 41c (F by quarter only), the fit made to fail: no fallback, exit 1 ---")
reset(); PULLS.clear()
s110.PARTS, s110.GRIDS = "F", ["quarter"]
s110.fit = failing_fit
rc = s110.main()
sys.stdout = _stdout
summ = (s110.OUT / "110_summary.txt").read_text()
check("lane c: a failed quarterly fit exits 1, names the fit, runs NO fallback and no gate",
      rc == 1 and "FAILED: " in summ and "sex_path_quarter" in summ and "S. FALLBACK" not in summ
      and "H. THE SEX GATE" not in summ and "run not finished" not in summ)
s110.fit = real_fit
check.done()
