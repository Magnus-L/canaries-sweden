#!/usr/bin/env python3
"""
test_126_cash_pay_and_size.py -- the dry run of script 126 (lane 61).

THE MECHANISMS PLANTED. 240 employers on the four DAIOE tiers (tier 3 the
top quartile), six age bands, two sexes, January 2021 to June 2025, plus
one month (July 2025) that must NOT be used. Half of every tier is small
(120 or 60 employees in 2019) and half large (480 or 300); the test cuts
size at 200.
  FALL_S   young (22-25) at SMALL top employers fall by log 0.80 from
           January 2024; at LARGE top employers they do not;
  FALL_F   young WOMEN at every top employer fall by log 0.88 more;
  PENSION  at top employers, ages 50-69 gain UNPAID records carrying a
           pension amount from December 2022 (a quarter of the band's
           head count): the Swedish 2023Q1 step, as records and not as
           employment. On ALL records this lowers beta_L by log(40/37)
           and leaves tau alone; on PAID person-months it is not there.
  Everywhere 3 per cent of counted person-months carry no cash pay, and
  ages 50-69 carry a small unpaid pension count, so the flags are never
  all-or-nothing. A few persons have no sex in the registers: they are in
  the pooled counts and not in the sex counts.

WHAT IS CHECKED
  the SQL text: twelve tables a year, six in 2025, one row per employer,
  person, month and sex before counting, the pension flag only if probed;
  the count gates pass on the paper's own counts and STOP on a short pull
  and on a pull that counts differently;
  main() against Table 1: both fit gates MISS, the parts stop, exit 2, the
  export marks the rows MISS, and no cash-pay or size fit ran;
  main() against the world's own numbers: exit 0; P0, S0 and the 26-30
  gate pass; beta_L on paid person-months reads the planted fall, beta_L on
  all records is lower by the planted pension step, tau is the same on
  both; women minus men reads FALL_F on both record sets; the size classes
  are the planted ones; tau under the cut minus tau above it reads FALL_S
  and women minus men reads FALL_F in both classes; the levels tables
  reproduce the world's sums and show the paid share falling at 50-69;
  a second run pulls nothing (the caches are read); a fit that dies costs
  that fit only; nothing after June 2025 is used; no identifier and no
  cell under the floor is exported.

    python3 revision/local/test_126_cash_pay_and_size.py
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import _fixtures_trip37 as fx  # noqa: E402

mc, TMP = fx.sandbox("126", ("CANARIES_126_OUT", "CANARIES_107_OUT"))
s126 = fx.load("126_cash_pay_and_size.py", "s126")
s126.OUT = TMP / "out"
s126.CACHE = mc.CACHE_DIR
s126.SIZE_CUT = 200.0
check = fx.Check()
SHARE = Path(mc.SHARE)
_stdout = sys.stdout

EMPS = list(range(1, 241))
tier = lambda e: e % 4                                          # noqa: E731
big = lambda e: (e // 8) % 2 == 1                               # noqa: E731
size = lambda e: (8 if big(e) else 2) if tier(e) == 3 else (5 if big(e) else 1)  # noqa: E731
fx.install_score(mc, EMPS, tier, size, SHARE)
# Employer 8 (large, tier 0) started in July 2019: its 2019 counts hold six
# months. Its size must be the mean of those six months (300), not the
# twelve-month mean (150), which would put it under the cut of 200.
_c19 = pd.read_parquet(mc.CACHE_DIR / "L_counts_2019.parquet")
_c19 = _c19[~((_c19["employer_id"] == 8) & (_c19["year_month"] < "2019-07"))]
_c19.to_parquet(mc.CACHE_DIR / "L_counts_2019.parquet", index=False)
HIGH = {e for e in EMPS if tier(e) == 3}
LARGE = {e for e in EMPS if big(e)}
FALL_S, FALL_F = float(np.log(0.80)), float(np.log(0.88))
PEN_EXTRA = 0.25
MONTHS = [f"{y}-{m:02d}" for y in range(2021, 2026) for m in range(1, 13 if y < 2025 else 8)]
LAM = {"22-25": 8, "26-30": 9, "31-34": 7, "35-40": 8, "41-49": 10, "50+": 12}
PEN_STEP = float(np.log((37 + PEN_EXTRA * 12) / 37))          # on the older group 31-69

E, Bd, S, M = np.meshgrid(EMPS, list(LAM), ["1", "2"], MONTHS, indexing="ij")
W = pd.DataFrame({"employer_id": E.ravel(), "age_group": Bd.ravel(),
                  "gender": S.ravel(), "year_month": M.ravel()})
base = (W["age_group"].map(LAM) * W["employer_id"].map(size)).to_numpy(float)
hi = W["employer_id"].isin(HIGH).to_numpy()
small = ~W["employer_id"].isin(LARGE).to_numpy()
y22 = (W["age_group"] == "22-25").to_numpy()
o50 = (W["age_group"] == "50+").to_numpy()
fem = (W["gender"] == "2").to_numpy()
later = W["year_month"].to_numpy() >= "2024-01"
from_int = W["year_month"].to_numpy() >= "2022-12"
lam = base * np.exp(FALL_S * (hi & small & y22 & later)) * np.exp(FALL_F * (hi & y22 & fem & later))
W["n_pay"] = fx.poisson_same_noise(lam, 126)
other_unpaid = np.floor(0.03 * W["n_pay"].to_numpy() + 1e-9).astype(int)
pens = np.where(o50, np.round(0.02 * base).astype(int), 0)
pens = pens + np.where(hi & o50 & from_int, fx.poisson_same_noise(PEN_EXTRA * base, 127), 0)
W["n_nopay_pension"] = pens
W["n_emp"] = W["n_pay"] + other_unpaid + pens
# Employer 6 (rest, small) has young workers on record and none with cash
# pay: under the cash-pay rule it does not hold the young band, so the paid
# panels have one employer fewer than the paper's.
NOPAY_EMP = 6
W.loc[(W["employer_id"] == NOPAY_EMP) & (W["age_group"] == "22-25"), "n_pay"] = 0
# persons without a sex in the registers: one paid person a month, ages 31-34,
# at every tenth employer; in 47L's counts, not in 67's
U = pd.DataFrame([(e, "31-34", "0", m, 1, 0, 1) for e in EMPS if e % 10 == 0 for m in MONTHS],
                 columns=["employer_id", "age_group", "gender", "year_month", "n_pay",
                          "n_nopay_pension", "n_emp"])
W = pd.concat([W, U], ignore_index=True)[s126.PAY_COLS]
WIN = W[W["year_month"] <= "2025-06"]
for y in range(2021, 2026):
    wy = W[W["year_month"].str.slice(0, 4) == str(y)]
    (wy.groupby(["employer_id", "year_month", "age_group"])["n_emp"].sum().reset_index()
     .to_parquet(mc.CACHE_DIR / f"L_counts_{y}.parquet", index=False))
    (wy[wy["gender"] != "0"][s126.SEX_COLS]
     .to_parquet(mc.CACHE_DIR / f"L_counts_sex_{y}.parquet", index=False))

PULLS: list = []


def fake_pull(year, conn, cols, drop_year=None, bump=False):
    PULLS.append(year)
    d = W[W["year_month"].str.slice(0, 4) == str(year)].copy()
    if year == drop_year:
        d = d.iloc[0:0]
    if bump and year == 2023:
        d.loc[d["age_group"] == "50+", "n_emp"] += 1
    return d


ALL_COLS = {s126.PAY_COL, s126.PENSION_COL, "PERIOD"}
s126.open_conn = lambda: type("C", (), {"close": lambda self: None})()
s126.probe_columns = lambda conn: ALL_COLS
s126.pull_year = fake_pull


def clear_pay_caches():
    for f in mc.CACHE_DIR.glob("P_counts_pay_sex_*.parquet"):
        f.unlink()


print("--- the SQL text ---")
q = s126.year_sql(2023, ALL_COLS)
q0 = s126.year_sql(2023, {s126.PAY_COL})
check("twelve monthly tables in 2023, six preliminary ones in 2025",
      q.count("Arb_AGIIndivid2023") == 12 and s126.year_sql(2025, ALL_COLS).count("_prel") == 6)
check("one row per employer, person, month and sex before counting",
      "GROUP BY employer_id, period, person_id, fodelse, gender" in q and "COUNT(*) AS n_emp" in q)
check("the pension flag is built only from a probed column",
      f"agi.{s126.PENSION_COL}" in q and f"agi.{s126.PENSION_COL}" not in q0 and "0 AS has_pension" in q0)
check("a person without a sex is kept, as sex '0'", "ELSE '0' END AS gender" in q)
check("cash pay is the verified column, cast safely",
      f"TRY_CAST(agi.{s126.PAY_COL} AS FLOAT) > 0" in q)

print("\n--- the count gates ---")
s126.GATES.clear()
pay = s126.load_pay("2021-01")
check("the pull is cached per year and clipped to June 2025",
      all((mc.CACHE_DIR / f"P_counts_pay_sex_{y}.parquet").exists() for y in s126.YEARS)
      and max(map(str, pay["year_month"].unique())) == "2025-06" and sorted(PULLS) == s126.YEARS
      and str(pay["year_month"].dtype) == "category")
s126.count_gates(pay)
check("both count gates pass on the paper's own counts",
      len(s126.GATES) == 2 and all(g.endswith("pass") for g in s126.GATES), "; ".join(s126.GATES))
for kw, name in (({"drop_year": 2024}, "a year is missing from the pull"),
                 ({"bump": True}, "the pull counts one more person per cell at 50-69 in 2023")):
    clear_pay_caches()
    s126.pull_year = lambda y, c, cols, kw=kw: fake_pull(y, c, cols, **kw)
    s126.GATES.clear()
    try:
        s126.count_gates(s126.load_pay("2021-01"))
        stopped = False
    except (s126.GateFailed, RuntimeError):
        stopped = True
    bad_year = 2024 if "drop_year" in kw else 2023
    check(f"the run STOPS when {name}, and the wrong year is not cached (the years before it are)",
          stopped and not (mc.CACHE_DIR / f"P_counts_pay_sex_{bad_year}.parquet").exists()
          and (mc.CACHE_DIR / f"P_counts_pay_sex_{bad_year - 1}.parquet").exists())
s126.pull_year = fake_pull
clear_pay_caches()

print("\n--- main() against Table 1: the fit gates must stop the parts ---")
rc = s126.main()
sys.stdout = _stdout
R = pd.read_csv(s126.OUT / "cash_pay_and_size.csv")
summ = (s126.OUT / "126_summary.txt").read_text()
check("exit 2, and only the three gate fits ran",
      rc == 2 and set(R["spec"]) == {"P0", "S0"} and set(R["gate"]) == {"MISS"},
      f"rc {rc}; specs {sorted(set(R['spec']))}; gates {sorted(set(R['gate']))}")
check("the summary prints the gate arithmetic, says MISS and quotes no missed row",
      "MISS" in summ and "A GATE FAILED" in summ and "RC: " not in summ and "RA: not yet" in summ)
check("C2 does not run when the gates of its panels missed, and the summary says so",
      summ.count("C2 pooled: not run") == 1 and summ.count("C2 by sex: not run") == 1)
check("the count gates passed before the fits",
      summ.count("COUNT GATE pooled") == 1 and summ.count("COUNT GATE by sex") == 1
      and summ.count("largest relative deviation 0.00e+00") == 2)

# the world's own numbers become the gates
ix = R.set_index(["spec", "young_band", "group", "quantity"])
s126.GATE_P = {b: {k: tuple(ix.loc[("P0", b, "pooled", k), ["coef", "se"]])
                   for k in ("post", "tau", "later_vs_reference")} for b in ("22-25", "26-30")}
s126.GATE_S = {k: tuple(ix.loc[("S0", "22-25", "women minus men", k), ["coef", "se"]])
               for k in ("post", "tau", "later_vs_reference")}

print("\n--- main() against the world's own numbers ---")
PULLS.clear()
rc = s126.main()
sys.stdout = _stdout
check("the second run pulls nothing: every year is read from the cache", PULLS == [], str(PULLS))
R = pd.read_csv(s126.OUT / "cash_pay_and_size.csv")
summ = (s126.OUT / "126_summary.txt").read_text()
check("exit 0 and no failure", rc == 0 and "FAILED: none" in summ, f"rc {rc}; {s126.FAILURES}")
check("every gated row passes; the others carry no gate",
      set(R.loc[R["spec"].isin(["P0", "S0"]), "gate"]) == {"pass"}
      and set(R.loc[~R["spec"].isin(["P0", "S0"]), "gate"]) == {"no gate"})
check("fourteen fits: P0 and C1 at 22-25 and 26-30, S0 and C1 by sex, four C2 fits, four size fits",
      len(R.drop_duplicates(["spec", "young_band", "records", "size", "group"])[["spec"]]) == 2 + 2 + 3 + 3 + 2 + 6 + 2 + 6
      and len(list(s126.OUT.glob("vcov_s126_*.csv"))) == 14,
      f"{len(list(s126.OUT.glob('vcov_s126_*.csv')))} covariance files")
ix = R.set_index(["spec", "young_band", "records", "size", "group", "quantity"])


def val(spec, band, rec, sz, grp, q):
    return tuple(ix.loc[(spec, band, rec, sz, grp, q), ["coef", "se"]])


bl_all, bl_paid = val("P0", "22-25", "all", "all", "pooled", "later_vs_reference"), val("C1", "22-25", "paid", "all", "pooled", "later_vs_reference")
ta_all, ta_paid = val("P0", "22-25", "all", "all", "pooled", "tau"), val("C1", "22-25", "paid", "all", "pooled", "tau")
# the planted pooled fall: small top employers hold 2 of every 10 young workers
pooled_fall = float(np.log((2 * np.exp(FALL_S) + 8) / 10 * (1 + np.exp(FALL_F)) / 2))
print(f"  beta_L all {bl_all[0]:+.4f} ({bl_all[1]:.4f}), paid {bl_paid[0]:+.4f} ({bl_paid[1]:.4f}); planted fall "
      f"{pooled_fall:+.4f}, planted pension step {PEN_STEP:+.4f}; tau all {ta_all[0]:+.4f}, paid {ta_paid[0]:+.4f}")
check("C1: beta_L on paid person-months reads the planted fall (3 SE + 0.03)",
      abs(bl_paid[0] - pooled_fall) < 3 * bl_paid[1] + 0.03)
check("C1 against P0: beta_L on all records is lower by the planted pension step (within 0.03)",
      abs((bl_all[0] - bl_paid[0]) + PEN_STEP) < 0.03, f"{bl_all[0] - bl_paid[0]:+.4f} vs {-PEN_STEP:+.4f}")
check("C1 against P0: tau is the same on both record sets (the step precedes the interim; within 0.02)",
      abs(ta_all[0] - ta_paid[0]) < 0.02)
check("beta_L = rb + post and tau = post - interim in every fit, each with an SE",
      all(abs(g.set_index("quantity").loc["later_vs_reference", "coef"] - g.set_index("quantity").loc["rb", "coef"]
              - g.set_index("quantity").loc["post", "coef"]) < 1e-9
          and abs(g.set_index("quantity").loc["tau", "coef"] - g.set_index("quantity").loc["post", "coef"]
                  + g.set_index("quantity").loc["interim", "coef"]) < 1e-9
          and (g["se"] > 0).all()
          for _, g in R.groupby(["spec", "young_band", "records", "size", "group"])))
for rec, spec in (("all", "S0"), ("paid", "C1")):
    for q in ("later_vs_reference", "tau"):
        c, s = val(spec, "22-25", rec, "all", "women minus men", q)
        check(f"by sex, {rec} records: women minus men on {q} reads FALL_F (3 SE + 0.03)",
              abs(c - FALL_F) < 3 * s + 0.03, f"{c:+.4f} ({s:.4f}) vs {FALL_F:+.4f}")
# by hand: young women against young men (each against the older of their own
# sex), top against rest, later against interim, on the world's own sums
_d = WIN[WIN["gender"].isin(["1", "2"]) & (WIN["year_month"] >= "2022-12")].assign(
    hi=lambda x: x["employer_id"].isin(HIGH), late=lambda x: x["year_month"] >= "2024-01",
    young=lambda x: x["age_group"] == "22-25")
_d = _d[_d["young"] | _d["age_group"].isin(s126.OLDER)]
_s = _d.groupby(["hi", "late", "gender", "young"])["n_emp"].sum()
_lr = lambda h, l, g: np.log(_s[(h, l, g, True)] / _s[(h, l, g, False)])            # noqa: E731
_dd = lambda g: (_lr(True, True, g) - _lr(True, False, g)) - (_lr(False, True, g) - _lr(False, False, g))  # noqa: E731
hand = float(_dd("2") - _dd("1"))
c, s = val("S0", "22-25", "all", "all", "women minus men", "tau")
check("by sex: the fitted women-minus-men tau equals the raw contrast of the world's own sums (within 0.02)",
      abs(c - hand) < 0.02, f"fit {c:+.4f}, by hand {hand:+.4f}, planted {FALL_F:+.4f}")
m_all, m_paid = val("S0", "22-25", "all", "all", "young men", "later_vs_reference"), val("C1", "22-25", "paid", "all", "young men", "later_vs_reference")
check("by sex: young men's beta_L on all records carries the pension step, on paid it does not (within 0.04)",
      abs((m_all[0] - m_paid[0]) + PEN_STEP) < 0.04, f"{m_all[0] - m_paid[0]:+.4f}")

check("C1 holds one employer fewer than the paper's panel: the one whose young workers carry no cash pay",
      int(R.loc[(R["spec"] == "C1") & (R["young_band"] == "22-25") & (R["group"] == "pooled"), "n_firms"].iloc[0]) == 239
      and int(R.loc[(R["spec"] == "P0") & (R["young_band"] == "22-25"), "n_firms"].iloc[0]) == 240
      and "239 employers hold the young band" in summ)

print("\n--- C2: the panel that ends in December 2024 ---")
for grp, spec0 in (("pooled", "P0"), ("women minus men", "S0")):
    n_full = int(R.loc[(R["spec"] == spec0) & (R["young_band"] == "22-25") & (R["group"] == grp), "n_obs"].iloc[0])
    n_2024 = int(R.loc[(R["spec"] == "C2") & (R["records"] == "all") & (R["group"] == grp), "n_obs"].iloc[0])
    check(f"C2 {grp}, all records: 48 of the 54 months are in the fit",
          abs(n_2024 / n_full - 48 / 54) < 0.005, f"{n_2024:,} of {n_full:,}")
c2a, c2p = val("C2", "22-25", "all", "all", "pooled", "tau"), val("C2", "22-25", "paid", "all", "pooled", "tau")
check("C2: with nothing planted in 2025, tau to 2024 equals tau to June 2025 within 2 SE, on both record sets",
      abs(c2a[0] - ta_all[0]) < 2 * c2a[1] and abs(c2p[0] - ta_paid[0]) < 2 * c2p[1],
      f"all {c2a[0]:+.4f} vs {ta_all[0]:+.4f}; paid {c2p[0]:+.4f} vs {ta_paid[0]:+.4f}")
check("the summary prints the C2 block with all eight lines",
      summ.count("THE SAME FITS ON THE PANEL ENDING 2024-12") == 1
      and summ.split("C2. THE SAME FITS")[1].split("LV.")[0].count("22-25") == 8
      and "missing" not in summ.split("C2. THE SAME FITS")[1].split("LV.")[0])

print("\n--- size ---")
SC = pd.read_csv(s126.OUT / "size_classes.csv").set_index(["size_class", "group"])
check("the size classes are the planted ones: 30 top and 90 rest employers in each",
      SC.loc[("under 100", "top"), "n_employers"] == 30 and SC.loc[("100 or more", "top"), "n_employers"] == 30
      and SC.loc[("under 100", "rest"), "n_employers"] == 90 and SC.loc[("100 or more", "rest"), "n_employers"] == 90
      and "no 2019 count" not in SC.index.get_level_values(0), SC["n_employers"].to_dict())
ts, tl = val("A", "22-25", "all", "under 100", "pooled", "tau"), val("A", "22-25", "all", "100 or more", "pooled", "tau")
print(f"  tau small {ts[0]:+.4f} ({ts[1]:.4f}), large {tl[0]:+.4f} ({tl[1]:.4f}); planted difference {FALL_S:+.4f}")
check("A: tau under the cut minus tau above it reads FALL_S (3 SE of the difference + 0.04)",
      abs((ts[0] - tl[0]) - FALL_S) < 3 * np.sqrt(ts[1] ** 2 + tl[1] ** 2) + 0.04)
check("A: the two size fits hold 120 employers each",
      set(R.loc[R["spec"] == "A", "n_firms"]) == {120})
for sz in ("under 100", "100 or more"):
    c, s = val("A", "22-25", "all", sz, "women minus men", "tau")
    check(f"A by sex, {sz}: women minus men reads FALL_F (3 SE + 0.04)", abs(c - FALL_F) < 3 * s + 0.04,
          f"{c:+.4f} ({s:.4f})")
check("the summary prints the size block with a difference and its SE and the RA line",
      "A. EMPLOYER SIZE IN 2019" in summ and "RA:" in summ and "RA: not yet" not in summ)

print("\n--- the levels ---")
LQ = pd.read_csv(s126.OUT / "levels_pay_quarterly.csv")
LP = pd.read_csv(s126.OUT / "levels_pay_period.csv")
w = WIN[WIN["employer_id"].isin(HIGH) & (WIN["age_group"] == "50+") & WIN["year_month"].isin(["2023-01", "2023-02", "2023-03"])]
r = LQ[(LQ["quarter"] == "2023Q1") & (LQ["group"] == "top") & (LQ["age_group"] == "50-69")].iloc[0]
check("quarterly: 2023Q1, top, 50-69 equals the world's own sums",
      int(r["n_emp"]) == int(w["n_emp"].sum()) and int(r["n_pay"]) == int(w["n_pay"].sum())
      and int(r["n_nopay_pension"]) == int(w["n_nopay_pension"].sum()) and int(r["n_employers"]) == 60)
lp = LP.set_index(["period", "group", "age_group"])
check("by period: the paid share at 50-69 falls at top employers after the reference period and not at the rest",
      lp.loc[("reference", "top", "50-69"), "share_paid"] - lp.loc[("later", "top", "50-69"), "share_paid"] > 0.10
      and abs(lp.loc[("reference", "rest", "50-69"), "share_paid"] - lp.loc[("later", "rest", "50-69"), "share_paid"]) < 0.01)
check("by period: 31-69 is the sum of 31-49 and 50-69, and the months of each period are counted",
      all(abs(lp.loc[(p, g, "31-69"), "n_emp"] - lp.loc[(p, g, "31-49"), "n_emp"] - lp.loc[(p, g, "50-69"), "n_emp"]) < 1e-6
          for p in ("reference", "later") for g in ("top", "rest"))
      and lp.loc[("reference", "top", "22-25"), "months"] == 15 and lp.loc[("later", "top", "22-25"), "months"] == 18)
check("the summary prints the level arithmetic for both comparisons, and the January-to-June shares",
      "later against reference" in summ and "later against interim" in summ and "by year" in summ
      and "    2025H1: 22-25 " in summ and "    2021H1: 22-25 " in summ and "H2:" not in summ)
check("nothing after June 2025 is used",
      LQ["quarter"].max() == "2025Q2" and "2025Q3" not in set(LQ["quarter"]))

print("\n--- disclosure ---")
check("no identifier column in any export",
      not any("employer_id" in pd.read_csv(f).columns for f in s126.OUT.glob("*.csv") if not f.name.startswith("vcov")))
check("no row under the floor: employers and persons",
      bool((R["n_firms"] >= 5).all()) and bool((LQ["n_employers"].isna() | (LQ["n_employers"] >= 5)).all())
      and not LQ["n_nopay_pension"].between(1, 4).any() and not (LQ["n_emp"] - LQ["n_pay"]).between(1, 4).any())
check("the summary carries the read rules, the four RC verdicts and no FAILED line at the top",
      "READ RULES, FIXED BEFORE THE RUN" in summ and "FAILED: run not finished" not in summ
      and summ.count("RC: ") == 4)

print("\n--- disclosure of the head counts, on hand-made tables ---")


def tab(rows, key="quarter"):
    return pd.DataFrame(rows, columns=[key, "group", "age_group", "n_emp", "n_pay", "n_nopay_pension", "n_employers"])


b = s126.blank_small(tab([
    ("2021Q1", "top", "22-25", 100, 97, 2, 40),     # 2 unpaid with pension: that count goes
    ("2021Q2", "top", "22-25", 100, 97, 0, 40),     # 3 unpaid: paid goes (100 - 97), and pension (residual 3)
    ("2021Q3", "top", "22-25", 100, 90, 7, 40),     # residual 100 - 90 - 7 = 3: pension goes
    ("2021Q4", "top", "22-25", 100, 90, 0, 4),      # 4 employers: the row goes
    ("2022Q1", "top", "22-25", 3, 3, 0, 40),        # 3 persons: the row goes
    ("2022Q2", "top", "22-25", 100, 3, 50, 40),     # 3 paid: paid goes
    ("2022Q3", "top", "22-25", 100, 80, 10, 40),    # nothing small: all published
    ("2022Q4", "top", "22-25", 100, 100, 0, 40),    # zeros are published
]), "quarter").set_index("quarter")
nan = lambda q, c: bool(pd.isna(b.loc[q, c]))                          # noqa: E731
check("blank_small: a count of 1 to 4, and a count that subtraction would give, is blank; zeros and large counts stay",
      nan("2021Q1", "n_nopay_pension") and not nan("2021Q1", "n_emp")
      and nan("2021Q2", "n_pay") and nan("2021Q2", "n_nopay_pension") and not nan("2021Q2", "n_emp")
      and nan("2021Q3", "n_nopay_pension") and not nan("2021Q3", "n_pay")
      and all(nan("2021Q4", c) for c in s126.VALS + ["n_employers"])
      and all(nan("2022Q1", c) for c in s126.VALS) and nan("2022Q2", "n_pay") and not nan("2022Q2", "n_nopay_pension")
      and not any(nan("2022Q3", c) for c in s126.VALS) and not any(nan("2022Q4", c) for c in s126.VALS))
tr = s126.blank_small(tab([("2021Q1", "top", "31-49", 100, 90, 0, 40), ("2021Q1", "top", "50-69", 100, 90, 7, 40),
                           ("2021Q1", "top", "31-69", 200, 180, 7, 40), ("2021Q1", "rest", "31-69", 200, 180, 10, 40)]),
                      "quarter").set_index(["group", "age_group"])
check("blank_small: a value blanked in one of 31-49, 50-69 and 31-69 is blanked in all three, in that group only",
      tr.loc["top", "n_nopay_pension"].isna().all() and tr.loc["top", "n_pay"].notna().all()
      and pd.notna(tr.loc[("rest", "31-69"), "n_nopay_pension"]))
# person-months are not persons: nine person-months in a quarter can be three persons
h = tab([("2021Q1", "top", "22-25", 600, 591, 9, 40), ("2021Q2", "top", "22-25", 600, 591, 9, 40),
         ("2021Q3", "top", "22-25", 600, 591, 9, 40)])
h["unpaid"], h["other"] = 9.0, 0.0
for c in s126.VALS + s126.DERIVED:
    h[f"mx_{c}"], h[f"ne_{c}"] = h[c] / 3, 40
h.loc[1, "mx_n_nopay_pension"] = h.loc[1, "mx_unpaid"] = 5.0       # five in one month: at least five persons
h.loc[2, ["mx_n_nopay_pension", "mx_unpaid"]] = 5.0
h.loc[2, ["ne_n_nopay_pension", "ne_unpaid"]] = 3                  # ... but at three employers
hb = s126.blank_small(h, "quarter").set_index("quarter")
check("blank_small: a count is published only if it reaches five in a single month and rests on five employers",
      pd.isna(hb.loc["2021Q1", "n_nopay_pension"]) and pd.isna(hb.loc["2021Q1", "n_pay"])
      and hb.loc["2021Q2", "n_nopay_pension"] == 9 and hb.loc["2021Q2", "n_pay"] == 591
      and pd.isna(hb.loc["2021Q3", "n_nopay_pension"]) and pd.isna(hb.loc["2021Q3", "n_pay"])
      and hb["n_emp"].notna().all())
ALLM = [f"{y}-{m:02d}" for y in range(2021, 2026) for m in range(1, 13 if y < 2025 else 7)]
INP = {s126.slice_of(m): s126.period_of(m) for m in ALLM}
check("slice_of: the last quarter of 2022 is two cells, and every cell lies inside one period",
      s126.slice_of("2022-11") == "2022Q4 (Oct-Nov)" and s126.slice_of("2022-12") == "2022Q4 (Dec)"
      and "2022Q4" not in INP and len({(s126.slice_of(m), s126.period_of(m)) for m in ALLM}) == len(INP)
      and INP["2022Q4 (Dec)"] == "interim" and INP["2022Q1"] == "reference" and INP["2024Q1"] == "later")
qs = [q for q in sorted(INP) if INP[q] == "reference"]


def blanks(vals):
    true = tab([(q, "top", "22-25", 500, 480, v, 40) for q, v in zip(qs, vals)])
    out = s126.second_blank(s126.blank_small(true, "quarter"), true, INP).set_index("quarter")
    return sorted(out.index[out["n_nopay_pension"].isna()]), out


b1, o1 = blanks((9, 3, 12, 6, 11))
check("second_blank: a lone blank (3) takes the smallest published cells with it until the blanks sum to ten",
      b1 == ["2021Q1", "2021Q2", "2021Q4"] and o1["n_emp"].notna().all() and o1["n_pay"].notna().all(), str(b1))
b2, _ = blanks((9, 3, 2, 6, 11))
b3, _ = blanks((9, 3, 12, 7, 11))
b4, _ = blanks((9, 8, 12, 6, 11))
check("second_blank: two blanks summing to five take a third; 3 + 7 is enough; a period without a blank is left alone",
      b2 == ["2021Q2", "2021Q3", "2021Q4"] and b3 == ["2021Q2", "2021Q4"] and b4 == [], f"{b2} {b3} {b4}")
# the exported pair itself
check("exported tables: December 2022 is a cell of its own, and no period holds exactly one blank in any count",
      {"2022Q4 (Oct-Nov)", "2022Q4 (Dec)"} <= set(LQ["quarter"]) and "2022Q4" not in set(LQ["quarter"])
      and set(LQ["quarter"]) == set(INP)
      and all(int(g[c].isna().sum()) != 1
              for _, g in LQ.assign(run=LQ["quarter"].map(INP)).groupby(["run", "group", "age_group"]) for c in s126.VALS))
check("exported tables: the helper columns of the floors are not exported",
      not any(c.startswith(("mx_", "ne_")) or c in ("unpaid", "other") for c in list(LQ.columns) + list(LP.columns)))

print("\n--- late-reported pay in the preliminary months: C1 moves, C2 does not ---")
LATE = float(np.log(0.90))


def late_pull(year, conn, cols):
    """A tenth of the paid young at top employers carry no cash pay yet in
    2025; the counted records are unchanged, so every count gate passes."""
    d = fake_pull(year, conn, cols)
    if year == 2025:
        m = d["employer_id"].isin(HIGH) & (d["age_group"] == "22-25")
        d.loc[m, "n_pay"] = np.round(d.loc[m, "n_pay"] * np.exp(LATE)).astype(int)
    return d


clear_pay_caches()
old_parts = s126.PARTS
s126.PARTS, s126.pull_year = "PC", late_pull
rc = s126.main()
sys.stdout = _stdout
s126.PARTS, s126.pull_year = old_parts, fake_pull
RL = pd.read_csv(s126.OUT / "cash_pay_and_size.csv").set_index(["spec", "records", "group", "quantity"])
summL = (s126.OUT / "126_summary.txt").read_text()
shift = float(np.log((12 + 6 * np.exp(LATE)) / 18))        # six of the eighteen later months
c1L, c2L = RL.loc[("C1", "paid", "pooled", "tau"), "coef"], RL.loc[("C2", "paid", "pooled", "tau"), "coef"]
check("C1 on paid person-months falls by the planted late reporting (within 0.01); C2 is the estimate without it",
      rc == 0 and abs((c1L - ta_paid[0]) - shift) < 0.01 and abs(c2L - c2p[0]) < 1e-6
      and abs(RL.loc[("P0", "all", "pooled", "tau"), "coef"] - ta_all[0]) < 1e-6,
      f"rc {rc}; C1 {c1L:+.4f} against {ta_paid[0]:+.4f} (planted {shift:+.4f}); C2 {c2L:+.4f} against {c2p[0]:+.4f}")
h = {ln.split(":")[0].strip(): ln for ln in summL.splitlines() if ln.startswith("    202") and "H1:" in ln}
gap = lambda y: float(h[f"{y}H1"].split("22-25 ")[1].split("|")[2].split()[0])      # noqa: E731
check("the January-to-June shares show it: at 22-25 the top-minus-rest gap falls in 2025H1 and not in 2024H1",
      gap(2025) - gap(2024) < -0.05 and abs(gap(2024) - gap(2023)) < 0.01, f"{gap(2023):+.4f} {gap(2024):+.4f} {gap(2025):+.4f}")
clear_pay_caches()

print("\n--- a fit that dies costs that fit only ---")
real = mc.run_fepois_multi


def dying(panel, workdir, tag, **kw):
    if tag == "s126_p_paid_22_25":
        raise RuntimeError("planted failure")
    if tag == "s126_s_size_small":
        r_ = real(panel, workdir, tag, **kw)
        r_["coef"] = np.nan
        return r_
    return real(panel, workdir, tag, **kw)


mc.run_fepois_multi = dying
rc = s126.main()
sys.stdout = _stdout
mc.run_fepois_multi = real
R2 = pd.read_csv(s126.OUT / "cash_pay_and_size.csv")
summ2 = (s126.OUT / "126_summary.txt").read_text()
got = set(map(tuple, R2[["spec", "young_band", "records", "size", "group"]].drop_duplicates().to_numpy()))
check("exit 1; the two failed fits are named; an all-NA fit counts as a failure",
      rc == 1 and "fit p_paid_22_25" in summ2 and "fit s_size_small" in summ2)
check("every other fit is in the export: the sex cash-pay fit, the 26-30 fits, three size fits",
      ("C1", "22-25", "paid", "all", "women minus men") in got and ("C1", "26-30", "paid", "all", "pooled") in got
      and ("A", "22-25", "all", "under 100", "pooled") in got and ("A", "22-25", "all", "100 or more", "women minus men") in got
      and ("C1", "22-25", "paid", "all", "pooled") not in got and ("A", "22-25", "all", "under 100", "women minus men") not in got)
check("a missing fit is 'missing' in the summary, never a zero", "missing" in summ2)

print("\n--- without the pension column ---")
clear_pay_caches()
s126.probe_columns = lambda conn: {s126.PAY_COL, "PERIOD"}
old_parts = s126.PARTS
s126.PARTS = "P"
s126.pull_year = lambda y, c, cols: fake_pull(y, c, cols).assign(n_nopay_pension=0)
rc = s126.main()
sys.stdout = _stdout
s126.PARTS = old_parts
summ3 = (s126.OUT / "126_summary.txt").read_text()
LQ3 = pd.read_csv(s126.OUT / "levels_pay_quarterly.csv")
check("part P alone runs to exit 0 and the summary says the pension column was NOT FOUND",
      rc == 0 and "NOT FOUND" in summ3, f"rc {rc}; {s126.FAILURES}")
check("without the column the pension counts are missing in the cache and in the export, never zero",
      pd.read_parquet(mc.CACHE_DIR / "P_counts_pay_sex_2023.parquet")["n_nopay_pension"].isna().all()
      and LQ3["n_nopay_pension"].isna().all() and LQ3["n_pay"].notna().any())
PULLS.clear()
s126.PARTS = "P"
rc = s126.main()
sys.stdout = _stdout
s126.PARTS = old_parts
check("a rerun that reads every year from the cache still says NOT FOUND",
      rc == 0 and PULLS == [] and "NOT FOUND" in (s126.OUT / "126_summary.txt").read_text())

print("\n--- a pension count missing in one year only: no partial sum ---")
half = WIN[WIN["year_month"] < "2023-01"].copy()
half["n_nopay_pension"] = half["n_nopay_pension"].astype(float)
half.loc[half["year_month"] < "2022-01", "n_nopay_pension"] = np.nan
for k in ("year_month", "age_group", "gender"):
    half[k] = half[k].astype("category")
s126.levels(half, pd.DataFrame({"employer_id": EMPS, "high": [int(e in HIGH) for e in EMPS]}))
lp2 = pd.read_csv(s126.OUT / "levels_pay_period.csv").set_index(["period", "group", "age_group"])
check("the reference period (2021 without the column, early 2022 with it) has no pension count; tightening (2022) has one",
      pd.isna(lp2.loc[("reference", "top", "50-69"), "n_nopay_pension"])
      and lp2.loc[("tightening", "top", "50-69"), "n_nopay_pension"] > 0
      and lp2.loc[("reference", "top", "50-69"), "n_pay"] > 0)

print("\n--- a pull that counts the sexes differently is not cached ---")
clear_pay_caches()


def swapped(year, conn, cols):
    d = fake_pull(year, conn, cols)
    if year == 2022:                       # same totals by month and band, sexes exchanged
        d["gender"] = d["gender"].map({"1": "2", "2": "1", "0": "0"})
    return d


s126.probe_columns = lambda conn: ALL_COLS
s126.pull_year = swapped
try:
    s126.load_pay("2021-01")
    stopped = False
except s126.GateFailed as ex:
    stopped = "L_counts_sex_2022" in str(ex)
s126.pull_year = fake_pull
check("stopped at 2022 by the sex counts; 2021 is cached, 2022 is not",
      stopped and (mc.CACHE_DIR / "P_counts_pay_sex_2021.parquet").exists()
      and not (mc.CACHE_DIR / "P_counts_pay_sex_2022.parquet").exists())

print("\n--- preflight (128): what earlier trips left on the share ---")
import shutil      # noqa: E402
import threading   # noqa: E402
import time as _time  # noqa: E402
import types       # noqa: E402

pre = s126.pre128
pre.POLL_SECONDS = 0.05
C = mc.CACHE_DIR
check("with everything on the share the lane says so and rebuilds nothing",
      "preflight: all " in summ and "nothing rebuilt" in summ and "REBUILT" not in summ)
KEEP = TMP / "keep"
KEEP.mkdir(exist_ok=True)
for n in ("L_counts_2023.parquet", "L_counts_sex_2024.parquet", "L_counts_2019.parquet"):
    shutil.copy(C / n, KEEP / n)
REB: list = []


def fake_counts(year):
    REB.append(("counts", year))
    return pd.read_parquet(KEEP / f"L_counts_{year}.parquet")


def fake_sex(year):
    REB.append(("sex", year))
    return pd.read_parquet(KEEP / f"L_counts_sex_{year}.parquet")


pre.pull_counts, pre.pull_counts_sex = fake_counts, fake_sex
(C / "L_counts_2023.parquet").unlink()
(C / "L_counts_sex_2024.parquet").write_bytes(b"truncated")           # a broken file counts as missing
lines = pre.ensure("61")
check("two missing cache files (one of them truncated) are pulled again by the queries that made them",
      REB == [("counts", 2023), ("sex", 2024)]
      and sum(x.startswith("L_counts") and "REBUILT by" in x for x in lines) == 2
      and "L_counts_2023.parquet, L_counts_sex_2024.parquet" in lines[0]
      and pd.read_parquet(C / "L_counts_2023.parquet").equals(pd.read_parquet(KEEP / "L_counts_2023.parquet"))
      and pd.read_parquet(C / "L_counts_sex_2024.parquet").equals(pd.read_parquet(KEEP / "L_counts_sex_2024.parquet"))
      and not (C / pre.LOCK_NAME).exists(), str(lines))
REB.clear()
again = pre.ensure("61")
check("a second call pulls nothing, and still names the two files rebuilt before (the record in the cache folder)",
      REB == [] and "none rebuilt by this run" in again[0] and "nothing rebuilt" not in " ".join(again)
      and any(x.startswith("REBUILT SINCE SEPTEMBER (2 files") and "L_counts_2023.parquet REBUILT" in x
              and "L_counts_sex_2024.parquet REBUILT" in x for x in again)
      and len(pre.rebuilt_before()) == 2 and pre.was_rebuilt("L_counts_2023.parquet")
      and not pre.was_rebuilt("L_counts_2022.parquet"), str(again))

(C / "L_counts_2023.parquet").unlink()


def broken(year):
    raise RuntimeError("the server said no")


pre.pull_counts = broken
try:
    pre.ensure("61")
    msg = ""
except pre.PreflightFailed as ex:
    msg = str(ex)
check("a rebuild that fails stops with the file's name and the reason, and leaves no lock",
      "L_counts_2023.parquet" in msg and "the server said no" in msg and not (C / pre.LOCK_NAME).exists(), msg)

# two files gone, the first rebuilt, the second fails: the first stays on record
shutil.copy(C / "L_counts_sex_2022.parquet", KEEP / "L_counts_sex_2022.parquet")
shutil.copy(C / "L_counts_2022.parquet", KEEP / "L_counts_2022.parquet")
(C / "L_counts_2022.parquet").unlink()
(C / "L_counts_sex_2022.parquet").unlink()
pre.pull_counts = lambda y: fake_counts(y) if y == 2022 else broken(y)
n_rec = len(pre.rebuilt_before())
try:
    pre.ensure("61")
    msg = ""
except pre.PreflightFailed as ex:
    msg = str(ex)
check("a failure after one successful rebuild keeps the record of that rebuild",
      "L_counts_2023.parquet" in msg and len(pre.rebuilt_before()) == n_rec + 1
      and "kept: L_counts_2022.parquet" in msg
      and pre.was_rebuilt("L_counts_2022.parquet") and (C / "L_counts_2022.parquet").exists(), msg)
pre.pull_counts = fake_counts

# a pull that cannot be written to the cache is a failure, not a 'REBUILT' line
real_write = mc.write_cache
mc.write_cache = lambda df, path: path
n_rec = len(pre.rebuilt_before())
try:
    pre.ensure("61")
    msg = ""
except pre.PreflightFailed as ex:
    msg = str(ex)
mc.write_cache = real_write
check("a pulled file that did not reach the cache folder stops the lane",
      "could not be written" in msg and len(pre.rebuilt_before()) == n_rec
      and not (C / "L_counts_2023.parquet").exists(), msg)

# a lock left by a job that died is ignored
(C / pre.LOCK_NAME).write_text("pid 1")
old = _time.time() - 9 * 3600
os_utime = __import__("os").utime
os_utime(C / pre.LOCK_NAME, (old, old))
REB.clear()
lines = pre.ensure("61")
check("a lock nine hours old is ignored: the files are rebuilt and the lock is gone",
      REB == [("counts", 2023), ("sex", 2022)] and not (C / pre.LOCK_NAME).exists(), str(REB))

# the holder touches its lock, so a waiting job can tell it from a dead one
pre.HEARTBEAT_SECONDS = 0.05
lock, waited = pre.take_lock()
os_utime(lock.path, (old, old))
_time.sleep(0.4)
idle = pre.share_now() - lock.path.stat().st_mtime
lock.release()
pre.HEARTBEAT_SECONDS = 60.0
check("a held lock is touched by its holder and is gone on release",
      idle < 5 and waited < 1 and not (C / pre.LOCK_NAME).exists(), f"idle {idle:.1f}s")

# a live lock: the other lane rebuilds, this one waits and then finds the file
(C / "L_counts_2023.parquet").unlink()
(C / pre.LOCK_NAME).write_text("pid 2")


def other_lane():
    _time.sleep(0.4)
    shutil.copy(KEEP / "L_counts_2023.parquet", C / "L_counts_2023.parquet")
    (C / pre.LOCK_NAME).unlink()


REB.clear()
th = threading.Thread(target=other_lane)
t0 = _time.time()
th.start()
lines = pre.ensure("61")
th.join()
check("a fresh lock is waited for; the file the other lane made is used and nothing is pulled twice",
      REB == [] and _time.time() - t0 >= 0.35 and any("by the other lane meanwhile" in x for x in lines)
      and not (C / pre.LOCK_NAME).exists(), str(lines))

# a script that was never uploaded: the lane stops in seconds, before any pull
PULLS.clear()
clear_pay_caches()
pre.SCRIPTS["61"] = pre.SCRIPTS["61"] + ["99_never_uploaded.py"]
rc = s126.main()
sys.stdout = _stdout
pre.SCRIPTS["61"] = pre.SCRIPTS["61"][:-1]
summP = (s126.OUT / "126_summary.txt").read_text()
check("a missing script stops the lane at the preflight: exit 2, the file and the upload folder named, no pull",
      rc == 2 and "PREFLIGHT:" in summP and "99_never_uploaded.py" in summP and "revision/upload/" in summP
      and PULLS == [] and "nothing was pulled" in summP, f"rc {rc}")

# the guard behind the preflight: without the 2019 counts 82 would rank on another floor
real_ensure = pre.ensure
pre.ensure = lambda lane: ["(switched off for this check)"]
(C / "L_counts_2019.parquet").unlink()
rc = s126.main()
sys.stdout = _stdout
pre.ensure = real_ensure
shutil.copy(KEEP / "L_counts_2019.parquet", C / "L_counts_2019.parquet")
summB = (s126.OUT / "126_summary.txt").read_text()
check("were the 2019 counts unreadable all the same, the lane refuses to rank employers on the November head count",
      rc == 1 and "refusing to run" in summB and "November head count" in summB and PULLS == [], f"rc {rc}")

# the 2019 counts are read as 82 reads them: a file with the wrong columns stops the lane here
pd.DataFrame({"employer_id": ["1"], "year_month": ["2019-01"]}).to_parquet(C / "L_counts_2019.parquet")
try:
    pre.ensure("61")
    msg = ""
except pre.PreflightFailed as ex:
    msg = str(ex)
shutil.copy(KEEP / "L_counts_2019.parquet", C / "L_counts_2019.parquet")
check("2019 counts that are on the share but lack a column stop the lane at the preflight",
      "L_counts_2019.parquet is on the share but cannot be read" in msg, msg)

# what the runner asks before it starts the stage: a real script of the lane that is not there
FOLD = TMP / "share_scripts"
FOLD.mkdir(exist_ok=True)
for f in pre.SCRIPTS["62"]:
    if f != "116_pay.py":
        (FOLD / f).write_text("")
check("the list of missing files names a real script of the lane (here 116_pay.py), from the folder alone",
      pre.missing_files("62", FOLD) == ["116_pay.py"] and pre.missing_files("61") == []
      and "126_cash_pay_and_size.py" in pre.SCRIPTS["61"] and "127_destination_employers.py" in pre.SCRIPTS["62"],
      str(pre.missing_files("62", FOLD)))

# the runner itself, in a folder that holds only part of the lane, and then all of it
import subprocess  # noqa: E402
MONA = Path(s126.__file__).resolve().parent
RUN = TMP / "runner"
RUN.mkdir(exist_ok=True)
for f in ("run_lane61.py", "_lane.py", "128_preflight.py", "mona_common.py"):
    shutil.copy(MONA / f, RUN / f)
r = subprocess.run([sys.executable, "run_lane61.py"], cwd=str(RUN), capture_output=True, text=True)
log = (RUN / "run_lane61_log.txt").read_text()
check("the runner stops before the stage when scripts were not uploaded, and its log lists them",
      r.returncode == 2 and log.startswith("LANE 61 NOT STARTED 20") and "82_occupation_route.py" in log
      and "126_cash_pay_and_size.py" in log and "failed: " in log and not (RUN / "output_126").exists(),
      f"rc {r.returncode}")
for f in pre.SCRIPTS["61"]:
    shutil.copy(MONA / f, RUN / f)
r = subprocess.run([sys.executable, "run_lane61.py"], cwd=str(RUN), capture_output=True, text=True)
log = (RUN / "run_lane61_log.txt").read_text()
summR = (RUN / "output_126" / "126_summary.txt").read_text() if (RUN / "output_126" / "126_summary.txt").exists() else ""
check("with every script there the runner starts the stage; with an empty cache and no server the stage "
      "stops at the preflight and says which file it could not rebuild",
      log.startswith("LANE 61 NOT STARTED 20") and "NOT STARTED" not in log.split("LANE 61  started")[-1]
      and "126_cash_pay_and_size.py: exit 2" in log and "PREFLIGHT:" in summR and "its rebuild failed" in summR
      and "L_counts_2019.parquet" in summR and "Nothing else was rebuilt" in summR and (RUN / "cache").is_dir(),
      f"rc {r.returncode} | {summR[-300:]}")

# the connection: driver string first, the DSN when the driver is not found
sys.modules["pyodbc"] = types.SimpleNamespace(connect=lambda s: types.SimpleNamespace(dsn=s, timeout=0))
saved = pre._DRIVER_CONNECT


def no_driver():
    raise RuntimeError("[IM002] Data source name not found and no default driver specified")


pre._DRIVER_CONNECT = no_driver
got = pre.connect()
pre._DRIVER_CONNECT = saved
del sys.modules["pyodbc"]
check("the shared connection falls back to DSN=P1207 on IM002, and the older scripts get it through mona_common",
      got.dsn == "DSN=P1207" and got.timeout == 3600 and mc.connect is pre.connect
      and pre.LAST_ROUTE.startswith("DSN=P1207"))

check.done()
