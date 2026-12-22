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
    check(f"the count gate STOPS when {name}", stopped)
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
check("ten fits: P0 and C1 at 22-25 and 26-30, S0 and C1 by sex, four size fits",
      len(R.drop_duplicates(["spec", "young_band", "records", "size", "group"])[["spec"]]) == 2 + 2 + 3 + 3 + 2 + 6
      and len(list(s126.OUT.glob("vcov_s126_*.csv"))) == 10,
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
check("the summary prints the level arithmetic for both comparisons",
      "later against reference" in summ and "later against interim" in summ and "by year:" in summ)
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
check("part P alone runs to exit 0 and the summary says the pension column was NOT FOUND",
      rc == 0 and "NOT FOUND" in summ3, f"rc {rc}; {s126.FAILURES}")

check.done()
