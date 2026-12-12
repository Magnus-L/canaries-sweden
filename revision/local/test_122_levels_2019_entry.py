#!/usr/bin/env python3
"""
test_122_levels_2019_entry.py -- the dry run of script 122 (lane 57).

THE MECHANISM PLANTED. 110's grid: 240 employers, four DAIOE tiers (tier 3
the top quartile), six age bands, two sexes, January 2019 to June 2025 (and
July 2025, which must not be used). Employment rates are CONSTANT over time,
so nothing grows. Then:
  ENTRY   employers 1-40 (ten per tier) have no record before June 2019,
          employers 41-64 (six per tier) none in January 2019 and employers
          65-72 (two per tier) none before March 2019: founded during 2019. On the fixed set, "against 2019" must then show growth that is
          only entry (about 9 per cent), and the employers present in January 2019 must show none;
  EXIT    employer 200 has no record after March 2023 (it stays in both sets
          and contributes nothing afterwards, as the caption says);
  GAP     employer 204 has no record in 2020 (present throughout).
Not planted, because a sum over cached counts has neither: an unloaded
period (the caches cover every month) and an identifier change (a
re-registered employer has no 2019 score and never enters the set).

WHAT IS CHECKED
  sets, hand sums for both sets (bands, groups, sexes, quarters, periods),
  'all' equal to 110's own levels cell by cell, the mechanism (growth in
  'all', none among employers present in January 2019), entrants by first month with its floor,
  the three gates (pass, miss, skipped), suppression (unit test and a world
  with two entrants in a quartile: no blanked value can be rebuilt by
  adding up), no identifier in any export, main() end to end (exit 2 against
  Sweden's numbers, 0 against the world's, 1 with a planted failure and the
  tables still on disk), no SQL.

    python3 revision/local/test_122_levels_2019_entry.py
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import _fixtures_trip37 as fx  # noqa: E402

mc, TMP = fx.sandbox("122", ("CANARIES_122_OUT", "CANARIES_110_OUT", "CANARIES_107_OUT"))
s122 = fx.load("122_levels_2019_entry.py", "s122")
s110 = fx.load("110_second_round.py", "s110")
s110.OUT = s122.OUT
s110.CACHE = mc.CACHE_DIR
check = fx.Check()
SHARE = Path(mc.SHARE)
_stdout = sys.stdout

EMPS = list(range(1, 241))
tier = lambda e: e % 4                                          # noqa: E731
size = lambda e: 4.2 if tier(e) == 3 else 1 + (e // 4) % 5     # noqa: E731
fx.install_score(mc, EMPS, tier, size, SHARE)
HIGH = {e for e in EMPS if tier(e) == 3}
MID, FEB, MAR, EXIT, GAP = set(range(1, 41)), set(range(41, 65)), set(range(65, 73)), 200, 204
MONTHS = [f"{y}-{m:02d}" for y in range(2019, 2026) for m in range(1, 13 if y < 2025 else 8)]
LAM = {"22-25": 8, "26-30": 9, "31-34": 7, "35-40": 8, "41-49": 10, "50+": 12}
OLD = ["31-34", "35-40", "41-49", "50+"]
BANDMAP = {"22-25": ["22-25"], "26-30": ["26-30"], "31-49": ["31-34", "35-40", "41-49"],
           "50-69": ["50+"], "31-69": OLD}

E, Bd, S, M = np.meshgrid(EMPS, list(LAM), ["1", "2"], MONTHS, indexing="ij")
d = pd.DataFrame({"employer_id": E.ravel(), "age_group": Bd.ravel(),
                  "gender": S.ravel(), "year_month": M.ravel()})
lam = (d["age_group"].map(LAM) * d["employer_id"].map(size)).to_numpy(float)
GRID = d.assign(n_emp=fx.poisson_same_noise(lam, 122))
GRID = GRID[GRID["n_emp"] > 0]


def world(mid: set, feb: set, mar: set) -> pd.DataFrame:
    w = GRID
    return w[~(w["employer_id"].isin(mid) & (w["year_month"] < "2019-06"))
             & ~(w["employer_id"].isin(feb) & (w["year_month"] < "2019-02"))
             & ~(w["employer_id"].isin(mar) & (w["year_month"] < "2019-03"))
             & ~((w["employer_id"] == EXIT) & (w["year_month"] > "2023-03"))
             & ~((w["employer_id"] == GAP) & (w["year_month"].str.slice(0, 4) == "2020"))]


def install(sx: pd.DataFrame) -> pd.DataFrame:
    st = sx.groupby(["employer_id", "year_month", "age_group"])["n_emp"].sum().reset_index()
    for y in range(2019, 2026):
        st[st["year_month"].str.slice(0, 4) == str(y)].to_parquet(
            mc.CACHE_DIR / f"L_counts_{y}.parquet", index=False)
        sx[sx["year_month"].str.slice(0, 4) == str(y)].to_parquet(
            mc.CACHE_DIR / f"L_counts_sex_{y}.parquet", index=False)
    return st


SX = world(MID, FEB, MAR)
ST = install(SX)
IN, STIN = SX[SX["year_month"] <= "2025-06"], ST[ST["year_month"] <= "2025-06"]

s82, s61, s67, s78, l47, l70, j47 = s110.load_modules()
for m_ in (s82, s61, s67, s78, l47, l70, j47):
    m_.OUT, m_.CACHE = s110.OUT, mc.CACHE_DIR
EXPO = s82.build_exposure(l47, l70, j47, audit=False)["exposure"]
check("the planted tier is the top quartile, and the entrants are scored",
      set(EXPO.loc[EXPO["fq"] == 4, "employer_id"]) == HIGH and (MID | FEB | MAR) <= set(EXPO["employer_id"]))
FQ = EXPO.set_index("employer_id")["fq"]
counts = s110.clip_window(s110.load_counts("L_counts", [2019, 2020] + s61.PANEL_YEARS, s110.COUNT_COLS))
sex_all = s110.sex_counts_all(s61, s67)
skel = s61.build_skeleton(counts[counts["year_month"] >= s61.PANEL_FROM], "22-25", j47)
employers = set(s78.with_exposure(skel, EXPO)["employer_id"].unique())

# ---- the sets ----------------------------------------------------------
inc = s122.present_in_base(counts, employers)
ent = employers - inc
check("sets: 240 employers, the 72 planted entrants and nobody else; exit and gap count as present in January 2019",
      len(employers) == 240 and ent == (MID | FEB | MAR) and {EXIT, GAP} <= inc)
fm = s122.first_month(counts, ent, FQ).set_index("first_month")
check("first month: June 30, February 18, March 6 of the other entrants; March's 2 top are under the floor",
      fm.loc["2019-06", "n_employers_rest"] == 30 and fm.loc["2019-02", "n_employers_rest"] == 18
      and fm.loc["2019-03", "n_employers_rest"] == 6 and np.isnan(fm.loc["2019-03", "n_employers_top"]))
check("first month: with one month blanked the smallest other is blanked too (the total is printed): February's 6",
      np.isnan(fm.loc["2019-02", "n_employers_top"]) and fm.loc["2019-06", "n_employers_top"] == 10
      and int(fm["n_employers_rest"].isna().sum()) == 0, fm.to_string())

# ---- the cells against the world --------------------------------------
q0, p0, nm = s122.cells(s110, counts, sex_all, FQ, employers, inc)
tq, tp = s122.build_tables(s110, q0, p0, nm)


def members(group, who):
    base = employers if who == "all" else inc
    if group == "top":
        return {e for e in base if FQ[e] == 4}
    if group == "rest":
        return {e for e in base if FQ[e] != 4}
    return {e for e in base if FQ[e] == int(group[1])}


def hand(band, group, gender, lo, hi_, who):
    src = STIN if gender == "all" else IN[IN["gender"] == ("2" if gender == "women" else "1")]
    x = src[src["employer_id"].isin(members(group, who)) & src["age_group"].isin(BANDMAP[band])
            & (src["year_month"] >= lo) & (src["year_month"] <= hi_)]
    return float(x["n_emp"].sum())


QM = {"Q1": ("01", "03"), "Q2": ("04", "06"), "Q3": ("07", "09"), "Q4": ("10", "12")}
CELLS = [("2019Q1", "22-25", "top", "all"), ("2019Q2", "31-69", "rest", "all"), ("2020Q3", "50-69", "Q4", "all"),
         ("2025Q2", "31-49", "Q1", "all"), ("2022Q4", "26-30", "Q2", "men"), ("2023Q2", "22-25", "rest", "women")]


def qv(col, qq, b_, g_, s_):
    return float(tq[(tq.quarter == qq) & (tq.band == b_) & (tq.group == g_) & (tq.gender == s_)][col].iloc[0])


check("cells: quarterly 'all' and January-2019 sums reproduce the world exactly (six cells)",
      all(abs(qv(f"n_emp_{c_}", qq, b_, g_, s_)
              - hand(b_, g_, s_, f"{qq[:4]}-{QM[qq[4:]][0]}", f"{qq[:4]}-{QM[qq[4:]][1]}", w)) < 1e-9
          for qq, b_, g_, s_ in CELLS for w, c_ in (("all", "all"), ("inc", "jan19"))))
pl = tp[(tp.period == "interim") & (tp.band == "31-69") & (tp.group == "top") & (tp.gender == "all")].iloc[0]
check("cells: a period spanning two years: thirteen months, mean = sum / 13, both sets",
      pl["n_months"] == 13
      and abs(pl["mean_monthly_all"] - hand("31-69", "top", "all", "2022-12", "2023-12", "all") / 13) < 1e-9
      and abs(pl["mean_monthly_jan19"] - hand("31-69", "top", "all", "2022-12", "2023-12", "inc") / 13) < 1e-9)
check("cells: employer counts add (all = present in January 2019 + entrants); the exit is gone from 2023Q2",
      bool((tp["n_employers_all"] == tp["n_employers_jan19"] + tp["n_employers_entrants"]).all())
      and qv("n_employers_all", "2023Q1", "22-25", "Q1", "all") - qv("n_employers_all", "2023Q2", "22-25", "Q1", "all") == 1)
check("cells: by sex at 22-25 and 26-30 only; 26 quarters; nothing after 2025Q2; no identifier; no entrant head count",
      set(tq[tq.gender != "all"]["band"]) == {"22-25", "26-30"} and tq["quarter"].nunique() == 26
      and tq["quarter"].max() == "2025Q2" and not ({"employer_id", "n_emp_entrants"} & (set(tq.columns) | set(tp.columns))))
check("cells: no suppression in this world (every set of a cell has 0 or at least 5 employers)",
      int(tq["n_emp_jan19"].isna().sum()) == 0 and int(tp["n_emp_jan19"].isna().sum()) == 0)

# ---- 'all' is 110's levels, cell by cell (gate B) ----------------------
lane = TMP / "lane41a"
lane.mkdir()
s110.OUT = lane
s110.levels(counts, sex_all, EXPO, employers)
s110.OUT = s122.OUT
s122.LANE41A = lane
s122.GATES.clear()
check("gate B: 'all' equals 110's export cell by cell", s122.gate_b(tq, tp) and all("PASS" in g_ for g_ in s122.GATES),
      "; ".join(s122.GATES))
old = pd.read_csv(lane / "levels_periods.csv")
old.loc[3, "n_emp"] += 7
old.to_csv(lane / "levels_periods.csv", index=False)
s122.GATES.clear()
check("gate B: a single changed cell is a MISS, with its arithmetic", not s122.gate_b(tq, tp)
      and any("MISS" in g_ and "7.0 person-months" in g_ for g_ in s122.GATES), "; ".join(s122.GATES))
(lane / "levels_periods.csv").unlink()
s122.GATES.clear()
check("gate B: a file gone from the share is SKIPPED and said so", s122.gate_b(tq, tp)
      and any("SKIPPED" in g_ for g_ in s122.GATES))
s110.OUT = lane
s110.levels(counts, sex_all, EXPO, employers)
s110.OUT = s122.OUT

# ---- the mechanism ------------------------------------------------------
a_top, i_top = s122.pct(tp, "all", "interim", "2019", "31-69", "top"), s122.pct(tp, "jan19", "interim", "2019", "31-69", "top")
a_rest, i_rest = s122.pct(tp, "all", "interim", "2019", "31-69", "rest"), s122.pct(tp, "jan19", "interim", "2019", "31-69", "rest")
print(f"  interim against 2019, 31-69: top all {a_top:+.2f} incumbents {i_top:+.2f}; rest all {a_rest:+.2f} incumbents {i_rest:+.2f}")
check("mechanism: with constant rates the fixed set 'grows' against 2019 by entry alone (5 to 12 per cent)",
      5 < a_top < 12 and 5 < a_rest < 12)
check("mechanism: the employers present in January 2019 show no growth against 2019 (within 1 per cent; the exit is in 'rest')",
      abs(i_top) < 1 and abs(i_rest) < 1.5)
check("mechanism: later against the months before the rate rise is the same in both sets (all exist by 2021)",
      abs(s122.pct(tp, "all", "later", "reference", "31-69", "top") - s122.pct(tp, "jan19", "later", "reference", "31-69", "top")) < 0.5)
IL = s122.index_lines(tq)
gaps = [float(l.split()[-2]) for l in IL[2:10]]
firstq = [l.split()[-1] for l in IL[2:10]]
ends = [float(l.split("/")[-1].split()[0]) for l in IL[2:10]]
check("summary: Figure 1's index for 8 series; the largest gap is 25 to 35 points, always in a first quarter (the base "
      "most hit by entry); at 2025Q2 the employers present in January 2019 are within 5 points of 100",
      len(gaps) == 8 and all(25 < g_ < 35 for g_ in gaps) and all(q_.strip("()").endswith("Q1") for q_ in firstq)
      and all(abs(e_ - 100) < 5 for e_ in ends), "\n".join(IL))

# ---- suppression: unit test --------------------------------------------
rows = []
for time_ in ("2019", "2019Q1", "2019Q2", "2019Q3", "2019Q4"):
    for band in ("22-25", "31-49", "50-69", "31-69"):
        for group in ("Q1", "Q2", "Q3", "Q4", "top", "rest"):
            for gender in (("all", "men", "women") if band == "22-25" else ("all",)):
                rows.append((time_, band, group, gender, 100.0, 20, 60.0, 12, 40.0, 8, "x"))
T = pd.DataFrame(rows, columns=["time", "band", "group", "gender", "n_emp_all", "n_employers_all",
                                "n_emp_jan19", "n_employers_jan19", "n_emp_entrants", "n_employers_entrants", "kind"])
hit = (T.time == "2019Q3") & (T.band == "22-25") & (T.group == "Q2") & (T.gender == "women")
T.loc[hit, ["n_employers_entrants", "n_employers_jan19"]] = [3, 17]
al = {("2019",): ["2019Q1", "2019Q2", "2019Q3", "2019Q4"]}
s122.NOTES.clear()
U = s122.suppress(T, al)
blank = U[U["n_emp_jan19"].isna()]


def shown(df, **kw):
    m = pd.Series(True, index=df.index)
    for k, v in kw.items():
        m &= df[k] == v
    return bool(df.loc[m, "n_emp_jan19"].notna().all()) and bool(m.any())


check("suppress: the cell with 3 entrant employers is blanked, with both employer counts",
      bool(U.loc[hit, ["n_emp_jan19", "n_employers_jan19", "n_employers_entrants"]].isna().all(axis=None))
      and bool(U.loc[hit, "n_emp_all"].notna().all()))
check("suppress: so are the other sexes, the quartiles that sum to the rest, and the quarters of the period",
      not shown(U, time="2019Q3", band="22-25", group="Q2", gender="all")
      and not shown(U, time="2019Q3", band="22-25", group="rest", gender="women")
      and not shown(U, time="2019", band="22-25", group="Q2", gender="women")
      and not shown(U, time="2019Q1", band="22-25", group="Q1", gender="men"))
check("suppress: cells that cannot rebuild it stay (the top quartile, the other bands)",
      shown(U, band="22-25", group="top") and shown(U, band="22-25", group="Q4") and shown(U, band="31-69")
      and shown(U, band="31-49"))
fams = s122.families(U, al)
check("suppress: no family is left with exactly one blanked member (nothing can be rebuilt by adding up)",
      all(int(U.loc[m, "n_emp_jan19"].isna().sum()) in (0, len(m)) for m in fams) and len(blank) > 0
      and any("suppressed" in n_ for n_ in s122.NOTES))
T2 = T.copy()
T2.loc[(T2.time == "2019Q2") & (T2.band == "50-69") & (T2.group == "top"), ["n_employers_jan19", "n_employers_entrants"]] = [2, 18]
U2 = s122.suppress(T2, al)
check("suppress: a small January-2019 cell in the top quartile blanks Q4 with it, and 31-49 and 31-69",
      not shown(U2, time="2019Q2", band="50-69", group="Q4") and not shown(U2, time="2019Q2", band="31-49", group="top")
      and not shown(U2, time="2019Q2", band="31-69", group="top") and shown(U2, band="31-69", group="rest"))
AL = s122.aligned_periods(s110, sorted(tq["quarter"].unique()))
check("aligned periods: 2019, 2020, reference and later are whole quarters; tightening and interim only TOGETHER "
      "(2022Q2 to 2023Q4)",
      set(AL) == {("2019",), ("2020",), ("reference",), ("later",), ("tightening", "interim")}
      and AL[("tightening", "interim")] == ["2022Q2", "2022Q3", "2022Q4", "2023Q1", "2023Q2", "2023Q3", "2023Q4"])
rows = [(t_, "22-25", g_, "all", 100.0, 20, 60.0, 12, 40.0, 8, "x")
        for t_ in ["tightening", "interim", "later"] + AL[("tightening", "interim")] + ["2024Q1"] for g_ in ("top", "Q4")]
T3 = pd.DataFrame(rows, columns=T.columns)
T3.loc[(T3.time == "2023Q2") & (T3.group == "top"), ["n_employers_entrants", "n_employers_jan19"]] = [4, 16]
U3 = s122.suppress(T3, AL)
check("suppress: a small cell in 2023Q2 blanks the other six quarters AND both periods they add up to; 2024Q1 and later stay",
      not shown(U3, time="2022Q2") and not shown(U3, time="2023Q4") and not shown(U3, time="tightening")
      and not shown(U3, time="interim") and shown(U3, time="2024Q1") and shown(U3, time="later"))
# ---- the first-month floor (F2): any number of blanked months ------------
h = s122.hide_small(pd.Series([2.0, 2.0, 10.0, 30.0, np.nan]))
check("hide_small: two months of 2 (sum 4) take the next smallest with them; an empty month stays empty",
      list(h.isna()) == [True, True, True, False, True])
h = s122.hide_small(pd.Series([3.0, 4.0, 10.0, 30.0]))
check("hide_small: two blanked months that sum to 7 need no further blanking",
      list(h.isna()) == [True, True, False, False])
check("hide_small: nothing under the floor, nothing blanked", int(s122.hide_small(pd.Series([5.0, 9.0])).isna().sum()) == 0)

# ---- main(): against Sweden's numbers, then against the world's --------
print("\n--- main(), gates against the published numbers ---")
for x in (s122.NOTES, s122.FAILURES, s122.GATES):
    x.clear()
s122.SUMMARY.clear()
LANE_BEFORE = {f.name: (f.stat().st_mtime_ns, f.stat().st_size) for f in lane.iterdir()}
rc = s122.main()
sys.stdout = _stdout
summ = (s122.OUT / "122_summary.txt").read_text()
check("main: exit 2 against Table 1 and the published table (the world is not Sweden); tables still written",
      rc == 2 and "MISS" in summ and "A GATE MISSED" in summ and (s122.OUT / "levels_2019entry_periods.csv").exists()
      and (s122.OUT / "levels_2019entry_quarterly.csv").exists() and (s122.OUT / "entrants_first_month.csv").exists(),
      f"rc {rc}")
check("main: the summary prints sets, first months, the three panels, the index, gate B PASS and the read rule",
      "SETS. all 240 employers; present in 2019-01 (a declared worker aged 22 to 69) 168; entrants 72" in summ and "ENTRANTS BY THE MONTH" in summ and "C. Interim period against 2019" in summ
      and "FIGURE 1" in summ and "B  levels_periods.csv" in summ and "READ RULE" in summ and "run finished" in summ)
check("main: lane 41a's folder is byte-for-byte untouched; no output folder appears beside the script",
      {f.name: (f.stat().st_mtime_ns, f.stat().st_size) for f in lane.iterdir()} == LANE_BEFORE
      and not (fx.MONA / "output_110").exists() and not (fx.MONA / "output_122").exists()
      and (s122.OUT / "110_cache_inventory.txt").exists())
check("main: every exported row carries the gate verdict",
      set(pd.read_csv(s122.OUT / "levels_2019entry_periods.csv")["gates"]) == {"A GATE MISSED: see 122_summary.txt"})

s122.N_TABLE1 = 240
P = pd.read_csv(s122.OUT / "levels_2019entry_periods.csv")
s122.PUBLISHED = {k: round(s122.pct(P, "all", *k), 1) for k in s122.PUBLISHED}
for x in (s122.NOTES, s122.FAILURES, s122.GATES):
    x.clear()
s122.SUMMARY.clear()
rc = s122.main()
sys.stdout = _stdout
summ = (s122.OUT / "122_summary.txt").read_text()
check("main: exit 0 against the world's own numbers, no failure, every gate PASS",
      rc == 0 and "FAILED: none" in summ and "MISS" not in summ and summ.count("PASS") == 9
      and "324 of this run's 324 cells" in summ and "1404 of this run's 1404 cells" in summ
      and set(pd.read_csv(s122.OUT / "levels_2019entry_quarterly.csv")["gates"]) == {"all gates pass"},
      f"rc {rc}; {s122.FAILURES}")
# gate B must miss when a cell of this run is absent from the December file
old_q = pd.read_csv(lane / "levels_quarterly.csv")
old_q.iloc[5:].to_csv(lane / "levels_quarterly.csv", index=False)
s122.GATES.clear()
miss = not s122.gate_b(*s122.SUMMARY["tables"])
old_q.to_csv(lane / "levels_quarterly.csv", index=False)
check("gate B: a cell of this run that the December file lacks is a MISS", miss and any("MISS" in g_ for g_ in s122.GATES),
      "; ".join(s122.GATES))

# ---- main(): a planted failure loses that step only ---------------------
real = s122.first_month


def boom(*a, **k):
    raise ValueError("planted")


s122.first_month = boom
for f in ("levels_2019entry_periods.csv", "levels_2019entry_quarterly.csv", "122_summary.txt"):
    (s122.OUT / f).unlink()
for x in (s122.NOTES, s122.FAILURES, s122.GATES):
    x.clear()
s122.SUMMARY.clear()
rc = s122.main()
sys.stdout = _stdout
s122.first_month = real
summ = (s122.OUT / "122_summary.txt").read_text()
check("main: a failing step is reported (exit 1) and the tables and gates are still there",
      rc == 1 and "step first month: ValueError: planted" in summ and "C. Interim period against 2019" in summ
      and (s122.OUT / "levels_2019entry_periods.csv").exists(), f"rc {rc}")

# ---- a world with two entrants in the lowest quartile -------------------
print("\n--- main(), two entrants in quartile 1 ---")
keep = {e for e in MID if tier(e) != 0} | {4, 8}
install(world(keep, {e for e in FEB if tier(e) != 0}, {e for e in MAR if tier(e) != 0}))
for x in (s122.NOTES, s122.FAILURES, s122.GATES):
    x.clear()
s122.SUMMARY.clear()
s122.LANE41A = TMP / "none"
rc = s122.main()
sys.stdout = _stdout
Q = pd.read_csv(s122.OUT / "levels_2019entry_quarterly.csv")
P = pd.read_csv(s122.OUT / "levels_2019entry_periods.csv")
check("small cell: quartile 1 and the quartiles that sum to the rest are blank for the January-2019 set, the top is shown",
      bool(Q[Q.group.isin(["Q1", "Q2", "Q3", "rest"])]["n_emp_jan19"].isna().all())
      and bool(Q[Q.group.isin(["Q4", "top"])]["n_emp_jan19"].notna().all())
      and bool(P[P.group == "Q1"]["n_employers_entrants"].isna().all()) and bool(P["n_emp_all"].notna().all()))
check("small cell: the run says so and still finishes (exit 2: gate C is set to the first world); gate B is skipped",
      "January-2019 cells suppressed" in (s122.OUT / "122_summary.txt").read_text() and rc == 2
      and "SKIPPED" in (s122.OUT / "122_summary.txt").read_text(), f"rc {rc}")
check.done()
