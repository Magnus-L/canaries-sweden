#!/usr/bin/env python3
"""
test_111_older_step.py -- the dry run of script 111 (lane 42).

THE MECHANISMS PLANTED. 107's grid of 240 employers (tier 3 the top
quartile). Single ages 45 to 72 at every employer and month, 2019 to 2025.
  REFORM: from January 2023, ages 66 to 69 at EVERY employer rise by 40 per
          cent (spread over all employers, nationally too).
  MERGER: in January 2023 one top employer (no. 3) quadruples at every age.
The '50+' band of the L_counts cache is the sum of ages 50-69, so the gate
must pass; a second run with a perturbed cache must flag the gate.

WHAT IS CHECKED
  the gate passes on a consistent world and flags a perturbed one;
  older_age_quarterly.csv reproduces the world's sums by quarter, age and group;
  the 2022Q1->2023Q1 growth at 66-69 shows the reform at top and rest alike,
  and the placebo year (2021Q1->2022Q1) shows nothing at 66-69;
  at 45-49 and 50-61 (no reform) the top-quartile step comes from the merger:
  the largest contributor carries it, merger-like employers carry it, and
  growth without the top 25 is about zero;
  no employer identifier in any output; the summary ends 'FAILED: none'.

    python3 revision/local/test_111_older_step.py
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import _fixtures_trip37 as fx  # noqa: E402

mc, TMP = fx.sandbox("111", ("CANARIES_111_OUT", "CANARIES_110_OUT", "CANARIES_107_OUT"))
s111 = fx.load("111_older_step.py", "s111")
s111.OUT = TMP / "out"
s111.CACHE = mc.CACHE_DIR
check = fx.Check()
SHARE = Path(mc.SHARE)

EMPS = list(range(1, 241))
tier = lambda e: e % 4                                          # noqa: E731
size = lambda e: 4.2 if tier(e) == 3 else 1 + (e // 4) % 5     # noqa: E731
fx.install_score(mc, EMPS, tier, size, SHARE)
TOP = {e for e in EMPS if tier(e) == 3}
MERGED = 3
MONTHS = [f"{y}-{m:02d}" for y in range(2019, 2026) for m in range(1, 13 if y < 2025 else 7)]
AGES = list(range(45, 73))

# single ages
E, A, M = np.meshgrid(EMPS, AGES, MONTHS, indexing="ij")
w = pd.DataFrame({"employer_id": E.ravel(), "age": A.ravel(), "year_month": M.ravel()})
lam = w["employer_id"].map(size).to_numpy(float) * 2.0
y23 = w["year_month"].to_numpy() >= "2023-01"
reform = (w["age"].between(66, 69)).to_numpy() & y23
merger = (w["employer_id"] == MERGED).to_numpy() & y23
lam = lam * np.where(reform, 1.4, 1.0) * np.where(merger, 4.0, 1.0)
w["n_emp"] = fx.poisson_same_noise(lam, 111)
w = w[w["n_emp"] > 0]

# bands for the L_counts cache: '50+' = sum of 50-69; the others planted
b50 = (w[w["age"].between(50, 69)].groupby(["employer_id", "year_month"])["n_emp"]
       .sum().reset_index().assign(age_group="50+"))
LAM = {"22-25": 8, "26-30": 9, "31-34": 7, "35-40": 8, "41-49": 10}
Eb, Bb, Mb = np.meshgrid(EMPS, list(LAM), MONTHS, indexing="ij")
o = pd.DataFrame({"employer_id": Eb.ravel(), "age_group": Bb.ravel(), "year_month": Mb.ravel()})
lo = o["age_group"].map(LAM).to_numpy(float) * o["employer_id"].map(size).to_numpy(float)
lo = lo * np.where(((o["employer_id"] == MERGED) & (o["year_month"] >= "2023-01")).to_numpy(), 4.0, 1.0)
o["n_emp"] = fx.poisson_same_noise(lo, 112)
ST = pd.concat([o, b50[["employer_id", "age_group", "year_month", "n_emp"]]], ignore_index=True)


def install(perturb: bool = False) -> None:
    for y in range(2019, 2026):
        d = ST[ST["year_month"].str.slice(0, 4) == str(y)].copy()
        if perturb and y == 2022:
            d.loc[d["age_group"] == "50+", "n_emp"] += 3
        d.to_parquet(mc.CACHE_DIR / f"L_counts_{y}.parquet", index=False)
    for y in range(2021, 2026):     # 110's inventory asks for the sex caches too
        d = ST[ST["year_month"].str.slice(0, 4) == str(y)].assign(gender="1")
        d.to_parquet(mc.CACHE_DIR / f"L_counts_sex_{y}.parquet", index=False)
    for f in mc.CACHE_DIR.glob("O_counts_age_*.parquet"):
        f.unlink()


PULLS = []


def fake_pull(year, conn):
    PULLS.append(year)
    d = w[w["year_month"].str.slice(0, 4) == str(year)]
    return d[["employer_id", "year_month", "age", "n_emp"]].copy()


s111.open_conn = lambda: object()
s111.pull_ages = fake_pull


def reset():
    s111.NOTES.clear(); s111.FAILURES.clear(); s111.DONE.clear(); s111.SUMMARY.clear()


# ---- run 1: consistent world ------------------------------------------
install()
reset()
rc = s111.main()
out = TMP / "out"
summ = (out / "111_summary.txt").read_text()
check("main() returns 0", rc == 0, f"rc={rc}")
check("one pull per year 2021-2024", PULLS == [2021, 2022, 2023, 2024], str(PULLS))
check("the gate passes on a consistent world", "passed" in summ and "MISS" not in summ)
check("summary ends FAILED: none", summ.strip().splitlines()[-1] == "FAILED: none",
      summ.strip().splitlines()[-1])

q = pd.read_csv(out / "older_age_quarterly.csv")
ww = w[w["year_month"].str.slice(0, 4).astype(int).isin(s111.YEARS)].copy()
ww["quarter"] = s111.quarter_of(ww["year_month"])
ww["group"] = np.where(ww["employer_id"].isin(TOP), "top", "rest")
want = ww.groupby(["quarter", "age", "group"])["n_emp"].sum()
got = q[q["group"].isin(["top", "rest"])].set_index(["quarter", "age", "group"])["n_emp"]
check("by-age table reproduces the world (top, rest)", got.sort_index().equals(want.sort_index().astype(got.dtype)),
      f"{len(got)} vs {len(want)} cells")
nat = q[q["group"] == "all employers"].set_index(["quarter", "age"])["n_emp"]
check("national rows reproduce the world", np.allclose(
    nat.sort_index().to_numpy(), ww.groupby(["quarter", "age"])["n_emp"].sum().sort_index().to_numpy()))

c = pd.read_csv(out / "older_step_concentration.csv")


def cell(band, grp, q0, q1, col):
    r = c[(c.band == band) & (c.group == grp) & (c["from"] == q0) & (c["to"] == q1)]
    return float(r[col].iloc[0])


r66t = cell("66-69", "top", "2022Q1", "2023Q1", "pct")
r66r = cell("66-69", "rest", "2022Q1", "2023Q1", "pct")
p66 = cell("66-69", "rest", "2021Q1", "2022Q1", "pct")
check("reform read at 66-69 at the rest (about +40%)", 30 < r66r < 50, f"{r66r:.1f}")
check("placebo year shows nothing at 66-69", abs(p66) < 5, f"{p66:.1f}")
check("reform at 66-69 at the top as well (reform + merger)", r66t > 30, f"{r66t:.1f}")
s5 = cell("50-61", "top", "2022Q1", "2023Q1", "share_top5")
wo = cell("50-61", "top", "2022Q1", "2023Q1", "pct_without_top25")
mg = cell("50-61", "top", "2022Q1", "2023Q1", "share_mergerlike")
check("50-61 top step carried by the top 5 (the merger)", s5 > 0.8, f"{s5:.2f}")
# dropping the 25 largest contributors selects on the change itself, so in a
# world of 60 top employers it pulls growth below zero; read it against the
# placebo year, where the same selection operates with no merger
wp = cell("50-61", "top", "2021Q1", "2022Q1", "pct_without_top25")
check("50-61 growth without the top 25 as in the placebo year", abs(wo - wp) < 3,
      f"{wo:.1f} vs placebo {wp:.1f}")
check("one merger-like employer is blanked (under five)", np.isnan(mg), f"{mg}")
check("31-49 from the cache also shows the merger at top",
      cell("31-49", "top", "2022Q1", "2023Q1", "pct") > 5)
for f in out.glob("*.csv"):
    check(f"no employer identifier in {f.name}", "employer_id" not in f.read_text().splitlines()[0])

# ---- run 2: the cache disagrees with the pull --------------------------
install(perturb=True)
reset()
PULLS.clear()
rc = s111.main()
summ = (out / "111_summary.txt").read_text()
check("a perturbed cache is flagged by the gate", "MISS" in summ and "gate" in summ.splitlines()[-1],
      summ.strip().splitlines()[-1][:120])

print(summ)
check.done()
