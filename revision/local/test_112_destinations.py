#!/usr/bin/env python3
"""
test_112_destinations.py -- the dry run of script 112 (lane 43).

THE MECHANISM PLANTED. 107's grid of 240 employers (tier 3 the top
quartile). Each September 2019-2024, 60 persons aged 22-25 per employer,
half women. Half a year later (March) each stays, moves (to a top, other or unscored
employer) or has no payroll record, with student aid for some. From base
year 2022 on, women at TOP employers stay 15 points less often, move to
other (non-top scored) employers 5 points more often and leave payroll for
study 10 points more often. Nothing else changes.

WHAT IS CHECKED
  the gate passes (pairs equal the planted September sex counts);
  the shares reproduce the world exactly in one cell;
  the triple differences read the plants: left about +0.15, other_rest about
  +0.05, none about +0.10, none_study about +0.10, study_any about +0.10,
  other_top and other_unsc about 0;
  people holding two jobs are assigned to the better-paid one;
  the 2023 base year has no study split; no identifier in any output;
  the summary ends 'FAILED: none'; a perturbed cache flags the gate.

    python3 revision/local/test_112_destinations.py
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import _fixtures_trip37 as fx  # noqa: E402

mc, TMP = fx.sandbox("112", ("CANARIES_112_OUT", "CANARIES_110_OUT", "CANARIES_107_OUT"))
s112 = fx.load("112_destinations.py", "s112")
s112.OUT = TMP / "out"
s112.CACHE = mc.CACHE_DIR
check = fx.Check()
SHARE = Path(mc.SHARE)
rng = np.random.default_rng(112)

EMPS = list(range(1, 241))
tier = lambda e: e % 4                                          # noqa: E731
size = lambda e: 4.2 if tier(e) == 3 else 1 + (e // 4) % 5     # noqa: E731
fx.install_score(mc, EMPS, tier, size, SHARE)
TOP = {e for e in EMPS if tier(e) == 3}
UNSCORED = [9001, 9002, 9003]
MONTHS = [f"{y}-{m:02d}" for y in range(2019, 2026) for m in range(1, 13 if y < 2025 else 7)]

# --- persons and destinations ------------------------------------------------
# Destination probabilities, drawn directly. Treated = women at top employers,
# base year 2022 or 2023: same -0.15, other_rest +0.05, no record with student
# aid +0.10. Workers hold student aid with probability 0.05.
BASEP = {"same": .60, "top": .08, "rest": .10, "unsc": .04, "nst": .054, "noth": .126}
TREATP = {"same": .45, "top": .08, "rest": .15, "unsc": .04, "nst": .154, "noth": .126}
NPER = 60
BASE, OUT, STUDY = {}, {}, {}
pid = 0
for t in range(2019, 2025):
    rows_b, rows_o, rows_s = [], [], []
    for e in EMPS:
        for k in range(NPER):
            pid += 1
            f = k % 2
            rows_b.append((pid, e, 20000, f))
            if k == 0:                     # a second, smaller job at another employer
                rows_b.append((pid, EMPS[(e + 1) % 240], 500, f))
            pr = TREATP if (f == 1 and e in TOP and t >= 2022) else BASEP
            dest = rng.choice(list(pr), p=list(pr.values()))
            if dest == "same":
                rows_o.append((pid, e, 21000))
            elif dest == "top":
                rows_o.append((pid, int(rng.choice(sorted(TOP - {e}))), 21000))
            elif dest == "rest":
                rows_o.append((pid, int(rng.choice([x for x in EMPS if x not in TOP])), 21000))
            elif dest == "unsc":
                rows_o.append((pid, int(rng.choice(UNSCORED)), 21000))
            stud = dest == "nst" or (dest in ("same", "top", "rest", "unsc") and rng.random() < 0.05)
            rows_s.append((pid, 30000 if stud else 0))
    BASE[t] = pd.DataFrame(rows_b, columns=s112.B_COLS)
    OUT[t] = pd.DataFrame(rows_o, columns=s112.O_COLS)
    STUDY[t] = pd.DataFrame(rows_s, columns=s112.S_COLS)

# --- caches: L_counts (bands, all months) and L_counts_sex (Sept 22-25 from the persons)
LAM = {"22-25": 8, "26-30": 9, "31-34": 7, "35-40": 8, "41-49": 10, "50+": 12}
Eb, Bb, Mb = np.meshgrid(EMPS, list(LAM), MONTHS, indexing="ij")
o = pd.DataFrame({"employer_id": Eb.ravel(), "age_group": Bb.ravel(), "year_month": Mb.ravel()})
o["n_emp"] = fx.poisson_same_noise(o["age_group"].map(LAM).to_numpy(float)
                                   * o["employer_id"].map(size).to_numpy(float), 113)
SX = o.assign(gender="1")


def install(perturb=False):
    for y in range(2019, 2026):
        o[o.year_month.str.slice(0, 4) == str(y)].to_parquet(mc.CACHE_DIR / f"L_counts_{y}.parquet", index=False)
        sx = SX[SX.year_month.str.slice(0, 4) == str(y)].copy()
        if y in BASE:
            sx = sx[~((sx.year_month == f"{y}-09") & (sx.age_group == "22-25"))]
            pairs = BASE[y].drop_duplicates(["person_id", "employer_id"])
            pairs = pairs[pairs.employer_id.isin(EMPS)]
            add = (pairs.groupby(["employer_id", "female"]).size().rename("n_emp").reset_index()
                   .assign(age_group="22-25", year_month=f"{y}-09",
                           gender=lambda d: np.where(d.female == 1, "2", "1")))
            if perturb and y == 2021:
                add["n_emp"] += 2
            sx = pd.concat([sx, add[["employer_id", "year_month", "age_group", "n_emp", "gender"]]])
        sx.to_parquet(mc.CACHE_DIR / f"L_counts_sex_{y}.parquet", index=False)
    for f in mc.CACHE_DIR.glob("D_*.parquet"):
        f.unlink()


s112.open_conn = lambda: type("C", (), {"close": lambda self: None})()
s112.schema_check = lambda conn: None
s112.q_base = lambda t, c: BASE[t].copy()
s112.q_outcome = lambda t, c: OUT[t].copy()
s112.q_study = lambda t, c: STUDY[t].copy()


def reset():
    s112.NOTES.clear(); s112.FAILURES.clear(); s112.DONE.clear(); s112.SUMMARY.clear()
    s112.LINK.clear(); s112.DROPPED.clear()


install(); reset()
rc = s112.main()
out = TMP / "out"
summ = (out / "112_summary.txt").read_text()
check("main() returns 0", rc == 0, f"rc={rc}")
check("summary ends FAILED: none", summ.strip().splitlines()[-1] == "FAILED: none",
      summ.strip().splitlines()[-1])
check("gate lines printed and none missed", "gate" not in summ.splitlines()[-1] and "pairs" in summ)

dd = pd.read_csv(out / "destinations_did.csv").set_index("outcome")
c = lambda k: float(dd.loc[k, "coef"])                         # noqa: E731
se = lambda k: float(dd.loc[k, "se"])                          # noqa: E731
ok = lambda k, v: abs(c(k) - v) < 2.5 * se(k) + 0.005              # noqa: E731
check("left reads +0.15", ok("left", 0.15), f"{c('left'):+.3f} ({se('left'):.3f})")
check("other_rest reads +0.05", ok("other_rest", 0.05), f"{c('other_rest'):+.3f} ({se('other_rest'):.3f})")
check("none reads +0.10", ok("none", 0.10), f"{c('none'):+.3f} ({se('none'):.3f})")
check("none_study reads +0.10", ok("none_study", 0.10), f"{c('none_study'):+.3f} ({se('none_study'):.3f})")
check("study_any reads +0.095", ok("study_any", 0.095), f"{c('study_any'):+.3f} ({se('study_any'):.3f})")
check("other_top about 0", ok("other_top", 0.0), f"{c('other_top'):+.3f}")
check("other_unsc about 0", ok("other_unsc", 0.0), f"{c('other_unsc'):+.3f}")

sh = pd.read_csv(out / "destinations_shares.csv")
r = sh[(sh.base_year == 2020) & (sh.sex == "men") & (sh.group == "rest")].iloc[0]
b = BASE[2020].sort_values(["person_id", "pay"], ascending=[True, False]).drop_duplicates("person_id")
b = b[(b.female == 0) & ~b.employer_id.isin(TOP)]
same = OUT[2020].merge(b[["person_id", "employer_id"]], on=["person_id", "employer_id"]).person_id.nunique()
check("share_same reproduces the world (2020, men, rest)", abs(r.share_same - same / len(b)) < 1e-12,
      f"{r.share_same:.4f} vs {same / len(b):.4f}")
check("n_persons counts persons once (two-job holders by main job)", int(r.n_persons) == len(b))
r23 = sh[sh.base_year == 2023].iloc[0]
check("2023 study split is unobserved (NaN), not zero", np.isnan(r23.share_none_study) and np.isnan(r23.share_none_other))
cells = [(sh[c] * sh.n_persons).round() for c in sh.columns if c.startswith("share_")]
check("no exported destination cell of 1-4 persons", all(((k > 0) & (k < 5)).sum() == 0 for k in cells))
check("2024 (into the preliminary March 2025) is kept when its ids link",
      2024 in set(sh.base_year) and "DROPPED" not in summ)
check("link rates reported for every base year", all(f"Sep {t} -> Mar {t + 1}" in summ for t in range(2019, 2025)))
for f in out.glob("*.csv"):
    hdr = f.read_text().splitlines()[0]
    check(f"no identifier in {f.name}", "person_id" not in hdr and "employer_id" not in hdr)

# ---- the preliminary month's ids do not link: 2024 must be dropped, loudly
good = OUT[2024]
OUT[2024] = good.assign(person_id=good.person_id + 10_000_000)
install(); reset()
rc = s112.main()
summ = (out / "112_summary.txt").read_text()
sh = pd.read_csv(out / "destinations_shares.csv")
check("unlinked 2025 ids: 2024 dropped from shares", 2024 not in set(sh.base_year))
check("unlinked 2025 ids: FAILED line says why", "person ids do not link" in summ.splitlines()[-1])
check("unlinked 2025 ids: estimates still produced on 2022-2023", (out / "destinations_did.csv").exists()
      and "2024" not in str(pd.read_csv(out / "destinations_did.csv", dtype={"post_years": str}).set_index("outcome").loc["left", "post_years"]))
OUT[2024] = good

install(perturb=True); reset()
rc = s112.main()
summ = (out / "112_summary.txt").read_text()
check("a perturbed sex cache flags the gate", "gate 2021" in summ.splitlines()[-1], summ.splitlines()[-1][:100])
print(summ)
check.done()
