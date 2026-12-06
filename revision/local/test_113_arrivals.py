#!/usr/bin/env python3
"""
test_113_arrivals.py -- the dry run of script 113 (lane 44).

THE MECHANISM PLANTED. 107's grid of 240 employers (tier 3 the top
quartile). Each September 2019-2024, 60 persons aged 22-25 per employer,
half women; 40 per cent of each group has post-secondary education. Half a
year earlier (March) each was at the same employer (incumbent), at another
employer, or had no record. From base year 2022 on, women WITHOUT
post-secondary education at TOP employers are 10 points less often new
arrivals (more incumbents), split 6 points from other employers and 4 from
no record. Nothing else changes. The 2022 stock carries occupation codes:
women at top employers in office support with probability 0.5, men 0.3.

WHAT IS CHECKED
  the gate passes; the arrival triple differences read the plants: arrived
  about -0.06 overall (0.6 x -0.10), -0.10 without post-secondary education,
  0 with it; from_other about -0.036, from_none about -0.024;
  the count line's difference in log changes is negative overall and among
  those without post-secondary education, near zero with it;
  the occupation shares reproduce the planted codes exactly;
  persons with two jobs are assigned to the better-paid one;
  no identifier in any output; the summary ends 'FAILED: none';
  a perturbed sex cache flags the gate.

    python3 revision/local/test_113_arrivals.py
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import _fixtures_trip37 as fx  # noqa: E402

mc, TMP = fx.sandbox("113", ("CANARIES_113_OUT", "CANARIES_112_OUT", "CANARIES_110_OUT",
                             "CANARIES_107_OUT"))
s113 = fx.load("113_arrivals.py", "s113")
s113.OUT = TMP / "out"
s113.OUT.mkdir(exist_ok=True)
s113.CACHE = mc.CACHE_DIR
s112 = s113.s112
s112.OUT, s112.CACHE = s113.OUT, mc.CACHE_DIR
check = fx.Check()
SHARE = Path(mc.SHARE)
import os
rng = np.random.default_rng(int(os.environ.get("TEST_SEED", "113")))

EMPS = list(range(1, 241))
tier = lambda e: e % 4                                          # noqa: E731
size = lambda e: 4.2 if tier(e) == 3 else 1 + (e // 4) % 5     # noqa: E731
fx.install_score(mc, EMPS, tier, size, SHARE)
TOP = {e for e in EMPS if tier(e) == 3}
MONTHS = [f"{y}-{m:02d}" for y in range(2019, 2026) for m in range(1, 13 if y < 2025 else 7)]

BASEP = {"inc": .60, "other": .25, "none": .15}
TREATP = {"inc": .70, "other": .19, "none": .11}      # arrived -0.10: other -0.06, none -0.04
NPER = 60
BASE, PRIOR, EDU = {}, {}, {}
OCC = []
pid = 0
for t in range(2019, 2025):
    rb, rp, re_ = [], [], []
    for e in EMPS:
        for k in range(NPER):
            pid += 1
            f = k % 2
            post = int(rng.random() < 0.4)
            rb.append((pid, e, 20000, f))
            if k == 0:                     # a second, smaller job at another employer
                rb.append((pid, EMPS[(e + 1) % 240], 500, f))
            unknown = rng.random() < 0.05          # no record or no valid level
            re_.append((pid, "" if unknown else ("6" if post else "4")))
            treated = f == 1 and e in TOP and t >= 2022 and not post and not unknown
            pr = TREATP if treated else BASEP
            o = rng.choice(list(pr), p=list(pr.values()))
            if o == "inc":
                rp.append((pid, e, 19000))
            elif o == "other":
                rp.append((pid, EMPS[(e + 7) % 240], 19000))
            if t == 2022:
                if rng.random() < 0.05:
                    OCC.append((pid, "", ""))
                else:
                    off = 0.5 if (f == 1 and e in TOP) else 0.3
                    code = "4222" if rng.random() < off else ("2512" if rng.random() < 0.2 else "5223")
                    OCC.append((pid, code, "2022" if rng.random() < 0.9 else "2021"))
    BASE[t] = pd.DataFrame(rb, columns=s112.B_COLS)
    PRIOR[t] = pd.DataFrame(rp, columns=s113.P_COLS)
    EDU[t] = pd.DataFrame(re_, columns=s113.EDU_COLS)
OCC = pd.DataFrame(OCC, columns=s113.OCC_COLS)

LAM = {"22-25": 8, "26-30": 9, "31-34": 7, "35-40": 8, "41-49": 10, "50+": 12}
Eb, Bb, Mb = np.meshgrid(EMPS, list(LAM), MONTHS, indexing="ij")
o = pd.DataFrame({"employer_id": Eb.ravel(), "age_group": Bb.ravel(), "year_month": Mb.ravel()})
o["n_emp"] = fx.poisson_same_noise(o["age_group"].map(LAM).to_numpy(float)
                                   * o["employer_id"].map(size).to_numpy(float), 114)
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
s113.schema_check = lambda conn: None
s112.q_base = lambda t, c: BASE[t].copy()
s113.q_prior = lambda t, c: PRIOR[t].copy()
s113.q_edu = lambda t, c: EDU[t].copy()
s113.q_occ = lambda t, c: OCC.copy()


def reset():
    for x in (s113.NOTES, s113.FAILURES, s113.DONE):
        x.clear()
    s113.SUMMARY.clear()


install(); reset()
rc = s113.main()
out = s113.OUT
summ = (out / "113_summary.txt").read_text()
check("main() returns 0", rc == 0, f"rc={rc}")
check("summary ends FAILED: none", summ.strip().splitlines()[-1] == "FAILED: none", summ.strip().splitlines()[-1])
check("gate lines printed, all within tolerance", summ.count("gap 0.00000") == 6)

dd = pd.read_csv(out / "arrivals_did.csv")
g = lambda y, e: dd[(dd.outcome == y) & (dd.edu == e)].iloc[0]        # noqa: E731
ok = lambda r, v: abs(r.coef - v) < 2.5 * r.se + 0.005                 # noqa: E731
for y, e, v in (("arrived", "all", -0.057), ("arrived", "no_postsec", -0.10), ("arrived", "postsec", 0.0),
                ("from_other", "all", -0.036), ("from_none", "all", -0.024)):
    r = g(y, e)
    check(f"{y} ({e}) reads {v:+.3f}", ok(r, v), f"{r.coef:+.3f} ({r.se:.3f})")

ddd = s113.SUMMARY["ddd"]
check("count line negative overall", ddd["all"]["ddd"] < -0.03, f"{ddd['all']['ddd']:+.3f}")
check("count line negative without post-secondary", ddd["no_postsec"]["ddd"] < -0.05, f"{ddd['no_postsec']['ddd']:+.3f}")
check("count line near zero with post-secondary (small cells; 0.12)", abs(ddd["postsec"]["ddd"]) < 0.12, f"{ddd['postsec']['ddd']:+.3f}")

# arrivals counted by the main job: rebuild one cell by hand
c = pd.read_csv(out / "arrivals_counts.csv")
b = BASE[2021].sort_values(["person_id", "pay"], ascending=[True, False]).drop_duplicates("person_id")
b = b[(b.female == 1) & b.employer_id.isin(TOP)]
inc = PRIOR[2021].merge(b[["person_id", "employer_id"]], on=["person_id", "employer_id"]).person_id.nunique()
r = c[(c.edu == "all") & (c.base_year == 2021) & (c.sex == "women") & (c.group == "top")].iloc[0]
check("n_stock counts persons once (two-job holders by main job)", int(r.n_stock) == len(b))
check("n_arrived reproduces the world (2021, women, top)", int(r.n_arrived) == len(b) - inc, f"{r.n_arrived} vs {len(b) - inc}")

oc = pd.read_csv(out / "occ_shares.csv").set_index(["sex", "group"])
b22 = BASE[2022].sort_values(["person_id", "pay"], ascending=[True, False]).drop_duplicates("person_id")
w = b22[(b22.female == 1) & b22.employer_id.isin(TOP)].merge(OCC, on="person_id")
coded = w[w.ssyk4 != ""]
check("office share reproduces the world (women, top)",
      abs(oc.loc[("women", "top"), "share_office"] - (coded.ssyk4.str[0] == "4").mean()) < 1e-12)
check("has-code share reproduces the world", abs(oc.loc[("women", "top"), "share_has_code"] - (w.ssyk4 != "").mean()) < 1e-12)
check("women at top more often in office support than men (planted 0.5 vs 0.3)",
      oc.loc[("women", "top"), "share_office"] - oc.loc[("men", "top"), "share_office"] > 0.15)
check("post-secondary share about 0.4", abs(oc.loc[("women", "top"), "share_postsec"] - 0.4) < 0.05)
for f in out.glob("*.csv"):
    hdr = f.read_text().splitlines()[0]
    check(f"no identifier in {f.name}", "person_id" not in hdr and "employer_id" not in hdr)

install(perturb=True); reset()
rc = s113.main()
summ = (out / "113_summary.txt").read_text()
check("a perturbed sex cache flags the gate", "gate 2021" in summ.splitlines()[-1], summ.splitlines()[-1][:100])
print(summ)
# ---- audit fixes (5 Dec): education lag, unknown kept apart, complementary suppression
check("education read from the year before (2019 -> Individ_2018, old column name)",
      s113.edu_source(2019) == ("dbo.Individ_2018", "Sun2000niva_old")
      and s113.edu_source(2024) == ("dbo.Individ_2023", "Sun2020Niva_Old"))
c = pd.read_csv(out / "arrivals_counts.csv")
check("unknown education is its own group, not 'no post-secondary'",
      set(c.edu) == {"all", "postsec", "no_postsec", "unknown"})
sub = c[(c.base_year == 2021) & (c.sex == "women") & (c.group == "top")].set_index("edu")
check("education groups add up to all",
      sub.loc[["postsec", "no_postsec", "unknown"], "n_stock"].sum() == sub.loc["all", "n_stock"])
# a tiny world: one thin cell must blank every count of its year-sex-group in every education row
tiny = pd.DataFrame({"person_id": range(60), "employer_id": [i % 6 for i in range(60)],
                     "female": 1, "top": 1, "t": 2020,
                     "edu": ["postsec"] * 3 + ["no_postsec"] * 57, "postsec": [1] * 3 + [0] * 57,
                     "arrived": 1.0, "from_other": 1.0, "from_none": 0.0})
tc = s113.counts(tiny)
check("a 1-4 cell blanks its year-sex-group in every education row",
      tc[["n_stock", "n_arrived", "n_from_other", "n_from_none"]].isna().all().all())
tiny2 = tiny.assign(edu="no_postsec", postsec=0)
tc2 = s113.counts(tiny2)
check("no thin cell: nothing blanked", tc2.loc[tc2.edu == "all", "n_stock"].iloc[0] == 60)
toc = pd.DataFrame({"person_id": range(60), "ssyk4": ["4222"] * 2 + ["5223"] * 58,
                    "ssyk_year": "2022"})
ts = s113.occ_shares(tiny2.assign(t=2022), toc)
check("an occupation count of 1-4 blanks the row's shares",
      ts[[c for c in ts.columns if c.startswith("share_")]].isna().all().all())
check.done()
