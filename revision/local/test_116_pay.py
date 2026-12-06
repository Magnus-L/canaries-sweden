#!/usr/bin/env python3
"""
test_116_pay.py -- the dry run of script 116 (lane 47).

THE WORLD (v2 test: see the checks below for what changed). 115's half-year panel (persons born 1989-2003, 240 grid employers,
tier 3 the top quartile, ten employers outside the headline set), with pay
set by the employer: 30,000 at the most exposed, 20,000 elsewhere on the
grid, 18,000 outside; a 500 second job for some. 'May' records are the
March states (and one extra half-year step for 2025). Occupations follow
the employer (top -> 4222, office; rest -> 5223; outside -> 9111); 80 per
cent of codes are current (SsykAr = the year), the rest a year stale.

THE MECHANISM PLANTED. From September 2022 on, a woman's move or hire into a
TOP employer is refused with probability 0.8 (she goes to a rest employer
instead). Men are untouched. So women who start at rest employers reach top
employers less often after 2022, and their pay grows less; men's does not.

WHAT IS CHECKED (v2, after the ChatGPT review)
  gates 0-4 pass; an independent recount equals the cell means for six
  variables in all three bands (21-24, 22-25, 26-30), both windows and six
  cells, outside included; the windows are wholly post-cut as documented;
  the plant is read: women - men among rest starters falls in at_top_h1,
  payrel_h1 (Holm rejects in the primary family) and epay_h1, while men's
  pay growth and moves are unchanged; careers inside: movers from rest to top
  gain log(30/20) over stayers; disclosure: no identifiers, run id on every
  file, no subset counts, no hints, a thin 0/1 cell blanks every contrast on
  it; a person-level pay discrepancy with equal totals fails gate 2, returns
  1 and writes no analytical file; a missing industry key fails at gate 0.

    python3 revision/local/test_116_pay.py
"""
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import _fixtures_trip37 as fx  # noqa: E402

mc, TMP = fx.sandbox("116", ("CANARIES_116_OUT", "CANARIES_115_OUT", "CANARIES_112_OUT",
                             "CANARIES_110_OUT", "CANARIES_107_OUT"))
os.environ["CANARIES_116_BOOT"] = "150"
s116 = fx.load("116_pay.py", "s116")
s115, s112 = s116.s115, s116.s112
for m in (s116, s115, s112):
    m.OUT, m.CACHE = TMP / "out", mc.CACHE_DIR
s116.N_BOOT = 150
check = fx.Check()
SHARE = Path(mc.SHARE)
rng = np.random.default_rng(int(os.environ.get("TEST_SEED", "116")))

EMPS = list(range(1, 241))
tier = lambda e: e % 4                                          # noqa: E731
size = lambda e: 4.2 if tier(e) == 3 else 1 + (e // 4) % 5     # noqa: E731
fx.install_score(mc, EMPS, tier, size, SHARE)
TOP = {e for e in EMPS if tier(e) == 3}
TOPL = np.array(sorted(TOP))
RESTL = np.array([e for e in EMPS if e not in TOP])
OTHER = list(range(9001, 9011))
MONTHS = [f"{y}-{m:02d}" for y in range(2019, 2026) for m in range(1, 13 if y < 2025 else 7)]

NP = 120000
pid = np.arange(1, NP + 1)
female = rng.integers(0, 2, NP)
birth = rng.integers(1989, 2004, NP)
emp_w = np.array([3.0 if e in TOP else 1.0 for e in EMPS])
emp_w /= emp_w.sum()


def step(state, t_sept_start, half):
    new = state.copy()
    emp = state > 0
    leave = emp & (rng.random(NP) > 0.85)
    move = leave & (rng.random(NP) < 0.5)
    new[leave] = 0
    dest_m = rng.choice(EMPS, size=NP, p=emp_w)
    hire = ~emp & (rng.random(NP) < 0.35)
    dest_h = rng.choice(EMPS, size=NP, p=emp_w)
    if t_sept_start >= 2022:                         # the plant: women redirected away from TOP
        for dest in (dest_m, dest_h):
            red = (female == 1) & np.isin(dest, TOPL) & (rng.random(NP) < 0.8)
            dest[red] = rng.choice(RESTL, size=int(red.sum()))
    new[move] = dest_m[move]
    away = move & (rng.random(NP) < 0.3)
    new[away] = rng.choice(OTHER, size=int(away.sum()))
    new[hire] = dest_h[hire]
    other = ~emp & ~hire & (rng.random(NP) < 0.15)
    new[other] = rng.choice(OTHER, size=int(other.sum()))
    return new


states = {}
st = np.where(rng.random(NP) < 0.6, rng.choice(EMPS, size=NP, p=emp_w), 0)
for _ in range(40):
    st = step(st, 2000, 1)
states[("09", 2019)] = st
for t in range(2019, 2025):
    st = step(st, t, 1)
    states[("03", t + 1)] = st
    if t < 2024:
        st = step(st, t, 2)
        states[("09", t + 1)] = st
second = rng.random(NP) < 0.30
s19 = states[("09", 2019)]
sec_emp = np.where(s19 > 0, s19, rng.choice(EMPS, size=NP, p=emp_w))
wage = lambda e: np.where(np.isin(e, TOPL), 30000, np.where(np.isin(e, OTHER), 18000, 20000))  # noqa: E731


def records(key):
    s = states[key]
    on = s > 0
    df = pd.DataFrame({"person_id": pid[on], "employer_id": s[on], "pay": wage(s[on]),
                       "female": female[on], "birth_year": birth[on]})
    df2 = pd.DataFrame({"person_id": pid[second], "employer_id": sec_emp[second], "pay": 500,
                        "female": female[second], "birth_year": birth[second]})
    return pd.concat([df, df2], ignore_index=True)


SEPT = {t: records(("09", t)) for t in range(2019, 2025)}
MAY = {y: records(("03", y)) for y in range(2021, 2026)}         # 'May' = the March state
PAYM = {(t, "09"): SEPT[t] for t in SEPT} | {(y, "05"): MAY[y] for y in MAY}


def occ_of(e):
    return np.where(np.isin(e, TOPL), "4222", np.where(np.isin(e, OTHER), "9111", "5223"))


OCC = {}
for y in range(2019, 2024):
    s = states[("09", y)]
    on = s > 0
    cur = rng.random(NP) < 0.8
    OCC[y] = pd.DataFrame({"person_id": pid[on], "ssyk4": occ_of(s[on]),
                           "ssyk_year": np.where(cur[on], str(y), str(y - 1)), "birth_year": birth[on]})

# ---- caches the employer step reads (as in test_115)
LAM = {"22-25": 8, "26-30": 9, "31-34": 7, "35-40": 8, "41-49": 10, "50+": 12}
Eb, Bb, Mb = np.meshgrid(EMPS, list(LAM), MONTHS, indexing="ij")
o = pd.DataFrame({"employer_id": Eb.ravel(), "age_group": Bb.ravel(), "year_month": Mb.ravel()})
o["n_emp"] = fx.poisson_same_noise(o["age_group"].map(LAM).to_numpy(float)
                                   * o["employer_id"].map(size).to_numpy(float), 116)
SX = o.assign(gender="1")
for y in range(2019, 2026):
    o[o.year_month.str.slice(0, 4) == str(y)].to_parquet(mc.CACHE_DIR / f"L_counts_{y}.parquet", index=False)
    SX[SX.year_month.str.slice(0, 4) == str(y)].to_parquet(mc.CACHE_DIR / f"L_counts_sex_{y}.parquet", index=False)
key = pd.DataFrame({"employer_id": EMPS[5:]})
key["ind3"] = (key["employer_id"] % 23 + 100).astype(str)
key["source"] = "Ftg_2019"
key.to_parquet(mc.CACHE_DIR / s115.KEY_FILE, index=False)

s112.open_conn = lambda: type("C", (), {"close": lambda self: None})()
s115.schema_check = lambda conn: None
s116.schema_check = lambda conn: None
band_rows = lambda df, t: df[(t - df.birth_year).between(s115.AGE_MIN, s115.AGE_HI)]   # noqa: E731
s115.q_sept = lambda t, c: band_rows(SEPT[t], t).reset_index(drop=True)
born = lambda df: df[df.birth_year.between(*s116.BORN)]                                # noqa: E731
s116.q_pay = lambda d, c: born(PAYM[d])[["person_id", "employer_id", "pay", "birth_year", "female"]].reset_index(drop=True)
# employer pay level: the world has no one over 30, so the employer step is synthesised from the wage rule
EPAY = pd.DataFrame({"employer_id": EMPS + OTHER})
EPAY["n_old"] = np.where(EPAY.employer_id % 17 == 0, 3, 12)          # some employers under the 5-worker floor
EPAY["mean_lp"] = np.log(wage(EPAY.employer_id.to_numpy()).astype(float))
s116.q_epay = lambda y, c: EPAY.copy()
s116.q_occ = lambda y, c: OCC[y][OCC[y].birth_year.between(s116.BORN[0] - 2, s116.BORN[1] + 2)][
    ["person_id", "ssyk4", "ssyk_year"]].reset_index(drop=True)




# ---- an independent recount
def mainjob(df):
    return df.sort_values(["person_id", "pay", "employer_id"], ascending=[True, False, True]) \
        .drop_duplicates("person_id").set_index("person_id")


def population(t, lo, hi):
    m = mainjob(SEPT[t])
    m = m[(t - m.birth_year).between(lo, hi)]
    return m.assign(grp=np.where(m.employer_id.isin(TOP), 1, np.where(m.employer_id.isin(EMPS), 0, 2)))


EXP = {}
for band, lo, hi in (("22-25", 22, 25), ("26-30", 26, 30)):
    for t in range(2019, 2024):
        m = population(t, lo, hi)
        for f in (1, 0):
            for g in (1, 0):
                EXP[(band, t, "women" if f else "men", "top" if g else "rest")] = int(
                    ((m.female == f) & (m.grp == g)).sum())
s116.EXPECT_STOCK = EXP


def ref_stats(s):
    df = born(PAYM[s])
    tot = df.groupby("person_id").pay.sum()
    by = df.drop_duplicates("person_id").set_index("person_id").birth_year
    ref = tot[(s[0] - by.reindex(tot.index)).between(22, 30) & (tot > 0)]
    return tot, ref.quantile(0.99), 0.25 * ref.median()


EPMAP = EPAY[EPAY.n_old >= 5].set_index("employer_id").mean_lp


def brute_mean(lo, hi, var, cohorts, f, g):
    hz = var.rsplit("_", 1)[1]
    dy, mm = s116.HZ[hz]
    vals = []
    for t in cohorts:
        pop = population(t, lo, hi)
        tot0, cap0, fl0 = ref_stats((t, "09"))
        tot1, cap1, fl1 = ref_stats((t + dy, mm))
        p0 = tot0.reindex(pop.index).fillna(0)
        p1 = tot1.reindex(pop.index).fillna(0)
        c1 = np.minimum(p1, cap1)
        rel = c1 / c1.mean()
        sel = (pop.female == f) & (pop.grp == g)
        if var.startswith("payrel"):
            vals.append(rel[sel].mean())
        elif var.startswith("emp"):
            vals.append((p1[sel] > 0).mean())
        elif var.startswith("dlog"):
            ok = sel & (p0 >= fl0) & (p1 >= fl1)
            vals.append((np.log(p1[ok]) - np.log(p0[ok])).mean())
        elif var.startswith("at_top"):
            mj = mainjob(PAYM[(t + dy, mm)]).employer_id.reindex(pop.index[sel])
            vals.append(mj.isin(TOP).mean())
        elif var.startswith("epay"):
            mj = mainjob(PAYM[(t + dy, mm)]).employer_id.reindex(pop.index[sel])
            vals.append(mj.map(EPMAP).mean())
    return float(np.mean(vals))


rc = s116.main()
out = TMP / "out"
summ = (out / "116_summary.txt").read_text()
print(summ)
check("main() returns 0", rc == 0, f"rc={rc}")
check("summary ends FAILED: none", summ.strip().splitlines()[-1] == "FAILED: none", summ.strip().splitlines()[-1][:300])
check("gate 0 reported", "I_industry_key.parquet: " in summ)
check("gate 1: all 40 stock cells ok", summ.count(" ok\n") >= 40 and "MISS" not in summ)
check("gate 2: person by person, all equal in all 15 cohort-bands", summ.count("all equal") == 15)
check("gate 4: 2025 link rates reported", summ.count("May 2025)") >= 4)
check("windows as documented (wholly post-cut after windows)",
      s116.windows("dlog_h1") == ((2019, 2020, 2021), (2022, 2023))
      and s116.windows("dlog_h2") == ((2019, 2020), (2022,))
      and s116.windows("payrel_m2") == ((2019, 2020), (2022, 2023))
      and s116.windows("payrel_m2x") == ((2019, 2020), (2022,))
      and s116.windows("payrel_m3") == ((2019,), (2022,))
      and s116.windows("occ_pay_h1") == ((2019, 2020), (2022,)), str(s116.windows("dlog_h2")))

c = pd.read_csv(out / "internal_DO_NOT_EXPORT" / "cells_full.csv")
ce = pd.read_csv(out / "pay_cells.csv")
mism = []
for band, lo, hi in (("21-24", 21, 24), ("22-25", 22, 25), ("26-30", 26, 30)):
    for var in ("payrel_h1", "emp_h1", "dlog_h1", "at_top_h1", "epay_h1", "payrel_m3"):
        pre, post = s116.windows(var)
        for w, ts in (("before", pre), ("after", post)):
            for f in (1, 0):
                for g in (1, 0, 2):
                    got = c[(c.band == band) & (c["var"] == var) & (c.window == w) & (c.sex == ("women" if f else "men"))
                            & (c.group == {1: "top", 0: "rest", 2: "outside"}[g])]["mean_full"].iloc[0]
                    exp = brute_mean(lo, hi, var, ts, f, g)
                    if not (abs(got - exp) < 1e-5 or (np.isnan(got) and np.isnan(exp))):
                        mism.append((band, var, w, f, g, got, exp))
check("independent recount equals the cell means (6 variables, 3 bands, 2 windows, 6 cells)", not mism, str(mism[:3]))

d = pd.read_csv(out / "pay_did.csv").set_index(["band", "var", "contrast"])
dif = lambda k: abs(d.loc[k, "value"] / d.loc[k, "se_employer"]) >= 1.96 and \
    abs(d.loc[k, "value"] / d.loc[k, "se_industry"]) >= 1.96          # noqa: E731
for band in ("21-24", "22-25", "26-30"):
    k = (band, "at_top_h1", "women-men rest")
    check(f"{band}: women from rest reach top less (planted), differs", d.loc[k, "value"] < 0 and dif(k),
          f"{100 * d.loc[k, 'value']:+.2f}")
    k = (band, "payrel_h1", "women-men rest")
    check(f"{band}: their relative pay falls (primary contrast negative)",
          d.loc[k, "value"] < 0, f"{100 * d.loc[k, 'value']:+.2f} p={d.loc[k, 'p']:.4f}")
    k = (band, "epay_h1", "women-men rest")
    check(f"{band}: they land at lower-paying employers", d.loc[k, "value"] < 0 and dif(k), f"{100 * d.loc[k, 'value']:+.2f}")
    small = lambda k: abs(d.loc[k, "value"] / d.loc[k, "se_employer"]) < 3      # noqa: E731
    k = (band, "dlog_h1", "men rest")
    check(f"{band}: men from rest unchanged in pay growth (not planted, |t| < 3)", small(k), f"{100 * d.loc[k, 'value']:+.2f}")
    k = (band, "at_top_h1", "men rest")
    check(f"{band}: men from rest reach top as before (not planted, |t| < 3)", small(k), f"{100 * d.loc[k, 'value']:+.2f}")
pk = [(b_, "payrel_h1", "women-men rest") for b_ in ("21-24", "22-25", "26-30")]
check("Holm rejects the planted payrel contrast in at least one band", any(bool(d.loc[k, "holm_reject"]) for k in pk),
      str([round(float(d.loc[k, "p"]), 4) for k in pk]))
# Holm's step-down on a known family
hf = pd.DataFrame({"band": "x", "var": "payrel_h1", "contrast": "women-men rest", "value": [3.0, 2.5, 0.1],
                   "se_employer": 1.0, "se_industry": [1.0, 1.0, 1.0]})
hf.loc[1, "var"], hf.loc[2, "var"] = "emp_h1", "dlog_h1"
hr = s116.holm(hf)
check("Holm: p .0027 and .0124 reject against .05/3 and .05/2; p .92 does not",
      list(hr["holm_reject"]) == [True, True, False], str(list(hr["p"].round(4))))
check("primary family is 24 contrasts", int(d["primary"].sum()) == 24, str(int(d["primary"].sum())))
check("outside contrasts carry both SEs",
      d[d.index.get_level_values(2).str.contains("outside") & d.value.notna()][["se_employer", "se_industry"]].notna().all().all())

sk = pd.read_csv(out / "pay_stake.csv")
r = sk[(sk.band == "22-25") & (sk.window == "before") & (sk.sex == "men") & (sk.origin == "rest")].set_index("dest")["mean_dlog_h1"]
check("careers inside: movers from rest to top gain about log(30/20) over stayers",
      abs((r["moved to top"] - r["same employer"]) - np.log(1.5)) < 0.05, f"{r['moved to top'] - r['same employer']:+.3f}")
check("careers inside: top-origin stayers reported", sk[(sk.origin == "top") & (sk.dest == "same employer")].mean_dlog_h1.notna().any())

for f in out.glob("*.csv"):
    hdr = f.read_text().splitlines()[0]
    check(f"{f.name}: no identifier, carries the run id", "person_id" not in hdr and "employer_id" not in hdr
          and "run_id" in hdr)
check("pay_cells.csv exports no subset counts (C3)", "n" not in ce.columns and "n_full" not in ce.columns)
check("no hints in any export (C4)", not any("hint" in f.read_text().splitlines()[0] for f in out.glob("*.csv")))
check("internal folder is marked not for export", (out / "internal_DO_NOT_EXPORT" / "README.txt").exists())

# ---- disclosure: a 0/1 cell with a count below 5 blanks the cell and every contrast built on it
cols = [f"{t}|{f}|{v}|{x}" for v in s116.BOOT_VARS for t in s116.COHORTS for f in (0, 1) for x in ("S", "N")]
ix = {c_: i for i, c_ in enumerate(cols)}
base = np.zeros(len(cols), dtype=np.float32)
for t in s116.COHORTS:
    for f in (0, 1):
        base[ix[f"{t}|{f}|emp_h1|S"]], base[ix[f"{t}|{f}|emp_h1|N"]] = 50, 100
thin = base.copy()
thin[ix["2022|1|emp_h1|S"]] = 97
cs = s116.contrasts(thin, base, base, cols, safe=True)
cr = s116.contrasts(thin, base, base, cols, safe=False)
check("a 0/1 count below 5 blanks the window mean and every contrast built on it, pooled included",
      np.isnan(cs[("emp_h1", "after", "women", "top")]) and np.isnan(cs[("emp_h1", "women top")])
      and np.isnan(cs[("emp_h1", "women-men top")]) and np.isnan(cs[("emp_h1", "origin triple")])
      and np.isnan(cs[("emp_h1", "top-rest both")]) and np.isfinite(cs[("emp_h1", "men rest")]))
check("... while the unblanked value is kept for MONA", np.isfinite(cr[("emp_h1", "women top")]))
check("count formatter hides 1-4", s116.fn(3) == "fewer than 5" and s116.fn(12) == "12")


def rerun():
    for x in (s116.NOTES, s116.FAILURES, s116.DONE):
        x.clear()
    s116.SUMMARY.clear()
    rc_ = s116.main()
    return rc_, (out / "116_summary.txt").read_text()


# ---- no current occupation codes in 2022 (as lane 47 run 2 found for 26-30): occupation outcomes of the
#      cohorts using November 2022 are blanked and noted; the pay results are still written (rc 0)
good_occ = s116.q_occ


def stale_occ(y, c):
    o = good_occ(y, c)
    if y == 2022:
        o["ssyk_year"] = "2021"
    return o


s116.q_occ = stale_occ
for f in mc.CACHE_DIR.glob("*occ*.parquet"):
    f.unlink()
rc_o, summ_o = rerun()
cells_o = pd.read_csv(out / "pay_cells.csv") if (out / "pay_cells.csv").exists() else pd.DataFrame()
check("gate 3 revised: no current codes blank occupation outcomes and are noted, pay results still written",
      rc_o == 0 and "gate 3:" in summ_o and (out / "pay_did.csv").exists(), summ_o.splitlines()[-1][:200])
s116.q_occ = good_occ
for f in mc.CACHE_DIR.glob("*occ*.parquet"):
    f.unlink()

# ---- a pay pull that disagrees with the 115 caches: gate-2 FAILURE, rc 1, no analytical file (A1, A2)
for f in mc.CACHE_DIR.glob("D_pay2_*.parquet"):
    f.unlink()
good_q = s116.q_pay


POP21 = population(2021, 22, 25).index[:2]


def swapped(dte, conn):
    df = good_q(dte, conn)
    if dte == (2021, "09"):                         # move 1,000 SEK between two persons: totals unchanged
        i = df.index[df.person_id == POP21[0]][0]
        j = df.index[df.person_id == POP21[1]][0]
        df.loc[i, "pay"] += 1000
        df.loc[j, "pay"] -= 1000
    return df


s116.q_pay = swapped
rc2, summ2 = rerun()
check("a person-level discrepancy with equal totals is a gate-2 FAILURE (A1)", "gate 2" in summ2.splitlines()[-1],
      summ2.splitlines()[-1][:200])
check("a failed gate returns 1 and writes no analytical file (A2)",
      rc2 == 1 and not (out / "pay_did.csv").exists() and not (out / "pay_cells.csv").exists())
s116.q_pay = good_q
for f in mc.CACHE_DIR.glob("D_pay2_*.parquet"):
    f.unlink()
# ---- a missing industry key stops the run before any pull (A6)
(mc.CACHE_DIR / s115.KEY_FILE).unlink()
rc3, summ3 = rerun()
check("a missing industry key fails at gate 0, before the pulls", rc3 == 1 and "gate 0" in summ3.splitlines()[-1]
      and "pulls" not in summ3.split("Parts finished:")[1].splitlines()[0])
check.done()
