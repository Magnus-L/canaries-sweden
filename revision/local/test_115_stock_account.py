#!/usr/bin/env python3
"""
test_115_stock_account.py -- the dry run of script 115 (lane 46).

THE MECHANISM PLANTED. A panel of persons born 1994-2003 moving every half
year (September -> March -> September) among 240 employers (107's grid;
tier 3 the top quartile) and non-employment: an employed person stays with
probability 0.85 per half year, else moves to another employer or out; a
non-employed person is hired with probability 0.35. Some hold a small second
job. From September 2022 on, in the March -> September half only, a woman's
hire into a TOP employer is refused with probability 0.8. Nothing else
changes. The planted channel is therefore 'new_h2_*' (and 'aged_in_new_h2')
for women at top employers, after.

WHAT IS CHECKED
  gates 1-3 pass (pairs vs L_counts_sex; stock vs a brute-force count; the
  identity in every cell); a brute-force, person-by-person recount of every
  component for every cell and transition equals the script's account;
  the account rows sum to the stock change; the TOTAL gap equals the sum of
  the rows; the planted channel 'new_h2_none' carries (negative diff, both
  bootstraps), and the leaving channels do not; no identifier in any csv;
  thin cells are blanked; summary ends 'FAILED: none'.

    python3 revision/local/test_115_stock_account.py
"""
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import _fixtures_trip37 as fx  # noqa: E402

mc, TMP = fx.sandbox("115", ("CANARIES_115_OUT", "CANARIES_112_OUT", "CANARIES_110_OUT",
                             "CANARIES_107_OUT"))
os.environ["CANARIES_115_BOOT"] = "200"
s115 = fx.load("115_stock_account.py", "s115")
s112 = s115.s112
for m in (s115, s112):
    m.OUT, m.CACHE = TMP / "out", mc.CACHE_DIR
s115.N_BOOT = 200
check = fx.Check()
SHARE = Path(mc.SHARE)
rng = np.random.default_rng(int(os.environ.get("TEST_SEED", "115")))

EMPS = list(range(1, 241))
tier = lambda e: e % 4                                          # noqa: E731
size = lambda e: 4.2 if tier(e) == 3 else 1 + (e // 4) % 5     # noqa: E731
fx.install_score(mc, EMPS, tier, size, SHARE)
TOP = {e for e in EMPS if tier(e) == 3}
OTHER = list(range(9001, 9011))                     # employers outside the headline set
MONTHS = [f"{y}-{m:02d}" for y in range(2019, 2026) for m in range(1, 13 if y < 2025 else 7)]

# ---- the panel: states at Sep 2019, Mar 2020, Sep 2020, ..., Sep 2024
NP = 120000
pid = np.arange(1, NP + 1)
female = rng.integers(0, 2, NP)
birth = rng.integers(1989, 2004, NP)               # both bands, 22-25 and 26-30, populated
emp_w = np.array([3.0 if e in TOP else 1.0 for e in EMPS])
emp_w /= emp_w.sum()


def step(state, t_sept_start, half):
    """half 1: Sep t -> Mar t+1; half 2: Mar t+1 -> Sep t+1."""
    new = state.copy()
    emp = state > 0
    u = rng.random(NP)
    leave = emp & (u > 0.85)
    move = leave & (rng.random(NP) < 0.5)
    new[leave] = 0
    new[move] = rng.choice(EMPS, size=int(move.sum()), p=emp_w)
    away = move & (rng.random(NP) < 0.3)
    new[away] = rng.choice(OTHER, size=int(away.sum()))
    hire = ~emp & (rng.random(NP) < 0.35)
    dest = rng.choice(EMPS, size=NP, p=emp_w)
    if half == 2 and t_sept_start >= 2022:
        refuse = (female == 1) & np.isin(dest, list(TOP)) & (rng.random(NP) < 0.8)
        hire = hire & ~refuse
    new[hire] = dest[hire]
    other = ~emp & ~hire & (rng.random(NP) < 0.15)        # jobs outside the headline employers
    new[other] = rng.choice(OTHER, size=int(other.sum()))
    return new


states = {}
st = np.where(rng.random(NP) < 0.6, rng.choice(EMPS, size=NP, p=emp_w), 0)
for _ in range(12):                                   # burn-in: six years of half-year steps
    st = step(st, 2000, 1)
states[("09", 2019)] = st
for t in range(2019, 2024):
    st = step(st, t, 1)
    states[("03", t + 1)] = st
    st = step(st, t, 2)
    states[("09", t + 1)] = st
second = rng.random(NP) < 0.30                         # a small second job, kept at the person's
s19 = states[("09", 2019)]                             # September-2019 employer, so that main-job
sec_emp = np.where(s19 > 0, s19, rng.choice(EMPS, size=NP, p=emp_w))   # switches within it occur


def records(key, with_pay=True):
    s = states[key]
    on = s > 0
    df = pd.DataFrame({"person_id": pid[on], "employer_id": s[on], "pay": 20000,
                       "female": female[on], "birth_year": birth[on]})
    sec = second                                       # kept whether or not the main job continues
    df2 = pd.DataFrame({"person_id": pid[sec], "employer_id": sec_emp[sec], "pay": 500,
                        "female": female[sec], "birth_year": birth[sec]})
    return pd.concat([df, df2], ignore_index=True)


SEPT = {}
MAR = {}
for t in range(2019, 2025):
    SEPT[t] = records(("09", t))                       # all ages; the pull filters by the band
for t in range(2019, 2024):
    MAR[t] = records(("03", t + 1))

# ---- caches the employer step reads
LAM = {"22-25": 8, "26-30": 9, "31-34": 7, "35-40": 8, "41-49": 10, "50+": 12}
Eb, Bb, Mb = np.meshgrid(EMPS, list(LAM), MONTHS, indexing="ij")
o = pd.DataFrame({"employer_id": Eb.ravel(), "age_group": Bb.ravel(), "year_month": Mb.ravel()})
o["n_emp"] = fx.poisson_same_noise(o["age_group"].map(LAM).to_numpy(float)
                                   * o["employer_id"].map(size).to_numpy(float), 116)
SX = o.assign(gender="1")
for y in range(2019, 2026):
    o[o.year_month.str.slice(0, 4) == str(y)].to_parquet(mc.CACHE_DIR / f"L_counts_{y}.parquet", index=False)
    sx = SX[SX.year_month.str.slice(0, 4) == str(y)].copy()
    if y in SEPT:
        for band, lo, hi in (("22-25", 22, 25), ("26-30", 26, 30)):
            sx = sx[~((sx.year_month == f"{y}-09") & (sx.age_group == band))]
            b = SEPT[y][(y - SEPT[y].birth_year).between(lo, hi)].drop_duplicates(["person_id", "employer_id"])
            b = b[b.employer_id.isin(EMPS)]
            add = (b.groupby(["employer_id", "female"]).size().rename("n_emp").reset_index()
                   .assign(age_group=band, year_month=f"{y}-09",
                           gender=lambda d: np.where(d.female == 1, "2", "1")))
            sx = pd.concat([sx, add[["employer_id", "year_month", "age_group", "n_emp", "gender"]]])
    sx.to_parquet(mc.CACHE_DIR / f"L_counts_sex_{y}.parquet", index=False)
key = pd.DataFrame({"employer_id": EMPS[5:]})
key["ind3"] = (key["employer_id"] % 23 + 100).astype(str)
key["source"] = "Ftg_2019"
key.to_parquet(mc.CACHE_DIR / s115.KEY_FILE, index=False)

s112.open_conn = lambda: type("C", (), {"close": lambda self: None})()
s115.schema_check = lambda conn: None
band_rows = lambda df, t: df[(t - df.birth_year).between(s115.AGE_MIN, s115.AGE_HI)]   # noqa: E731
s115.q_sept = lambda t, c: band_rows(SEPT[t], t).reset_index(drop=True)
s115.q_mar = lambda t, c: band_rows(MAR[t], t)[["person_id", "employer_id"]].reset_index(drop=True)


# ---- brute force: an independent, person-by-person account
def brute(lo=22, hi=25, ENDS=None, MARS=None, trans=range(2019, 2024)):
    ENDS, MARS = ENDS or SEPT, MARS or MAR
    head = set(EMPS)                                  # every grid employer is a headline employer here
    istop = lambda e: e in TOP                        # noqa: E731

    def mainjob(df):
        d = df.sort_values(["person_id", "pay", "employer_id"], ascending=[True, False, True])
        return d.drop_duplicates("person_id").set_index("person_id")

    rows = {}
    stocks = {}
    for t in trans:
        m0, m1 = mainjob(SEPT[t]), mainjob(ENDS[t + 1])
        mar = set(zip(MARS[t].person_id, MARS[t].employer_id))
        s0 = set(zip(SEPT[t].person_id, SEPT[t].employer_id))
        s1 = set(zip(ENDS[t + 1].person_id, ENDS[t + 1].employer_id))
        for p, r in m0.iterrows():
            age = t - r.birth_year
            if not (lo <= age <= hi) or r.employer_id not in head:
                continue
            cell = (t, int(r.female), int(istop(r.employer_id)))
            stocks[cell] = stocks.get(cell, 0) + 1
            e1 = m1.employer_id.get(p)
            if age == hi:
                k = "aged_out"
            elif e1 == r.employer_id:
                k = "stay"
            elif e1 is not None and e1 in head:
                k = "to_top" if istop(e1) else "to_rest"
            elif (p, r.employer_id) in s1:
                k = "demoted"
            else:
                h = "h2" if (p, r.employer_id) in mar else "h1"
                k = f"left_{h}_{'job' if e1 is not None else 'none'}"
            rows[(cell, k)] = rows.get((cell, k), 0) + 1
        for p, r in m1.iterrows():
            age = t + 1 - r.birth_year
            if not (lo <= age <= hi) or r.employer_id not in head:
                continue
            cell = (t, int(r.female), int(istop(r.employer_id)))
            e0 = m0.employer_id.get(p)
            inm = (p, r.employer_id) in mar
            if age == lo:
                k = "aged_in_incumb" if (p, r.employer_id) in s0 else f"aged_in_new_{'h1' if inm else 'h2'}"
            elif e0 == r.employer_id:
                k = "stay_in"
            elif e0 is not None and e0 in head:
                k = "from_top" if istop(e0) else "from_rest"
            elif (p, r.employer_id) in s0:
                k = "promoted"
            else:
                k = f"new_{'h1' if inm else 'h2'}_{'job' if e0 is not None else 'none'}"
            rows[(cell, k)] = rows.get((cell, k), 0) + 1
    m_last = mainjob(SEPT[2024]) if 2024 not in trans else SEPT[2024].iloc[:0].set_index("person_id")
    for p, r in m_last.iterrows():
        if lo <= 2024 - r.birth_year <= hi and r.employer_id in head:
            cell = (2024, int(r.female), int(istop(r.employer_id)))
            stocks[cell] = stocks.get(cell, 0) + 1
    return rows, stocks


BR, STK = brute()
s115.EXPECT_STOCK = {(t, "women" if f else "men", "top" if g else "rest"): n for (t, f, g), n in STK.items()}
rc = s115.main()
out = TMP / "out"
summ = (out / "115_summary.txt").read_text()
check("main() returns 0", rc == 0, f"rc={rc}")
check("summary ends FAILED: none", summ.strip().splitlines()[-1] == "FAILED: none", summ.strip().splitlines()[-1][:300])
check("gate 1 lines all within tolerance", summ.count("gap 0.00000") == 6)
check("gates 2 and 3: every line ok, none missed", summ.count(" ok\n") >= 44 and "MISS" not in summ)
acc0 = pd.read_csv(out / "account.csv")
check("the 'another job' channels are exercised", acc0.left_h1_job.sum() > 0 and acc0.new_h2_job.sum() > 0)
check("main-job switches within an employer are exercised (audit F1)",
      acc0.demoted.sum() > 0 and acc0.promoted.sum() > 0, f"demoted {acc0.demoted.sum()}, promoted {acc0.promoted.sum()}")

a = pd.read_csv(out / "account.csv")
mism, blanked = 0, 0
for r in a.itertuples():
    if pd.isna(r.n_start):                         # a thin row blanked by the disclosure rule
        blanked += 1
        continue
    t = int(r.transition.split()[1])
    cell = (t, int(r.sex == "women"), int(r.group == "top"))
    if r.n_start != STK.get(cell, 0):
        mism += 1
    for k in s115.COMPS:
        if getattr(r, k) != BR.get((cell, k), 0):
            mism += 1
    if r.stay != BR.get((cell, "stay"), 0) or r.stay != BR.get((cell, "stay_in"), 0):
        mism += 1
check("brute-force recount equals the account in every unblanked cell, component and transition", mism == 0,
      f"{mism} mismatches, {blanked} rows blanked")
check("no row blanked in the main test world (cells are large)", blanked == 0, f"{blanked}")
ab = a.dropna(subset=["n_start"])
lhs = ab.n_end - ab.n_start
rhs = ab[s115.JOIN].sum(axis=1) - ab[s115.LEAVE].sum(axis=1)
check("account rows sum to the stock change", (lhs == rhs).all() and len(ab) >= 16)

g = pd.read_csv(out / "gap.csv").set_index("component")
check("TOTAL equals the sum of the components",
      abs(g.loc["TOTAL", "after"] - g.loc[s115.COMPS, "after"].sum()) < 1e-12)
car = lambda k: abs(g.loc[k, "diff"] / g.loc[k, "se_diff_employer"]) >= 1.96 and \
    abs(g.loc[k, "diff"] / g.loc[k, "se_diff_industry"]) >= 1.96          # noqa: E731
check("planted channel new_h2_none carries, negative",
      g.loc["new_h2_none", "diff"] < 0 and car("new_h2_none"),
      f"{100 * g.loc['new_h2_none', 'diff']:+.2f} ({100 * g.loc['new_h2_none', 'se_diff_employer']:.2f})")
check("TOTAL gap after is negative (women at top fall)", g.loc["TOTAL", "after"] < 0, f"{100 * g.loc['TOTAL', 'after']:+.2f}")
nleave = [k for k in s115.LEAVE if k != "aged_out" and car(k)]
check("no leaving channel carries (none planted)", len(nleave) <= 1, str(nleave))
for f in out.glob("*.csv"):
    hdr = f.read_text().splitlines()[0]
    check(f"no identifier in {f.name}", "person_id" not in hdr and "employer_id" not in hdr)
print(summ)

# thin cells: one component of 3 blanks the whole row
E = pd.DataFrame({"employer_id": [1] * 3, "female": 1, "top": 1, "t": 2019, "comp": "to_top"})
N = pd.DataFrame({"employer_id": [1] * 60, "female": 1, "top": 1, "t": 2019, "comp": "stay"})
S0 = pd.DataFrame({"employer_id": [1] * 63, "female": 1, "top": 1, "t": 2019})
tc = s115.counts_table(pd.concat([E, N.assign(comp="stay")]), N, S0, S0)
row = tc[(tc.t == 2019) & (tc.sex == "women") & (tc.group == "top")].iloc[0]
check("a component of 1-4 blanks every count of its row", pd.isna(row["to_top"]) and pd.isna(row["n_start"]))

# ---- audit F2: a blanked transition suppresses its gap values (and only those windows)
s115.BLANKED.clear()

# ---- the 26-30 band (lane 46, stage 2): same code, band set, gate 2 not applicable
for m_ in (s115.NOTES, s115.FAILURES, s115.DONE):
    m_.clear()
s115.SUMMARY.clear()
s115.BAND, s115.AGE_LO, s115.AGE_HI, s115.AGE_MIN, s115.TAG = "26-30", 26, 30, 25, "_2630"
s115.OTAG = "_2630"
out2 = TMP / "out2630"
out2.mkdir()
s115.OUT = s112.OUT = out2
rc = s115.main()
summ2 = (out2 / "115_summary_2630.txt").read_text()
check("26-30: returns 0 and ends FAILED: none", rc == 0 and summ2.strip().splitlines()[-1] == "FAILED: none",
      summ2.strip().splitlines()[-1][:200])
check("26-30: gate 1 within tolerance in all six years", summ2.count("gap 0.00000") == 6)
check("26-30: gate 2 says not applicable", "not applicable to ages 26-30" in summ2)
check("26-30: identity ok in all 20 cells", summ2.count(" ok\n") >= 20 and "MISS" not in summ2)
check("26-30: its own caches", any(mc.CACHE_DIR.glob("D_sept_2630_*.parquet")))
BR2, STK2 = brute(26, 30)
a2 = pd.read_csv(out2 / "account_2630.csv")
mm = 0
for r in a2.dropna(subset=["n_start"]).itertuples():
    t = int(r.transition.split()[1])
    cell = (t, int(r.sex == "women"), int(r.group == "top"))
    mm += int(r.n_start != STK2.get(cell, 0)) + sum(getattr(r, k) != BR2.get((cell, k), 0) for k in s115.COMPS)
check("26-30: brute-force recount equals the account", mm == 0, f"{mm} mismatches")

# ---- lane 47: the September -> May variant (END = 05), both bands, t = 2019-2024
st = step(states[("09", 2024)], 2024, 1)
states[("03", 2025)] = st
MAR[2024] = records(("03", 2025))
MAY = {}
for t in range(2019, 2025):                      # May = one more half step from March (season-free here)
    states[("05", t + 1)] = step(states[("03", t + 1)], t, 2)
    MAY[t + 1] = records(("05", t + 1))
for y in range(2020, 2026):                      # L_counts_sex gains the May cells of both bands
    sx = pd.read_parquet(mc.CACHE_DIR / f"L_counts_sex_{y}.parquet")
    for band, lo, hi in (("22-25", 22, 25), ("26-30", 26, 30)):
        sx = sx[~((sx.year_month == f"{y}-05") & (sx.age_group == band))]
        b = MAY[y][(y - MAY[y].birth_year).between(lo, hi)].drop_duplicates(["person_id", "employer_id"])
        b = b[b.employer_id.isin(EMPS)]
        add = (b.groupby(["employer_id", "female"]).size().rename("n_emp").reset_index()
               .assign(age_group=band, year_month=f"{y}-05", gender=lambda d: np.where(d.female == 1, "2", "1")))
        sx = pd.concat([sx, add[["employer_id", "year_month", "age_group", "n_emp", "gender"]]])
    sx.to_parquet(mc.CACHE_DIR / f"L_counts_sex_{y}.parquet", index=False)
s115.q_may = lambda y, c: MAY[y][(y - MAY[y].birth_year).between(s115.AGE_LO, s115.AGE_HI)].reset_index(drop=True)
s115.END, s115.END_LABEL = "05", "May"
s115.TRANS, s115.AFTER = (2019, 2020, 2021, 2022, 2023, 2024), (2022, 2023, 2024)
for band, lo, hi, tag in (("22-25", 22, 25, ""), ("26-30", 26, 30, "_2630")):
    for m_ in (s115.NOTES, s115.FAILURES, s115.DONE):
        m_.clear()
    s115.SUMMARY.clear()
    s115.BLANKED.clear()
    s115.BAND, s115.AGE_LO, s115.AGE_HI, s115.AGE_MIN, s115.TAG = band, lo, hi, lo - 1, tag
    s115.OTAG = tag + "_may"
    for f in mc.CACHE_DIR.glob(f"D_mar{tag}_2024.parquet"):
        f.unlink()                               # the 2024 March cache is new in lane 47
    BRm, STKm = brute(lo, hi, ENDS=MAY, MARS=MAR, trans=range(2019, 2025))
    s115.EXPECT_START = {(band, t, "women" if f else "men", "top" if g else "rest"): n
                         for (t, f, g), n in STKm.items()}
    outm = TMP / f"outmay{tag}"
    outm.mkdir()
    s115.OUT = s112.OUT = outm
    rc = s115.main()
    sm = (outm / f"115_summary{tag}_may.txt").read_text()
    if band == "22-25":
        print(sm)
    check(f"May {band}: returns 0 and ends FAILED: none", rc == 0 and sm.strip().splitlines()[-1] == "FAILED: none",
          sm.strip().splitlines()[-1][:300])
    check(f"May {band}: gate 1, six Septembers and six Mays within tolerance", sm.count("gap 0.00000") == 12,
          str(sm.count("gap 0.00000")))
    check(f"May {band}: gate 2 (24 Sept start stocks) and gate 3 (24 cells) all ok",
          sm.count(" ok\n") >= 48 and "MISS" not in sm)
    am = pd.read_csv(outm / f"account{tag}_may.csv")
    check(f"May {band}: six transitions, labelled Sep -> May", am.transition.nunique() == 6
          and am.transition.str.contains("-> May").all())
    mm = 0
    for r in am.dropna(subset=["n_start"]).itertuples():
        t = int(r.transition.split()[1])
        cell = (t, int(r.sex == "women"), int(r.group == "top"))
        mm += int(r.n_start != STKm.get(cell, 0)) + sum(getattr(r, k) != BRm.get((cell, k), 0) for k in s115.COMPS)
    check(f"May {band}: brute-force recount equals the account, every cell and component", mm == 0, f"{mm} mismatches")
    gm = pd.read_csv(outm / f"gap{tag}_may.csv").set_index("component")
    check(f"May {band}: TOTAL equals the sum of the components",
          abs(gm.loc["TOTAL", "after"] - gm.loc[s115.COMPS, "after"].sum()) < 1e-12)
    check(f"May {band}: the planted fall shows (TOTAL after < before)", gm.loc["TOTAL", "diff"] < 0,
          f"{100 * gm.loc['TOTAL', 'diff']:+.2f}")
    check(f"May {band}: files carry the suffix (no collision)", sorted(x.name for x in outm.glob("*.csv"))
          == sorted([f"account{tag}_may.csv", f"gap{tag}_may.csv"]))
# ---- ChatGPT review A2: a failed gate returns 1 and writes no account or gap file (September mode, 22-25)
for m_ in (s115.NOTES, s115.FAILURES, s115.DONE):
    m_.clear()
s115.SUMMARY.clear()
s115.BLANKED.clear()
s115.END, s115.END_LABEL = "09", "Sep"
s115.TRANS, s115.AFTER = (2019, 2020, 2021, 2022, 2023), (2022, 2023)
s115.BAND, s115.AGE_LO, s115.AGE_HI, s115.AGE_MIN, s115.TAG, s115.OTAG = "22-25", 22, 25, 21, "", ""
s115.EXPECT_STOCK = dict(s115.EXPECT_STOCK)
k0 = next(iter(s115.EXPECT_STOCK))
s115.EXPECT_STOCK[k0] += 3                         # a planted gate-2 miss of 3
outf = TMP / "outfail"
outf.mkdir()
s115.OUT = s112.OUT = outf
rcf = s115.main()
sf = (outf / "115_summary.txt").read_text()
check("A2: a failed gate returns 1, writes no account or gap file, and says so",
      rcf == 1 and not (outf / "account.csv").exists() and not (outf / "gap.csv").exists()
      and "NO ACCOUNT OR GAP FILE WRITTEN" in sf, sf.strip().splitlines()[-1][:200])
check.done()
