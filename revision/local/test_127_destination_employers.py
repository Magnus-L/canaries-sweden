#!/usr/bin/env python3
"""
test_127_destination_employers.py -- the dry run of script 127 (lane 62).

THE WORLD is test_116's (115's half-year panel of persons born 1989-2003 on
240 grid employers, tier 3 the top quartile, ten employers outside the
headline set), copied below so that the two tests cannot drift in what
they call a person or a main job. Added here, the employers' properties:
  size      top employers 400 counted persons, rest employers 150 or 40,
            outside employers 20, the same every September. Employer 1 has
            no counted person in September 2019 (it 'started' in 2020): its
            September-2019 size is MISSING and must never become zero.
  accounts  top employers: value added per employee 1,200 or 1,500 (half
            each; the employment-weighted median is 1,200, so the 1,500
            ones are 'high'); rest: 600.
            Every seventh rest employer has NO accounts; every eleventh has
            a NEGATIVE value (accounts, no log, not high); one firm has two
            rows; one has no ratio of its own but value added and
            employees. Outside employers have no accounts.

THE MECHANISM PLANTED (test_116's). From September 2022 a woman's move or
hire into a TOP employer is refused with probability 0.8 and she goes to a
rest employer. Top employers are larger and more productive, so among rest
starters women's employer a year later becomes SMALLER and LESS productive
relative to men's after 2022.

WHAT IS CHECKED
  with lane 47's real numbers as the gate, every band MISSES gate 2, exit 2,
  and no analytical file is written;
  with the world's own numbers (an independent recount): exit 0; the cell
  means of six variables equal an independent recount in both windows, both
  sexes and three origins; the plant is read with the right sign and beyond
  two SEs; men's change is small; missing is never zero (employer 1's 2019
  size, employers without accounts, the negative value added); the employer
  table equals a by-hand count and blanks the row with under five
  account-holders; a second run pulls nothing; an unreadable Serrano table
  costs the productivity rows only; a key that matches nothing is called a
  key problem; no identifier leaves.

    python3 revision/local/test_127_destination_employers.py
"""
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import _fixtures_trip37 as fx  # noqa: E402

mc, TMP = fx.sandbox("127", ("CANARIES_127_OUT", "CANARIES_116_OUT", "CANARIES_115_OUT",
                             "CANARIES_112_OUT", "CANARIES_110_OUT", "CANARIES_107_OUT"))
os.environ["CANARIES_116_BOOT"] = "150"
s127 = fx.load("127_destination_employers.py", "s127")
s116, s115, s112 = s127.s116, s127.s115, s127.s112
for m in (s127, s116, s115, s112):
    m.OUT, m.CACHE = TMP / "out", mc.CACHE_DIR
s116.N_BOOT = 150
check = fx.Check()
SHARE = Path(mc.SHARE)
rng = np.random.default_rng(int(os.environ.get("TEST_SEED", "116")))
_stdout = sys.stdout

# ---------------------------------------------------------------- test_116's world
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


# ---------------------------------------------------------------- the pulls
CALLS = {"esize": 0, "serrano": 0}
s112.open_conn = lambda: type("C", (), {"close": lambda self: None})()
s115.schema_check = lambda conn: None
s116.schema_check = lambda conn: None
band_rows = lambda df, t: df[(t - df.birth_year).between(s115.AGE_MIN, s115.AGE_HI)]   # noqa: E731
s115.q_sept = lambda t, c: band_rows(SEPT[t], t).reset_index(drop=True)
born = lambda df: df[df.birth_year.between(*s116.BORN)]                                # noqa: E731
s116.q_pay = lambda d, c: born(PAYM[d])[["person_id", "employer_id", "pay", "birth_year", "female"]].reset_index(drop=True)
EPAY = pd.DataFrame({"employer_id": EMPS + OTHER})
EPAY["n_old"] = np.where(EPAY.employer_id % 17 == 0, 3, 12)
EPAY["mean_lp"] = np.log(wage(EPAY.employer_id.to_numpy()).astype(float))
s116.q_epay = lambda y, c: EPAY.copy()
EPMAP = EPAY[EPAY.n_old >= 5].set_index("employer_id").mean_lp

# employer size: the same every September; employer 1 absent in 2019
SIZE = pd.Series({e: (400 if e in TOP else (150 if e % 3 == 0 else 40)) for e in EMPS} | {e: 20 for e in OTHER},
                 dtype=float)
SIZE19 = SIZE.drop(1)


def fake_esize(date, conn):
    CALLS["esize"] += 1
    s = SIZE19 if date == (2019, "09") else SIZE
    return pd.DataFrame({"employer_id": s.index, "n_all": s.to_numpy().astype(int)})


REST = [e for e in EMPS if e not in TOP]
NOACC = {e for e in REST if e % 7 == 0}
NEG = {e for e in REST if e % 11 == 0 and e not in NOACC}
ACC = pd.DataFrame({"employer_id": [e for e in EMPS if e not in NOACC]})
TOPVA = lambda e: 1500.0 if e % 8 == 3 else 1200.0                                     # noqa: E731
ACC["vapw"] = np.where(ACC.employer_id.isin(TOP), ACC.employer_id.map(TOPVA),
                       np.where(ACC.employer_id.isin(NEG), -50.0, 600.0))
ACC["n_acc"] = ACC.employer_id.map(SIZE)
ACC["va"] = ACC["vapw"] * ACC["n_acc"]
ACC.loc[ACC.employer_id == 2, "vapw"] = np.nan                        # no ratio of its own: va / employees = 600
ACC = pd.concat([ACC, pd.DataFrame({"employer_id": [5], "vapw": [9999.0], "n_acc": [1.0], "va": [9999.0]})],
                ignore_index=True)                                   # a second, smaller row of firm 5: dropped
VAPW = pd.Series({e: (TOPVA(e) if e in TOP else (-50.0 if e in NEG else 600.0)) for e in EMPS if e not in NOACC})
s127_fake = {"shift": 0, "fail": False, "va_scale": 1.0}


def fake_serrano(year, conn):
    CALLS["serrano"] += 1
    if s127_fake["fail"]:
        raise RuntimeError("Serrano_Serrano_20230614 lacks ['ny_foradlvpanst']; similar columns there: []")
    return ACC.assign(employer_id=ACC.employer_id + s127_fake["shift"], va=ACC.va * s127_fake["va_scale"])


s127.q_esize, s127.q_serrano = fake_esize, fake_serrano


# ---------------------------------------------------------------- an independent recount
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
# the employment-weighted median of value added per employee, September-2019 weights
_k = pd.DataFrame({"v": VAPW, "w": SIZE19.reindex(VAPW.index)}).dropna().sort_values("v")
VCUT = float(_k["v"].iloc[int(np.searchsorted(_k["w"].cumsum().to_numpy(), 0.5 * _k["w"].sum()))])
BANDS = {"21-24": (21, 24), "22-25": (22, 25), "26-30": (26, 30)}


def person_values(t, lo, hi, var):
    """The variable for every member of cohort t, by hand."""
    pop = population(t, lo, hi)
    nxt = PAYM[(t + 1, "09")]
    me = mainjob(nxt).employer_id.reindex(pop.index)
    if var == "emp_h1":
        # ZF: members of the September cohort: no pay record a year later is zero pay (116's rule).
        v = (nxt.groupby("person_id").pay.sum().reindex(pop.index).fillna(0) > 0).astype(float)
    elif var == "epay_h1":
        v = me.map(EPMAP)
    elif var == "lsize_h1":
        v = np.log(me.map(SIZE))
    elif var == "big_h1":
        v = (me.map(SIZE) >= 100).astype(float).where(me.notna())
    elif var == "lsize19_h1":
        v = np.log(me.map(SIZE19))
    elif var == "hasacc_h1":
        v = me.isin(VAPW.index).astype(float).where(me.notna())
    elif var == "lvapw_h1":
        v = np.log(me.map(VAPW).where(lambda x: x > 0))
    elif var == "vahigh_h1":
        v = (me.map(VAPW) > VCUT).astype(float).where(me.map(VAPW).notna())
    elif var == "base_lsize19":
        v = np.log(pop.employer_id.map(SIZE19))
    return pop.assign(v=v)


def brute_mean(band, var, cohorts, f, g):
    lo, hi = BANDS[band]
    vals = []
    for t in cohorts:
        x = person_values(t, lo, hi, var)
        vals.append(x.loc[(x.female == f) & (x.grp == g), "v"].dropna().mean())
    return float(np.mean(vals))


PRE, POST = (2019, 2020, 2021), (2022, 2023)


def brute_wm(band, var, g):
    ch = lambda f: brute_mean(band, var, POST, f, g) - brute_mean(band, var, PRE, f, g)   # noqa: E731
    return ch(1) - ch(0)


print("--- the SQL text ---")
q = []
s127.q_esize = lambda d, c: q.append(d)
import importlib  # noqa: E402
src127 = (Path(s127.__file__)).read_text()
check("the size query counts DISTINCT persons aged 22-69 per employer on the server and returns no person row",
      "COUNT(DISTINCT x.person_id) AS n_all" in src127 and "GROUP BY x.employer_id" in src127
      and "BETWEEN {SIZE_AGES[0]} AND {SIZE_AGES[1]}" in src127)
check("the accounts query names only the five verified Serrano columns",
      set(s127.SERRANO_COLS.values()) == {"P1207_Lopnr_ORGNR", "ser_year", "ny_foradlvpanst", "rr04c_foradlv",
                                          "bslov_antanst"})
s127.q_esize = fake_esize

print("\n--- main() against numbers that are not this world's: gate 2 must stop every band ---")
check("without lane 47's export the gate says NOT RUN rather than passing",
      s127.lane47_values() is None)
_reader = s127.lane47_values
s127.lane47_values = lambda: {(b, v, k): 0.5 for b in ("21-24", "22-25", "26-30") for v, k in s127.GATE_KEYS}
rc = s127.main()
sys.stdout = _stdout
out = TMP / "out"
summ = (out / "127_summary.txt").read_text()
check("exit 2; every band is refused at gate 2; no analytical file is written",
      rc == 2 and summ.count("A GATE FAILED") == 3 and summ.count("gate 2") >= 3
      and not (out / "dest_did.csv").exists() and not (out / "dest_cells.csv").exists(), f"rc {rc}")
check("the employer table and the stock gate are still delivered",
      (out / "employers_2019.csv").exists() and "stock cells equal lane 46's" in summ)

print("\n--- main() against the world's own numbers ---")
WORLD47 = {(b, v, k): brute_wm(b, v, 0 if "rest" in k else 2)
           for b in BANDS for v in ("epay_h1", "emp_h1")
           for k in ("women-men rest", "women-men outside")}
# written as lane 47 would have written it, and read back by the script's own reader
(TMP / "out" / "pay_did_world.csv").write_text(
    "band,var,contrast,value\n" + "".join(f"{b},{v},{k},{x!r}\n" for (b, v, k), x in WORLD47.items()))
s127.LANE47_DID = TMP / "out" / "pay_did_world.csv"
s127.lane47_values = _reader
s127.GATE_TOL = 5e-5          # the recount is float64, the script's sums float32 (in MONA both sides are 116's own code)
before = dict(CALLS)
rc = s127.main()
sys.stdout = _stdout
summ = (out / "127_summary.txt").read_text()
print(summ)
check("exit 0 and the summary ends FAILED: none", rc == 0 and summ.strip().splitlines()[-1] == "FAILED: none",
      f"rc {rc}; {summ.strip().splitlines()[-1][:300]}")
check("the second run pulls nothing: sizes and accounts come from the cache", CALLS == before, f"{before} -> {CALLS}")
check("gates: stocks, lane 47's contrasts (read from its export file) and the coverage all pass in three bands",
      summ.count("four contrasts against lane 47") == 3 and summ.count("gate 3 2") == 3 and "MISS" not in summ
      and "NOT RUN" not in summ and "per cent of the paper's" in summ)
did = pd.read_csv(out / "dest_did.csv")
cells = pd.read_csv(out / "dest_cells.csv")
coh = pd.read_csv(out / "dest_cohorts.csv")
et = pd.read_csv(out / "employers_2019.csv")
check("dest_did: three bands x eight variables x eleven contrasts", len(did) == 3 * 8 * 11, str(len(did)))
check("the primary family is twelve contrasts and Holm ran", int(did["primary"].sum()) == 12
      and did.loc[did["primary"] == True, "p"].notna().all())  # noqa: E712
check("windows: before 2019-2021, after 2022-2023",
      set(cells.loc[cells["var"] == "lsize_h1", "cohorts"]) == {"2019 2020 2021", "2022 2023"})

print("\n--- cell means against the independent recount ---")
cx = cells.set_index(["band", "var", "window", "sex", "group"])["mean"]
worst = {}
for var in ("lsize_h1", "big_h1", "lsize19_h1", "hasacc_h1", "lvapw_h1", "vahigh_h1"):
    dev = 0.0
    for band in BANDS:
        for w, ts in (("before", PRE), ("after", POST)):
            for f, sx in ((1, "women"), (0, "men")):
                for g, gn in ((1, "top"), (0, "rest"), (2, "outside")):
                    got = cx[(band, var, w, sx, gn)]
                    want = brute_mean(band, var, ts, f, g)
                    if np.isnan(got) and np.isnan(want):
                        continue
                    dev = max(dev, abs(got - want) if np.isfinite(got) else np.inf)
    worst[var] = dev
    check(f"{var}: 36 cell means equal the recount (within 2e-4)", dev < 2e-4, f"largest deviation {dev:.2e}")
got = cx[("22-25", "base_lsize19", "before", "men", "rest")]
want = brute_mean("22-25", "base_lsize19", PRE, 0, 0)
check("missing is not zero: the origin's September-2019 size leaves out employer 1's workers",
      abs(got - want) < 2e-4 and np.isfinite(got), f"{got:.5f} vs {want:.5f}")
x = person_values(2019, 22, 25, "lvapw_h1")
check("the world has what the rule is about: persons at employers without accounts and with negative value added",
      int(x["v"].isna().sum()) > 200 and len(NOACC) >= 20 and len(NEG) >= 10)

print("\n--- the plant ---")
dx = did.set_index(["band", "var", "contrast"])
for var in ("lsize_h1", "lvapw_h1", "vahigh_h1", "big_h1"):
    r = dx.loc[("22-25", var, "women-men rest")]
    check(f"{var}: women minus men among rest starters falls after 2022, beyond two SEs, and equals the recount",
          r["value"] < 0 and abs(r["value"] / r["se_employer"]) > 2
          and abs(r["value"] - brute_wm("22-25", var, 0)) < 2e-4,
          f"{r['value']:+.4f} ({r['se_employer']:.4f})")
r = dx.loc[("22-25", "lsize_h1", "men rest")]
check("men who start at rest employers: no change in the size of the employer a year later (within 3 SE)",
      abs(r["value"]) < 3 * r["se_employer"], f"{r['value']:+.4f} ({r['se_employer']:.4f})")
check("the summary prints the primary family, the levels and the employer table",
      "PRIMARY FAMILY: women minus men" in summ and "LEVELS, ages 22-25" in summ
      and "THE EMPLOYERS OF SEPTEMBER 2019" in summ and "REJECTS" in summ)

print("\n--- the employer table ---")
e = et.set_index("group")
w_top, w_rest = SIZE19[SIZE19.index.isin(TOP)], SIZE19[SIZE19.index.isin(REST)]
check("the employment-weighted median of the world is 1,200", VCUT == 1200.0, str(VCUT))
check("top: 60 employers, mean log size log(400), all with accounts, half of the persons above the median",
      e.loc["top", "n_employers"] == 60 and abs(e.loc["top", "mean_log_size_weighted"] - np.log(400)) < 1e-9
      and e.loc["top", "share_persons_with_accounts"] == 1 and abs(e.loc["top", "share_persons_vahigh"] - 0.5) < 1e-9
      and abs(e.loc["top", "mean_log_vapw_weighted"] - 0.5 * (np.log(1200) + np.log(1500))) < 1e-9,
      str(e.loc["top"].to_dict()))
check("rest: 179 employers (employer 1 is not there in 2019); the share with accounts is the by-hand share",
      e.loc["rest", "n_employers"] == 179
      and abs(e.loc["rest", "share_persons_with_accounts"]
              - w_rest[~w_rest.index.isin(NOACC)].sum() / w_rest.sum()) < 1e-9
      and abs(e.loc["rest", "share_persons_at_100plus"] - w_rest[w_rest >= 100].sum() / w_rest.sum()) < 1e-9)
check("outside: fewer than five employers with accounts, so the whole row is blanked",
      bool(e.loc["outside"].drop("run_id").isna().all()))

print("\n--- disclosure ---")
files = [did, cells, coh, et]
check("no identifier column; the run id on every file",
      not any(c in f.columns for f in files for c in ("employer_id", "person_id", "memp_h1")) and all("run_id" in f.columns for f in files))
check("counts only for whole populations", set(coh.loc[coh["mean"] > 5000, "var"]) <= {"n_persons"}
      and "n_full" not in cells.columns)
_n = 12 * 5 * 2 * 3
_T = pd.DataFrame({"t": np.repeat(list(s116.COHORTS), _n // 5), "female": np.tile([0, 1], _n // 2),
                   "grp": np.tile(np.repeat([0, 1, 2], 2), _n // 6)})
for v in s127.BOOT_VARS + list(s127.BASE_VARS):
    _T[v] = 1.0
_T["big_h1"] = 0.0
_T["employer_id"] = np.arange(len(_T))            # every person at an employer of their own
_T["memp_h1"] = np.arange(len(_T))
_T.loc[_T.groupby(["t", "female", "grp"]).cumcount() < 3, "big_h1"] = 1.0       # 3 with, 9 without, per cohort cell
_c = s127.cells_table("22-25", _T).set_index(["var", "window", "sex", "group"])["mean"]
check("a 0/1 cell with fewer than five persons on one side is blanked; a continuous cell of 12 is not",
      bool(_c.xs("big_h1", level="var").isna().all()) and bool(_c.xs("lsize_h1", level="var").notna().all()))

# the same persons, now at three employers a year later in every cohort cell
_T2 = _T.assign(memp_h1=_T.groupby(["t", "female", "grp"]).cumcount() % 3)
_c2 = s127.cells_table("22-25", _T2).set_index(["var", "window", "sex", "group"])["mean"]
_h2 = s127.cohort_table("22-25", _T2).set_index(["var", "t", "sex", "group"])["mean"]
check("an employer property resting on fewer than five employers is blanked, in both tables; "
      "the person's own age and the origin employer's properties (twelve employers) are not",
      bool(_c2.xs("lsize_h1", level="var").isna().all()) and bool(_c2.xs("lvapw_h1", level="var").isna().all())
      and bool(_h2.xs("lsize_h1", level="var").isna().all())
      and bool(_c2.xs("base_age", level="var").notna().all())
      and bool(_c2.xs("base_lsize", level="var").notna().all()) and bool(_h2.xs("base_lsize", level="var").notna().all()))

check("the same floor names the outcomes whose contrasts are blanked: employer properties, never the person's own",
      s127.thin_vars(_T) == [] and {"lsize_h1", "lvapw_h1", "epay_h1"} <= set(s127.thin_vars(_T2))
      and "emp_h1" not in s127.thin_vars(_T2), str(s127.thin_vars(_T2)))

print("\n--- lane 47's export is gone: the gate is reported as not run, the results are delivered ---")
s127.LANE47_DID = TMP / "out" / "no_such_file.csv"
rc = s127.main()
sys.stdout = _stdout
summ_n = (out / "127_summary.txt").read_text()
check("exit 0, three NOT RUN lines, and the same contrasts as with the gate",
      rc == 0 and summ_n.count("gate 2") >= 3 and summ_n.count("NOT RUN") == 3
      and abs(pd.read_csv(out / "dest_did.csv").set_index(["band", "var", "contrast"])
              .loc[("22-25", "lsize_h1", "women-men rest"), "value"]
              - dx.loc[("22-25", "lsize_h1", "women-men rest"), "value"]) < 1e-12, f"rc {rc}")
s127.LANE47_DID = TMP / "out" / "pay_did_world.csv"

print("\n--- an unreadable accounts table costs the productivity rows only ---")
(mc.CACHE_DIR / "D_serrano_2019.parquet").unlink()
s127_fake["fail"] = True
rc = s127.main()
sys.stdout = _stdout
summ2 = (out / "127_summary.txt").read_text()
did2 = pd.read_csv(out / "dest_did.csv").set_index(["band", "var", "contrast"])
check("exit 1; the reason is in the summary; size results are delivered and equal the full run's",
      rc == 1 and "accounts not read" in summ2 and "lacks ['ny_foradlvpanst']" in summ2
      and abs(did2.loc[("22-25", "lsize_h1", "women-men rest"), "value"]
              - dx.loc[("22-25", "lsize_h1", "women-men rest"), "value"]) < 1e-9)
check("the productivity rows are missing, not zero",
      bool(did2.xs("lvapw_h1", level="var")["value"].isna().all())
      and bool(did2.xs("hasacc_h1", level="var")["value"].isna().all()))
s127_fake["fail"] = False

print("\n--- a key that matches nothing is a key problem ---")
s127_fake["shift"] = 10 ** 6
rc = s127.main()
sys.stdout = _stdout
summ3 = (out / "127_summary.txt").read_text()
check("exit 1 and the summary says so (no employer of September 2019 has accounts)",
      rc == 1 and ("the key does not match" in summ3 or "a key problem" in summ3), f"rc {rc}")
s127_fake["shift"] = 0
(mc.CACHE_DIR / "D_serrano_2019.parquet").unlink(missing_ok=True)

print("\n--- value added in another unit than Serrano's own ratio: the fallback is not used ---")
s127_fake["va_scale"] = 1000.0            # value added in SEK where the ratio is in thousand SEK
rc = s127.main()
sys.stdout = _stdout
summ4 = (out / "127_summary.txt").read_text()
check("exit 0; the firm without a ratio of its own gets no value (214 firms, not 215) and the summary says why",
      rc == 0 and "NOT USED: the two routes are not in the same unit" in summ4
      and "214 firms with a value added per employee" in summ4 and "median of their ratio 0.001" in summ4, f"rc {rc}")
check("with the same unit the fallback is used (215 firms) and the median of the ratio is 1",
      "215 firms with a value added per employee" in summ and "median of their ratio 1.000" in summ)
s127_fake["va_scale"] = 1.0
(mc.CACHE_DIR / "D_serrano_2019.parquet").unlink(missing_ok=True)

print("\n--- preflight (128) ---")
import shutil  # noqa: E402

pre = s127.pre128
C = mc.CACHE_DIR
check("with everything on the share the lane says so",
      "preflight: all " in summ and "nothing rebuilt" in summ)
need62 = [n for n, _, _ in pre.cache_needs("62")]
check("lane 62 asks for the counts of 2019 to 2025, the sex counts, the occupation file and the industry key",
      "L_counts_2020.parquet" in need62 and "I_industry_key.parquet" in need62
      and "L_baseline_2019_cascade.parquet" in need62 and len(need62) == 7 + 5 + 2
      and "I_industry_key.parquet" not in [n for n, _, _ in pre.cache_needs("61")])
shutil.copy(C / "L_counts_2020.parquet", TMP / "L_counts_2020.keep")
(C / "L_counts_2020.parquet").unlink()
REB: list = []


def fake_counts(year):
    REB.append(year)
    return pd.read_parquet(TMP / "L_counts_2020.keep")


pre.pull_counts = fake_counts
lines = pre.ensure("62")
check("a missing count file is pulled again before 110 would have stopped the lane",
      REB == [2020] and any("L_counts_2020.parquet REBUILT by 47L's query" in x for x in lines)
      and (C / "L_counts_2020.parquet").exists())
pre.SCRIPTS["62"] = pre.SCRIPTS["62"] + ["99_never_uploaded.py"]
before = dict(CALLS)
rc = s127.main()
sys.stdout = _stdout
pre.SCRIPTS["62"] = pre.SCRIPTS["62"][:-1]
summP = (out / "127_summary.txt").read_text()
check("a missing script stops lane 62 at the preflight: exit 2, the message in full, no pull",
      rc == 2 and "PREFLIGHT:" in summP and "99_never_uploaded.py" in summP and "nothing was pulled" in summP
      and CALLS == before, f"rc {rc}")

# a rebuilt industry key is compared with the number lane 47 printed
s127.LANE47_SUMMARY = TMP / "116_summary.txt"
check("no summary of lane 47 on the share: the note says nobody has compared the key",
      "nobody has compared" in s127.key_note(1234))
s127.LANE47_SUMMARY.write_text("GATE 0\n  I_industry_key.parquet: 1,234 employers, no duplicates\n")
check("the note compares the rebuilt key with lane 47's number of employers",
      "the same number" in s127.key_note(1234) and "DIFFERENT" in s127.key_note(1200)
      and "1,234 in lane 47's summary" in s127.key_note(1200))
pre.record("62", "I_industry_key.parquet REBUILT by 80's query: 9 rows, 0.1 min")
rc = s127.main()
sys.stdout = _stdout
summK = (out / "127_summary.txt").read_text()
check("a run on a rebuilt key says so in its notes and names the files rebuilt before",
      "the industry key was REBUILT by the preflight" in summK and "REBUILT SINCE SEPTEMBER" in summK
      and "nothing rebuilt" not in summK, f"rc {rc}")
# 112 writes 'driver string' whenever the shared connect() returns; the summary names the route used
s127.NOTES.append("SQL connection: driver string")
s127.route_note()
kept = "SQL connection: driver string" in s127.NOTES
pre.LAST_ROUTE = "DSN=P1207 (driver string gave IM002)"
s127.route_note()
pre.LAST_ROUTE = "driver string"
check("the connection note names the route that was in fact used",
      kept and "SQL connection: driver string" not in s127.NOTES
      and "SQL connection: DSN=P1207 (driver string gave IM002)" in s127.NOTES)

check.done()
