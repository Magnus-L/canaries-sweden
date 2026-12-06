#!/usr/bin/env python3
"""
test_117_graduates.py -- the dry run of script 117 (lane 48).

THE WORLD. 240 grid employers (tier 3 = our headline top), ten outside the
headline set, ten public employers (SNI 841). Twenty education fields with
Eloundou exposure 0.05 ... 1.00; employers' 2019 workforce leans to high-
exposure fields at tier-3 employers, so the SSR-style top quartile is close
to tier 3. Graduate cohorts 2017-2023, 4,000 each: 20 per cent fail the
student-aid rule (continuing students), 10 per cent have no aid in the two
years before (entered work first). From July of the graduation year each
graduate holds one employer (15 per cent none), with 10 per cent of months
unpaid; the chance of a top employer is 0.02 + 0.9 x field exposure; pay 30,000
at top, 22,000 elsewhere on the grid, 20,000 outside and public.

THE PLANT. From cohort 2022 on (the cohort behind SSR's January-2024 jump), women's top jobs are redirected to rest
employers with probability 0.6. So for later cohorts: women's top share
falls; earnings in high-exposure fields fall relative to low (field slope
turns negative), more for women; men are untouched.

CHECKS. Gates pass; an independent recount of the earnings slope; the plant
is read in A (slopes), B (share series) and C (destinations); a failed gate
writes no analytical file; no identifiers; the run id on every file.

    python3 revision/local/test_117_graduates.py
"""
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import _fixtures_trip37 as fx  # noqa: E402

mc, TMP = fx.sandbox("117", ("CANARIES_117_OUT", "CANARIES_112_OUT", "CANARIES_110_OUT", "CANARIES_107_OUT"))
os.environ["CANARIES_117_BOOT"] = "100"
s117 = fx.load("117_graduates.py", "s117")
s112 = s117.s112
for m in (s117, s112):
    m.OUT, m.CACHE = TMP / "out", mc.CACHE_DIR
s117.N_BOOT = 100
check = fx.Check()
SHARE = Path(mc.SHARE)
rng = np.random.default_rng(int(os.environ.get("TEST_SEED", "117")))

EMPS = list(range(1, 241))
tier = lambda e: e % 4                                          # noqa: E731
size = lambda e: 4.2 if tier(e) == 3 else 1 + (e // 4) % 5     # noqa: E731
fx.install_score(mc, EMPS, tier, size, SHARE)
TOP = np.array([e for e in EMPS if tier(e) == 3])
REST = np.array([e for e in EMPS if tier(e) != 3])
OUTS = np.arange(9001, 9011)
PUB = np.arange(9501, 9511)
MONTHS = [f"{y}-{m:02d}" for y in range(2019, 2026) for m in range(1, 13 if y < 2025 else 7)]

# ---- fields, exposure, key
NF = 20
FIELDS = pd.DataFrame({"grp": [f"F{i:02d}" for i in range(NF)], "niva": [f"6{i:02d}" for i in range(NF)],
                       "inr": [f"{i:04d}" for i in range(NF)], "elo": (np.arange(NF) + 1) / NF})
FIELDS["ssyk4"] = [f"{2000 + i:04d}" for i in range(NF)]
ELO = FIELDS[["ssyk4", "elo"]].copy()
DAIOE = FIELDS[["ssyk4"]].assign(daioe=FIELDS["elo"] + rng.normal(0, 0.05, NF))
s117.load_edu_key = lambda: FIELDS[["niva", "inr", "grp"]].copy()
s117.load_eloundou = lambda: ELO.copy()
s117.load_daioe = lambda: DAIOE.copy()
W = FIELDS[["niva", "inr", "ssyk4"]].assign(n=500)
s117.q_weights = lambda c: W.copy()

# ---- 2019 workforce by employer x field (SSR employer classification)
rows = []
for e in list(EMPS) + list(OUTS) + list(PUB):
    hi = e in set(TOP)
    p = np.exp((3.0 if hi else -1.0) * FIELDS["elo"].to_numpy())
    cnt = rng.multinomial(40 if hi else 25, p / p.sum())
    for i, n in enumerate(cnt):
        if n:
            rows.append((e, FIELDS.niva[i], FIELDS.inr[i], int(n)))
EDU = pd.DataFrame(rows, columns=["employer_id", "niva", "inr", "n"])
NEW = np.arange(9601, 9611)                      # employers born in 2022, high exposure (dynamic classes)
EDU_NEW = []
for e in NEW:
    p = np.exp(3.0 * FIELDS["elo"].to_numpy())
    for i, n in enumerate(rng.multinomial(40, p / p.sum())):
        if n:
            EDU_NEW.append((e, FIELDS.niva[i], FIELDS.inr[i], int(n)))
EDU_NEW = pd.DataFrame(EDU_NEW, columns=EDU.columns)
s117.q_empedu = lambda y, c: (pd.concat([EDU, EDU_NEW]) if y >= 2022 else EDU).copy()
key = pd.DataFrame({"employer_id": list(EMPS) + list(OUTS) + list(PUB) + list(range(9601, 9611))})
key["ind3"] = np.where(key.employer_id.between(9501, 9510), "841", (key.employer_id % 23 + 100).astype(str))
key["source"] = "Ftg_2019"
key["employer_id"] = key["employer_id"].astype(str)          # script 80 writes ids as text (audit F1)

# ---- caches 112 reads (as in test_116)
LAM = {"22-25": 8, "26-30": 9, "31-34": 7, "35-40": 8, "41-49": 10, "50+": 12}
Eb, Bb, Mb = np.meshgrid(EMPS, list(LAM), MONTHS, indexing="ij")
o = pd.DataFrame({"employer_id": Eb.ravel(), "age_group": Bb.ravel(), "year_month": Mb.ravel()})
o["n_emp"] = fx.poisson_same_noise(o["age_group"].map(LAM).to_numpy(float)
                                   * o["employer_id"].map(size).to_numpy(float), 117)
for y in range(2019, 2026):
    o[o.year_month.str.slice(0, 4) == str(y)].to_parquet(mc.CACHE_DIR / f"L_counts_{y}.parquet", index=False)
    o.assign(gender="1")[o.year_month.str.slice(0, 4) == str(y)].to_parquet(
        mc.CACHE_DIR / f"L_counts_sex_{y}.parquet", index=False)
key.to_parquet(mc.CACHE_DIR / s117.KEY_FILE, index=False)

# ---- graduates
NC = 4000
G, AID, emp_of, pay_of, start = {}, {}, {}, {}, {}
pid0 = 1
for g in s117.COHORTS:
    ids = np.arange(pid0, pid0 + NC)
    pid0 += NC
    fem = rng.integers(0, 2, NC)
    fi = rng.integers(0, NF, NC)
    cont = rng.random(NC) < 0.2
    noprior = rng.random(NC) < 0.1
    G[g] = pd.DataFrame({"person_id": ids, "level": "6", "plevel": "6", "female": fem, "birth_year": g - rng.integers(22, 27, NC),
                         "aid_g": np.where(cont, 60000, 10000), "niva": FIELDS.niva.to_numpy()[fi],
                         "inr": FIELDS.inr.to_numpy()[fi]})
    for i, pid in enumerate(ids):
        AID.setdefault(g - 1, {})[pid] = 0 if noprior[i] else 50000
        AID.setdefault(g - 2, {})[pid] = 0 if noprior[i] else 50000
        start[pid] = (g, 7)
        r = rng.random()
        if r < 0.15:
            emp_of[pid] = None
            continue
        p_top = 0.02 + 0.9 * FIELDS.elo[fi[i]]
        if rng.random() < p_top:
            e = int(rng.choice(TOP))
            if g >= 2022 and fem[i] == 1 and rng.random() < 0.6:     # the plant (cohorts entering after mid-2022)
                e = int(rng.choice(REST))
        else:
            e = int(rng.choice(np.concatenate([REST, OUTS, PUB])))
        emp_of[pid] = e
        pay_of[pid] = 30000 if e in set(TOP) else (22000 if e <= 240 else 20000)
# audit F4: some 2018 graduates take a second degree in 2021 (same person, both cohorts)
G[2018].loc[G[2018].index[:300], "birth_year"] = 2000   # young enough for the 22-25 account in 2021-24
_rep = G[2018].head(300).copy()
G[2021] = pd.concat([G[2021], _rep], ignore_index=True)
CAND = pd.concat(G.values(), ignore_index=True)
s117.q_grad = lambda g, c: G[g].copy()
def _aid(y, c):
    a = pd.DataFrame({"person_id": CAND.person_id, "aid": CAND.person_id.map(AID.get(y, {})).fillna(0).astype(int)})
    return pd.concat([a, a.head(7).assign(aid=0)], ignore_index=True)   # duplicate persons, as Individ has (run 1)


s117.q_aid = _aid
s117.q_p40 = lambda g, c: pd.DataFrame({"plevel": ["6"], "p40": [30000.0]})
gap = {}


def month_records(ym):
    rows_ = []
    for pid, e in emp_of.items():
        if e is None or ym < start[pid]:
            continue
        if rng.random() < 0.10:
            continue
        rows_.append((pid, e, pay_of[pid]))
    return pd.DataFrame(rows_, columns=["person_id", "employer_id", "pay"])


MREC = {ym: month_records(ym) for ym in s117.MONTHS}
s117.q_month = lambda ym, c: MREC[ym].copy()
s112.open_conn = lambda: type("C", (), {"close": lambda self: None, "cursor": lambda self: None})()
s117.schema_check = lambda conn: None
s117.ensure_cand = lambda conn: True

# ---- independent recount of the earnings slope (all, Eloundou, cohort 2023 vs 2018)
def brute_field_earn(g):
    d = G[g].copy()
    d = d[(d.aid_g < 30000) & (d.person_id.map(lambda p: AID[g - 1][p] > 0 or AID[g - 2][p] > 0))]
    d = d[(g + 2 - d.birth_year) <= 34]
    win = [(g + 1, m) for m in range(7, 13)] + [(g + 2, m) for m in range(1, 7)]
    earn = pd.concat([MREC[w].groupby("person_id").pay.sum() for w in win], axis=1).sum(axis=1)
    d["earn"] = d.person_id.map(earn).fillna(0)
    d = d.merge(FIELDS[["niva", "grp", "elo"]], on="niva")
    return d.groupby("grp").agg(n=("earn", "size"), earn=("earn", "mean"), elo=("elo", "first"))


b, c_ = brute_field_earn(2018), brute_field_earn(2023)
j = b.join(c_, lsuffix="_b", rsuffix="_g")
j = j[(j.n_b >= 10) & (j.n_g >= 10)]
yv = (j.earn_g / j.earn_b - 1).to_numpy()
BR_SLOPE, _ = s117.wls_hc1(j.elo_b.to_numpy(float), yv, j.n_g.to_numpy(float))

# ---- the cell LPM equals the individual regression (point and HC1 SE)
cr = np.random.default_rng(5)
cells = pd.DataFrame([(y, m, g, a) for y in (2022, 2023) for m in (1, 2, 3) for g in ("a", "b", "c")
                      for a in (23, 25, 28)], columns=["y", "m", "grp", "age"])
cells["n"] = cr.integers(3, 12, len(cells))
cells["k"] = [cr.integers(0, n + 1) for n in cells["n"]]
lp = s117.lpm(cells, "k", "n")
ind_rows = []
for _, r_ in cells.iterrows():
    ind_rows += [(r_.y, r_.m, r_.grp, r_.age, 1.0)] * int(r_.k) + [(r_.y, r_.m, r_.grp, r_.age, 0.0)] * int(r_.n - r_.k)
I = pd.DataFrame(ind_rows, columns=["y", "m", "grp", "age", "yv"])
mon = [(y, m) for y in (2022, 2023) for m in (1, 2, 3) if (y, m) != (2023, 1)]
X = np.column_stack([((I.y == y) & (I.m == m)).astype(float) for y, m in mon]
                    + [(I.grp == g).astype(float) for g in ("a", "b", "c")]
                    + [(I.age - 27) / 5, ((I.age - 27) / 5) ** 2])
bb = np.linalg.lstsq(X, I.yv.to_numpy(), rcond=None)[0]
ee = I.yv.to_numpy() - X @ bb
iv = np.linalg.inv(X.T @ X)
VV = iv @ ((X.T * ee ** 2) @ X) @ iv * len(I) / (len(I) - X.shape[1])
lpx = lp.set_index(["y", "m"])
dc = max(abs(lpx.loc[t, "coef"] - bb[i]) for i, t in enumerate(mon))
ds = max(abs(lpx.loc[t, "se"] - np.sqrt(VV[i, i])) for i, t in enumerate(mon))
check("B: the cell LPM equals the individual OLS, coefficients and HC1 SE", dc < 1e-9 and ds < 1e-9, f"{dc:.1e} {ds:.1e}")

rc = s117.main()
out = TMP / "out"
summ = (out / f"117_summary{s117.TAG}.txt").read_text()
print(summ)
check("main() returns 0", rc == 0, f"rc={rc}")
check("summary ends FAILED: none", summ.strip().splitlines()[-1] == "FAILED: none", summ.strip().splitlines()[-1][:300])
check("gate 3 reported, no employer counts in it", "GATE 3" in summ and "employers," not in summ.split("GATE 3")[1].split("\n\n")[0])

# ---- employer classes: public never eligible; dynamic classes pick up firms born in 2022
ind_ = s117.load_industry()
key_ = FIELDS[["niva", "inr", "grp"]].copy()
fx_ = s117.field_exposure(W.copy(), key_, ELO.copy(), DAIOE.copy())
c19 = s117.employer_classes(EDU.copy(), 2019, key_, fx_, ind_)
c22 = s117.employer_classes(pd.concat([EDU, EDU_NEW]), 2022, key_, fx_, ind_, cutoff=c19["cutoff"])
check("public employers (SNI 841) never eligible; ids as text in the key",
      not (set(PUB.tolist()) & c19["elig"]) and len(c19["elig"]) > 200 and set(c19["cat"][PUB].unique()) == {"excl"})
check("2022 classes put most new high-exposure employers in SSR-Q4; 2019 does not know them",
      len(set(NEW.tolist()) & c22["q4"]) >= 5 and not (set(NEW.tolist()) & set(c19["cat"].index)))
check("the cutoff is a number; employers at or below it are not Q4",
      all(c19["cat"][e] != "q4" for e in c19["cat"].index if e in c19["elig"]
          and not (e in c19["q4"])) and 0.15 <= c19["share"] <= 0.35, f"share {c19['share']:.3f}")

# ---- A
sl_all = pd.read_csv(out / f"grad_slopes{s117.TAG}.csv")
check("A: slopes for base 2018 and the 2019 check", set(sl_all["base"]) == {2018, 2019})
sl = sl_all[sl_all["base"] == 2018]
r = sl[(sl["sample"] == "all") & (sl.outcome == "earn") & (sl.exposure == "elo") & (sl.cohort == 2023)].iloc[0]
check("A: independent recount equals the 2023 earnings slope", abs(r.slope - BR_SLOPE) < 1e-9, f"{r.slope:.5f} vs {BR_SLOPE:.5f}")
check("A: earnings if employed at 6,000 SEK estimated (v2 audit F2)",
      sl[(sl.outcome == "earn_c6") & (sl.exposure == "elo")].slope.notna().sum() >= 15)
parts = sl[(sl["sample"] == "all") & sl.outcome.str.startswith("earn_from_") & (sl.exposure == "elo") & (sl.cohort == 2023)]
check("A: the employer-category parts add exactly to the earnings slope", abs(parts.slope.sum() - r.slope) < 1e-9,
      f"{parts.slope.sum():.6f} vs {r.slope:.6f}")
q4p = parts[parts.outcome == "earn_from_q4"].slope.iloc[0]
check("A: the SSR-Q4 part is the negative one (planted: women redirected from top)", q4p < 0, f"{q4p:+.3f}")
early = sl[(sl["sample"] == "all") & (sl.outcome == "earn") & (sl.exposure == "elo") & (sl.cohort.isin([2019, 2020]))]
late = sl[(sl["sample"] == "all") & (sl.outcome == "earn") & (sl.exposure == "elo") & (sl.cohort.isin([2022, 2023]))]
check("A: earnings slope negative for late cohorts, near zero for early (planted)",
      late.slope.max() < 0 and early.slope.abs().max() < 2 * early.se.max() + 0.02,
      f"early {list(early.slope.round(3))}, late {list(late.slope.round(3))}")
wm = sl[(sl["sample"] == "women-men") & (sl.outcome == "earn") & (sl.exposure == "elo") & (sl.cohort == 2023)].iloc[0]
w23 = sl[(sl["sample"] == "women") & (sl.outcome == "earn") & (sl.exposure == "elo") & (sl.cohort == 2023)].iloc[0]
m23 = sl[(sl["sample"] == "men") & (sl.outcome == "earn") & (sl.exposure == "elo") & (sl.cohort == 2023)].iloc[0]
check("A: women and men on the same fields; the women-men slope is their difference and clearly negative",
      w23.fields == m23.fields == wm.fields and wm.slope < 0 and wm.slope / wm.se_field_boot < -1,
      f"women {w23.slope:+.3f}, men {m23.slope:+.3f}, diff {wm.slope:+.3f} ({wm.se_field_boot:.3f})")
pre = sl[(sl["sample"] == "women-men") & (sl.outcome == "earn") & (sl.exposure == "elo") & (sl.cohort == 2019)].iloc[0]
check("A: no women-men slope before the plant", abs(pre.slope) < 2.5 * max(pre.se, pre.se_field_boot),
      f"{pre.slope:+.3f} ({pre.se:.3f})")

# ---- B
lp = pd.read_csv(out / f"grad_q4_lpm{s117.TAG}.csv")
mw = lp[(lp.variant == "main") & (lp["sample"] == "women") & (lp.y == 2025)].coef_rel_jan2023.mean()
mm = lp[(lp.variant == "main") & (lp["sample"] == "men") & (lp.y == 2025)].coef_rel_jan2023.mean()
md = lp[(lp.variant == "main") & (lp["sample"] == "women-men") & (lp.y == 2025)]
check("B: women's LPM share at SSR-Q4 falls after January 2023, men's flat (planted)",
      mw < -0.03 and abs(mm) < 0.05 and mw < mm - 0.1 and (md.coef_rel_jan2023 / md.se).mean() < -2,
      f"women {mw:+.3f}, men {mm:+.3f}")
check("B: all five LPM variants present", set(lp.variant) == {v[0] for v in s117.LPM_VARIANTS})
se_ = pd.read_csv(out / f"grad_q4_series{s117.TAG}.csv")
check("B: raw/std shares rounded to 3 decimals", ((se_.share_q4_raw.dropna() * 1000).round(6) % 1 == 0).all())

# ---- C
de = pd.read_csv(out / f"grad_destinations{s117.TAG}.csv")
k = de[(de.threshold == 5000) & (de.stat == "share") & (de.dest == "ssr_q4") & (de["sex"] == "women-men") & (de.window == "change")].iloc[0]
check("C: women-men change in the SSR-Q4 destination is negative and clear", k.value < 0 and abs(k.value / k.se_field_boot) > 2,
      f"{100 * k.value:+.1f} ({100 * k.se_field_boot:.1f})")
k2 = de[(de.threshold == 5000) & (de.stat == "share") & (de.dest == "other_private") & (de["sex"] == "women-men") & (de.window == "change")].iloc[0]
check("C: ... and positive in other private employers (employed elsewhere)", k2.value > 0, f"{100 * k2.value:+.1f}")
k3 = de[(de.threshold == 5000) & (de.stat == "earn_from") & (de.dest == "q4") & (de["sex"] == "women-men") & (de.window == "change")].iloc[0]
check("C: women's earnings made at SSR-Q4 employers fall relative to men's", k3.value < 0, f"{k3.value:+.0f}")
check("C: run at 6,000 SEK as well", (de.threshold == 6000).any())
sh = de[(de.stat == "share") & de["sex"].isin(["women", "men"]) & (de.window != "change")]
for (thr, sx, w_), x in sh.groupby(["threshold", "sex", "window"]):
    pass
tot = sh.groupby(["threshold", "sex", "window"]).value.apply(lambda v: v.isna().any() or abs(v.sum() - 1) < 0.01)
check("C: published destination shares are a complete partition (no lone suppressed complement)", tot.all())
check("C: no 'all' share published beside women and men", "all" not in set(de["sex"]))

# ---- E: a brute recount of one stock
acc = pd.read_csv(out / f"grad_account{s117.TAG}.csv")
cand = CAND.drop_duplicates("person_id").set_index("person_id")
cy = {pid: g for g in s117.COHORTS for pid in G[g].person_id}
mrec = MREC[(2023, 5)]
mrec = mrec[mrec.employer_id.isin(TOP)].drop_duplicates("person_id")
mrec = mrec[(2023 - mrec.person_id.map(cand.birth_year)).between(22, 25)]
mrec = mrec[(mrec.person_id.map(cand.female) == 1) & (mrec.person_id.map(cy) <= 2022)]
x = acc[(acc["end"] == "may") & (acc.t == 2022) & (acc.side == "stock_end") & (acc.top == 1) & (acc["sex"] == "women")
        & (acc.status == "graduated_by_t")]
check("E: May-2023 stock of women graduates at top employers equals a brute recount (nearest 10)",
      abs(x.n.sum() - len(mrec)) <= 10, f"{x.n.sum()} vs {len(mrec)}")
anyg = {}
for g in s117.COHORTS:
    for pid in G[g].person_id:
        anyg.setdefault(pid, set()).add(g)
mr2 = mrec[mrec.person_id.map(lambda p: bool(anyg.get(p, set()) & {2020, 2021}))]
x2 = acc[(acc["end"] == "may") & (acc.t == 2022) & (acc.side == "stock_end") & (acc.top == 1)
         & (acc["sex"] == "women") & (acc.status == "graduated_t1_t2")]
check("E recent: May-2023 stock of women graduated 2020-21 at top employers equals a brute recount",
      abs(x2.n.sum() - len(mr2)) <= 10, f"{x2.n.sum()} vs {len(mr2)}")
fa = pd.read_csv(out.parent / f"{out.name}_internal" / "account_full.csv")
k_ = ["end", "t", "sex", "top", "side", "comp"]
bt = fa[fa.scheme == "by_t"].assign(by=lambda d: d.status == "graduated_by_t").groupby(k_ + ["by"]).n_full.sum()
bt = bt.xs(True, level="by")
rc = fa[fa.scheme == "recent"].groupby(k_).n_full.sum()
check("E recent: the recent statuses partition the by-t graduates exactly", bt.sort_index().equals(rc.sort_index()))
check("E recent: no graduates_later rows under the recent scheme (audit F5)",
      not ((fa.scheme == "recent") & (fa.status == "graduates_later")).any())
multi = sum(len(v) > 1 for v in anyg.values())
check("E recent: the test world has persons with more than one degree (audit F4 is exercised)", multi > 0, str(multi))
j = acc[(acc.side == "joining")].groupby(["end", "t"]).n.sum()
check("E: both account ends present", {"sep", "may"} <= set(acc["end"]))
check("E: counts rounded to 10, none under 10", ((acc.n.dropna() % 10) == 0).all() and (acc.n.dropna() >= 10).all())

# ---- disclosure and files
for f in out.glob("*.csv"):
    hdr = f.read_text().splitlines()[0]
    check(f"{f.name}: no identifier, run id, no unblanked column", "person_id" not in hdr and "employer_id" not in hdr
          and "run_id" in hdr and "_full" not in hdr)
check("internal tables outside the export folder", (TMP / "out_internal").exists() and not (out / "internal_DO_NOT_EXPORT").exists())
import re
_m = re.search(r"\d[\d,]*\s+(of\s+[\d,]+\s+)?(\w+\s+){0,2}employers", summ)
check("summary prints no employer counts", not _m, _m.group(0) if _m else "")

# ---- a failed gate: too few graduates -> rc 1, no analytical file, internal tables still written
for x_ in (s117.NOTES, s117.FAILURES, s117.DONE):
    x_.clear()
s117.SUMMARY.clear()
for f_ in mc.CACHE_DIR.glob("D_grad_*.parquet"):
    f_.unlink()
s117.q_grad = lambda g, c: G[g].head(500).copy()
rc2 = s117.main()
s2 = (out / f"117_summary{s117.TAG}.txt").read_text()
check("a failed gate returns 1 and writes no analytical file", rc2 == 1 and "gate 1" in s2.splitlines()[-1]
      and not any((out / f).exists() for f in s117.EXPORTS.values()))
check("... and loses nothing: the internal tables were written", (TMP / "out_internal" / "slopes_full.csv").exists())
check.done()
