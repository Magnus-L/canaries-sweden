#!/usr/bin/env python3
"""
test_zerofill_neutralisation.py -- do the invented employer-months reach a
                                   coefficient of Eq. (1) or Eq. (2)?

THE CLAIM UNDER TEST. The panel builders give every employer a row for
every month in the data and write zero where the register has no record.
Some of those zeros are true (the employer exists and has nobody in that
age band that month). Others are INVENTED: the employer has closed, has
not yet been founded, or files nothing for a spell. The zero-fill screen of
11 December 2026 (handbook V17) judged the invented rows harmless, because
an employer-month with zero in every band is an all-zero employer-by-month
group, and a Poisson fit with an employer-by-month effect discards such a
group. That was an argument. This test makes it evidence.

THE WORLD. 240 synthetic employers, half of them exposed. Four planted
kinds of absence, each in both halves:
    closes after June 2023          (rows after exit are invented)
    founded in June 2019            (rows before entry are invented)
    founded in March 2022           (the same, inside the 2021-25 window)
    files nothing Jul to Dec 2022   (a gap)
Eighteen employers per half have a small young band, so their young cell is
often a TRUE zero while the employer is alive. Those rows must stay.

WHAT IS ASSERTED, for the headline panel (61, Eq. (1), step and pooled) and
for the sex panel (67, Eq. (2)), both built by the scripts' own builders:
  1 the builder does invent rows of every planted kind;
  2 the rows outside the planted lifetimes are exactly the all-zero
    employer-months;
  3 coefficients and standard errors are identical with and without them;
  4 the fit uses the same number of observations either way;
  5 the test can fail: without the employer-by-month effect the invented
    rows DO move the coefficient, and dropping the TRUE zeros moves it
    even with the effect in place.

    CANARIES_DRYRUN=1 python3 revision/local/test_zerofill_neutralisation.py
"""
import importlib.util
import os
import shutil
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

os.environ["CANARIES_DRYRUN"] = "1"
HERE = Path(__file__).resolve().parent
MONA, UPLOAD = HERE.parent / "mona", HERE.parent / "upload"
TMP = Path(tempfile.mkdtemp(prefix="canaries_zf_"))
SHARE = TMP / "input"; SHARE.mkdir()
for f in ("daioe_quartiles.dta", "eloundou_ssyk4.dta",
          "utb_grupp2_sun2020_niva3_inr4_nyckel.dta"):
    shutil.copy(UPLOAD / f, SHARE / f)
os.environ["CANARIES_SHARE"] = str(SHARE)
sys.path.insert(0, str(MONA))
import mona_common as mc  # noqa: E402
mc.SHARE = str(SHARE); mc.CACHE_DIR = TMP / "cache"; mc.CACHE_DIR.mkdir()


def load(n, a):
    sp = importlib.util.spec_from_file_location(a, MONA / n)
    m = importlib.util.module_from_spec(sp); sp.loader.exec_module(m); return m


s67 = load("67_gender_on_the_new_design.py", "s67")
s67.OUT = TMP / "out"; s67.OUT.mkdir(); s67.CACHE = mc.CACHE_DIR
s61 = s67._mod("61_redated_triple.py", "s61"); s61.OUT = s67.OUT
j47 = s61._j47()
FAILS = []
TOL = 1e-8          # two fits on the same effective sample agree to this


def check(name, cond, detail=""):
    print(("PASS " if cond else "FAIL ") + name + (f"  [{detail}]" if detail else ""))
    if not cond:
        FAILS.append(name)


# ======================================================================
# The world: who exists when
# ======================================================================
MONTHS = [f"{y}-{m:02d}" for y in range(2019, 2026)
          for m in range(1, 13 if y < 2025 else 7)]
BANDS = ["22-25"] + j47.INCUMBENT_BANDS
N = 240
HIGH = set(range(1, 121))                       # the exposed half
FIRST, LAST = MONTHS[0], MONTHS[-1]


def halves(lo, hi):
    """The same ids in the exposed half and, shifted by 120, in the other."""
    return list(range(lo, hi + 1)) + list(range(lo + 120, hi + 121))


CLOSERS = halves(1, 12)          # last month 2023-06
BORN_2019 = halves(13, 24)       # first month 2019-06
BORN_2022 = halves(25, 36)       # first month 2022-03
GAPPERS = halves(37, 42)         # nothing filed 2022-07 to 2022-12
SMALL_YOUNG = halves(43, 60)     # alive throughout, young band often empty


def alive(e: int, ym: str) -> bool:
    """Does employer e file a declaration in month ym? This calendar is the
    population at risk, and the only place it is written down."""
    if e in CLOSERS:
        return ym <= "2023-06"
    if e in BORN_2019:
        return ym >= "2019-06"
    if e in BORN_2022:
        return ym >= "2022-03"
    if e in GAPPERS:
        return not ("2022-07" <= ym <= "2022-12")
    return True


def world(seed: int = 17) -> pd.DataFrame:
    """Head counts by employer, age band, sex and month, the way the
    register delivers them: a row only where at least one worker is
    declared. A decline is planted among the young of exposed employers
    from January 2024, larger for women, so the coefficients are not zero."""
    rr = np.random.default_rng(seed)
    rows = []
    for e in range(1, N + 1):
        for ym in MONTHS:
            if not alive(e, ym):
                continue
            for a in BANDS:
                for g in ("1", "2"):
                    lam = 10.0
                    if a == "22-25":
                        lam = 0.6 if e in SMALL_YOUNG else 7.0
                        if e in HIGH and ym >= "2024-01":
                            lam *= 0.70 if g == "2" else 0.80
                    n = int(rr.poisson(lam))
                    if n > 0:
                        rows.append((e, a, g, ym, n))
    return pd.DataFrame(rows, columns=["employer_id", "age_group", "gender",
                                       "year_month", "n_emp"])


W = world()
EXPO = pd.DataFrame({"employer_id": range(1, N + 1)})
EXPO["fq"] = [4 if e in HIGH else 1 + e % 3 for e in EXPO["employer_id"]]


def outside(b: pd.DataFrame) -> pd.Series:
    """True on the rows the planted calendar says are not at risk."""
    return ~pd.Series([alive(e, ym) for e, ym in
                       zip(b["employer_id"], b["year_month"].astype(str))],
                      index=b.index)


def all_zero_months(b: pd.DataFrame) -> pd.Series:
    """True on the rows of an employer-month with nobody in any cell."""
    return b.groupby("fe_emp_t")["n_emp"].transform("sum") == 0


def fit(b, tag, terms, fes=None):
    r = mc.run_fepois_multi(b, s67.OUT, tag=tag, terms=terms,
                            fes=fes or j47.FES)
    return r.set_index("term")


def same(a, b, terms, col):
    return float(max(abs(float(a.loc[t, col]) - float(b.loc[t, col]))
                     for t in terms))


def compare(name, full, terms):
    """Fit `full` and the same panel without the rows outside the planted
    lifetimes, and hold the two results against each other."""
    inv = outside(full)
    kept = full[~inv]
    check(f"{name}: the builder invents employer-months outside the lifetimes",
          int(inv.sum()) > 0,
          f"{int(inv.sum()):,} of {len(full):,} rows ({inv.mean():.1%})")
    ym = full.loc[inv, "year_month"].astype(str)
    e = full.loc[inv, "employer_id"]
    kinds = {"after exit": e.isin(CLOSERS).sum(),
             "before a 2022 entry": e.isin(BORN_2022).sum(),
             "in a gap": e.isin(GAPPERS).sum()}
    if FIRST in set(full["year_month"].astype(str)):
        kinds["before a 2019 entry"] = e.isin(BORN_2019).sum()
    check(f"{name}: of every planted kind",
          all(v > 0 for v in kinds.values()),
          ", ".join(f"{k} {int(v):,}" for k, v in kinds.items()))
    check(f"{name}: they are exactly the all-zero employer-months",
          bool((inv == all_zero_months(full)).all()),
          f"months {ym.min()} to {ym.max()}")
    true_zero = int(((full["n_emp"] == 0) & ~inv).sum())
    check(f"{name}: true zeros inside the lifetimes remain in both panels",
          true_zero > 0 and int((kept["n_emp"] == 0).sum()) == true_zero,
          f"{true_zero:,} rows")
    a = fit(full, f"zf_{name}_with", terms)
    b = fit(kept, f"zf_{name}_without", terms)
    dc, ds = same(a, b, terms, "coef"), same(a, b, terms, "se")
    check(f"{name}: identical coefficients with and without the invented rows",
          dc < TOL, f"largest difference {dc:.1e} over {len(terms)} terms; "
          + " ".join(f"{float(a.loc[t, 'coef']):+.4f}" for t in terms[-2:]))
    check(f"{name}: identical standard errors", ds < TOL,
          f"largest difference {ds:.1e}")
    na, nb = int(a["n_obs_fit"].max()), int(b["n_obs_fit"].max())
    check(f"{name}: the fit uses the same observations either way",
          na == nb and na <= len(kept),
          f"{na:,} in both; rows handed over {len(full):,} and {len(kept):,}")
    return a, b, kept


# ======================================================================
# Eq. (1): the headline panel, built by 61's own builder
# ======================================================================
counts1 = (W.groupby(["employer_id", "age_group", "year_month"], observed=True)
           ["n_emp"].sum().reset_index())
skel1 = s61.build_skeleton(counts1, "22-25", j47)
b1, step_terms, pool_terms = s61.attach_exposure(skel1, EXPO)
check("Eq. (1): every planted employer is in the panel",
      b1["employer_id"].nunique() == N, f"{b1['employer_id'].nunique()} of {N}")
check("Eq. (1): the panel is balanced, so the builder filled every month",
      len(b1) == N * len(BANDS) * b1["year_month"].nunique(),
      f"{len(b1):,} rows, {b1['year_month'].nunique()} months from "
      f"{b1['year_month'].min()}")
a_step, _, kept1 = compare("Eq1_step", b1, step_terms)
a_pool, _, _ = compare("Eq1_pooled", b1, pool_terms)
check("Eq. (1): the planted decline is recovered, so the fit is not empty",
      float(a_pool.loc["post2024_x_high_x_young", "coef"]) < -0.15,
      f"{float(a_pool.loc['post2024_x_high_x_young', 'coef']):+.4f}")

# ======================================================================
# Eq. (2): the sex panel, built by 67's own builder, from January 2019
# ======================================================================
skel2 = s67.build_skeleton_sex(W, "22-25", j47, "n_emp")
b2 = skel2.merge(EXPO, on="employer_id", how="inner")
b2["high"] = (b2["fq"] == 4).astype(int)
b2, sex_terms = s67.add_gender_terms(b2, "2024-01")
check("Eq. (2): the panel starts in January 2019, before the 2019 entrants",
      b2["year_month"].min() == FIRST and b2["employer_id"].nunique() == N,
      f"from {b2['year_month'].min()}, {b2['employer_id'].nunique()} employers")
a_sex, _, _ = compare("Eq2_sex", b2, sex_terms)
check("Eq. (2): the planted female differential is recovered",
      float(a_sex.loc["post_x_high_x_young_x_female", "coef"]) < -0.05,
      f"{float(a_sex.loc['post_x_high_x_young_x_female', 'coef']):+.4f}")

# ======================================================================
# The test can fail
# ======================================================================
# (a) Take the employer-by-month effect away and the invented rows are
#     ordinary zeros that pull on the month-by-age effects.
NO_EMP_T = ("fe_emp_age", "fe_t_age")
w = fit(b1, "zf_ctl_with", pool_terms, NO_EMP_T)
wo = fit(kept1, "zf_ctl_without", pool_terms, NO_EMP_T)
d = same(w, wo, pool_terms, "coef")
check("without the employer-by-month effect the invented rows DO move "
      "the coefficient", d > 1e-4, f"largest difference {d:.1e}")

# (b) A true zero is information. Dropping the young cells that are empty
#     while the employer is alive changes the estimate.
no_true = kept1[kept1["n_emp"] > 0]
t = fit(no_true, "zf_ctl_notruezero", pool_terms)
d2 = same(a_pool, t, pool_terms, "coef")
check("dropping the TRUE zeros does move the coefficient", d2 > 1e-4,
      f"largest difference {d2:.1e}; {len(kept1) - len(no_true):,} rows dropped")

print("\n" + ("ALL PASS" if not FAILS else f"FAILED: {FAILS}"))
shutil.rmtree(TMP, ignore_errors=True)
sys.exit(1 if FAILS else 0)
