#!/usr/bin/env python3
"""
test_119_office_channel.py -- the dry run of script 119 (lane 51).

THE WORLD. 114's grid: 240 employers (tier 3 the top quartile), 60 persons aged
22-25 per employer each September 2019-2024, half women; 23 industries plus 12
employers without a key. Each employer gets a 2019 incumbent mix (31-69):
  office-heavy (30% SSYK group 4) when (e // 8) % 2 == 0, else light (5%);
  stem-heavy (30% SSYK 21/25) when (e // 16) % 2 == 0, else light (5%),
  so office and stem are nearly independent of each other and of the tier;
  one in ten incumbents uncoded; 8 employers with fewer than 5 coded (no value).

WORLD 1, THE PLANT: from September 2023, at TOP employers that are office-heavy,
both sexes are 10 points less often new arrivals since March. Nothing else.
Expected: PRIMARY about -0.10, placebo A (stem) about 0, placebo B (fake launch
2021/22) about 0, verdict TESTED; S1/S2 both about -0.10; S3 about 0.

WORLD 2, NO OFFICE CHANNEL: the same fall at ALL top employers, office or not.
Expected: PRIMARY about 0, verdict NOT SUPPORTED.

Also: the 45b gate reproduces 114's own 'both' fit on window H and a perturbed
value is caught; the 8 thin employers drop out and are counted; no identifier
in the exports; cells with fewer than 5 employers are withheld; no SQL.

    python3 revision/local/test_119_office_channel.py
"""
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import _fixtures_trip37 as fx  # noqa: E402

mc, TMP = fx.sandbox("119", ("CANARIES_119_OUT", "CANARIES_114_OUT", "CANARIES_113_OUT",
                             "CANARIES_112_OUT", "CANARIES_110_OUT", "CANARIES_107_OUT"))
s119 = fx.load("119_office_channel.py", "s119")
s114, s113, s112 = s119.s114, s119.s113, s119.s112
for m in (s119, s114, s113, s112):
    m.OUT, m.CACHE = TMP / "out", mc.CACHE_DIR
check = fx.Check()
SHARE = Path(mc.SHARE)
SEED = int(os.environ.get("TEST_SEED", "119"))

EMPS = list(range(1, 241))
tier = lambda e: e % 4                                          # noqa: E731
size = lambda e: 4.2 if tier(e) == 3 else 1 + (e // 4) % 5     # noqa: E731
fx.install_score(mc, EMPS, tier, size, SHARE)
TOP = {e for e in EMPS if tier(e) == 3}
OFFICE_HI = {e for e in EMPS if (e // 8) % 2 == 0}
STEM_HI = {e for e in EMPS if (e // 16) % 2 == 0}
THIN = set(EMPS[5::30])                                          # 8 employers, < 5 coded incumbents
UNRES = set(EMPS[::20])
MONTHS = [f"{y}-{m:02d}" for y in range(2019, 2026) for m in range(1, 13 if y < 2025 else 7)]

# the employer mix, written to its own cache name so 82's cascade (the exposure score) is untouched
mix = []
for e in EMPS:
    n = 3 if e in THIN else 100
    po = 0.30 if e in OFFICE_HI else 0.05
    ps = 0.30 if e in STEM_HI else 0.05
    no, ns = int(round(n * 0.9 * po)), int(round(n * 0.9 * ps))
    mix += [(e, "41-49", "411", no, "2019"), (e, "41-49", "251", ns, "2017"),
            (e, "41-49", "533", int(n * 0.9) - no - ns, "2019"),
            (e, "50+", "___", max(n - int(n * 0.9), 1), "none"),
            (e, "22-25", "411", 50, "2019"),                      # young rows must be ignored
            (e, "35-40", "411", 10, "2021")]                      # forward-only codes must be ignored (audit F1)
s119.CASC_FILE = "L_test119_mix.parquet"
pd.DataFrame(mix, columns=["employer_id", "age_group", "ssyk3", "n", "source_year"]).to_parquet(mc.CACHE_DIR / s119.CASC_FILE)


def world(plant_office: bool) -> None:
    rng = np.random.default_rng(SEED)
    BASE, PRIOR, EDU = {}, {}, {}
    pid = 0
    for t in range(2019, 2025):
        rb, rp, re_ = [], [], []
        for e in EMPS:
            shock = rng.normal(0, 0.03)
            hit = t >= 2023 and e in TOP and (e in OFFICE_HI or not plant_office)
            for k in range(60):
                pid += 1
                rb.append((pid, e, 20000, k % 2))
                re_.append((pid, "6" if rng.random() < 0.4 else "4"))
                if rng.random() < 0.60 + shock + (0.10 if hit else 0.0):
                    rp.append((pid, e, 19000))
                elif rng.random() < 0.6:
                    rp.append((pid, EMPS[(e + 7) % 240], 19000))
        BASE[t] = pd.DataFrame(rb, columns=s112.B_COLS)
        PRIOR[t] = pd.DataFrame(rp, columns=s113.P_COLS)
        EDU[t] = pd.DataFrame(re_, columns=s113.EDU_COLS)
    LAM = {"22-25": 8, "26-30": 9, "31-34": 7, "35-40": 8, "41-49": 10, "50+": 12}
    Eb, Bb, Mb = np.meshgrid(EMPS, list(LAM), MONTHS, indexing="ij")
    o = pd.DataFrame({"employer_id": Eb.ravel(), "age_group": Bb.ravel(), "year_month": Mb.ravel()})
    o["n_emp"] = fx.poisson_same_noise(o["age_group"].map(LAM).to_numpy(float)
                                       * o["employer_id"].map(size).to_numpy(float), 115)
    SX = o.assign(gender="1")
    for y in range(2019, 2026):
        o[o.year_month.str.slice(0, 4) == str(y)].to_parquet(mc.CACHE_DIR / f"L_counts_{y}.parquet", index=False)
        sx = SX[SX.year_month.str.slice(0, 4) == str(y)].copy()
        if y in BASE:
            sx = sx[~((sx.year_month == f"{y}-09") & (sx.age_group == "22-25"))]
            add = (BASE[y].groupby(["employer_id", "female"]).size().rename("n_emp").reset_index()
                   .assign(age_group="22-25", year_month=f"{y}-09",
                           gender=lambda d: np.where(d.female == 1, "2", "1")))
            sx = pd.concat([sx, add[["employer_id", "year_month", "age_group", "n_emp", "gender"]]])
        sx.to_parquet(mc.CACHE_DIR / f"L_counts_sex_{y}.parquet", index=False)
    for name, frames, cols in (("base", BASE, s112.B_COLS), ("prior", PRIOR, s113.P_COLS)):
        for t, df in frames.items():
            mc.write_cache(df[cols], mc.CACHE_DIR / f"D_{name}_{t}.parquet")
    for t, df in EDU.items():
        mc.write_cache(df.astype({"niva": "string"}), mc.CACHE_DIR / f"D_edu_{t}.parquet")


key = pd.DataFrame({"employer_id": [e for e in EMPS if e not in UNRES]})
key["ind3"] = (key["employer_id"] % 23 + 100).astype(str)
key["source"] = "Ftg_2019"
key.to_parquet(mc.CACHE_DIR / s114.KEY_FILE, index=False)
s112.open_conn = lambda: (_ for _ in ()).throw(RuntimeError("no SQL in the test world"))
for f in ("q_base", "q_outcome", "q_study"):
    setattr(s112, f, lambda t, c: (_ for _ in ()).throw(RuntimeError("no SQL in the test world")))
s113.q_prior = s113.q_edu = s112.q_base


def gate_value() -> float:
    """114's own 'both' fit on window H, on the same world (what lane 45b exported on MONA)."""
    a = s119.arrival_panel([])
    code, *_ = s114.industry_codes(a["employer_id"])
    a["ind_code"] = a["employer_id"].map(code).astype("int64")
    d = a[a["t"].isin((2022, 2023, 2024))].copy()
    d["post"] = (d["t"] >= 2023).astype(int)
    return s114.fit(d, "arrived", "y ~ top * post + female * post + female:top", "top:post")["coef"]


def reset():
    for x_ in (s119.NOTES, s119.FAILURES, s119.DONE, s119.ROWS):
        x_.clear()
    s119.SUMMARY.clear()


def run():
    reset()
    (TMP / "out" / "office_cells.csv").unlink(missing_ok=True)
    rc = s119.main()
    return rc, (TMP / "out" / "119_summary.txt").read_text(), pd.read_csv(TMP / "out" / "office_channel.csv")


def row(m, spec, term):
    return m[(m.spec == spec) & (m.term == term)].iloc[0]


near = lambda r, v: abs(r.coef - v) < 2.5 * r.se_industry + 0.01   # noqa: E731

# ---------------- world 1: the office channel planted
world(plant_office=True)
s119.GATE_45B = gate_value()
reset()
rc, summ, m = run()
check("world 1: main() returns 0", rc == 0, f"rc={rc}")
check("world 1: summary ends FAILED: none", summ.strip().splitlines()[-1] == "FAILED: none",
      summ.strip().splitlines()[-1][:200])
check("gate row reproduces 114's own fit exactly", abs(row(m, "gate_45b", "top_x_post").coef - s119.GATE_45B) < 1e-12)
TTO = "top_x_post_x_office_hi"
for spec, term, v in (("PRIMARY", TTO, -0.10), ("S1", TTO, -0.10), ("S2", TTO, -0.10),
                      ("S3", "female_x_top_x_post_x_office_hi", 0.0), ("PLACEBO_A", "top_x_post_x_stem_hi", 0.0),
                      ("PLACEBO_A_race", TTO, -0.10), ("PLACEBO_A_race", "top_x_post_x_stem_hi", 0.0),
                      ("PLACEBO_B", TTO, 0.0), ("R1", TTO, -0.10), ("PRIMARY", "top_x_post", 0.0)):
    r = row(m, spec, term)
    check(f"world 1: {spec} {term} reads {v:+.2f}", near(r, v), f"{r.coef:+.3f} [{r.se_industry:.3f}]")
s4 = row(m, "S4", "top_x_post_x_office_z")
check("world 1: S4 (continuous) negative", s4.coef < 0, f"{s4.coef:+.4f}")
check("world 1: verdict TESTED", "OFFICE CHANNEL: TESTED" in summ)
n_emp_fit = row(m, "PRIMARY", TTO).n_employers
check("thin employers (< 5 coded incumbents) drop out of the mix fits", n_emp_fit == 240 - len(THIN),
      f"{n_emp_fit}")
check("young rows and forward-only (2020-21) codes are ignored (office-light employers stay light)",
      abs(s119.employer_mix(s119.cascade()).loc[str(EMPS[8]), "office_share"] - 0.05) < 0.01)
c = pd.read_csv(TMP / "out" / "office_cells.csv")
check("cells: 8 rows (top x office_hi x post)", len(c) == 8, str(len(c)))
_m = s119.employer_mix(s119.cascade())
check("forward-only codes count as uncoded (coded share about 90/110)",
      abs(_m.loc[str(EMPS[8]), "coded_share"] - 90 / 110) < 0.02, f"{_m.loc[str(EMPS[8]), 'coded_share']:.3f}")
check("no identifier in the exports", not ({"person_id", "employer_id"} & (set(m.columns) | set(c.columns))))
print(summ)

# audit F2: a degenerate split (a mass of zeros at the median) gives no verdict
_ = s119.add_split(pd.DataFrame({"office_share": np.r_[np.zeros(90), np.ones(10)],
                                 "stem_share": np.r_[np.zeros(90), np.ones(10)],
                                 "employer_id": np.arange(100)}), "H")
check("a degenerate split is recorded (ties at 0 counted high -> 100%)", s119.SPLITS["H:stem"] == 1.0, str(s119.SPLITS))
check("... and the verdict refuses to read it", "no verdict" in " ".join(s119.verdict()), " ".join(s119.verdict()))

# a cell with fewer than 5 employers is withheld whole
small = s119.cells.__wrapped__ if hasattr(s119.cells, "__wrapped__") else None
old = s119.FLOOR_EMP
s119.FLOOR_EMP = 10 ** 6
check("cells under the employer floor are withheld whole",
      s119.cells(s119.attach(s119.arrival_panel([]), s119.employer_mix(s119.cascade())))
      .drop(columns=["top", "office_hi", "post"]).isna().all().all())
s119.FLOOR_EMP = old

# a perturbed gate value is caught and stops the fits
s119.GATE_45B += 0.001
rc, summ, m = run()
check("a gate that does not reproduce is a FAILURE and no test number is fitted",
      rc == 1 and "gate 45b" in summ.splitlines()[-1] and "PRIMARY" not in set(m.spec), summ.splitlines()[-1][:160])
check("... and no cells file is written after a failed gate (audit F8)",
      not (TMP / "out" / "office_cells.csv").exists())
s119.GATE_45B -= 0.001

# ---------------- world 2: the fall at all top employers, no office channel
world(plant_office=False)
s119.GATE_45B = gate_value()
rc, summ, m = run()
r = row(m, "PRIMARY", TTO)
check("world 2: PRIMARY reads 0", near(r, 0.0), f"{r.coef:+.3f} [{r.se_industry:.3f}]")
r = row(m, "PRIMARY", "top_x_post")
check("world 2: the fall sits in top x post (about -0.10)", near(r, -0.10), f"{r.coef:+.3f} [{r.se_industry:.3f}]")
check("world 2: verdict NOT SUPPORTED", "OFFICE CHANNEL: NOT SUPPORTED" in summ, summ[-600:])
check.done()
