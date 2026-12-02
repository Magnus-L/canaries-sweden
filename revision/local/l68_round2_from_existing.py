#!/usr/bin/env python3
"""
l68_round2_from_existing.py -- what the second-round letter (EL67898R1) asks
for that can be computed from September's exports, with no new MONA run.

WHY. Before writing new MONA code we checked what was already exported. Three
of the requested exhibits need no new fit:

  A  POOLED PATH FROM 2019, like-quarter contrasts. Lane 32 (script 86)
     exported the unrestricted quarterly path 2019Q1-2025Q2 (2022Q1 omitted)
     with its full clustered covariance, at 22-25 and 26-30, on Equation (2)'s
     fixed effects. Each quarter against the SAME calendar quarter of 2019 is
     b(yQq) - b(2019Qq); its standard error needs the covariance, which we
     have. Differencing like quarters removes the calendar cycle without a
     seasonal model, which is what both reviewers suggest.
  B  LEVELS. Lane 39c (script 107) exported quarterly head counts at 22-25
     and 31-69, top quartile and rest, both sexes and by sex, on the headline
     panel's employers. Indexed here to the 2019 mean and summarised by the
     paper's periods.
  C  TABLE 1'S SECOND COLUMN. The later period against the months before the
     rate rise is rb + post in the sex specification; lane 39c exported that
     fit's covariance, so women, men and the differential get standard errors.
     The pooled figure is script 83's window fit (Table A14).

ECONOMIC READING. A tells the reader whether the young-to-older ratio at
exposed employers moved before generative AI existed (it did, in 2020), B
whether the ratio moves through the young or the older (both, at different
times), C whether the headline depends on using 2023 as its base (it does not).

INPUT (revision/output/, local only, never public):
  round3_20260923-1234-lane32/occ_route_prepath.csv, vcov_s78_prepath_*.csv
  round3_20260927-0823-lane39c/quarterly_counts.csv, pandemic_year.csv,
      vcov_s107_sex_gate_22_25.csv
  round3_20260923-0655-lanes28b-29bcd/occ_rest_window.csv
OUTPUT (revision/output/round2_from_existing/):
  pooled_path_vs2019.csv, levels_index.csv, levels_periods.csv,
  table1_second_column.csv, summary.txt

RUN:  python3 revision/local/l68_round2_from_existing.py
"""
from pathlib import Path

import numpy as np
import pandas as pd

OUTPUT = Path(__file__).resolve().parent.parent / "output"
L32 = OUTPUT / "round3_20260923-1234-lane32"
L39C = OUTPUT / "round3_20260927-0823-lane39c"
L29 = OUTPUT / "round3_20260923-0655-lanes28b-29bcd"
OUT = OUTPUT / "round2_from_existing"
REF, BASE = "2022Q1", "2019"
PERIODS = [("2019", "2019Q1", "2019Q4"), ("2020", "2020Q1", "2020Q4"),
           ("2021", "2021Q1", "2021Q4"), ("2022", "2022Q1", "2022Q4"),
           ("2023", "2023Q1", "2023Q4"), ("2024", "2024Q1", "2024Q4")]


def se_of(v: pd.DataFrame, w: dict) -> float:
    """Standard error of sum(w_i b_i) from a covariance indexed by term."""
    var = sum(wa * wb * float(v.loc[a, b]) for a, wa in w.items() for b, wb in w.items())
    return float(np.sqrt(var)) if var > 0 else float("nan")


def pooled_vs_base() -> pd.DataFrame:
    path = pd.read_csv(L32 / "occ_route_prepath.csv")
    rows = []
    for band in ("22-25", "26-30"):
        v = pd.read_csv(L32 / f"vcov_s78_prepath_{band.replace('-', '_')}.csv").set_index("term")
        coef = path[path.young_band == band].set_index("quarter")["coef"]
        for q in sorted(coef.index):
            if q[:4] == BASE:
                continue
            base = BASE + q[4:]
            w = {f"pq_{x}_x_high_x_young": s for x, s in ((q, 1.0), (base, -1.0)) if x != REF}
            c = float(coef[q] - coef[base])
            se = se_of(v, w)
            rows.append({"young_band": band, "quarter": q, "against": base,
                         "coef": c, "se": se, "pct": 100 * (np.exp(c) - 1),
                         "lo95": c - 1.96 * se, "hi95": c + 1.96 * se})
    return pd.DataFrame(rows)


def year_means(v: pd.DataFrame, path: pd.DataFrame, band: str) -> pd.DataFrame:
    """Mean of the four like-quarter contrasts of a calendar year (two for
    2025), with its standard error: one number per year against 2019."""
    coef = path[path.young_band == band].set_index("quarter")["coef"]
    rows = []
    for y in range(2020, 2026):
        qs = [q for q in coef.index if q[:4] == str(y)]
        w = {}
        for q in qs:
            for x, s in ((q, 1.0), (BASE + q[4:], -1.0)):
                if x != REF:
                    k = f"pq_{x}_x_high_x_young"
                    w[k] = w.get(k, 0.0) + s / len(qs)
        c = float(np.mean([coef[q] - coef[BASE + q[4:]] for q in qs]))
        rows.append({"young_band": band, "year": y, "n_quarters": len(qs),
                     "coef": c, "se": se_of(v, w)})
    return pd.DataFrame(rows)


def levels() -> tuple:
    q = pd.read_csv(L39C / "quarterly_counts.csv")
    keys = ["band", "group", "gender"]
    base = q[q.quarter.str[:4] == BASE].groupby(keys)["n_emp"].mean().rename("base")
    idx = q.merge(base, on=keys)
    idx["index_2019"] = 100 * idx["n_emp"] / idx["base"]
    # the same quarter a year earlier removes the calendar cycle in the level
    idx = idx.sort_values(keys + ["quarter"])
    idx["yoy_pct"] = 100 * (idx.groupby(keys)["n_emp"].pct_change(4))
    rows = []
    for name, lo, hi in PERIODS:
        w = q[(q.quarter >= lo) & (q.quarter <= hi)]
        g = w.groupby(keys)["n_emp"].sum().reset_index()
        g["period"] = name
        rows.append(g)
    per = pd.concat(rows).merge(base.reset_index(), on=keys)
    per["index_2019"] = 100 * per["n_emp"] / (4 * per["base"])
    return idx.drop(columns="base"), per.drop(columns="base")


def second_column() -> pd.DataFrame:
    g = pd.read_csv(L39C / "pandemic_year.csv")
    v = pd.read_csv(L39C / "vcov_s107_sex_gate_22_25.csv").set_index("term")
    # coefficients of the sex gate fit are not all in pandemic_year.csv (it
    # holds post, interim and tau); rb is needed too and is NOT exported as a
    # coefficient. So only the differences that need no rb are computed here,
    # and the rb-based column is left to MONA part H.
    rows = []
    for lab, key in (("young men", "hy"), ("women minus men", "hyf")):
        for q in ("post", "interim", "tau"):
            r = g[(g.part == "G") & (g.term == f"{key}_{q}")]
            if len(r):
                rows.append({"group": lab, "quantity": q, "coef": float(r.coef.iloc[0]),
                             "se": float(r.se.iloc[0]), "source": "lane 39c sex gate"})
    P, I, F = "post_x_high_x_young", "interim_x_high_x_young", "_x_female"
    d = {r["group"] + "/" + r["quantity"]: r["coef"] for r in rows}
    c = d["young men/tau"] + d["women minus men/tau"]
    rows.append({"group": "young women", "quantity": "tau", "coef": c,
                 "se": se_of(v, {P: 1, P + F: 1, I: -1, I + F: -1}),
                 "source": "lane 39c sex gate, covariance"})
    w = pd.read_csv(L29 / "occ_rest_window.csv")
    for band in ("22-25", "26-30"):
        r = w[(w.young_band == band) & (w.term == "post_x_high_x_young")]
        i = w[(w.young_band == band) & (w.term == "interim_x_high_x_young")]
        rows.append({"group": f"pooled {band}", "quantity": "later_vs_reference",
                     "coef": float(r.coef.iloc[0]), "se": float(r.se.iloc[0]),
                     "source": "script 83 window fit (Table A14)"})
        rows.append({"group": f"pooled {band}", "quantity": "interim_vs_reference",
                     "coef": float(i.coef.iloc[0]), "se": float(i.se.iloc[0]),
                     "source": "script 83 window fit (Table A14)"})
    return pd.DataFrame(rows)


def main() -> None:
    OUT.mkdir(exist_ok=True)
    pv = pooled_vs_base()
    pv.to_csv(OUT / "pooled_path_vs2019.csv", index=False)
    path = pd.read_csv(L32 / "occ_route_prepath.csv")
    ym = pd.concat([year_means(pd.read_csv(L32 / f"vcov_s78_prepath_{b.replace('-', '_')}.csv")
                               .set_index("term"), path, b) for b in ("22-25", "26-30")])
    ym.to_csv(OUT / "pooled_path_year_means_vs2019.csv", index=False)
    idx, per = levels()
    idx.to_csv(OUT / "levels_index.csv", index=False)
    per.to_csv(OUT / "levels_periods.csv", index=False)
    t1 = second_column()
    t1.to_csv(OUT / "table1_second_column.csv", index=False)

    L = ["SECOND ROUND (EL67898R1): WHAT SEPTEMBER'S EXPORTS ALREADY SHOW", "=" * 64, "",
         "A. Young-to-older ratio, top-quartile against other employers: mean of the",
         "   like-quarter contrasts against 2019, by year (log points, SE):"]
    for band in ("22-25", "26-30"):
        L.append(f"   {band}: " + "; ".join(
            f"{int(r.year)} {r.coef:+.3f} ({r.se:.3f})" for r in ym[ym.young_band == band].itertuples()))
    L += ["", "B. Head counts on the headline panel's employers, index 2019 = 100",
          "   (annual person-months; 2025 is a half year and is left out):",
          "   year    young top  young rest   older top  older rest"]
    a = per[per.gender == "all"].set_index(["period", "band", "group"])["index_2019"]
    for name, _, _ in PERIODS:
        L.append(f"   {name}    {a[(name, '22-25', 'top')]:9.1f}  {a[(name, '22-25', 'rest')]:10.1f}  "
                 f"{a[(name, '31-69', 'top')]:10.1f}  {a[(name, '31-69', 'rest')]:10.1f}")
    for sex in ("women", "men"):
        s = per[per.gender == sex].set_index(["period", "band", "group"])["index_2019"]
        L.append(f"   young {sex}, top | rest: " + "; ".join(
            f"{n} {s[(n, '22-25', 'top')]:.1f} | {s[(n, '22-25', 'rest')]:.1f}" for n, _, _ in PERIODS))
    L += ["", "C. Table 1, what exists for the second column (table1_second_column.csv):"]
    for r in t1.itertuples():
        L.append(f"   {r.group:<16} {r.quantity:<22} {r.coef:+.4f} ({r.se:.4f})   [{r.source}]")
    L += ["", "   Women, men and the differential AGAINST THE MONTHS BEFORE THE RATE RISE",
          "   need the rb coefficients of the sex fit, which were not exported:",
          "   MONA script 110, part H."]
    (OUT / "summary.txt").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))


if __name__ == "__main__":
    main()
