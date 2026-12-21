"""Online-appendix tables for the second revision (EL67898R1), from the round-4 exports.

Writes LaTeX table bodies into the paper repo (canaries-sweden-paper/tables/), one file per
exhibit, so that every number in the new OA sections comes from this committed script and
the filed MONA exports (verification rules V12, V14). The exports themselves are gitignored
here and never committed; the paper repo is private.

    tableA_levels_quartile.tex   change in mean monthly employment between periods, by
                                 age band, sex and exposure quartile (headline employers)
    tableA_paths2019.tex         the quarterly estimates from 2019 behind Figure 2
    tableA_bounds.tex            Rambachan-Roth sensitivity, four series
    tableA_monetary.tex          the AI estimate beside the monetary-sensitivity score
    tableA_young_score.tex       the score rebuilt with young workers included
    tableA_step2023.tex          the 2023Q1 step in older employment, and what it changes

Inputs (MONA exports, filed under revision/output/):
    round4_20261216-lane57/        levels_2019entry_periods.csv (Panel C of the levels table)
    round4_20261204-2052-lane41a/  levels_periods.csv, levels_quarterly.csv, monetary.csv,
                                   monetary_sex.csv, monetary_crosstab.csv, young_*.csv
    round4_20261204-lane41b/       gate_sex.csv
    round4_20261204-lane41c/       female_path_full_vs2019.csv
    round3_20260923-1234-lane32/   occ_route_prepath.csv, vcov_s78_prepath_22_25.csv (via l71)
    round4_honestdid/              honestdid_periods.csv, honestdid_rm.csv, honestdid_sd.csv

Run:  python3 revision/local/l72_oa_tables_round4.py
Prints the numbers that the letter already quotes, as a check.
"""
import sys
from pathlib import Path
import importlib.util

import numpy as np
import pandas as pd

PACKAGE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PACKAGE))
from config import EXPORTS, EXPORTS_R2, HONESTDID_R2, TABLES, FIGURES  # noqa: E402
OUT = EXPORTS_R2
L41A = OUT / "round4_20261204-2052-lane41a"
L41B = OUT / "round4_20261204-lane41b"
L41C = OUT / "round4_20261204-lane41c"
L57 = OUT / "round4_20261216-lane57"     # head counts with and without the 2019 entrants
HD = HONESTDID_R2
TAB = TABLES

# the pooled like-quarter contrasts are computed once, in l71 (same covariance algebra)
_spec = importlib.util.spec_from_file_location("l71", Path(__file__).parent / "31_fig_round2.py")
l71 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(l71)


def f3(x: float) -> str:
    """Signed, three decimals, LaTeX minus."""
    return f"${x:+.3f}$".replace("+-", "-")


def cs(c: float, s: float) -> str:
    return f"{f3(c)} ({s:.3f})"


def pct(x: float) -> str:
    return f"${100 * x:+.1f}$"


def write(name: str, body: str) -> None:
    (TAB / name).write_text(body)
    print("wrote", TAB / name)


# ----------------------------------------------------------------------------- levels
def levels() -> pd.DataFrame:
    lp = pd.read_csv(L41A / "levels_periods.csv")
    m = lp.pivot_table(index=["band", "gender", "group"], columns="period", values="mean_monthly")
    rows = [("22-25", "all", "Ages 22--25"), ("22-25", "women", "\\quad women"),
            ("22-25", "men", "\\quad men"), ("26-30", "all", "Ages 26--30"), ("26-30", "women", "\\quad women"), ("26-30", "men", "\\quad men"),
            ("31-49", "all", "Ages 31--49"), ("50-69", "all", "Ages 50--69"),
            ("31-69", "all", "Ages 31--69")]
    groups = ["Q1", "Q2", "Q3", "Q4", "rest"]
    # Panel C compares with 2019, so it is computed on the employers that were present in
    # January 2019 (lane 57): an employer that first appears later in 2019 has a 2019 mean
    # that is too low, and its arrival would be counted as growth. Panels A and B do not
    # involve 2019 and stay on all the employers of Table 1.
    e = pd.read_csv(L57 / "levels_2019entry_periods.csv")
    if not (e["gates"] == "all gates pass").all():
        raise RuntimeError("lane 57 export: a gate did not pass, do not build from it")
    key = ["band", "gender", "group", "period"]
    # every cell of lane 57 must be found in lane 41a with the same all-employer mean
    # (lane 41a also splits the older bands by sex, which lane 57 does not)
    both = lp.merge(e, on=key, validate="1:1")
    if len(both) != len(e) or (both["mean_monthly"] - both["mean_monthly_all"]).abs().max() > 1e-6:
        raise RuntimeError("lane 57's all-employer counts are not lane 41a's: the two exports disagree")
    if e[["mean_monthly_all", "mean_monthly_jan19"]].isna().any().any():
        raise RuntimeError("lane 57 export: a suppressed cell, Panel C would have a hole")
    mj = e.pivot_table(index=["band", "gender", "group"], columns="period", values="mean_monthly_jan19")
    panels = [("later", "interim", "A. Later period against interim period", m),
              ("later", "reference", "B. Later period against the months before the rate rise", m),
              ("interim", "2019", "C. Interim period against 2019, employers present in January 2019", mj)]
    lines = []
    for a, b, title, src in panels:
        lines.append(f"\\multicolumn{{6}}{{@{{}}l}}{{\\textit{{{title}}}}} \\\\")
        for band, sex, lab in rows:
            cells = []
            for g in groups:
                try:
                    v = src.loc[(band, sex, g), a] / src.loc[(band, sex, g), b] - 1
                    cells.append(pct(v))
                except KeyError:
                    cells.append("")
            lines.append(f"{lab} & " + " & ".join(cells) + " \\\\")
        lines.append("\\addlinespace[3pt]")
    # Panel D: the head counts behind the paper's sentence on young women ("about 2,400 more
    # of them would have been employed there"). Mean monthly number of workers aged 22 to 25,
    # rounded to the nearest hundred, in the two periods that sentence compares. The head
    # counts in the paper's footnote can be read off this panel; shortfall() below does the
    # arithmetic on the unrounded numbers.
    n100 = lambda x: f"{int(round(x, -2)):,}".replace(",", "{,}")       # noqa: E731
    lines.append("\\multicolumn{6}{@{}l}{\\textit{D. Mean monthly number of workers aged 22--25}} \\\\")
    for sex, sexlab in (("women", "Women"), ("men", "Men")):
        for per, perlab in (("interim", "interim period"), ("later", "later period")):
            lines.append(f"{sexlab}, {perlab} & "
                         + " & ".join(n100(m.loc[("22-25", sex, g), per]) for g in groups) + " \\\\")
    lines.append("\\addlinespace[3pt]")
    body = (
        "\\begin{tabular}{@{}lccccc@{}}\n\\toprule\n"
        " & \\multicolumn{4}{c}{Exposure quartile of the employer} & Quartiles \\\\\n"
        "\\cmidrule(lr){2-5}\n & 1 & 2 & 3 & 4 (most exposed) & 1 to 3 \\\\\n\\midrule\n"
        + "\n".join(lines[:-1]) + "\n\\bottomrule\n\\end{tabular}\n")
    write("tableA_levels_quartile.tex", body)
    # the two numbers the table note quotes about the choice of employers
    ma = e.pivot_table(index=["band", "gender", "group"], columns="period", values="mean_monthly_all")
    cells = [(band, sex, g) for band, sex, _ in rows for g in groups]
    gap = max(abs(100 * (mj.loc[k, a] / mj.loc[k, b] - ma.loc[k, a] / ma.loc[k, b]))
              for a, b in (("later", "interim"), ("later", "reference")) for k in cells)
    k = ("31-69", "all", "Q4")
    print(f"  levels: Panels A and B differ by at most {gap:.2f} points on the January-2019 employers; "
          f"Panel C, 31-69 top: {100 * (mj.loc[k, 'interim'] / mj.loc[k, '2019'] - 1):+.1f} "
          f"(all employers {100 * (ma.loc[k, 'interim'] / ma.loc[k, '2019'] - 1):+.1f})")
    return m


# ----------------------------------------------------------------------------- paths
def paths() -> tuple:
    pooled = l71.pooled_contrasts().set_index("quarter")
    fem = pd.read_csv(L41C / "female_path_full_vs2019.csv")
    hyf = fem[fem.term == "hyf"].set_index("quarter")
    hy = fem[fem.term == "hy"].set_index("quarter")
    qs = sorted(set(pooled.index) | set(hyf.index))
    lines = []
    for q in qs:
        def g(d):
            return cs(d.loc[q, "coef"], d.loc[q, "se"]) if q in d.index else ""
        lines.append(f"{q} & {g(pooled)} & {g(hy)} & {g(hyf)} \\\\")
        if q.endswith("Q4"):
            lines.append("\\addlinespace[2pt]")
    body = ("\\begin{tabular}{@{}lccc@{}}\n\\toprule\n"
            " & Ages 22--25 & Young men & Women minus men \\\\\n"
            " & (pooled panel) & (sex panel) & (sex panel) \\\\\n\\midrule\n"
            + "\n".join(lines) + "\n\\bottomrule\n\\end{tabular}\n")
    write("tableA_paths2019.tex", body)
    return pooled, hyf, hy


# ----------------------------------------------------------------------------- bounds
def bounds() -> pd.DataFrame:
    per = pd.read_csv(HD / "honestdid_periods.csv")
    rm = pd.read_csv(HD / "honestdid_rm.csv").drop_duplicates(["series", "Mbar"])
    sd = pd.read_csv(HD / "honestdid_sd.csv")
    names = [("pooled 22-25", "Ages 22--25"), ("women minus men", "Women minus men"),
             ("young women", "Young women"), ("young men", "Young men")]
    lines = []
    for ser, lab in names:
        t = per[(per.series == ser) & (per.period == "post3")].iloc[0]
        r = rm[rm.series == ser].set_index("Mbar")
        bd = r.breakdown_mbar.iloc[0]

        def iv(lb, ub):
            return f"[{lb:+.3f}, {ub:+.3f}]".replace("+-", "-")
        s0 = sd[(sd.series == ser) & (np.isclose(sd.M, 0))].iloc[0]
        bd_txt = f"{bd:.2f}" if bd > 0 else "0 (at $\\bar M=0$)"
        lines.append(f"{lab} & {cs(t.coef, t.se)} & {iv(r.loc[0.0, 'lb'], r.loc[0.0, 'ub'])} & "
                     f"{bd_txt} & {iv(r.loc[0.5, 'lb'], r.loc[0.5, 'ub'])} & "
                     f"{iv(s0.lb, s0.ub)} \\\\")
    body = ("\\begin{tabular}{@{}lccccc@{}}\n\\toprule\n"
            " & Estimate & 95\\% interval & Zero included & Relative magnitudes & Linear extrapolation \\\\\n"
            " & & & from $\\bar M$ & $\\bar M = 0.5$ & of the pre-period ($M=0$) \\\\\n\\midrule\n"
            + "\n".join(lines) + "\n\\bottomrule\n\\end{tabular}\n")
    write("tableA_bounds.tex", body)
    return rm


# ----------------------------------------------------------------------------- monetary
def monetary() -> None:
    mo = pd.read_csv(L41A / "monetary.csv")
    ms = pd.read_csv(L41A / "monetary_sex.csv")
    ct = pd.read_csv(L41A / "monetary_crosstab.csv")

    def g(band, meas, ind, qty, d=mo):
        r = d[(d.young_band == band) & (d.monetary_measure == meas) & (d.indicator == ind) & (d.quantity == qty)]
        return r.iloc[0] if len(r) else None

    def cell(r):
        return cs(r.coef, r.se) if r is not None else ""
    spec = [("22-25", "none", "AI exposure alone (Table~1)", False),
            ("22-25", "mz", "With the monetary score, period terms", True),
            ("22-25", "mz_monthly", "With the monetary score, one term per month", True),
            ("22-25", "mhigh", "With the top monetary quartile", True),
            ("22-25", "industry_fe", "Industry $\\times$ age $\\times$ month, AI alone", False),
            ("22-25", "industry_fe_mz", "Industry $\\times$ age $\\times$ month, with the monetary score", True),
            ("26-30", "mz", "Ages 26--30, with the monetary score", True)]
    lines = []
    for band, meas, lab, has_m in spec:
        a = g(band, meas, "AI exposure", "tau")
        b = g(band, meas, "AI exposure", "later_vs_reference")
        c = g(band, meas, "monetary sensitivity", "later_vs_reference") if has_m else None
        lines.append(f"{lab} & {cell(a)} & {cell(b)} & {cell(c)} \\\\")
    wm = ms[(ms.indicator == "AI exposure") & (ms.group == "women minus men")].set_index("quantity")
    lines.insert(6, f"Women minus men, with the monetary score & {cs(wm.loc['tau','coef'], wm.loc['tau','se'])} & "
                    f"{cs(wm.loc['later_vs_reference','coef'], wm.loc['later_vs_reference','se'])} & \\\\")
    top_ai = ct[ct.ai_exposure == "top"]
    share_top_top = top_ai[top_ai.monetary_sensitivity == "top"].n_employers.sum() / top_ai.n_employers.sum()
    body = ("\\begin{tabular}{@{}lccc@{}}\n\\toprule\n"
            " & \\multicolumn{2}{c}{AI exposure, top quartile} & Monetary score \\\\\n"
            "\\cmidrule(lr){2-3}\\cmidrule(lr){4-4}\n"
            " & Later against & Later against & Later against \\\\\n"
            " & interim & pre-rate-rise & pre-rate-rise \\\\\n\\midrule\n"
            + "\n".join(lines) + "\n\\bottomrule\n\\end{tabular}\n")
    write("tableA_monetary.tex", body)
    print(f"  top AI quartile also top monetary: {100 * share_top_top:.1f}% of employers")


# ----------------------------------------------------------------------------- young score
def young_score() -> None:
    cov = pd.read_csv(L41A / "young_coverage.csv").set_index("age_group")
    tr = pd.read_csv(L41A / "young_transition.csv")
    ye = pd.read_csv(L41A / "young_exposure.csv")
    same = tr[tr.fq_pub == tr.fq_all].n_employers.sum() / tr.n_employers.sum()
    top = tr[tr.fq_pub == 4]
    top_stay = top[top.fq_all == 4].n_employers.sum() / top.n_employers.sum()
    lines = ["\\multicolumn{3}{@{}l}{\\textit{A. Workers employed in 2019 with a usable occupation code (percent)}} \\\\"]
    for a in cov.index:
        lines.append(f"Ages {a.replace('-', '--').replace('50+', '50 and over')} & \\multicolumn{{2}}{{c}}{{{100 * cov.loc[a, 'share_scored']:.1f}}} \\\\")
    lines += ["\\addlinespace[3pt]",
              "\\multicolumn{3}{@{}l}{\\textit{B. Employers in the same quartile on both scores (percent)}} \\\\",
              f"All employers & \\multicolumn{{2}}{{c}}{{{100 * same:.1f}}} \\\\",
              f"Published top quartile, still top & \\multicolumn{{2}}{{c}}{{{100 * top_stay:.1f}}} \\\\",
              "\\addlinespace[3pt]",
              "\\multicolumn{3}{@{}l}{\\textit{C. Estimates}} \\\\",
              " & Later against interim & Later against pre-rate-rise \\\\"]
    for band, score, lab in (("22-25", "published (incumbents 31-69)", "Ages 22--25, published score"),
                             ("22-25", "all 2019 workers 22-69", "Ages 22--25, score including the young"),
                             ("26-30", "all 2019 workers 22-69", "Ages 26--30, score including the young")):
        d = ye[(ye.young_band == band) & (ye.score == score)].set_index("quantity")
        lines.append(f"{lab} & {cs(d.loc['tau','coef'], d.loc['tau','se'])} & "
                     f"{cs(d.loc['later_vs_reference','coef'], d.loc['later_vs_reference','se'])} \\\\")
    body = ("\\begin{tabular}{@{}lcc@{}}\n\\toprule\n" + "\n".join(lines)
            + "\n\\bottomrule\n\\end{tabular}\n")
    write("tableA_young_score.tex", body)
    print(f"  same quartile {100 * same:.1f}%, top stays top {100 * top_stay:.1f}%")


# ----------------------------------------------------------------------------- 2023Q1 step
def step2023(m: pd.DataFrame) -> None:
    q = pd.read_csv(L41A / "levels_quarterly.csv")
    q = q[(q.gender == "all") & q.group.isin(["top", "rest"])].set_index(["band", "group", "quarter"]).n_emp
    quarters = ["2022Q2", "2022Q3", "2022Q4", "2023Q1", "2023Q2", "2023Q3", "2023Q4", "2024Q1"]
    lines = []
    for band in ("31-49", "50-69"):
        for grp, lab in (("top", "most exposed"), ("rest", "others")):
            cells = []
            for qq in quarters:
                prev = f"{int(qq[:4]) - 1}{qq[4:]}"
                cells.append(f"${100 * (q[(band, grp, qq)] / q[(band, grp, prev)] - 1):.1f}$")
            lines.append(f"Ages {band.replace('-', '--')}, {lab} & " + " & ".join(cells) + " \\\\")
    # what the step changes: top minus rest change in the young-to-older ratio of period means
    gaps = []
    for older in ("31-69", "31-49"):
        for a, b in (("later", "interim"), ("later", "reference")):
            r = {}
            for g in ("top", "rest"):
                y = m.loc[("22-25", "all", g)]
                o = m.loc[(older, "all", g)]
                r[g] = (y[a] / o[a]) / (y[b] / o[b]) - 1
            gaps.append((older, a, b, 100 * (r["top"] - r["rest"])))
    body = ("\\begin{tabular}{@{}l" + "c" * len(quarters) + "@{}}\n\\toprule\n"
            " & " + " & ".join(quarters) + " \\\\\n\\midrule\n"
            "\\multicolumn{" + str(len(quarters) + 1) + "}{@{}l}{\\textit{A. Growth on the same quarter a year earlier, percent}} \\\\\n"
            + "\n".join(lines) + "\n\\addlinespace[3pt]\n"
            "\\multicolumn{" + str(len(quarters) + 1) + "}{@{}l}{\\textit{B. Change in the ratio of workers aged 22--25 to older workers, most exposed minus others, percentage points}} \\\\\n"
            + "\n".join(f"Older group {o.replace('-', '--')}, {a} against {'pre-rate-rise' if b == 'reference' else b} & "
                        f"\\multicolumn{{{len(quarters)}}}{{l}}{{${v:+.1f}$}} \\\\".replace("+-", "-")
                        for o, a, b, v in gaps)
            + "\n\\bottomrule\n\\end{tabular}\n")
    write("tableA_step2023.tex", body)
    for o, a, b, v in gaps:
        print(f"  ratio gap {o} {a}/{b}: {v:+.1f} pp")


# ----------------------------------------------------------------------------- Table 1, two columns
def table1() -> None:
    """Table 1 of the skeleton paper: the two comparisons Reviewer 1 names, every row.
    22-25 pooled: lane 41a gate (reproduces Table 1 exactly); sexes: lane 41b sex gate;
    26-30: later-vs-reference from the round-3 window fit (script 83, export filed in
    replication/), tau from tableA_window.tex, which l44 builds from the same fit."""
    gp = pd.read_csv(L41A / "gate_pooled.csv").set_index("quantity")
    gs = pd.read_csv(L41B / "gate_sex.csv")
    w = pd.read_csv(EXPORTS / ""
                    "2026-09-23_0655_s82-partB_s83-partsBCD/occ_rest_window.csv")
    w = w[(w.young_band == "26-30") & (w.term == "post_x_high_x_young")].iloc[0]
    import re
    win = (TAB / "tableA_window.tex").read_text()
    m = re.search(r"Later minus interim.*?\$[-+]0\.\d+\^\{\*\}\$ \((0\.\d+)\) & \$([-+]0\.\d+)\^\{\*\}\$ \((0\.\d+)\)", win)
    tau26, se26 = float(m.group(2)), float(m.group(3))

    def sx(g, q):
        r = gs[(gs.group == g) & (gs.quantity == q)].iloc[0]
        return r.coef, r.se
    rows = [("Ages 22--25", (gp.loc["tau", "coef"], gp.loc["tau", "se"]),
             (gp.loc["later_vs_reference", "coef"], gp.loc["later_vs_reference", "se"])),
            ("Young women, 22--25", sx("young women", "tau"), sx("young women", "later_vs_reference")),
            ("Young men, 22--25", sx("young men", "tau"), sx("young men", "later_vs_reference")),
            ("Young women minus young men", sx("women minus men", "tau"), sx("women minus men", "later_vs_reference")),
            ("Ages 26--30", (tau26, se26), (w.coef, w.se))]
    lines = []
    for i, (lab, a, b) in enumerate(rows):
        if i == 4:
            lines.append("\\addlinespace[3pt]")
        lines.append(f"{lab} & {f3(a[0])} & ({a[1]:.3f}) & {f3(b[0])} & ({b[1]:.3f}) \\\\")
    body = ("\\begin{tabular}{@{}lcccc@{}}\n\\toprule\n"
            " & \\multicolumn{2}{c}{(1) Later against interim} & \\multicolumn{2}{c}{(2) Later against pre-rate-rise} \\\\\n"
            "\\cmidrule(lr){2-3}\\cmidrule(lr){4-5}\n"
            " & Estimate & SE & Estimate & SE \\\\\n\\midrule\n"
            + "\n".join(lines) + "\n\\bottomrule\n\\end{tabular}\n")
    write("table1_twocol.tex", body)


def sex2630() -> None:
    """Lane 52 (110 part H at 26-30, 7 Dec 2026): Equation (1) with the sexes at ages 26 to 30,
    on Table 1's 26-30 employers; women, men and their difference, both comparisons."""
    gs = pd.read_csv(OUT / "round4_20261207-lane52/output_110s2630/gate_sex.csv")

    def sx(g, q):
        r = gs[(gs.group == g) & (gs.quantity == q)].iloc[0]
        return r.coef, r.se
    lines = []
    for lab, g in (("Young women, 26--30", "young women"), ("Young men, 26--30", "young men"),
                   ("Young women minus young men", "women minus men")):
        # column (1) is the later period against the months before the rate rise and column (2)
        # the later against the interim period, numbered as in Table 1 of the paper
        a, b = sx(g, "later_vs_reference"), sx(g, "tau")
        lines.append(f"{lab} & {f3(a[0])} & ({a[1]:.3f}) & {f3(b[0])} & ({b[1]:.3f}) \\\\")
    n = int(gs.n_firms.iloc[0])
    body = ("\\begin{tabular}{@{}lcccc@{}}\n\\toprule\n"
            " & \\multicolumn{2}{c}{(1) Later against pre-rate-rise} & \\multicolumn{2}{c}{(2) Later against interim} \\\\\n"
            "\\cmidrule(lr){2-3}\\cmidrule(lr){4-5}\n"
            " & Estimate & SE & Estimate & SE \\\\\n\\midrule\n"
            + "\n".join(lines) + "\n\\bottomrule\n\\end{tabular}\n")
    write("tableA_sex2630.tex", body)
    print(f"  sex 26-30: differential tau {sx('women minus men', 'tau')[0]:+.4f}, {n:,} employers")


def shortfall() -> None:
    """Head counts behind the young-women result (ML, 7 Dec 2026): mean monthly employment of
    women (men) aged 22-25 at the most exposed employers in the later period, against the number
    had they moved from the interim period as women (men) at other employers did. Written as LaTeX
    macros (rounded to the nearest 100) so the paper quotes them from code."""
    lp = pd.read_csv(L41A / "levels_periods.csv")
    m = lp[(lp.band == "22-25") & lp.group.isin(["top", "rest"])].pivot_table(
        index=["gender", "group"], columns="period", values="mean_monthly")
    out = {}
    for g in ("women", "men"):
        t, r = m.loc[(g, "top")], m.loc[(g, "rest")]
        cf = t["interim"] * r["later"] / r["interim"]
        out[g] = (t["later"], cf - t["later"])
    allw = m.loc[("women", "top"), "later"] + m.loc[("women", "rest"), "later"]
    r100 = lambda x: f"{int(round(x, -2)):,}".replace(",", "{,}")       # noqa: E731
    body = ("% written by revision/local/l72_oa_tables_round4.py (shortfall); lane 41a levels_periods.csv\n"
            f"\\newcommand{{\\nYoungWomenTop}}{{{r100(out['women'][0])}}}\n"
            f"\\newcommand{{\\nYoungWomenAll}}{{{r100(allw)}}}\n"
            f"\\newcommand{{\\shortfallWomen}}{{{r100(out['women'][1])}}}\n"
            f"\\newcommand{{\\shortfallMen}}{{{r100(out['men'][1])}}}\n")
    write("numbers_shortfall.tex", body)
    print(f"  shortfall: women {out['women'][1]:,.0f} of {out['women'][0]:,.0f} at top "
          f"({100 * out['women'][1] / allw:.1f}% of {allw:,.0f}); men {out['men'][1]:,.0f}")


# ----------------------------------------------------------------------------- destinations (lane 43)
def destinations() -> None:
    """Script 112's exports: the triple differences, and the share leaving the September
    employer by March, by year, sex and exposure group."""
    L43 = OUT / "round4_20261205-lane43"
    dd = pd.read_csv(L43 / "destinations_did.csv").set_index("outcome")
    sh = pd.read_csv(L43 / "destinations_shares.csv")
    lab = [("left", "Left the September employer"),
           ("other_top", "\\quad to another most exposed employer"),
           ("other_rest", "\\quad to another scored employer"),
           ("other_unsc", "\\quad to an employer without a score"),
           ("none", "\\quad to no payroll record"),
           ("study_any", "Drew student aid (base year 2022 only)"),
           ("none_study", "No payroll record and student aid (base year 2022 only)")]
    lines = ["\\multicolumn{3}{@{}l}{\\textit{A. Women $\\times$ most exposed $\\times$ after, linear probability}} \\\\",
             " & Estimate (SE) & Mean before \\\\"]
    for k, l in lab:
        r = dd.loc[k]
        lines.append(f"{l} & {cs(r.coef, r.se)} & {r.mean_outcome_pre:.3f} \\\\")
    lines += ["\\addlinespace[3pt]",
              "\\multicolumn{3}{@{}l}{\\textit{B. Share leaving the September employer by March}} \\\\"]
    sh["left"] = 1 - sh.share_same
    piv = sh.pivot_table(index="base_year", columns=["sex", "group"], values="left")
    cols = [("women", "top"), ("women", "rest"), ("men", "top"), ("men", "rest")]
    # the Panel B heading opens the second tabular (it was built into the first and then dropped)
    body_b = ["\\begin{tabular}{@{}lcccc@{}}",
              "\\multicolumn{5}{@{}l}{\\textit{B. Share leaving the September employer by March}} \\\\",
              " & Women, most & Women, other & Men, most & Men, other \\\\",
              " & exposed & employers & exposed & employers \\\\", "\\midrule"]
    for y in piv.index:
        body_b.append(f"{y}--{str(y + 1)[2:]} & " + " & ".join(f"{piv.loc[y, c]:.3f}" for c in cols) + " \\\\")
    body = ("\\begin{tabular}{@{}lcc@{}}\n\\toprule\n" + "\n".join(lines[:-2])
            + "\n\\bottomrule\n\\end{tabular}\n\n\\medskip\n"
            + "\n".join(body_b) + "\n\\bottomrule\n\\end{tabular}\n")
    write("tableA_destinations.tex", body)
    print("  left:", round(dd.loc["left", "coef"], 4), round(dd.loc["left", "se"], 4))


if __name__ == "__main__":
    m = levels()
    print("  top 22-25 later/interim:", round(100 * (m.loc[('22-25', 'all', 'Q4'), 'later'] / m.loc[('22-25', 'all', 'Q4'), 'interim'] - 1), 1))
    pooled, hyf, hy = paths()
    print("  pooled yearly means:", pooled.assign(y=pooled.index.str[:4]).groupby("y").coef.mean().round(3).to_dict())
    print("  women minus men 2025Q1:", round(hyf.loc["2025Q1", "coef"], 3))
    bounds()
    monetary()
    young_score()
    step2023(m)
    table1()
    sex2630()
    shortfall()
    destinations()
