"""OA tables for the margins, the stock accounting, pay, the office test and the graduate benchmark
(lanes 45, 45b, 46, 47, 48b/50, 51; scripts 114-117, 119). Second batch of round 4, 6 Dec 2026.

Reads the filed MONA exports under revision/output/ (gitignored; aggregates that passed SCB output
control) and writes five .tex bodies to canaries-sweden-paper/tables/:
  tableA_margins.tex    arrivals and leaving at exposed employers, by sex, both windows (114)
  tableA_account.tex    the stock accounting of the women-men growth gap, 22-25 and 26-30 (115)
  tableA_pay.tex        the 24 pay and employment contrasts, each with its 95 percent interval (116)
  tableA_office.tex     the office-channel test with its placebos (119)
  tableA_graduates.tex  Nordstrom Skans and Sokolow Romin's graduate design in our data (117, l77 logic)
No education track finer than the paper's five broad groups appears here (agreed priority).
    python3 revision/local/l80_oa_tables_round4b.py
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

PACKAGE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PACKAGE))
from config import EXPORTS, EXPORTS_R2, HONESTDID_R2, TABLES, FIGURES  # noqa: E402
OUT = EXPORTS_R2
TAB = TABLES


def num(x, d=3, sign=True) -> str:
    s = f"{x:+.{d}f}" if sign else f"{x:.{d}f}"
    return f"${s}$".replace("+-", "-")


def est(c, se, d=3) -> str:
    return f"{num(c, d)} ({se:.{d}f})"


def big(n) -> str:
    return f"{int(round(n)):,}".replace(",", "{,}")


# ---------------------------------------------------------------- margins (114)
def margins() -> list:
    a = pd.read_csv(OUT / "round4_20261206-lane45b/margins.csv")
    b = pd.read_csv(OUT / "round4_20261205-lane45/margins.csv")
    rows = [("arrived", "Arrived since March"), ("from_other", "\\quad from another employer"),
            ("from_none", "\\quad from no payroll record"), ("left", "Left by March"),
            ("none", "\\quad to no payroll record")]
    samples = [("both", "both", "top_x_post"), ("women", "women", "top_x_post"),
               ("men", "men", "top_x_post"), ("all", "w-m", "female_x_top_x_post")]

    def cell(m, y, s, term):
        r = m[(m.outcome == y) & (m.edu == "all") & (m["sample"] == s) & (m.term == term)]
        if r.empty:
            return "", np.nan
        r = r.iloc[0]
        return est(r.coef, r.se_industry), r.mean_outcome_pre

    L = []
    for title, m in (("A. September 2023 and 2024 against September 2022", a),
                     ("B. September 2023 and 2024 against September 2020 and 2021", b)):
        L.append(f"\\multicolumn{{6}}{{@{{}}l}}{{\\textit{{{title}}}}} \\\\")
        for y, lab in rows:
            cells, mean = [], np.nan
            for s, _, term in samples:
                c, mn = cell(m, y, s, term)
                cells.append(c)
                if s == "both":
                    mean = mn
            L.append(f"{lab} & " + " & ".join(cells) + f" & {mean:.3f} \\\\")
        L.append("\\addlinespace")
    body = ("\\begin{tabular}{@{}lccccc@{}}\n\\toprule\n"
            " & Both sexes & Women & Men & Women $-$ men & Mean before \\\\\n\\midrule\n"
            + "\n".join(L[:-1]) + "\n\\bottomrule\n\\end{tabular}\n")
    (TAB / "tableA_margins.tex").write_text(body)
    r = a[(a.outcome == "arrived") & (a["sample"] == "both") & (a.edu == "all")].iloc[0]
    return [f"margins: arrived, both, headline window {r.coef:+.4f} [{r.se_industry:.4f}]"]


# ---------------------------------------------------------------- stock accounting (115)
ACC_LABEL = {
    "TOTAL": "Growth gap, total",
    "from_rest": "Joined from a less exposed sample employer",
    "from_top": "Joined from another most exposed employer",
    "aged_in_incumb": "Entered the band by age while employed there",
    "aged_in_new_h1": "Entered the band by age and joined, first half-year",
    "aged_in_new_h2": "Entered the band by age and joined, second half-year",
    "promoted": "Moved up from a second job there",
    "new_h1_job": "New, from an unscored employer, first half-year",
    "new_h1_none": "New, from no payroll record, first half-year",
    "new_h2_job": "New, from an unscored employer, second half-year",
    "new_h2_none": "New, from no payroll record, second half-year",
    "aged_out": "Left the band by age",
    "to_top": "Left for another most exposed employer",
    "to_rest": "Left for a less exposed sample employer",
    "demoted": "Kept only as a second job",
    "left_h1_job": "Left for an unscored employer, first half-year",
    "left_h1_none": "Left to no payroll record, first half-year",
    "left_h2_job": "Left for an unscored employer, second half-year",
    "left_h2_none": "Left to no payroll record, second half-year",
}


def growth(f) -> dict:
    """Per sex and group: mean yearly growth of the September stock, (n_end - n_start) / n_start,
    after (Sep 2022 -> 23, 23 -> 24) minus before (Sep 2019 -> 20, 20 -> 21, 21 -> 22), in per cent.
    The four cells of the triple difference whose total is the first row of the table."""
    a = pd.read_csv(f)
    a["t"] = a.transition.str[4:8].astype(int)
    a["g"] = 100 * (a.n_end - a.n_start) / a.n_start
    out = {}
    for (sx, grp), x in a.groupby(["sex", "group"]):
        x = x.set_index("t")["g"]
        out[(sx, grp)] = x[[2022, 2023]].mean() - x[[2019, 2020, 2021]].mean()
    return out


def account() -> list:
    g1 = pd.read_csv(OUT / "round4_20261206-lane46/output_115/gap.csv").set_index("component")
    g2 = pd.read_csv(OUT / "round4_20261206-lane46/output_115_2630/gap.csv").set_index("component")
    L = []
    for k, lab in ACC_LABEL.items():
        c = [est(100 * g.loc[k, "diff"], 100 * g.loc[k, "se_diff_industry"], 2) for g in (g1, g2)]
        L.append(f"{lab} & " + " & ".join(c) + " \\\\")
        if k == "TOTAL":
            L.append("\\midrule")
            L.append("\\multicolumn{3}{@{}l}{\\textit{Joining}} \\\\")
        if k == "new_h2_none":
            L.append("\\multicolumn{3}{@{}l}{\\textit{Leaving}} \\\\")
    L.append("\\addlinespace")
    L.append("\\multicolumn{3}{@{}l}{\\textit{Growth of each stock, after minus before, percent a year}} \\\\")
    cells = {b: growth(OUT / f"round4_20261206-lane46/{d}/account.csv")
             for b, d in (("22-25", "output_115"), ("26-30", "output_115_2630"))}
    for sx in ("women", "men"):
        for grp, lab in (("top", "most exposed"), ("rest", "less exposed")):
            L.append(f"{sx.capitalize()}, {lab} employers & " + " & ".join(
                num(cells[b][(sx, grp)], 2) for b in ("22-25", "26-30")) + " \\\\")
    body = ("\\begin{tabular}{@{}lcc@{}}\n\\toprule\n & Ages 22 to 25 & Ages 26 to 30 \\\\\n\\midrule\n"
            + "\n".join(L) + "\n\\bottomrule\n\\end{tabular}\n")
    (TAB / "tableA_account.tex").write_text(body)
    c = cells["22-25"]
    print(f"  cells 22-25: W top {c[('women','top')]:+.2f} W rest {c[('women','rest')]:+.2f} "
          f"M top {c[('men','top')]:+.2f} M rest {c[('men','rest')]:+.2f}")
    t = g1.loc["TOTAL"]
    return [f"account 22-25 total diff {100 * t['diff']:+.2f} [{100 * t.se_diff_industry:.2f}]; "
            f"from_rest {100 * g1.loc['from_rest', 'diff']:+.2f}"]


# ---------------------------------------------------------------- pay (116)
VAR = {"payrel_h1": "Pay, percent of the cohort mean (zeros kept)", "emp_h1": "Any pay, pp",
       "epay_h1": "Pay level of the employer, log points", "dlog_h1": "Pay growth if paid both years, log points"}
ORDER = ["payrel_h1", "emp_h1", "epay_h1", "dlog_h1"]


def pay() -> list:
    """Primary family of 116: women minus men, after minus before, a year later (September t+1),
    persons who in September t worked at a less exposed headline employer ('rest') or at an employer
    outside the headline set ('outside'). 95% interval and p from the larger of the employer- and
    industry-clustered SEs. The table prints every contrast with its interval and marks none: the
    appendix counts those whose interval excludes zero, in each direction (ML, 29 Dec 2026). The export's
    Holm column is still read, so the printed summary keeps that count for anyone who asks."""
    d = pd.read_csv(OUT / "round4_20261206-lane47/output_116/pay_did.csv")
    p = d[d["primary"] == True].copy()                       # noqa: E712
    rej = p["holm_reject"].astype(str).str.lower().isin(["true", "1", "1.0"])
    p["cell"] = [f"{num(100 * r.value, 2)} [{num(100 * r.ci_lo, 2)}, {num(100 * r.ci_hi, 2)}]"
                 for _, r in p.iterrows()]
    c = p.set_index(["band", "var", "contrast"])["cell"]
    L = []
    for band in ("21-24", "22-25", "26-30"):
        L.append(f"\\multicolumn{{3}}{{@{{}}l}}{{\\textit{{Ages {band.replace('-', ' to ')} in September}}}} \\\\")
        for v in ORDER:
            L.append(f"{VAR[v]} & {c[(band, v, 'women-men rest')]} & {c[(band, v, 'women-men outside')]} \\\\")
        L.append("\\addlinespace")
    body = ("\\begin{tabular}{@{}lcc@{}}\n\\toprule\n"
            " & Worked at a less exposed & Worked at an employer \\\\\n"
            " & sample employer & outside the sample \\\\\n\\midrule\n"
            + "\n".join(L[:-1]) + "\n\\bottomrule\n\\end{tabular}\n")
    (TAB / "tableA_pay.tex").write_text(body)
    # The numbers the paper's footnote and the appendix quote: how many intervals exclude zero.
    women, men = p[p.ci_lo > 0], p[p.ci_hi < 0]
    by_outcome = ", ".join(f"{VAR[v].split(',')[0]} {int((women['var'] == v).sum())}" for v in ORDER)
    return [f"pay: {len(p)} contrasts; interval above zero (favour women) {len(women)}, "
            f"below zero (favour men) {len(men)}; Holm rejections {int(rej.sum())}",
            f"pay: the {len(women)} that favour women, by outcome: {by_outcome}",
            "pay: the " + str(len(men)) + " that favour men: "
            + "; ".join(f"{r.band} {VAR[r['var']].split(',')[0]} ({r.contrast.split()[-1]})" for _, r in men.iterrows())]


# ---------------------------------------------------------------- office test (119)
OFF = [("PRIMARY", "top_x_post_x_office_hi", "Office-heavy, both sexes (the test)"),
       ("PRIMARY", "top_x_post", "\\quad most exposed $\\times$ after, office-light employers"),
       ("S1", "top_x_post_x_office_hi", "Office-heavy, women"),
       ("S2", "top_x_post_x_office_hi", "Office-heavy, men"),
       ("S3", "female_x_top_x_post_x_office_hi", "Office-heavy, women minus men"),
       ("S4", "top_x_post_x_office_z", "Office share, per SD"),
       ("S5", "top_x_post_x_office_hi", "Office-heavy, against 2020 and 2021"),
       ("R1", "top_x_post_x_office_hi", "Office-heavy, employers 80\\%+ coded"),
       ("PLACEBO_A", "top_x_post_x_stem_hi", "Placebo: science, engineering and ICT-heavy"),
       ("PLACEBO_B", "top_x_post_x_office_hi", "Placebo: launch moved to September 2021")]


def office() -> list:
    m = pd.read_csv(OUT / "round4_20261206-lane51/output_119/office_channel.csv")
    L = []
    for spec, term, lab in OFF:
        r = m[(m.spec == spec) & (m.term == term)].iloc[0]
        L.append(f"{lab} & {est(r.coef, r.se_employer)} & ({r.se_industry:.3f}) & {big(r.n_person_years)} \\\\")
    body = ("\\begin{tabular}{@{}lccc@{}}\n\\toprule\n"
            " & Estimate (SE employer) & (SE industry) & Person-years \\\\\n\\midrule\n"
            + "\n".join(L) + "\n\\bottomrule\n\\end{tabular}\n")
    (TAB / "tableA_office.tex").write_text(body)
    r = m[(m.spec == "PRIMARY") & (m.term == "top_x_post_x_office_hi")].iloc[0]
    return [f"office: test {r.coef:+.4f} [{r.se_industry:.4f}]"]


# ---------------------------------------------------------------- graduates (117)
# Script 117 run through wrapper 125 on the Eloundou rating with the 2018 SOC step
# (eloundou_ssyk4_v2.dta, 425 occupations; lane 60, 21 December 2026). The rating enters
# Panels A and B (which employers and which fields count as most exposed). Panel C uses the
# paper's own most exposed employers (DAIOE) and must come out as in the run of 6 December on
# the first rating file (lane 50), which graduates() checks.
GRAD = "round4_20261221-lane58-60/output_125"
GRAD_FIRST_RATING = "round4_20261206-lane50/output_117"


def recent_share(folder: str = GRAD) -> tuple:
    """Women-men change in moves from less exposed headline employers into the most exposed ones,
    May account (115) against the part due to recent graduates (degree in t-2 or t-1), after
    (2022, 2023) minus before (2019-2021). Same arithmetic as l77."""
    a = pd.read_csv(OUT / "round4_20261206-lane47/account_may.csv")
    a["t"] = a.transition.str[4:8].astype(int)
    a = a[a.group == "top"]
    g = pd.read_csv(OUT / folder / "grad_account.csv")
    g = g[(g.end == "may") & (g.top == 1) & (g.side == "joining") & (g.status == "graduated_t1_t2")
          & (g.comp == "from_rest")]
    gg = g.groupby(["t", "sex"]).n.sum()
    res = {}
    for sx in ("women", "men"):
        A = a[a.sex == sx].set_index("t")["from_rest"]
        G = pd.Series({t: gg.get((t, sx), np.nan) for t in A.index})
        res[sx] = (A[[2022, 2023]].mean() - A[[2019, 2020, 2021]].mean(),
                   G[[2022, 2023]].mean() - G[[2019, 2020, 2021]].mean())
    acc = res["women"][0] - res["men"][0]
    grd = res["women"][1] - res["men"][1]
    return acc, grd


def graduates() -> list:
    src = OUT / GRAD
    head = (src / "117_summary.txt").read_text(encoding="utf-8", errors="replace")
    if "eloundou_ssyk4_v2.dta, 425 occupations" not in head[:400] or "Eloundou 425 codes" not in head:
        raise SystemExit("graduates: the export is not the run on the rating with the 2018 SOC "
                         "step (eloundou_ssyk4_v2.dta, 425 occupations); nothing is written")
    l = pd.read_csv(src / "grad_q4_lpm.csv")
    l = l[(l.y == 2025) & (l.m == 6)].set_index(["variant", "sample"])
    s = pd.read_csv(src / "grad_slopes.csv")
    s = s[(s.base == 2019) & (s.exposure == "elo")].set_index(["outcome", "outcome_year", "sample"])
    sm = ["all", "women", "men", "women-men"]
    L = ["\\multicolumn{5}{@{}l}{\\textit{A. Share of recent graduates at the most exposed private employers, June 2025 against January 2023, pp}} \\\\"]
    for v, lab in (("main", "Their specification"), ("thr6000", "Employment threshold 6{,}000 SEK"),
                   ("frozen2019", "Employer classes fixed in 2019"),
                   ("headline_top_of_employed", "Our most exposed employers, share of employed")):
        L.append(f"{lab} & " + " & ".join(est(100 * l.loc[(v, x), "coef_rel_jan2023"], 100 * l.loc[(v, x), "se"], 1)
                                          for x in sm) + " \\\\")
    L += ["\\addlinespace",
          "\\multicolumn{5}{@{}l}{\\textit{B. Change in graduate outcomes against the 2019 cohort, per unit of field exposure}} \\\\"]
    for o, lab in (("earn", "Earnings, percent"), ("emp4", "Employed 4+ months, pp")):
        for y in (2023, 2024, 2025):
            cells = []
            for x in sm:
                r = s.loc[(o, y, x)]
                se = r.se_field_boot if x == "women-men" and pd.notna(r.se_field_boot) else r.se
                cells.append(est(100 * r.slope, 100 * se, 1))
            L.append(f"{lab}, outcome year {y} & " + " & ".join(cells) + " \\\\")
    acc, grd = recent_share()
    if (OUT / GRAD_FIRST_RATING / "grad_account.csv").exists():
        acc0, grd0 = recent_share(GRAD_FIRST_RATING)
        if abs(acc - acc0) > 1e-9 or abs(grd - grd0) > 1e-9:
            raise SystemExit(f"graduates: Panel C is {acc:+.1f} and {grd:+.1f}, against {acc0:+.1f} and "
                             f"{grd0:+.1f} in the run on the first rating file; the rating does not "
                             "enter this panel, so the two must agree; nothing is written")
    L += ["\\addlinespace",
          "\\multicolumn{5}{@{}l}{\\textit{C. Women minus men, moves from less exposed into the most exposed employers, ages 22 to 25, persons a year}} \\\\",
          f"Change in the account & \\multicolumn{{4}}{{l}}{{{num(acc, 0)}}} \\\\",
          f"\\quad of which graduates of the two previous years & \\multicolumn{{4}}{{l}}{{{num(grd, 0)} ({100 * grd / acc:.0f} percent)}} \\\\"]
    body = ("\\begin{tabular}{@{}lcccc@{}}\n\\toprule\n"
            " & All & Women & Men & Women $-$ men \\\\\n\\midrule\n" + "\n".join(L)
            + "\n\\bottomrule\n\\end{tabular}\n")
    (TAB / "tableA_graduates.tex").write_text(body)
    m = l.loc[("main", "all")]
    return [f"graduates: share June 2025 {100 * m.coef_rel_jan2023:+.1f} ({100 * m.se:.1f}); "
            f"recent graduates {grd:+.0f} of {acc:+.0f} ({100 * grd / acc:.0f}%)"]


def main() -> None:
    for f in (margins, account, pay, office, graduates):
        for line in f():
            print("  " + line)
    print("wrote tableA_margins/account/pay/office/graduates.tex in", TAB)


if __name__ == "__main__":
    main()
