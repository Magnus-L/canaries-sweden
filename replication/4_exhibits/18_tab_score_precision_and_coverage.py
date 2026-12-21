#!/usr/bin/env python3
"""
18_tab_score_precision_and_coverage.py: Online Appendix Table A28 (Section
III.3, the precision of the firm score) and Table A36 (Section IV.4, the codes
the exposure score is built from).

tableA_occ_coverage.tex: for incumbents aged 31 to 69 on the 2019 payroll, by
age band, the share coded from the 2019 register alone, the share coded with
the carry-back to 2018-2015, and the share the DAIOE index scores; the
employers scored at floors of one, three and five person-months; and the share
of employers that change quartile, with the rank correlation of the firm
scores, when the three-digit group means are replaced by four digits where usable or
by four digits only (script 82, part A), with the step from the tightening
months at ages 22 to 25 under each rule (script 82, part B). The rows are read from the backward
(reported) arm of occ_route_coverage.csv, not from the forward arm the
appendix export labels "used".

tableA_size_reliability.tex: Panel A, the reliability of the firm score at
quantiles of the incumbent count, by employers and by incumbent employment, and
the shares below a reliability of one half; Panel B, tau (the later term minus
the interim term, its standard error from the exported covariance) and the
step from the tightening months at the reported floor, at a floor of sixty
person-months and in two firm-size groups (1 to 3 and 4 or more incumbents;
the intended terciles degenerate), with the national quartile carried in
unchanged (script 83, parts C and D). The reported floor is Table 1's sample,
and its tau must reproduce Table 1 before anything is written.

Two numbers in the coverage note are typed, not read: the 2.5 per cent of
resolved codes taken from a year before 2019, and the 7.4 per cent of the
average employer's codes taken from those years (script 82's summary).

Exports read (3_register_mona/exports/):
  2026-09-22_2232_s82-partA/  occ_route_coverage.csv,
      occ_route_appendix_coverage.csv
  2026-09-23_0655_s82-partB_s83-partsBCD/  occ_rest_reliability.csv,
      occ_rest_size.csv
Outputs: output/tables/tableA_occ_coverage.tex, tableA_size_reliability.tex

    python 4_exhibits/18_tab_score_precision_and_coverage.py
"""
import sys
from pathlib import Path

import pandas as pd

PACKAGE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PACKAGE))
from config import EXPORTS, TABLES  # noqa: E402

S82A = EXPORTS / "2026-09-22_2232_s82-partA"
S83 = EXPORTS / "2026-09-23_0655_s82-partB_s83-partsBCD"

BANDS = ["22-25", "26-30", "31-34", "35-40", "41-49", "50+"]
TERM = "post_x_high_x_young"
INTERIM = "interim_x_high_x_young"


def write(name: str, lines: list) -> None:
    TABLES.mkdir(parents=True, exist_ok=True)
    p = TABLES / name
    p.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"  wrote {p.relative_to(PACKAGE)}")


def n(v) -> str:
    return "" if v != v else f"{int(round(float(v))):,}"


def sh(v) -> str:
    return "" if v != v else f"{float(v) * 100:.1f}"


def coverage() -> None:
    """
    The coverage table, built from occ_route_coverage.csv and NOT from the
    "used" rows of occ_route_appendix_coverage.csv.

    THE TRAP, and why this function reads the other file. In the appendix
    export the year labelled "used" is the FORWARD arm, which adds 2020 and
    2021: its resolved share is 96.3 per cent against the reported score's
    94.4. Building the table from those rows would print the coverage of an
    arm the paper does not report and overstate the reported one by two
    points. The coverage block of occ_route_coverage.csv carries all three
    arms explicitly, so the table is built from there and the backward arm
    is named in the column head.
    """
    c = pd.read_csv(S82A / "occ_route_coverage.csv")
    cov = c[c.block == "coverage"].set_index(["group", "item"])
    bands = [("31-34", "31--34"), ("35-40", "35--40"), ("41-49", "41--49"),
             ("50+", "50 and over"),
             ("31-69 incumbents", "All incumbents, 31--69")]
    # The employer rows come from the floor and loss blocks of the same
    # file, so every count in the table is on the reported backward arm.
    fl = c[(c.block == "floor") & (c.item == "n_employers")] \
        .set_index("group")["n_employers"]
    ls = c[(c.block == "loss") & (c.panel == "all employers")] \
        .set_index("item" if "all" not in set(c["group"]) else "group")
    arm = pd.read_csv(S82A / "occ_route_appendix_coverage.csv")
    arm = arm[(arm.year == "used") & (arm.unit == "employers")
              & (arm.age_band == "total")].set_index("metric")

    tex = [r"\begin{table}[ht!]", r"\centering",
           r"\caption{What the exposure score is built from: the 2019 "
           r"occupation codes of the employer's own incumbents}",
           r"\label{tab:occ_coverage}", r"\scriptsize",
           r"\setlength{\tabcolsep}{5pt}",
           r"\begin{tabular}{lrrrr}", r"\toprule",
           r" & Incumbents & Coded from & Coded, with & Scored \\",
           r" & & 2019 alone (\%) & carry-back (\%) & (\%) \\",
           r"\midrule"]
    for key, label in bands:
        if (key, "coded_share_backward") not in cov.index:
            continue
        r = cov.loc[key]
        if label.startswith("All"):
            tex.append(r"\midrule")
        tex.append(f"{label} & {n(r.loc['coded_share_backward', 'n_obs'])} & "
                   f"{sh(r.loc['coded_share_2019_only', 'share'])} & "
                   f"{sh(r.loc['coded_share_backward', 'share'])} & "
                   f"{sh(r.loc['scored_share_backward', 'share'])} \\\\")
    tex += [r"\addlinespace[3pt]", r"\midrule",
            r"\multicolumn{5}{l}{\textit{Employers, and the floor}} \\",
            f"With an incumbent aged 31 to 69 & "
            f"{n(ls.loc['all', 'n_employers'])} & & & \\\\"]
    for f_, lab in ((1, "one person-month"), (3, "three person-months"),
                    (5, "five person-months")):
        star = " (reported)" if f_ == 5 else ""
        tex.append(f"\\quad scored at a floor of {lab}{star} & "
                   f"{n(fl.loc[f'floor_{f_}'])} & & & \\\\")
    # The last block. The reported score gives every incumbent the mean score
    # of their three-digit occupation group. Two alternatives score at four
    # digits: where the code has four digits (mixed43), or only then
    # (four_only). For each, the block reports how many employers land in
    # another exposure quartile, how closely the two employer scores agree,
    # and what the change does to the estimate itself: the step from the
    # tightening months at ages 22 to 25 (the later-period term of the
    # cumulative form, script 82 part B), beside the reported one.
    head = pd.read_csv(S83 / "occ_route_headline.csv")
    head = head[(head.young_band == "22-25") & (head.outcome == "stock")
                & (head.arm == "backward") & (head.floor == 5)
                & (head.term == TERM) & (head.status == "ok")].set_index("level")
    for level in ("uniform3", "mixed43", "four_only"):
        if level not in head.index or head.loc[[level]].shape[0] != 1:
            raise SystemExit(f"  occ_route_headline.csv: no single row for {level}")
    step = {k: (float(head.loc[k, "coef"]), float(head.loc[k, "se"])) for k in head.index}
    tex += [r"\addlinespace[3pt]", r"\midrule",
            r"\multicolumn{5}{l}{\textit{The reported score against a score "
            r"at four digits}} \\",
            r"\multicolumn{4}{l}{Reported: every incumbent given the mean "
            r"score of their three-digit group} & \\",
            r"\multicolumn{4}{l}{\quad step from the tightening months at "
            f"22--25 (SE)}} & ${step['uniform3'][0]:+.4f}$ ({step['uniform3'][1]:.4f}) \\\\"]
    for level, lab in (("mixed43", "Four-digit score where the code has four digits"),
                       ("four_only", "Four-digit score only")):
        moved = arm.loc[f"quartile_changed_vs_{level}"]
        rho = arm.loc[f"spearman_uniform3_{level}"]
        tex += [f"\\multicolumn{{4}}{{l}}{{{lab}}} & \\\\",
                r"\multicolumn{4}{l}{\quad employers in another quartile "
                f"than under the reported score (\\%)}} & {float(moved['share']) * 100:.1f} \\\\",
                r"\multicolumn{4}{l}{\quad rank correlation with the "
                f"reported employer score}} & {float(rho['value']):+.3f} \\\\",
                r"\multicolumn{4}{l}{\quad step from the tightening months at "
                f"22--25 (SE)}} & ${step[level][0]:+.4f}$ ({step[level][1]:.4f}) \\\\"]
    note = (r"\textit{Notes:} Incumbents are the employees aged 31 to 69 on the employer's 2019 payroll. "
            r"A code is taken from the 2019 register and otherwise from 2018 back to 2015 (the carry-back column); "
            r"2.5 percent of the codes come from those earlier years, and none from a later file. "
            r"The average employer draws 7.4 percent of its codes from them, because small employers depend more on the older files. "
            r"Scored is the share whose occupation the DAIOE index covers. "
            r"The step from the tightening months is $\beta_L-\beta_R$ in the notation of the paper, with standard errors clustered by employer.")
    tex += [r"\bottomrule", r"\end{tabular}",
            r"\begin{minipage}{0.92\textwidth}\footnotesize\vspace{4pt}",
            note, r"\end{minipage}", r"\end{table}"]
    write("tableA_occ_coverage.tex", tex)


def tau_by_size(size: pd.DataFrame, spec: str, band: str) -> tuple[float, float]:
    """tau = post minus interim on one size arm, its standard error from the
    exported covariance of the two terms; the exported standard errors must
    be the square roots of their own variances first."""
    f = size[(size.spec == spec) & (size.young_band == band)
             & (size.get("status", "ok") == "ok")].set_index("term")
    v = pd.read_csv(S83 / f"vcov_s83_size_{spec}_{band.replace('-', '_')}.csv",
                    index_col=0)
    for t in (TERM, INTERIM):
        if t not in f.index:
            raise SystemExit(f"  occ_rest_size.csv: no {t} row for {spec} {band}")
        if abs(float(v.loc[t, t]) ** 0.5 - float(f.loc[t, "se"])) > 5e-5:
            raise SystemExit(f"  {spec} {band} {t}: the exported standard error "
                             f"is not the square root of its own variance")
    c = float(f.loc[TERM, "coef"]) - float(f.loc[INTERIM, "coef"])
    var = (float(v.loc[TERM, TERM]) + float(v.loc[INTERIM, INTERIM])
           - 2.0 * float(v.loc[TERM, INTERIM]))
    return c, float(var) ** 0.5


def size_reliability() -> None:
    rel = pd.read_csv(S83 / "occ_rest_reliability.csv")
    size = pd.read_csv(S83 / "occ_rest_size.csv")
    q = rel[rel.block == "reliability_by_firm_quantile"]
    e = rel[rel.block == "reliability_by_employment_quantile"]
    thin = rel[rel.block == "thin"].iloc[0]
    v = rel[rel.block == "variance"].set_index("item")["value"]
    p = size[size.term == TERM]
    # The reported floor is Table 1's sample, so its tau must be Table 1's.
    for band, want in (("22-25", (-0.0399, 0.0102)), ("26-30", (-0.0403, 0.0067))):
        got = tau_by_size(size, "floor_5", band)
        if (round(got[0], 4), round(got[1], 4)) != want:
            raise SystemExit(f"  floor_5 {band}: tau {got[0]:+.4f} ({got[1]:.4f}) "
                             f"is not Table 1's {want}; nothing is written")

    tex = [r"\begin{table}[ht!]", r"\centering",
           r"\caption[The precision of an employer score, and what it does to the "
           r"estimates]{The precision of an employer score averaged over its "
           r"incumbents, and what it does to the estimates}",
           r"\label{tab:size_reliability}", r"\footnotesize",
           r"\begin{tabular}{lrr}", r"\toprule",
           r"\multicolumn{3}{l}{\textit{Panel A. Reliability of the employer "
           r"score}} \\",
           r" & Incumbents & Reliability \\", r"\midrule"]
    for _, r in q.iterrows():
        pc = r["item"].split("_")[0][1:]
        tex.append(f"{pc}th percentile of employers & "
                   f"{int(r.n_incumbents):,} & {float(r.value):.2f} \\\\")
    for _, r in e.iterrows():
        pc = r["item"].split("_")[0][1:]
        tex.append(f"{pc}th percentile of incumbent employment & "
                   f"{int(r.n_incumbents):,} & {float(r.value):.3f} \\\\")
    tex.append(f"\\addlinespace[2pt]\nBelow a reliability of one half & "
               f"{float(thin.share_firms) * 100:.1f}\\% of employers & "
               f"{float(thin.share_employment) * 100:.1f}\\% of employment "
               f"\\\\")
    tex += [r"\addlinespace[4pt]", r"\midrule",
            r"\multicolumn{3}{l}{\textit{Panel B. The estimates by the "
            r"number of incumbents behind the score}} \\",
            r" & Ages 22--25 & Ages 26--30 \\", r"\midrule"]
    lab = {"floor_5": "Reported floor, five incumbent person-months",
           "floor_60": "Floor of sixty person-months",
           "tercile_2": "Employers with 1 to 3 incumbents",
           "tercile_3": "Employers with 4 or more incumbents"}
    for spec in ("floor_5", "floor_60", "tercile_2", "tercile_3"):
        taus = [tau_by_size(size, spec, band) for band in ("22-25", "26-30")]
        cells = [f"${c:+.4f}$ ({se:.4f})" for c, se in taus]
        tex.append(f"{lab[spec]}, $\\tau$ & {cells[0]} & {cells[1]} \\\\")
        cells = []
        for band in ("22-25", "26-30"):
            r = p[(p.spec == spec) & (p.young_band == band)]
            cells.append(f"${float(r.coef.iloc[0]):+.4f}$ "
                         f"({float(r.se.iloc[0]):.4f})" if len(r) else "")
        tex.append(f"\\quad step from the tightening months & {cells[0]} & "
                   f"{cells[1]} \\\\")
        cells = []
        for band in ("22-25", "26-30"):
            r = p[(p.spec == spec) & (p.young_band == band)]
            cells.append(f"{int(r.n_firms.iloc[0]):,}" if len(r) else "")
        tex.append(f"\\quad employers in the panel & {cells[0]} & "
                   f"{cells[1]} \\\\")
        print(f"  {spec:10s} tau " + "  ".join(f"{c:+.4f} ({se:.4f})" for c, se in taus))
    note = r"Panel~A: reliability is the share of the variance in the employer score that is signal rather than sampling noise, $\lambda(n) = \sigma^2_B / (\sigma^2_B + \sigma^2_W / n)$ for an employer scored from $n$ incumbents, with the between-employer variance netted of its own sampling noise; it rises with the number of incumbents behind the score and is reported, not used to correct any estimate, since the measurement error is not classical. Panel~B: $\tau$ ($\beta_L-\beta_I$ in the notation of the paper) and the step from the tightening months ($\beta_L-\beta_R$) of Equation~(1) of the paper, clustered by employer, with the national exposure quartile carried into every split unchanged. The size groups split at four incumbents, because the incumbent count is too skewed for thirds."
    tex += [r"\bottomrule", r"\end{tabular}",
            r"\begin{minipage}{0.92\textwidth}\footnotesize\vspace{4pt}",
            note, r"\end{minipage}", r"\end{table}"]
    write("tableA_size_reliability.tex", tex)


def main() -> int:
    coverage()
    size_reliability()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
