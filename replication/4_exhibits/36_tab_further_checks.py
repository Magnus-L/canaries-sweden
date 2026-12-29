"""One table for the five further checks of the specification (21 Dec 2026).

The paper says that the estimate at ages 22 to 25, the later period against
the interim period (beta_L - beta_I, the tau of the appendix tables), stays
statistically significant in each of five further checks. The checks are
reported in four different tables of the online appendix, and one of them,
teleworkability, in its text only. This script puts the six estimates side
by side: the design of Table 1 of the paper and the five checks.

No estimate is new. Each row is read from where the package already has it:

  row                          read from
  ---------------------------  ------------------------------------------------
  Design of Table 1            export s106, wfh_headline.csv (part G, the gate)
  Industry x age x month       output/tables/tableA_industry_credit.tex (09)
  Employer leverage            export s97, headline_checks.csv (part K)
  Older reference, 31 to 49    export s95, pension_reference.csv (part R)
  Teleworkability              export s106, wfh_headline.csv (part J, joint)
  Clustering by industry       output/tables/tableA_cluster_industry.tex (10)

The two rows read from tables are derived there from exported covariance
matrices; reading the printed row keeps the summary identical to its source.
Run 09 and 10 first (run_all.py does: it runs the builders in number order).

The script stops without writing if a source row is missing, if the gate of
export s106 is not the estimate the clustering table prints, or if a check is
not significant at five percent (the paper's sentence would then be false).

Writes output/tables/tableA_further_checks.tex.
    python3 4_exhibits/36_tab_further_checks.py
"""
import re
import sys
from pathlib import Path

import pandas as pd

PACKAGE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PACKAGE))
from config import EXPORTS, TABLES  # noqa: E402

S95 = EXPORTS / "2026-09-25_1832_s95-s96-s98" / "pension_reference.csv"
S97 = EXPORTS / "2026-09-25_2250_s97" / "headline_checks.csv"
S106 = EXPORTS / "2026-09-26_2324_s106" / "wfh_headline.csv"
T_INDUSTRY = TABLES / "tableA_industry_credit.tex"
T_CLUSTER = TABLES / "tableA_cluster_industry.tex"

BAND = "22-25"
NUM = r"\$([-+][0-9.]+)(?:\^\{\*\})?\$"   # a signed number in math mode, with or without a star
SE = r"\(([0-9.]+)\)"                       # a standard error in parentheses


def stop(msg: str) -> None:
    raise SystemExit(f"  {msg}; nothing is written")


def export_row(path: Path, **cond) -> tuple[float, float, int]:
    """Coefficient, standard error and number of employers of the one row
    of an export that meets every condition."""
    if not path.exists():
        stop(f"missing input: {path}")
    d = pd.read_csv(path)
    d = d[d.status.isin(["ok", "derived"])]
    for k, v in cond.items():
        d = d[d[k] == v]
    if len(d) != 1:
        stop(f"{path.name}: expected one row for {cond}, found {len(d)}")
    r = d.iloc[0]
    return float(r.coef), float(r.se), int(r.n_firms)


def table_row(path: Path, starts_with: str, pattern: str) -> tuple:
    """The numbers of the first row of a generated table that starts with
    `starts_with`, picked out by `pattern`."""
    if not path.exists():
        stop(f"missing input: {path} (run its builder first)")
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.startswith(starts_with):
            m = re.search(pattern, line)
            if not m:
                stop(f"{path.name}: the row '{starts_with}' has no estimate")
            return m.groups()
    stop(f"{path.name}: no row starts with '{starts_with}'")


def cell(c: float, se: float) -> str:
    return f"${c:+.4f}$ ({se:.4f})"


def thousands(n: int) -> str:
    return f"{n:,}".replace(",", "{,}")


def main() -> None:
    # The design of Table 1 of the paper, as the teleworkability run re-estimated it.
    b, b_se, n_all = export_row(S106, part="G", spec="gate", young_band=BAND, term="hy_tau")

    # 1. Industry x age x month effects: a shock to young workers that is specific
    #    to an industry is absorbed, so only employers within an industry are compared.
    i0, i0_se = map(float, table_row(T_INDUSTRY, r"$\beta_L-\beta_I$, baseline on the same employers",
                                     NUM + " " + SE))
    i1, i1_se = map(float, table_row(T_INDUSTRY, r"$\beta_L-\beta_I$ with industry $\times$ age $\times$ month",
                                     NUM + " " + SE))
    n_ind = int(table_row(T_INDUSTRY, "Employers", r"& ([0-9{},]+) &")[0].replace("{,}", ""))

    # 2. Employer leverage: if tighter credit drove the decline, it would be larger
    #    at the more leveraged half of employers.
    l0, l0_se, n_lev = export_row(S97, part="K", spec="base_balance_sheet", young_band=BAND, term="hy_tau")
    l1, l1_se, n_lev1 = export_row(S97, part="K", spec="leverage", young_band=BAND, term="hy_tau")
    lx, lx_se, _ = export_row(S97, part="K", spec="leverage", young_band=BAND, term="hy_x_lev_tau")

    # 3. Older reference group restricted to ages 31 to 49, below every pension age.
    p0, p0_se, n_ref = export_row(S95, part="R", spec="ref_31-69", sample="E49", young_band=BAND, term="tau")
    p1, p1_se, n_ref1 = export_row(S95, part="R", spec="ref_31-49", sample="E49", young_band=BAND, term="tau")

    # 4. The employer's teleworkability entered beside exposure, with the same period terms.
    w1, w1_se, n_wfh = export_row(S106, part="J", spec="joint", young_band=BAND, term="hy_tau")

    # 5. Standard errors clustered by three-digit industry: the estimate is the
    #    same, only its standard error changes.
    c, c_emp, c_ind = map(float, table_row(T_CLUSTER, r"Later minus interim, $\beta_L-\beta_I$",
                                           NUM + r" & " + SE + r"(?:\$\^\{\*\}\$)? & " + SE))
    clusters = table_row(T_CLUSTER, r"\multicolumn{4}{l}{\textit{Panel A.", r"(\d+) industry clusters")[0]

    # -- checks before anything is written ------------------------------------
    if (round(b, 4), round(b_se, 4)) != (c, c_emp):
        stop(f"the gate of export s106 ({b:+.4f}, {b_se:.4f}) is not the estimate of "
             f"{T_CLUSTER.name} ({c:+.4f}, {c_emp:.4f})")
    if n_lev != n_lev1 or n_ref != n_ref1 or n_wfh != n_all:
        stop("a check and its same-sample estimate are not on the same employers")
    checks = {"industry x age x month": (i1, i1_se), "less leveraged half": (l1, l1_se),
              "reference 31-49": (p1, p1_se), "teleworkability": (w1, w1_se),
              "industry clustering": (c, c_ind)}
    for name, (coef, se) in checks.items():
        if not (coef < 0 and abs(coef / se) > 1.96):
            stop(f"{name}: {coef:+.4f} ({se:.4f}) is not negative and significant at five percent")

    rows = [
        ("Design of Table~1 of the paper", "", cell(b, b_se), n_all, ""),
        (r"Industry $\times$ age $\times$ month effects", cell(i0, i0_se), cell(i1, i1_se), n_ind,
         r"\ref{tab:industry_credit}"),
        ("Less leveraged half of employers", cell(l0, l0_se), cell(l1, l1_se), n_lev,
         r"\ref{tab:final_checks}, Panel~D"),
        ("Older reference group aged 31 to 49", cell(p0, p0_se), cell(p1, p1_se), n_ref,
         r"\ref{tab:final_checks}, Panel~A"),
        ("Employer teleworkability added", cell(b, b_se), cell(w1, w1_se), n_wfh, ""),
        ("Standard error clustered by industry", cell(c, c_emp), cell(c, c_ind), n_all,
         r"\ref{tab:cluster_industry}"),
    ]
    tex = [r"\begin{table}[ht!]", r"\centering",
           r"\caption{The five further checks of the specification: $\beta_L-\beta_I$ at ages 22 to 25}",
           r"\label{tab:further_checks}", r"\footnotesize",
           r"\begin{tabular}{lcccc}", r"\toprule",
           r" & Without the change & With the change & Employers & Detail in Table \\", r"\midrule"]
    for k, (label, before, after, n, where) in enumerate(rows):
        tex.append(f"{label} & {before} & {after} & {thousands(n)} & {where} \\\\")
        if k == 0:
            tex.append(r"\addlinespace[3pt]")
    tex += [r"\bottomrule", r"\end{tabular}",
            r"\begin{minipage}{0.92\textwidth}\footnotesize\vspace{4pt}",
            r"\textit{Notes:} The later period against the interim period ($\beta_L-\beta_I$). "
            r"``Without the change'' is the design of Table~1 of the paper on the employers of the row. "
            r"Standard errors in parentheses, clustered by employer except where the last row says otherwise "
            f"({clusters} industry clusters). At the more leveraged half of employers the estimate differs from that "
            f"at the less leveraged half by ${lx:+.4f}$ ({lx_se:.4f}).",
            r"\end{minipage}", r"\end{table}"]
    out = TABLES / "tableA_further_checks.tex"
    out.write_text("\n".join(tex) + "\n", encoding="utf-8")
    print(f"  wrote {out}")
    for label, before, after, n, _ in rows:
        print(f"  {label[:44]:44} {before:22} {after:22} {n:>8,}")


if __name__ == "__main__":
    main()
