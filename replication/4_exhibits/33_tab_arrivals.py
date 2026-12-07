"""OA table on arrivals and occupations inside the headline employers (lane 44, script 113).

Reads the filed MONA exports in revision/output/round4_20261205-lane44/ (gitignored; aggregates
that passed SCB output control) and writes canaries-sweden-paper/tables/tableA_arrivals.tex.

Panel A: linear probability, women x most exposed x after, for "arrived at the September employer
since March" and its two sources (from another employer, from no payroll record), and for arrivals
by education. Panel B: occupation and education of the September 2022 stock aged 22 to 25.
    python3 revision/local/l74_arrivals_table.py
"""
import sys
from pathlib import Path

import pandas as pd

PACKAGE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PACKAGE))
from config import EXPORTS, EXPORTS_R2, HONESTDID_R2, TABLES, FIGURES  # noqa: E402
SRC = EXPORTS_R2 / "round4_20261205-lane44"
TAB = TABLES


def est(r) -> str:
    """Coefficient (SE) with an explicit sign, three decimals."""
    return f"${r.coef:+.3f}$ ({r.se:.3f})".replace("+-", "-")


def main() -> None:
    d = pd.read_csv(SRC / "arrivals_did.csv").set_index(["outcome", "edu"])
    o = pd.read_csv(SRC / "occ_shares.csv").set_index(["sex", "group"])

    rowsA = [(("arrived", "all"), "Arrived since March"),
             (("from_other", "all"), "\\quad from another employer"),
             (("from_none", "all"), "\\quad from no payroll record"),
             (("arrived", "postsec"), "Arrived, post-secondary education"),
             (("arrived", "no_postsec"), "Arrived, no post-secondary education")]
    A = [f"{lab} & {est(d.loc[k])} & {d.loc[k].mean_outcome_pre:.3f} \\\\" for k, lab in rowsA]

    cols = [("women", "top"), ("women", "rest"), ("men", "top"), ("men", "rest")]
    rowsB = [("share_office4", "Four office-support occupations"),
             ("share_office", "Office support (major group 4)"),
             ("share_eng", "Software developers and electrical engineers"),
             ("share_postsec", "Post-secondary education")]
    B = [lab + " & " + " & ".join(f"{100 * o.loc[c, k]:.1f}" for c in cols) + " \\\\"
         for k, lab in rowsB]
    B.append("Persons & " + " & ".join(f"{int(o.loc[c, 'n_persons']):,}".replace(",", "{,}")
                                        for c in cols) + " \\\\")

    body = ("\\begin{tabular}{@{}lcc@{}}\n\\toprule\n"
            "\\multicolumn{3}{@{}l}{\\textit{A. Women $\\times$ most exposed $\\times$ after, linear probability}} \\\\\n"
            " & Estimate (SE) & Mean before \\\\\n\\midrule\n" + "\n".join(A) +
            "\n\\bottomrule\n\\end{tabular}\n\n\\medskip\n"
            "\\begin{tabular}{@{}lcccc@{}}\n"
            "\\multicolumn{5}{@{}l}{\\textit{B. September 2022, per cent}} \\\\\n"
            " & Women, most & Women, other & Men, most & Men, other \\\\\n"
            " & exposed & employers & exposed & employers \\\\\n\\midrule\n" + "\n".join(B) +
            "\n\\bottomrule\n\\end{tabular}\n")
    (TAB / "tableA_arrivals.tex").write_text(body)
    print("wrote", TAB / "tableA_arrivals.tex")
    a = d.loc[("arrived", "all")]
    print(f"  arrived {a.coef:+.4f} ({a.se:.4f}), {100 * a.coef / a.mean_outcome_pre:+.1f}% of the mean")


if __name__ == "__main__":
    main()
