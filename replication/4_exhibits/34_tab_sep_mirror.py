"""Is the R1 'relative separations of the young rise' a mirror of older workers staying? (5 Dec 2026)

The first revision reported separations of workers aged 22-25 rising relative to older colleagues at
the most exposed employers (OA Table A, headline components, Panel D). That is a ratio of counts, not a
leaving rate. This script splits the raw totals behind it into the young part and the older part, and
into counts and rates (separations per worker), from the existing MONA export s109 (aggregates by
employer exposure quartile, age band, pre = Jan 2022-Dec 2023, post = Jan 2024-Jun 2025). No controls:
a decomposition of raw totals, not an estimate.

Writes canaries-sweden-paper/tables/tableA_sep_mirror.tex.
    python3 revision/local/l75_separations_mirror.py
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

PACKAGE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PACKAGE))
from config import EXPORTS, EXPORTS_R2, HONESTDID_R2, TABLES, FIGURES  # noqa: E402
TAB = TABLES
SRC = EXPORTS / "2026-09-29_1317_s109/occ_route_plain_flows.csv"
OLDER = ["31-34", "35-40", "41-49", "50+"]


def main() -> None:
    d = pd.read_csv(SRC)
    d["grp"] = np.where(d.fq == 4, "top", "rest")
    d["band"] = np.where(d.age_group == "22-25", "young", np.where(d.age_group.isin(OLDER), "older", None))
    d = d.dropna(subset=["band"])
    w = d.pivot_table(index=["grp", "band", "period"], columns="outcome", values="total", aggfunc="sum")
    w["sep_rate"] = w.n_sep / w.n_emp
    lg = np.log(w[["n_sep", "n_emp", "sep_rate"]]).unstack("period")
    ch = lg.xs("post", axis=1, level=1) - lg.xs("pre", axis=1, level=1)   # log change pre -> post

    print("Log change pre -> post (x100):")
    print((100 * ch).round(1).to_string())
    print("\nMonthly separation rate (per cent), pre -> post:")
    print((100 * w.sep_rate.unstack("period")[["pre", "post"]]).round(2).to_string())

    def dd(col):  # (young - older) at top minus the same at the rest
        return 100 * ((ch.loc[("top", "young"), col] - ch.loc[("top", "older"), col])
                      - (ch.loc[("rest", "young"), col] - ch.loc[("rest", "older"), col]))

    def part(col, band):  # one band's top-minus-rest change
        return 100 * (ch.loc[("top", band), col] - ch.loc[("rest", band), col])

    print(f"\nRelative separation COUNTS, young vs older, top vs rest: {dd('n_sep'):+.1f}")
    print(f"   young part (top - rest):  {part('n_sep', 'young'):+.1f}")
    print(f"   older part (top - rest):  {part('n_sep', 'older'):+.1f}  (enters with a minus)")
    print(f"Relative separation RATES, young vs older, top vs rest: {dd('sep_rate'):+.1f}")
    print(f"   young part: {part('sep_rate', 'young'):+.1f}   older part: {part('sep_rate', 'older'):+.1f}")
    print(f"Relative HEADCOUNT (the ratio itself): {dd('n_emp'):+.1f}")

    # OA table: monthly separation rate by band and employer group, and the two parts of the count
    r = 100 * w.sep_rate.unstack("period")
    lab = {("top", "young"): "Ages 22--25, most exposed employers", ("rest", "young"): "Ages 22--25, other employers",
           ("top", "older"): "Ages 31 and over, most exposed employers", ("rest", "older"): "Ages 31 and over, other employers"}
    rows = [f"{lab[k]} & {r.loc[k, 'pre']:.2f} & {r.loc[k, 'post']:.2f} \\\\" for k in lab]
    body = ("\\begin{tabular}{@{}lcc@{}}\n\\toprule\n"
            " & 2022--23 & 2024--25 \\\\\n\\midrule\n"
            "\\multicolumn{3}{@{}l}{\\textit{Monthly separations per 100 workers}} \\\\\n" + "\n".join(rows) +
            "\n\\addlinespace[3pt]\n"
            f"\\multicolumn{{3}}{{@{{}}l}}{{\\textit{{Relative separation count, young against older, most exposed against other: ${dd('n_sep'):+.1f}$ log points}}}} \\\\\n"
            f"\\quad of which the young & \\multicolumn{{2}}{{c}}{{${part('n_sep', 'young'):+.1f}$}} \\\\\n"
            f"\\quad of which older workers (with the sign reversed) & \\multicolumn{{2}}{{c}}{{${-part('n_sep', 'older'):+.1f}$}} \\\\\n"
            "\\bottomrule\n\\end{tabular}\n").replace("+-", "-")
    (TAB / "tableA_sep_mirror.tex").write_text(body)
    print("wrote", TAB / "tableA_sep_mirror.tex")


if __name__ == "__main__":
    main()
