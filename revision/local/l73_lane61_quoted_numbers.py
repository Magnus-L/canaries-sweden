"""The numbers the manuscript quotes from lane 61 (cash pay), printed from the filed export.

WHY THIS SCRIPT EXISTS. Three passages quote results of lane 61 (EL67898R1, 22 December 2026):
the paper's paragraph on Table 1 (Section 3.2), the online appendix's paragraph on the abrupt
rise in older employment in 2023Q1 (Section II.1), and the answer to R1.3 in the response
document. Every quoted number must be traceable to code. This script reads the export and
prints each number once, beside the words it stands next to in the text, so that a reader can
hold the printout against the manuscript.

WHAT THE NUMBERS SAY. The employer declaration also carries records without a cash wage, among
them occupational pensions paid through the employer. The paper counts every record. The
printout shows (a) what Table 1 becomes when only person-months with cash pay are counted, and
(b) what the head count at ages 50 to 69 at the most exposed employers does around the turn of
the year 2022 to 2023 on each count.

This script holds no numbers. Input: revision/output/round4_<date>-lane61-62/ (gitignored).
Output: the screen, and revision/output/round4_figures/lane61_quoted_numbers.txt (gitignored).

    python revision/local/l73_lane61_quoted_numbers.py
"""
import math
from pathlib import Path

import pandas as pd

# The figure script already knows how to read the export; the same readers are used here so
# that the figures and the quoted numbers cannot drift apart.
from l72_figures_lanes61_62 import FIG, estimate, export_dir, quarterly_counts


def percent(coef: float) -> float:
    """A Poisson coefficient as a percentage change, as the note to Table 1 defines it."""
    return 100 * (math.exp(coef) - 1)


def period_growth(P: pd.DataFrame, age: str, group: str, column: str) -> float:
    """Percentage change in MEAN MONTHLY person-months from the months before the rate rise
    ("reference") to the later period. The periods differ in length, hence the division by
    the number of months."""
    p = P[(P["age_group"] == age) & (P["group"] == group)].set_index("period")
    monthly = p[column] / p["months"]
    return 100 * (monthly["later"] / monthly["reference"] - 1)


def main() -> None:
    src = export_dir()
    R = pd.read_csv(src / "cash_pay_and_size.csv")
    P = pd.read_csv(src / "levels_pay_period.csv")
    Q = quarterly_counts(src).set_index(["group", "quarter"])
    lines = [f"Lane 61, numbers quoted in the manuscript. Export: {src.name}", ""]

    lines.append("A. Table 1 on person-months with cash pay (ages 22-25; coefficient, SE, percent)")
    for label, spec_all, spec_paid, group in (
            ("pooled", "P0", "C1", "pooled"),
            ("women minus men", "S0", "C1", "women minus men")):
        for name, qty in (("beta_L          (column 1)", "later_vs_reference"),
                          ("beta_L - beta_I (column 2)", "tau")):
            (c0, s0), (c1, s1) = (estimate(R, spec_all, "22-25", "all", group, qty),
                                  estimate(R, spec_paid, "22-25", "paid", group, qty))
            lines.append(f"  {label:16s} {name}:  all counted {c0:+.3f} ({s0:.3f}) {percent(c0):+.1f}%"
                         f"   |   with cash pay {c1:+.3f} ({s1:.3f}) {percent(c1):+.1f}%, t = {c1 / s1:.2f}")
    lines.append("")

    lines.append("B. Ages 50-69 at the most exposed employers around the turn of the year 2022 to 2023")
    for quarter in ("2022Q4", "2023Q1"):
        q = Q.loc[("top", quarter)]
        lines.append(f"  {quarter}: head count, growth on the same quarter a year earlier: "
                     f"all counted {q['growth_n_emp']:.1f}%, with cash pay {q['growth_n_pay']:.1f}%; "
                     f"without cash pay and with a pension: {q['pension_share']:.1f}% of the head count")
    lines.append("")

    lines.append("C. Employment at ages 31-69, months before the rate rise to the later period (percent)")
    for column, name in (("n_emp", "all counted   "), ("n_pay", "with cash pay ")):
        lines.append(f"  {name}: most exposed {period_growth(P, '31-69', 'top', column):+.1f}, "
                     f"other employers {period_growth(P, '31-69', 'rest', column):+.1f}")

    text = "\n".join(lines)
    print(text)
    FIG.mkdir(parents=True, exist_ok=True)
    (FIG / "lane61_quoted_numbers.txt").write_text(text + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
