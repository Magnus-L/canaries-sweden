"""Two figures from lanes 61 and 62 (EL67898R1, written 22 December 2026, before the exports exist).

Figure "cash pay" (fig_cash_pay_draft): Table 1's two columns under four ways of counting.
    Marker shape says WHICH RECORDS are counted: all declaration records (the paper) or only
    records with cash pay. Marker shade says WHERE THE PANEL ENDS: June 2025 (the paper) or
    December 2024 (the 2025 tables are preliminary). Rows: ages 22-25, women minus men at
    22-25, ages 26-30. A reader sees at once whether Table 1 survives the stricter count.

Figure "size and productivity" (fig_size_productivity_draft): two questions about employers.
    A. Table 1's two columns separately for employers under 100 and with 100 or more counted
       persons in 2019 (lane 61, part A): is the decline a small-employer result, as in the
       Danish study?
    B. The employer the young work for a year later (lane 62): women minus men, after minus
       before September 2022, for the log size of that employer and for its log value added
       per employee. All twelve tests of the family fixed before the run are drawn, so
       nothing is selected after the fact.

WHY A COEFFICIENT PLOT. Every number here is an estimate with an interval, and the question
is always "does it differ from zero, and from its neighbour". Position on a common axis with
a zero line answers both; bars would ask the eye to compare lengths from an arbitrary base.

Inputs are MONA exports filed under revision/output/round4_<date>-lane61-62/ (gitignored).
This script holds no numbers. It writes to revision/output/round4_figures/ (gitignored) and,
beside each figure, the table of the numbers drawn. Run:

    python revision/local/l72_figures_lanes61_62.py

Before the exports arrive the layout can be tried on the dry runs' synthetic output:

    python revision/local/l72_figures_lanes61_62.py --synthetic <folder with the csv files> <folder to write to>

A synthetic run stamps every figure "SYNTHETIC TEST DATA" and never writes into the project.
"""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "output"
FIG = OUT / "round4_figures"

# Built at the printed width (elsarticle preprint text width, 390 pt = 5.42 in), so the figure
# prints at 100 per cent and its text at the sizes set here (8 to 9 pt). Same width as l71.
TEXTWIDTH_IN = 390 / 72
Z = 1.96                                   # 95 per cent interval from a standard error

# The two columns of Table 1, by the name the export gives each quantity.
COLUMNS = (("later_vs_reference", "(1) Later period against the\nmonths before the rate rise"),
           ("tau", "(2) Later period against\nthe interim"))

# One style per way of counting. Shape = which records; filled or hollow = where the panel
# ends. No series is told apart by shade alone, so the figure survives a black and white print.
BLACK, HOLLOW = "black", "white"
TICK, TEXT, HEAD = 8, 8.5, 9               # font sizes in points at the printed width
COUNTING = (
    # label,                                        spec for pooled / by sex, records, marker, face
    ("All records, panel to June 2025 (Table 1)",   ("P0", "S0"), "all",  "o", BLACK),
    ("Records with cash pay, to June 2025",         ("C1", "C1"), "paid", "s", BLACK),
    ("All records, panel to December 2024",         ("C2", "C2"), "all",  "o", HOLLOW),
    ("Records with cash pay, to December 2024",     ("C2", "C2"), "paid", "s", HOLLOW),
)
SIZES = (("under 100", "Under 100 counted persons in 2019", "v", HOLLOW),
         ("100 or more", "100 or more", "^", BLACK))
ORIGINS = (("women-men rest", "Started at another employer of the paper's panel", "D", BLACK),
           ("women-men outside", "Started at an employer outside the panel", "D", HOLLOW))
OUTCOMES = (("lsize_h1", "Log size of the employer\na year later"),
            ("lvapw_h1", "Log value added per employee\nof that employer (2019 accounts)"))
COEF_LABEL = "Poisson coefficient, as in Table 1"
BANDS = (("21-24", "Ages 21\u201324"), ("22-25", "Ages 22\u201325"), ("26-30", "Ages 26\u201330"))


# ----------------------------------------------------------------------
# reading the exports
# ----------------------------------------------------------------------

def export_dir() -> Path:
    """The newest filed export of lanes 61 and 62."""
    found = sorted(OUT.glob("round4_*-lane61-62"))
    if not found:
        raise SystemExit("No export of lanes 61 and 62 is filed yet under revision/output/ "
                         "(round4_<date>-lane61-62). Nothing drawn.")
    return found[-1]


def estimate(R: pd.DataFrame, spec: str, band: str, records: str, group: str, qty: str,
             size: str = "all"):
    """One row of cash_pay_and_size.csv as (coefficient, standard error), or None if the fit
    is not in the export. A row whose gate MISSED is never drawn: the run says it is not
    quotable."""
    r = R[(R["spec"] == spec) & (R["young_band"] == band) & (R["records"] == records)
          & (R["size"] == size) & (R["group"] == group) & (R["quantity"] == qty)]
    if len(r) == 0:
        return None
    if len(r) > 1:
        raise SystemExit(f"{spec} {band} {records} {size} {group} {qty}: {len(r)} rows, expected one")
    r = r.iloc[0]
    if str(r["gate"]) == "MISS":
        raise SystemExit(f"{spec} {band} {group}: the gate MISSED in this run; nothing is quotable")
    if pd.isna(r["coef"]) or pd.isna(r["se"]):
        return None
    return float(r["coef"]), float(r["se"])


# ----------------------------------------------------------------------
# drawing
# ----------------------------------------------------------------------

def dot(ax, y: float, coef: float, lo: float, hi: float, marker: str, face: str) -> None:
    """One estimate: a thin line for the 95 per cent interval, a marker at the estimate."""
    ax.plot([lo, hi], [y, y], color=BLACK, lw=0.9, solid_capstyle="butt", zorder=2)
    ax.plot([coef], [y], marker=marker, ms=4.8, mfc=face, mec=BLACK, mew=0.9, ls="none", zorder=3)


def handle(label: str, marker: str, face: str) -> Line2D:
    return Line2D([0], [0], marker=marker, ms=4.8, mfc=face, mec=BLACK, mew=0.9, color=BLACK,
                  lw=0.9, label=label)


def dress(ax, rows: list, title: str, first: bool) -> None:
    """Zero line, row labels on the first panel only, light frame."""
    ax.axvline(0, color="0.45", lw=0.7, zorder=1)
    ax.set_yticks(range(len(rows)))
    ax.set_yticklabels(rows, fontsize=TEXT)
    ax.set_ylim(len(rows) - 0.5, -0.5)                    # first row on top
    # Panels in a row share the y-axis, so the labels are set on both and hidden on the second
    # (emptying them on one panel would empty them on the other too).
    ax.tick_params(axis="y", length=0, labelleft=first)
    ax.tick_params(axis="x", labelsize=TICK)
    ax.set_title(title, fontsize=TEXT, pad=5)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    for k in range(1, len(rows)):                         # a faint rule between rows
        ax.axhline(k - 0.5, color="0.9", lw=0.6, zorder=0)


def stamp(fig) -> None:
    fig.text(0.5, 0.5, "SYNTHETIC TEST DATA\nnot results", rotation=28, ha="center", va="center",
             fontsize=30, color="0.5", alpha=0.28, zorder=10)


def spread(n: int, width: float = 0.56) -> np.ndarray:
    """Vertical offsets of n markers that share one row."""
    return np.linspace(-width / 2, width / 2, n) if n > 1 else np.array([0.0])


# ----------------------------------------------------------------------
# figure: cash pay
# ----------------------------------------------------------------------

def figure_cash_pay(src: Path, dest: Path, synthetic: bool) -> pd.DataFrame:
    R = pd.read_csv(src / "cash_pay_and_size.csv")
    rows = (("Ages 22\u201325", "22-25", "pooled", 0),
            ("Women minus men,\nages 22\u201325", "22-25", "women minus men", 1),
            ("Ages 26\u201330", "26-30", "pooled", 0))
    fig, axes = plt.subplots(1, 2, figsize=(TEXTWIDTH_IN, 3.6), sharex=True, sharey=True)
    drawn, off = [], spread(len(COUNTING))
    for ax, (qty, title) in zip(axes, COLUMNS):
        for i, (rowlab, band, group, which) in enumerate(rows):
            for k, (lab, specs, records, marker, face) in enumerate(COUNTING):
                est = estimate(R, specs[which], band, records, group, qty)
                if est is None:                           # the 26-30 band has no fit ending 2024
                    continue
                c, s = est
                dot(ax, i + off[k], c, c - Z * s, c + Z * s, marker, face)
                drawn.append({"panel": title.replace("\n", " "), "row": rowlab.replace("\n", " "),
                              "counting": lab, "coef": c, "se": s,
                              "ci_lo": c - Z * s, "ci_hi": c + Z * s})
        dress(ax, [r[0] for r in rows], title, ax is axes[0])
    fig.subplots_adjust(left=0.235, right=0.985, top=0.88, bottom=0.29, wspace=0.14)
    fig.text((0.235 + 0.985) / 2, 0.175, COEF_LABEL, ha="center", fontsize=TEXT)   # one label for both panels
    fig.legend(handles=[handle(l, m, f) for l, _, _, m, f in COUNTING], fontsize=TICK, frameon=False,
               loc="lower center", ncol=2, columnspacing=1.2, handletextpad=0.4, borderaxespad=0.2)
    if synthetic:
        stamp(fig)
    save(fig, dest, "fig_cash_pay_draft")
    return pd.DataFrame(drawn)


# ----------------------------------------------------------------------
# figure: employer size and productivity
# ----------------------------------------------------------------------

def figure_size_productivity(src: Path, dest: Path, synthetic: bool) -> pd.DataFrame:
    R = pd.read_csv(src / "cash_pay_and_size.csv")
    D = pd.read_csv(src / "dest_did.csv")
    fig = plt.figure(figsize=(TEXTWIDTH_IN, 6.0))
    top, bottom = fig.subfigures(2, 1, height_ratios=(1.0, 1.25))
    LEFT, RIGHT = 0.235, 0.985
    drawn = []

    # A. Table 1 by employer size in 2019 (all records, panel to June 2025)
    top.suptitle("A. Table 1 by employer size in 2019", fontsize=HEAD, fontweight="bold",
                 x=0.02, ha="left")
    axes = top.subplots(1, 2, sharex=True, sharey=True)
    rows = (("Ages 22\u201325", "pooled"), ("Women minus men,\nages 22\u201325", "women minus men"))
    off = spread(len(SIZES), 0.36)
    for ax, (qty, title) in zip(axes, COLUMNS):
        for i, (rowlab, group) in enumerate(rows):
            for k, (size, lab, marker, face) in enumerate(SIZES):
                est = estimate(R, "A", "22-25", "all", group, qty, size=size)
                if est is None:
                    continue
                c, s = est
                dot(ax, i + off[k], c, c - Z * s, c + Z * s, marker, face)
                drawn.append({"panel": "A " + title.replace("\n", " "), "row": rowlab.replace("\n", " "),
                              "series": size, "coef": c, "se": s, "ci_lo": c - Z * s, "ci_hi": c + Z * s})
        dress(ax, [r[0] for r in rows], title, ax is axes[0])
    # The two size classes hold very different numbers of employers, so the legend says how many
    # (read from the export: the number of employers in the fit).
    n_emp = {size: R.loc[(R["spec"] == "A") & (R["size"] == size), "n_firms"].max() for size, *_ in SIZES}
    top.legend(handles=[handle(f"{l} ({int(n_emp[s]):,} employers)" if pd.notna(n_emp[s]) else l, m, f)
                        for s, l, m, f in SIZES],
               fontsize=TICK, frameon=False, loc="lower left", bbox_to_anchor=(LEFT - 0.03, 0.06), ncol=1,
               handletextpad=0.4, borderaxespad=0)
    top.subplots_adjust(left=LEFT, right=RIGHT, top=0.74, bottom=0.43, wspace=0.14)
    top.text((LEFT + RIGHT) / 2, 0.29, COEF_LABEL, ha="center", fontsize=TEXT)

    # B. The employer a year later, women minus men (the twelve tests fixed before the run)
    bottom.suptitle("B. The employer a year later, women minus men", fontsize=HEAD, fontweight="bold",
                    x=0.02, ha="left")
    axes = bottom.subplots(1, 2, sharex=True, sharey=True)
    off = spread(len(ORIGINS), 0.36)
    for ax, (var, title) in zip(axes, OUTCOMES):
        for i, (band, bandlab) in enumerate(BANDS):
            for k, (contrast, lab, marker, face) in enumerate(ORIGINS):
                r = D[(D["band"] == band) & (D["var"] == var) & (D["contrast"] == contrast)]
                if len(r) != 1 or pd.isna(r["value"].iloc[0]) or pd.isna(r["ci_lo"].iloc[0]):
                    continue                              # not run, or withheld under the disclosure rules
                r = r.iloc[0]
                dot(ax, i + off[k], r["value"], r["ci_lo"], r["ci_hi"], marker, face)
                drawn.append({"panel": "B " + title.replace("\n", " "), "row": bandlab, "series": contrast,
                              "coef": float(r["value"]), "se": float(r["se_max"]),
                              "ci_lo": float(r["ci_lo"]), "ci_hi": float(r["ci_hi"])})
        dress(ax, [b[1] for b in BANDS], title, ax is axes[0])
    bottom.legend(handles=[handle(l, m, f) for _, l, m, f in ORIGINS], fontsize=TICK, frameon=False,
                  loc="lower left", bbox_to_anchor=(LEFT - 0.03, 0.02), ncol=1, handletextpad=0.4,
                  borderaxespad=0)
    bottom.subplots_adjust(left=LEFT, right=RIGHT, top=0.78, bottom=0.38, wspace=0.14)
    bottom.text((LEFT + RIGHT) / 2, 0.20, "Change in the mean after September 2022,\nwomen minus men (log difference)",
                ha="center", fontsize=TEXT)
    if synthetic:
        stamp(fig)
    save(fig, dest, "fig_size_productivity_draft")
    return pd.DataFrame(drawn)


def save(fig, dest: Path, stem: str) -> None:
    dest.mkdir(parents=True, exist_ok=True)
    fig.savefig(dest / f"{stem}.pdf")
    fig.savefig(dest / f"{stem}.png", dpi=220)
    plt.close(fig)


def main() -> None:
    if len(sys.argv) == 4 and sys.argv[1] == "--synthetic":
        src, dest, synthetic = Path(sys.argv[2]), Path(sys.argv[3]), True
        if ROOT in dest.resolve().parents:
            raise SystemExit("A synthetic figure is never written into the project folder.")
    elif len(sys.argv) == 1:
        src, dest, synthetic = export_dir(), FIG, False
    else:
        raise SystemExit(__doc__)
    # Both figures need both lanes (the second one puts lane 61's size split beside lane 62's
    # destinations). The lanes finish hours apart, so say which export is still missing instead
    # of drawing half a figure.
    absent = [f for f in ("cash_pay_and_size.csv", "dest_did.csv") if not (src / f).exists()]
    if absent:
        raise SystemExit(f"Not yet in {src}: {', '.join(absent)}. Nothing drawn.")
    for name, make in (("fig_cash_pay_draft", figure_cash_pay),
                       ("fig_size_productivity_draft", figure_size_productivity)):
        t = make(src, dest, synthetic)
        t.to_csv(dest / f"{name}_numbers.csv", index=False)
        print(f"{name}: {len(t)} estimates drawn from {src}")


if __name__ == "__main__":
    main()
