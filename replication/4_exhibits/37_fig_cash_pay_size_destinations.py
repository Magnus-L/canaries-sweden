"""Five figures the manuscript does not print: cash pay, employer size, and the employers
the young work for a year later (scripts 126 and 127, lanes 61 and 62, 22 December 2026).

The paper and its online appendix report one result of these runs in words: the abrupt rise
in employment at ages 50 to 69 in the first quarter of 2023 consists of occupational pensions
recorded without cash pay, and Table 1 is re-estimated on person-months with cash pay (paper
Section 3.2; online appendix Section II.1; 38_cash_pay_numbers.py prints those numbers). The
figures below, the split by employer size, the panel ending December 2024 and the destination
employers are kept in this package only.

Figure "cash pay" (fig_cash_pay): Table 1's two columns under four ways of counting.
    Marker shape says WHICH RECORDS are counted: all declaration records (the paper) or only
    records with cash pay. Marker shade says WHERE THE PANEL ENDS: June 2025 (the paper) or
    December 2024 (the 2025 tables are preliminary). Rows: ages 22-25, women minus men at
    22-25, ages 26-30. A reader sees at once whether Table 1 survives the stricter count.

Figure "older step" (fig_older_step): WHY the
    count matters. Head counts at ages 50-69, growth on the same quarter a year earlier, on
    all counted person-months and on those with cash pay, at the most exposed and at other
    employers; below, the share of the count that has no cash pay but carries an occupational
    pension. The appendix reports an abrupt rise in the first quarter of 2023 at the most
    exposed employers and names pension payments as a candidate. The upper panels show whether
    the rise is in paid work; the lower ones what the added records are, and that they stay.

Figure "size" (fig_size): Table 1's two columns separately for employers under 100 and
    with 100 or more workers in 2019 (lane 61, part A), beside Table 1 itself and the
    difference between the two classes: is the decline a small-employer result?

Figure "destinations" (fig_destinations): the
    size and the value added per employee of the employer the young work for a year later,
    women minus men (lane 62).
    A. The twelve tests fixed before the run (women minus men, after minus before).
    B. The same women-minus-men difference cohort by cohort, measured from its mean over the
       cohorts before. WHY B IS THERE: an after-minus-before difference cannot tell a break in
       September 2022 from a drift that was already under way. B shows which of the two it is.
       The average height of the points after the line in B is, by construction, the estimate
       in A (the script checks this before it draws).
    fig_destination_paths_all_bands repeats B for the three age bands.

WHY A COEFFICIENT PLOT. Every number here is an estimate with an interval, and the question
is always "does it differ from zero, and from its neighbour". Position on a common axis with
a zero line answers both; bars would ask the eye to compare lengths from an arbitrary base.

Inputs are the exports of lanes 61 and 62, read from config.EXPORTS_R2 (folder
round4_20261222-lane61-62; deposited with the package, not kept in the repository). This
script holds no numbers. It writes the figures to output/figures/ (PDF and PNG) and, for each
figure, the table of the numbers drawn to output/results/<figure>_numbers.csv. Run:

    python3 4_exhibits/37_fig_cash_pay_size_destinations.py

Without register output the layout can be tried on any folder of files with the same columns:

    python3 4_exhibits/37_fig_cash_pay_size_destinations.py --synthetic <folder with the csv files> <folder to write to>

A synthetic run stamps every figure "SYNTHETIC TEST DATA" and never writes into the package.
"""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator
import numpy as np
import pandas as pd

PACKAGE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PACKAGE))
from config import EXPORTS_R2, FIGURES, RESULTS  # noqa: E402
LANE = EXPORTS_R2 / "round4_20261222-lane61-62"   # the export of lanes 61 and 62
FIG = FIGURES

# Built at the printed width of the ONLINE APPENDIX, where these figures would go: its text
# block is 468 pt (appendix.tex sets one-inch margins) and its notes are 10 pt. A figure built
# at that width is included at 100 per cent, so the text sizes set here are the printed ones
# and none is smaller than the note. (The paper itself has a 390 pt block; a figure moved
# there must be rebuilt, not scaled.) TeX counts 72.27 points to the inch.
TEXTWIDTH_IN = 468 / 72.27
Z = 1.96                                   # 95 per cent interval from a standard error

# The two columns of Table 1, by the name the export gives each quantity.
COLUMNS = (("later_vs_reference", "(1) Later period against the\nmonths before the rate rise"),
           ("tau", "(2) Later period against\nthe interim period"))

# One style per way of counting. Shape = which records; filled or hollow = where the panel
# ends. No series is told apart by shade alone, so the figure survives a black and white print.
BLACK, HOLLOW = "black", "white"
TICK, TEXT, HEAD = 10, 10, 10.5            # font sizes in points at the printed width
MS, LW = 5.6, 1.0                          # marker size and line width
# The words are the appendix's own: it speaks of "counted person-months" and of those "with
# cash pay", of "Table 1 of the paper" and of "workers".
COUNTING = (
    # label,                                                             spec pooled / by sex, records, marker, face
    ("All counted person-months, panel to June 2025 (Table 1 of the paper)", ("P0", "S0"), "all",  "o", BLACK),
    ("Counted person-months with cash pay, to June 2025",                ("C1", "C1"), "paid", "s", BLACK),
    ("All counted person-months, panel to December 2024",                ("C2", "C2"), "all",  "o", HOLLOW),
    ("Counted person-months with cash pay, to December 2024",            ("C2", "C2"), "paid", "s", HOLLOW),
)
SIZES = (("under 100", "Under 100 workers in 2019", "v", HOLLOW),
         ("100 or more", "100 or more", "^", BLACK))
# The two starting groups of the family fixed before the run, in the appendix's own words
# (its section on where the young went). The third group, the most exposed employers, is not
# in that family and is not drawn.
ORIGIN_TITLE = "Worked in September at"
ORIGINS = (("women-men rest", "a less exposed employer of Table 1", "D", BLACK),
           ("women-men outside", "an employer outside that set", "D", HOLLOW))
OUTCOMES = (("lsize_h1", "Log size of the employer\na year later"),
            ("lvapw_h1", "Log value added per employee\nof that employer (2019 accounts)"))
COEF_LABEL = "Coefficient of Table 1 of the paper, with 95 percent interval"
BANDS = (("21-24", "Ages 21\u201324"), ("22-25", "Ages 22\u201325"), ("26-30", "Ages 26\u201330"))


# ----------------------------------------------------------------------
# reading the exports
# ----------------------------------------------------------------------

def export_dir() -> Path:
    """The export of lanes 61 and 62, where config.EXPORTS_R2 says the deposit is."""
    if not LANE.is_dir():
        raise SystemExit(f"The export of lanes 61 and 62 is not in {LANE}. Set CANARIES_EXPORTS_R2 "
                         "to the deposited folder. Nothing drawn.")
    return LANE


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

def stars(coef: float, se: float) -> str:
    """The appendix's own marks: three, two and one star for 1, 5 and 10 percent (two-sided,
    from the normal distribution, as its tables do)."""
    t = abs(coef / se)
    return "***" if t > 2.5758 else "**" if t > 1.9600 else "*" if t > 1.6449 else ""


def dot(ax, y: float, coef: float, lo: float, hi: float, marker: str, face: str, mark: str = "") -> None:
    """One estimate: a thin line for the 95 per cent interval, a marker at the estimate and,
    if given, significance stars at the end of the line that points away from zero. An interval
    that ends a hair's breadth from zero cannot be judged by eye; the stars say which side of
    the conventional levels the estimate is on."""
    ax.plot([lo, hi], [y, y], color=BLACK, lw=LW, solid_capstyle="butt", zorder=2)
    ax.plot([coef], [y], marker=marker, ms=MS, mfc=face, mec=BLACK, mew=LW, ls="none", zorder=3)
    if mark:
        end, side, shift = (lo, "right", -2) if coef < 0 else (hi, "left", 2)
        ax.annotate(mark, (end, y), xytext=(shift, -2.2), textcoords="offset points", ha=side,
                    va="center", fontsize=TEXT, zorder=3)


def handle(label: str, marker: str, face: str) -> Line2D:
    return Line2D([0], [0], marker=marker, ms=MS, mfc=face, mec=BLACK, mew=LW, color=BLACK,
                  lw=LW, label=label)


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
    # A little air at both ends of the axis, so that no tick sits on the very edge of a panel
    # (its label would run into the label of the neighbouring panel).
    ax.margins(x=0.13)                                    # also room for the stars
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
    fig, axes = plt.subplots(1, 2, figsize=(TEXTWIDTH_IN, 4.9), sharex=True, sharey=True)
    LEFT, RIGHT = 0.235, 0.975
    drawn = []
    for ax, (qty, title) in zip(axes, COLUMNS):
        for i, (rowlab, band, group, which) in enumerate(rows):
            # The fits this row has (ages 26-30 were not refitted on the panel ending 2024),
            # spread around the row's label so that a short row is not left half empty.
            have = [(lab, marker, face, estimate(R, specs[which], band, records, group, qty))
                    for lab, specs, records, marker, face in COUNTING]
            have = [h for h in have if h[3] is not None]
            for off, (lab, marker, face, (c, se)) in zip(spread(len(have), 0.185 * (len(have) - 1)), have):
                dot(ax, i + off, c, c - Z * se, c + Z * se, marker, face, stars(c, se))
                drawn.append({"panel": title.replace("\n", " "), "row": rowlab.replace("\n", " "),
                              "counting": lab, "coef": c, "se": se, "ci_lo": c - Z * se,
                              "ci_hi": c + Z * se, "stars": stars(c, se)})
        dress(ax, [r[0] for r in rows], title, ax is axes[0])
    fig.subplots_adjust(left=LEFT, right=RIGHT, top=0.9, bottom=0.325, wspace=0.2)
    fig.text(0.5, 0.225, COEF_LABEL, ha="center", fontsize=TEXT)          # one label for both panels
    fig.legend(handles=[handle(l, m, f) for l, _, _, m, f in COUNTING], fontsize=TICK, frameon=False,
               loc="lower left", bbox_to_anchor=(0.015, 0.01), ncol=1, handletextpad=0.5, borderaxespad=0,
               labelspacing=0.3)
    if synthetic:
        stamp(fig)
    save(fig, dest, "fig_cash_pay")
    return pd.DataFrame(drawn)


# ----------------------------------------------------------------------
# figure: the step at ages 50-69 (lane 61, the head counts behind the cash-pay rule)
# ----------------------------------------------------------------------
# The employer declaration also carries records that pay no cash wage, among them occupational
# pensions paid through the employer. The paper counts every record. If such records begin to
# appear at some employers, the head count of older "workers" rises there without anyone being
# hired, and the ratio of young to older workers falls. Growth on the same quarter a year
# earlier takes out the season, so a step shows as four high quarters in a row.
STEP_AGE = "50-69"
STEP_GROUPS = (("top", "Most exposed employers"), ("rest", "Other employers"))
# Shape and dash tell the two counts apart, as in the cash-pay figure (circle: all counted
# person-months; square: those with cash pay). Both are filled here: in the cash-pay figure a
# hollow marker means the panel ending December 2024, which is not what is shown here.
STEP_SERIES = (("n_pay", "Counted person-months with cash pay", "s", (0, (4, 2))),
               ("n_emp", "All counted person-months", "o", "-"))          # drawn last, on top
PENSION = "n_nopay_pension"
Y_STEP = "Head count, growth on the same\nquarter a year earlier (percent)"
Y_PENSION = "Without cash pay, with an\noccupational pension\n(percent of the head count)"


def quarterly_counts(src: Path) -> pd.DataFrame:
    """Head counts at ages 50-69 by calendar quarter and employer group, with two things
    computed from them: growth on the same quarter a year earlier (all counted person-months,
    and those with cash pay), and the share of the count that has no cash pay but carries an
    occupational pension.

    The export splits the last quarter of 2022 at December (so that no single month can be had
    by subtraction); the two parts are added here. The quarters of 2025 are left out: the pay
    column of the 2025 declaration tables is preliminary, which is why lane 61 also fits the
    panel ending December 2024."""
    Q = pd.read_csv(src / "levels_pay_quarterly.csv")
    Q = Q[Q["age_group"] == STEP_AGE].copy()
    Q["q"] = Q["quarter"].str.slice(0, 6)                      # "2022Q4 (Dec)" -> "2022Q4"
    cols = [c for c, *_ in STEP_SERIES] + [PENSION]
    if Q[cols].isna().any().any():
        raise SystemExit("A head count at ages 50-69 is blank in the export; the figure cannot be drawn.")
    G = Q.groupby(["group", "q"])[cols].sum().sort_index()
    out = []
    for grp, _ in STEP_GROUPS:
        g = G.loc[grp]
        t = pd.DataFrame({"group": grp, "quarter": g.index})
        for col, *_ in STEP_SERIES:
            t[f"growth_{col}"] = (100 * (g[col] / g[col].shift(4) - 1)).to_numpy()   # four quarters back
        t["pension_share"] = (100 * g[PENSION] / g["n_emp"]).to_numpy()
        out.append(t[(t["quarter"] < "2025") & t.notna().all(axis=1)])
    return pd.concat(out, ignore_index=True)


def figure_older_step(src: Path, dest: Path, synthetic: bool) -> pd.DataFrame:
    T = quarterly_counts(src)
    quarters = sorted(T["quarter"].unique())
    pos = {q: i for i, q in enumerate(quarters)}
    first_quarters = [q for q in quarters if q.endswith("Q1")]
    fig, axes = plt.subplots(2, 2, figsize=(TEXTWIDTH_IN, 5.5), sharex=True, sharey="row",
                             gridspec_kw={"height_ratios": [1.25, 1]})
    for j, (grp, title) in enumerate(STEP_GROUPS):
        t = T[T["group"] == grp]
        x = [pos[q] for q in t["quarter"]]
        top, low = axes[0, j], axes[1, j]
        top.axhline(0, color="0.45", lw=0.7, zorder=1)
        for col, lab, marker, ls in STEP_SERIES:
            top.plot(x, t[f"growth_{col}"], color=BLACK, lw=LW, ls=ls, marker=marker, ms=MS,
                     mfc=BLACK, mec=HOLLOW, mew=0.6, zorder=3)
        low.plot(x, t["pension_share"], color=BLACK, lw=LW, marker="^", ms=MS, mfc=BLACK,
                 mec=HOLLOW, mew=0.6, zorder=3)
        top.set_title(f"{title}, ages 50\u201369", fontsize=TEXT, pad=5)
        for ax in (top, low):
            # The appendix dates the rise to the first quarter of 2023. The dotted line stands at
            # the turn of the year, between the last quarter of 2022 and the first of 2023.
            if "2023Q1" in pos:
                ax.axvline(pos["2023Q1"] - 0.5, color="0.35", lw=0.8, ls=":", zorder=1)
            ax.set_xticks([pos[q] for q in first_quarters])
            ax.set_xticklabels(first_quarters, fontsize=TICK)
            ax.set_xticks(range(len(quarters)), minor=True)
            ax.tick_params(axis="y", labelsize=TICK)
            for side in ("top", "right"):
                ax.spines[side].set_visible(False)
    # The two values the appendix quotes, written at their points (most exposed, all records).
    t = T[T["group"] == "top"].set_index("quarter")["growth_n_emp"]
    if {"2022Q4", "2023Q1"} <= set(t.index):
        axes[0, 0].annotate(f"{t['2023Q1']:.1f}", (pos["2023Q1"], t["2023Q1"]), xytext=(-13, 0),
                            textcoords="offset points", ha="right", va="center", fontsize=TEXT)
        axes[0, 0].annotate(f"{t['2022Q4']:.1f}", (pos["2022Q4"], t["2022Q4"]), xytext=(0, -6),
                            textcoords="offset points", ha="center", va="top", fontsize=TEXT)
        axes[1, 0].annotate("1 January 2023", (pos["2023Q1"] - 0.5, 0), xytext=(4, 5),
                            textcoords="offset points", ha="left", va="bottom", fontsize=TEXT)
    # A share: its axis starts at zero. Set once both panels are drawn (the two share the axis,
    # and the other employers' share is the higher one).
    axes[1, 0].set_ylim(0, 1.1 * T["pension_share"].max())
    axes[1, 0].yaxis.set_major_locator(MaxNLocator(nbins=5, integer=True))
    axes[0, 0].set_ylabel(Y_STEP, fontsize=TEXT)
    axes[1, 0].set_ylabel(Y_PENSION, fontsize=TEXT)
    fig.align_ylabels(axes[:, 0])
    LEFT, RIGHT = 0.16, 0.985
    fig.subplots_adjust(left=LEFT, right=RIGHT, top=0.95, bottom=0.17, wspace=0.08, hspace=0.16)
    fig.legend(handles=[Line2D([0], [0], color=BLACK, lw=LW, ls=ls, marker=m, ms=MS, mfc=BLACK, mec=HOLLOW,
                               mew=0.6, label=lab) for _, lab, m, ls in reversed(STEP_SERIES)],
               fontsize=TICK, frameon=False, loc="lower left", bbox_to_anchor=(0.015, 0.01), ncol=1,
               handletextpad=0.5, handlelength=3.2, borderaxespad=0, labelspacing=0.3)
    if synthetic:
        stamp(fig)
    save(fig, dest, "fig_older_step")
    return T


# ----------------------------------------------------------------------
# figure: Table 1 by employer size (lane 61, part A)
# ----------------------------------------------------------------------

def figure_size(src: Path, dest: Path, synthetic: bool) -> pd.DataFrame:
    """Four markers in each row: Table 1 of the paper (all employers), the two size classes, and
    the DIFFERENCE between the classes with its own interval.

    Why the difference is drawn: the rule fixed before the run asks whether the two classes
    differ, and that cannot be read off two intervals by eye (two overlapping intervals can
    still differ, and "one reaches zero, the other does not" is not a test). The two classes
    share no employer and the standard errors are clustered by employer, so the two estimates
    are independent and the standard error of their difference is sqrt(se1^2 + se2^2)."""
    R = pd.read_csv(src / "cash_pay_and_size.csv")
    fig, axes = plt.subplots(1, 2, figsize=(TEXTWIDTH_IN, 4.5), sharex=True, sharey=True)
    LEFT, RIGHT = 0.235, 0.975
    drawn = []
    rows = (("Ages 22\u201325", "pooled", "P0"), ("Women minus men,\nages 22\u201325", "women minus men", "S0"))
    ALL, DIFF = ("All employers (Table 1 of the paper)", "o", BLACK), ("Under 100 minus 100 or more", "D", HOLLOW)
    for ax, (qty, title) in zip(axes, COLUMNS):
        for i, (rowlab, group, table1) in enumerate(rows):
            marks = []                                         # (series, coefficient, se, marker, face)
            est = estimate(R, table1, "22-25", "all", group, qty)
            if est is not None:
                marks.append(("all employers", *est, ALL[1], ALL[2]))
            by_size = {size: estimate(R, "A", "22-25", "all", group, qty, size=size) for size, *_ in SIZES}
            for size, lab, marker, face in SIZES:
                if by_size[size] is not None:
                    marks.append((size, *by_size[size], marker, face))
            if all(v is not None for v in by_size.values()):
                (c1, s1), (c2, s2) = by_size[SIZES[0][0]], by_size[SIZES[1][0]]
                marks.append(("difference", c1 - c2, float(np.hypot(s1, s2)), DIFF[1], DIFF[2]))
            for off, (series, c, se, marker, face) in zip(spread(len(marks), 0.2 * (len(marks) - 1)), marks):
                dot(ax, i + off, c, c - Z * se, c + Z * se, marker, face, stars(c, se))
                drawn.append({"panel": title.replace("\n", " "), "row": rowlab.replace("\n", " "),
                              "series": series, "coef": c, "se": se, "ci_lo": c - Z * se,
                              "ci_hi": c + Z * se, "stars": stars(c, se)})
        dress(ax, [r[0] for r in rows], title, ax is axes[0])
    # The class of large employers is 4 per cent of the employers and holds most of the workers,
    # so the legend gives both counts (read from the export, not typed here).
    n_emp = {size: R.loc[(R["spec"] == "A") & (R["size"] == size), "n_firms"].max() for size, *_ in SIZES}
    S = pd.read_csv(src / "size_classes.csv").groupby("size_class")["persons_2019"].sum()
    def size_label(size: str, lab: str) -> str:
        return f"{lab} ({int(n_emp[size]):,} employers, {S[size] / 1e6:.1f} million workers)"
    handles = ([handle(ALL[0], ALL[1], ALL[2])] + [handle(size_label(sz, l), m, f) for sz, l, m, f in SIZES]
               + [handle(DIFF[0], DIFF[1], DIFF[2])])
    fig.legend(handles=handles, fontsize=TICK, frameon=False, loc="lower left", bbox_to_anchor=(0.015, 0.01),
               ncol=1, handletextpad=0.5, borderaxespad=0, labelspacing=0.3)
    fig.subplots_adjust(left=LEFT, right=RIGHT, top=0.89, bottom=0.355, wspace=0.2)
    fig.text(0.5, 0.245, COEF_LABEL, ha="center", fontsize=TEXT)
    if synthetic:
        stamp(fig)
    save(fig, dest, "fig_size")
    return pd.DataFrame(drawn)


# ----------------------------------------------------------------------
# figure: destinations (lane 62 alone)
# ----------------------------------------------------------------------
# Unit: log points (100 x the difference in logs), the unit the appendix quotes for the pay
# level of the employer a year later.

PER100 = 100.0
LOG_POINTS = "log points"
GREY = "0.55"


def windows(src: Path) -> dict:
    """Which cohorts are 'before' and which 'after', read from the export itself
    (dest_cells.csv carries them), so that this script holds no dates of its own."""
    C = pd.read_csv(src / "dest_cells.csv")
    out = {}
    for w in ("before", "after"):
        named = C.loc[C["window"] == w, "cohorts"].unique()
        if len(named) != 1:
            raise SystemExit(f"dest_cells.csv names {len(named)} sets of cohorts for '{w}', expected one")
        out[w] = [int(x) for x in str(named[0]).split()]
    return out


def gap_path(H: pd.DataFrame, W: dict, band: str, var: str, origin: str) -> pd.Series:
    """Women minus men in the cohort means of one outcome, cohort by cohort, measured from its
    mean over the cohorts before. Index: the cohort's year t (the outcome is seen in t+1)."""
    h = H[(H["band"] == band) & (H["var"] == var) & (H["group"] == origin)]
    by = h.pivot_table(index="t", columns="sex", values="mean")
    gap = by["women"] - by["men"]
    return gap - gap.loc[W["before"]].mean()


def check_against_tests(D: pd.DataFrame, path: pd.Series, W: dict, band: str, var: str, origin: str) -> None:
    """The mean of the path over the cohorts after IS lane 62's exported contrast (a window is
    the plain average of its cohorts). If the two files disagree, nothing is drawn.

    They agree to about four decimals, not to machine precision: the contrasts are built from
    employer sums held in single precision (to fit the bootstrap in memory), the cohort means
    from the persons directly. For the tests drawn here the gap is under one per cent of the
    test's own standard error. The tolerance (0.0005 in logs) is set above that and far
    below any standard error."""
    r = D[(D["band"] == band) & (D["var"] == var) & (D["contrast"] == f"women-men {origin}")]
    if len(r) != 1 or pd.isna(r["value"].iloc[0]):
        raise SystemExit(f"{band} {var} {origin}: dest_did.csv has {len(r)} such row(s) with a value; "
                         "a path is not drawn without the test it belongs to")
    here, there = float(path.loc[W["after"]].mean()), float(r["value"].iloc[0])
    if abs(here - there) > 5e-4:
        raise SystemExit(f"{band} {var} {origin}: the cohort file gives {here:.6f}, dest_did.csv {there:.6f}")


def line_style(face: str):
    return "-" if face == BLACK else (0, (4, 2))


def origin_handles(H: pd.DataFrame, lines: bool) -> list:
    """Legend entries for the two starting groups, each with its size: persons per cohort,
    women and men together, as a range over the three age bands (the groups differ tenfold)."""
    n = H[H["var"] == "n_persons"].groupby(["band", "group", "t"])["mean"].sum()      # women + men
    per_band = n.groupby(["band", "group"]).mean() / 1000.0
    out = []
    for contrast, lab, marker, face in ORIGINS:
        k = per_band.xs(contrast.split()[-1], level="group")
        text = f"{lab} ({k.min():.0f}\u2013{k.max():.0f} thousand persons per cohort)"
        out.append(Line2D([0], [0], marker=marker, ms=MS, mfc=face, mec=BLACK, mew=LW, color=BLACK, lw=LW,
                          ls=line_style(face) if lines else "-", label=text))
    return out


def draw_paths(ax, H, D, W, band: str, var: str, drawn: list) -> None:
    """One panel of cohort paths. x is the cohort: the September of the job. Zero is the mean
    of the cohorts before. The cohorts after stand on a shaded ground, and a grey bar marks
    their mean, which is the estimate of the before-and-after test."""
    first_after, last_after = min(W["after"]), max(W["after"])
    ax.axvspan(first_after - 0.5, last_after + 0.5, color="0.93", lw=0, zorder=0)
    ax.axhline(0, color="0.45", lw=0.7, zorder=1)
    for contrast, lab, marker, face in ORIGINS:
        origin = contrast.split()[-1]
        path = gap_path(H, W, band, var, origin)
        check_against_tests(D, path, W, band, var, origin)
        ax.hlines(PER100 * path.loc[W["after"]].mean(), first_after - 0.3, last_after + 0.3, color=GREY,
                  lw=3.0, zorder=2)
        ax.plot(path.index, PER100 * path.values, color=BLACK, lw=LW, ls=line_style(face),
                marker=marker, ms=MS - 0.4, mfc=face, mec=BLACK, mew=LW, zorder=3)
        drawn += [{"band": band, "var": var, "origin": origin, "cohort": int(t), "observed": int(t) + 1,
                   "gap_from_mean_before_log_points": PER100 * float(v)} for t, v in path.items()]
    ax.set_xticks(W["before"] + W["after"])
    ax.set_xlim(min(W["before"]) - 0.4, last_after + 0.5)
    ax.tick_params(axis="both", labelsize=TICK)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)


def name_windows(axes, W: dict) -> None:
    """Write 'before' and 'after' above the points of the given panels, at one height (the
    panels share their y-axis, so the room is made once)."""
    lo, hi = axes[0].get_ylim()
    axes[0].set_ylim(lo, hi + 0.14 * (hi - lo))
    for ax in axes:
        for w in ("before", "after"):
            ax.text(np.mean(W[w]), hi + 0.07 * (hi - lo), w, ha="center", va="center", fontsize=TICK,
                    color="0.2")


BAR_HANDLE = Line2D([0], [0], color=GREY, lw=3.0, label="Mean of the cohorts after: the estimate of the test")
X_PATHS = "September of the job (the employer is observed a year later)"
Y_PATHS = f"Women minus men, from its mean before ({LOG_POINTS})"


def figure_destinations(src: Path, dest: Path, synthetic: bool) -> pd.DataFrame:
    D = pd.read_csv(src / "dest_did.csv")
    H = pd.read_csv(src / "dest_cohorts.csv")
    W = windows(src)
    fig = plt.figure(figsize=(TEXTWIDTH_IN, 7.4))
    top, bottom = fig.subfigures(2, 1, height_ratios=(1.0, 1.0))
    LEFT, RIGHT, EDGE = 0.17, 0.985, 0.015
    drawn = []

    # A. the twelve tests fixed before the run
    top.suptitle("A. After minus before September 2022, women minus men", fontsize=HEAD, fontweight="bold",
                 x=EDGE, y=0.985, ha="left")
    top.legend(handles=origin_handles(H, lines=False), fontsize=TICK, frameon=False, loc="upper left",
               bbox_to_anchor=(EDGE, 0.925), ncol=1, handletextpad=0.5, borderaxespad=0, labelspacing=0.3,
               title=ORIGIN_TITLE, title_fontsize=TICK, alignment="left")
    # Each outcome has its own scale: the intervals for size are ten times as wide as those for
    # value added, and on one scale the latter would hide behind their own markers.
    axes = top.subplots(1, 2, sharey=True)
    off = spread(len(ORIGINS), 0.36)
    for ax, (var, title) in zip(axes, OUTCOMES):
        for i, (band, bandlab) in enumerate(BANDS):
            for k, (contrast, lab, marker, face) in enumerate(ORIGINS):
                r = D[(D["band"] == band) & (D["var"] == var) & (D["contrast"] == contrast)]
                if len(r) != 1 or pd.isna(r["value"].iloc[0]) or pd.isna(r["ci_lo"].iloc[0]):
                    continue                              # not run, or withheld under the disclosure rules
                r = r.iloc[0]
                v, lo, hi = PER100 * r["value"], PER100 * r["ci_lo"], PER100 * r["ci_hi"]
                dot(ax, i + off[k], v, lo, hi, marker, face)
                holm = str(r["holm_reject"]).lower() == "true"
                if holm:                                  # the appendix's mark for a Holm rejection
                    ax.annotate("\u2020", (hi, i + off[k]), xytext=(3, 1), textcoords="offset points",
                                va="center", fontsize=TEXT)
                drawn.append({"panel": "A", "band": band, "var": var, "origin": contrast.split()[-1],
                              "value_log_points": float(v), "se_log_points": PER100 * float(r["se_max"]),
                              "ci_lo": float(lo), "ci_hi": float(hi), "holm_reject": holm})
        dress(ax, [b[1] for b in BANDS], title, ax is axes[0])
        ax.margins(x=0.08)
    top.subplots_adjust(left=LEFT, right=RIGHT, top=0.62, bottom=0.2, wspace=0.12)
    top.text((LEFT + RIGHT) / 2, 0.075, f"After minus before ({LOG_POINTS}), with 95 percent interval",
             ha="center", fontsize=TEXT)

    # B. the same difference cohort by cohort, at the paper's age band
    band, bandlab = BANDS[1]
    bottom.suptitle(f"B. The same difference cohort by cohort, {bandlab[0].lower() + bandlab[1:]}",
                    fontsize=HEAD, fontweight="bold", x=EDGE, y=0.985, ha="left")
    axes = bottom.subplots(1, 2, sharex=True, sharey=True)
    paths = []
    for ax, (var, title) in zip(axes, OUTCOMES):
        draw_paths(ax, H, D, W, band, var, paths)
    name_windows(list(axes), W)
    axes[0].set_ylabel("Women minus men, from its\nmean before (" + LOG_POINTS + ")", fontsize=TEXT)
    bottom.subplots_adjust(left=LEFT, right=RIGHT, top=0.89, bottom=0.3, wspace=0.12)
    bottom.text((LEFT + RIGHT) / 2, 0.165, X_PATHS, ha="center", fontsize=TEXT)
    bottom.legend(handles=[BAR_HANDLE], fontsize=TICK, frameon=False, loc="lower left",
                  bbox_to_anchor=(EDGE, 0.02), handletextpad=0.5, borderaxespad=0)
    if synthetic:
        stamp(fig)
    save(fig, dest, "fig_destinations")
    return pd.concat([pd.DataFrame(drawn), pd.DataFrame(paths).assign(panel="B")], ignore_index=True)


def figure_destination_paths(src: Path, dest: Path, synthetic: bool) -> pd.DataFrame:
    """Panel B of the destinations figure for all three age bands (rows), for the reader who
    asks whether the paper's band is special."""
    D = pd.read_csv(src / "dest_did.csv")
    H = pd.read_csv(src / "dest_cohorts.csv")
    W = windows(src)
    fig, axes = plt.subplots(len(BANDS), 2, figsize=(TEXTWIDTH_IN, 8.0), sharex=True, sharey=True)
    LEFT, RIGHT, EDGE, TOP, BOTTOM = 0.13, 0.985, 0.015, 0.84, 0.135
    paths = []
    for i, (band, bandlab) in enumerate(BANDS):
        for j, (var, title) in enumerate(OUTCOMES):
            draw_paths(axes[i, j], H, D, W, band, var, paths)
            if i == 0:
                axes[i, j].set_title(title, fontsize=TEXT, pad=5)
    name_windows([axes[0, 0], axes[0, 1]], W)
    for i, (band, bandlab) in enumerate(BANDS):       # the age band, upright, in a corner the paths leave free
        axes[i, 0].text(0.04, 0.06, bandlab, transform=axes[i, 0].transAxes, ha="left", va="bottom",
                        fontsize=TEXT, fontweight="bold")
    fig.subplots_adjust(left=LEFT, right=RIGHT, top=TOP, bottom=BOTTOM, wspace=0.1, hspace=0.14)
    fig.text(0.03, (TOP + BOTTOM) / 2, Y_PATHS, rotation=90, va="center", ha="center", fontsize=TEXT)
    fig.text((LEFT + RIGHT) / 2, 0.075, X_PATHS, ha="center", fontsize=TEXT)
    fig.legend(handles=origin_handles(H, lines=True), fontsize=TICK, frameon=False, loc="upper left",
               bbox_to_anchor=(EDGE, 0.99), ncol=1, handletextpad=0.5, borderaxespad=0, labelspacing=0.3,
               handlelength=3.0, title=ORIGIN_TITLE, title_fontsize=TICK, alignment="left")
    fig.legend(handles=[BAR_HANDLE], fontsize=TICK, frameon=False, loc="lower left",
               bbox_to_anchor=(EDGE, 0.012), handletextpad=0.5, borderaxespad=0)
    if synthetic:
        stamp(fig)
    save(fig, dest, "fig_destination_paths_all_bands")
    return pd.DataFrame(paths)


def save(fig, dest: Path, stem: str) -> None:
    dest.mkdir(parents=True, exist_ok=True)
    fig.savefig(dest / f"{stem}.pdf")
    fig.savefig(dest / f"{stem}.png", dpi=220)
    plt.close(fig)


def main() -> None:
    if len(sys.argv) == 4 and sys.argv[1] == "--synthetic":
        src, dest, synthetic = Path(sys.argv[2]), Path(sys.argv[3]), True
        if PACKAGE in dest.resolve().parents:
            raise SystemExit("A synthetic figure is never written into the package.")
    elif len(sys.argv) == 1:
        src, dest, synthetic = export_dir(), FIG, False
    else:
        raise SystemExit(__doc__)
    # The two lanes finish hours apart. Each figure is drawn as soon as the files it reads are
    # filed; a figure whose files are missing is named and left undrawn.
    LANE61, LANE62 = ["cash_pay_and_size.csv"], ["dest_did.csv", "dest_cohorts.csv", "dest_cells.csv"]
    for name, make, needs in (("fig_older_step", figure_older_step, ["levels_pay_quarterly.csv"]),
                              ("fig_cash_pay", figure_cash_pay, LANE61),
                              ("fig_size", figure_size, LANE61 + ["size_classes.csv"]),
                              ("fig_destinations", figure_destinations, LANE62),
                              ("fig_destination_paths_all_bands", figure_destination_paths, LANE62)):
        absent = [f for f in needs if not (src / f).exists()]
        if absent:
            print(f"{name}: NOT DRAWN, not yet in {src}: {', '.join(absent)}")
            continue
        t = make(src, dest, synthetic)
        (dest if synthetic else RESULTS).mkdir(parents=True, exist_ok=True)
        t.to_csv((dest if synthetic else RESULTS) / f"{name}_numbers.csv", index=False)
        print(f"{name}: {len(t)} numbers drawn from {src}")


if __name__ == "__main__":
    main()
