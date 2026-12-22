"""Figures from lanes 61 and 62 (EL67898R1, written 22 December 2026, before the exports existed).

Figure "cash pay" (fig_cash_pay_draft): Table 1's two columns under four ways of counting.
    Marker shape says WHICH RECORDS are counted: all declaration records (the paper) or only
    records with cash pay. Marker shade says WHERE THE PANEL ENDS: June 2025 (the paper) or
    December 2024 (the 2025 tables are preliminary). Rows: ages 22-25, women minus men at
    22-25, ages 26-30. A reader sees at once whether Table 1 survives the stricter count.

Figure "size" (fig_size_draft): Table 1's two columns separately for employers under 100 and
    with 100 or more counted persons in 2019 (lane 61, part A): is the decline a small-employer
    result, as in the Danish study?

Figure "destinations" (fig_destinations_draft, added 22 December when lane 62 came back): the
    size and the value added per employee of the employer the young work for a year later,
    women minus men (lane 62).
    A. The twelve tests fixed before the run (women minus men, after minus before).
    B. The same women-minus-men difference cohort by cohort, measured from its mean over the
       cohorts before. WHY B IS THERE: an after-minus-before difference cannot tell a break in
       September 2022 from a drift that was already under way. B shows which of the two it is.
       The average height of the points after the line in B is, by construction, the estimate
       in A (the script checks this before it draws).
    fig_destination_paths_all_bands_draft repeats B for the three age bands.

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

# Built at the printed width of the ONLINE APPENDIX, where these figures would go: its text
# block is 468 pt (appendix.tex sets one-inch margins) and its notes are 10 pt. A figure built
# at that width is included at 100 per cent, so the text sizes set here are the printed ones
# and none is smaller than the note. (The paper itself has a 390 pt block; a figure moved
# there must be rebuilt, not scaled.) TeX counts 72.27 points to the inch.
TEXTWIDTH_IN = 468 / 72.27
Z = 1.96                                   # 95 per cent interval from a standard error

# The two columns of Table 1, by the name the export gives each quantity.
COLUMNS = (("later_vs_reference", "(1) Later period against the\nmonths before the rate rise"),
           ("tau", "(2) Later period against\nthe interim"))

# One style per way of counting. Shape = which records; filled or hollow = where the panel
# ends. No series is told apart by shade alone, so the figure survives a black and white print.
BLACK, HOLLOW = "black", "white"
TICK, TEXT, HEAD = 10, 10, 10.5            # font sizes in points at the printed width
MS, LW = 5.6, 1.0                          # marker size and line width
COUNTING = (
    # label,                                        spec for pooled / by sex, records, marker, face
    ("All records, panel to June 2025 (Table 1)",   ("P0", "S0"), "all",  "o", BLACK),
    ("Records with cash pay, to June 2025",         ("C1", "C1"), "paid", "s", BLACK),
    ("All records, panel to December 2024",         ("C2", "C2"), "all",  "o", HOLLOW),
    ("Records with cash pay, to December 2024",     ("C2", "C2"), "paid", "s", HOLLOW),
)
SIZES = (("under 100", "Under 100 counted persons in 2019", "v", HOLLOW),
         ("100 or more", "100 or more", "^", BLACK))
# The two starting groups of the family fixed before the run, in the appendix's own words
# (its section on where the young went). The third group, the most exposed employers, is not
# in that family and is not drawn.
ORIGIN_TITLE = "Worked in September at"
ORIGINS = (("women-men rest", "a less exposed employer of Table 1", "D", BLACK),
           ("women-men outside", "an employer outside that set", "D", HOLLOW))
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
    ax.plot([lo, hi], [y, y], color=BLACK, lw=LW, solid_capstyle="butt", zorder=2)
    ax.plot([coef], [y], marker=marker, ms=MS, mfc=face, mec=BLACK, mew=LW, ls="none", zorder=3)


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
    fig, axes = plt.subplots(1, 2, figsize=(TEXTWIDTH_IN, 5.0), sharex=True, sharey=True)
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
    fig.subplots_adjust(left=0.235, right=0.985, top=0.9, bottom=0.36, wspace=0.14)
    fig.text((0.235 + 0.985) / 2, 0.265, COEF_LABEL, ha="center", fontsize=TEXT)   # one label for both panels
    fig.legend(handles=[handle(l, m, f) for l, _, _, m, f in COUNTING], fontsize=TICK, frameon=False,
               loc="lower left", bbox_to_anchor=(0.015, 0.01), ncol=1, handletextpad=0.5, borderaxespad=0,
               labelspacing=0.3)
    if synthetic:
        stamp(fig)
    save(fig, dest, "fig_cash_pay_draft")
    return pd.DataFrame(drawn)


# ----------------------------------------------------------------------
# figure: Table 1 by employer size (lane 61, part A)
# ----------------------------------------------------------------------

def figure_size(src: Path, dest: Path, synthetic: bool) -> pd.DataFrame:
    R = pd.read_csv(src / "cash_pay_and_size.csv")
    fig, axes = plt.subplots(1, 2, figsize=(TEXTWIDTH_IN, 3.6), sharex=True, sharey=True)
    LEFT, RIGHT = 0.235, 0.985
    drawn = []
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
                drawn.append({"panel": title.replace("\n", " "), "row": rowlab.replace("\n", " "),
                              "series": size, "coef": c, "se": s, "ci_lo": c - Z * s, "ci_hi": c + Z * s})
        dress(ax, [r[0] for r in rows], title, ax is axes[0])
    # The two size classes hold very different numbers of employers, so the legend says how many
    # (read from the export: the number of employers in the fit).
    n_emp = {size: R.loc[(R["spec"] == "A") & (R["size"] == size), "n_firms"].max() for size, *_ in SIZES}
    fig.legend(handles=[handle(f"{l} ({int(n_emp[s]):,} employers)" if pd.notna(n_emp[s]) else l, m, f)
                        for s, l, m, f in SIZES],
               fontsize=TICK, frameon=False, loc="lower left", bbox_to_anchor=(0.015, 0.01), ncol=1,
               handletextpad=0.5, borderaxespad=0, labelspacing=0.3)
    fig.subplots_adjust(left=LEFT, right=RIGHT, top=0.86, bottom=0.37, wspace=0.14)
    fig.text((LEFT + RIGHT) / 2, 0.235, COEF_LABEL, ha="center", fontsize=TEXT)
    if synthetic:
        stamp(fig)
    save(fig, dest, "fig_size_draft")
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
    save(fig, dest, "fig_destinations_draft")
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
    save(fig, dest, "fig_destination_paths_all_bands_draft")
    return pd.DataFrame(paths)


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
    # The two lanes finish hours apart. Each figure is drawn as soon as the files it reads are
    # filed; a figure whose files are missing is named and left undrawn.
    LANE61, LANE62 = ["cash_pay_and_size.csv"], ["dest_did.csv", "dest_cohorts.csv", "dest_cells.csv"]
    for name, make, needs in (("fig_cash_pay_draft", figure_cash_pay, LANE61),
                              ("fig_size_draft", figure_size, LANE61),
                              ("fig_destinations_draft", figure_destinations, LANE62),
                              ("fig_destination_paths_all_bands_draft", figure_destination_paths, LANE62)):
        absent = [f for f in needs if not (src / f).exists()]
        if absent:
            print(f"{name}: NOT DRAWN, not yet in {src}: {', '.join(absent)}")
            continue
        t = make(src, dest, synthetic)
        t.to_csv(dest / f"{name}_numbers.csv", index=False)
        print(f"{name}: {len(t)} numbers drawn from {src}")


if __name__ == "__main__":
    main()
