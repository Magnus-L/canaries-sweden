"""Draft Figures 1 and 2 (and the bounds plot) for the second revision (EL67898R1), for the 7 Dec meeting.

Figure 1 (levels): head counts at the headline panel's employers that were present in
January 2019 (lane 57), each quarter as an index of the same quarter of 2019 (= 100). Indexing on the same quarter removes the
summer-job cycle without smoothing. Four panels: ages 22-25, young women, young men,
ages 31-69; in each, the most exposed employers (top quartile) against the rest.
Purely descriptive: the two lines are not a difference-in-differences estimate.

Figure 2 (estimates): like-quarter contrasts against 2019 from Equation (2) paths.
Left: pooled 22-25 (lane 32, script 86): coef(q) - coef(same quarter of 2019), with the
variance from the full covariance (the omitted 2022Q1 term is zero with no variance).
Right: women minus men at 22-25 (lane 41c, term hyf), contrasts computed on MONA.
Bands are 95 per cent intervals. Vertical lines: first Riksbank rise (2022Q2) and
the public launch of ChatGPT (2022Q4).

Inputs are MONA exports (gitignored); this script holds no numbers and writes only
to revision/output/round4_figures/ (gitignored by round*). Run:
    python revision/local/l71_figures_round4.py
"""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.ticker import MultipleLocator

PACKAGE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PACKAGE))
from config import EXPORTS, EXPORTS_R2, HONESTDID_R2, TABLES, FIGURES  # noqa: E402
L41C = EXPORTS_R2 / "round4_20261204-lane41c"
L57 = EXPORTS_R2 / "round4_20261216-lane57"     # head counts with and without the 2019 entrants
L32 = EXPORTS / "2026-09-23_1234_s86"     # the lane-32 export (script 86), shipped
FIG = FIGURES

RATE_RISE, LAUNCH = "2022Q2", "2022Q4"


def qnum(q: str) -> float:
    """'2023Q3' -> 2023.5, a position on a continuous time axis."""
    return int(q[:4]) + (int(q[-1]) - 1) / 4


def mark_events(ax) -> None:
    # rate-rise label to the left of its line, launch label to the right: they are 2 quarters apart.
    # This is the lab's one event style for the paper's figures: grey dotted line, grey label.
    for q, lab, dx, ha in ((RATE_RISE, "Rate rise", -0.04, "right"), (LAUNCH, "ChatGPT", 0.04, "left")):
        ax.axvline(qnum(q), color="0.6", lw=0.8, ls=":")
        ax.text(qnum(q) + dx, 0.98, lab, transform=ax.get_xaxis_transform(),
                fontsize=7.5, color="0.4", va="top", ha=ha)


def headroom(axes, share: float = 0.13) -> None:
    """Raise each y-axis top so the event labels sit above the data (the 2023Q1 peak ran into
    "ChatGPT"). Axes that share a y-axis are raised once."""
    done = []
    for ax in axes:
        if any(ax.get_shared_y_axes().joined(ax, d) for d in done):
            continue
        lo, hi = ax.get_ylim()
        ax.set_ylim(lo, hi + share * (hi - lo))
        done.append(ax)


# Built at the printed width (elsarticle preprint text width, 390 pt = 5.42 in) so that the
# figure prints at 100 percent and its text at the sizes set here (7.5 to 9 pt).
TEXTWIDTH_IN = 390 / 72


def levels_quarterly_jan19() -> pd.DataFrame:
    """Quarterly head counts on the employers of Table 1 that already had a declared
    worker aged 22 to 69 in January 2019 (98,532 of the 104,217; lane 57, script 122).

    WHY THIS SET. Figure 1 divides each quarter by the same quarter of 2019. An employer
    that first appears later in 2019 (founded during the year, seasonal, or filing late)
    has no workers in the quarters before, so its 2019 base is too low and its arrival
    is counted as growth. Lane 57 measured how far such employers raise the lines. Every
    head-count comparison with 2019 is therefore made on the employers that were there in
    January 2019. (Figure 2 has its own, larger sample, which also starts in January 2019.) The
    export carries both sets; lane 57's gate B showed its all-employer column equal to
    lane 41a's export in every cell."""
    q = pd.read_csv(L57 / "levels_2019entry_quarterly.csv")
    if not (q["gates"] == "all gates pass").all():
        raise RuntimeError("lane 57 export: a gate did not pass, do not draw from it")
    if q[["n_emp_jan19", "n_employers_jan19"]].isna().any().any():
        raise RuntimeError("lane 57 export: a suppressed cell, the index would have a hole")
    return q.rename(columns={"n_emp_jan19": "n_emp"})[["quarter", "band", "group", "gender", "n_emp"]]


def figure_levels() -> pd.DataFrame:
    q = levels_quarterly_jan19()
    q = q[q.group.isin(["top", "rest"])].copy()
    q["qtr"] = q.quarter.str[-2:]
    base = q[q.quarter.str[:4] == "2019"][["band", "group", "gender", "qtr", "n_emp"]]
    q = q.merge(base.rename(columns={"n_emp": "base"}), on=["band", "group", "gender", "qtr"])
    q["index"] = 100 * q.n_emp / q.base
    q = q[q.quarter >= "2020"]               # 2019 is the base: identically 100

    # Layout (Koch, 9 Dec): top row the two age groups, bottom row women and men aged 22-25.
    # The bottom row shares one y-axis so the sexes can be compared at a glance; the top row
    # keeps its own scales because ages 31-69 run to 115 and more.
    panels = [("22-25", "all", "Ages 22-25"), ("31-69", "all", "Ages 31-69"),
              ("22-25", "women", "Women aged 22-25"), ("22-25", "men", "Men aged 22-25")]
    fig, axes = plt.subplots(2, 2, figsize=(TEXTWIDTH_IN, 4.3), sharex=True)
    axes[1, 1].sharey(axes[1, 0])
    for ax, (band, sex, title) in zip(axes.flat, panels):
        for grp, style in (("top", dict(color="black", lw=1.6)),
                           ("rest", dict(color="0.55", lw=1.4, ls="--"))):
            d = q[(q.band == band) & (q.gender == sex) & (q.group == grp)].sort_values("quarter")
            ax.plot(d.quarter.map(qnum), d["index"], **style,
                    label="Most exposed quartile of employers" if grp == "top" else "Other employers")
        ax.axhline(100, color="0.8", lw=0.6)
        mark_events(ax)
        ax.set_title(title, fontsize=9)
        ax.yaxis.set_major_locator(MultipleLocator(4))  # every 4 index points, 100 among them
        ax.tick_params(labelsize=8)
    headroom(axes.flat)
    for ax in axes[:, 0]:
        ax.set_ylabel("Same quarter of 2019 = 100", fontsize=8)
    h, l = axes[0, 0].get_legend_handles_labels()
    fig.legend(h, l, fontsize=8, frameon=False, loc="lower center", ncol=2)
    fig.tight_layout(rect=(0, 0.05, 1, 1))
    fig.savefig(FIG / "fig1_levels_draft.pdf")
    fig.savefig(FIG / "fig1_levels_draft.png", dpi=200)
    plt.close(fig)
    return q


def pooled_contrasts() -> pd.DataFrame:
    p = pd.read_csv(L32 / "occ_route_prepath.csv")
    p = p[p.young_band == "22-25"].set_index("quarter")
    v = pd.read_csv(L32 / "vcov_s78_prepath_22_25.csv", index_col=0)
    name = lambda q: f"pq_{q}_x_high_x_young"
    rows = []
    for q in p.index:
        if q[:4] == "2019":
            continue
        b = "2019" + q[4:]
        w = pd.Series(0.0, index=v.index)
        for x, s in ((q, 1.0), (b, -1.0)):
            if name(x) in w.index:           # 2022Q1 is the omitted term: zero, no variance
                w[name(x)] += s
        c = (0.0 if p.loc[q, "status"] == "reference" else p.loc[q, "coef"]) - p.loc[b, "coef"]
        se = float(np.sqrt(w.values @ v.values @ w.values))
        rows.append({"quarter": q, "coef": c, "se": se})
    return pd.DataFrame(rows).sort_values("quarter")


def figure_paths() -> tuple:
    pooled = pooled_contrasts()
    fem = pd.read_csv(L41C / "female_path_full_vs2019.csv")
    fem = fem[fem.term == "hyf"][["quarter", "coef", "se"]].sort_values("quarter")

    fig, axes = plt.subplots(1, 2, figsize=(TEXTWIDTH_IN, 2.6), sharey=True)
    for ax, d, title in ((axes[0], pooled, "Ages 22-25, most exposed employers"),
                         (axes[1], fem, "Women minus men, ages 22-25")):
        x = d.quarter.map(qnum)
        ax.fill_between(x, d.coef - 1.96 * d.se, d.coef + 1.96 * d.se, color="0.85", lw=0)
        ax.plot(x, d.coef, color="black", lw=1.4, marker="o", ms=2.5)
        ax.axhline(0, color="0.5", lw=0.7)
        mark_events(ax)
        ax.set_title(title, fontsize=8.5)
        ax.tick_params(labelsize=8)
    headroom(axes)
    axes[0].set_ylabel("Log points, against the\nsame quarter of 2019", fontsize=8)
    fig.tight_layout()
    fig.savefig(FIG / "fig2_paths_draft.pdf")
    fig.savefig(FIG / "fig2_paths_draft.png", dpi=200)
    plt.close(fig)
    return pooled, fem


def figure_bounds() -> pd.DataFrame:
    """Rambachan-Roth relative-magnitudes intervals (l70 output) against Mbar, the
    allowed post-period departure from parallel trends as a multiple of the largest
    pre-period movement. Dashed line: the smallest Mbar whose interval includes zero."""
    rm = pd.read_csv(HONESTDID_R2 / "honestdid_rm.csv").drop_duplicates(["series", "Mbar"])
    rm = rm[rm.Mbar <= 1.0]
    fig, axes = plt.subplots(1, 2, figsize=(7.5, 3.0), sharey=True)
    for ax, (ser, title) in zip(axes, (("pooled 22-25", "Ages 22-25, most exposed employers"),
                                       ("women minus men", "Women minus men, ages 22-25"))):
        d = rm[rm.series == ser].sort_values("Mbar")
        ax.fill_between(d.Mbar, d.lb, d.ub, color="0.85", lw=0)
        ax.plot(d.Mbar, d.lb, color="black", lw=1.0)
        ax.plot(d.Mbar, d.ub, color="black", lw=1.0)
        ax.axhline(0, color="0.5", lw=0.7)
        bd = d.breakdown_mbar.iloc[0]
        ax.axvline(bd, color="0.3", lw=0.9, ls="--")
        ax.text(bd + 0.02, 0.04, f"zero included from {bd:.2f}", transform=ax.get_xaxis_transform(),
                fontsize=7, color="0.3")
        ax.set_title(title, fontsize=9)
        ax.set_xlabel(r"$\bar M$", fontsize=9)
        ax.tick_params(labelsize=8)
    axes[0].set_ylabel("Later period against pre-rate-rise months", fontsize=8)
    fig.tight_layout()
    fig.savefig(FIG / "fig3_bounds_draft.pdf")
    fig.savefig(FIG / "fig3_bounds_draft.png", dpi=200)
    plt.close(fig)
    return rm


if __name__ == "__main__":
    FIG.mkdir(exist_ok=True)
    lev = figure_levels()
    pooled, fem = figure_paths()
    figure_bounds()
    # checks against numbers already in the digest (round4-results-digest_2026-12-05.md)
    print("pooled like-quarter, yearly means:")
    print(pooled.assign(y=pooled.quarter.str[:4]).groupby("y").coef.mean().round(3).to_string())
    print("female 2025Q1-Q2:", fem[fem.quarter >= "2025"].round(3).to_string(index=False))
    print("written:", sorted(p.name for p in FIG.iterdir()))
