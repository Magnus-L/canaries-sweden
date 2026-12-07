"""Spotlight occupations: why young women and not young men (EL67898R1, ML 5 Dec 2026).

An illustration, not an estimate. From published statistics only (no MONA):
  * Statistics Sweden's occupational register 2024 (YREG54BAS; the response l40 saved), by
    four-digit SSYK, age band and sex;
  * the DAIOE generative-AI percentile and top quartile (revision/upload/daioe_quartiles.dta,
    the file every register script scores from);
  * Platsbanken advertisements by four-digit SSYK and month (data/processed/postings_ssyk4_monthly.csv).

The point it illustrates: among young workers, the exposed occupations women hold are more often
office support (customer service, office assistants and secretaries, receptionists, accounting
assistants), while men's are more often professional (software development, engineering); and
advertisements for those office-support occupations fell by about half from 2022 to 2024-25,
more than advertising as a whole. National counts, not inside employers, and the posting fall
also contains the rate rise: the paper reports it as a picture of the mechanism, never as a test.

Writes canaries-sweden-paper/tables/tableA_spotlight.tex and prints the shares the text quotes.
    python3 revision/local/l73_spotlight_occupations.py
"""
import importlib.util
import sys
from pathlib import Path

import pandas as pd

LOCAL = Path(__file__).resolve().parent
sys.path.insert(0, str(LOCAL.parent))
import config  # noqa: E402
TAB = config.TABLES
_s = importlib.util.spec_from_file_location("l40", LOCAL / "02_occupation_mix_by_sex.py")
l40 = importlib.util.module_from_spec(_s)
_s.loader.exec_module(l40)

SPOT = [("4222", "Customer service"), ("4119", "Office assistants and secretaries"),
        ("4225", "Office receptionists"), ("4111", "Accounting assistants"),
        ("2512", "Software developers"), ("2143", "Electrical engineers")]


def main() -> None:
    e = l40.load()
    d = pd.read_stata(config.PACKAGE / "3_register_mona" / "inputs" / "daioe_quartiles.dta")
    d["ssyk4"] = d.ssyk4.astype(str).str.zfill(4)
    x = e.merge(d[["ssyk4", "pctl_rank_genai", "high_exposure"]], on="ssyk4", how="left")

    # share of each group's exposed (top-quartile) employment that is office support (SSYK major group 4)
    shares = {}
    for age in ("16-24", "25-29"):
        for g in ("women", "men"):
            z = x[(x.age == age) & (x.sex == g) & (x.high_exposure == 1)]
            shares[(age, g)] = z[z.ssyk4.str[0] == "4"].n.sum() / z.n.sum()
            print(f"  {age} {g}: office support is {100 * shares[(age, g)]:.0f}% of exposed employment")

    p = pd.read_csv(config.PROCESSED / "postings_ssyk4_monthly.csv", dtype={"ssyk4": str})
    p["ssyk4"] = p.ssyk4.str.zfill(4)

    def change(codes) -> float:
        q = p[p.ssyk4.isin(codes)]
        a = q[q.year_month.str[:4] == "2022"].n_ads.sum() / 12
        b = q[q.year_month.between("2024-01", "2025-06")].n_ads.sum() / 18
        return 100 * (b / a - 1)

    lines = []
    for code, name in SPOT:
        r = x[x.ssyk4 == code]
        w = {a: r[(r.age == a) & (r.sex == "women")].n.sum() / r[r.age == a].n.sum() for a in ("16-24", "25-29")}
        pct = float(r.pctl_rank_genai.iloc[0])
        lines.append(f"{name} ({code}) & {pct:.0f} & {100 * w['16-24']:.0f} & {100 * w['25-29']:.0f} & ${change([code]):+.0f}$ \\\\".replace("+-", "-"))
    office = [c for c, _ in SPOT[:4]]
    lines.insert(4, f"\\quad the four office-support occupations & & & & ${change(office):+.0f}$ \\\\".replace("+-", "-"))
    lines.insert(5, "\\addlinespace[3pt]")
    lines.append("\\addlinespace[3pt]")
    lines.append(f"All advertisements & & & & ${change(p.ssyk4.unique()):+.0f}$ \\\\".replace("+-", "-"))
    body = ("\\begin{tabular}{@{}lcccc@{}}\n\\toprule\n"
            " & Exposure & \\multicolumn{2}{c}{Women's share, per cent} & Advertisements, \\\\\n"
            "\\cmidrule(lr){3-4}\n"
            " & percentile & ages 16--24 & ages 25--29 & per cent change \\\\\n\\midrule\n"
            + "\n".join(lines) + "\n\\bottomrule\n\\end{tabular}\n")
    (TAB / "tableA_spotlight.tex").write_text(body)
    print("wrote", TAB / "tableA_spotlight.tex")
    print(f"  office-support ads {change(office):+.0f}%, all ads {change(p.ssyk4.unique()):+.0f}%")


if __name__ == "__main__":
    main()
