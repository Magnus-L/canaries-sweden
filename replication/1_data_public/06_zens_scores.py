#!/usr/bin/env python3
"""
l69_zens_scores.py -- monetary-policy sensitivity by Swedish three-digit
occupation, from the occupation-level impulse responses the authors of Zens,
Böck and Zörner (2020, JEDC 119, 103989) shared with us on 2 December 2026.

WHY. Reviewer 1 (EL67898R1) asks for a predetermined measure of monetary-policy
sensitivity "estimated from historical or external evidence that allows for
transmission lags", aggregated on the 2019 workforce like our exposure score.
Zens et al. estimate, on US data 1978-2019, how the unemployment rate of 32
occupation groups responds to a monetary tightening, quarter by quarter.
Brynjolfsson, Chandar and Chen use it as their interest-rate control.

THE SCORE, FIXED BEFORE ANY ESTIMATE IS SEEN
  primary   zens_chol_cum8: the cumulative response over the first two years
            (the sum of the median responses h = 0 to 8) under the Cholesky
            identification. This is the choice of Brynjolfsson et al.
            ("the 2-year cumulative impulse response function identified via
            Cholesky decomposition"). The responses are of the CHANGE in the
            unemployment rate, so their sum is the rise in the rate after two
            years. Higher = unemployment in the occupation rises more after a
            tightening = more rate-sensitive.
  robustness zens_chol_cum12 (the same over three years, h = 0 to 12: the
            source reports adjustment lasting three years or more, so a
            longer horizon is the informative variation), zens_sign_cum8
            (sign restrictions, two years; ranks the groups almost
            identically) and zens_chol_max (the peak response).
  WHAT THE SUM IS. The file holds responses of the CHANGE in the
            unemployment rate, so the sum to horizon h is the response of
            the rate's LEVEL at h, not unemployment accumulated over time.
            The sum of posterior medians is an index built from medians,
            not the posterior median of the cumulated response. UNITS
            (answered by Maximilian Böck, 7 Dec 2026): the responses are
            percentage-point deviations of each group's unemployment rate,
            so zens_chol_cum8 is the rise in the rate, in percentage points,
            two years after a tightening. The estimates are now also public
            on Böck's website.
A Swedish occupation takes the weighted mean of the groups it corresponds to
(weights from l67_zens_crosswalk.py). The three military codes have no US
counterpart and get no score.

KNOWN LIMITS (stated in the paper): US, 32 broad groups, unemployment not
employment, ages 15 to 64 pooled, shocks before 2020.

SOURCE. The authors shared the occupation-level responses with us on 2
December 2026 and posted the same files publicly a few days later (URL below;
the two files are byte-identical to the copies the score was built from).
This script downloads them into data/raw/zens/ (not shipped: please obtain
them from the authors' page and cite their paper) and writes to
output/results/zens_scores/.

RUN:  python 1_data_public/06_zens_scores.py
"""
import hashlib
import importlib.util
import sys
import re
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import config  # noqa: E402

# The authors' public release of the estimates (Maximilian Böck's site, posted
# December 2026), downloaded once and checked against the copies the score was
# built from on 2 December 2026.
URL = "https://mboeck11.github.io/data/ZensBoeckZoerner_MPexposure.zip"
SRC = config.RAW / "zens"
SHA = {"fig5-occupation-level-mp-exposure-chol.csv":
       "3d2a614b50dc0ea3fb2be391984bfd95eb5aaee6c07d337a458494a76d777189",
       "fig6-occupation-level-mp-exposure-sign.csv":
       "5ecbba90f1d18ea57e3c433d76f8414a6be9ac620f179c1d2af557787c5e93c1"}
OUT = config.RESULTS / "zens_scores"
# The file MONA read (script 110 pins its SHA-256) ships in 3_register_mona/
# inputs/. This script rebuilds it and checks that the contents agree; the
# bytes cannot, since a .dta file carries the time it was written.
SHIPPED = config.PACKAGE / "3_register_mona" / "inputs" / "zens_ssyk3.dta"
UPLOAD = OUT / "zens_ssyk3_rebuilt.dta"


def fetch() -> None:
    """Download and unpack the authors' archive if the two files are absent,
    then verify both against the pinned hashes."""
    import io
    import urllib.request
    import zipfile
    SRC.mkdir(parents=True, exist_ok=True)
    if not all((SRC / f).is_file() for f in SHA):
        with urllib.request.urlopen(URL, timeout=60) as r:
            z = zipfile.ZipFile(io.BytesIO(r.read()))
        for f in SHA:
            (SRC / f).write_bytes(z.read(f))
    for f, h in SHA.items():
        got = hashlib.sha256((SRC / f).read_bytes()).hexdigest()
        if got != h:
            raise RuntimeError(f"{f}: SHA-256 {got} is not the pinned {h}")
FILES = {"chol": "fig5-occupation-level-mp-exposure-chol.csv",
         "sign": "fig6-occupation-level-mp-exposure-sign.csv"}
HORIZON = 8                      # two years, in quarters
HORIZON_LONG = 12                # three years: the source reports adjustment
                                 # lasting three years or more

spec = importlib.util.spec_from_file_location("l67", HERE / "05_zens_crosswalk.py")
l67 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(l67)

# The authors' row labels against Table A1's names. Written out, not matched
# by position alone: a silently shifted row would give every occupation its
# neighbour's sensitivity.
LABELS = {
    "administrative support various": 1, "agriculture fishery": 2, "art professional": 3,
    "building maintenance services": 4, "child care services": 5, "construction trades": 6,
    "education professional": 7, "extractive": 8, "finance management related": 9,
    "food prep services": 10, "hairdresser services": 11, "health tech support": 12,
    "healthcare support services": 13, "housekeeping cleaning services": 14,
    "machine operators": 15, "management": 16, "management related other": 17,
    "mechanics repairers": 18, "medical professional": 19, "misc personal care services": 20,
    "precision production": 21, "professional speciality other": 22, "protective services": 23,
    "purchasing management related": 24, "recreational services": 25, "sales occupation": 26,
    "science professional": 27, "science tech support": 28, "social science professional": 29,
    "tech professional": 30, "tech support other": 31, "transport material moving": 32,
}


def read(kind: str) -> pd.DataFrame:
    d = pd.read_csv(SRC / FILES[kind])
    d = d.rename(columns={d.columns[0]: "label"})
    d["label"] = d["label"].str.replace(r"^UNRATE\s+", "", regex=True).str.strip()
    d["zens_group"] = d["label"].map(LABELS)
    if d["zens_group"].isna().any() or sorted(d["zens_group"]) != list(range(1, 33)):
        raise RuntimeError(f"{kind}: the row labels do not match the 32 groups: "
                           f"{d.loc[d.zens_group.isna(), 'label'].tolist()}")
    hs = [c for c in d.columns if re.fullmatch(r"h=\d+", c)]
    if hs != [f"h={k}" for k in range(25)]:
        raise RuntimeError(f"{kind}: horizons are {hs[:3]}..{hs[-1]}, not h=0..h=24")
    return d.set_index("zens_group")[hs].sort_index()


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    fetch()
    names = {n: name for n, name, _ in l67.ZENS_GROUPS}
    chol, sign = read("chol"), read("sign")
    cum = [f"h={k}" for k in range(HORIZON + 1)]
    cum_long = [f"h={k}" for k in range(HORIZON_LONG + 1)]
    g = pd.DataFrame({"zens_name": pd.Series(names),
                      "zens_chol_cum8": chol[cum].sum(axis=1),
                      "zens_chol_cum12": chol[cum_long].sum(axis=1),
                      "zens_sign_cum8": sign[cum].sum(axis=1),
                      "zens_chol_max": chol.max(axis=1)})
    g.index.name = "zens_group"
    g.to_csv(OUT / "zens_groups.csv")

    if not (l67.OUT / "zens_ssyk3_shares.csv").exists():
        l67.build()
    s = None
    for col in ("zens_chol_cum8", "zens_chol_cum12", "zens_sign_cum8", "zens_chol_max"):
        x = l67.apply_scores(g[col].to_dict()).rename(columns={"sensitivity": col})
        s = x if s is None else s.merge(x, on="ssyk3")
    s["ssyk3"] = s["ssyk3"].astype(str).str.zfill(3)
    s = s.sort_values("ssyk3").reset_index(drop=True)
    s.to_csv(OUT / "zens_ssyk3.csv", index=False)
    s.to_stata(UPLOAD, write_index=False, version=118)
    sha = hashlib.sha256(SHIPPED.read_bytes()).hexdigest()
    shipped = pd.read_stata(SHIPPED)
    rebuilt = pd.read_stata(UPLOAD)
    pd.testing.assert_frame_equal(shipped, rebuilt, check_exact=True)
    print(f"rebuilt score identical in content to {SHIPPED.name} ({len(s)} rows)")

    # how it relates to our exposure score, at the three-digit level
    cov = pd.read_csv(l67.OUT / "zens_ssyk3_coverage.csv", dtype={"ssyk3": str})
    d = pd.read_csv(config.RAW / "daioe_ssyk2012.csv", sep="\t", dtype=str)
    L = ["ZENS ET AL. (2020) SENSITIVITY BY SSYK 2012 THREE-DIGIT", "=" * 62, "",
         f"{len(s)} occupations scored; file MONA read: {SHIPPED.name}", f"SHA-256 {sha}", "",
         "Groups, primary score (cumulative two-year response, Cholesky), high to low:"]
    for r in g.sort_values("zens_chol_cum8", ascending=False).itertuples():
        L.append(f"  {r.zens_name:<30} {r.zens_chol_cum8:+.3f}   sign {r.zens_sign_cum8:+.3f}   "
                 f"peak {r.zens_chol_max:+.3f}")
    L += ["", f"Rank correlation across the 32 groups, Cholesky against sign restrictions: "
          f"{g['zens_chol_cum8'].rank().corr(g['zens_sign_cum8'].rank()):.2f}",
          f"Cholesky cumulative against Cholesky peak: "
          f"{g['zens_chol_cum8'].rank().corr(g['zens_chol_max'].rank()):.2f}",
          f"Two-year against three-year cumulative (Cholesky): "
          f"{g['zens_chol_cum8'].rank().corr(g['zens_chol_cum12'].rank()):.2f}; "
          f"against the additional response in year three: "
          f"{g['zens_chol_cum8'].rank().corr((g['zens_chol_cum12'] - g['zens_chol_cum8']).rank()):.2f}"]
    m = s.merge(cov[["ssyk3", "emp_2018"]], on="ssyk3", how="left")
    L += ["", "Largest Swedish occupations (2018 employment) and their score:"]
    for r in m.sort_values("emp_2018", ascending=False).head(12).itertuples():
        L.append(f"  {r.ssyk3}  {int(r.emp_2018):>8,}  {r.zens_chol_cum8:+.3f}")
    L += ["", f"DAIOE file columns available locally: {list(d.columns)[:8]}",
          "The correlation with the employer exposure score is computed in MONA (script 110, part M),",
          "where the 2019 workforce is."]
    (OUT / "summary.txt").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))


if __name__ == "__main__":
    main()
