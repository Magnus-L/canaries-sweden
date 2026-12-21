#!/usr/bin/env python3
"""
07_eloundou_score.py: the GPT-exposure rating of Eloundou et al. (2024) by
Swedish occupation (SSYK 2012, four digits), from the authors' published
occupation file.

WHY THIS SCRIPT EXISTS (21 December 2026)
The authors rate US occupations in the O*NET-SOC 2019 taxonomy, whose
six-digit codes are those of the 2018 Standard Occupational Classification
(SOC). The crosswalk to ISCO-08 that the US Bureau of Labor Statistics (BLS)
publishes starts from the 2010 SOC. The first two submissions matched the
2018 codes to the 2010 list as they stood. A code that the 2018 revision
changed then finds no partner and its rating is lost: 112 of the 798 rated
six-digit codes, among them every computer occupation (15-12xx in 2018,
15-11xx in 2010). In Swedish codes, no software or ICT occupation
(SSYK 2511 to 2519, 3511 to 3515), no physician (2211 to 2219) and no
personal-care occupation (53xx) had a rating.

THE ROUTE, FOUR AVERAGING STEPS
  1. O*NET-SOC 2019 occupation -> 2018 SOC code: drop the two-digit suffix
     and average the detailed occupations that share a six-digit code.
  2. 2018 SOC -> 2010 SOC: the official BLS crosswalk between the two
     classifications. A 2010 code takes the unweighted mean of the 2018
     codes it corresponds to. THIS IS THE STEP THAT WAS MISSING.
  3. 2010 SOC -> ISCO-08: the BLS crosswalk; mean within ISCO-08 code.
  4. ISCO-08 -> SSYK 2012: Statistics Sweden's key; mean within SSYK code.
Every mean is unweighted, as in the first two submissions, so that step 2
is the only thing that changes. The rating is the authors' beta as rated
by GPT-4 (dv_rating_beta): the share of an occupation's tasks a large
language model alone can speed up, plus half of those that need further
software.

WHAT IT WRITES
  3_register_mona/inputs/eloundou_ssyk4_v2.dta   the file the register
      scripts and 2_postings/20 read: ssyk4, eloundou_score,
      eloundou_quartile (1 to 4), high_exposure_eloundou (score above its
      75th percentile across the scored codes, each counting once).
  output/results/eloundou_score/eloundou_ssyk4_v2.csv   the same, as text.
  output/results/eloundou_score/summary.txt   what step 2 changes: US
      codes recovered, Swedish codes gained, movement in the top quartile.
The file of the first two submissions, eloundou_ssyk4.dta (394 codes),
stays in the package unchanged: the register exports of September to
December 2026 were computed from it.

CHECKS (the script stops if one fails)
  a. Both downloaded sources have their pinned SHA-256.
  b. Without step 2 the route reproduces eloundou_ssyk4.dta exactly, score
     and flag, on all 394 codes. So the only difference between the two
     files is step 2.
  c. With step 2, software developers (SSYK 2512) are scored and in the
     top quartile, and no code scored before loses its score.
  d. If eloundou_ssyk4_v2.dta already exists its contents must equal what
     this run builds (a .dta file carries the time it was written, so the
     bytes cannot be compared).

SOURCES
  Eloundou, Manning, Mishkin and Rock (2024), occ_level.csv,
  https://github.com/openai/GPTs-are-GPTs (MIT licence).
  US Bureau of Labor Statistics, crosswalk between the 2010 SOC and the
  2018 SOC (soc_2010_to_2018_crosswalk.xlsx, dated November 2017, from the
  SOC pages of www.bls.gov; US government work, public domain). The file
  ships in data/raw/ and is not downloaded: BLS refuses requests that do
  not identify the sender.

RUN:  python 1_data_public/07_eloundou_score.py
RUNTIME  seconds
"""
import hashlib
import sys
import urllib.request
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import config  # noqa: E402

RATINGS = config.RAW / "eloundou_occ_level.csv"
RATINGS_URL = "https://raw.githubusercontent.com/openai/GPTs-are-GPTs/main/data/occ_level.csv"
RATINGS_SHA = "40c74f53de40aec91c0017d80690cbba915f83a8bb414bcf2f884692f1749acb"
SOC_10_18 = config.RAW / "soc_2010_to_2018_crosswalk.xlsx"
SOC_10_18_SHA = "f3a847561562d3e5a30eb848f2902a5f7b02e9c48b3d7f2cc8879899fbc242a7"
RATING = "dv_rating_beta"

INPUTS = config.PACKAGE / "3_register_mona" / "inputs"
FIRST = INPUTS / "eloundou_ssyk4.dta"          # first two submissions, 394 codes
SECOND = INPUTS / "eloundou_ssyk4_v2.dta"      # with step 2
OUT = config.RESULTS / "eloundou_score"


def fetch(path: Path, url: str | None, sha: str) -> None:
    """Download a source if it is absent and has an address, then check it
    against its pinned hash."""
    if not path.is_file():
        if url is None:
            raise SystemExit(f"  {path.name} is not in {path.parent}; it ships with the package")
        with urllib.request.urlopen(url, timeout=60) as r:
            path.write_bytes(r.read())
    got = hashlib.sha256(path.read_bytes()).hexdigest()
    if got != sha:
        raise SystemExit(f"  {path.name}: SHA-256 {got} is not the pinned {sha}")


# ----------------------------------------------------------------------
# the three keys
# ----------------------------------------------------------------------

def soc2010_to_soc2018() -> pd.DataFrame:
    """The BLS key between the 2010 and the 2018 SOC, one row per pair. The
    header row is found by its text, not its position, so a preamble of a
    different length cannot shift the columns unnoticed."""
    raw = pd.read_excel(SOC_10_18, header=None, dtype=str)
    head = [i for i in range(len(raw))
            if raw.iloc[i].astype(str).str.strip().eq("2010 SOC Code").any()]
    if len(head) != 1:
        raise SystemExit(f"  {SOC_10_18.name}: {len(head)} header rows, expected one")
    names = raw.iloc[head[0]].astype(str).str.strip().tolist()
    x = raw.iloc[head[0] + 1:].copy()
    x.columns = names
    x = x.rename(columns={"2010 SOC Code": "soc2010", "2018 SOC Code": "soc2018"})
    x = x[["soc2010", "soc2018"]].dropna()
    for c in ("soc2010", "soc2018"):
        x[c] = x[c].str.strip()
        if not x[c].str.fullmatch(r"\d{2}-\d{4}").all():
            raise SystemExit(f"  {SOC_10_18.name}: column {c} holds something that is not a SOC code")
    return x.drop_duplicates()


def soc2010_to_isco08() -> pd.DataFrame:
    """The BLS key from the 2010 SOC to ISCO-08, one row per pair."""
    x = pd.read_excel(config.BLS_SOC_ISCO_XLS, sheet_name="2010 SOC to ISCO-08",
                      header=6, dtype=str)
    x.columns = [c.strip() for c in x.columns]
    x = x.rename(columns={"2010 SOC Code": "soc2010", "ISCO-08 Code": "isco08"})
    x = x[["soc2010", "isco08"]].dropna()
    x["soc2010"] = x["soc2010"].str.strip()
    x["isco08"] = x["isco08"].str.strip().str.zfill(4)
    return x.drop_duplicates()


def ssyk_to_isco08() -> pd.DataFrame:
    """Statistics Sweden's key from SSYK 2012 to ISCO-08. One SSYK code can
    list several ISCO-08 codes in one cell, separated by commas."""
    x = pd.read_excel(config.SCB_SSYK_ISCO_XLSX, sheet_name="Nyckel", header=3)
    x = x.iloc[:, [0, 2]].copy()
    x.columns = ["ssyk4", "isco08"]
    x = x.dropna()
    x["ssyk4"] = x["ssyk4"].astype(str).str.strip().str.zfill(4)
    x = x.assign(isco08=x["isco08"].astype(str).str.split(r",\s*")).explode("isco08")
    x["isco08"] = x["isco08"].str.strip().str.zfill(4)
    return x[x["isco08"].str.fullmatch(r"\d{4}")].drop_duplicates()


# ----------------------------------------------------------------------
# the route
# ----------------------------------------------------------------------

def to_ssyk(by_soc2010: pd.Series) -> pd.Series:
    """Steps 3 and 4: a rating by 2010 SOC code carried to ISCO-08 and on to
    SSYK 2012, taking the unweighted mean at each step."""
    isco = (soc2010_to_isco08()
            .merge(by_soc2010.rename("r"), left_on="soc2010", right_index=True)
            .groupby("isco08")["r"].mean())
    return (ssyk_to_isco08()
            .merge(isco.rename("r"), left_on="isco08", right_index=True)
            .groupby("ssyk4")["r"].mean())


def frame(score: pd.Series) -> pd.DataFrame:
    """The layout of the input file: score, quartile and top-quartile flag."""
    d = score.rename("eloundou_score").reset_index().sort_values("ssyk4").reset_index(drop=True)
    q = d["eloundou_score"].quantile([0.25, 0.50, 0.75]).tolist()
    d["eloundou_quartile"] = 1 + sum((d["eloundou_score"] > c).astype(int) for c in q)
    d["high_exposure_eloundou"] = (d["eloundou_score"] > q[2]).astype(int)
    d["ssyk4"] = d["ssyk4"].astype(int)
    return d.astype({"ssyk4": "int32", "eloundou_quartile": "int32",
                     "high_exposure_eloundou": "int32"})


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    fetch(RATINGS, RATINGS_URL, RATINGS_SHA)
    fetch(SOC_10_18, None, SOC_10_18_SHA)

    # Step 1: the rating by six-digit 2018 SOC code.
    e = pd.read_csv(RATINGS)
    e["soc2018"] = e["O*NET-SOC Code"].str.replace(r"\.\d+$", "", regex=True)
    by18 = e.groupby("soc2018")[RATING].mean()

    # Step 2: carried to the 2010 SOC through the BLS key.
    key = soc2010_to_soc2018()
    by10 = (key.merge(by18.rename("r"), left_on="soc2018", right_index=True)
            .groupby("soc2010")["r"].mean())

    first = frame(to_ssyk(by18))       # the 2018 codes read as if they were 2010 codes
    second = frame(to_ssyk(by10))

    # Check b: without step 2, the file of the first two submissions.
    shipped = pd.read_stata(FIRST)
    if len(first) != len(shipped) or not (first["ssyk4"] == shipped["ssyk4"]).all() \
            or (first["eloundou_score"] - shipped["eloundou_score"]).abs().max() > 1e-12 \
            or not (first["high_exposure_eloundou"] == shipped["high_exposure_eloundou"]).all() \
            or not (first["eloundou_quartile"] == shipped["eloundou_quartile"]).all():
        raise SystemExit(f"  without step 2 the route does not reproduce {FIRST.name}")
    print(f"  without step 2 the route reproduces {FIRST.name}: {len(first)} codes, score, quartile and flag")

    # Check c: nothing lost, the IT occupations gained.
    s1 = set(first["ssyk4"])
    s2 = set(second["ssyk4"])
    if not s1 <= s2:
        raise SystemExit(f"  codes scored before but not now: {sorted(s1 - s2)}")
    dev = second[second["ssyk4"] == 2512]
    if len(dev) != 1 or int(dev["high_exposure_eloundou"].iloc[0]) != 1:
        raise SystemExit("  software developers (SSYK 2512) are not in the top quartile")

    # Check d, then write.
    if SECOND.is_file():
        pd.testing.assert_frame_equal(pd.read_stata(SECOND), second, check_exact=False, rtol=0, atol=1e-12)
        print(f"  {SECOND.name} exists and equals this build ({len(second)} codes)")
    else:
        second.to_stata(SECOND, write_index=False, version=118)
        print(f"  wrote {SECOND.name} ({len(second)} codes)")
    second.to_csv(OUT / "eloundou_ssyk4_v2.csv", index=False)

    # What step 2 changes.
    codes10 = set(soc2010_to_isco08()["soc2010"])
    lost = sorted(set(by18.index) - codes10)
    in_key = set(key["soc2018"])
    gained = sorted(s2 - s1)
    both = first.merge(second, on="ssyk4", suffixes=("_1", "_2"))
    top1 = set(first.loc[first.high_exposure_eloundou == 1, "ssyk4"])
    top2 = set(second.loc[second.high_exposure_eloundou == 1, "ssyk4"])
    rank2 = second["eloundou_score"].rank(ascending=False, method="min").astype(int)
    L = ["THE ELOUNDOU ET AL. (2024) RATING BY SSYK 2012 OCCUPATION", "=" * 62, "",
         f"Rated US occupations: {len(e)} in O*NET-SOC 2019, {len(by18)} six-digit 2018 SOC codes.",
         f"Read as 2010 codes (first two submissions): {len(by18) - len(lost)} found in the BLS key to ISCO-08, "
         f"{len(lost)} not ({len(lost) / len(by18):.1%}).",
         f"  mean rating of those found {by18.drop(lost).mean():.3f}, of those not found {by18.loc[lost].mean():.3f}",
         f"Through the BLS 2010-2018 key: {len(set(by18.index) & in_key)} of the {len(by18)} rated codes are in the key; "
         f"{len(by10)} 2010 codes take a rating.",
         f"  rated codes absent from the key: {sorted(set(by18.index) - in_key)}", "",
         f"SSYK codes scored: {len(first)} before, {len(second)} now; gained {len(gained)}:",
         "  " + " ".join(f"{c:04d}" for c in gained), "",
         f"On the {len(both)} codes scored both ways: correlation "
         f"{both.eloundou_score_1.corr(both.eloundou_score_2):.3f}, rank correlation "
         f"{both.eloundou_score_1.rank().corr(both.eloundou_score_2.rank()):.3f}; "
         f"{int(((both.eloundou_score_1 - both.eloundou_score_2).abs() > 0.01).sum())} move by more than 0.01.",
         f"Top quartile: {len(top1)} codes before, {len(top2)} now; {len(top1 & top2)} in both; "
         f"{len(top1 - top2)} leave; {len(top2 - top1)} enter:",
         "  enter: " + " ".join(f"{c:04d}" for c in sorted(top2 - top1)),
         "  leave: " + " ".join(f"{c:04d}" for c in sorted(top1 - top2)), "",
         "Software and ICT occupations, score and rank among the scored codes:"]
    for r, k in zip(second.itertuples(), rank2):
        if 2511 <= r.ssyk4 <= 2519 or 3511 <= r.ssyk4 <= 3515:
            L.append(f"  {r.ssyk4}  {r.eloundou_score:.3f}  rank {k} of {len(second)}")
    L += ["", f"SHA-256 of {SECOND.name}: {hashlib.sha256(SECOND.read_bytes()).hexdigest()}"]
    (OUT / "summary.txt").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))


if __name__ == "__main__":
    main()
