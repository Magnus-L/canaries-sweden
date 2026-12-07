#!/usr/bin/env python3
"""
l67_zens_crosswalk.py -- map the 32 occupation groups of Zens, Böck and Zörner
(2020, JEDC 119, 103989) to SSYK 2012 three-digit occupations.

WHY. Reviewer 1 (EL67898R1) asks for a predetermined measure of monetary-policy
sensitivity. Zens et al. estimate how unemployment in 32 US occupation groups
responds to a monetary shock; Brynjolfsson, Chandar and Chen use it as their
interest-rate control. Their groups are ranges of occ1990dd codes (their Table
A1). Our employers are scored from SSYK 2012 three-digit occupations, so we need
the share of each SSYK three-digit occupation that falls in each Zens group.

ECONOMIC READING. A Swedish occupation inherits the rate sensitivity of the US
occupation groups it corresponds to. Where a Swedish occupation spans several
groups, it gets their weighted mean. This is a coarse proxy (32 groups, US,
unemployment, all ages) and the paper says so.

CHAIN (the lab's standard route; never join SSYK and ISCO on the raw code):
  Zens group  <- occ1990dd range                (their Table A1, typed below)
  occ1990dd   <- O*NET-SOC                      (Webb 2020 replication file)
  O*NET-SOC   -> SOC 2010, six digits           (drop the two-digit suffix)
  SOC 2010    -> ISCO-08, four digits           (BLS, lab canonical file)
  ISCO-08     -> SSYK 2012, four digits         (SCB key, lab canonical file)
  SSYK 2012   -> three digits                   (first three characters)

WEIGHTS. Each occ1990dd occupation carries its 2010 US labour supply (Webb's
lswt2010). That weight is split equally over its O*NET-SOC codes, then equally
over each SOC's ISCO targets, then equally over each ISCO's SSYK targets (the
house rule for one-to-many links). Summing by (SSYK three-digit, Zens group)
and normalising within the SSYK occupation gives shares that sum to one.

OUTPUT (revision/output/zens_crosswalk/):
  zens_groups_occ1990dd.csv    each occ1990dd code, its Zens group and Webb's weight (rebuilt locally, not shipped: it carries Webb's weights)
  zens_ssyk3_shares.csv        long: ssyk3, zens_group, share
  zens_ssyk3_coverage.csv      per ssyk3: number of groups, top group, top share
  zens_ssyk3_score_TEMPLATE.csv  ssyk3 with an empty `sensitivity` column, filled
                               by apply_scores() once the authors' numbers arrive

RUN:  python3 revision/local/l67_zens_crosswalk.py
"""
import os
import sys
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import config  # noqa: E402

# The shares this script builds ship in data/raw/zens_crosswalk/, so the score
# (06) can be rebuilt without Webb's files. Rebuilding the shares needs Webb's
# two files (his data page asks users to register; they are not redistributed
# here): put them in data/raw/webb/ or point CANARIES_WEBB_DIR at them.
OUT = config.RAW / "zens_crosswalk"
WEBB = Path(os.environ.get("CANARIES_WEBB_DIR", config.RAW / "webb"))
WEBB_XW = WEBB / "webb_onet_to_occ1990dd.csv"
WEBB_WT = WEBB / "webb_exposure_by_occ1990dd_lswt2010.csv"
XW = config.RAW / "crosswalks_zens"          # BLS SOC-ISCO and SCB SSYK-ISCO keys
SOC_ISCO = XW / "soc2010_to_isco08.csv"
SSYK_ISCO = XW / "ssyk2012_isco08.csv"
SSYK_CODES = XW / "ssyk2012_codes.csv"

# Zens et al. (2020), Table A1: group number, name, occ1990dd ranges (inclusive).
ZENS_GROUPS = [
    (1, "Administrative support", [(303, 389)]),
    (2, "Agriculture & fishery", [(473, 498)]),
    (3, "Art professional", [(185, 194)]),
    (4, "Building maintenance", [(448, 455)]),
    (5, "Child care services", [(468, 468)]),
    (6, "Construction trades", [(558, 599)]),
    (7, "Education professional", [(154, 165)]),
    (8, "Extractive", [(614, 617)]),
    (9, "Finance management related", [(23, 25)]),
    (10, "Food preparation services", [(433, 444)]),
    (11, "Hairdresser services", [(457, 458)]),
    (12, "Health tech support", [(203, 208)]),
    (13, "Healthcare support", [(445, 447)]),
    (14, "Housekeeping & cleaning", [(405, 408)]),   # printed "405, 408"
    (15, "Machine operator", [(703, 799)]),
    (16, "Management", [(4, 22)]),
    (17, "Management related", [(26, 27), (34, 37)]),
    (18, "Mechanics & repairers", [(503, 549)]),
    (19, "Medical professional", [(83, 106)]),
    (20, "Personal care services", [(469, 472)]),
    (21, "Precision production", [(628, 699)]),
    (22, "Professional speciality", [(173, 184), (195, 199)]),
    (23, "Protective services", [(415, 427)]),
    (24, "Purchasing", [(28, 29), (33, 33)]),
    (25, "Recreational services", [(459, 467)]),
    (26, "Sales force", [(243, 283)]),
    (27, "Science professional", [(64, 79)]),
    (28, "Science tech support", [(218, 218), (223, 225)]),
    (29, "Social science professional", [(166, 169)]),
    (30, "Tech professional", [(43, 59)]),
    (31, "Tech support", [(214, 214), (217, 217), (226, 229), (233, 235)]),
    (32, "Transportation", [(803, 889)]),
]


def zens_group_of(code: int):
    """Return (number, name) of the Zens group holding an occ1990dd code, else None."""
    for num, name, ranges in ZENS_GROUPS:
        if any(lo <= code <= hi for lo, hi in ranges):
            return num, name
    return None


def build() -> dict:
    OUT.mkdir(parents=True, exist_ok=True)

    # --- 1. occ1990dd -> Zens group, with US labour-supply weights -------------
    wt = pd.read_csv(WEBB_WT)
    wt["occ1990dd"] = wt["occ1990dd"].astype(float).astype(int)
    grp = wt["occ1990dd"].map(zens_group_of)
    wt["zens_group"] = grp.map(lambda g: g[0] if g else pd.NA)
    wt["zens_name"] = grp.map(lambda g: g[1] if g else pd.NA)
    unassigned = wt[wt.zens_group.isna()]
    wt[["occ1990dd", "occ1990dd_title", "lswt2010", "zens_group", "zens_name"]].to_csv(
        OUT / "zens_groups_occ1990dd.csv", index=False)

    # --- 2. occ1990dd -> O*NET-SOC -> SOC 2010 --------------------------------
    xw = pd.read_csv(WEBB_XW, dtype=str)
    xw["occ1990dd"] = xw["occ1990dd"].astype(float).astype(int)
    xw["soc2010"] = xw["onetsoccode"].str[:7]
    xw = xw[["occ1990dd", "soc2010"]].drop_duplicates()
    d = wt.dropna(subset=["zens_group"]).merge(xw, on="occ1990dd", how="left")
    no_soc = d[d.soc2010.isna()].occ1990dd.nunique()
    d = d.dropna(subset=["soc2010"])
    # split each occ1990dd weight equally over its SOC codes
    d["w"] = d["lswt2010"] / d.groupby("occ1990dd")["soc2010"].transform("nunique")

    # --- 3. SOC 2010 -> ISCO-08 (BLS) -----------------------------------------
    si = pd.read_csv(SOC_ISCO, dtype=str).rename(columns={"SOC2010": "soc2010", "ISCO08": "isco08"})
    d = d.merge(si, on="soc2010", how="left")
    lost_soc_w = d.loc[d.isco08.isna(), "w"].sum()
    d = d.dropna(subset=["isco08"])
    d["w"] = d["w"] / d.groupby(["occ1990dd", "soc2010"])["isco08"].transform("nunique")

    # --- 4. ISCO-08 -> SSYK 2012 (SCB) ----------------------------------------
    ss = pd.read_csv(SSYK_ISCO, dtype=str)[["ssyk2012", "isco08"]].drop_duplicates()
    d = d.merge(ss, on="isco08", how="left")
    lost_isco_w = d.loc[d.ssyk2012.isna(), "w"].sum()
    d = d.dropna(subset=["ssyk2012"])
    d["w"] = d["w"] / d.groupby(["occ1990dd", "soc2010", "isco08"])["ssyk2012"].transform("nunique")
    d["ssyk3"] = d["ssyk2012"].str[:3]

    # --- 5. shares within each SSYK three-digit occupation ---------------------
    sh = d.groupby(["ssyk3", "zens_group", "zens_name"], as_index=False)["w"].sum()
    sh["share"] = sh["w"] / sh.groupby("ssyk3")["w"].transform("sum")
    sh = sh.drop(columns="w").sort_values(["ssyk3", "share"], ascending=[True, False])
    sh.to_csv(OUT / "zens_ssyk3_shares.csv", index=False)

    # --- 6. coverage: which SSYK three-digit occupations got a mapping ---------
    codes = pd.read_csv(SSYK_CODES, dtype=str)
    codes["ssyk3"] = codes["ssyk2012"].str[:3]
    emp = codes.assign(emp=pd.to_numeric(codes["emp_2018"], errors="coerce")).groupby("ssyk3")["emp"].sum()
    top = sh.groupby("ssyk3").first().rename(columns={"zens_name": "top_group", "share": "top_share"})
    cov = pd.DataFrame({"emp_2018": emp}).join(top[["top_group", "top_share"]]).join(
        sh.groupby("ssyk3")["zens_group"].nunique().rename("n_groups"))
    cov["mapped"] = cov["top_group"].notna()
    cov.reset_index().to_csv(OUT / "zens_ssyk3_coverage.csv", index=False)
    cov.reset_index()[["ssyk3"]].assign(sensitivity="").to_csv(
        OUT / "zens_ssyk3_score_TEMPLATE.csv", index=False)

    return dict(
        n_occ1990dd=len(wt), n_unassigned=len(unassigned),
        w_unassigned=unassigned.lswt2010.sum() / wt.lswt2010.sum(),
        unassigned_titles=unassigned.occ1990dd_title.tolist(),
        occ_without_soc=no_soc, lost_soc_share=lost_soc_w / wt.lswt2010.sum(),
        lost_isco_share=lost_isco_w / wt.lswt2010.sum(),
        n_ssyk3=len(cov), n_mapped=int(cov.mapped.sum()),
        emp_mapped=cov.loc[cov.mapped, "emp_2018"].sum() / cov.emp_2018.sum(),
        unmapped=cov.index[~cov.mapped].tolist(),
        groups_reached=sh.zens_group.nunique(),
        median_top_share=cov.top_share.median(),
        share_sum_ok=bool((sh.groupby("ssyk3").share.sum().sub(1).abs() < 1e-9).all()),
    )


def apply_scores(scores: dict) -> pd.DataFrame:
    """
    Turn the authors' numbers into an SSYK three-digit sensitivity score.

    scores: {zens_group_number: sensitivity}, e.g. the two-year cumulative
    response under the Cholesky identification (the choice Brynjolfsson et al.
    make). Returns ssyk3, sensitivity = sum over groups of share x score.
    All 32 groups must be supplied: a missing group would silently shrink the
    score of every Swedish occupation that draws on it.
    """
    missing = {g for g, _, _ in ZENS_GROUPS} - set(scores)
    if missing:
        raise ValueError(f"scores missing for Zens groups {sorted(missing)}")
    sh = pd.read_csv(OUT / "zens_ssyk3_shares.csv", dtype={"ssyk3": str})
    sh["sensitivity"] = sh["share"] * sh["zens_group"].map(scores)
    return sh.groupby("ssyk3", as_index=False)["sensitivity"].sum()


if __name__ == "__main__":
    if not (WEBB_XW.is_file() and WEBB_WT.is_file()):
        print(f"Webb's files are not in {WEBB}: the shipped shares in {OUT} are used "
              "as they are (see the docstring for how to rebuild them).")
        raise SystemExit(0)
    r = build()
    for k, v in r.items():
        print(f"{k:>20}: {v}")
