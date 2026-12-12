#!/usr/bin/env python3
"""
112_destinations.py -- lane 43: where do young workers at exposed employers
                       go, and do young women go somewhere different?

======================================================================
  RUNS IN MONA, through run_lane43.py. SQL: one base pull (September of
  2019 to 2024), one outcome pull (March of the next year) and one study
  pull (LISA Individ, StudMed) per year, cached as D_*.parquet so a late
  failure loses nothing. A schema check runs FIRST and stops the job in a
  minute if a column is not where the script expects it. No R. One fit
  per destination (linear probability, statsmodels). About 30-60 min.
======================================================================

WHY
The paper finds the relative decline among the young concentrated on young
women at exposed employers, and offers three readings it cannot test:
exposed occupations, fixed-term contracts that are not renewed, and moves
from work into study, "which payroll records do not observe". LISA records
student aid (StudMed), so the third can be observed, and the destinations
of the young who leave show whether young women are reallocated to other
employers or leave employment.

DESIGN, FIXED BEFORE THE RUN (do not add outcomes after seeing results)
  Base: persons aged 22-25 (calendar year minus birth year, the paper's
  rule) with a payroll record in September of year t, t = 2019..2024; the
  main employer is the one paying the most cash that month; the person is
  kept if the main employer is in the headline panel (110's employers).
  Group: top quartile of exposure (fq == 4) or rest.
  Destination, March of t+1 (half a year later), mutually exclusive:
    same      any record at the base employer
    other_top main new employer scored, top quartile
    other_rest main new employer scored, other quartiles
    other_unsc main new employer not scored (e.g. founded after 2019)
    none_study no payroll record, student aid in t+1 (StudMed > 0)
    none_other no payroll record, no student aid
  (t+1 >= 2024: LISA ends in 2023, so the last two merge into none.)
  Also: study_any, student aid in t+1 whatever the destination.
  Pre: t = 2020, 2021 (Mar 2022 is the last month before the rate rise).
  Post: t = 2023, 2024 (Sep 2023 -> Mar 2025), the moves that reach into the
  paper's later window. t = 2022 (Sep 2022 -> Mar 2023, across the launch)
  is reported in the shares, not used in the payroll estimates.
  Study outcomes (LISA ends in 2023) can only be read for t = 2022, so their
  triple difference uses post = 2022: it tests moves into study around the
  launch, NOT in the later window, and must be reported that way.
  March 2025 is a PRELIMINARY payroll month, not corrected for personnummer
  changes (SCB technical report, p. 13): a person who moves from a
  coordination number to a permanent personnummer gets a new id and would
  look like a leaver. The link rate (share of the base found again) is
  reported for every year so that loss is visible, and 2024 is dropped, with
  a FAILED line, only if its rate is under half that of earlier years.
  t = 2019 (into the pandemic year) is reported, not used in the estimate.
  ONE NUMBER PER DESTINATION: the triple difference female x top x post in a
  linear probability model with every lower-order term, standard errors
  clustered by base employer.

GATE
The person-employer pairs at ages 22-25 at headline employers in September
of each base year must reproduce the L_counts cache (same rule, distinct
persons per employer, month and band) within 0.1 per cent.

EXPORT (output_112\\): 112_summary.txt, destinations_shares.csv,
destinations_did.csv. Every row sums over thousands of persons and at
least five employers; no identifier leaves the script.

    python 112_destinations.py
"""

import gc
import os
import sys
import time
import traceback
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import mona_common as mc  # noqa: E402

OUT = HERE / os.environ.get("CANARIES_112_OUT", "output_112")
OUT.mkdir(exist_ok=True)
CACHE = mc.CACHE_DIR
BASE_YEARS = (2019, 2020, 2021, 2022, 2023, 2024)
PRE, POST = (2020, 2021), (2023, 2024)
STUDY_POST = (2022,)
LISA_LAST = 2023
MONTH = "09"          # base: September of t
OUT_MONTH = "03"      # outcome: March of t+1 (no summer jobs at either end)
LINK_FLOOR = 0.5      # a year whose follow-up link rate is under half the earlier mean is dropped
AGE_LO, AGE_HI = 22, 25
FLOOR_EMP, FLOOR_PERS = 5, 50
DEST = ["same", "other_top", "other_rest", "other_unsc", "none_study", "none_other"]
DEST_LAST = ["same", "other_top", "other_rest", "other_unsc", "none"]
DID_OUTCOMES = ["left", "other_top", "other_rest", "other_unsc", "none", "none_study",
                "study_any"]
B_COLS = ["person_id", "employer_id", "pay", "female"]
O_COLS = ["person_id", "employer_id", "pay"]
S_COLS = ["person_id", "studmed"]

NOTES: list = []
FAILURES: list = []
LINK: dict = {}
DROPPED: list = []
DONE: list = []
SUMMARY: dict = {}
T0 = time.time()


def _mod(fname: str, name: str):
    import importlib.util
    spec = importlib.util.spec_from_file_location(name, HERE / fname)
    m = importlib.util.module_from_spec(spec)
    sys.modules[name] = m
    spec.loader.exec_module(m)
    return m


def open_conn():
    """The driver string fails on the batch servers with IM002 (driver not
    found); the P1207 DSN works there (daioe-extensions m01, 2 Nov 2026).
    Try the driver string first, fall back to the DSN, and log the route."""
    try:
        conn = mc.connect()
        NOTES.append("SQL connection: driver string")
        return conn
    except Exception as e:  # noqa: BLE001
        if "IM002" not in str(e):
            raise
        import pyodbc
        conn = pyodbc.connect("DSN=P1207")
        conn.timeout = 3600
        NOTES.append("SQL connection: DSN=P1207 (driver string gave IM002)")
        return conn


def agi(year: int, month: str = MONTH) -> str:
    suffix = "_def" if year < 2025 else "_prel"
    return f"dbo.Arb_AGIIndivid{year}{month}{suffix}"


DEMO = """
    LEFT JOIN dbo.Individ_2023 a ON agi.P1207_LOPNR_PERSONNR = a.P1207_LopNr_PersonNr
    LEFT JOIN dbo.Individ_2021 b ON agi.P1207_LOPNR_PERSONNR = b.P1207_LopNr_PersonNr
    LEFT JOIN dbo.Individ_2019 c ON agi.P1207_LOPNR_PERSONNR = c.P1207_LopNr_PersonNr"""
FODELSE = ("COALESCE(TRY_CAST(a.FodelseAr AS INT), TRY_CAST(b.FodelseAr AS INT), "
           "TRY_CAST(c.FodelseAr AS INT))")
KON = "LTRIM(RTRIM(COALESCE(a.Kon, b.Kon, c.Kon)))"


def base_cte(t: int) -> str:
    """Persons aged 22-25 with a September record in year t, with sex: the
    joins and the birth-year rule of script 67."""
    return f"""base AS (
        SELECT agi.P1207_LOPNR_PERSONNR AS person_id,
               agi.P1207_LOPNR_PEORGNR AS employer_id,
               COALESCE(TRY_CAST(agi.KONTANT_ERSATTNING_ULAG_AG AS BIGINT), 0) AS pay,
               CASE WHEN {KON} = '2' THEN 1 ELSE 0 END AS female
        FROM {agi(t)} agi {DEMO}
        WHERE {t} - {FODELSE} BETWEEN {AGE_LO} AND {AGE_HI}
          AND agi.P1207_LOPNR_PEORGNR IS NOT NULL
          AND {KON} IN ('1', '2'))"""


def q_base(t: int, conn) -> pd.DataFrame:
    return pd.read_sql(f"WITH {base_cte(t)} SELECT person_id, employer_id, pay, female FROM base",
                       conn)


def q_outcome(t: int, conn) -> pd.DataFrame:
    """Every March t+1 record of the persons in the base of t (t+1 = 2025 is
    a preliminary month: its person ids are tested by the link rate)."""
    q = f"""WITH {base_cte(t)},
        p AS (SELECT DISTINCT person_id FROM base)
    SELECT o.P1207_LOPNR_PERSONNR AS person_id, o.P1207_LOPNR_PEORGNR AS employer_id,
           COALESCE(TRY_CAST(o.KONTANT_ERSATTNING_ULAG_AG AS BIGINT), 0) AS pay
    FROM {agi(t + 1, OUT_MONTH)} o JOIN p ON o.P1207_LOPNR_PERSONNR = p.person_id
    WHERE o.P1207_LOPNR_PEORGNR IS NOT NULL"""
    return pd.read_sql(q, conn)


def q_study(t: int, conn) -> pd.DataFrame:
    """Student aid in year t+1 (LISA Individ), for the persons in the base."""
    q = f"""WITH {base_cte(t)},
        p AS (SELECT DISTINCT person_id FROM base)
    SELECT i.P1207_LopNr_PersonNr AS person_id,
           COALESCE(TRY_CAST(i.StudMed AS BIGINT), 0) AS studmed
    FROM dbo.Individ_{t + 1} i JOIN p ON i.P1207_LopNr_PersonNr = p.person_id"""
    return pd.read_sql(q, conn)


def schema_check(conn) -> None:
    """The probe: every table and column the pulls use, read with TOP 0. A
    missing name stops the job in seconds and says which."""
    checks = []
    cols = "P1207_LOPNR_PERSONNR, P1207_LOPNR_PEORGNR, KONTANT_ERSATTNING_ULAG_AG"
    for y in BASE_YEARS:
        checks.append((agi(y), cols))
        checks.append((agi(y + 1, OUT_MONTH), cols))
    for y in (2019, 2021, 2023):
        checks.append((f"dbo.Individ_{y}", "P1207_LopNr_PersonNr, FodelseAr, Kon"))
    for y in range(min(BASE_YEARS) + 1, LISA_LAST + 1):
        checks.append((f"dbo.Individ_{y}", "P1207_LopNr_PersonNr, StudMed"))
    bad = []
    for tbl, cols in checks:
        try:
            pd.read_sql(f"SELECT TOP 0 {cols} FROM {tbl}", conn)
        except Exception as ex:
            bad.append(f"{tbl} ({cols}): {type(ex).__name__}: {str(ex)[:160]}")
    (OUT / "112_schema_check.txt").write_text(
        "\n".join([f"{len(checks)} table checks"] + (bad or ["all present"])) + "\n",
        encoding="utf-8")
    if bad:
        raise RuntimeError("schema check failed: " + " | ".join(bad))
    print(f"  schema check: {len(checks)} tables, all columns present")


def pulled(kind: str, t: int, fn, cols, conn_box) -> pd.DataFrame:
    f = CACHE / f"D_{kind}_{t}.parquet"
    c = mc.read_cache(f, require=cols) if mc.cache_ok(f) else None
    if c is not None:
        return c[cols]
    if not conn_box:
        conn_box.append(open_conn())
    s = time.time()
    c = fn(t, conn_box[0])
    for col in cols:
        # ZF: type coercion of a count or key, not a panel fill: the key is filtered IS NOT NULL or n > 0 and a null count means no record on this row.
        c[col] = pd.to_numeric(c[col], errors="coerce").fillna(0).astype("int64")
    mc.write_cache(c[cols], f)
    print(f"  {kind} {t}: {len(c):,} rows in {(time.time() - s) / 60:.1f} min, cached")
    return c[cols]


# ----------------------------------------------------------------------
# employers, groups, gate
# ----------------------------------------------------------------------

def employers_and_groups():
    """110's headline employers (via 111) and the exposure quartile of every
    scored employer (for the new employer of a mover)."""
    s110 = _mod("110_second_round.py", "s110_for_112")
    s110.OUT, s110.CACHE = OUT, CACHE
    s110.inventory()
    s82, s61, s67, s78, l47, l70, j47 = s110.load_modules()
    expo = s82.build_exposure(l47, l70, j47, audit=False)["exposure"]
    counts = s110.load_counts("L_counts", list(s110.EARLY_YEARS) + list(s61.PANEL_YEARS),
                              s110.COUNT_COLS)
    if counts is None:
        raise RuntimeError("L_counts_2019-2025 unreadable")
    counts21 = s110.clip_window(counts)
    counts21 = counts21[counts21["year_month"].astype(str) >= s61.PANEL_FROM]
    skel = s61.build_skeleton(counts21, s110.BAND, j47)
    employers = set(s78.with_exposure(skel, expo)["employer_id"].unique())
    del skel, counts21, counts
    gc.collect()
    fq_all = expo.set_index("employer_id")["fq"]
    fq_head = fq_all[fq_all.index.isin(employers)]
    # the gate reads the SEX counts: 67's rule, which like the pulls here
    # keeps only persons with a recorded sex
    sexc = s110.load_counts("L_counts_sex", list(BASE_YEARS), s110.SEX_COLS)
    if sexc is None:
        raise RuntimeError(f"L_counts_sex_{min(BASE_YEARS)}-{max(BASE_YEARS)} unreadable")
    sexc = sexc[sexc["year_month"].astype(str).str.slice(5, 7) == MONTH]
    print(f"  headline employers: {len(fq_head):,} ({int((fq_head == 4).sum()):,} top); "
          f"scored employers: {len(fq_all):,}")
    return fq_head, fq_all, sexc


def gate_line(t: int, base: pd.DataFrame, fq_head: pd.Series, counts: pd.DataFrame) -> tuple:
    ym = f"{t}-{MONTH}"
    c = counts[(counts["year_month"].astype(str) == ym)
               & (counts["age_group"].astype(str) == f"{AGE_LO}-{AGE_HI}")
               & counts["employer_id"].isin(fq_head.index)]["n_emp"].sum()
    b = base[base["employer_id"].isin(fq_head.index)][["person_id", "employer_id"]] \
        .drop_duplicates().shape[0]
    rel = abs(b - c) / max(c, 1)
    return rel, f"{t}: pairs {b:,} vs cache {int(c):,} (gap {rel:.5f})"


# ----------------------------------------------------------------------
# destinations
# ----------------------------------------------------------------------

def main_job(df: pd.DataFrame) -> pd.DataFrame:
    """One row per person: the employer paying the most cash (ties: lowest id)."""
    return (df.sort_values(["person_id", "pay", "employer_id"], ascending=[True, False, True])
            .drop_duplicates("person_id"))


def destinations(t, base, out, study, fq_head, fq_all) -> pd.DataFrame:
    b = main_job(base)
    b = b[b["employer_id"].isin(fq_head.index)].copy()
    b["top"] = (b["employer_id"].map(fq_head) == 4).astype(int)
    same = out.merge(b[["person_id", "employer_id"]], on=["person_id", "employer_id"])
    b["is_same"] = b["person_id"].isin(set(same["person_id"]))
    o = main_job(out[out["person_id"].isin(b.loc[~b["is_same"], "person_id"])])
    newq = o.set_index("person_id")["employer_id"].map(fq_all)
    b["new_fq"] = b["person_id"].map(newq)
    b["has_job"] = b["person_id"].isin(set(out["person_id"]))
    sm = study.groupby("person_id")["studmed"].max() if study is not None else None
    # ZF: persons in the cohort: the zero is the stated outcome (not at a top employer, no prior student aid, not employed), not a missing value.
    b["study_any"] = (b["person_id"].map(sm).fillna(0) > 0).astype(float) if sm is not None else np.nan
    d = np.select(
        [b["is_same"], b["has_job"] & (b["new_fq"] == 4), b["has_job"] & b["new_fq"].notna(),
         b["has_job"]],
        ["same", "other_top", "other_rest", "other_unsc"], default="none")
    if sm is not None:
        d = np.where((d == "none") & (b["study_any"] > 0), "none_study",
                     np.where(d == "none", "none_other", d))
    b["dest"] = d
    b["t"] = t
    return b[["person_id", "employer_id", "female", "top", "t", "dest", "study_any"]]


def shares(p: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for (t, f, top), g in p.groupby(["t", "female", "top"]):
        r = {"base_year": t, "transition": f"Sep {t} -> Mar {t + 1}",
             "sex": "women" if f else "men", "group": "top" if top else "rest",
             "n_persons": len(g), "n_employers": g["employer_id"].nunique()}
        observed = g["study_any"].notna().all()
        for k in DEST + ["none"]:
            if k in ("none_study", "none_other") and not observed:
                r[f"share_{k}"] = np.nan          # LISA ends in 2023: unobserved, not zero
            elif k == "none":
                r[f"share_{k}"] = float(g["dest"].isin(["none", "none_study", "none_other"]).mean())
            else:
                r[f"share_{k}"] = float((g["dest"] == k).mean())
        r["share_study_any"] = float(g["study_any"].mean()) if observed else np.nan
        rows.append(r)
    s = pd.DataFrame(rows)
    small = (s["n_employers"] < FLOOR_EMP) | (s["n_persons"] < FLOOR_PERS)
    s.loc[small, [c for c in s.columns if c.startswith("share_")] + ["n_persons", "n_employers"]] = np.nan
    if small.any():
        NOTES.append(f"{int(small.sum())} share rows under the floor blanked")
    # a share times n_persons gives a count: blank any destination cell of 1-4 persons
    blanked = 0
    for c in [c for c in s.columns if c.startswith("share_")]:
        k = (s[c] * s["n_persons"]).round()
        thin = k.notna() & (k > 0) & (k < 5)
        s.loc[thin, c] = np.nan
        blanked += int(thin.sum())
    if blanked:
        NOTES.append(f"{blanked} destination cells of 1-4 persons blanked")
    return s


def did(p: pd.DataFrame) -> pd.DataFrame:
    """The triple difference female x top x post, one LPM per outcome."""
    import statsmodels.formula.api as smf
    rows = []
    for y in DID_OUTCOMES:
        if y in ("none_study", "study_any"):
            post = STUDY_POST
        else:
            post = tuple(t for t in POST if t not in DROPPED)
        d = p[p["t"].isin(PRE + post)].copy()
        d["post"] = d["t"].isin(post).astype(int)
        if y == "left":
            d["y"] = (d["dest"] != "same").astype(float)
        elif y == "none":
            d["y"] = d["dest"].isin(["none", "none_study", "none_other"]).astype(float)
        elif y == "study_any":
            d["y"] = d["study_any"].astype(float)
        else:
            d["y"] = (d["dest"] == y).astype(float)
        m = smf.ols("y ~ female * top * post", data=d).fit(
            cov_type="cluster", cov_kwds={"groups": d["employer_id"].astype("int64")})
        k = "female:top:post"
        rows.append({"outcome": y, "coef": float(m.params[k]), "se": float(m.bse[k]),
                     "post_years": ",".join(map(str, post)), "pre_years": ",".join(map(str, PRE)),
                     "n_persons": int(m.nobs), "n_employers": int(d["employer_id"].nunique()),
                     "mean_outcome_pre": float(d.loc[d["post"] == 0, "y"].mean())})
        print(f"  DiD {y:<11} {rows[-1]['coef']:+.4f} ({rows[-1]['se']:.4f})")
    return pd.DataFrame(rows)


# ----------------------------------------------------------------------
# summary
# ----------------------------------------------------------------------

def write_summary() -> None:
    L = ["112: DESTINATIONS OF YOUNG WORKERS (22-25), BY SEX AND EXPOSURE (lane 43)",
         "=" * 72, "", f"Parts finished: {' '.join(DONE) or 'none yet'}",
         f"Minutes so far: {(time.time() - T0) / 60:.1f}", ""]
    if "gate" in SUMMARY:
        L += ["GATE (validates the SQL pull: person-employer pairs at headline employers vs L_counts_sex, September; the analysis keeps persons whose MAIN job is there):"] + \
             [f"  {x}" for x in SUMMARY["gate"]] + [""]
    if LINK:
        L += ["LINK RATE (share of the base with a payroll record anywhere half a year",
              "later; March 2025 is a preliminary month, so this tests its ids):"] + \
             [f"  Sep {t} -> Mar {t + 1}: {v:.3f}" + ("  DROPPED" if t in DROPPED else "")
              for t, v in sorted(LINK.items())] + [""]
    if "did" in SUMMARY:
        L += ["THE NUMBERS: women x top x post, linear probability, SE by base employer",
              f"  pre {PRE}, post {tuple(t for t in POST if t not in DROPPED)} for payroll outcomes;",
              f"  study outcomes (none_study, study_any): post {STUDY_POST}, i.e. around the launch,",
              "  not the later window"]
        for _, r in SUMMARY["did"].iterrows():
            L.append(f"  {r['outcome']:<11} {r['coef']:+.4f} ({r['se']:.4f})   "
                     f"pre-period mean {r['mean_outcome_pre']:.3f}")
        L += [""]
    if "shares" in SUMMARY:
        s = SUMMARY["shares"]
        L += ["SHARES, Sep t -> Mar t+1 (same / other employer / no payroll record; study_any):"]
        for _, r in s.sort_values(["base_year", "sex", "group"]).iterrows():
            oth = r["share_other_top"] + r["share_other_rest"] + r["share_other_unsc"]
            L.append(f"  {int(r['base_year'])} {r['sex']:<5} {r['group']:<4} "
                     f"same {r['share_same']:.3f}  other {oth:.3f}  none {r['share_none']:.3f}  "
                     f"study_any {r['share_study_any']:.3f}  (n {r['n_persons']:,.0f})")
        L += ["", "HOW TO READ IT",
              "  'left' > 0: young women at exposed employers leave more often than the",
              "  design predicts. Where they go: other_* (reallocated to another employer),",
              "  none_study (out of payroll and into study, observed to 2023), none (out of",
              "  payroll). study_any > 0: more young women at exposed employers study,",
              "  whatever their job. A negative 'left' with no other movement means young",
              "  women STAY more, so the stock fall comes from fewer entrants (not tested here).", ""]
    if NOTES:
        L += ["NOTES:"] + [f"  {n}" for n in NOTES] + [""]
    fails = list(FAILURES)
    if "finished" not in SUMMARY:
        fails.append("run not finished (if the job has stopped, it was killed)")
    L += ["FAILED: " + ("; ".join(fails) if fails else "none")]
    (OUT / "112_summary.txt").write_text("\n".join(L) + "\n", encoding="utf-8")


def main() -> int:
    global T0
    T0 = time.time()
    mc.Tee(OUT / "112_log.txt")
    print("=" * 70)
    print(f"112: DESTINATIONS -> {OUT.name}")
    print("=" * 70)
    write_summary()
    rc, conn_box = 0, []
    try:
        conn_box.append(open_conn())
        schema_check(conn_box[0])
        DONE.append("schema")
        write_summary()
        fq_head, fq_all, counts = employers_and_groups()
        DONE.append("employers")
        parts, gates = [], []
        for t in BASE_YEARS:
            base = pulled("base", t, q_base, B_COLS, conn_box)
            rel, line = gate_line(t, base, fq_head, counts)
            gates.append(line)
            print("  gate " + line)
            if rel > 0.001:
                FAILURES.append(f"gate {t}: base pairs miss the L_counts cache by {rel:.4f}")
            out = pulled("out", t, q_outcome, O_COLS, conn_box)
            study = pulled("study", t, q_study, S_COLS, conn_box) if t + 1 <= LISA_LAST else None
            d = destinations(t, base, out, study, fq_head, fq_all)
            LINK[t] = float((d["dest"] != "none").mean() if study is None
                            else (~d["dest"].isin(["none_study", "none_other"])).mean())
            print(f"  link {t}: {LINK[t]:.3f} of the base found in March {t + 1}")
            parts.append(d)
            del base, out, study
            gc.collect()
        del counts
        SUMMARY["gate"] = gates
        DONE.append("pull")
        p = pd.concat(parts, ignore_index=True)
        earlier = [LINK[t] for t in LINK if t + 1 < 2025]
        for t in [t for t in LINK if t + 1 >= 2025]:
            if earlier and LINK[t] < LINK_FLOOR * float(np.mean(earlier)):
                p = p[p["t"] != t]
                DROPPED.append(t)
                FAILURES.append(f"base {t}: only {LINK[t]:.3f} of persons found in the "
                                f"preliminary month (earlier years {np.mean(earlier):.3f}); "
                                "person ids do not link, year dropped from shares and estimates")
        s = shares(p)
        s.to_csv(OUT / "destinations_shares.csv", index=False)
        SUMMARY["shares"] = s
        DONE.append("shares")
        write_summary()
        dd = did(p)
        dd.to_csv(OUT / "destinations_did.csv", index=False)
        SUMMARY["did"] = dd
        DONE.append("did")
        SUMMARY["finished"] = True
    except BaseException as ex:
        print(f"FAILED: {type(ex).__name__}: {ex}")
        traceback.print_exc()
        FAILURES.append(f"{type(ex).__name__}: {str(ex)[:200]}")
        rc = 1
    for c in conn_box:
        try:
            c.close()
        except Exception:
            pass
    write_summary()
    print(f"112 finished in {(time.time() - T0) / 60:.1f} min, rc={rc}")
    return rc


if __name__ == "__main__":
    sys.exit(main())
