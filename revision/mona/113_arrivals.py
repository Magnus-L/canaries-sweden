#!/usr/bin/env python3
"""
113_arrivals.py -- lane 44: did fewer young women ARRIVE at exposed employers,
                   and what jobs do young women and men hold there?

======================================================================
  RUNS IN MONA, through run_lane44.py. Reuses 112's September base pulls
  (D_base_*.parquet, already cached by lane 43) and adds one pull per year:
  the March records of the same persons half a year EARLIER (D_prior_*),
  plus one occupation pull from LISA Individ_2022. Schema check first.
  No R. A few linear probability fits. About 5-20 minutes.
======================================================================

WHY
Lane 43 found that young women at exposed employers do not LEAVE more often
after the launch, so the fall in their number there points to fewer
ARRIVALS. This measures that directly, with the same persons, months and
employers as 112. A second part answers the paper's spotlight question
inside the headline employers: are young women there more often in office
support than young men (the national register says so)?

DESIGN, FIXED BEFORE THE RUN (do not add outcomes after seeing results)
  Stock: 112's base. Persons aged 22-25 with a September record in year t,
  t = 2019..2024, main employer (most cash) in the headline panel.
  Arrival: the person had NO record at that employer in March of year t
  (half a year earlier), split by origin:
    from_other  a March record at another employer
    from_none   no March record at all (entry to payroll from school,
                study, unemployment, abroad, or a coordination number)
  Pre: t = 2020, 2021; post: t = 2023, 2024 (the later window), as 112.
  ONE NUMBER PER OUTCOME: the triple difference female x top x post in a
  linear probability model (arrived, from_other, from_none) with every
  lower-order term, standard errors clustered by employer. And the counts:
  mean yearly arrivals by sex and group, pre against post, with the
  difference in log changes (women top minus women rest) minus (men top
  minus men rest). Descriptive.
  Occupations: the 2022 base (September 2022, codes still current), joined
  to Individ_2022's four-digit SSYK. Shares by sex and group: any code; the
  code observed in 2022 itself; office support (major group 4); the four
  spotlight office occupations (4222, 4119, 4225, 4111); software developers
  and electrical engineers (2512, 2143). The code is the person's register
  occupation in November 2022, possibly at another employer.
  Education (ML, 5 Dec, fixed before the run): each person's level at the
  end of the year BEFORE the September stock, Individ_{t-1} (Sun2020Niva_Old;
  2018 names it Sun2000niva_old, same 1-7 scale), so every base year reads
  the same lag and the level is set before the arrival (audit 5 Dec, C).
  Groups: post-secondary (levels 5-7), not (1-4), and unknown (no record or
  no valid level; kept apart, counted, never folded into 'not': audit B).
  The arrival triple difference and the count line are repeated within the
  first two groups, and the occupation table gains the post-secondary share.
  The question: are the missing arrivals young women without a degree, the
  ones who take office first jobs?

GATE
Same as 112: person-employer pairs at headline employers in September of
each base year reproduce L_counts_sex at 22-25 within 0.1 per cent.

EXPORT (output_113\\): 113_summary.txt, arrivals_counts.csv (by education too, unknown kept apart),
arrivals_did.csv, occ_shares.csv. Every row sums over thousands of persons
and at least five employers; cells of 1-4 persons are blanked; no
identifier leaves the script.

    python 113_arrivals.py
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

OUT = HERE / os.environ.get("CANARIES_113_OUT", "output_113")
OUT.mkdir(exist_ok=True)
CACHE = mc.CACHE_DIR
YEARS = (2019, 2020, 2021, 2022, 2023, 2024)
PRE, POST = (2020, 2021), (2023, 2024)
PRIOR_MONTH = "03"     # March of t: half a year before the September stock
OCC_YEAR = 2022
OFFICE4 = ("4222", "4119", "4225", "4111")
ENG = ("2512", "2143")
FLOOR_EMP, FLOOR_PERS = 5, 50
P_COLS = ["person_id", "employer_id", "pay"]
OCC_COLS = ["person_id", "ssyk4", "ssyk_year"]
EDU_COLS = ["person_id", "niva"]
POSTSEC = ("5", "6", "7")
NOPOST = ("1", "2", "3", "4")
DID_OUTCOMES = ["arrived", "from_other", "from_none"]

NOTES: list = []
FAILURES: list = []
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


s112 = _mod("112_destinations.py", "s112_for_113")
s112.OUT = OUT          # 112's helpers (110 inventory) write their side files here
s112.NOTES = NOTES      # its connection note lands in this summary


def q_prior(t: int, conn) -> pd.DataFrame:
    """Every March-t record of the persons in 112's September-t base."""
    q = f"""WITH {s112.base_cte(t)},
        p AS (SELECT DISTINCT person_id FROM base)
    SELECT o.P1207_LOPNR_PERSONNR AS person_id, o.P1207_LOPNR_PEORGNR AS employer_id,
           COALESCE(TRY_CAST(o.KONTANT_ERSATTNING_ULAG_AG AS BIGINT), 0) AS pay
    FROM {s112.agi(t, PRIOR_MONTH)} o JOIN p ON o.P1207_LOPNR_PERSONNR = p.person_id
    WHERE o.P1207_LOPNR_PEORGNR IS NOT NULL"""
    return pd.read_sql(q, conn)


def q_occ(t: int, conn) -> pd.DataFrame:
    """Four-digit SSYK and the year it was observed, Individ_{OCC_YEAR}, for
    the persons in the September-{OCC_YEAR} base. Text codes: kept as text."""
    q = f"""WITH {s112.base_cte(OCC_YEAR)},
        p AS (SELECT DISTINCT person_id FROM base)
    SELECT i.P1207_LopNr_PersonNr AS person_id,
           LTRIM(RTRIM(i.Ssyk4_2012_J16)) AS ssyk4,
           LTRIM(RTRIM(i.SsykAr_J16)) AS ssyk_year
    FROM dbo.Individ_{OCC_YEAR} i JOIN p ON i.P1207_LopNr_PersonNr = p.person_id"""
    return pd.read_sql(q, conn)


def edu_source(t: int) -> tuple:
    """(table, column) holding the one-digit education level at the end of t-1."""
    y = t - 1
    return f"dbo.Individ_{y}", ("Sun2000niva_old" if y <= 2018 else "Sun2020Niva_Old")


def q_edu(t: int, conn) -> pd.DataFrame:
    """Education level at the end of t-1, for the persons in the September-t base."""
    tbl, col = edu_source(t)
    q = f"""WITH {s112.base_cte(t)},
        p AS (SELECT DISTINCT person_id FROM base)
    SELECT i.P1207_LopNr_PersonNr AS person_id,
           LTRIM(RTRIM(i.{col})) AS niva
    FROM {tbl} i JOIN p ON i.P1207_LopNr_PersonNr = p.person_id"""
    return pd.read_sql(q, conn)


def pulled_text(kind: str, t: int, fn, cols, conn_box) -> pd.DataFrame:
    """Like 112's pulled(), for pulls whose non-id columns are text codes."""
    f = CACHE / f"D_{kind}_{t}.parquet"
    c = mc.read_cache(f, require=cols) if mc.cache_ok(f) else None
    if c is not None:
        return c[cols]
    if not conn_box:
        conn_box.append(s112.open_conn())
    c = fn(t, conn_box[0])
    # ZF: type coercion of a count or key, not a panel fill: the key is filtered IS NOT NULL or n > 0 and a null count means no record on this row.
    c["person_id"] = pd.to_numeric(c["person_id"], errors="coerce").fillna(0).astype("int64")
    for col in cols[1:]:
        c[col] = c[col].astype("string").fillna("")
    mc.write_cache(c[cols], f)
    print(f"  {kind} {t}: {len(c):,} rows, cached")
    return c[cols]


def schema_check(conn) -> None:
    checks = []
    cols = "P1207_LOPNR_PERSONNR, P1207_LOPNR_PEORGNR, KONTANT_ERSATTNING_ULAG_AG"
    for y in YEARS:
        checks.append((s112.agi(y), cols))
        checks.append((s112.agi(y, PRIOR_MONTH), cols))
    for y in (2019, 2021, 2023):
        checks.append((f"dbo.Individ_{y}", "P1207_LopNr_PersonNr, FodelseAr, Kon"))
    checks.append((f"dbo.Individ_{OCC_YEAR}", "P1207_LopNr_PersonNr, Ssyk4_2012_J16, SsykAr_J16"))
    for y in YEARS:
        tbl, col = edu_source(y)
        checks.append((tbl, f"P1207_LopNr_PersonNr, {col}"))
    bad = []
    for tbl, c in checks:
        try:
            pd.read_sql(f"SELECT TOP 0 {c} FROM {tbl}", conn)
        except Exception as ex:
            bad.append(f"{tbl} ({c}): {type(ex).__name__}: {str(ex)[:160]}")
    (OUT / "113_schema_check.txt").write_text(
        "\n".join([f"{len(checks)} table checks"] + (bad or ["all present"])) + "\n",
        encoding="utf-8")
    if bad:
        raise RuntimeError("schema check failed: " + " | ".join(bad))
    print(f"  schema check: {len(checks)} tables, all columns present")


def pulled_occ(conn_box) -> pd.DataFrame:
    return pulled_text("occ", OCC_YEAR, q_occ, OCC_COLS, conn_box)


# ----------------------------------------------------------------------
# arrivals
# ----------------------------------------------------------------------

def arrivals(t, base, prior, fq_head, edu) -> pd.DataFrame:
    b = s112.main_job(base)
    b = b[b["employer_id"].isin(fq_head.index)].copy()
    b["top"] = (b["employer_id"].map(fq_head) == 4).astype(int)
    here = prior.merge(b[["person_id", "employer_id"]], on=["person_id", "employer_id"])
    was_here = b["person_id"].isin(set(here["person_id"]))
    had_job = b["person_id"].isin(set(prior["person_id"]))
    b["arrived"] = (~was_here).astype(float)
    b["from_other"] = (~was_here & had_job).astype(float)
    b["from_none"] = (~had_job).astype(float)
    b["t"] = t
    dup = int(edu["person_id"].duplicated().sum())
    if dup:
        NOTES.append(f"education {t}: {dup} duplicated person ids, first row kept")
    lev = b["person_id"].map(edu.drop_duplicates("person_id").set_index("person_id")["niva"]) \
        .astype("string").fillna("")
    b["edu"] = np.select([lev.isin(POSTSEC), lev.isin(NOPOST)], ["postsec", "no_postsec"],
                         default="unknown")
    b["postsec"] = (b["edu"] == "postsec").astype(int)
    NOTES.append(f"education {t}: unknown for {100 * (b['edu'] == 'unknown').mean():.1f}% of the stock "
                 f"(women at top {100 * (b.loc[(b.female == 1) & (b.top == 1), 'edu'] == 'unknown').mean():.1f}%)")
    return b[["person_id", "employer_id", "female", "top", "t", "edu", "postsec",
              "arrived", "from_other", "from_none"]]


def counts(p: pd.DataFrame) -> pd.DataFrame:
    """Counts by education (all, postsec, no_postsec, unknown), year, sex and
    group. Disclosure (audit A): the counts add up (arrived = from_other +
    from_none; stayers = stock - arrived; all = the three education groups),
    so a thin cell could be recovered by subtraction. Any count, or derived
    stayer count, of 1-4 in any education row of a (year, sex, group) blanks
    EVERY count of that (year, sex, group) in every education row."""
    rows = []
    p = pd.concat([p.assign(edu="all"), p])
    for (e, t, f, top), g in p.groupby(["edu", "t", "female", "top"]):
        rows.append({"edu": e, "base_year": t, "sex": "women" if f else "men", "group": "top" if top else "rest",
                     "n_stock": len(g), "n_employers": g["employer_id"].nunique(),
                     "n_arrived": int(g["arrived"].sum()), "n_from_other": int(g["from_other"].sum()),
                     "n_from_none": int(g["from_none"].sum())})
    s = pd.DataFrame(rows)
    num = ["n_stock", "n_employers", "n_arrived", "n_from_other", "n_from_none"]
    s[num] = s[num].astype(float)
    s["_stay"] = s["n_stock"] - s["n_arrived"]
    cnt = ["n_stock", "n_arrived", "n_from_other", "n_from_none", "_stay"]
    allrow = s["edu"] == "all"
    bad = ((s[cnt] > 0) & (s[cnt] < 5)).any(axis=1) \
        | (allrow & ((s["n_employers"] < FLOOR_EMP) | (s["n_stock"] < FLOOR_PERS)))
    keys = s.loc[bad, ["base_year", "sex", "group"]].drop_duplicates()
    hit = s.merge(keys.assign(_hit=1), on=["base_year", "sex", "group"], how="left")["_hit"].eq(1).to_numpy()
    s.loc[hit, num] = np.nan
    if hit.any():
        NOTES.append(f"{int(len(keys))} year-sex-group cells blanked in arrivals_counts (a count of 1-4)")
    return s.drop(columns="_stay")


def count_ddd(s: pd.DataFrame, edu: str = "all") -> dict:
    """Mean yearly arrivals pre and post by sex and group, and the difference
    in log changes, (women top - women rest) - (men top - men rest)."""
    s = s[s["edu"] == edu]
    r = {}
    for sex in ("women", "men"):
        for g in ("top", "rest"):
            d = s[(s["sex"] == sex) & (s["group"] == g)].set_index("base_year")["n_arrived"]
            pre, post = d.reindex(PRE).mean(), d.reindex(POST).mean()
            r[(sex, g)] = (pre, post, float(np.log(post / pre)))
    ddd = (r[("women", "top")][2] - r[("women", "rest")][2]) - (r[("men", "top")][2] - r[("men", "rest")][2])
    return {"cells": r, "ddd": ddd}


def did(p: pd.DataFrame) -> pd.DataFrame:
    import statsmodels.formula.api as smf
    rows = []
    full = p[p["t"].isin(PRE + POST)].copy()
    full["post"] = full["t"].isin(POST).astype(int)
    specs = [(y, "all", full) for y in DID_OUTCOMES] + \
            [("arrived", e, full[full["edu"] == e]) for e in ("postsec", "no_postsec")]
    for y, e, d in specs:
        d = d.copy()
        d["y"] = d[y].astype(float)
        m = smf.ols("y ~ female * top * post", data=d).fit(
            cov_type="cluster", cov_kwds={"groups": d["employer_id"].astype("int64")})
        k = "female:top:post"
        rows.append({"outcome": y, "edu": e, "coef": float(m.params[k]), "se": float(m.bse[k]),
                     "post_years": ",".join(map(str, POST)), "pre_years": ",".join(map(str, PRE)),
                     "n_person_years": int(m.nobs), "n_employers": int(d["employer_id"].nunique()),
                     "mean_outcome_pre": float(d.loc[d["post"] == 0, "y"].mean())})
        print(f"  DiD {y:<10} {e:<10} {rows[-1]['coef']:+.4f} ({rows[-1]['se']:.4f})")
    return pd.DataFrame(rows)


def occ_shares(b: pd.DataFrame, occ: pd.DataFrame) -> pd.DataFrame:
    """b: the OCC_YEAR stock from arrivals() (main job at a headline employer,
    with top and postsec)."""
    b = b.copy()
    dup = int(occ["person_id"].duplicated().sum())
    if dup:
        NOTES.append(f"occupation {OCC_YEAR}: {dup} duplicated person ids, first row kept")
    o = occ.drop_duplicates("person_id").set_index("person_id")
    code = b["person_id"].map(o["ssyk4"]).astype("string").fillna("")
    yr = b["person_id"].map(o["ssyk_year"]).astype("string").fillna("")
    has = code.str.fullmatch(r"\d{4}").fillna(False)
    b["has_code"] = has.astype(float)
    b["code_2022"] = (has & (yr == str(OCC_YEAR))).astype(float)
    b["office"] = (has & code.str.startswith("4")).astype(float)
    b["office4"] = (has & code.isin(OFFICE4)).astype(float)
    b["eng"] = (has & code.isin(ENG)).astype(float)
    rows = []
    for (f, top), g in b.groupby(["female", "top"]):
        n_code = g["has_code"].sum()
        r = {"sex": "women" if f else "men", "group": "top" if top else "rest",
             "n_persons": len(g), "n_employers": g["employer_id"].nunique(),
             "share_has_code": g["has_code"].mean(), "share_code_2022": g["code_2022"].mean(),
             "share_postsec": g["postsec"].mean()}
        for k in ("office", "office4", "eng"):
            r[f"share_{k}"] = g[k].sum() / n_code if n_code else np.nan
        # disclosure (audit A): every share times its denominator is a count, and so is
        # its complement; any of them at 1-4 blanks the whole row's shares
        cnts = [g[c].sum() for c in ("has_code", "code_2022", "postsec")] + \
               [len(g) - g[c].sum() for c in ("has_code", "code_2022", "postsec")] + \
               [g[k].sum() for k in ("office", "office4", "eng")] + \
               [n_code - g[k].sum() for k in ("office", "office4", "eng")]
        if any(0 < c < 5 for c in cnts):
            for c in [c for c in r if c.startswith("share_")]:
                r[c] = np.nan
            NOTES.append(f"occupation row {r['sex']} {r['group']} blanked (a count of 1-4)")
        rows.append(r)
    s = pd.DataFrame(rows)
    small = (s["n_employers"] < FLOOR_EMP) | (s["n_persons"] < FLOOR_PERS)
    s.loc[small, [c for c in s.columns if c.startswith("share_")]] = np.nan
    return s


# ----------------------------------------------------------------------
# summary
# ----------------------------------------------------------------------

def write_summary() -> None:
    L = ["113: ARRIVALS OF YOUNG WORKERS (22-25) AT EXPOSED EMPLOYERS, AND THEIR OCCUPATIONS (lane 44)",
         "=" * 72, "", f"Parts finished: {' '.join(DONE) or 'none yet'}",
         f"Minutes so far: {(time.time() - T0) / 60:.1f}", ""]
    if "gate" in SUMMARY:
        L += ["GATE (person-employer pairs at headline employers vs L_counts_sex, September):"] + \
             [f"  {x}" for x in SUMMARY["gate"]] + [""]
    if "did" in SUMMARY:
        L += ["THE NUMBERS: women x top x post, linear probability, SE by employer",
              f"  share of the September stock that arrived since March; pre {PRE}, post {POST}"]
        for _, r in SUMMARY["did"].iterrows():
            L.append(f"  {r['outcome']:<10} {r['edu']:<10} {r['coef']:+.4f} ({r['se']:.4f})   "
                     f"pre-period mean {r['mean_outcome_pre']:.3f}")
        L += [""]
    if "ddd" in SUMMARY:
        for e, c in SUMMARY["ddd"].items():
            L += [f"ARRIVALS ({e}), mean per year (pre -> post, log change):"]
            for (sex, g), (a, b, lc) in c["cells"].items():
                L.append(f"  {sex:<5} {g:<4} {a:,.0f} -> {b:,.0f}  ({lc:+.3f})")
            L += [f"  difference in log changes, (women top - rest) - (men top - rest): {c['ddd']:+.3f}", ""]
    if "occ" in SUMMARY:
        L += [f"OCCUPATIONS, September {OCC_YEAR} stock at headline employers (Individ_{OCC_YEAR}; "
              "office shares among those with a code):"]
        for _, r in SUMMARY["occ"].iterrows():
            L.append(f"  {r['sex']:<5} {r['group']:<4} code {r['share_has_code']:.3f} "
                     f"(of which observed {OCC_YEAR} {r['share_code_2022']:.3f})  "
                     f"office {r['share_office']:.3f}  four spotlight {r['share_office4']:.3f}  "
                     f"software+el.eng {r['share_eng']:.3f}  post-secondary {r['share_postsec']:.3f}  "
                     f"(n {r['n_persons']:,.0f})")
        L += [""]
    L += ["HOW TO READ IT",
          "  'arrived' < 0: a smaller share of young women at exposed employers is new since",
          "  March, i.e. fewer arrivals relative to the stock (with lane 43: departures did not",
          "  rise). The count line says the same in numbers. from_other / from_none say whether",
          "  the missing arrivals would have come from other employers or from outside payroll.", ""]
    if NOTES:
        L += ["NOTES:"] + [f"  {n}" for n in NOTES] + [""]
    fails = list(FAILURES)
    if "finished" not in SUMMARY:
        fails.append("run not finished (if the job has stopped, it was killed)")
    L += ["FAILED: " + ("; ".join(fails) if fails else "none")]
    (OUT / "113_summary.txt").write_text("\n".join(L) + "\n", encoding="utf-8")


def main() -> int:
    global T0
    T0 = time.time()
    mc.Tee(OUT / "113_log.txt")
    print("=" * 70)
    print(f"113: ARRIVALS -> {OUT.name}")
    print("=" * 70)
    write_summary()
    rc, conn_box = 0, []
    try:
        conn_box.append(s112.open_conn())
        schema_check(conn_box[0])
        DONE.append("schema")
        write_summary()
        fq_head, fq_all, sexc = s112.employers_and_groups()
        DONE.append("employers")
        parts, gates = [], []
        for t in YEARS:
            base = s112.pulled("base", t, s112.q_base, s112.B_COLS, conn_box)
            rel, line = s112.gate_line(t, base, fq_head, sexc)
            gates.append(line)
            print("  gate " + line)
            if rel > 0.001:
                FAILURES.append(f"gate {t}: base pairs miss the L_counts cache by {rel:.4f}")
            prior = s112.pulled("prior", t, q_prior, P_COLS, conn_box)
            edu = pulled_text("edu", t, q_edu, EDU_COLS, conn_box)
            parts.append(arrivals(t, base, prior, fq_head, edu))
            del prior, edu
            gc.collect()
        del sexc
        SUMMARY["gate"] = gates
        DONE.append("pull")
        p = pd.concat(parts, ignore_index=True)
        s = counts(p)
        s.to_csv(OUT / "arrivals_counts.csv", index=False)
        SUMMARY["ddd"] = {e: count_ddd(s, e) for e in ("all", "no_postsec", "postsec")}
        DONE.append("counts")
        write_summary()
        dd = did(p)
        dd.to_csv(OUT / "arrivals_did.csv", index=False)
        SUMMARY["did"] = dd
        DONE.append("did")
        write_summary()
        occ = pulled_occ(conn_box)
        o = occ_shares(p[p["t"] == OCC_YEAR], occ)
        o.to_csv(OUT / "occ_shares.csv", index=False)
        SUMMARY["occ"] = o
        DONE.append("occ")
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
    print(f"113 finished in {(time.time() - T0) / 60:.1f} min, rc={rc}")
    return rc


if __name__ == "__main__":
    sys.exit(main())
