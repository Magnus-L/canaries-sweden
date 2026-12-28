#!/usr/bin/env python3
"""
121_eloundou_long.py -- lane 56: script 103 (the Eloundou classification)
                        rerun unchanged, with the LONG comparison recorded.

======================================================================
  RUNS IN MONA. Output folder CANARIES_103_OUT (run_lane56.py sets
  output_121). SQL: none, exactly as 103 (lane 38d): every frame is a
  September cache, plus eloundou_ssyk4.dta at the project root.
======================================================================

WHY
The paper now leads with the long comparison, beta_L: the later period
against the months before the rate rise. Script 103 fitted every term of
Equation (1) on the Eloundou classification in lane 38d, but exported only
the later and interim steps and tau, so beta_L = rb + post has no exported
value for that check (OA Table A41, Panel H). This wrapper loads 103 as it
is, adds to its record() the tightening term and beta_L (with the standard
error from the clustered covariance of the same fit), and runs 103's own
main(): the same ten fits, the same gates (Table 1 at 22-25, pooled and
female differential), the same read rules, the same exports, plus rows
  <label>_rb                   the tightening term (rb from April 2022)
  <label>_later_vs_reference   rb + post, i.e. beta_L
  <label>_interim_vs_reference rb + interim, i.e. beta_I
for label hy and, on the sex panel, hyf, in eloundou_classification.csv.
On the pooled panel hy is young x high (the pooled estimate); on the sex
panel hy is the BASE term, i.e. young MEN (beta^M), and hyf is women minus
men (beta^W - beta^M), as in 103's own tau rows.

THE BETA_L GATE (added after the diff audit). 103's gates check the later
step and tau. The wrapper also checks beta_L at the two gate fits against
Table 1, column (1), of main_2rev: pooled 22-25 -0.041877 (0.018869),
women minus men -0.091530 (0.016582), within 0.0005 on coefficient and SE.
A miss is written to 103's FAILURES, so the summary carries a FAILED line.
The summary is 103's own, with a banner naming this lane (its title line
still says lane 38d) and a beta_L block appended.

Nothing in 103 is edited: a fix to 103 would oblige a rerun of lane 38d's
published numbers (V13), and this rerun reproduces them, which the
summary's gate lines and the tau rows show.

    python 121_eloundou_long.py
"""
import importlib.util
import os
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
os.environ.setdefault("CANARIES_103_OUT", "output_121")


def _load_103():
    spec = importlib.util.spec_from_file_location("s103", HERE / "103_eloundou_classification.py")
    m = importlib.util.module_from_spec(spec)
    sys.modules["s103"] = m
    spec.loader.exec_module(m)
    return m


s103 = _load_103()
_record_103 = s103.record
_write_summary_103 = s103.write_summary

GATE_TOL = 0.0005
# beta_L at the gate fits: Table 1, column (1), of main_2rev (lane 41a
# young_exposure.csv / gate_pooled.csv; lane 41b gate_sex.csv).
GATE_L = {("G", "gate", "22-25", "hy"): (-0.041877, 0.018869),
          ("G", "sex_gate", "22-25", "hyf"): (-0.091530, 0.016582)}
GATE_LINES: list = []


def check_beta_l(part, spec, band, lab, c, s) -> None:
    """beta_L against Table 1 column (1) where a gate value exists; the
    arithmetic is printed and kept, and a miss goes to 103's FAILURES."""
    want = GATE_L.get((part, spec, band, lab))
    if want is None:
        return
    wc, ws = want
    ok = (c == c and s == s and abs(c - wc) <= GATE_TOL and abs(s - ws) <= GATE_TOL)
    line = (f"beta_L gate {spec} {band} {lab}: this run {c:+.4f} ({s:.4f}), Table 1 "
            f"col. 1 {wc:+.4f} ({ws:.4f}): {'pass' if ok else 'MISS'}")
    print(f"  {line}")
    GATE_LINES.append(line)
    if not ok:
        s103.FAILURES.append(line)


def lincomb(g, v, weights: dict) -> tuple:
    """sum(w_i b_i) and its SE from the clustered covariance; missing if any
    term or covariance cell is missing (never a partial sum)."""
    if g is None or any(k not in g.index or g.loc[k, "coef"] != g.loc[k, "coef"]
                        for k in weights):
        return np.nan, np.nan
    c = float(sum(w * float(g.loc[k, "coef"]) for k, w in weights.items()))
    if v is None or any(k not in v.index or k not in v.columns for k in weights):
        return c, np.nan
    var = sum(wa * wb * float(v.loc[a, b_]) for a, wa in weights.items()
              for b_, wb in weights.items())
    return c, (float(np.sqrt(var)) if var > 0 else np.nan)


def record(g, v, part, spec, band, n_firms, pairs, extra_terms=()) -> None:
    """103's record, then the tightening term and the two long contrasts for
    every (label, post term, interim term) pair. The tightening term of a
    pair is its post term with 'post_' replaced by 'rb_' (78's names:
    rb_x_high_x_young, rb_x_high_x_young_x_female)."""
    _record_103(g, v, part, spec, band, n_firms, pairs, extra_terms)
    if g is None:
        return
    n_obs = int(g["n_obs"].max()) if "n_obs" in g.columns else -1
    for lab, p_, i_ in pairs:
        rb_ = p_.replace("post_", "rb_", 1)
        if rb_ == p_ or not rb_.startswith("rb_"):
            raise RuntimeError(f"cannot name the tightening term of {p_}")
        c, s = lincomb(g, v, {rb_: 1})
        s103.add(part, spec, band, f"{lab}_rb", c, s, n_obs, n_firms, "ok")
        c, s = lincomb(g, v, {rb_: 1, p_: 1})
        s103.add(part, spec, band, f"{lab}_later_vs_reference", c, s, n_obs, n_firms, "derived")
        check_beta_l(part, spec, band, lab, c, s)
        c, s = lincomb(g, v, {rb_: 1, i_: 1})
        s103.add(part, spec, band, f"{lab}_interim_vs_reference", c, s, n_obs, n_firms, "derived")
    s103.save()


def write_summary() -> None:
    """103's summary, then a banner naming this lane and a beta_L block."""
    _write_summary_103()
    f = s103.OUT / "103_summary.txt"
    txt = f.read_text(encoding="utf-8")
    head = ["LANE 56: SCRIPT 121 = SCRIPT 103 RERUN UNCHANGED, WITH BETA_L RECORDED",
            "(the title below is 103's own; this is not lane 38d's export)", ""]
    tail = ["", "BETA_L: later period against the months before the rate rise, rb + post,",
            "SE from the clustered covariance of the same fit. On the sex panel hy is",
            "young men and hyf is women minus men."]
    tail += [f"  {x}" for x in GATE_LINES]
    for r in s103.ROWS:
        if r["term"].endswith("_later_vs_reference"):
            c, s = r["coef"], r["se"]
            cell = f"{c:+.4f} ({s:.4f})" if c == c and s == s else "missing"
            tail.append(f"  {r['part']} {r['spec']:<22} {r['young_band']} "
                        f"{r['term'][: -len('_later_vs_reference')]:<4} {cell}")
    f.write_text("\n".join(head) + "\n" + txt + "\n" + "\n".join(tail) + "\n", encoding="utf-8")


# 103's stock(), sex() and main() look record and write_summary up in their
# module at call time, so rebinding the module attributes is enough; nothing
# else in 103 changes.
s103.record = record
s103.write_summary = write_summary

if __name__ == "__main__":
    raise SystemExit(s103.main())
