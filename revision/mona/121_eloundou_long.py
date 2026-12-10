#!/usr/bin/env python3
"""
121_eloundou_long.py -- lane 54: script 103 (the Eloundou classification)
                        rerun unchanged, with the LONG comparison recorded.

======================================================================
  RUNS IN MONA. Output folder CANARIES_103_OUT (run_lane54.py sets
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
for label hy (young x high) and, on the sex panel, hyf (the female
differential), in eloundou_classification.csv.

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
        c, s = lincomb(g, v, {rb_: 1, i_: 1})
        s103.add(part, spec, band, f"{lab}_interim_vs_reference", c, s, n_obs, n_firms, "derived")
    s103.save()


# 103's stock() and sex() look record up in their module at call time, so
# rebinding the module attribute is enough; nothing else in 103 changes.
s103.record = record

if __name__ == "__main__":
    raise SystemExit(s103.main())
