#!/usr/bin/env python3
"""
test_121_eloundou_long.py -- the dry run of script 121 (lane 56).

Script 121 is script 103 with one function wrapped. So this test runs
103's OWN dry run (test_103_eloundou_classification.py, every check, both
worlds, main() end to end) against the WRAPPED module, which proves the
wrapper changes nothing 103 already does; then it checks what the wrapper
adds, on the export main() wrote in the SHIFTED world:
  every (part, spec, band, label) with a tau row also has _rb,
  _later_vs_reference and _interim_vs_reference rows;
  later_vs_reference = rb + post and interim_vs_reference = rb + interim
  to machine precision, each with a positive SE;
  the SE of later_vs_reference is the delta-method SE recomputed by hand
  from the exported covariance of the same fit;
  on the Eloundou fits the industry-clustered rows carry the same
  coefficient as the employer-clustered rows and a different SE;
  and the wrapper refuses a post term it cannot name the tightening term of.

    python3 revision/local/test_121_eloundou_long.py
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
src = (HERE / "test_103_eloundou_classification.py").read_text(encoding="utf-8")
old = 's103 = fx.load("103_eloundou_classification.py", "s103")'
new = ('s121 = fx.load("121_eloundou_long.py", "s121")\n'
       's121.GATE_L = {}   # the test world is not Sweden; the beta_L gate is tested below\n'
       's103 = s121.s103')
assert src.count(old) == 1, "test_103 no longer loads 103 the way this test expects"
src = src.replace(old, new)
tail = "check.done()"
assert src.rstrip().endswith(tail), "test_103 no longer ends with check.done()"
src = src.rstrip()[: -len(tail)]
sys.argv = [str(HERE / "test_103_eloundou_classification.py")]
ns = {"__name__": "__main__", "__file__": str(HERE / "test_103_eloundou_classification.py")}
exec(compile(src, "test_103 (on the wrapped module)", "exec"), ns)

check, s103, s121 = ns["check"], ns["s103"], ns["s121"]
check("121: the module's record IS the wrapper", s103.record is s121.record)
out = pd.read_csv(s103.OUT / "eloundou_classification.csv")
key = ["part", "spec", "young_band"]
taus = out[out["term"].str.endswith("_tau")]
missing = []
for _, r in taus.iterrows():
    lab = r["term"][: -len("_tau")]
    have = set(out[(out.part == r.part) & (out.spec == r.spec) & (out.young_band == r.young_band)]["term"])
    for suf in ("_rb", "_later_vs_reference", "_interim_vs_reference"):
        if lab + suf not in have:
            missing.append(f"{r.part}/{r.spec}/{r.young_band}/{lab}{suf}")
check("121: every tau row has its rb, later and interim-vs-reference rows", not missing and len(taus) > 0,
      "; ".join(missing[:5]))


def val(part, spec, band, term):
    x = out[(out.part == part) & (out.spec == spec) & (out.young_band == band) & (out.term == term)]
    return float(x["coef"].iloc[0]), float(x["se"].iloc[0])


bad = []
for _, r in taus.iterrows():
    lab = r["term"][: -len("_tau")]
    a = (r.part, r.spec, r.young_band)
    rb, post, itm = val(*a, f"{lab}_rb"), val(*a, f"{lab}_post"), val(*a, f"{lab}_interim")
    lv, iv = val(*a, f"{lab}_later_vs_reference"), val(*a, f"{lab}_interim_vs_reference")
    if not (abs(lv[0] - rb[0] - post[0]) < 1e-12 and abs(iv[0] - rb[0] - itm[0]) < 1e-12
            and lv[1] > 0 and iv[1] > 0):
        bad.append("/".join(a) + "/" + lab)
check("121: beta_L = rb + post and beta_I = rb + interim, each with a positive SE", not bad, "; ".join(bad[:5]))

# the delta-method SE by hand from the exported covariance (Eloundou, employer clustering, 22-25)
v = pd.read_csv(s103.OUT / "vcov_s103_eloundou_22_25.csv").set_index("term")
rbt, pt = "rb_x_high_x_young", "post_x_high_x_young"
se_hand = float(np.sqrt(v.loc[rbt, rbt] + v.loc[pt, pt] + 2 * v.loc[rbt, pt]))
lv = val("E", "eloundou", "22-25", "hy_later_vs_reference")
check("121: the SE of beta_L is the hand delta-method SE from the exported covariance",
      abs(lv[1] - se_hand) < 1e-12, f"{lv[1]:.6f} vs {se_hand:.6f}")
li = val("E", "eloundou_indcl", "22-25", "hy_later_vs_reference")
check("121: industry clustering moves the SE of beta_L and not its coefficient",
      abs(li[0] - lv[0]) < 1e-12 and abs(li[1] - lv[1]) > 1e-9)
fl = val("E", "sex_eloundou", "22-25", "hyf_later_vs_reference")
check("121: the female differential's beta_L is on the export", fl[0] == fl[0] and fl[1] > 0)
try:
    s121.record(pd.DataFrame({"coef": [0.1], "n_obs": [1]}, index=["x"]), None, "Z", "z", "22-25", 9,
                [("bad", "interim_x_high_x_young", "interim_x_high_x_young")])
    refused = False
except RuntimeError:
    refused = True
check("121: a post term without a nameable tightening term is refused", refused)
summ = (s103.OUT / "103_summary.txt").read_text()
check("121: the summary names lane 56 and carries the beta_L block",
      summ.startswith("LANE 56") and "BETA_L:" in summ and "hy_later" not in summ
      and summ.count("eloundou") >= 2)
s121.GATE_L = {("G", "gate", "22-25", "hy"): val("G", "gate", "22-25", "hy_later_vs_reference")}
n0 = len(s103.FAILURES)
s121.check_beta_l("G", "gate", "22-25", "hy", *val("G", "gate", "22-25", "hy_later_vs_reference"))
check("121: the beta_L gate passes on its own value and records the line",
      len(s103.FAILURES) == n0 and s121.GATE_LINES[-1].endswith("pass"))
c_, s_ = val("G", "gate", "22-25", "hy_later_vs_reference")
s121.check_beta_l("G", "gate", "22-25", "hy", c_ + 0.01, s_)
check("121: a beta_L 0.01 off Table 1 is a MISS in FAILURES",
      len(s103.FAILURES) == n0 + 1 and "MISS" in s103.FAILURES[-1])
check.done()
