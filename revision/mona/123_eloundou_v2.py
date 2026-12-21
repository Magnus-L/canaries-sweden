#!/usr/bin/env python3
"""
123_eloundou_v2.py -- lane 58: the design of Table 1 with employers classified
                      by the Eloundou rating, on the rating that includes the
                      occupations the first file lacked (eloundou_ssyk4_v2.dta).

======================================================================
  RUNS IN MONA. Output folder output_123 (run_lane58.py sets it). SQL:
  none, as 103 and 121: every frame is a September cache. Input:
  eloundou_ssyk4_v2.dta in the input folder (see eloundou_v2.py).
======================================================================

WHAT IT IS. Script 121 (= script 103 with the long comparison recorded),
loaded as it is and pointed at the new rating file. The same ten fits, the
same gates (Table 1 at 22-25, pooled and women minus men, later step, tau
and beta_L), the same read rules, the same exports under the same names:
  output_123/103_summary.txt, eloundou_classification.csv,
  classification_agreement.csv.
Nothing in 103 or 121 is edited. The DAIOE classification, and so the gate
fits, are untouched; only the employers' Eloundou quartile changes.

WHAT IT REPLACES IN THE PAPER. Every number quoted from lanes 38d and 56:
the pooled estimate at 22-25 on the Eloundou classification (-0.024, SE
0.019), the difference between young women and young men (-0.071), the
estimate at 26-30, the share of DAIOE's top-quartile employers that are in
Eloundou's (92.5 per cent) and the rank correlation of the two employer
scores (0.91).

CHECKS ADDED HERE. Before anything is read, the input file's SHA-256 and
code count (eloundou_v2.check_file); when 103's loader returns the rating,
that it holds the 425 codes with software developers among them
(check_frame), which proves the new file was the one read.

    python 123_eloundou_v2.py
"""
import importlib.util
import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
os.environ.setdefault("CANARIES_103_OUT", "output_123")
import eloundou_v2 as v2  # noqa: E402
import mona_common as mc  # noqa: E402

LANE = "LANE 58: SCRIPT 123 = SCRIPTS 103 AND 121 UNCHANGED, ON THE ELOUNDOU RATING WITH THE 2018 SOC STEP"


def _load(fname: str, name: str):
    spec = importlib.util.spec_from_file_location(name, HERE / fname)
    m = importlib.util.module_from_spec(spec)
    sys.modules[name] = m
    spec.loader.exec_module(m)
    return m


s121 = _load("121_eloundou_long.py", "s121")     # loads 103 and adds beta_L to its record
s103 = s121.s103
s103.ELOUNDOU_FILE = v2.FILE                     # 103 reads this name when it runs
_scores_103 = s103.eloundou_scores
_summary_121 = s103.write_summary


def eloundou_scores():
    """103's own loader, then the check that it read the new file."""
    d = _scores_103()
    v2.check_frame(d)
    return d


def write_summary() -> None:
    _summary_121()
    v2.prepend_banner(s103.OUT / "103_summary.txt", LANE)


s103.eloundou_scores = eloundou_scores
s103.write_summary = write_summary


def main() -> int:
    try:
        v2.check_file(mc.SHARE)
    except BaseException as ex:
        return v2.refuse(s103.OUT, "103_summary.txt", LANE, ex)
    return s103.main()


if __name__ == "__main__":
    raise SystemExit(main())
