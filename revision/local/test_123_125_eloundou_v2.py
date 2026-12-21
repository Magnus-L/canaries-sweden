#!/usr/bin/env python3
"""
test_123_125_eloundou_v2.py -- the dry run of the three wrappers that point
the register scripts at the Eloundou rating with the 2018 SOC step
(123 = 103 + 121, lane 58; 124 = 108, lane 59; 125 = 117, lane 60).

Each wrapper is an existing script with one file name changed and one check
added. So each part runs the EXISTING dry run of the wrapped script (every
check, main() end to end) against the wrapped module, which proves the
wrapper changes nothing the script already does, and then checks what the
wrapper adds:

  THE NEW FILE IS THE ONE READ. In the fixture input folder the old file
  name, eloundou_ssyk4.dta, holds a file with no score column: a script that
  still read it would stop. The fixture rating is written under the new name.
  THE INPUT CHECK. On the real file (revision/upload/eloundou_ssyk4_v2.dta)
  check_file passes; on the old file under the new name it refuses on the
  hash; on a missing file it says to rename a date-suffixed upload.
  THE FRAME CHECK. The wrapped script's OWN loader, reading the real new
  file, returns 425 codes with software developers among them; reading the
  old file's contents under the new name it is refused.
  A REFUSED RUN IS RERUN. main() with a wrong file writes the summary the
  lane runner looks for, with a FAILED line the runner reads as unfinished.
  THE SUMMARY NAMES THE LANE AND THE RATING.

    python3 revision/local/test_123_125_eloundou_v2.py          (all three parts)
    python3 revision/local/test_123_125_eloundou_v2.py 123      (one part)
"""
import shutil
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
PARTS = {
    "123": dict(test="test_103_eloundou_classification.py",
                old='s103 = fx.load("103_eloundou_classification.py", "s103")',
                new=('s123 = fx.load("123_eloundou_v2.py", "s123")\n'
                     's123.s121.GATE_L = {}   # the test world is not Sweden\n'
                     's103 = s123.s103\nWRAP = s123'),
                summary=lambda ns: ns["s103"].OUT / "103_summary.txt", lane="LANE 58"),
    "124": dict(test="test_108_adoption_by_index.py",
                old='s108 = fx.load("108_adoption_by_index.py", "s108")',
                new='s124 = fx.load("124_adoption_v2.py", "s124")\ns108 = s124.s108\nWRAP = s124',
                summary=lambda ns: ns["s108"].OUT / "108_summary.txt", lane="LANE 59"),
    "125": dict(test="test_117_graduates.py",
                old='s117 = fx.load("117_graduates.py", "s117")',
                new='s125 = fx.load("125_graduates_v2.py", "s125")\ns117 = s125.s117\nWRAP = s125',
                summary=lambda ns: ns["out"] / "117_summary.txt", lane="LANE 60"),
}
# After the wrapper is loaded: relax the pinned hash and code count (the
# fixture rating is not the real file) and break the old file name.
SETUP = '''
import eloundou_v2 as v2
_REAL = (v2.SHA256, v2.N_CODES, v2.MUST_HAVE)
v2.SHA256, v2.N_CODES, v2.MUST_HAVE = None, None, ()
import pandas as _pd
from pathlib import Path as _P
_pd.DataFrame({"ssyk4": [1111], "not_the_score": [0.0]}).to_stata(
    _P(mc.SHARE) / "eloundou_ssyk4.dta", write_index=False)
'''


def run_part(part: str) -> None:
    import pandas as pd
    p = PARTS[part]
    src = (HERE / p["test"]).read_text(encoding="utf-8")
    assert src.count(p["old"]) == 1, f"{p['test']} no longer loads its script the way this test expects"
    src = src.replace(p["old"], p["new"] + SETUP)
    n_names = src.count('SHARE / "eloundou_ssyk4.dta"')
    src = src.replace('SHARE / "eloundou_ssyk4.dta"', 'SHARE / "eloundou_ssyk4_v2.dta"')
    tail = "check.done()"
    assert src.rstrip().endswith(tail), f"{p['test']} no longer ends with check.done()"
    src = src.rstrip()[: -len(tail)]
    sys.argv = [str(HERE / p["test"])]
    ns = {"__name__": "__main__", "__file__": str(HERE / p["test"])}
    exec(compile(src, f"{p['test']} (on the wrapped module)", "exec"), ns)

    check, mc, v2, wrap, fx = ns["check"], ns["mc"], ns["v2"], ns["WRAP"], ns["fx"]
    share = Path(mc.SHARE)
    if part != "125":                    # 117's dry run supplies the rating in memory
        check(f"{part}: the fixture rating was written under the new name ({n_names} place)", n_names == 1)
    summ = p["summary"](ns).read_text(encoding="utf-8")
    check(f"{part}: the summary opens with the lane and names the rating file",
          summ.startswith(p["lane"]) and "eloundou_ssyk4_v2.dta, 425 occupations" in summ[:400],
          summ[:80])
    check(f"{part}: the banner is there once, however often the summary was rewritten",
          summ.count(p["lane"]) == 1)

    # ---- the input check and the frame check, on the real files
    v2.SHA256, v2.N_CODES, v2.MUST_HAVE = ns["_REAL"]
    real_new, real_old = fx.UPLOAD / "eloundou_ssyk4_v2.dta", fx.UPLOAD / "eloundou_ssyk4.dta"
    box = share.parent / "real_input"
    box.mkdir(exist_ok=True)

    def refused(fn) -> str:
        try:
            fn()
        except RuntimeError as ex:
            return str(ex)
        return ""

    msg = refused(lambda: v2.check_file(box))
    check(f"{part}: a missing file is refused, and the message says to rename a dated upload",
          "rename it back" in msg, msg[:90])
    shutil.copy(real_old, box / v2.FILE)
    msg = refused(lambda: v2.check_file(box))
    check(f"{part}: the old file under the new name is refused on its hash", "SHA-256" in msg, msg[:90])
    old_share, mc.SHARE = mc.SHARE, str(box)
    loader = {"123": lambda: wrap.s103.eloundou_scores(), "124": None,
              "125": lambda: wrap.load_eloundou()}[part]
    if part == "124":
        s103 = ns["s103"]                # the 103 that 124's load_modules returned and re-pointed
        check("124: the script 103 inside 108 was pointed at the new file", s103.ELOUNDOU_FILE == v2.FILE)
        loader = lambda: s103.eloundou_scores()   # noqa: E731
    if part == "125":
        wrap.s117.load_eloundou = wrap.load_eloundou     # 117's dry run had put its own in memory
    msg = refused(loader)
    check(f"{part}: the script's own loader on the old contents is refused by the frame check",
          "did not read" in msg and "394" in msg, msg[:110])
    shutil.copy(real_new, box / v2.FILE)
    check(f"{part}: the real new file passes the input check", v2.check_file(box).name == v2.FILE)
    d = loader()
    codes = set(d["ssyk4"].astype(str))
    check(f"{part}: the script's own loader reads the real file: 425 four-character codes, "
          "software developers among them",
          len(d) == 425 and "2512" in codes and all(len(c) == 4 for c in codes), f"{len(d)}")
    col = "score" if part != "125" else "elo"
    check(f"{part}: software developers carry the top rating",
          abs(float(d.loc[d["ssyk4"].astype(str) == "2512", col].iloc[0]) - float(d[col].max())) < 1e-12)

    # ---- a refused run writes a summary the lane runner reads as unfinished
    shutil.copy(real_old, box / v2.FILE)
    import _lane
    marker = p["summary"](ns)
    marker.unlink()
    rc = wrap.main()
    txt = marker.read_text(encoding="utf-8") if marker.exists() else ""
    check(f"{part}: main() with the wrong file returns 1 before reading anything and says FAILED",
          rc == 1 and txt.startswith(p["lane"]) and "FAILED: RuntimeError" in txt, f"rc {rc}")
    check(f"{part}: the lane runner reads that summary as an unfinished stage",
          bool(_lane._recorded_failures(marker)))
    mc.SHARE = old_share
    check.done()


if __name__ == "__main__":
    if len(sys.argv) > 1:
        run_part(sys.argv[1])
    else:
        bad = []
        for part in PARTS:
            r = subprocess.run([sys.executable, __file__, part], capture_output=True, text=True)
            lines = [x for x in r.stdout.splitlines() if x.startswith(("PASS", "FAIL", "ALL PASS", "FAILURES"))]
            print(f"--- part {part}: {sum(x.startswith('PASS') for x in lines)} pass, "
                  f"{sum(x.startswith('FAIL ') for x in lines)} fail, exit {r.returncode}")
            for x in lines:
                if x.startswith(("FAIL", "FAILURES")) or part in x[:9]:
                    print("   " + x[:230])
            if r.returncode != 0:
                bad.append(part)
                print(r.stdout[-1500:], r.stderr[-2500:])
        print("\nALL PARTS PASS" if not bad else f"\nPARTS FAILED: {bad}")
        raise SystemExit(1 if bad else 0)
