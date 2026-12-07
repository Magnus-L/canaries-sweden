#!/usr/bin/env python3
"""
run_all.py: build every register table and figure of the paper and its online
appendix from the exports in 3_register_mona/exports/, in paper order.

Runs each builder of this pack in turn with the Python that runs this script,
stops at the first failure, and lists what each builder wrote. Nothing here
needs register access; the whole pack runs in well under a minute.

    python 4_exhibits/run_all.py
"""
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
PACKAGE = HERE.parent

# (builder, extra arguments). Figure 3's builder runs twice: once for the
# quarterly figure of the paper and once for the monthly diagnostic of the
# online appendix.
STEPS = [(p.name, []) for p in sorted(HERE.glob("[0-9][0-9]_*.py"))]
# The second revision's builders (30 to 35) read the exports of chapter 11,
# which are deposited with the package rather than kept in the repository
# (config.EXPORTS_R2). The sensitivity analysis of 30 is in R and runs first.
STEPS.insert([s for s, _ in STEPS].index("31_fig_round2.py"), ("30_honestdid_round2.R", []))
ROUND2 = {"30_honestdid_round2.R", "31_fig_round2.py", "32_tab_round2.py",
          "33_tab_arrivals.py", "34_tab_sep_mirror.py", "35_tab_round2b.py"}
STEPS.insert([s for s, _ in STEPS].index("03_figure3_quarterly_path.py") + 1,
             ("03_figure3_quarterly_path.py", ["--monthly"]))


def main() -> int:
    sys.path.insert(0, str(PACKAGE))
    from config import EXPORTS_R2
    have_r2 = EXPORTS_R2.is_dir()
    if not have_r2:
        print(f"NOTE: the exports of the second revision are not in {EXPORTS_R2};"
              " builders 30 to 35 are skipped. Set CANARIES_EXPORTS_R2 to the"
              " deposited folder to build them.")
    t_all = time.time()
    for name, args in STEPS:
        if name in ROUND2 and not have_r2:
            continue
        label = " ".join([name] + args)
        print(f"\n== {label}")
        t0 = time.time()
        cmd = (["Rscript", str(HERE / name)] if name.endswith(".R")
               else [sys.executable, str(HERE / name)])
        r = subprocess.run([*cmd, *args], cwd=PACKAGE)
        if r.returncode != 0:
            print(f"FAILED: {label} (exit {r.returncode})")
            return r.returncode
        print(f"   done in {time.time() - t0:.1f}s")
    ran = sum(1 for n, _ in STEPS if have_r2 or n not in ROUND2)
    print(f"\nAll {ran} builds done in {time.time() - t_all:.1f}s; "
          f"outputs in output/tables/ and output/figures/")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
