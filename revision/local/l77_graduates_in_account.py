"""Graduates inside the 22-25 September-to-May account (lane 48 part E divided by lane 47's 115 May account).

Joining components at TOP employers, per transition and sex: the 115 account count and the count of
2017-2023 graduation candidates who had graduated by year t (117, part E, nearest 10). Change after
(2022-23, and 2022-24) minus before (2019-21), women, men and the gap. CAVEAT: the candidate pool is
fixed (graduates of 2017-2023), so the graduate counts drift with the pool (it fills to 2022-23, then
ages out of 22-25); read the women-men gap, not levels, and only as indicative. The stationary
version (graduated in t-2..t) needs a 117 rerun.

    python3 revision/local/l77_graduates_in_account.py
"""
from pathlib import Path

import numpy as np
import pandas as pd

OUT = Path(__file__).resolve().parents[1] / "output"
a = pd.read_csv(OUT / "round4_20261206-lane47/account_may.csv")
a["t"] = a.transition.str[4:8].astype(int)
a["aged_in"] = a[["aged_in_incumb", "aged_in_new_h1", "aged_in_new_h2"]].sum(axis=1)
a["new"] = a[["new_h1_job", "new_h1_none", "new_h2_job", "new_h2_none"]].sum(axis=1)
a = a[a.group == "top"]
import sys
STATUS = sys.argv[1] if len(sys.argv) > 1 else "graduated_by_t"       # lane 50: or graduated_t1_t2 (fixed-width pool)
g = pd.read_csv(OUT / "round4_20261206-lane50/output_117/grad_account.csv")
g = g[(g.end == "may") & (g.top == 1) & (g.side == "joining") & (g.status == STATUS)]
print("graduate pool:", STATUS)
g["comp2"] = g.comp.replace({"new_job": "new", "new_none": "new"})
gg = g.groupby(["t", "sex", "comp2"]).n.sum()
for after in ((2022, 2023), (2022, 2023, 2024)):
    print("after =", after)
    for c in ("from_rest", "aged_in", "new", "from_top"):
        res = {}
        for sx in ("women", "men"):
            A = a[a.sex == sx].set_index("t")[c]
            G = pd.Series({t: gg.get((t, sx, c), np.nan) for t in A.index})
            res[sx] = (A[list(after)].mean() - A[[2019, 2020, 2021]].mean(),
                       G[list(after)].mean() - G[[2019, 2020, 2021]].mean())
        (wa, wg), (ma, mg) = res["women"], res["men"]
        print(f"  {c:<9} account W {wa:+6.0f} M {ma:+6.0f} gap {wa - ma:+6.0f} | graduates W {wg:+6.0f} "
              f"M {mg:+6.0f} gap {wg - mg:+6.0f}")
