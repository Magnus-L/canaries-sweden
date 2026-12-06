#!/usr/bin/env python3
"""117_graduates_oldaid.py -- 117 with the student-aid percentile on the OLD one-digit SUN scale in every
cohort (lane 48b sensitivity: tests whether the 2018 -> 2019 switch to the modern scale breaks the field
slopes). Writes output_117_oldaid/ (same file names, same disclosure). Uses lane 48's caches plus seven
small aid-percentile pulls."""
import os
import runpy
from pathlib import Path

os.environ["CANARIES_117_AIDSCALE"] = "old"
os.environ["CANARIES_117_OUT"] = "output_117_oldaid"
runpy.run_path(str(Path(__file__).resolve().parent / "117_graduates.py"), run_name="__main__")
