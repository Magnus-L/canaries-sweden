#!/usr/bin/env python3
"""
eloundou_v2.py -- the Eloundou et al. (2024) rating WITH the 2018-to-2010 SOC
                  step, for scripts 123, 124 and 125. Not submitted on its own.

WHY (21 December 2026). The rating file every register script has read,
eloundou_ssyk4.dta (394 occupations), was built by matching the authors'
2018 SOC codes to the 2010 SOC list as they stood. Codes the 2018 revision
changed found no partner: every software and ICT occupation (SSYK 2511-2519,
3511-3515), physicians (2211-2219) and personal care (53xx) had no rating.
replication/1_data_public/07_eloundou_score.py adds the official BLS
2010-2018 crosswalk and writes eloundou_ssyk4_v2.dta (425 occupations).

WHAT THIS MODULE DOES. It names the new file and checks, before any register
is read, that the file in the input folder IS that file: its SHA-256, its
425 codes, and that software developers (2512) are among them. Scripts 103,
108, 117 and 121 are not edited: the wrappers 123, 124 and 125 load them and
point them at the new file, so the only thing that differs from the runs of
September to December is the rating.

INPUT   <project>\\input\\eloundou_ssyk4_v2.dta  (mona_common.SHARE)
"""
import hashlib
from pathlib import Path

FILE = "eloundou_ssyk4_v2.dta"
SHA256 = "b65791bb6f9cd1656735bcf68db0983a952195b2eb3d630e10b81ec819df6839"
N_CODES = 425
MUST_HAVE = ("2512", "2211", "5321")        # software developers, physicians, assistant nurses
OLD_FILE = "eloundou_ssyk4.dta"

BANNER = [
    "ELOUNDOU RATING: eloundou_ssyk4_v2.dta, 425 occupations, built with the BLS",
    "2010-2018 SOC crosswalk (replication/1_data_public/07_eloundou_score.py).",
    "It replaces eloundou_ssyk4.dta (394 occupations, no software or ICT occupation).",
]


def check_file(share) -> Path:
    """The file is in the input folder and is byte for byte the one built on
    21 December 2026. The message prints the arithmetic of a refusal."""
    p = Path(share) / FILE
    if not p.is_file():
        near = sorted(x.name for x in Path(share).glob("eloundou*"))
        raise RuntimeError(f"{FILE} is not in the input folder ({p}). Files there named "
                           f"eloundou*: {near}. If the upload added a date to the name, "
                           "rename it back.")
    got = hashlib.sha256(p.read_bytes()).hexdigest()
    if SHA256 is not None and got != SHA256:
        raise RuntimeError(f"{FILE} has SHA-256 {got}, not the pinned {SHA256}: "
                           "it is not the file built on 21 December 2026.")
    return p


def check_frame(d, code_col: str = "ssyk4") -> None:
    """The frame a script's own loader returned holds the new file's codes.
    This is the check that the script read the NEW file and not the old one."""
    codes = set(d[code_col].astype(str))
    absent = [c for c in MUST_HAVE if c not in codes]
    if (N_CODES is not None and len(codes) != N_CODES) or absent:
        raise RuntimeError(f"the Eloundou frame holds {len(codes)} codes (expected {N_CODES}) "
                           f"and lacks {absent or 'none of the marker codes'}: the loader did "
                           f"not read {FILE}.")


def prepend_banner(path, lane_line: str) -> None:
    """Put the lane's name and the rating's name at the top of a summary the
    wrapped script has just written. Idempotent: a summary that already
    starts with the lane line is left as it is."""
    path = Path(path)
    if not path.is_file():
        return
    txt = path.read_text(encoding="utf-8", errors="replace")
    if txt.startswith(lane_line):
        return
    path.write_text("\n".join([lane_line] + BANNER + ["", ""]) + txt, encoding="utf-8")


def refuse(out_dir, summary_name: str, lane_line: str, ex: BaseException) -> int:
    """The input check failed before anything was read: say so in the summary
    the lane runner looks for, so the next submission runs the stage again."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    msg = f"{type(ex).__name__}: {ex}"
    (out_dir / summary_name).write_text(
        "\n".join([lane_line] + BANNER + ["", "FAILED: " + msg, ""]), encoding="utf-8")
    print("INPUT CHECK FAILED. Nothing was read. " + msg)
    return 1
