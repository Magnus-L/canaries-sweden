#!/usr/bin/env python3
"""
l20_strip_markup.accept_marks must accept the second revision's review macros.

\\lydadd{X} and \\mladd{X} keep X; \\lyddel{X} and \\mldel{X} drop X; the
older \\add, \\del and \\rem keep their meaning. Marks nest, and their
arguments carry braces of their own, so a regex that stops at the first
closing brace would cut a span short. Before 10 Dec 2026 the script knew
only \\add, \\del and \\rem and could not count main_2rev.tex.

    python3 revision/local/test_l20_accept_marks.py
"""
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.argv = sys.argv[:1]          # l20 reads its version from argv at import
import l20_strip_markup as l20  # noqa: E402

OK = True


def check(label, got, want):
    global OK
    ok = got == want
    OK = OK and ok
    print(("PASS " if ok else "FAIL ") + label + ("" if ok else f"  [got {got!r}, want {want!r}]"))


acc = l20.accept_marks
check("keep lydadd", acc(r"a \lydadd{b} c"), "a b c")
check("keep mladd", acc(r"a \mladd{b} c"), "a b c")
check("drop lyddel", acc(r"a \lyddel{b} c"), "a  c")
check("drop mldel", acc(r"a \mldel{b} c"), "a  c")
check("old macros", acc(r"\add{x}\del{y}\rem{z}w"), "xw")
check("nested: keep around drop and keep",
      acc(r"\lydadd{\mldel{old}\mladd{new}}"), "new")
check("nested: drop takes the keep inside it",
      acc(r"x \mldel{a \lydadd{b} c} y"), "x  y")
check("nested three deep", acc(r"\mladd{1\lydadd{2\mldel{3}4}5}"), "1245")
check("inner braces do not end the span",
      acc(r"\mladd{see \textbf{bold} and {grouped} text}."),
      r"see \textbf{bold} and {grouped} text.")
check("inner braces inside a drop",
      acc(r"A\lyddel{ \cite{x} and $\beta^{W}$}B"), "AB")
check("escaped braces are not structure", acc(r"\mladd{a \} b \{ c}d"), r"a \} b \{ cd")
check("math and refs survive", acc(r"\mladd{$\beta_L-\beta_I$ (Table~\ref{tab:x})}"),
      r"$\beta_L-\beta_I$ (Table~\ref{tab:x})")
check("macro definitions are left alone",
      acc(r"\newcommand{\mladd}[1]{\textcolor{blue}{#1}}"),
      r"\newcommand{\mladd}[1]{\textcolor{blue}{#1}}")
check("a longer macro name is not a mark", acc(r"\addlinespace \mladdx{y}"),
      r"\addlinespace \mladdx{y}")
check("count_marks", l20.count_marks(r"\lydadd{\mldel{a}\mladd{b}}\del{c}"),
      {"add": 0, "lydadd": 1, "mladd": 1, "del": 1, "lyddel": 0, "mldel": 1, "rem": 0})

body, notes = l20.split_footnotes(r"Text\footnote{A note with {braces}.} more.")
check("footnote split, body", body, "Text more.")
check("footnote split, notes", notes, "A note with {braces}.")

try:
    acc(r"\mladd{never closed")
    check("unbalanced input raises", False, True)
except ValueError:
    check("unbalanced input raises", True, True)

print("ALL PASS" if OK else "SOME FAILED")
sys.exit(0 if OK else 1)
