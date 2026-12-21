#!/usr/bin/env python3
r"""
l20_strip_markup.py -- accept all tracked changes, in the file itself.

THIS REPLACES THE CLEAN-TWIN WORKFLOW, DROPPED 23 SEPTEMBER 2026.
Until today the script wrote `main_vN_clean.tex` beside the marked
`main_vN.tex`, and the twin was the file that left the house. It went
stale silently: on 23 September `main_v3_clean.tex` sat two hours behind
`main_v3.tex` through a run of edits, and had it been sent it would have
carried a withdrawn estimate, a superseded bound and a retired claim. A
duplicate that disagrees with its source is worse than no duplicate.

So markup is now TRANSIENT, the way track changes are in a word
processor. Mark the live file while a co-author reads it; run this when
the round closes and the marks are gone from that same file. There is
never a second manuscript, and `main_vN.tex` is always the truth.

    python3 revision/local/l20_strip_markup.py [v1|v2|v3|2rev|3rev|response|appendix|skeleton] [--count] [--force]
    python3 revision/local/l20_strip_markup.py 2rev --count-only

\del{} spans are dropped, \add{} spans unwrapped, \rem{} comments
dropped, because co-author comments never leave the house.

THE REVIEW MACROS (10 Dec 2026). The second revision marks each reader's
suggestions with their own macros: \lydadd{X} and \mladd{X} keep X,
\lyddel{X} and \mldel{X} drop X. They nest (\lydadd{\mldel{a}\mladd{b}}
accepts to b), so accept_marks() resolves every mark in one brace-matched
pass from the outside in: a dropped span takes everything inside it with it,
a kept span is resolved recursively. Braces are matched by depth, never by
a regex that stops at the first closing brace.

--count-only accepts the marks in memory and prints the counts without
touching the file, so the word count of a draft under review no longer
needs a clean tree (and can no longer rewrite the draft by accident).

THE PREAMBLE SURVIVES. The old script neutralised \usepackage{ulem} and
the macro definitions, which was right for a dead-end artefact and is
wrong here: the file goes on living and will be marked again next round.
Only the USES are removed.

SAFETY. The script refuses to rewrite a file with uncommitted changes,
so `git checkout` can always undo it. Pass --force to override.

--count prints the word count by section after stripping, which is the
number that matters against the journal limit, and says how much struck
text the marked file was over-counting by.
"""
import re
import subprocess
import sys
from pathlib import Path

PAPER = Path("/Users/mslk/Documents/Workspace/projects/canaries-sweden-paper")
# v3 is the live manuscript, the occupation route. v1 and v2 are kept for
# comparison and are frozen; passing them is allowed but unusual.
VERSION = next((a for a in sys.argv[1:] if not a.startswith("-")), "")
# Since 30 Sep 2026 the live file is main.tex; v1/v2 live in archive/.
# "appendix" (7 Dec 2026) accepts the marks in the online appendix the same way; "skeleton" in
# main_skeleton.tex. New whole sections are marked with \begin{addblock}...\end{addblock}
# (red, multi-paragraph), which \add{} cannot carry; the wrapper lines are dropped, the text kept.
# "2rev" (10 Dec 2026) is the second-revision manuscript, main_2rev.tex.
# "3rev" (21 Dec 2026) is main_3rev.tex, the live paper of the second revision since 18 Dec, and
# "response" the response document: both carry \\mladd/\\mldel and \\lydadd/\\lyddel marks and had no
# target here, so the accept step could not reach the two files that leave the house.
SRC = (PAPER / "appendix.tex" if VERSION == "appendix"
       else PAPER / "main_skeleton.tex" if VERSION == "skeleton"
       else PAPER / "main_3rev.tex" if VERSION == "3rev"
       else PAPER / "response.tex" if VERSION == "response"
       else PAPER / "main_2rev.tex" if VERSION == "2rev"
       else PAPER / "main.tex" if VERSION in ("", "v3")
       else PAPER / "archive" / f"main_{VERSION}.tex")
TAIL = ("Declaration of competing interest", "Funding", "Data availability",
        "Acknowledgements", "Acknowledgments", "generative AI")

# Every review mark the manuscripts use, and whether acceptance keeps its
# content (True) or drops it with the mark (False).
MARKS = {"add": True, "lydadd": True, "mladd": True,
         "del": False, "lyddel": False, "mldel": False,
         "rem": False}
# A mark may be written with a space before its brace ("\\lyddel {...}"); LaTeX reads it the same way.
_MARK = re.compile(r"\\(" + "|".join(sorted(MARKS, key=len, reverse=True)) + r")\s*\{")


def strip(t: str, cmd: str, keep: bool) -> str:
    """Remove \\cmd{...}, keeping the content only if keep. Brace-aware."""
    out, i, tag = [], 0, "\\" + cmd + "{"
    while True:
        j = t.find(tag, i)
        if j < 0:
            out.append(t[i:])
            break
        out.append(t[i:j])
        k, depth = j + len(tag), 1
        while depth:
            c = t[k]
            if c == "\\":
                k += 2
                continue
            if c == "{":
                depth += 1
            elif c == "}":
                depth -= 1
            k += 1
        inner = t[j + len(tag):k - 1]
        out.append(strip(inner, cmd, keep) if keep else "")
        i = k
    return "".join(out)


def match_brace(t: str, i: int) -> int:
    """Index just past the brace that closes the group opened at t[i] == '{'.

    Depth-counted; an escaped character (\\{, \\}, \\\\) is skipped so it
    neither opens nor closes a group."""
    k, depth = i + 1, 1
    while depth:
        if k >= len(t):
            raise ValueError(f"unbalanced brace opened at offset {i}")
        c = t[k]
        if c == "\\":
            k += 2
            continue
        if c == "{":
            depth += 1
        elif c == "}":
            depth -= 1
        k += 1
    return k


def accept_marks(t: str) -> str:
    """Accept every review mark in MARKS, nested ones included.

    The outermost mark decides first: a drop mark removes its whole
    argument, marks inside it included; a keep mark is replaced by its
    argument with the marks inside resolved the same way."""
    out, i = [], 0
    while True:
        m = _MARK.search(t, i)
        if not m:
            out.append(t[i:])
            return "".join(out)
        out.append(t[i:m.start()])
        end = match_brace(t, m.end() - 1)
        if MARKS[m.group(1)]:
            out.append(accept_marks(t[m.end():end - 1]))
        i = end


def count_marks(t: str) -> dict:
    """How many uses of each review mark the text carries."""
    n = {k: 0 for k in MARKS}
    for m in _MARK.finditer(t):
        n[m.group(1)] += 1
    return n


def split_footnotes(t: str) -> tuple:
    """Return (text without footnotes, footnote texts joined), brace-matched."""
    body, notes, i = [], [], 0
    pat = re.compile(r"\\footnote(\[[^]]*\])?\{")
    while True:
        m = pat.search(t, i)
        if not m:
            body.append(t[i:])
            break
        body.append(t[i:m.start()])
        end = match_brace(t, m.end() - 1)
        notes.append(t[m.end():end - 1])
        i = end
    return "".join(body), "\n".join(notes)


def words(t: str) -> int:
    t = re.sub(r"(?m)%.*$", "", t)
    t = re.sub(r"\\begin\{(figure|table)\}.*?\\end\{\1\}", "", t, flags=re.S)
    t = re.sub(r"\\begin\{abstract\}.*?\\end\{abstract\}", "", t, flags=re.S)
    t = re.sub(r"\\(bibliography|input|includegraphics|label|ref|eqref|cite\w*)"
               r"\s*\{[^}]*\}", " X ", t)
    t = re.sub(r"\\begin\{equation\}.*?\\end\{equation\}", " X ", t, flags=re.S)
    t = re.sub(r"\$[^$]*\$", " X ", t)
    t = re.sub(r"\\[a-zA-Z]+\*?(\[[^]]*\])?", " ", t)
    t = re.sub(r"[{}\\&~^_#]", " ", t)
    return len([w for w in t.split() if re.search(r"[A-Za-z0-9]", w)])


def mask_comments(t: str) -> tuple:
    r"""
    Hide whole-line LaTeX comments from the stripper.

    The preamble documents the markup by writing \add{new text} and
    \del{old text} in comments. Without this the stripper ate its own
    instructions, which is why the note in main_v2.tex once read "drops
    spans and unwraps ." with the examples deleted out of it.
    """
    kept, out = [], []
    for line in t.split("\n"):
        if line.lstrip().startswith("%"):
            out.append(f"@@CMT{len(kept)}@@")
            kept.append(line)
        else:
            out.append(line)
    return "\n".join(out), kept


def unmask_comments(t: str, kept: list) -> str:
    for i, line in enumerate(kept):
        t = t.replace(f"@@CMT{i}@@", line)
    return t


def dirty(path: Path) -> bool:
    """True if the file has uncommitted changes, so a rewrite could not
    be undone with git checkout."""
    try:
        r = subprocess.run(["git", "-C", str(path.parent), "status",
                            "--porcelain", "--", path.name],
                           capture_output=True, text=True, timeout=20)
    except (OSError, subprocess.SubprocessError):
        return True          # cannot tell, so assume the worst
    if r.returncode != 0:
        return True          # not a repo, or git failed: assume the worst
    return bool(r.stdout.strip())


def section_counts(body: str, footnotes: bool = False) -> tuple:
    """Words by top-level section, tail declarations excluded.

    Returns (total, rows) with rows (words, name). With footnotes=True each
    row is (text words, footnote words, name) and the total covers both;
    the abstract is then a row of its own (words() drops it from sections),
    counted in the total too."""
    tot, rows = 0, []
    if footnotes:
        a = re.search(r"\\begin\{abstract\}(.*?)\\end\{abstract\}", body, flags=re.S)
        if a:
            c = words(a.group(1))
            tot += c
            rows.append((c, 0, "Abstract"))
    for b in re.split(r"\\section\*?\{", body)[1:]:
        name = b.split("}")[0]
        if any(x in name for x in TAIL):
            continue
        if footnotes:
            text, notes = split_footnotes(b)
            c, f = words(text), words(notes)
            tot += c + f
            rows.append((c, f, name))
        else:
            c = words(b)
            tot += c
            rows.append((c, name))
    return tot, rows


def print_counts(doc: str) -> None:
    """Print words by section, text and footnotes apart, and the totals."""
    tot, rows = section_counts(doc, footnotes=True)
    print("\n  word count by section (journal limit 2,000):")
    print(f"    {'text':>5s}  {'notes':>5s}")
    for c, f, name in rows:
        print(f"    {c:5d}  {f:5d}  {name}")
    text = sum(c for c, _, n in rows if n != "Abstract")
    notes = sum(f for _, f, _ in rows)
    abstract = sum(c for c, _, n in rows if n == "Abstract")
    print(f"    -----\n    {text:5d}  sections, text only ({text - 2000:+d})")
    print(f"    {text + notes:5d}  sections with footnotes")
    print(f"    {tot:5d}  with abstract and footnotes")
    if abstract:
        print(f"    (abstract {abstract} words)")


def main() -> int:
    if not SRC.exists():
        raise SystemExit(f"  {SRC.name} does not exist")
    raw = SRC.read_text(encoding="utf-8")
    t, kept = mask_comments(raw)
    n = count_marks(t)
    n_del = n["del"] + n["lyddel"] + n["mldel"]
    n_add = n["add"] + n["lydadd"] + n["mladd"] + t.count(r"\begin{addblock}")
    n_rem = n["rem"]
    if "--count-only" in sys.argv:
        acc = accept_marks(t)
        acc = re.sub(r"(?m)^[ \t]*\\(begin|end)\{addblock\}[ \t]*\n?", "", acc)
        acc = unmask_comments(acc, kept)
        doc = acc.split(r"\begin{document}")[-1].split(r"\end{document}")[0]
        print(f"  {SRC.name}: {n_add} kept span(s), {n_del} dropped span(s), "
              f"{n_rem} comment(s) accepted in memory; the file is untouched")
        print_counts(doc)
        return 0
    if not (n_del or n_add or n_rem):
        print(f"  {SRC.name} carries no markup; nothing to accept.")
        if "--count" in sys.argv:
            tot, rows = section_counts(
                raw.split(r"\begin{document}")[-1].split(r"\end{document}")[0])
            print("\n  word count by section (journal limit 2,000):")
            for c, name in rows:
                print(f"    {c:5d}  {name}")
            print(f"    -----\n    {tot:5d}  total  ({tot - 2000:+d})")
        return 0
    if dirty(SRC) and "--force" not in sys.argv:
        raise SystemExit(
            f"  {SRC.name} has uncommitted changes. This rewrites the file "
            f"in place, so commit first and the rewrite can be undone with "
            f"git checkout. Pass --force to override.")

    before = raw.split(r"\begin{document}")[-1].split(r"\end{document}")[0]
    # \del, \lyddel, \mldel and \rem (co-author comments never leave the
    # house) go with their content; \add, \lydadd and \mladd are unwrapped.
    t = accept_marks(t)
    t = re.sub(r"(?m)^[ \t]*\\(begin|end)\{addblock\}[ \t]*\n?", "", t)
    t = unmask_comments(t, kept)
    # The ulem preamble and the macros STAY: this file goes on living and
    # will be marked again next round. Only the uses are gone.
    SRC.write_text(t, encoding="utf-8")
    print(f"  {SRC.name}: accepted {n_add} \\add span(s), dropped {n_del} "
          f"\\del span(s) and {n_rem} \\rem comment(s), in place")

    if "--count" in sys.argv:
        after = t.split(r"\begin{document}")[-1].split(r"\end{document}")[0]
        tot, rows = section_counts(after)
        print("\n  word count by section (journal limit 2,000):")
        for c, name in rows:
            print(f"    {c:5d}  {name}")
        print(f"    -----\n    {tot:5d}  total  ({tot - 2000:+d})")
        was, _ = section_counts(before)
        if was != tot:
            print(f"    (before accepting it counted {was}, over-stating by "
                  f"{was - tot} words of struck text)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
