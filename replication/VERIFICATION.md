# Verification

What was checked, how, and with what result, against the manuscript at commit `46baab9` of
the manuscript repository (28 September 2026: `main_v3.tex`, `appendix_v3.tex`, the table
files in `tables/` and the figures in `figures/`). Every check can be rerun with the commands
given.

## 1. The code shipped for MONA is the code that ran

`python 0_verification/check_mona_scripts.py`

The register files were copied from the versions that ran and only their comments and
docstrings were rewritten. The check parses the shipped file and the as-run file into Python
syntax trees with docstrings removed (for R, token streams without comments) and compares them.
**Result: 67 of 67 identical** (28 September 2026). The as-run copies are `revision/mona/<file>` in the research
repository and, for the eleven runners through which the last register scripts were submitted, `revision/upload/<file>`, where they were staged for
MONA. The same check confirms the two files of `archive/submitted_design/` against their
originals. `3_register_mona/SCRIPTS.csv` records, per file, the SHA-256 of the copy that ran
and its syntax-tree fingerprint, so the check also runs on the package alone
(`--fingerprints-only`). Where a script changed between an export and the version shipped, the
change and why it does not affect an exported estimate are listed in
`3_register_mona/README.md` ("The code that ran"); the 26 September change to the R wrappers
(the retained observations added to a fit's output) is shown to leave every estimate unchanged
by the two exports of script 98, which `4_exhibits/26` compares estimate by estimate.

## 2. Every generated table is the table the manuscript prints

`python 0_verification/check_manifest.py` (rows of kind `table`)

**Result: 41 of 41 tables pass.** Nineteen are identical line by line to the files the
manuscript inputs. In the other 22 the printed file was copy-edited after it was built, on
28 September: minus signs typeset as minus signs, age ranges as en dashes, some labels and
notes reworded, and wide tables wrapped to fit the page. For these the check compares the
numbers in the table cells, in order, and every cell number is the built one. The builders of
Tables A2 and A5 were brought up to date the same day (Panel B's labels; row 9, the unscored
occupations added back), so both of those are identical line by line.

Figures were compared by rendering both versions to images. The three figures added in the
revision (Figure 2 of the paper, `fig2_age_profile_v4`; Online Appendix Figures A3,
`fig_posting_coverage_monthly`, and A6, `fig_prepath_female`) are pixel-identical to the files
the manuscript includes (2.5, 4.9 and 2.5 million pixels, none differing). Both panels of
Figure A2 are, since 28 September, the files the pack builds: scripts 11 and 12 now save them
without an alpha channel (`save_png_rgb` in `_common.py`), because a transparent PNG left a
blank page in the online appendix, and the manuscript's copies were replaced by the builds.
The flattened builds are pixel-identical to the earlier transparent ones laid on white. Every
other figure is unchanged since the 25 September check, where all were pixel-identical.

The table notes of the online appendix are the text the manuscript prints on 28 September.
Where a builder's text changed between versions of the manuscript only strings changed; the
estimates in every table are read from the exports. Where a table reports $\tau$ and the
exports do not hold it as a row, the builder computes it as the later-period term minus the
interim term and takes its standard error from the exported covariance of the two terms, after
checking that every exported standard error is the square root of its own diagonal.

## 3. Every number in the text agrees with its source

`python 0_verification/check_manifest.py`

`MANIFEST.csv` holds 419 numbers printed in the running text, captions and hand-typed notes of
the paper and the online appendix, each tied to the file it is computed from. A row passes when
the number appears in the manuscript and the source value rounds to it at the printed
precision. **Result: 411 PASS, 0 FAIL, 8 PENDING** (plus the 41 table rows above, all PASS).
The last-digit discrepancies the 26 September check found have since been corrected in the
manuscript (section 5).

The pending rows are numbers that no script of the package writes to a file, among them the
$R^2 = 0.998$ of the independent reproduction (`archive/`), the split of the 2,844
advertisements of the 2026 archives dated outside the half-year (2,657, 100 and 187), two
readings of printed figures (the "eight" log points of Table A17 and the first-quarter
ratios of script 107's summary), and the precision and recall of the remote-work text
rule on hand-read samples (about 94 and 90 per cent; the rule's agreement with the structured
field is in `2_postings/extensions/results/l50_remote_validation.csv`). The counts of
unscored occupation codes (3 military, 26 managerial of which 25 lack the split into levels, 2
other) and their 3.7 per cent of advertisements, pending until 28 September, are now written
by `2_postings/24_unscored_codes.py` and pass. Every MONA run the manuscript reports has
returned; the last, script 102 (month-of-year terms), is Table A26, Panel G.

## 4. The public tiers reproduce from the archives

`bash run_public.sh --no-download`, on a clean copy of the package (25 September), and the
five scripts added on 26 September (`2_postings/19` to `23`) run on that copy's outputs.

**Result:** the 12 public-data tables of the 25 September check remain identical to print; the
four tables the new scripts write (Tables A5, A6 and A9 of the online appendix, and A37 with
its relabelled headings) are identical to print; the result files the earlier check compared
are unchanged; 45 minutes in all. `2_postings/21` re-streams the two 2026 closed-quarter
archives for the positions advertised and reproduces `03`'s advertisement counts cell by cell
(2,345 cells, 289,601 advertisements). Two facts about the inputs belong here:

- The occupation-by-month counts the paper's figures and regressions use were built on
  24 February 2026 and included 50 advertisements from JobTech's live feed (one in October
  2025, one in November, 48 in December). Rebuilding the counts from the archives alone
  changes 86 cells and moves the posting estimates by at most 0.00005; no printed number
  changes. The package ships the February counts
  (`data/raw/postings_ssyk4_monthly_2026-02-24.csv`) so that the exhibits reproduce exactly,
  and `1_data_public/02` rebuilds and compares them.
- JobTech republished the 2025 annual archive after the paper's download; the two files differ
  in bytes but hold the same 582,241 advertisements and the same counts.

The two estimation scripts behind the realised remote-work columns of Table A9 ran in the
research repository on inputs the package does not ship (`2_postings/extensions/README.md`);
`2_postings/22` checks that their AI-only baselines equal those of `03` and `14` before it
builds the table from their results.

The employer counts of Online Appendix Part V are not shipped; `2_postings/00` rebuilds them from
the archives. On 28 September 2026 a rebuild from the same archives with the paper's key
reproduced the paper's file in every cell once the cells that file lists once per archive were
summed (1,881,167 cells, 2,713,590 advertisements, 72,513 entry-level, no cell differing), and
scripts 14, 15 and 16 run on the rebuild write
result files and Tables A37 to A39 byte-identical to those from the paper's file.

## 5. Inconsistencies between the manuscript and its sources

Found by the manifest against the 26 September manuscript, each a last-digit matter, and corrected
in the manuscript since; none remains in the 28 September check:

- **Online Appendix III.2, the age profile:** "87 and 80 per cent of the same-sample
  $-0.041$". Table A26 prints the same-sample $\tau$ as $-0.0405$; the export holds
  $-0.040471$, which rounds to $-0.040$. The text rounds the four-decimal print rather
  than the value.
- **Online Appendix III.2, the sexes:** "6.5 standard errors under employer clustering and
  5.2 under industry clustering". The exports give $0.071381/0.010874 = 6.56$ and
  $0.071381/0.013566 = 5.26$, so 6.6 and 5.3; the text's figures follow from the rounded
  $-0.071$, 0.011 and 0.014 of Table 1.
- **Online Appendix IV.3:** "moves the coefficient by $-0.012$ at the 2021 truncation".
  Table A35 prints $-0.0115$; the export holds $-0.011475$, which rounds to $-0.011$.
- **Online Appendix VI.1:** "the gap between the groups narrows by 0.026 percentage
  points". On the unrounded shares the narrowing is 0.0269 points; 0.026 is the difference
  of the printed three-decimal shares ($0.066 - 0.040$). Table A43 itself prints the
  difference row as the difference of the printed shares, which the builder reproduces.
- **Online Appendix Table A43, last row:** the printed file gave $-0.0565$ (0.0111) for the
  female differential under the second allocation; the export holds $-0.056447$, so
  $-0.0564$, which the printed file now shows.
- **Online Appendix IV.3:** "the observations each fit retains ... differ by under two per
  cent across them". At the 2021 truncation the spread is 1.5 per cent of the input cells and
  2.3 per cent of the retained cells; at 2022, 0.9 and 0.9. The manifest reads the statement
  as a share of the input cells (row OA272), on which it holds.

Carried over from the 25 September check and still true:

- **Online Appendix Figure A2, panel (a)** is drawn on the submitted version's window, October
  2019 to February 2026, whose last two months come from the live feed; the appendix does not
  state the window. Panel (b) is drawn on the current window (`2_postings/19`).
- **Online Appendix Table A36** gives 2.5 per cent of resolved codes as carried back from
  2015 to 2018, a share of codes, and 7.4 per cent for the average employer, the figure script
  82's summaries print; both are typed in the builder's note.
- **Script 86**'s exported summary reports that a four-decimal agreement check failed (by 5 to 11
  units in the fifth decimal) and declines to draw the path; Figure A5 and Table A17 draw it.
- **Figure 3**'s builder reads script 68's export for the set of quarters on the axis only.

Resolved since the 25 September check: Table A7's label ("one-digit occupation group $\times$
month-of-year") now matches the code of `2_postings/06`; the non-match series of Online
Appendix VI.1 is rebuilt from the raw declarations by script 99 (Table A44), and the
submitted version's 9.2 to 10.5 per cent, whose numerator and denominator were not
commensurable, is no longer printed as a current figure.


**1 October 2026: file names.** After the resubmission, version suffixes were dropped from the nine exhibit files (`fig2_age_profile_v4`→`fig2_age_profile`, `fig2_spreading_monthly_v3`→`fig3_monthly_path`, `fig2_spreading_v3`→`fig3_quarterly_path`, `figA2_first_stage_v3`→`figA2_first_stage`, `figA3_event_study_v3`→`figA3_event_study`, `figA5_event_study_quarterly_v3`→`figA5_event_study_quarterly`, `figA6_rambachan_roth_v3`→`figA6_rambachan_roth`, `table1_headline_v3`→`table1_headline`, `tableI2b_sumstats_postings_v3`→`tableI2b_sumstats_postings`). The record above keeps the names in force when it was written; MAPPING.csv and MANIFEST.csv use the new names, and check_manifest was re-run on them.


**15 October 2026: known issue, deferred to the next revision round (lab SSYK audit).** In `revision/mona/mona_common.py` (lines 454 and 499) the occupation is chosen by `COALESCE(i23.Ssyk4_2012_J16, i22…, i21…)` before `****` is cleared, so a `****` in 2023 blocks a valid 2022 code and the worker counts as uncoded. It feeds scripts 39, 42, 44, 46 and 98. Script 82 (`_clean`, line 658) already clears `****` first for its own route. Not fixed now: changing the code without re-running would break the code-to-number link of the resubmitted manuscript (V14). At the next round: clear `****` (and `0000`–`0002`) in each year's column before the COALESCE, re-run the five scripts, and report how many workers gain a code. Likely small; size unknown.

## 2026-12-05: diff audit (/audit-diff), lane 43 (script 112, destinations), MONA pre-upload

- **Scope:** 59e8165..0b4a1f4, revision/mona/112_destinations.py (T1, new), run_lane43.py (T2), staged copies in revision/upload/.
- **Method:** one clean-context auditor (general-purpose agent, Opus), the /audit-diff contract verbatim, MONA mode (V11, V7); it also re-ran the dry run with three further seeds.
- **Verdicts:** (1) correctness: no estimate-moving defect; three label defects, one shares defect. (2) populations/merges: N not observable before the run; merges safe (set use, 1:1 after main-job dedupe). (3) manuscript: no consumer yet. (4) stale outputs: clean. (5) silent changes: clean. (6) V11: one suspected thin-cell risk. (7) V7: staged copies identical, hashes match.
- **Findings (10, none dropped):** F1 link-rate label (CONFIRMED, Low): fixed. F2 docstring years 2019-2023 vs 2024 (CONFIRMED, Low): fixed. F3 summary printed POST even if 2024 dropped (CONFIRMED, Low-Med): fixed. F4 unobserved study split exported as 0 (CONFIRMED, Med): now NaN. F5 post years mixed the launch straddle with the later window; study test lies around the launch (CONFIRMED, Med): payroll post now 2023-24, 2022 reported only; study post 2022 stated as "around the launch, not the later window". F6 gate validates the pull, not the analysis N (CONFIRMED, Low): label fixed. F7 base employers must survive into 2021, understating closure exits in 2019-20 (SUSPECTED, Low): open, read as a caveat. F8 D_* caches reused on rerun (SUSPECTED, Low): open, delete before an intentional rerun. F9 destination cells of 1-4 persons recoverable as share x n (SUSPECTED, Med, V11): fixed, such cells now blanked. F10 NULL employer counted as a job (SUSPECTED, Low): fixed, excluded in SQL.
- **Fix check:** a fix introduced a bug (study outcomes filtered out their only post year), caught by the dry run and corrected; dry run 22/22 after all fixes.
- **Adjudicator:** Claude, first pass. Magnus signs off any not-confirmed verdict.

## 2026-12-07 (drafted 5 Dec evening): round-4 numbers into the OA, skeleton and letter

- Scope: new `revision/local/l72_oa_tables_round4.py` writes seven tables into the paper repo
  (Table 1 with two columns; OA levels by quartile, paths from 2019, bounds, monetary score,
  inclusive score, the 2023Q1 rise). Inputs: lanes 41a-c, round-3 lane 32 (via l71), l70 bounds,
  the script-83 window export in `3_register_mona/exports/`. `l20_strip_markup.py` now also takes
  `appendix` and `skeleton` and drops `addblock` wrappers.
- Check: l72 reproduces every number the letter already quoted (levels -8.9; pooled yearly
  path means; 14.1% overlap; 93.1/96.5; Table 1 column 2) except one set: the 2023Q1-rise ratio
  gaps, which the draft letter of 5 Dec gave from an uncommitted calculation (-5.7/-4.3/-5.1/-0.9).
  The committed values (-5.6/-4.4/-4.6/-0.8) replace them in letter and digest (V14); reading unchanged.
- New OA prose: prose_check clean of tics, lab words and nulls-as-fact; clean-context critic
  (write-paper, qualified 5 Oct) 18 MUST / 37 CONSIDER; the MUSTs fixed except where noted to ML
  (headline-style section titles, hand-typed main-text numbers in table notes).
- Adjudicator: Claude, first pass; ML signs off.

## 2026-12-05 (evening): diff audit (/audit-diff), lane 44, script 113 (arrivals, occupations, education)

- Scope: c96a4c9~1..c96a4c9 (113_arrivals.py, run_lane44.py, staged copies, MANIFEST, test). MONA pre-upload mode.
- Method: one clean-context general-purpose auditor, the skill's contract verbatim.
- Verdicts: correctness clean (arrival identities, timing, main job, LPM, schema); populations one note per
  education choice; manuscript clean (no number yet); stale outputs clean; silent changes clean (no cache-name
  collision; 112 server copy matches); output control one finding; staged copy clean.
- Findings, all with file/line/quote (0 dropped): A CONFIRMED Medium, blanked cells recoverable by subtraction
  (counts add up; occ shares x n) -> FIXED: complementary suppression of the whole year-sex-group in every
  education row; every occupation share and its complement checked, row blanked. B SUSPECTED Medium, missing
  education folded into no_postsec -> FIXED: separate 'unknown' group, share logged per year. C SUSPECTED
  Medium, 2024 education from 2023 (asymmetric) -> FIXED: every year reads the level at the end of t-1
  (Individ_2018 Sun2000niva_old for 2019). D Low: 113's occupation shares are not the national spotlight's
  estimand; noted for the write-up. E Low: m:1 assumed -> duplicates counted and noted. F Low: n_persons was
  person-years -> renamed n_person_years. G Low: fixture did not exercise A/B -> test now has 5% unknown
  education and direct suppression checks; 27/27 on seeds 113, 1, 2.
- Adjudicator: Claude, first pass; ML signs off.

## 2026-12-05: lane 44 exports into the manuscript (l74)
Scope: revision/local/l74_arrivals_table.py (new, T1) writing canaries-sweden-paper/tables/tableA_arrivals.tex
from the filed exports revision/output/round4_20261205-lane44/ (hash-matched to the Downloads copy, then removed).
Check: every number in the new OA paragraphs (sec:destinations), the skeleton box, letter E1 and the brief traced
to the table or to arrivals_did.csv / occ_shares.csv (V14): -0.024 (0.006), 0.349, 7% = -0.0243/0.3485;
-0.018 (0.005); -0.007 (0.004); "about three quarters" = 0.0176/0.0243 = 0.72; -0.014 / -0.015; 16.0/11.0;
2.3/7.4; person-years and employers from arrivals_did.csv. Shares in Panel B are among those with a code
(denominator as in 113 occ_shares). The national spotlight is kept as a separate estimand in the text.
Adjudicator: Claude, first pass; Magnus signs off.

## 2026-12-05: separations decomposition (l75)
Scope: revision/local/l75_separations_mirror.py (new, T1) writing canaries-sweden-paper/tables/tableA_sep_mirror.tex
from replication/3_register_mona/exports/2026-09-29_1317_s109/occ_route_plain_flows.csv (n_emp, n_sep by
quartile x age band x pre/post). Numbers quoted in OA (How the young leave and arrive), letter E1, skeleton and
brief: 13.5 (13.54/13.44), 12.0 -> 11.1, older 0.4 and 0.3 points (4.82-4.39, 4.75-4.43), +4.6 = +4.3 young
+0.3 older. Raw totals, no controls; the window (2022-23 vs 2024-25) differs from Panel D's contrast and the
text says "raw totals". Separation definition checked against 109 docstring (present, absent the next month).
Adjudicator: Claude, first pass; Magnus signs off.

## 2026-12-05: diff audit (/audit-diff, mona mode), lane 45 (script 114)
Scope: f6d060a..bd0034b (114_margins.py T1, run_lane45.py T2, test_114_margins.py T2, staged copies). Method: one
clean-context general-purpose auditor (Opus 5.5), contract as in the skill. Verdicts: 1 correctness two labelling
findings; 2 populations clean (N 1,248,643 / 78,173 from the lane 43/44 exports; industry map m:1, unique by 80's
build); 3 manuscript none consuming yet; 4 stale clean; 5 silent clean bar F5; 6 output control F4; 7 staged copy clean.
Findings (none moves a coefficient; the gate pins all ten against the exports, EXPECT checked digit for digit):
F1 Medium CONFIRMED, verdict (1) printed "A FINDING" without the sex condition -> fixed (requires both).
F2 Low CONFIRMED, verdict (2) lacked a sign check -> fixed (negative and |t|>=1.96 under both).
F3 Medium CONFIRMED observation: 114's 'left' (young at top vs young elsewhere, per person, half year) is not the
appendix's "separations of the young against older colleagues, imprecisely once clustered by industry"; any text from
114 is a separately worded claim, not industry-clustered support for that sentence. Open, for the text.
F4 Low/Medium CONFIRMED: 113's duplicated-id notes (counts 1-4) would land in 114_summary.txt; docstring overclaimed
-> fixed (counts 1-4 in notes and the unresolved count print as "fewer than 5"; docstring corrected).
F5 Low CONFIRMED: no schema check if a cache were missing -> fixed (cache check first; 112/113 schema checks if any missing).
F6 Low SUSPECTED: 'both' omitted female:top -> fixed (added); test checks 'both' lies between women and men.
F7 Low CONFIRMED: test docstring misdescribed the leavers -> fixed.
Dropped by the filter: 0. Re-test after fixes: 21/21 on seeds 114, 1, 2. Adjudicator: Claude, first pass; Magnus signs off.

## 2026-12-05/06: lane 45 results and a window mismatch (finding against our own text)
Lane 45 (114) ran clean: all ten lane 43/44 coefficients reproduce; arrivals sex gap -0.0243 holds with industry SE
0.0070. By sex, the gap comes from young men's arrival share at exposed employers rising (+0.0228) while women's did
not move (-0.0015); leaving shows no change (both +0.0035, SE 0.0064). Lanes 43/44 compare with 2020-21 (the paper's
second-column window); over the headline window (vs 2022) the raw flows from the exports show no sex gap in arrivals
(+0.7) or leaving (+0.6), while the stock gap is driven by young women at exposed employers (-10.6 log pts).
Finding: the "fewer young women arrive" sentences in OA, skeleton, letter E1 and brief state a level fall that the
by-sex rows do not show and use a window other than the headline's. Status: OPEN, held for ML. Prepared: 114 with a
window override (CANARIES_114_PRE; default unchanged, so lane 45 reproduces) and run_lane45b.py (base Sept 2022,
coefficient gate off); test 24/24 on seeds 114, 1, 2, 3.

## 2026-12-06: diff audit (/audit-diff, mona mode), lane 46 (script 115), and the 26-30 band
Scope: a0676bc..a55a5d5 (115_stock_account.py T1, run_lane46.py T2, test T2, staged copies). One clean-context
general-purpose auditor (Opus 5.5), contract as in the skill. Verdicts: 1 correctness clean bar F1; 2 populations clean
(stock = lane 44's n_stock construct; gate-2 constants checked 24/24 against arrivals_counts.csv; merges 1:1 on
person); 3 no consumer; 4 stale clean (new cache names); 5 silent clean; 6 output control F2; 7 staged copy clean.
F1 Medium CONFIRMED: 'left'/'new' booked main-job switches within the same employer -> fixed: new channels 'demoted'
(main job elsewhere, record kept at the employer) and 'promoted' (record there in t, main job elsewhere then).
F2 Medium SUSPECTED: per-transition gap values could narrow a blanked account count -> fixed: gap values for any
window containing a transition with a blanked row are suppressed (summary and gap.csv). The test world showed it fire.
Dropped by the filter: 0. Added after the audit at ML's request: the 26-30 band (CANARIES_115_BAND; pulls ages 25-30;
own caches D_*_2630; gate 2 not applicable, gates 1 and 3 apply), run as stage 2 of lane 46 via
115_stock_account_2630.py. Test: 22/22 on seeds 115, 1, 2 (both bands; brute-force recount equal in both); one
unplanted channel crossed the 'carries' threshold on two seeds, the expected rate with ~18 channels at 5 per cent.
Adjudicator: Claude, first pass; Magnus signs off.

## 2026-12-06: lane 46 stage 1 results (script 115, ages 22-25), read against the gates
Exports filed (gitignored) at revision/output/round4_20261206-lane46/output_115/, hashes matched, original deleted.
Gate 1 exact (six Septembers); gate 2: 24 of 24 stocks reproduce lane 44; gate 3: identity in 20 of 20 cells. FAILED: none.
Check by Claude: TOTAL diff -7.68 recomputed from account.csv by an independent local pandas pass (same value);
four-cell split computed there (digest, lane 46 entry). Stage 2 (26-30) not yet exported. Status: stage 1 CLOSED, stage 2 OPEN.

## 2026-12-06: lane 46 stage 2 (26-30) filed; export name collision and fix
The two stages wrote identically named files in separate folders; the MONA export flattened them into one zip with
duplicate names, and the unzip kept only one set. Both sets recovered from the zip by entry order. Identity proven by
cross-check: each summary names its band in line 1; all 20 gate-3 cells and all 19 gap rows match its own CSVs and
fail against the other set (both directions tested). Fix (class): 115 now writes 115_summary_2630.txt, account_2630.csv,
gap_2630.csv, 115_log_2630.txt, 115_schema_check_2630.txt for ages 26-30 (22-25 names unchanged); run_lane46 marker
updated; test 22/22; upload copies resynced. Stage 2: gates 1 and 3 pass, FAILED: none. Status: lane 46 CLOSED.

## 2026-12-06: diff audit (/audit-diff, mona mode), lane 47 (116_pay.py; 115 September-to-May variant)
Scope 1a80d2a..78c9e1d. Method: one clean-context general-purpose auditor, contract as in the skill. Adjudicator: Claude (first pass); Magnus signs off.
Verdicts: correctness one finding; populations clean (116 stocks = lane 46 n_start, 48 + 40 expected cells cross-checked
against exports, 0 mismatches); manuscript none in scope, docstrings F1-F3; stale outputs clean; silent changes clean
(Sept-to-Sept path of 115 unchanged; stages are separate subprocesses); output control clean with F4; staged copies clean.
Findings, 0 dropped by the filter:
- F1 High CONFIRMED: occupation outcomes dated September though LISA codes refer to November; cohort 2021 (Nov 21 -> Nov 22)
  was in 'before'. FIXED (5f9e111): occupation dated November; before = changes ending by Nov 2021 (t 2019-2020), after =
  a change wholly after the cut (t 2022); t 2021 left out.
- F2 Medium SUSPECTED: May 2025 is preliminary. FIXED in part: docstring says so; summary prints records per person May vs
  the September before for 2022-2025. Settles on MONA from that line.
- F3 Low CONFIRMED: emp_* wording (total pay, not any record). FIXED.
- F4 Low SUSPECTED: mean x n of 0/1 cells reveals a count; SEs exported for blanked values. FIXED: 0/1 means blanked if a
  count with or without the outcome is below 5 in any cohort; SEs blanked with their value.
- F5 Low CONFIRMED: runner staleness check does not watch 115/112 for 116. Docstring note added.
Same commit, at ML's request: outside employers as a third origin group (employer bootstrap only for its contrasts);
dlog50 (floor = half the month's median) as a check on dlog. Tests (116, 115 incl. May variant) pass on seeds 116/115, 1, 2.
Second audit of 78c9e1d..5f9e111: running.

## 2026-12-06: lane 47 v2 (116 rewrite after the ChatGPT review; 115 fixes) - reviews before upload
1. ChatGPT 6 Pro cross-vendor review of 2bd9498 (6 findings on code, 14 on fit to purpose, 6 on disclosure):
   notes/chatgpt-code-review-lane47_2026-12-06.md, with dispositions (most ADOPTED; B7 cumulative earnings DEFERRED;
   B12 multiway clustering DECLINED for this lane, limitation stated; C6 out of scope).
2. Diff audit (/audit-diff, mona mode) 2bd9498..5f0e677, clean-context auditor: no crash path, no disclosure route,
   staged copies exact. Findings: F1 (Med) results printed in the summary after a failed gate - FIXED (116 and 115);
   F2 (Med) May-2025 floor reference lacked 22-year-olds - FIXED (BORN to 2003); F3 (Med) bootstrap finite-draw shares
   on blanked rows - FIXED; F4 (Low) run id not on schema check / 115 - partly (summary and CSVs carry it in 116);
   F5 (Low-Med) docs: Holm over fewer than 24 when suppressed, gate 3 only at t, n_old counts records - FIXED
   (gate 3 also at t+1; docs); F6 (Med) epay selected sample not flagged - FIXED (docs, summary); F7 (Low) person
   dependence across cohorts/bands unstated - FIXED (docs, summary); F8 (Low, SUSPECTED) May wrappers unchanged -
   no output_115_may exists on MONA yet (first run), so no stale skip.
Tests after the fixes: 116 44/44, 115 39/39 (earlier: three seeds each on the pre-fix commit). Adjudicator: Claude.

## 2026-12-06: lane 47 run 1 (exported 10:08): 115 May stages passed; 116 failed at its employer-pay pull
- 115 September-to-May, 22-25 and 26-30: gates 1-3 all pass (12 September/May pair checks exact, 24 start stocks = lanes
  44/46, identity in 24 cells), FAILED: none. Filed revision/output/round4_20261206-lane47/ (hashes matched, original deleted).
- 116: 'invalid floating point operation' (SQL Server 3623) in q_epay: LOG evaluated before the pay >= 10,000 filter
  (SQL Server does not guarantee predicate order). No analytical file written (A2 worked). FIX: LOG inside CASE, HAVING.
  Re-upload 116_pay.py and resubmit run_lane47 (the finished May stages are skipped; pay pulls already cached).

## 2026-12-06: lane 48 v2 (117 after the ChatGPT review) - diff audit before the first MONA run
ML had not run lane 48, so every adopted ChatGPT item (notes/chatgpt-code-review-lane48_2026-12-06.md), the NEW SQL ones
included, went into 117 v2 (e0dce70): yearly employer classes (September 2019-2024) at a fixed numeric 2019 cutoff with
unknown-industry and coded-share rules; SSR's LPM computed exactly from cells (test: equals individual OLS, coefficients and
HC1 SE, to 4e-16); exact split of the field slope by employer category (parts sum to the slope); common-field women-men
slopes with field bootstrap; seven destinations at 5,000 and 6,000 SEK; graduates inside the 115 22-25 account (part E);
joint disclosure; internal tables outside the export folder; versioned caches.
Diff audit (/audit-diff, mona mode) 593adff..e0dce70, one clean-context general-purpose auditor, contract as in the skill.
Verdicts: correctness one Medium; populations not observable (no run yet), merges m:1 with the key uniqueness raised;
manuscript no consumer; stale outputs none (one possible v1 file, F4); silent changes intended (v2 caches redo all pulls);
output control clean but F3, F6; staged copies byte-identical, hashes match. Late-failure risk low (per-part try/except,
internal tables before the gate check). Findings, 0 dropped by the filter, all FIXED in the follow-up commit:
- F1 Medium CONFIRMED: part E chose the main job after summing pay within employer; 115 takes the single highest record.
  FIXED: E uses 112.main_job on raw records (115's rule); A-C keep the summed rule (SSR: highest-paying job).
- F2 Low: 6,000 SEK not applied to earnings if employed. FIXED: earn_c6 added (test check).
- F3 Low: docstring claimed no 'all' share in B. FIXED (docstring states what B and C publish).
- F4 Low SUSPECTED: v1 grad_reconcile.csv could survive. FIXED: deleted at start.
- F5 Low: duplicate industry-key ids resolved silently. FIXED: counted in NOTES.
- F6 Low SUSPECTED: rounded account counts could bound a blanked cell by differencing. FIXED: 115's whole-row rule
  (any component 1-9 blanks its side x sex x top x status row).
Test after the fixes: 35/35 on seeds 117, 118, 119. Second ChatGPT round not run (time; the v1 review's items are what v2
implements). Adjudicator: Claude, first pass; Magnus signs off.

## 2026-12-06: lane 47 runs 2-3 and lane 48 runs 1-2 filed; lane 48b staged
- Lane 47 run 2: gates 1, 2, 4 exact; gate 3 failed (26-30, cohorts 2021-22: no current occupation code in Nov 2022/2023
  in any headline cell) and blocked the pay results. FIX (fffa8ca): gate 3 blanks the occupation outcomes of that cohort
  and band, noted. Run 3: FAILED none; primary family 24/24, Holm rejects 4. Filed round4_20261206-lane47/output_116/
  (occ_coverage.csv not exported). SsykAr diagnostic: current share 39-61 per cent by LISA year; the 26-30 zero is OPEN.
- Lane 48 run 1: ValueError (duplicate person rows in Individ student aid). FIX (fffa8ca): one row per person (largest
  aid). Run 2: FAILED none; filed round4_20261206-lane48/run2/. Gates: SSR-Q4 25.0 per cent; 78.8 per cent of its 2019
  workers at our headline top; field coverage 94-99 per cent; link 89-92 per cent.
- FLAG (Claude): A's earnings slope is about -100 per cent per unit of exposure already in outcome year 2021 and flat
  after (SSR: zero to 2023). A level shift from the first comparison points at a construction break between base 2018
  and 2019 (aid percentile switches to the modern scale in 2019; 2017-18 field read from Individ_2019; cohort size
  74,430 -> 66,680). Lane 48b (1d97ead) tests it: base 2019, own-year field, old-scale aid variant. A NOT usable until then.
Tests: 116 45/45, 117 36/36 (three seeds, and on the old scale).

## 2026-12-06 — lane 48b run

- Lane 48b (117 v2 + old-aid-scale twin): both `FAILED: none`. Base-2019 A slopes near zero in 2022-25 (all earn -0.9 to +19.7, SE 7-19); base-2018 slopes stay near -80 to -100 under the old aid scale too, so the 2018 break is not the aid scale; it sits with the 2017-18 cohorts (field read from LISA 2019). Read: base 2019 is the usable A; no exposure-graded decline.

## 2026-12-06 — diff audit (/audit-diff, MONA mode): lanes 50 and 51

- Scope: 9edfff2..c0726ed (117 part E fixed-width pool, run_lane50) and 1577678 (new 119_office_channel.py, run_lane51). Method: one clean-context general-purpose auditor, contract verbatim. Adjudicator: Claude, first pass.
- Verdicts: correctness 2 findings; populations: gate panel 947,525 person-years / 66,925 employers (45b), fit N not observable; docstrings 5 findings; stale outputs clean on MONA; silent changes clean (scheme column); output control: low-risk differencing (F6); staged copy matched for lane 50.
- F1 High CONFIRMED: 119 counted 82's forward (2020-21) codes, contrary to its docstring. FIXED: backward arm only (source_year 2015-2019), share noted; test plants forward-only rows.
- F2 High SUSPECTED / F3 Medium CONFIRMED: tie rule could make stem_hi constant and still give a verdict; rule not in the docstring. FIXED: splits recorded; a split outside 20-80% of person-years is degenerate and the verdict refuses; rule written into the docstring; unit check in the test.
- F4 High CONFIRMED: lane 50's 'recent' pool used the earliest degree (cand), so its width drifted. FIXED: classified by any degree (allg from every cohort); test world now has 300 two-degree persons and the old code FAILS the recount (420 vs 472) while the new passes.
- F5 Low: graduates_later rows no longer duplicated under 'recent'. F7: 117 docstring updated. F8: no cells written after a failed gate; a gate that did not run is a FAILURE. F9: wording; zero-padding of ssyk3. Secondary specs that cannot be fitted are NOTES, not FAILURES (READ_SPECS).
- F6 Low NOT FIXED (accepted): nested schemes allow differencing a blanked 'recent' row from by_t; counts rounded to 10, so uncertainty about +-15; no 1-4 count is pinned.
- F10 Low: lane 50 could be skipped if the upload keeps an old file time; check run_lane50_log says RUN.
- Tests: 117 40/40, 119 28/28 on seeds 119, 7, 8. Staged: 117_graduates.py bba23524, 119_office_channel.py 16925ae2, run_lane51.py 0d5552b7, run_lane50.py ec80ca60.

## 2026-12-06 — diff audit (/audit-diff, MONA mode): lane 52 (110 part H at ages 26-30)
- Scope: HEAD 0827b3e + working tree: CANARIES_110_BAND switch in 110_second_round.py (part H only off 22-25; no gate there, stated), new run_lane52.py. One clean-context general-purpose auditor, contract verbatim; adjudicator Claude.
- Verdicts: correctness clean (band reaches skeleton, tag, vcov name, summary; same older bands and fixed effects as Table 1's 26-30 row; other parts refuse another band); populations not observable (expect n at or above 41b's 104,217 firms); default 22-25 behaviour unchanged; output control clean; staged copy updated after the audit.
- Findings: three Low wording (read rules, summary title, log line; docstring export list) — FIXED. Pre-existing Low: inventory requires caches part H does not use (fails early, not late).
- Tests: test_110_second_round ALL PASS incl. two new 26-30 checks. Staged: 110_second_round.py, run_lane52.py (MANIFEST).

## 2026-12-07 — lane 52 run (110 part H at 26-30) filed and read
- Exports in revision/output/round4_20261207-lane52/output_110s2630/ (gitignored): `FAILED`-free summary, 18.1 min. Panel: 117,090 employers (= Table 1's 26-30 row), 43,133,634 observations. No gate (no published sex row), stated in the summary.
- Women minus men: tau +0.0116 (0.0074), later vs reference +0.0019 (0.0115); women tau -0.0350 (0.0072), men -0.0466 (0.0082). Read: the sex gap is a 22-25 result.
- Into the OA as Table sex2630 via l72 (sex2630()), letter E1 and skeleton; whether Table 1 carries the rows is the authors' decision.

## 2026-12-07: release gate items 1-3, step 2 of 3: round-2 MONA scripts into the package (V7)
- Shipped in `3_register_mona/scripts/`: 110, 112, 113, 114, 115 (and its three wrappers), 116, 117, 119; runners run_lane41a-c, 43-47, 45b, 50-52; and run_lane40 (script 109, shipped since 29 Sep but its runner and master entry were missing). Not shipped: 111 (never ran), 118/118b (internal, no exhibit reads them), 117_graduates_oldaid and lanes 48/48b (superseded; no exhibit reads them).
- `check_mona_scripts.py`: 92 of 92 IDENTICAL against the as-run copies, and 92 of 92 with `--fingerprints-only`.
- Code at each export vs shipped, reconstructed from the staged versions on branch `backup/pre-scrub-2026-12-06` (main was squashed on 6 Dec; the branch is LOCAL ONLY and must be kept): same code for every export except 110 in lanes 41a-c (band switch, default unchanged), 114 in lane 45 (window switch, default = lane 45's window; lane 45's summary carries 8d27c7d's 'fewer than 5' wording, which identifies the version), 115 and run_lane46 in lane 46 (May variant, file suffixes, small-count masking; lane 47 on the shipped code reproduces all 24 September start stocks at both ages). Function-level AST diffs read in full for all four. 117: lane 50 (shipped code) reproduces every lane 48b file to the digit (run_id aside), so the exhibits read lane 50.
- `master.py`: chapter 11 (15 jobs) generated from the runners' own environment (no hand transcription); script 109 added to chapter 4; `zens_ssyk3.dta` declared as a non-redistributable input (Zens et al. shared privately), with a note, not a refusal, when absent; dry run of chapter 11 clean. One docstring-only fix in the shipped run_lane41a.py (invalid escape `\z`), still IDENTICAL in code.
- Open in this gate: round-2 docstrings are the working versions, not yet rewritten for a reader (V15 at release); item 1 (exhibit scripts l70-l80 into 4_exhibits) and item 3 (MAPPING/MANIFEST on the final text).
- Adjudicator: Claude, first pass; Magnus signs off.

## 2026-12-07: release gate items 1-3, step 1 of 3: round-2 exhibit builders into the package (V1, V10, V14)
- Ported l70 (R), l71, l72, l74, l75, l80 to `4_exhibits/30-35` and l73 to `5_occupation_register_public/04`; only path blocks changed (round-2 exports from `config.EXPORTS_R2`, the lane-32 export from the shipped `2026-09-23_1234_s86`, which is byte-identical to the filed copy; outputs to `output/`). l77 (print-only diagnostic) and l78/l79 (education tracks, internal) not ported.
- Check: run against the filed exports, every output identical to what the manuscript inputs today: 19 of 19 table files byte-identical with `canaries-sweden-paper/tables/`; the three HonestDiD CSVs byte-identical with the filed run; the three response figures pixel-identical when rendered. The spotlight table is identical although the package's `postings_ssyk4_monthly.csv` differs from the research repo's copy (the rows it reads agree).
- `run_all.py`: R step added; 30-35 skipped with a note when the deposited exports are absent (tested both ways); round-1 `check_manifest.py` still 452 PASS, 0 FAIL, 8 PENDING.
- Open: exhibit names and numbers settle when Lydia hands over the text (step 3); MAPPING/MANIFEST rows for round 2 then. Adjudicator: Claude, first pass; Magnus signs off.

## 2026-12-07: the monetary-sensitivity input becomes public (Zens, Böck and Zörner 2020)
- Böck posted the occupation-level responses (https://mboeck11.github.io/data/ZensBoeckZoerner_MPexposure.zip) and confirmed the units: percentage-point deviations of each group's unemployment rate. The two CSVs in the archive are byte-identical to the copies shared on 2 Dec (SHA-256 pinned in `1_data_public/06`). The archive's README asks for citation and states no other terms; the package downloads the CSVs, does not ship them.
- Shipped: `3_register_mona/inputs/zens_ssyk3.dta`, byte-identical to the file MONA read (110 pins fd496620...); the crosswalk shares (`data/raw/zens_crosswalk/`, our aggregate) and the three BLS/SCB keys they use (`data/raw/crosswalks_zens/`). Not shipped: Webb's two files (behind his registration page).
- Ported l67 to `1_data_public/05` and l69 to `06` (paths only, plus the download and hash check). Checks: 06 from the public download rebuilds the score with contents identical to the shipped file (145 rows, exact); 05 with Webb's files reproduces all three shipped share files byte for byte; without them it stops with a note. `master.py` now lists the file among the shipped inputs; check_mona_scripts 92/92.
- Removed the same day: data/raw/zens_crosswalk/zens_groups_occ1990dd.csv (carried Webb's lswt2010 by occ1990dd); now gitignored and rebuilt locally by 05. It remains in commit ff719d7 of the public history: removing it there needs a force-push (ML's decision). 06 unaffected (rebuild identical).

## 2026-12-10 — diff audit (/audit-diff, MONA mode): lanes 55a/55b (script 120, ages 31-49 as the older group)
- Scope: 4afed42~1..4afed42 (script 120, runners then named 53a/53b, test, staged copies, MANIFEST). One clean-context general-purpose auditor, contract verbatim; adjudicator Claude (first pass; ML signs off). Lanes renumbered 55a/55b afterwards (3b07907 + 0bf9811): 53 and 54 were the 7 Dec designs ML decided not to run.
- Verdicts: correctness clean on the estimates (beta_L = rb + post reproduces lane 37a and Table 1 column 1: -0.0418772; women minus men -0.0915 (0.0166)); populations not asserted, N from lane 37a for P0-P2 (104,217 / 98,508 employers at 22-25; 117,090 / 112,114 at 26-30), P3 and S1-S3 not observable before the run; manuscript clean (no number depends on 120 yet; Table A41's note must change when beta_L enters Panel A); stale outputs clean; output control clean in practice; staged copy identical (sha256 = HEAD = MANIFEST).
- Findings, all CONFIRMED except F4, none moves a number: F1 Medium, gates did not cover beta_L and labelled the step from the tightening months "Table 1"; F2 Low, rows of a missed gate exported without a flag; F3 Low, RP verdict branch broader than the rule; F4 Low SUSPECTED, stale _vcov.csv not removed before a fit; F5 Low, summary read unfloored rows; F6 Low, dry run never ran 26-30. ALL FIXED in 0bf9811 (3b07907 staged only the renames; 0bf9811 carries the content): gates on post, tau and beta_L (six-decimal values from lanes 41a/41b), a "gate" column (pass/MISS/no gate), the verdict per the rule on E49, both stale files removed, summary from floored rows, 26-30 in the dry run. Dropped by the filter: 0.
- Tests: test_120_older_reference ALL PASS (43). Staged: 120_older_reference.py, run_lane55a.py, run_lane55b.py (MANIFEST).

## 2026-12-10 — diff audit (/audit-diff, MONA mode): lane 56 (script 121, the Eloundou check on beta_L)
- Scope: 679c1c3~1..679c1c3 (wrapper 121 around the unchanged 103, runner then named 54, test, staged copies). One clean-context general-purpose auditor, contract verbatim; adjudicator Claude (first pass; ML signs off).
- Verdicts: correctness clean (rebinding takes effect; beta_L = rb + post under 78's cumulative rb; SE formula confirmed: the 38d gate vcov gives 0.018869 and 0.016582, Table 1 column 1); populations untouched (expected N as lane 38d: 104,217 gate, 103,064 / 115,628 common); output control clean; staged copy clean at HEAD.
- Findings: F1 Medium (renumbering 54 -> 56 uncommitted, staged copies stale) — resolved in 3b07907 + 0bf9811, re-checked (sha mona = upload = MANIFEST). F2 High (manuscript: main text Eloundou and female numbers are tau and do not say so, now that Table 1 leads with beta_L) — OPEN, for the paper edit with lane 56's results. F3 Low (summary titled lane 38d) — FIXED: banner and beta_L block. F4 Low (on the sex panel hy = young men) — FIXED in the docstring and summary. F5 Low (fixture cannot separate rb + post from post; no beta_L gate) — FIXED: beta_L gated at both gate fits against Table 1 column 1, gate tested both ways. F6 Low (_lane staleness ignores the wrapped 103) — noted in the run sheet: delete output_121 before resubmitting after any 103 change. Dropped by the filter: 0.
- Read-out checks for the export (from 38d's vcov): expected beta_L SEs E/eloundou 0.032107, E/eloundou_indcl 0.039947, sex_eloundou hyf 0.019169.
- Tests: test_121_eloundou_long ALL PASS (45). Staged: 121_eloundou_long.py, run_lane56.py (MANIFEST).

## 2026-12-12 — diff audit (/audit-diff, MONA mode): lane 57 (script 122, head counts with and without the employers that enter during 2019)
- Why: the zero-fill screen of 11 Dec (V17, lens 07) found that Figure 1 and the appendix levels table read a fixed set of employers against 2019, and that set holds employers founded during 2019; their arrival counts as growth. No estimate is involved. 122 recomputes the head counts on the employers with a declared worker aged 22 to 69 in January 2019, beside the published set. September's caches, no fit.
- Scope: 79c6d3d..7ef4591 (script 122, its test, the staged copy). One clean-context general-purpose auditor, contract verbatim; adjudicator Claude (first pass; ML signs off).
- Verdicts: correctness clean (cells built as 110's `levels`, same filters, bands, quarter and period labels; index as l71, per cent changes as l72); populations: no defect, N not observable before the run (expected 104,217 employers, gate A); manuscript: clean, no number depends on 122 yet, the six gate constants and 104,217 match the text; stale outputs: none; staged copy identical.
- Findings, none moves a number, all fixed before upload: F1 Medium CONFIRMED, the suppression families missed that the tightening and interim periods together are the seven quarters 2022Q2 to 2023Q4, so a blanked cell could be rebuilt (now a family; runs of adjoining periods are tested generally); F2 Low, the first-month table protected one blanked month but not two that sum under five (one rule now, `hide_small`); F3 Medium CONFIRMED, gate B compared the intersection only (now every cell of this run must be found in the December file; duplicates are a miss); F4 Low, a failed tables step was reported as a missed gate (now exit 1 and "not run"); F5 Low, the CSVs carried no gate verdict (now a column); F6 Low, a re-pull of the two early sex caches by 110's loader would not reach the summary (now drained after the read, and stated in the header); F7 Low, gate B did not say which file it read (prints the file's date); F8 Low, MANIFEST lacked 122 (rewritten); F10 Low, "incumbents" collided with the paper's word for workers (set renamed "present in January 2019", script renamed 122_levels_2019_entry.py, the ages 22 to 69 stated); F11 Low, three test checks weaker than their names (tightened). F9 is the open manuscript item the run answers. Dropped by the filter: 0.
- Tests: test_122_levels_2019_entry ALL PASS (35): planted entry in February, March and June 2019, an exit, a gap; growth against 2019 of about 9 per cent in the fixed set and none among the employers present in January 2019; suppression by family, unit and end to end; three exit codes. Zero-fill screen clean on both files. Staged: 122_levels_2019_entry.py (MANIFEST).

## 2026-12-12 — zero-fill screen, guards (V17 parts 2 and 3)
- Part 2: a `# ZF:` statement of the population at risk at each of the 216 fill sites the screen of 11 Dec adjudicated (comment lines only; AST of every file unchanged; test_110 and test_122 pass after). 29 sites remain without a statement, all in scripts no current exhibit uses (111, 118, 39b, 44, 47i, 50, 53, 58, probe_vintage, l13, l54) and in test fixtures; they were outside the screen and are not yet judged.
- Part 3: `revision/local/test_zerofill_neutralisation.py` (28 checks, ALL PASS). 240 synthetic employers with planted exits (June 2023), entries (June 2019, March 2022) and a filing gap; panels built by the scripts' own builders (61 `build_skeleton`, 67 `build_skeleton_sex`). Eq. (1), step and pooled, and Eq. (2) return the same coefficients and standard errors with and without the employer-months outside the planted lifetimes (largest difference 0.0e+00), and the fit uses the same observations either way (59,880 and 170,400). The rows outside the lifetimes are exactly the all-zero employer-months (7.6 and 9.0 per cent of the panels).
- The test can fail: without the employer-by-month effect the same rows move the pooled coefficient by 1.5e-03, and dropping the true zeros (young cells empty while the employer is alive) moves it by 3.9e-03.
- Limit: synthetic data and the two headline builders. The other panel builders the screen lists as neutralised share the mechanism (an employer-by-month or unit-by-month effect) but are not run here.

## 2026-12-16 — lane 57 run on MONA (script 122)
- Run by ML, clean exit. Gates A (104,217 employers), B (every cell equal to lane 41a's December export: 324 period cells and 1,404 quarter cells, difference zero) and C (six published entries of the appendix levels table to one decimal) all pass; no step failed; no cell needed suppression.
- The export is filed outside the repository and read in full; the summary's panels were recomputed from the exported cells and agree.
- Open: ML decides whether Figure 1 and the 2019 panel of the appendix levels table stay on the employers of Table 1 with the size of the 2019-entry component stated, or are rebuilt on the employers present in January 2019. No exhibit or text changed yet.

## 2026-12-16 — diff audit (/audit-diff): Figure 1 and Panel C of the appendix levels table on the employers present in January 2019
- Why: lane 57 showed that the employers of Table 1 that first appear later in 2019 raise every comparison with 2019. ML decided (16 Dec) that the exhibits measured against 2019 use the employers with a declared worker aged 22 to 69 in January 2019; the panels that do not involve 2019 stay on all employers of Table 1.
- Scope: working tree against the ledger commit of 16 Dec: `revision/local/l71_figures_round4.py`, `l72_oa_tables_round4.py` and the shipped twins `replication/4_exhibits/31_fig_round2.py`, `32_tab_round2.py`; consumers in the manuscript repository (main text, appendix, response document, the table file, the figure file). One clean-context general-purpose auditor, contract verbatim; adjudicator Claude (first pass).
- Verdicts: correctness clean (all 27 rows by 5 columns of the table recomputed from the two exports, no mismatch; the twelve changed entries of the response table and the two numbers of the table note match); populations and merges clean (the merge between the two exports is 1:1 and asserted; no fill in the changed files; zero-fill screen 0 sites); stale outputs clean on the working side (both scripts re-run whole); silent changes clean (nine other outputs of 32 byte-identical to before).
- Findings, all fixed the same day and both scripts re-run whole: F1 High CONFIRMED, the reply to Reviewer 1 still placed Figure 1 on all employers of Table 1 (now names the subset and the reason). F2 Medium CONFIRMED, two passages of the response document attached all-employer numbers to the January-2019 set by wording ("that sample", "the same counts"); reworded. F4 Medium CONFIRMED, the twins' outputs and this package's exhibit README had not followed; twins re-run, their ten tables byte-identical to the manuscript's and the three figures identical as rendered pixels, README rows updated. F6 Low, the stated reason said "founded during 2019" where the filter is "no declared worker aged 22 to 69 in January 2019" (also seasonal employers and late filing); wording changed to "first appears later in 2019" in text and docstrings. F7 Low, two inexact docstring statements corrected. F8 Low, the table builder gained a stop on a suppressed cell.
- F3 Medium CONFIRMED, the main text's level paragraphs quote period changes on all employers of Table 1 under a figure drawn on the January-2019 employers; closed the same day by a footnote in the main text (ML), which states the set and the largest difference (0.4 points). Left: F5 Low, `main_skeleton.tex` in the manuscript repository still carries the old description (planning file of 7 Dec, not the live text; left).
- For the release gate: script 122 (like 120 and 121) is not yet in `3_register_mona/scripts/` or `SCRIPTS.csv`; 36 package tables written by builders not run today differ from the manuscript's files and were not examined.
- No finding dropped by the filter.

## 2026-12-21 — appendix levels table, Panel D

- `4_exhibits/32_tab_round2.py`, `levels()`: a fourth panel prints the mean monthly number of workers aged 22 to 25 by sex, period (interim, later) and exposure quartile, rounded to the nearest hundred, from the same export as Panels A and B. It gives the head-count sentence of the paper an exhibit (V14). Checked: the counts before rounding reproduce the percentage changes of Panel A and the head-count figures the paper quotes; the rows of Panels A to C are unchanged from the previous build (the diff of the table file adds six lines and removes none).

## 2026-12-21 — the Eloundou rating: crosswalk completed (public part), register rerun prepared

- **Defect.** `3_register_mona/inputs/eloundou_ssyk4.dta` (394 occupations) matched the authors' 2018 SOC codes to the 2010 SOC side of the BLS key to ISCO-08. 112 of 798 codes found no partner; SSYK 2511-2519, 3511-3515, 2211-2219 and 53xx had no rating. Found while checking the route sentence of the appendix (ML's reading comment).
- **Fix.** `1_data_public/07_eloundou_score.py` adds the BLS 2010-2018 SOC crosswalk and writes `eloundou_ssyk4_v2.dta` (425 occupations, SHA-256 b65791bb...df6839). Checks in the script: both sources against pinned hashes; without the added step the route reproduces the first file exactly (394 codes: score, quartile, flag); no rated code lost; the existing v2 file equals the build. All pass.
- **Public results redone.** `2_postings/20` (369 occupations under both measures; its DAIOE column equals `2_postings/03`), `5_occupation_register_public/03` (reproduces the register run's 0.868 on the first file before reporting 0.879 across 423 on the new one).
- **Register rerun prepared, not run.** Wrappers 123 (= 103 + 121), 124 (= 108), 125 (= 117), lane runners 58 to 60. `revision/local/test_123_125_eloundou_v2.py`: 128 checks pass. Tested in both directions: with the file switch removed from each wrapper in turn, all three mutants fail the test. Zero-fill screen: 0 sites. Staged copies in `revision/upload/` byte-identical to the tested ones (MANIFEST.txt).
- **Manuscript against code, 21 Dec (branch `oa-cut-2026-12-21`, commit 7501ce7), all marks accepted.** Unresolved references: 0 in paper, appendix and response. The paper's 24 hand-typed appendix table numbers and 11 section numbers each read against the built appendix: all land on the exhibit or section the sentence describes. Response: 181 distinct numbers, all printed in the paper or appendix except the 2022 average of the quarterly path (0.067, the mean of four printed entries); five quoted passages, four stand word for word, the fifth (E5d, postings) was stale and is re-quoted.
- **OPEN.** Every register number on the Eloundou rating still rests on the first file until lanes 58 to 60 are exported (list: `notes/source-pointers_2026-12-21.md`, section 11, local). Unverified: the BLS download address of the crosswalk (BLS returns 403 to an unidentified client); the file is the lab copy of March 2026, header "BLS, November 2017".

## 2026-12-21 — lanes 58 and 60 exported; lane 59 failed at the connection and is fixed for a second run

- **What came back (8 of the 10 files; filed outside the repository, read in full).** Lane 58 (wrapper 123 = scripts 103 and 121): 10 of 10 fits, 108 minutes; the stock gate and the sex gate reproduce Table 1 to four decimals (tau -0.0399, SE 0.0102; women minus men -0.0714, SE 0.0109) and both beta_L gates pass. Lane 60 (wrapper 125 = script 117): gates 0 to 3 listed, `FAILED: none`. Both summaries open with the lane and `eloundou_ssyk4_v2.dta, 425 occupations`.
- **Lane 59 (wrapper 124 = script 108): no estimates.** `FAILED: main/InterfaceError ... IM002 ... Data source name not found and no default driver specified`, after 0.5 minutes. Cause: 108 is from September and connects with the ODBC driver string alone; the batch servers have refused that string since November 2026 and accept the data source `DSN=P1207`. Scripts 112 to 117 carry the fallback; 108 never did, and lane 59 was its first run since. Nothing was estimated, so nothing is quotable and nothing wrong was exported.
- **Fix.** `revision/mona/124_adoption_v2.py` gives 108 the connection of script 112 (driver string, then the data source on IM002, the route written into the summary's notes). 108, 103 and 71 are not edited. Staged copy in `revision/upload/` byte-identical (SHA-256 55bc2b38...7215652, `MANIFEST.txt` rewritten).
- **Why the dry run did not catch it, and the test now.** The dry run of 108 replaces the connection, so the server's refusal could not occur in it. `revision/local/test_123_125_eloundou_v2.py` now reproduces the server's answer (the driver string raises the error MONA returned, the data source answers). Tested in both directions: with 108's own connection the run fails with the line that came back from MONA and prints no estimates; with the wrapper's connection `main()` finishes and the gate passes; an error other than IM002 is raised and the data source is not tried. All parts: 46 + 39 + 50 checks pass.
- **Exports against the first file.** Rows that do not involve the rating are unchanged: the gate rows of lane 58 equal September's to the last digit, `grad_account.csv` equals the file of 6 December in all 3,069 cells (so Panel C of the graduates table reproduces: 18 percent), and among the DAIOE slopes of `grad_slopes.csv` only the two outcomes split by the Eloundou-defined employer class move. Rows that involve the rating move: tau at 22-25 on the Eloundou classification -0.0459 (SE 0.0100 by employer, 0.0181 by industry) against -0.0243 (0.0191; 0.0226); women minus men -0.0622 (0.0108) against -0.0710 (0.0121); 26-30 -0.0419 (0.0067) against -0.0393; employers scored on both indices 104,217 of 104,217 (was 103,064); share of DAIOE's top quartile in the Eloundou top quartile 93.3 percent (was 92.5), Spearman 0.94 (was 0.91).
- **Builders.** `4_exhibits/23` (Panel H) and `4_exhibits/35` (graduates, Panels A and B) read the rerun; `23` printed "every panel reproduces its run's own summary"; token by token, the rebuilt robustness table differs from the previous one in Panel H and in the three agreement statistics of the note only. `35` checks that Panel C equals the run on the first file.
- **Manuscript (local branch `eloundou-register-2026-12-21` of the manuscript repository, one commit, not pushed, `main` untouched).** The two rebuilt tables; marked corrections in the paper's Section 3 (two sentences) and in the appendix (six passages). Each typed number was recomputed from the export. Paper and appendix build with no unresolved reference.
- **OPEN.** (1) Lane 59 to be run again, then the adoption table and its paragraph. (2) Three passages whose argument, not only whose number, rested on the first file's result wait for the authors: the paper's sentence that the exposure measure matters for the size and significance of the pooled estimate; the replies to the Editor (E4c) and Reviewer 1 (R1.6) with the two rows of the response's summary table; the second of the three differences in the comparison with the Finnish study (corrected minimally, marked). (3) `MANIFEST.csv`, `MAPPING.csv`, `SCRIPTS.csv`, `FILES.csv` at the release gate. (4) Observed, not touched: the header of the pay table differs between the builder ("Started at") and the manuscript ("Worked at").

## 2026-12-21 — lane 59, second run: exported, adoption table rebuilt

- **Run.** 3.0 minutes, `GATE: PASSES` (the DAIOE gap of 20.87 points on 3,587 firms in the 2023 firm survey), no `FAILED` line; the notes say `SQL connection: DSN=P1207 (driver string gave IM002)`, so the fallback added to wrapper 124 is what connected. The three files are filed outside the repository beside lanes 58 and 60 and read in full; the failed first summary is kept under another name.
- **Against the first file.** All 112 rows match by route, survey and outcome. The rows that do not involve the rating (`daioe_all`) equal September's to 1e-12. Joint fit, DAIOE minus Eloundou, now and (before): firm survey 2019 any AI 6.3, SE 4.7 (8.3, 4.5); IT-expenditure survey 2019 6.7, SE 5.8 (9.5, 5.4); business R&D survey 7.3, SE 1.8 (9.4, 1.6); public-sector R&D survey -30.5, SE 20.7 (-23.8, 20.9); firm survey 2021 any AI -0.8, SE 5.3 (10.7, 5.0) and language generation 1.2, SE 2.4 (5.3, 2.5); firm survey 2023 -3.6, SE 6.0 (3.4, 5.5) and -0.1, SE 3.2 (-0.9, 3.2); worker survey 2024 30.5, SE 12.6 (34.1, 11.0).
- **Builder.** `4_exhibits/29` reads the rerun by default and refuses a summary that does not name the 425-occupation rating; every printed coefficient and standard error reproduces the run's summary to two decimals (the builder's own check), and the difference equals DAIOE minus Eloundou in each joint fit.
- **Manuscript (local branch `eloundou-register-2026-12-21`, second commit, not pushed).** The rebuilt table and the adoption paragraph of the appendix, marked: DAIOE is told apart from the Eloundou ranking in two surveys, not in "most". The appendix builds with no unresolved reference.
- **OPEN.** As in the previous entry, items (2) to (4); the reply to Reviewer 1 (R1.6) also quotes the adoption reading and waits with the rest of the response document.

## 2026-12-21 — Panel H reports both comparisons

- **What changed.** `4_exhibits/23` adds three rows to Panel H: the later period against the months before the
  rate rise, on DAIOE and on the Eloundou classification, for the pooled contrast at 22-25 (-0.0419, SE 0.0189,
  against -0.0587, SE 0.0188 by employer and 0.0344 by industry), women minus men (-0.0915 against -0.0741) and
  26-30 (-0.0298 against -0.0365). Source: lane 58's export, the block script 121 writes. The DAIOE cells
  reproduce column 1 of Table 1 (the run's own gate).
- **Checks built in.** Each cell must equal the sum of the fit's tightening-months and later-period coefficients
  and the run's summary line to four decimals. Tested in both directions on a scratch copy of the export: the
  clean copy passes; a changed summary coefficient, a changed export row and a swapped industry-clustered
  standard error each stop the builder.
- **A defect of my own, caught at the build.** The first version of the note wrote `\beta` inside an ordinary
  string, which puts a backspace in the table; the appendix did not compile. Fixed; no built table holds a
  control character.
- **Manuscript.** Table, the paragraph beside it and the response (E4c, R1.6) on a local branch of the paper
  repository; appendix, paper and response build with no unresolved reference.

## 2026-12-21 — manuscript, appendix and response brought in step; independent check of the change

- **Scope.** Paper repository, `6be653b..498dbde` (six commits, pushed on ML's instruction): the two columns of
  Table 1 stated as overlapping (the interim coefficient is -0.0020, SE 0.0135, OA Table A25), four claims
  brought to the strength of their estimates, one term per object, appendix statements left from an earlier
  version corrected, the response aligned with both and given page and line numbers read from labels in the
  paper. No estimate changed; no new register run. This repository: label changes in eight exhibit builders
  (CHANGELOG, same date); tables rebuilt from the same exports and compared, every number identical.
- **Before the change: four readers on the pushed version** (numbers and pointers; claims against evidence;
  response against paper; prose). About 550 numbers checked against table files and exports, none
  contradicted; the wording and pointer defects they listed are what this change corrects.
- **After the change: one clean-context auditor on the diff** (V12, manuscript against tables and exports),
  about 55 added or changed numbers, 9 statements of significance, all 13 location lines of the response and
  5 quotations. Seven confirmed findings on numbers or claims, all corrected before the push:
  the interim standard error is 0.013 to three decimals, not 0.014 (the table's 0.0135 is itself rounded up); the row "joined from a less
  exposed employer" (-1.72, SE 0.56) is a component of the difference against less exposed employers, and is
  now stated so; the interval for pay growth is -1.63 to -0.05 (the upper bound had been rounded away from
  zero); within industries the estimate against the months before the rate rise is significant without the
  monetary score (-0.0371, SE 0.0188) and not with it (-0.0300, SE 0.0192), and the response had called both
  insignificant; three sentences in the appendix and two in the opening of the response still carried claims
  the change had removed elsewhere. Also corrected: page ranges that named only the first page, the legend
  of Figure 1, one pointer to a table kept in the replication package.
- **Not qualified in both directions.** The auditor was not run on a planted-defect copy and a clean copy
  (V16), so its "checked and found right" list is a reading and not a certificate.
- **Builds.** With the marks shown: appendix 69 pages, paper 20, response 29. With the marks accepted: 59, 18,
  26. No unresolved reference or citation in any of the six.
- **Open, by decision or for ML.** Whether the growth of older employment in column (1) partly reflects
  records without cash pay is not examined further (no run; the appendix table of shares is unchanged). The
  abstract and title are untouched. A sentence that young and older employment "had grown together" until
  the interim period was written and then withdrawn: it holds on the base of Table 1 (+8.2 and +6.7 percent,
  derived from OA Table A10) but no exhibit prints it, and against 2019 the same table reads differently.

## 2026-12-21 — appendix tables in the paper's notation; appendix wording

- **Scope.** Eight exhibit builders print the paper's symbols in place of tau, gamma-hat and b_R, b_I, b_L
  (CHANGELOG, same date). Paper repository, local branch `oa-wording-2026-12-21`: the rebuilt tables, three
  sentences on notation, and about thirty marked wording changes in the appendix.
- **Check on the tables.** Each rebuilt table compared with the one it replaces after removing the symbols:
  the sequence of numbers is identical in all eight (from 29 numbers in the backtest table to 242 in the table
  of robustness checks). Every builder passed its own checks against the exports before writing.
- **Wording.** One clean-context reader listed stand-alone hedges (10), sentences that narrate procedure (23)
  and causal wording about AI (12) in the appendix and its table notes. Applied: 8, 14 and 11. Declined, with
  reasons: statements that a test or family of contrasts was fixed in advance (they bear on inference), the
  disclosure of AI use, one sentence of a co-author that the paper also carries, one roadmap sentence and one sentence describing a table's panels, the
  drift caveat in the note to the drift table (kept once, cut from the text), and "cannot separate the rate
  rise from the launch of ChatGPT", which is the paper's own sentence. The reader was not tested on a planted
  and a clean copy (V16).
- **Builds.** Marked: appendix 69 pages, paper 20, response 29. Clean: 58, 18, 26. No unresolved reference.

## 2026-12-22 — diff audit (/audit-diff, MONA mode): lanes 61 and 62 before upload

- **Scope.** `72b1804..e3c7aca` and then the fixes `e3c7aca..fa4c2f8`: scripts 126 (Table 1 on person-months
  with cash pay, and by 2019 employer size) and 127 (size and value added per employee of the employer a year
  later, women against men), their lane runners, their dry-run tests and the staged copies. Neither script has
  run in MONA; no output exists and no manuscript sentence depends on them yet.
- **Method.** Two passes, each one clean-context auditor given the patch, the file list and the audit
  contract, with no hint of expected problems; read-only. Adjudicated by Claude against the cited lines;
  ML signs off any verdict of not confirmed (there is none). No finding was dropped for lacking file, line
  and excerpt.
- **First pass, verdicts.** Correctness of the estimation path: no defect found (counting rule, panels, term
  set, linear combinations, gates, the narrowing of 116's settings in 127). Populations and merges: no error
  in the code; N not observable before the run. Text against code: consistent, three wording points. Stale
  outputs: clean. Silent behaviour changes: clean. Output control: one medium and three small gaps in 126's
  head-count tables. Staged copy: identical to the tracked files.
- **First pass, findings and status** (0 high, 3 medium, 15 small). Fixed: a blank quarterly count could be
  had from the period table by subtraction; a count that subtraction within a row would give was not always
  blanked; the dry run never exercised the blanking. Fixed: the preliminary 2025 tables were validated for
  counts, not for the pay column, and September's export shows a lower share with cash pay in them at ages 22
  to 25, more so at the most exposed employers; 126 now also fits the panel ending December 2024 on all
  records and on paid ones, and prints January-to-June shares by year. Fixed: no verdict without a standard
  error; an absent pension column is stored as missing; a pulled year is checked before it is cached; tables
  of an earlier run are removed at the start; size is labelled as a head count; in 127 the value-added
  fallback is used only in the unit of Serrano's own ratio, employer properties need five employers behind a
  published mean, and the multiple-testing family is described as it is computed. Open for ML: the
  missing-data cases of these lanes await his confirmation (`revision/internal/MISSINGNESS.md`). Left as it
  is: the lane runner does not watch the scripts 126 and 127 import (existing practice; the upload note
  states the manual step).
- **Second pass (on the fixes), findings and status** (2 high, 2 medium, 6 small), all confirmed on reading
  and fixed. High: the period table minus the quarterly table gave December 2022 alone, a cell no floor had
  tested; the finer table now splits the last quarter of 2022 at December, and the blank cells of a period
  number at least two and sum to at least ten. High: the person floor was applied to person-months; a count
  is now published only if it reaches five in a single month and at least five employers have such a person.
  Medium: the new employer floor did not reach the contrasts of 127 (now blanked for a variable with such a
  cell); two contradictory lines about the pension column. Small: an identifier cast to a short float, a
  partial sum when the pension column is missing in one year only, the per-year check now by month, age band
  and sex, covariance files of an earlier run removed, two wording points.
- **After the fixes.** Both dry runs rerun in full on synthetic data: 64 and 40 checks pass, among them a
  planted late-reporting of pay in 2025 (the estimate on the panel ending 2024 does not move, the other
  does), hand-made tables for every blanking rule, and a pull that exchanges the sexes (not cached). Zero-fill
  screen: five sites, each with its population statement. Staged copies identical to the tracked files.
- **Not done.** The last round of fixes was not read by a third auditor, and neither auditor was tested on a
  planted-defect and a clean copy (V16). The realised cells are inspected on the server before export.


## 2026-12-22 — diff audit (/audit-diff, MONA mode): the preflight of lanes 61 and 62 (script 128)

- **Why the change.** ML, 22 Dec: he cannot inspect the share before uploading, so the precondition check
  moved from the upload note into the files. `128_preflight.py` (new) is called by both runners and by 126
  and 127 as their first step.
- **Scope.** `d4f79da..f94b088`: `revision/mona/128_preflight.py` (T2, new), `126_cash_pay_and_size.py` and
  `127_destination_employers.py` (T1), `run_lane61.py`, `run_lane62.py` (T2), both dry-run tests, the staged
  copies. No output of these scripts exists and no manuscript file reads them.
- **Method.** One clean-context auditor (general-purpose agent, Claude), the skill's contract verbatim with
  categories 6 and 7, no hint of expected problems, read-only. Adjudicator: Claude, first pass.
- **Verdicts.** Correctness: no defect that moves a number. Populations and merges: clean, the change adds
  none (zero-fill screen: five sites, none in added lines). Text against code: three mismatches. Stale
  outputs: none exist. Silent behaviour: one medium, one small. Output control: clean, one small. Staged copy:
  identical to the tracked files.
- **Findings and status** (0 high, 4 medium, 8 small; none dropped by the filter), all confirmed on reading.
  Fixed: a missing script that 126 or 127 imports on its first lines could never reach the preflight; the
  runners now ask 128 for the list before the stage starts and stop with it in the lane log. Fixed: "the
  gates decide" was untrue of a rebuilt industry key; the text now says which files the gates test, and 127
  notes the number of employers in a rebuilt key against the number in lane 47's summary. Fixed: the record
  that a file was rebuilt could be lost with a later failure or in the other lane; each rebuild is appended
  to a record file in the cache folder and every later summary repeats it. Fixed: a killed job's lock could
  hold both lanes for eight hours; the holder now touches its lock every minute and a lock untouched for
  fifteen minutes is ignored, measured on the share's clock. Small, fixed: the connection note named the
  driver string when the DSN had connected; 128 is now among the files whose upload makes a finished lane
  stale; a pull that does not reach the cache is a failure; the stand-alone mode of 128 is removed; the 2019
  counts are read as 82 reads them before either lane ranks employers; a comment. Left as it is: the text of
  a failed rebuild's server error goes into the summary (the upload note says to read that line before
  export); two jobs that both find a dead lock may both rebuild, which is harmless since each writes the
  whole file and renames it into place.
- **After the fixes.** Both dry runs rerun in full: 80 and 48 checks pass. New among them: a count file
  deleted and one truncated are pulled again; a failed rebuild after a successful one keeps the record; a
  live lock is waited for, a dead one ignored, a held one touched; the runner in a folder holding part of
  the lane stops with the list, and in a folder holding all of it starts the stage, which stops at the
  preflight for want of a server. Zero-fill screen and ASCII check clean; staged copies identical.
- **Not done.** The fixes were not read by a second auditor. The rebuild queries are 47L's, 67's, 82's and
  80's own and are not exercised locally (the dry run replaces them); the batch servers' DSN fallback is
  taken from scripts 112 to 117, where it worked.

## 2026-12-22 — figure roast (layout only, synthetic data): the two figures of lanes 61 and 62

- `revision/local/l72_figures_lanes61_62.py`, figures `fig_cash_pay_draft` and `fig_size_productivity_draft`,
  rendered at the printed width on the dry runs' synthetic output (no export exists yet). `/roast-my-chart`,
  61 cards under the lab reading: flagged and fixed in the script: horizontal labels (a cut label, colliding
  axis labels), font size, colourblind readers (a series told apart by shade alone), sample size (employers
  per size class in the legend), grouping, and the lab check that statistics are named. Kept on the card's
  own exception: a legend instead of direct labels. **To do again on the real exports** before either figure
  enters the appendix: the full roast, and the lab checks that numbers match the export and the caption
  claims no more than the design supports.

## 2026-12-22 — figure roast (real export of lane 62): the destinations figures

- **Scope.** `fig_destinations_draft` and `fig_destination_paths_all_bands_draft`, drawn by
  `revision/local/l72_figures_lanes61_62.py` from the filed export of lane 62 (run 127-20261222-201319).
  Not in the manuscript; shown to ML as a PDF first.
- **Method.** `/roast-my-chart` by a single clean-context reviewer (general-purpose agent) who was given the
  images, the script, the export and the lab reading (`handbook/templates/figures.md`), and no reading of the
  result. 56 of the 61 cards checked (the five map cards do not apply), then the five lab checks.
- **Flagged and fixed in the script.** Annotation is crucial (the axis is now the cohort, the cohorts after are
  shaded, panel A is headed "after minus before"); Show the sample size (persons per cohort in the legend, a
  bar for the mean of the cohorts after, which ties each path to its test); significance marks at the whisker
  ends (the appendix's dagger for the Holm rejection); Minimize the use of legends (legend moved under the
  heading of panel A, labels in the appendix's terms); Font size matters (all figures of the script now built
  at the appendix's 468 pt block with 10 pt text; they had been built for 390 pt); Round your numbers (log
  points, the appendix's unit); Prefer horizontal labels (age bands upright); markers hiding their intervals
  (the two outcomes of panel A have their own scales); Group and align.
- **Not fixable from this export.** No standard error cohort by cohort, so the paths carry no intervals.
- **Lab checks.** Numbers match: pass (the reviewer rebuilt every plotted value from the export; the script
  itself refuses to draw if a path's mean after differs from its exported test by more than 0.0005, the two
  files agreeing only to about four decimals because the tests are built from single-precision employer
  sums). Claim fits design: FLAGGED: the before-and-after tests alone read as a break in September 2022, and
  the cohort paths show movement before that date; the tests are therefore drawn only beside their paths, and
  the earlier "size and productivity" figure lost its panel of tests (the size split of Table 1 is now
  `fig_size_draft`). Statistics named, source: pending a caption and note (the accounts source is not yet
  named anywhere in the paper or appendix). Language: pass.
- **Not done.** The fixes were not re-read by a second reviewer. The two lane 61 figures were re-rendered on
  synthetic data at the new width and looked at by Claude only; they are roasted again when lane 61 is filed.
- **Adjudicator.** Claude, first pass; ML decides whether any of it enters the appendix.

## 2026-12-22 — figure roast (real export of lane 61): the older-step, cash-pay and size figures

- **Scope.** `fig_older_step_draft`, `fig_cash_pay_draft` and `fig_size_draft`, drawn by
  `revision/local/l72_figures_lanes61_62.py` from the filed export of lane 61 (script 126, all gates passed).
  Not in the manuscript; shown to ML as a PDF first.
- **Method.** `/roast-my-chart` by a single clean-context reviewer (general-purpose agent) who was given the
  images, the script, the export, the run's own summary with the rules fixed before the run, the manuscript
  and the lab reading (`handbook/templates/figures.md`), and no reading of the result. 56 of the 61 cards per
  figure (the five map cards do not apply), then the five lab checks, then three questions per figure: what a
  reader of the figure alone would conclude, whether the data and the rules carry that, and what is missing.
- **Flagged and fixed in the script.** Size figure, claim against design (the reviewer's most serious point):
  two size classes side by side read as "a small-employer result", while the rule fixed before the run reads
  the other column and is not met, and the quantity the rule tests was not drawn; each row now carries
  Table 1's own estimate, the two classes and the difference between the classes with its interval. Error
  bars (lab reading, P30): the appendix's stars at the whisker ends of both coefficient figures and the
  interval named on the axis, because one verdict rested on an interval end a line width from zero. Older
  step: the figure showed that the step is absent on cash pay but not what the added records are, and its
  growth line fell back as if they had gone; lower panels now show the share of the head count that has no
  cash pay and carries an occupational pension. Annotation is crucial (the turn of the year marked, the two
  values the appendix quotes written at their points, the quantity named on the axis). Show the sample size
  (workers per size class beside employers per class, read from the export). Keep colours consistent across
  charts (a hollow marker now means the shorter panel only). Terms brought to the appendix's ("Table 1 of
  the paper", "counted person-months", "workers", "the interim period"). Group what belongs together (empty
  bands closed, a short row centred on its label, drawing order).
- **Declined.** Direct labels in place of the legend of the older-step figure: the appendix's terms do not
  fit a panel of this width.
- **Left to ML.** The markers for the panel ending December 2024 are two fifths of the cash-pay figure and
  the most visible thing they show is not about cash pay; in an appendix version they could go to a table.
- **Lab checks.** Numbers match: pass on all three (the reviewer rebuilt every plotted value from the export
  and compared the gated ones with Table 1 and with the appendix table on the 2023 rise). Claim fits design:
  flagged on the size figure, fixed as above; for the other two it waits on the captions, which are drafted
  in the PDF shown to ML. Statistics named: flagged (interval, quantity on the axis), fixed. Source,
  language: pass.
- **Not done.** The fixes were looked at by Claude on the redrawn figures and not re-read by a second
  reviewer. The difference between the size classes is formed in the figure script from the two exported
  standard errors (the classes share no employer); it equals the run's own printed difference.
- **Adjudicator.** Claude, first pass; ML decides what enters the paper, the appendix and the response
  document.

## 2026-12-22 — manuscript against code: the cash-pay passages (lane 61)

- **Scope.** Three marked passages written into the paper repo on ML's go (local branch, not pushed): the
  paper's paragraph on Table 1 (Section 3.2), the appendix paragraph on the abrupt rise in older employment in
  2023Q1 (Section II.1) with a one-sentence pointer in Section I.3, and the answer to R1.3 in the response
  document. Table 1 itself is unchanged.
- **Check (V12, V14).** `revision/local/l73_lane61_quoted_numbers.py` (new, holds no numbers) prints every
  quoted number from the filed export of lane 61, using the readers of the figure script. Claude held the
  printout against the three passages: every coefficient, standard error, percentage and share agrees at the
  printed precision. The run's own gates had reproduced Table 1 before anything new was estimated.
- **Build.** Appendix, paper and response compiled outside the repo with no undefined reference; the new
  pointers land on the appendix sections on data sources and on levels and on the table of the 2023 rise.
- **Prose.** `prose_check.py` on the three paragraphs: no dash, no tic, no lab word; the paper sentence was
  rearranged so that its paragraph gains no second semicolon.
- **Not done.** No clean-context critic on the new sentences: ML approved the wording in chat before it was
  written in. The size split, the panel ending December 2024 and lane 62 stay out of the manuscript by ML's
  ruling (replication package only).
- **Adjudicator.** Claude; ML approved the wording.

## 2026-12-23 — package: lanes 61 and 62 shipped (scripts 126 to 128, builders 37 and 38)

- **Scope.** ML ruled on 22 December that the split by employer size, the panel ending December 2024 and
  every result of lane 62 stay out of the manuscript and go to the replication package. This entry records
  their place there: five register files in `3_register_mona/scripts/`, two builders in `4_exhibits/`,
  the registers and the documentation.
- **Shipped code equals the code that ran (V7).** The five files are byte-identical copies of the tracked
  as-run files, whose hashes equal the staged upload's manifest. `check_mona_scripts.py`: 97 of 97 files
  identical in code. `master.py --list --chapter 11` shows the two new jobs with the variables the runners set.
- **Builders equal the research scripts.** `37` and `38` are `l72` and `l73` with their paths routed through
  `config.py` and the output names without "draft". Run on the filed export: the five figures identical as
  rendered pixels, the five tables of numbers drawn and the quoted-numbers text identical byte for byte.
  The figures are the ones roasted and shown to ML on 22 December (entries above).
- **The pack runs.** `run_all.py` with the exports: 39 builds, no failure. Without them: 29 builds, the ten
  builders that read them skipped by name. Found on the way and fixed: builders 23 and 29 have read
  second-revision exports since 21 December but were not on the runner's skip list, so the pack stopped at
  23 when the exports were absent. The runner now finds such builders by what they read.
- **Release screen of the change (V15).** No export file is added. The new documentation, `MAPPING.csv`
  rows and `master.py` text were screened for typed estimates, percentages and counts: none. The shipped
  scripts carry only the gate constants of Table 1, public in earlier scripts.
- **Inventory.** `FILES.csv` rebuilt (it dated from September) and reconciled with the tracked files; the
  inventory tool now leaves out the downloaded inputs that the package's `.gitignore` names.
- **Not done.** Scripts 120 to 125 and the runners of lanes 55 to 60 are still not in `scripts/`, though
  builders 23, 29, 31, 32 and 35 read their exports; `MAPPING.csv` and `MANIFEST.csv` still describe the
  first-round text apart from the rows added here; the package README still gives the exhibit numbers of
  28 September. These are items 2, 3 and 5 of the release-gate plan of 6 December. No second reviewer has
  read this change.
- **Adjudicator.** Claude.

## 2026-12-28 — package: scripts 120 to 125 shipped, exhibits mapped to the current manuscript (`f0d7750`)

- **Shipped code equals the code that ran (V7).** Twelve files added, byte-identical to the tracked as-run
  files and to the hashes of the staged upload. `check_mona_scripts.py`: 109 of 109 files identical in code,
  also on the fingerprints alone. The runner of lane 56 is left out because that lane never ran.
- **The pack against the manuscript.** `run_all.py` with the second-revision exports, the sensitivity analysis
  in R included: 39 builds, no failure. Of the 36 tables of the paper and the online appendix that `MAPPING.csv`
  ties to a program, 32 are byte-identical to the manuscript's files, marks accepted. Three (OA A2, A4, A38) have every number
  equal, and OA A36 differs only in a section pointer in its note. All 20 estimates and counts read from the
  built Table 1 are in the typed table. The three second-revision figures are identical as rendered pixels.
- **Mapping.** Every script, input and output named in the exhibit rows exists. `number_exhibits.py` was tested
  in both directions: current on the compiled text; reports stale numbers when one is changed; stops and writes
  nothing when the manuscript has an exhibit without a row.
- **Release screen of the change (V15).** No export file is added. The gate constants of script 120 were already
  public in exports of September 2026. No server path, password or personal data in the added scripts.
- **Not done.** `MANIFEST.csv` and the claim rows of `MAPPING.csv` wait for the final text. The packs of public
  data (1, 2, 5) were not rerun; their tables were compared as last built. No second reviewer has read this change.
- **Adjudicator.** Claude.

## 2026-12-29 — release gate for the second resubmission: the final text against code

Manuscript repository at `bb55e4c` (all marks accepted); this package at the commit that adds this entry.

- **Exhibits against code.** `run_all.py` with the second-revision exports: 39 builds, no failure. The 35
  tables the online appendix inputs equal the built files (32 line by line; in three the printed file was
  edited in wording and every cell number is the built one). The 20 numbers of the typed Table 1 equal the
  built table. The seven figures are identical as rendered.
- **The text against code, claim by claim (V12, lens 06).** Four clean-context reviewers read the paper, the
  two halves of the online appendix and the response document against the exports and the scripts. No printed
  estimate was wrong. Findings: paper 1 High, 2 Medium, 4 Low; appendix 4 High, 10 Medium, 15 Low; response
  0 High, 3 Medium, 6 Low. Every High and Medium was checked against the exports before the text was changed.
- **Corrected.**
  1. Equation (2) lacked the terms that let older women and older men at the most exposed employers follow
     their own paths, which the fitted model has (`78_final_checks.py`, `gender_eq2_terms`). The equation and
     the description ("older colleagues of the same sex") now state the model that was fitted. No estimate changed.
  2. Seventeen corrections of description in the online appendix and three table notes (Tables A22, A26, A30),
     among them: the periods of the sensitivity analysis, the population behind the agreement with the
     Eloundou classification (all 262,089 scored employers), and a check that did not test what the text said.
- **Considered and left as printed.** Changes in employment levels between the interim and the later period
  compare periods that hold different calendar quarters, and young employment is more seasonal at the most
  exposed employers than elsewhere, so part of the printed difference between the two groups is seasonal. The
  text keeps the periods of Table 1, so that levels and estimates describe the same months and the first half
  of 2025 stays in (ruled by ML). The notes of Table A10 and of the response's table say that such comparisons
  carry a seasonal component; the clause that it is common to all quartiles was wrong and is removed.
- **Every number (V14).** `MANIFEST.csv` was rebuilt from the final text: 570 rows, of which 87 in the paper,
  448 in the online appendix and 35 whole tables. `check_manifest.py --paper <compiled folder>` with
  `CANARIES_EXPORTS_R2` set: 546 PASS, 0 FAIL, 0 MISSING, 24 PENDING. The pending rows are words and bounds the
  checker cannot read ("two thirds", "fewer than 4,000"); each note gives the value in the source.
- **Numbering.** `number_exhibits.py <compiled folder> --check`: 46 exhibits, every number current.
- **Mapping.** The claim rows of `MAPPING.csv` were rewritten for the final text: 51 rows (27 kept and rewritten,
  4 dropped because the text no longer makes the claim, 24 added). They cite 449 of the 535 number rows of the
  manifest; 85 others are reached through an exhibit row, and one ("thirteen months") follows from the dates of
  a typed table. Every cited id exists, every named file exists, and every number in a note is in the text.
  Three exhibit rows gained a file their builder reads, and the manifest column of
  `3_register_mona/EXPORTS.csv` now carries the new ids (its `used_for` column still names sections of the
  first revision).
- **Left as they are.** Low findings that change no number and that the server would be needed to settle,
  among them the description of one crosswalk link of the monetary-sensitivity score and an employer count in
  the note of Table A19 that holds for five of its ten rows.
- **Not done.** The packs of public data (1, 2, 5) were not rerun. No reviewer from another vendor read the
  text. The reviewers of this round were not tested again on planted defects and a clean copy (V16).
- **Adjudicator.** Claude; the two points that needed a ruling (item 1 above and the level changes) were ruled by ML.
