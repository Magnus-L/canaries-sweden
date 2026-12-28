# The register analysis (runs inside MONA)

Every estimate in the paper and the online appendix that uses Swedish administrative
registers was produced by the scripts in this folder, run inside Statistics Sweden's
secure remote-access environment, MONA, on the authors' research project P1207 at
Örebro University. The registers cannot leave MONA, so this folder holds the code that
ran there, the small public inputs it read, and the aggregated results that were
exported from it. No individual-level record is included, here or anywhere else in the
package.

## What the folder contains

| Path | What it is |
|---|---|
| `scripts/` | The 109 files that ran in MONA: 72 numbered Python scripts (39 to 128), `_lane.py`, the shared modules `mona_common.py` and `eloundou_v2.py`, three R wrappers around `fixest`, and the 31 lane runners under which the later scripts were submitted (`run_lane37a.py` to `run_lane39d.py` for chapter 10, `run_lane40.py` for script 109, `run_lane41a.py` to `run_lane62.py` for chapter 11) |
| `inputs/` | Five occupation-level score files the scripts read from the project's input folder |
| `exports/` | Every aggregated file brought out of MONA for this revision, one folder per export, listed with its SHA-256 in `exports/EXPORT_RUNS.csv` (38 exports, 393 files) |
| `master.py` | Runs the scripts inside MONA, chapter by chapter, with the settings each job ran with |
| `SCRIPTS.csv` | One row per file: its role, the chapters it serves, and the hashes that tie it to the copy that ran |
| `EXPORTS.csv` | One row per exported file: the script that wrote it and the exhibit or printed number it feeds |
| `DISCLOSURE.md` | The disclosure rules the scripts apply before anything is written for export |

## Data availability

The analysis uses four kinds of register held by Statistics Sweden (SCB) and linked
inside MONA by pseudonymised person and employer keys: the monthly employer
declarations at individual level (AGI, tables `Arb_AGIIndividYYYYMM`, from 2019), the
annual individual register built from LISA with occupation (SSYK 2012), education (SUN),
sex and age (`Individ_YYYY`), the firm registers (`Ftg_YYYY`, the Företagsdatabasen
files and the financial-statement files) and SCB's surveys of ICT use in enterprises
and by individuals (`ai_itftg_2019`, `ITFtg_Stora_2021` and `2023`, `BITA_2024` and
`2025`). The university enrolment register (`HREG_AKTIVITET`) is read by one
data-building script.

These data are confidential under the Swedish Public Access to Information and Secrecy
Act. SCB grants access to researchers at Swedish research organisations for a stated
project, after ethical approval; access is not transferable and the data cannot be
passed on by the authors. A replicator applies to SCB for a delivery of the same
registers through SCB's microdata service for researchers,
and the variable lists the scripts need can be read from the SQL in each script. The
authors will help with the application. The access for P1207 runs to 31 December 2027.

## The inputs

The scripts read six small files from the project's input folder (`SHARE` in
`mona_common.py`, `<project>\input`). Five are public and ship in `inputs/`; each is
checked against a pinned SHA-256 before any register is read, and the copies here carry
exactly those hashes.

| File | Content | SHA-256 | Built from |
|---|---|---|---|
| `daioe_quartiles.dta` | DAIOE generative-AI exposure and its quartile, 423 SSYK 2012 four-digit occupations | `e217df0d…41bbb` | `1_data_public/04`, `data/processed/daioe_quartiles.csv` |
| `dingel_neiman_ssyk4.dta` | Dingel and Neiman (2020) teleworkability mapped to 423 SSYK occupations | `a63bf527…868a58` | the SOC 2010 to ISCO-08 to SSYK 2012 route of `2_postings/12` applied to `data/raw/dingel_neiman_telework.csv` |
| `eloundou_ssyk4.dta` | Eloundou et al. (2024) exposure score and high-exposure flag for 394 SSYK occupations | `d47b771e…eda93` | the same route applied to the authors' `occ_level.csv` (MIT licence); `2_postings/20` reads this file for OA Table A6 and checks its hash |
| `eloundou_ssyk4_v2.dta` | the same rating with the 2018-to-2010 SOC step, 425 SSYK occupations (software and ICT occupations, physicians and personal care among the 31 gained) | `b65791bb…df6839` | `1_data_public/07`; read by `2_postings/20` and by the register wrappers 123, 124 and 125 (lanes 58 to 60, December 2026) |
| `zens_ssyk3.dta` | monetary-policy sensitivity of 145 SSYK 2012 three-digit occupations (chapter 11) | `fd496620…5d06d94` | `1_data_public/05` (shares) and `06` (score) from the occupation-level responses of Zens, Böck and Zörner (2020), which their authors have published; `06` downloads them, checks their hashes and rebuilds this file's contents exactly |

The sixth, `utb_grupp2_sun2020_niva3_inr4_nyckel.dta`, maps SUN 2020 education codes
(level at three digits, field at four) to the education groups that define the
education-based exposure score and the fields of education in Section 3. It is
unpublished work by a co-author and is not distributed; it is available from the
authors on request. `47h_edu_horserace.py` reads it and verifies it against the pinned
hash `c760361ba21554951a0744ee00de2f02f22f2e021b87f0863d9ece049e786637`; the scripts
that need education groups load it through 47h's loader (47j, 61, 66, 67, 68, 70, 71,
73, 75, 76, 77, 78, 79, 80 and 87). Since chapter 1 builds its caches with it, the
register analysis cannot be rerun without it.

Chapter 11 reads the fifth, `zens_ssyk3.dta` (above): the rise in each occupation's
unemployment rate, in percentage points, two years after a monetary tightening, from Zens,
Böck and Zörner (2020, *Journal of Economic Dynamics and Control* 119, 103989). Script 110
checks its SHA-256 before use, so the file MONA read ships as it is.

## Software

Python 3.13.7 with numpy, pandas, pyarrow (parquet caches), pyodbc (the connection to SCB's
SQL server, ODBC Driver 17) and statsmodels; R 4.5.0 with `fixest` 0.13.2 for every
Poisson fit, called from Python through `mona_common.run_fepois_multi` and the R files
in `scripts/`. The versions are those installed in MONA in September 2026. The path to
`Rscript` is found on the search path or read from a one-line file `rscript_path.txt`
beside the scripts.

## How to run it

1. Copy the contents of `scripts/` and `master.py` into the project folder on the MONA
   share, and the six inputs into its `input` subfolder. If the project folder is not
   the one named in `mona_common.py` (`PROJECT`), change that one line.
2. `python master.py --list` prints every job with its settings, its approximate run
   time and the exhibits it produces. Nothing runs without `--run`, and `--run` refuses
   to start outside MONA; with `CANARIES_DRYRUN=1` it prints the commands instead.
3. Run chapter 1 first (`python master.py --chapter 1 --run`); it builds the caches
   every later chapter reads. Chapters 2 to 8 and 10 follow in any order; chapter 11 runs
   in the order `master.py` lists, since each of its jobs reads the caches of the one before. Through MONA's
   batch submitter, which passes no arguments, put the arguments on one line in
   `master_run.txt` beside `master.py`.

Each script opens its own log in its `output_*` folder, prints a summary file that
states every read rule and its verdict, and appends one line to `RUNLOG.txt`. The run
time of chapters 1 to 8 and 10 is about 70 hours in sequence on one batch node; jobs
within a chapter can run side by side.

Online-appendix numbers in this file and in the messages of `master.py` are those of the
first revision (September 2026), except where the text says otherwise. `MAPPING.csv`, keyed on each exhibit's label, has the numbers of the current manuscript.

| Chapter | Scripts | Exhibits |
|---|---|---|
| 1 Data build | 47h, 47L, 54, 67, 76, 78 (parts E, F), 79 (part C), 80 (part A) | caches only |
| 2 Table 1 and the sample | 82 (parts A, B, C), 68 | Table 1; Figure 3; OA Tables A2, A15, A19, A34, A36 |
| 3 First stage and specification | 83 (parts A to D) | Table 1; OA Figure A4; Tables A2, A14, A15, A17, A18, A24, A28 |
| 4 The age profile | 85, 63, 109 | OA Tables A2, A12, A19, A25 |
| 5 Timing | 84, 86, 91 | Figure 3; OA Figure A5; Tables A16, A17; the boundary sweep of III.2 |
| 6 Heterogeneity | 87, 88 | OA Tables A2, A15, A20, A21, A22 |
| 7 Register coverage | 39, 40, 41, 45, 49 | OA Part IV, Tables A32 to A34, Figure A7; the submitted estimate |
| 8 Rival explanations | 89, 90, 92, 93 | Section 3; OA II.6, III.2; Table A42 |
| 9 Comparison only | 47j, 61, 66, 70, 71, 73, 74, 75, 77, 78 (parts A to D, G) | the education route, not reported |
| 10 Final checks on tau | 95 to 108 | Figure 2; OA Figure A6; Tables A15, A17, A26, A27, A35, A41, A43, A44; the second record of Table 1 |
| 11 Second revision | 110, 112 to 117, 119, 120, 122 to 127 | Table 1 (the sexes); the online appendix of the second revision (see `MAPPING.csv`); results kept in this package only (126, 127; below) |

`EXPORTS.csv` gives the exhibit behind every exported file, and the package-level
`MANIFEST.csv` ties each printed number to its file; `4_exhibits/` turns the exports into
the tables and figures outside MONA.

### Chapter 10 and the lane runners

The scripts of chapter 10 were written after the second external review of 25 September
2026 and ran from 25 to 27 September in eleven batch submissions, called lanes (37a to 37c, 38a to 38e and 39a
to 39d; lanes 39a and 39b share one runner, `run_lane39.py`), each a
one-line list of stages for `_lane.py`, which runs the stages in order, skips a stage
whose summary already exists, and caps what it echoes to the console (MONA's batch
submitter blocks on a full pipe). The runners are shipped so that the record of how the
scripts were submitted is complete; `master.py` sets the same variables. Every chapter-10
script reproduces Table 1's tau on its own panel before its checks run and stops if it
does not; its summary prints the read rules that were fixed before the run and their
verdicts. A fourth backtest arm, re-scoring the same 2019 incumbents from the register as it
stood in 2021 to separate re-coding from carry-back, was specified in script 98; the data
delivery returned no scorable employer for it, so it produced no estimate and the online
appendix does not report it. Script 98 ran twice: the second run (lane 38b) added to its export the number
of observations each Poisson fit retained, with every estimate unchanged, and OA Table A35
is built from that export while `4_exhibits/26` checks it against the first. Lane 38c
(script 102) replaces the three calendar-quarter terms with eleven month-of-year terms and
reports tau and the female differential beside the same run's reproduction of Table 1's
specification (OA Table A26, Panel G, built by `4_exhibits/23`). Lane 38d (script 103) re-classifies
employers by the Eloundou et al. (2024) rating through 82's chain and re-fits Table 1's tau at 22-25
and 26-30 and the female differential on the employers both indices score, DAIOE beside Eloundou, with
the agreement of the two classifications (OA Table A26, Panel H, the same builder). Lane 38e (script 104) states the payment rule behind the counted person-months (OA Table
A41). Lanes 39a to 39d (scripts 105 to 108) answer the second review: the drift from 2019
and a backdated placebo (OA Table A17, bottom panel), the flows clustered by industry (OA
Table A15, Panel D), AI exposure and teleworkability in one fit (OA III.2), the pandemic
year and the sexes in the placebo (OA III.2), and which exposure index predicts reported AI
use (OA Table A27).

### Chapter 11: the second revision

The scripts of chapter 11 answer the editor's and reviewers' second round (decision of 2
December 2026) and ran from 4 to 7 December 2026 in twelve lanes (41a to 41c, 43 to 47, 50
to 52) through the same `_lane.py`. Script 110 re-fits Equation (1) for levels, the sexes,
monetary-policy sensitivity and, in lane 52, the sexes at 26-30; scripts 112 to 117 follow
the young as persons (destinations, arrivals, the leaving and arriving margins, the stock
account, pay a year later, the graduate design of Nordström Skans and Sokolow Romin); 119
tests the office-occupation channel. Every script checks a gate against an earlier export
before it reports. Script 117 ran three times (lanes 48, 48b and 50); the shipped version is
lane 50's, which reproduces every file of lane 48b to the digit, and the exhibits read lane 50.
Script 111 and script 118 were written but are not shipped: 111 never ran, and 118 is an
internal description of education tracks that no exhibit uses. The exports of chapter 11 are
not in `exports/`: under the authors' rule since November 2026, new register output is not
placed in a public repository, and they are deposited with the package at publication.

### Chapter 11, continued: cash pay, employer size and destination employers

Two further scripts ran on 22 December 2026, in lanes 61 and 62. Script 126 re-estimates
Table 1 of the paper three ways: on person-months with cash pay (the employer declaration
also carries records without a cash wage, among them occupational pensions paid through the
employer), on the panel ending December 2024 (the 2025 tables were preliminary), and
separately for employers under 100 and with 100 or more counted persons aged 22 to 69 in
2019. It also counts, by quarter and by period, the person-months with cash pay and those
without cash pay that carry an occupational pension. Before it estimates anything new it
reproduces the counts of chapter 1 (two gates) and Table 1 (nine gates). Script 127 imports
`116_pay.py` and describes the size and the value added per employee of the employer the
young work for a year later, women against men. It reads one table beyond those of the
earlier chapters: company accounts from the Serrano database (accounting year 2019), as
delivered to the project. The rules by which each result is read were written into the
scripts before the runs: for 126 what counts as Table 1 surviving the cash-pay count and as
a decline concentrated at small employers, for 127 twelve tests with a Holm correction.
`128_preflight.py` is called by the two runners before a stage starts. It checks that the
scripts, the input file and the cache files of the earlier chapters are in place, and pulls
a missing cache file again with the query that made it.

The manuscript uses one result of script 126: the abrupt rise in employment at ages 50 to
69 in the first quarter of 2023 consists of occupational pensions recorded without cash pay,
and the paper reports Table 1's first column at ages 22 to 25 on person-months with cash pay
(paper Section 3.2; online appendix Sections I.3 and II.1). The panel ending December 2024,
the split by employer size and every result of script 127 are kept in this package only:
`4_exhibits/37_fig_cash_pay_size_destinations.py` draws them, and the two run summaries
(`126_summary.txt`, `127_summary.txt`) in the export folder `round4_20261222-lane61-62` state
each rule and its verdict.

### Chapter 11, continued: the older reference group, the 2019 employers and the Eloundou rating

Five scripts ran from 11 to 21 December 2026, in lanes 55 and 57 to 60. Pack 4 reads their
exports in builders 23, 29, 31, 32 and 35.

- `120_older_reference.py` (lanes 55a and 55b) re-estimates both comparisons of Table 1 with
  ages 31 to 49 as the older group, pooled and by sex.
- `122_levels_2019_entry.py` (lane 57, submitted without a runner) counts heads with and
  without the employers of Table 1 that first appear after January 2019. In a sum, an employer
  that does not exist yet adds nothing, so its arrival would count as growth. Figure 1 and
  every head count compared with 2019 therefore use the employers present in January 2019.
- `123_eloundou_v2.py`, `124_adoption_v2.py` and `125_graduates_v2.py` (lanes 58 to 60) rerun
  scripts 103, 108 and 117 on the completed Eloundou rating (`eloundou_ssyk4_v2.dta`, 425
  occupations). They load those scripts unchanged and point them at the new file through
  `eloundou_v2.py`, which checks its hash. 123 loads 103 through `121_eloundou_long.py`, which
  adds the comparison against the months before the rate rise. 121 was never submitted on its
  own. 124 ran twice: the first run stopped at the database connection and estimated nothing;
  the second, on the version shipped, connects through the data source name.

Script 125 also writes a folder `output_125_internal`, which is not exported.

## The code that ran

The scripts are the copies that ran, with one kind of change: comments and docstrings
were rewritten for a reader of the paper (internal working notes removed, the exhibit
each script feeds named). No statement, string, number or file name was changed.
`0_verification/check_mona_scripts.py` proves this for every file: it removes the
docstrings from both versions, parses each into Python's syntax tree and compares the
trees (for R, the token streams without comments). All 109 files are identical in code.
`SCRIPTS.csv` records for each file the SHA-256 of the copy that ran, the last commit
that changed it in the authors' repository, the SHA-256 of the copy shipped, and the
syntax-tree fingerprint of the copy that ran, so the check also works on this folder
alone (`--fingerprints-only`).

The column `code_at_run_vs_shipped` compares the code at the time of each export with
the code shipped. It agrees for every script behind a printed number, with these
exceptions, none of which changes an exported estimate:

- `mona_common.py` and the three R wrappers changed during September in how jobs run
  (error reporting, retries at fewer threads, one exchange folder per job, integer
  codes for the cluster variable, the covariance matrix written beside each fit). The
  exports of scripts 39 to 77 were produced by the earlier versions.
- `r_fepois.R` and `r_fepois_multi.R` gained, on 26 September, a column `n_obs_fit`
  in the fit's output, the observations the fit retained after `fixest` drops all-zero
  fixed-effect groups and singletons. The exports up to `2026-09-25_2250_s97` were
  produced by the version without it; the column is additive and changes no estimate,
  which the two exports of script 98 (with and without it) show estimate by estimate.
- `98_backtest_common.py` was extended the same day to print the retained
  observations; its first export (`2026-09-25_1832`) comes from the version without
  that print, its second (`2026-09-26_1040`) from the version shipped.
- `82_occupation_route.py`, part A: the scoring code was later moved into a function
  shared by all arms; the output is unchanged.
- `85_occupation_route_plain_profile.py`: a line printed to the console now divides by
  the length of each window.
- `86_occupation_route_prepath.py`: the read rule that checks the path against the
  headline was restated after the run. The exported summary reports that the four-
  decimal agreement check failed (by 5 to 11 units in the fifth decimal, a
  consequence of the 2019 start of the panel) and so declined to draw the path; the
  estimates are those shown in OA Figure A5 and Table A17.
- `66_plain_magnitudes.py`: a printed reading note was corrected after the run.
- `63_measure_robustness.py` and `68_seasonal_control.py` ran twice; the exports the
  exhibits read (`output_63` and the 21:52 export of 68) come from the code shipped.

In chapter 11, three scripts and one runner changed after an export they produced. Each
change adds an option behind an environment variable whose default reproduces the earlier
behaviour, or changes only file names and printed text:

- `110_second_round.py` (lanes 41a to 41c): lane 52 added `CANARIES_110_BAND`, which only
  part H may set; at its default of 22-25 the fits, terms and files are those of lanes 41a
  to 41c, and only the summary's heading changed.
- `114_margins.py` (lane 45): lane 45b added `CANARIES_114_PRE`; its default is the window
  of 2020-21 against 2023-24 that lane 45 used, and the gate against lanes 43 and 44 stays on.
- `115_stock_account.py` (lane 46) and `run_lane46.py`: lane 47 added the September-to-May
  variant (`CANARIES_115_END`, default September), file names with the suffix `_2630` at
  ages 26-30 (the two stages of lane 46 had written files of the same name), counts of one
  to four printed as "fewer than 5", and no account file after a failed gate. The September
  account is unchanged: lane 47, on the code shipped, reproduces every September start stock
  of lane 46 (gate 2, 24 of 24 cells at 22-25 and again at 26-30).

The column `as_run_last_commit` for chapter 11 names commits in the authors' archive of the
working history; the code fingerprint in `SCRIPTS.csv` is what ties each file to the copy
that ran, and it can be checked from this folder alone.

A few printed strings inside the scripts still carry the vocabulary of the working
repository (for example a file name in a message of 47h, or the words "lane" and "trip"
in read rules and runner docstrings); they are part of the code that ran and are left as
they were.
