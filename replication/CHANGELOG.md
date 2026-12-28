# Changelog

Exhibit numbers in each entry are those of the online appendix on the entry's date; the
appendix was renumbered on 28 September 2026, and `README.md` and `MAPPING.csv` give the
current numbers.

## 2026-12-28: scripts 120 to 125 shipped; exhibit numbers read from the manuscript

- `3_register_mona/scripts/`: `120_older_reference.py`, `121_eloundou_long.py`, `122_levels_2019_entry.py`,
  `123_eloundou_v2.py`, `124_adoption_v2.py`, `125_graduates_v2.py`, `eloundou_v2.py` and the runners of
  lanes 55a, 55b, 58, 59 and 60, registered in `SCRIPTS.csv`; six jobs added to chapter 11 of `master.py`.
  Lane 56 never ran, so its runner is not shipped; its script 121 is, because 123 loads it.
- `MAPPING.csv` covers the exhibits of the second revision: 18 rows added, the rows of Table 1, the
  robustness, adoption and posting tables brought to their present sources.
- `0_verification/number_exhibits.py` (new) reads exhibit numbers and sections from the compiled
  manuscript and writes them into `MAPPING.csv` and the README's list of tables and programs.
- Still on the first-round text: `MANIFEST.csv` and the claim rows of `MAPPING.csv`.

## 2026-12-23: cash pay, employer size and destination employers (scripts 126 and 127)

- `3_register_mona/scripts/`: `126_cash_pay_and_size.py`, `127_destination_employers.py`,
  `128_preflight.py`, `run_lane61.py` and `run_lane62.py` shipped as they ran on 22 December
  2026 and registered in `SCRIPTS.csv`; two jobs added to chapter 11 of `master.py`.
  `check_mona_scripts.py`: 97 of 97 files identical in code.
- `4_exhibits/37_fig_cash_pay_size_destinations.py` draws five figures that the manuscript
  does not print; `38_cash_pay_numbers.py` prints the numbers the text quotes on cash pay
  (paper Section 3.2, online appendix Section II.1, response R1.3). Both read the export of
  lanes 61 and 62 from `config.EXPORTS_R2`; `run_all.py` skips them when it is absent.
- `README.md` lists the results kept in the package only; `MAPPING.csv` gains five rows.
- `4_exhibits/run_all.py` finds the builders that need the deposited exports by what they
  read. Builders 23 and 29, which have read them since 21 December, were not on its list, and
  the pack stopped at 23 when the exports were absent.
- `0_verification/build_file_inventory.py` leaves out the downloaded inputs the package's
  `.gitignore` names; `FILES.csv` rebuilt (it dated from September).
- Not yet shipped: scripts 120 to 125 (lanes 55 to 60), whose exports builders 31, 32 and 35
  read. `3_register_mona/README.md` says so.

## 2026-12-21: one notation in the appendix tables

No estimate, sample or export is touched; eight builders in `4_exhibits/` change the symbols and words they print.

- Rows and notes now use the paper's symbols throughout: `beta_L - beta_I` for `tau`; `beta_R`,
  `beta_I - beta_R` and `beta_L - beta_R` for the terms of the cumulative form (`gamma-hat`); `beta_R`,
  `beta_I`, `beta_L` for `b_R`, `b_I`, `b_L` (`07_`, `09_`, `10_`, `14_`, `22_`, `23_`, `36_`). The
  cumulative form is still what several fits were run in, and the notes say which rows are measured
  against the tightening months.
- `36_tab_further_checks.py` reads two rows of other tables by their labels; the labels it looks for
  follow the new ones.
- `07_tab_prepath.py`: the two placebo rows drop the symbol (the note defines the placebo), so the
  table keeps its width.
- `19_tab_register_coverage.py`: the backtest note says "the estimate of the occupation-classified
  design" for an undefined symbol.
- `23_tab_final_checks.py`: two phrases about procedure leave the note.
- `18_` and `24_`, whose tables are not in the appendix, are unchanged.

## 2026-12-21: exhibit labels brought in line with the manuscript

No estimate, sample or export is touched; eight builders in `4_exhibits/` change the words they print.

- `32_tab_round2.py`: the table of the difference between the sexes at ages 26 to 30 now numbers its
  columns as Table 1 of the paper does, (1) the later period against the months before the rate rise
  and (2) the later against the interim period. The numbers in each column are unchanged. The heading
  of Panel B of the flow table ("Share leaving the September employer by March") is printed; it had
  been built into the first tabular and dropped.
- `35_tab_round2b.py`: rows of the flow account and columns of the outcome table say "sample employer"
  for "headline employer", "worked at" for "started at", and "entered" or "left the band by age" for
  "turned 22" and "turned 26", since the account is also built for ages 26 to 30.
- `10_`, `22_`, `23_`: "Young women minus young men" for "female differential"; two captions
  describe their content instead of "the design of Table 1" (`05_`, `22_`); `04_` says "Table 1 of the
  paper" for "Headline".
- `31_fig_round2.py`: the legend of Figure 1 reads "Most exposed quartile of employers", the term of
  the paper.

## 2026-12-21: the Eloundou rating completed (public part; register part pending)

- The rating file of the first two submissions (`3_register_mona/inputs/eloundou_ssyk4.dta`, 394
  occupations) matched the authors' 2018 SOC codes to the 2010 SOC list as they stood, so every
  occupation whose code the 2018 revision changed had no rating: all software and ICT occupations
  (SSYK 2511 to 2519, 3511 to 3515), physicians and personal care. `1_data_public/07` adds the BLS
  2010-2018 crosswalk and writes `eloundou_ssyk4_v2.dta` (425 occupations); without the step it
  reproduces the first file exactly. The first file stays in the package.
- `2_postings/20` reads the new file: both measures now score all 369 occupations of the posting
  data, so the table has two blocks instead of three. `5_occupation_register_public/03` reports the
  agreement of the two rankings on the new file (0.88 across 423 occupations) and still checks the
  first file against the register run's own number (0.87 across 393).
- Register part, lanes 58 and 60 (run and exported 21 December): `4_exhibits/23` reads Panel H of
  the robustness table from the rerun (wrapper 123), and `4_exhibits/35` reads Panels A and B of the
  table on recent graduates from the rerun (wrapper 125). On the completed rating both indices
  score all 104,217 employers of the panel; the estimate at 22-25 on the Eloundou classification is
  -0.0459 (SE 0.0100), against -0.0243 (0.0191) on the first file, and the difference between young
  women and young men is -0.0622 (0.0108), against -0.0710. The exports are in the second-revision
  export folder (`CANARIES_EXPORTS_R2`), not in the public repository. `23` now checks the agreement
  statistics against the run's own summary instead of against typed numbers, and both builders
  refuse an export that is not the run on the completed rating.
- Register part, lane 59 (second run, 21 December): wrapper 124 gives script 108 the connection of
  scripts 112 to 117 (the ODBC driver string, then the named data source; the first run stopped at
  the driver string, which the batch servers have refused since November 2026). `4_exhibits/29`
  reads the adoption table from that run. On the completed rating the two rankings are told apart
  in the business survey of research and development (7.3 points, SE 1.8) and in the worker survey
  of 2024 (30.5, SE 12.6), and not in the firm surveys of 2019, 2021 and 2023.
- PENDING at the release gate: `MANIFEST.csv`, `MAPPING.csv`, `SCRIPTS.csv` and `FILES.csv`.
- Panel H of the table of final checks reports both comparisons (21 December): under each of its
  three rows, `23` adds the same contrast for the later period against the months before the rate
  rise, read from the same export of lane 58 (script 121's block). Each new cell must be the sum of
  the fit's two coefficients and must equal the run's summary to four decimals.

## 2026-09-28: the package brought to the manuscript of 28 September

- Exhibit numbers follow the reordered online appendix everywhere they appear: `MANIFEST.csv`
  (where each number is printed), `MAPPING.csv`, the README's list of exhibits, the pack
  READMEs, `SCRIPTS.csv` and `EXPORTS.csv`, and the header of every builder.
- `2_postings/21` adds row 9 of OA Table A5, the 28 unscored non-military codes added back;
  `4_exhibits/04` prints the labels of OA Table A2 as the manuscript does. Both tables are now
  identical to print.
- `2_postings/24` is new: it counts the 31 occupation codes the index does not score (3
  military, 26 managerial, of which 25 lack the split into levels, and 2 other) and their 3.7
  per cent of advertisements, numbers the paper, the online appendix and the response letter
  state and that were previously counted by hand.
- `2_postings/11` and `12` save the two panels of OA Figure A2 without an alpha channel, which
  had left a blank page in the online appendix; the manuscript now includes these builds.
- `0_verification/check_manifest.py` compares a printed table that was copy-edited after it
  was built (minus signs, en dashes, labels, page fit) number by number, cell by cell.
- The READMEs, `DISCLOSURE.md` and `VERIFICATION.md` state the current counts: 67 MONA files
  (scripts 39 to 108), 38 export runs with 393 files, 29 builders; 67 of 67 files identical in
  code, 41 of 41 tables and 411 of 419 numbers passing, none failing.
- `2_postings/00_employer_counts.py` is new: it rebuilds the employer counts of Online
  Appendix Part V from the public archives, so Part V now reproduces end to end
  (`run_public.sh` runs it when the file is absent). It counts advertisements and the
  entry-level flag only, pseudonymises sole traders with a key that is never published, and
  reproduces the paper's file in every cell (`VERIFICATION.md`, section 4). The pack no longer
  refers to the lab's advertisement monitor, which built the paper's file.
- The replication README and `CITATION.cff` carry the submission date, 30 September 2026.
- `FILES.csv` rebuilt.

## 2026-09-26: the package brought to the manuscript of 26 September

- 27 Sep 2026: script 107 (lane 39c, the sexes in the backdated placebo and the pandemic-year indicator) and script 108 (lane 39d, DAIOE against the Eloundou rating as predictors of reported AI use, each alone and both in one fit) filed with their exports `2026-09-27_0823_s107` and `2026-09-27_1009_s108`; the gate of 108 passed. New builder `4_exhibits/29_tab_adoption_by_index.py` writes OA Table A22 (`tableA_adoption_by_index.tex`), every cell checked against `108_summary.txt`; OA tables from A22 on renumber by one, and MAPPING.csv and the manifest table list follow the compiled appendix. Manifest rows OA385-OA396. Registry catch-up: EXPORT_RUNS.csv gains s104-s108 (it stopped at s103), EXPORTS.csv s107-s108, SCRIPTS.csv 107, 108 and their runners, master.py 106-108; the 105 row of SCRIPTS.csv had unquoted commas that shifted its columns, now repaired (67 of 67 scripts identical in code).
- Night: script 106 (lane 39b: DAIOE and employer teleworkability in one headline fit, split cells, female extension) ran, export `2026-09-26_2324_s106`, both gates exact; numbers in OA III.2 text and the paper (manifest OA362-OA375, M096-M097).
- Late evening: script 105 (lane 39a: the drift from 2019 and 2020, the backdated placebo, the flows clustered by industry) ran on MONA, export `2026-09-26_2103_s105`, gate exact; builder 07 gains the bottom panel of OA Table A19 and builder 22 the industry column of Table A15 Panel D, both checked against `105_summary.txt`. Manifest rows OA348-OA361, M091-M095; OA091-OA092 retired with the sentence that printed them.
- Evening: script 104 (lane 38e, the payment rule behind the counted person-months; the 2019 scoring population and a year x band x group reconciliation) ran on MONA, export `2026-09-26_1909_s104`, both gates exact; new builder `4_exhibits/28_tab_payment_rule.py` writes OA Table A39 (`tableA_payment_rule.tex`), checked line by line against `104_summary.txt`. The three VI.1 tables that followed move one number: uncounted A40, unlinked A41, non-match A42. Manifest rows OA339-OA347, M089-M090. Also today: builders 03 (Figure 3 gains the January 2025 survey reading), 04, 05, 08, 15, 18 and the posting figures 11 and 12 follow the editor-read edits; scripts 105 and 106 (lane 39) are staged in `3_register_mona/scripts` only once their exports land.

The manuscript, online appendix and response letter were rewritten on 25 and 26 September
around tau, the later period against the interim period, and six further register runs
(lanes 37a to 38d) were brought out of MONA. The package follows.

- `3_register_mona/`: scripts 95 to 102, the lane helper `_lane.py` and the six lane runners
  join `scripts/` (58 files; `check_mona_scripts.py` finds the runners' as-run copies in
  `revision/upload/`); the R wrappers are the 26 September versions, which add the retained
  observations to a fit's output (`SCRIPTS.csv` records which exports the earlier versions
  produced). Six export runs join `exports/` under neutral names (69 files; the internal
  filing notes stay out), listed in `EXPORT_RUNS.csv` and `EXPORTS.csv`; `master.py` gains
  chapter 10 with the settings each job ran with.
- Lane 38d (script 103, `run_lane38d.py`, export `2026-09-26_1527_s103`): the headline design re-run with
  employers classified by the Eloundou et al. (2024) rating through script 82's own chain; `4_exhibits/23`
  adds Panel H of OA Table A25 (DAIOE beside Eloundou on the 103,064 employers both indices score, with
  the agreement of the two classifications in its note).
- `5_occupation_register_public/03` states how alike DAIOE and the Eloundou score rank
  occupations (correlation 0.87 across 393 occupations, reproducing the register run's own
  number; 83 per cent of 2024 employment on the same side of the top-quartile cut), the
  sentence of the online appendix's data section; `4_exhibits/23` adds Panel G of OA Table
  A25 (month-of-year terms, lane 38c).
- `4_exhibits/`: `01` rebuilds Table 1 in its five-row design on tau, checked against
  script 97's re-estimation; `02` draws Figure 2 on tau from the eight-band panel of script
  95; `09` and `18` add the tau rows of OA Tables A24 and A27 from the exported covariances;
  `07`, `08`, `10`, `14` and `19` carry the current labels, captions and notes, and `19`
  adds the person-month panel of Table A31; six builders are new (`22` the components behind
  the headline, `23` the final checks, `24` the unlinked payslips, `25` the non-match rates,
  `26` the three-arm backtest, `27` the female pre-path figure). 27 builders, 1 figure and
  the monthly diagnostic of `03` now serve the offline appendix.
- `2_postings/`: `14` and `16` print the manuscript's labels ("Post-rate-rise",
  "Post-launch", "month-of-year"); five scripts are new (`19` the teleworkability split on
  the current window, which now draws panel (b) of Figure A2; `20` the Eloundou table;
  `21` the posting robustness table; `22` the remote-work measures table; `23` the monthly
  coverage figure). `extensions/` holds the two remote-work estimation scripts as they ran
  in the research repository, with their occupation-level results and a README of the
  inputs they need; `run_public.sh` runs 19 to 23.
- `0_verification/`: the table comparison accepts the co-author markup a printed file may
  still carry (`\add{x}` read as x, `\del{x}` and `\rem{x}` removed) and ignores whole-line
  comments; `MANIFEST.csv` regenerated against the 26 September texts (400 rows: 361 numbers
  and 39 tables; the rows of numbers no longer printed removed, 145 rows added). The numbers
  the manifest found to disagree with their source in the last printed digit are listed in
  `VERIFICATION.md`, section 5, for the authors to correct in the manuscript.
- `MAPPING.csv`, `README.md`, `CITATION.cff` and `VERIFICATION.md` updated to the
  manuscript's title, status and exhibit numbers; `FILES.csv` rebuilt.

## 2026-09-25: licences, archival and the scope of what is shipped

- Licences: MIT for the code (`LICENSE`), CC BY 4.0 for the documentation, the aggregated
  exports and the derived tables (`LICENSE-docs`). The repository's top-level `LICENSE`,
  `README.md` and `CITATION.cff` now state the same.
- Archival: the package will be deposited on Zenodo through a GitHub release on acceptance;
  the README and `CITATION.cff` carry a placeholder for the DOI.
- The Yahoo Finance daily series are no longer shipped, since Yahoo's terms restrict
  redistribution. `1_data_public/03` fetches them when they are absent, on the windows of the
  paper's downloads; the monthly series it builds are identical to the paper's.
- The employer counts of Online Appendix Part V remain unshipped as a firm-level derived
  file; the README states why and where their construction is documented.
- The offline appendix is not part of the publication; the drawing of its quarterly posting
  event study was removed from `2_postings/07` (the estimates it writes are unchanged).
- `archive/independent_reproduction/` keeps the do-file of the reproduction only.
- `MANIFEST.csv`: rows M009 and M037 follow the corrected wording of the manuscript.

## 2026-09-25: the package for the revision (EL67898R1)

The replication package was assembled in `replication/` for the revised manuscript, from the
research code of the revision, which remains in the repository under `revision/` and `src/`:

- The public tiers were copied from `src/` (the submitted version's download and processing
  steps and three of its figures) and `revision/local/`, renumbered in run order, their paths
  routed through `config.py`, and rerun end to end with identical output (VERIFICATION.md, 4).
- The register scripts were copied from `revision/mona/` with comments and docstrings rewritten;
  their code is identical to the code that ran (VERIFICATION.md, 1). A runner, `master.py`,
  replaces the batch wrappers under which they ran.
- The exports were copied from `revision/output/` into `3_register_mona/exports/` under neutral
  folder names (date and time of export, and the scripts that wrote them). Internal filing notes
  and R error files were left out. `exports/EXPORT_RUNS.csv` records the original folder of
  every file and its SHA-256.
- The register exhibit builders were copied from `revision/local/` and carry the table notes as
  the manuscript now prints them.
- Two records were moved into `archive/`: the independent reproduction of March 2026, which
  was previously the only content of `replication/`, and the submitted version's script 32.

## 2026-05-06: the submitted version

The code of the version submitted to *Economics Letters*, register scripts included, is in `src/`;
its outputs are in `data/output/`, `tables/` and `figures/`.
