# Replication package for "Same Storm, Different Boats: Generative AI and the Age Gradient in Hiring"

Magnus Lodefalk, Lydia Löthman, Michael Koch and Erik Engberg. Revised version submitted to
*Economics Letters* (EL67898R1), 30 September 2026. Corresponding
author: Magnus Lodefalk, Örebro University School of Business, <magnus.lodefalk@oru.se>.

## Overview

After 2022, Swedish job advertisements fell while share prices rose. Two explanations
compete: the Riksbank's monetary tightening, which began in April 2022, and the release of
ChatGPT in November 2022. The paper examines both on two sources. The first is 4.9 million
public job advertisements from Platsbanken, January 2020 to June 2026, matched to the DAIOE
generative-AI exposure index. The second is the monthly payroll declarations for every
employee in Sweden, linked to Statistics Sweden's registers inside its secure environment
MONA, which let us compare young workers with their older colleagues at the same employer.
The headline estimate, $\tau$, is how much more the young-to-older employment ratio changed
at the employers most exposed to AI (the top quartile) than at other employers, from the
interim period (December 2022 to December 2023) to the later period (January 2024 to June
2025).

The package reproduces the paper in three tiers:

1. **Public data (packs 1, 2 and 5).** Download and process the advertisements and the
   auxiliary series, estimate every posting result and build every table and figure that rests
   on public data: Figure 1, Online Appendix Tables A1, A3 to A11, A23, A31 and A37 to A39, and
   Figures A1 to A3. One command, about 45 minutes on a laptop once the archives are
   downloaded. Two estimation scripts behind the realised remote-work columns of Table A9 ran
   on inputs the package does not ship; they are included with their results
   (`2_postings/extensions/`).
2. **Register exhibits (pack 4).** Rebuild every register table and figure (Table 1, Figures 2
   and 3, and the remaining Online Appendix exhibits) from the aggregated results exported from
   MONA, which the package holds. No register access needed; under a minute.
3. **Register estimation (pack 3).** The scripts that produced those exports, as they ran
   inside MONA on project P1207, with a runner that executes them in order. Rerunning them
   requires access to the registers (see "Data availability"); about 70 hours of batch time for
   chapters 1 to 8 and 10 and about 22 hours for chapter 11.

A verification layer (pack 0) checks three things. The code shipped for MONA is the code that
ran (109 of 109 files identical in code on 28 December 2026). The other two were last run on
the manuscript of 28 September 2026 and are repeated on the final text (`VERIFICATION.md`): every table the package builds is the table the manuscript
prints (41 of 41); and every number printed in the text of the paper and the online appendix
agrees with the file it comes from (411 of 419, none disagreeing; the other eight are hand
counts or readings of printed figures, listed in `VERIFICATION.md`).

## Data availability and provenance statements

### Statement about rights

- [x] The authors of the manuscript have legitimate access to and permission to use the data used in this manuscript.
- [x] The authors of the manuscript have documented permission to redistribute and publish the data contained within this replication package, for the public data shipped in `data/raw/` and for the aggregated exports in `3_register_mona/exports/`, which passed Statistics Sweden's output review before they left MONA.
- [x] Some data cannot be made publicly available: the register microdata behind every employment estimate, described below.
- [x] Some public data are not redistributed but fetched or rebuilt by the package's code: the Platsbanken archives, the Yahoo Finance index series, the WFH Map release and the employer counts of Online Appendix Part V, described below.

### Summary of availability

- [ ] All data **are** publicly available.
- [x] Some data **cannot be made** publicly available.
- [ ] **No data can be made** publicly available.

The posting margin (Figure 1, Online Appendix Parts I.1, I.2, II and V, and the published-aggregates check of III.6) rests entirely on public data and can be reproduced end to end from this package. The employment margin (Table 1, Figures 2 and 3, Online Appendix Parts I.2, III, IV and VI.1) rests on individual-level registers that never leave Statistics Sweden; the package holds the code that ran on them, as it ran, and every aggregate it exported, so every register table and figure can be rebuilt and every printed register number checked, but not recomputed without register access.

### Details on each data source

| Data | Used for | Provider and access | Licence | Shipped |
|---|---|---|---|---|
| Platsbanken historical job advertisements: annual archives 2020 to 2025 (downloaded 24 February 2026) and closed-quarter archives 2026-Q1 and 2026-Q2 (downloaded 24 July 2026), JSONL, zipped | all posting analyses | Swedish Public Employment Service (Arbetsförmedlingen), JobTech Development, <https://data.jobtechdev.se/annonser/historiska/>; downloaded by `1_data_public/01` | CC0 | no (6.2 GB); SHA-256 of each archive in `data/DATA-MANIFEST.csv`, checked by `01 --verify` |
| DAIOE generative-AI exposure by SSYK 2012 occupation and year, of which the paper uses the 2023 cross-section (`daioe_ssyk2012.csv`) | exposure quartiles, both margins | Engberg et al. (2024); the file as distributed by the index's authors in February 2026, two of whom are authors of this paper | redistributed with the authors' permission | yes |
| SSYK 2012 to ISCO-08 correspondence (`ssyk2012_isco08.xlsx`) | crosswalk to O*NET-based scores | Statistics Sweden, <https://www.scb.se> | CC0 | yes |
| SOC 2010 to ISCO-08 crosswalk (`isco_soc_crosswalk2.xls`) | crosswalk | US Bureau of Labor Statistics, <https://www.bls.gov/soc/> | public domain | yes |
| Teleworkability by SOC occupation (`dingel_neiman_telework.csv`) | telework split, OA II.6 and III.2 | Dingel and Neiman (2020), <https://github.com/jdingel/DingelNeiman-workathome> | GPL-3.0 (repository licence) | yes |
| GPT exposure ratings by occupation (`data/raw/eloundou_occ_level.csv`), crosswalked to SSYK 2012 by `1_data_public/07` (`3_register_mona/inputs/eloundou_ssyk4_v2.dta`, 425 occupations; `eloundou_ssyk4.dta`, 394 occupations, is the file of the first two submissions, kept because the register exports to December 2026 were computed from it) | alternative exposure measure: the posting table under the two measures, the reclassification of employers, the adoption table and the table on recent graduates | Eloundou et al. (2024), <https://github.com/openai/GPTs-are-GPTs> | MIT (repository licence) | yes, the authors' file and both crosswalked inputs |
| 2010 SOC to 2018 SOC crosswalk (`data/raw/soc_2010_to_2018_crosswalk.xlsx`) | carries the Eloundou ratings, coded in the 2018 SOC, to the 2010 SOC from which the BLS key to ISCO-08 starts | US Bureau of Labor Statistics, SOC pages of <https://www.bls.gov/soc/> (file dated November 2017) | US government work, public domain | yes |
| Remote and hybrid work in United States job postings, WFH Map public release (`remote_work_in_job_ads_public_data.xlsx`, fetched 24 September 2026) | the Hansen et al. column of OA Table A9 | Hansen, Lambert, Bloom, Davis, Sadun and Taska (2023), <https://wfhmap.com/data/> (Category A, free download) | free to download; no licence grants redistribution | no; see `2_postings/extensions/README.md` |
| Indeed Hiring Lab job-postings index, United States (`indeed_us_aggregate.csv`) | the posting-context figure of the offline appendix | Indeed Hiring Lab, <https://github.com/hiring-lab/job_postings_tracker> | CC BY 4.0 | yes |
| OMX Stockholm 30, OMX Stockholm All-Share and S&P 500 daily closes | Figure 1; the offline appendix | Yahoo Finance (tickers `^OMX`, `^OMXSPI`, `^GSPC`), fetched with `yfinance` by `1_data_public/03_market_and_policy_series.py` | Yahoo terms of service (see note) | no; fetched by the script, see note |
| Riksbank policy rate | the offline appendix's posting-context figure | the dates and levels of the Riksbank's policy-rate decisions, <https://www.riksbank.se>, written into `1_data_public/03_market_and_policy_series.py` | public information | in the script |
| Employment by occupation, age and sex, YREG54BAS (`scb_yreg54bas*.json`) | OA Tables A23 and A31 | Statistics Sweden's statistical database, <https://api.scb.se> (query files shipped) | CC0 | yes |
| Business-register bulk file (`scb_bulkfil.zip`) | industry and legal form of advertising employers, OA V | Statistics Sweden, distributed by Bolagsverket as an EU high-value dataset, <https://vardefulla-datamangder.bolagsverket.se> | open data, free re-use | no; see note |
| Employer-by-month-by-occupation advertisement counts (`firm_month_v2.csv.gz`) | OA Part V and the within-employer rows of Table A9 | built from the Platsbanken archives above by `2_postings/00_employer_counts.py` (employer organisation number as printed in each advertisement) | derived from CC0 data | no; rebuilt by the package, see note |
| Monthly employer declarations at the individual level (AGI, *Arbetsgivardeklaration på individnivå*), 2019 to June 2025; LISA (*Individ*) 2015 to 2023 with the embedded occupation register (*Yrkesregistret*); the education register (SUN 2020); the ICT surveys of enterprises (ITFtg) and individuals (BITA 2024); the enterprise register (*Företagsdatabasen*); Serrano balance sheets (2019) | every employment estimate | Statistics Sweden, through the MONA environment, project P1207 (ORU-MICRO-AI) | confidential | no (the aggregated exports are) |

**Yahoo Finance.** Yahoo's terms restrict redistribution of its data, so the daily index series are not shipped. `1_data_public/03_market_and_policy_series.py` fetches them with the `yfinance` package whenever they are absent, on the windows of the paper's own downloads: the OMX Stockholm 30 (`^OMX`) and the OMX Stockholm All-Share (`^OMXSPI`) from 1 January 2020 to 18 September 2026, the date of the paper's download, and the S&P 500 (`^GSPC`) from 1 January 2020 to 23 February 2026, the last close before the download of 24 February 2026. The month of each download is incomplete and is dropped, so the monthly series run to August 2026. A fetch on 25 September 2026 reproduced the paper's monthly series exactly. With `--refresh` the script fetches the OMX series to the present instead.

**Employer counts for Part V.** Online Appendix Part V reads counts of distinct advertisements by employer (organisation number), month, four-digit occupation and municipality, January 2021 to June 2026 (`firm_month_v2.csv.gz`). The file is not shipped, because it has one row per employer and month; `2_postings/00_employer_counts.py` rebuilds it from the public archives, and `run_public.sh` runs it when the file is absent. Its rules (archives, de-duplication, window, occupation field, the pseudonymisation of organisation numbers that are personal identity numbers, and the entry-level flag) are set out in `2_postings/README.md`; the SHA-256 of the paper's file is recorded in `data/DATA-MANIFEST.csv`. Scripts 14 and 15 of pack 2 read it from `CANARIES_FIRM_CUBE`, and the industry and registration date of each employer from Statistics Sweden's business-register bulk file, which Bolagsverket distributes free of charge (`CANARIES_SCB_BULK`).

**Register data.** The registers were delivered by Statistics Sweden (SCB) to the ORU-MICRO-AI database of Örebro University under project P1207, after approval by the Swedish Ethical Review Authority (Etikprövningsmyndigheten; decisions 2021-05040, 2022-03330-02, 2024-01714-0 and 2025-04205-02). They are analysed inside MONA (Microdata Online Access), SCB's secure remote environment; microdata never leave SCB's servers, and only aggregates that have passed SCB's output review are exported. Researchers affiliated with a Swedish institution may apply to SCB for access to the same registers (<https://www.scb.se/en/services/ordering-data-and-statistics/ordering-microdata/>, <mona@scb.se>); access requires an ethical approval and an SCB project agreement and typically takes several months. Researchers abroad can obtain access through a Swedish host institution. A replicator wishing to rerun the register scripts on P1207 itself should contact the corresponding author, who will assist with the application. The authors will preserve the data and the MONA project folder for at least five years after publication. One further register input cannot be shipped: `utb_grupp2_sun2020_niva3_inr4_nyckel.dta`, a correspondence from Statistics Sweden's education groups to SUN 2020 fields built by a co-author for another project and not released; it is used only by the cuts by field of education (scripts 76, 87 and 88) and is available from the authors on request.

## Computational requirements

### Software

Outside MONA (packs 0, 1, 2, 4 and 5):

- Python 3.12.9 with the packages pinned in `requirements.txt` (pandas 3.0.3, numpy 2.3.5,
  scipy 1.15.3, pyfixest 0.40.1, linearmodels 7.0, statsmodels 0.14.6, matplotlib 3.10.8,
  pyarrow 24.0.0, openpyxl 3.1.5, xlrd 2.0.2, requests 2.34.2, tqdm 4.67.3, yfinance 1.2.0,
  pillow 12.1.0): `python -m pip install -r requirements.txt`.
- R 4.6.0 with HonestDiD 0.2.8, for `2_postings/08_honestdid.R` only.
- Stata is not needed. The do-file of the independent reproduction in Stata 18.5 described in
  Online Appendix II.1 is kept in `archive/` as a record.

Inside MONA (pack 3): Python 3 with numpy, pandas, pyarrow, pyodbc and statsmodels as
installed in MONA in September 2026, and R 4.5.0 with fixest 0.13.2 for every Poisson fit
(versions confirmed from the run logs; `3_register_mona/README.md`).

No random numbers are drawn anywhere in the package, so no seed is set.

### Hardware and runtime

| Tier | Machine | Runtime |
|---|---|---|
| Download of the eight Platsbanken archives (6.2 GB) | any, with a network connection | depends on the connection |
| Packs 1, 2 and 5 | Apple M2, 8 cores, 16 GB, macOS 26.6; peak memory 3.4 GB | 45 minutes (the longest steps are the within-employer design, 12 and 7 minutes, and the processing of the archives, about 5 minutes each) |
| HonestDiD bounds computed from scratch (`--cold`) | as above | several hours; a cache of the paper's run is shipped |
| Pack 4 | as above | under 30 seconds |
| Pack 0 | as above | under a minute |
| Pack 3, chapters 1 to 8 and 10 | a MONA batch server (100 GB of memory per job) | about 70 hours in sequence; the data build of chapter 1 about 23 hours; chapter 10 about 17 hours |

## Description of the code

```
replication/
  README.md, CITATION.cff             this file, how to cite
  LICENSE, LICENSE-docs               the licences of the code and of everything else
  MAPPING.csv                         exhibit and claim -> script -> export -> output
  MANIFEST.csv                        every checked number: where printed, where computed
  FILES.csv                           every file of the package with its size and SHA-256
  VERIFICATION.md, CHANGELOG.md       what was checked and with what result; the history
  config.py                           every path and constant outside MONA, in one place
  requirements.txt, run_public.sh     the environment and the one command
  data/raw/, data/DATA-MANIFEST.csv   the small public inputs, with source, date, licence
  0_verification/                     the checks
  1_data_public/                      download and processing of the public data
  2_postings/                         the posting analyses (and extensions/, see below)
  3_register_mona/                    the register scripts, their inputs and their exports
  4_exhibits/                         the register tables and figures, from the exports
  5_occupation_register_public/       two tables and one check built from published occupational statistics
  archive/                            records kept for provenance, not run
  output/                             what a run writes (tables/, figures/, results/)
```

Each pack has a README listing its scripts in run order with what each estimates, the exhibit
it serves, what it reads and writes, and its runtime; each script's docstring says the same.
Scripts are numbered in run order within a pack. The register scripts keep the numbers under
which they ran (39 to 128), because those numbers name every exported file.

- `1_data_public/` downloads and verifies the Platsbanken archives (01), rebuilds the
  occupation-by-month counts (02), builds the stock-market, policy-rate and US series (03), and
  merges the counts with the DAIOE quartiles (04).
- `2_postings/` estimates Equation (1) and its variants, the event study and the HonestDiD
  bounds, the diagnostics of Online Appendix Part II, and the within-employer design of Part V
  (scripts 00 to 24; `2_postings/README.md`). `2_postings/extensions/` holds the two
  remote-work estimation scripts behind Table A9 as they ran in the research repository, with
  their occupation-level results and a README of the inputs they need.
- `3_register_mona/` holds the 109 files that ran in MONA, the five public score files they
  read, the 38 export runs brought out of MONA (393 files, of which the package reads 91),
  `master.py`, and the disclosure rules (`DISCLOSURE.md`).
- `4_exhibits/` holds 38 builders, one or more register exhibits each, and
  `run_all.py`. Each checks its inputs against a second record of the same fit before writing
  (standard errors against the exported covariance, rows against the run's own summary, Table 1
  against a separate re-estimation of every $\tau$ it prints).
- `5_occupation_register_public/` builds Online Appendix Tables A31 and A23 from Statistics
  Sweden's published employment by occupation and age, and states how alike DAIOE and the
  Eloundou score rank occupations (the data section's sentence on the two measures).
- `0_verification/`: `check_mona_scripts.py` (the shipped MONA code equals the code that ran,
  by syntax tree), `check_manifest.py` (every row of `MANIFEST.csv`), `build_file_inventory.py`
  (writes `FILES.csv`), `number_exhibits.py` (writes the current exhibit numbers into
  `MAPPING.csv` and this file) and `_assemble_manifest.py` (assembles `MANIFEST.csv` from its parts).

## Instructions to replicators

Public data and register exhibits:

1. Install Python 3.12 and the packages in `requirements.txt`, and R with HonestDiD if the
   bounds are to be computed from scratch.
2. From the package root, run `bash run_public.sh`. It downloads the archives into
   `data/raw/platsbanken/` (or give `--no-download` and set `CANARIES_JOBADS_DIR` to a folder
   that already holds them), verifies them against the digests of the paper's run, and runs
   packs 1, 2, 5, 4 and 0 in that order. Step 03 of pack 1 fetches the Yahoo Finance series,
   so the first run needs a network connection. Part V rebuilds its employer counts from the
   archives (step 00 of pack 2) and additionally needs Statistics Sweden's business-register
   bulk file (`CANARIES_SCB_BULK`, see "Data availability"); without it steps 14 and 15 of
   pack 2 stop with a message and the rest of the run is unaffected.
3. Tables are written to `output/tables/`, figures to `output/figures/`, estimates to
   `output/results/`, each under the file name the manuscript uses. With the manuscript folder
   at `CANARIES_PAPER_DIR`, `python 0_verification/check_manifest.py` compares them with print.

Register estimation, inside MONA (requires access to the registers):

1. Copy `3_register_mona/scripts/` and `master.py` into the project folder and the input files
   into its `input` folder; set the project folder in `mona_common.py` (`PROJECT`).
2. `python master.py --list` prints the plan; `python master.py --chapter 1 --run` builds the
   caches, then chapters 2 to 8 and 10. Submit through MONA's batch client as described in
   `3_register_mona/README.md`.
3. Bring out the export folders through Statistics Sweden's output review and place them in
   `3_register_mona/exports/`; pack 4 then rebuilds the exhibits from them.

## List of tables and programs

`MAPPING.csv` is the complete list, with one row per exhibit and per register-backed claim in
the text, and the exact export files. In brief, with the numbers read from the compiled
manuscript by `0_verification/number_exhibits.py`:

<!-- exhibits:begin (written by number_exhibits.py) -->
| Exhibit | Program | Output |
|---|---|---|
| Figure 1 | `4_exhibits/31_fig_round2.py` | `fig1_levels_draft.pdf` |
| Table 1 | `4_exhibits/32_tab_round2.py`; `4_exhibits/01_table1_headline.py` | `table1_twocol.tex`, `table1_headline.tex` |
| Figure 2 | `4_exhibits/31_fig_round2.py` | `fig2_paths_draft.pdf` |
| OA Table A1 | `2_postings/13_top_bottom_occupations.py` | `top_bottom_occupations.tex` |
| OA Table A2 | `4_exhibits/04_tab_estimation_sample.py` | `tableI2_sumstats_employment.tex` |
| OA Table A3 | typed in the manuscript |  |
| OA Table A4 | `4_exhibits/28_tab_payment_rule.py` | `tableA_payment_rule.tex` |
| OA Table A5 | `4_exhibits/19_tab_register_coverage.py` | `tableIV1_coverage.tex` |
| OA Table A6 | `4_exhibits/25_tab_nonmatch.py` | `tableA_nonmatch.tex` |
| OA Table A7 | `4_exhibits/19_tab_register_coverage.py` | `tableIV3_backtest.tex` |
| OA Table A8 | `4_exhibits/18_tab_score_precision_and_coverage.py` | `tableA_occ_coverage.tex` |
| OA Table A9 | `4_exhibits/32_tab_round2.py` | `tableA_sex2630.tex` |
| OA Table A10 | `4_exhibits/32_tab_round2.py` | `tableA_levels_quartile.tex` |
| OA Table A11 | `4_exhibits/32_tab_round2.py` | `tableA_step2023.tex` |
| OA Table A12 | `4_exhibits/32_tab_round2.py` | `tableA_paths2019.tex` |
| OA Table A13 | `4_exhibits/30_honestdid_round2.R`; `4_exhibits/32_tab_round2.py` | `tableA_bounds.tex` |
| OA Figure A1 | `4_exhibits/30_honestdid_round2.R`; `4_exhibits/31_fig_round2.py` | `fig3_bounds_draft.pdf` |
| OA Table A14 | `4_exhibits/32_tab_round2.py` | `tableA_destinations.tex` |
| OA Table A15 | `4_exhibits/33_tab_arrivals.py` | `tableA_arrivals.tex` |
| OA Table A16 | `4_exhibits/35_tab_round2b.py` | `tableA_margins.tex` |
| OA Table A17 | `4_exhibits/35_tab_round2b.py` | `tableA_account.tex` |
| OA Table A18 | `4_exhibits/35_tab_round2b.py` | `tableA_pay.tex` |
| OA Table A19 | `4_exhibits/35_tab_round2b.py` | `tableA_office.tex` |
| OA Table A20 | `5_occupation_register_public/02_occupation_mix_by_sex.py` | `tableA_occ_mix_by_sex.tex` |
| OA Table A21 | `4_exhibits/35_tab_round2b.py` | `tableA_graduates.tex` |
| OA Table A22 | `4_exhibits/36_tab_further_checks.py` | `tableA_further_checks.tex` |
| OA Table A23 | `4_exhibits/05_tab_descriptive_bands.py` | `tableA_descriptive_bands.tex` |
| OA Figure A2 | `4_exhibits/12_fig_first_stage.py` | `figA2_first_stage.pdf` |
| OA Table A24 | typed in the manuscript |  |
| OA Table A25 | `4_exhibits/14_tab_window.py` | `tableA_window.tex` |
| OA Table A26 | `4_exhibits/22_tab_headline_components.py` | `tableA_headline_components.tex` |
| OA Figure A3 | `4_exhibits/06_fig_prepath.py` | `fig_prepath.pdf` |
| OA Table A27 | `4_exhibits/07_tab_prepath.py` | `tableA_prepath.tex` |
| OA Table A28 | `4_exhibits/10_tab_cluster_industry.py` | `tableA_cluster_industry.tex` |
| OA Figure A4 | `4_exhibits/02_figure2_age_profile.py` | `fig2_age_profile.pdf` |
| OA Table A29 | `4_exhibits/15_tab_gender_split.py` | `tableA_gender_split.tex` |
| OA Table A30 | `4_exhibits/09_tab_industry_credit.py` | `tableA_industry_credit.tex` |
| OA Table A31 | `4_exhibits/23_tab_final_checks.py` | `tableA_final_checks.tex` |
| OA Table A32 | `4_exhibits/29_tab_adoption_by_index.py` | `tableA_adoption_by_index.tex` |
| OA Table A33 | `4_exhibits/32_tab_round2.py` | `tableA_monetary.tex` |
| OA Table A34 | `4_exhibits/32_tab_round2.py` | `tableA_young_score.tex` |
| OA Table A35 | typed in the manuscript |  |
| OA Figure A5 | `2_postings/18_figures.py` | `fig1_two_panel.pdf` |
| OA Table A36 | `2_postings/10_summary_statistics.py` | `tableI2b_sumstats_postings.tex` |
| OA Table A37 | `2_postings/20_eloundou_postings.py` | `tableA_eloundou_postings.tex` |
| OA Table A38 | `2_postings/14_within_employer.py`; `2_postings/16_appendix_tables.py` | `firm_within_did.tex` |

Built by the package and not printed in the paper or its online appendix:

| Where | Program | Output |
|---|---|---|
| offline appendix | `4_exhibits/34_tab_sep_mirror.py` | `tableA_sep_mirror.tex` |
| package only | `4_exhibits/03_figure3_quarterly_path.py` | `fig3_quarterly_path.pdf` |
| offline appendix | `2_postings/07_event_study.py`; `2_postings/08_honestdid.R`; `2_postings/09_honestdid_figure.py` | `figA3_event_study.png`, `figA6_rambachan_roth.png` |
| offline appendix | `2_postings/11_rate_sensitivity.py`; `2_postings/19_telework_split_extended.py` | `figA_rate_sensitivity_scatter.png`, `figA_telework_robustness.png` |
| offline appendix | `2_postings/22_tab_remote_measures.py` | `tableA_remote_measures.tex` |
| offline appendix | `2_postings/17_accounting_to_june_2026.py` | `postings_accounting.tex` |
| offline appendix | `2_postings/17_accounting_to_june_2026.py` | `coverage_by_source.tex` |
| offline appendix | `2_postings/23_fig_posting_coverage_monthly.py` | `fig_posting_coverage_monthly.pdf` |
| offline appendix | `2_postings/21_posting_robustness.py` | `tableA_posting_robustness.tex` |
| offline appendix | `2_postings/03_extend_2026_and_did.py`; `2_postings/16_appendix_tables.py` | `postings_extended.tex` |
| offline appendix | `2_postings/06_seasonality.py`; `2_postings/16_appendix_tables.py` | `postings_seasonality.tex` |
| offline appendix | `2_postings/04_decile_gradient.py` | `postings_decile_gradient.pdf` |
| offline appendix | `2_postings/04_decile_gradient.py`; `2_postings/16_appendix_tables.py` | `postings_deciles.tex` |
| offline appendix | `4_exhibits/13_tab_fixed_contrasts.py` | `tableA_fixed_contrasts.tex` |
| offline appendix | `4_exhibits/08_tab_profile_bands.py` | `tableA_profile_split65.tex` |
| offline appendix | `4_exhibits/11_tab_continuous_profile.py` | `tableA_age_profile.tex` |
| offline appendix | `4_exhibits/27_fig_prepath_female.py` | `fig_prepath_female.pdf` |
| offline appendix | `4_exhibits/16_tab_education_mix.py` | `tableA_education_mix.tex` |
| offline appendix | `4_exhibits/17_tab_contrast_by_track.py` | `tableA_contrast_by_track.tex` |
| offline appendix | `4_exhibits/18_tab_score_precision_and_coverage.py` | `tableA_size_reliability.tex` |
| offline appendix | `5_occupation_register_public/01_published_age_gap.py` | `public_yreg.tex` |
| offline appendix | `4_exhibits/19_tab_register_coverage.py` | `tableIV2_vintage.tex` |
| offline appendix | `4_exhibits/26_tab_backtest_arms.py` | `tableIV4_backtest_arms.tex` |
| offline appendix | `4_exhibits/20_fig_backtest.py` | `figA1_asof_backtest.pdf` |
| offline appendix | `2_postings/14_within_employer.py --variants` | `firm_within_variants.tex` |
| offline appendix | `2_postings/15_within_employer_heterogeneity.py`; `2_postings/16_appendix_tables.py` | `firm_heterogeneity.tex` |
| offline appendix | `4_exhibits/21_tab_uncounted.py` | `tableA_uncounted.tex` |
| offline appendix | `4_exhibits/24_tab_unlinked.py` | `tableA_unlinked.tex` |
| offline appendix | `2_postings/18_figures.py` | `figA_posting_context.pdf` |
| offline appendix | `4_exhibits/03_figure3_quarterly_path.py --monthly` | `fig3_monthly_path.pdf` |
| offline appendix | `2_postings/14_within_employer.py`; `2_postings/18_figures.py` | `fig3_firm_entry_es.pdf` |
| package only | `4_exhibits/37_fig_cash_pay_size_destinations.py` | `fig_older_step.pdf` |
| package only | `4_exhibits/37_fig_cash_pay_size_destinations.py` | `fig_cash_pay.pdf` |
| package only | `4_exhibits/37_fig_cash_pay_size_destinations.py` | `fig_size.pdf` |
| package only | `4_exhibits/37_fig_cash_pay_size_destinations.py` | `fig_destinations.pdf`, `fig_destination_paths_all_bands.pdf` |
<!-- exhibits:end -->

Every register exhibit in pack 4 reads exports written by the MONA scripts named in
`MAPPING.csv` (column `mona_scripts`); `3_register_mona/README.md` lists the chapter of
`master.py` that produces each. The last check to run, script 102
(month-of-year terms), returned on 26 September 2026 (export `2026-09-26_1208_s102`)
and is reported in Online Appendix Table A26, Panel G.

## Scope: the offline appendix

The manuscript repository also holds an offline appendix (`appendix_offline_v3.tex`) with
material from earlier versions of the paper and, since 26 September 2026, three exhibits and
one passage moved out of the online appendix: the posting-context figure (`18_figures.py`,
`figA_posting_context.pdf`), the entry-level event study of the within-employer design
(`18_figures.py`, `fig3_firm_entry_es.pdf`), the monthly counterpart of Figure 3
(`4_exhibits/03 --monthly`, `fig3_monthly_path.pdf`) and the passage "How the three
results fare". The package still builds those three figures. The offline appendix is not part
of the publication, and the package holds no code for its other exhibits.

## Scope: results kept in the package only

Two register runs of 22 December 2026 (scripts 126 and 127, `3_register_mona/README.md`)
produced more than the manuscript reports. The manuscript states one of their results in
words, without an exhibit: the abrupt rise in employment at ages 50 to 69 in the first
quarter of 2023 consists of occupational pensions recorded without cash pay, and Table 1's
first column at ages 22 to 25 is given on person-months with cash pay (paper Section 3.2;
online appendix Sections I.3 and II.1). `4_exhibits/38_cash_pay_numbers.py` prints every
number those passages quote. The following results are in the package and not in the
manuscript:

| Result | Program | Output |
|---|---|---|
| Head counts at ages 50 to 69 by quarter, with and without cash pay, most exposed and other employers | `4_exhibits/37_fig_cash_pay_size_destinations.py` | `fig_older_step.pdf` |
| Table 1 on person-months with cash pay and on the panel ending December 2024 (ages 22 to 25, women minus men, ages 26 to 30) | the same | `fig_cash_pay.pdf` |
| Table 1 for employers under 100 and with 100 or more workers in 2019, and the difference between the two | the same | `fig_size.pdf` |
| Size and value added per employee of the employer the young work for a year later, women minus men: twelve tests and the paths by cohort | the same | `fig_destinations.pdf`, `fig_destination_paths_all_bands.pdf` |

Each figure comes with the table of the numbers it draws (`output/results/<figure>_numbers.csv`).
The rules by which the results are read were fixed in the scripts before the runs, and the
run summaries in the export folder state each rule and its verdict. Like every export of the
second revision, these are deposited with the package at publication (`CANARIES_EXPORTS_R2`).

## Licence

The code (every `.py`, `.R`, `.do` and `.sh` file) is released under the MIT licence
(`LICENSE`). The documentation, the aggregated register exports in `3_register_mona/exports/`,
the derived data files the authors built (`data/raw/postings_ssyk4_monthly_2026-02-24.csv`,
`2_postings/extensions/results/`) and the tables, figures and result files the code writes
are released under the Creative Commons Attribution 4.0 International licence (CC BY 4.0,
`LICENSE-docs`). Third-party data shipped in `data/raw/` and `3_register_mona/inputs/` keep
their own licences, listed in the table above and in `data/DATA-MANIFEST.csv`. Register
microdata are not part of the package and are not licensed by it.

## Archival

On acceptance the package will be deposited on Zenodo through a GitHub release of this
repository, which assigns it a DOI. Until then the package is available at
<https://github.com/Magnus-L/canaries-sweden> and is not yet archived.

DOI: **[to be assigned on deposit]**

## References

Dingel, J. I. and Neiman, B. (2020). How many jobs can be done at home? *Journal of Public
Economics* 189, 104235. Data: <https://github.com/jdingel/DingelNeiman-workathome>.

Eloundou, T., Manning, S., Mishkin, P. and Rock, D. (2024). GPTs are GPTs: Labor market impact
potential of LLMs. *Science* 384(6702), 1306-1308. Data:
<https://github.com/openai/GPTs-are-GPTs>.

Engberg, E., Görg, H., Lodefalk, M., Javed, F., Längkvist, M., Monteiro, N. P., Kyvik Nordås,
H., Pulito, G., Schroeder, S. and Tang, A. (2024). AI Unboxed and Jobs: A Novel
Measure and Firm-Level Evidence from Three Countries. IZA Discussion Paper 16717.

Hansen, S., Lambert, P. J., Bloom, N., Davis, S. J., Sadun, R. and Taska, B. (2023). Remote
Work across Jobs, Companies, and Space. NBER Working Paper 31007. Data: <https://wfhmap.com/data/>.

Indeed Hiring Lab. Job postings tracker. <https://github.com/hiring-lab/job_postings_tracker>.

JobTech Development, Arbetsförmedlingen. Historical job advertisements (Platsbanken).
<https://data.jobtechdev.se/annonser/historiska/>.

Rambachan, A. and Roth, J. (2023). A more credible approach to parallel trends. *Review of
Economic Studies* 90(5), 2555-2591.

Statistics Sweden. Employed persons by occupation, age and sex (YREG54BAS). Statistical
database, <https://www.statistikdatabasen.scb.se>.

Statistics Sweden. ORU-MICRO-AI, project P1207: monthly employer declarations at individual
level (AGI), LISA and the occupation register, the education register, the ICT surveys of
enterprises and individuals, the enterprise register and Serrano balance sheets. Accessed
through MONA, 2026.

## Acknowledgements

The package was prepared by the authors with assistance from Claude (Anthropic) in writing,
running and verifying code, as the paper's declaration on generative AI states. Every script
and document was reviewed by the authors, who take responsibility for it.
