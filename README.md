# Where fund flows predict returns: replication code

Code and outputs for the paper *"Where fund flows predict returns: daily
evidence from a category-level panel of Turkish funds"*.

The scripts download the daily fund data published by the Turkish Electronic
Fund Trading Platform (TEFAS, [tefas.gov.tr](https://www.tefas.gov.tr)),
build the fund-day panel and produce every table and figure in the paper.

## Running the code

The scripts were written as Google Colab cells and expect a Google Drive
folder `MyDrive/Tefas/`. Run them in order. Scripts 04–08 use objects created
by the earlier ones, so run them in the same Colab session as 03.

| Script | What it does | Output |
|---|---|---|
| `code/01_download_mutual_panel.py` | Downloads daily TEFAS records for investment funds (`kind="YAT"`) from 1 Sep 2021, one CSV per day, via [`pytefas`](https://pypi.org/project/pytefas/). Resumable. | `Tefas/data/tefas_daily_YYYY-MM-DD.csv` |
| `code/02_download_pension_panel.py` | The same for pension funds (`kind="EMK"`). | `Tefas/pension_daily/tefas_emk_YYYY-MM-DD.csv` |
| `code/03_complete_analysis.py` | Builds the panels; Tables 1, 2, 8 (Panel A) and 10; return autocorrelations; category estimates (Table 4, first column). | console |
| `code/04_revision_analyses.py` | Inference (Table 3), return chasing and the Gelbach decomposition (§4.1), reconciliation of specifications (2) and (3), category differences and Holm tests (Table 4), extended controls and risk adjustment (Table 6), delayed-valuation tests (Table 7), pension mandates, data-construction counts (Table 1), permutation tests, event-time Figure 1. | `final_output/revision_R1_results.*`, `figure1_event_time_joint.png` |
| `code/05_portfolio.py` | Long-only strategy with a fixed buy order, category-matched and equity benchmarks, and the settlement-accounted backtest (Table 9). | `final_output/revision_R1b_results.*` |
| `code/06_controls_and_predicted_flow.py` | Controls added one group at a time on a common sample; predicted vs residual flow (§4.1, §4.4). | `final_output/revision_R1c_results.*` |
| `code/07_sample_composition_and_years.py` | Days vs funds decomposition and calendar-year estimates (Table 5). | `final_output/revision_R1d_results.*` |
| `code/08_raw_spec_umbrella_pension.py` | Specification (0) at every horizon (Table 2), the history of fund-days missing a control, official TEFAS umbrella types (Table 5, Appendix Table A1) and the pension comparison with 21 lags (Table 8, Panel B). Needs `data/tefas_umbrella_2026-12-24.csv` copied to `MyDrive/Tefas/`. | `final_output/revision_R1e_results.*` |

Install the requirements in Colab with `pip install -r requirements.txt`.
Script 01 installs `pytefas` itself.

## Data

- **Daily TEFAS records.** Prices, units outstanding, investor counts and titles for every fund, 1 September 2021 to 17 July 2026. Records to December 2024 were retrieved retrospectively with script 01; later records were saved daily as published. The raw files are not redistributed here; script 01 rebuilds them from TEFAS.
- **`data/tefas_umbrella_2026-12-24.csv`.** The official TEFAS umbrella type of all 2,127 investment funds listed on 24 December 2026, taken from the TEFAS fund-returns page.

## Outputs

`results/` holds the console output of each script from the runs reported in
the paper.

- **`complete_analysis_output.txt`.** Interpretive console messages from an earlier draft have been removed; the numbers are unchanged.
- **The original strategy.** The output of 03 and the C5 block of `revision_R1_results.txt` come from a run before the buy order was fixed. The scripts here buy new entrants in order of flow, highest first, and the paper's Table 9 uses `revision_R1b_results.txt`.

Newey–West standard errors use 21 lags throughout (`NW_LAGS = 21` in 03).

## Licence

Code: MIT (see `LICENSE`). TEFAS data are subject to TEFAS terms of use.
