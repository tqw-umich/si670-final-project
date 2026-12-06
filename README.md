# Predicting Immediate Jeopardy Citations in U.S. Nursing Homes

SI 670 Applied Machine Learning, Fall 2026

Team: Mustafa Ashfaq, Bill Long, Qianwei (Joyce) Tao

## What this project does

State agencies cannot inspect every nursing home on time, so the order of inspections matters.
We ask whether a model can rank homes by their risk of an immediate jeopardy (IJ) citation
in the next 12 months, using only public CMS data dated before a cutoff. An IJ citation
(scope and severity J, K, or L) is the most serious inspection finding.

We compare three supervised models (logistic regression, random forest, XGBoost) with four
rule baselines. One of the rules is our approximation of the CMS Risk-Based Survey criteria
from QSO-26-14-NH.

The full write-up is in [`report/SI670F26_final_report.docx`](report/SI670F26_final_report.docx).

## Main results

We train on the July 2024 snapshot and test once on the July 2025 snapshot
(14,707 homes, 10.3% with an IJ citation in the next 12 months).

| Method | PR AUC | ROC AUC | Precision in top 10% |
|---|---|---|---|
| XGBoost | 0.245 | 0.717 | 28.9% |
| Logistic regression | 0.238 | 0.711 | 27.3% |
| Random forest | 0.233 | 0.712 | 28.3% |
| Rule: CMS rules (approximate) | 0.192 | 0.656 | 23.2% |
| Rule: health inspection score | 0.189 | 0.651 | 23.5% |
| Rule: prior IJ (24 months) | 0.187 | 0.653 | 23.3% |
| Rule: state IJ rate | 0.174 | 0.647 | 23.8% |

* Every model beats every rule. XGBoost gains 0.053 PR AUC over the best rule
  (95% bootstrap interval 0.034 to 0.071).
* Without state features the models lose a little (best 0.230) but still beat every rule.
* Homes that our CMS rules call low risk had a 3.3% IJ rate. The same number of homes
  picked by the model had 1.8%.

All numbers come from `results/`. The key files are `main_results.csv` and `summary.json`.

## Repository layout

```
.
├── README.md
├── requirements.txt
├── src/                 pipeline code (see below)
├── results/             tables and summaries written by the pipeline
├── figures/             charts used in the report and poster
├── report/              final report
├── baselines/           early baseline scripts from the proposal stage
├── data.zip             raw CMS files, compressed (see Data)
└── data/                created by unzipping data.zip, ignored by git
```

| File | Purpose |
|---|---|
| `src/config.py` | File names, snapshot cutoff dates (train 2024-07-01, test 2025-07-01), severity codes, CMS point values |
| `src/features.py` | Loads and merges the CMS files, then builds one row per home per cutoff: 48 features from data before the cutoff and the label from the 12 months after |
| `src/rules.py` | Rule baselines: prior IJ count, weighted health inspection score, state IJ rate, and 7 of the 11 CMS criteria |
| `src/models.py` | Preprocessing pipelines, the three models and their grids, GridSearchCV (stratified 5-fold, PR AUC), metrics, bootstrap interval |
| `src/figures.py` | Charts and the SHAP summary for XGBoost |
| `src/run_all.py` | Runs everything in order and saves every table and figure |

## Setup

Python 3.10 or newer.

```bash
pip install -r requirements.txt
```

On macOS, XGBoost also needs the OpenMP runtime: `brew install libomp`.

## Data

All data is public from the CMS Provider Data Catalog, nursing homes topic:
https://data.cms.gov/provider-data/topics/nursing-homes

The raw files are too large for GitHub as CSV (about 470 MB), so the repo has them
compressed in `data.zip` (37 MB). Unzip it at the repo root to create the `data/` folder:

```bash
unzip data.zip
```

The `data/` folder is ignored by git. It holds these 10 CSV files:

| File | Source |
|---|---|
| `NH_HealthCitations_Dec2025.csv` | archived snapshot `nursing-homes_2026-01-14.zip` |
| `NH_SurveyDates_Dec2025.csv` | same archive |
| `NH_Penalties_Dec2025.csv` | same archive |
| `NH_ProviderInfo_Dec2025.csv` | same archive |
| `NH_Ownership_Dec2025.csv` | same archive |
| `NH_QualityMsr_MDS_Dec2025.csv` | same archive |
| `NH_QualityMsr_Claims_Dec2025.csv` | same archive |
| `NH_HealthCitations_Oct2026.csv` | current release (Oct 2026) |
| `NH_SurveyDates_Oct2026.csv` | current release |
| `NH_Penalties_Oct2026.csv` | current release |

To download the files from CMS yourself: archived snapshots are under Archived data on
the CMS page (annual 2026 zip).
In the current-release zip, CMS adds a short ID prefix to each file name
(for example `r5ix-sfxw_2026-10-01_NH_HealthCitations_Oct2026.csv`). Rename the files
to the names above.

## Run

```bash
python src/run_all.py          # full run, about 15 to 40 minutes on a laptop
python src/run_all.py --fast   # one setting per grid, a few minutes (quick check)
```

Outputs go to `results/` and `figures/`. The run also writes the two snapshot tables and
the fitted models to `results/`.

The pipeline runs these steps:

1. Build the train and test snapshots.
2. Score the four rule baselines on the test year.
3. Tune and test the three models, with and without state features.
4. Bootstrap the PR AUC gain of the best model over the best rule.
5. Analyze the homes that the CMS rules call low risk.
6. Run a random 80/20 split on the test year, with and without staffing and quality features.
7. Run a two-stage model (inspected, then IJ) and a short-history check.
8. Make the figures and the SHAP summary.

## Design choices that prevent leakage

* Every feature uses records dated before the cutoff. Labels use citations dated in the
  12 months after the cutoff.
* The main evaluation is a time split. Hyperparameters are tuned only on the training
  snapshot, and the test snapshot is scored once.
* Imputation, scaling, and one-hot encoding are inside the scikit-learn pipeline, so they
  are fit only on training folds.
* Citations from the two releases are merged on home, survey date, and deficiency tag.
  When a citation is in both releases we keep the newer version.
* We do not use the CMS star ratings from the provider file as features, because the
  December 2025 ratings include inspections inside the test label window. We rebuild a
  health inspection score from dated citations.
* Staffing and quality measures (December 2025 release) cover periods before July 2025,
  so they are used only in the test-year random-split experiment.

## Reproducibility

Random seeds are fixed (`RANDOM_STATE = 670`). The data counts, rule baselines, and CMS rule
tables reproduce exactly. Model scores can move by about 0.003 PR AUC across package
versions, and the selected hyperparameters can change between near-tied settings.
The saved results were produced with Python 3.12, pandas 3.1.2, NumPy 2.5.5,
scikit-learn 1.9.1, XGBoost 3.4.1, and SHAP 0.54.1.

## Limitations

* A home that is not inspected cannot be cited, so a negative label does not always mean
  the home was safe.
* Both data releases were published after our cutoffs, and each keeps only recent
  inspection cycles.
* Four of the eleven CMS criteria use data that is not public, so our CMS baseline is an
  approximation.

## Code provenance

All code in `src/` was written for this project. We did not copy code from other
projects. We use these open-source libraries: pandas, NumPy, scikit-learn, XGBoost,
SHAP, matplotlib, joblib.

AI assistance: We used an AI assistant (Claude) to help write and revise parts of the
code, such as data processing, model training, and comments. The team designed the
analysis, reviewed and tested all code, and ran the full pipeline. All results in the
report come from this code.
