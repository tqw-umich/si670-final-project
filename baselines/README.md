# Baseline Scripts (proposal stage)

These are the early baselines we wrote when choosing between two candidate tasks. We chose the nursing home task. The final pipeline is in `../src/`, and it does not use these scripts. They expect a different data folder layout, described below.

Two candidate tasks, each with a working baseline (sklearn: LogReg / RandomForest / HistGB).

| Script | Task | Data |
|---|---|---|
| `tennis_baseline.py` | Predict net approaches per point (A: serve-and-volley, B: any net approach) | Match Charting Project |
| `nh_baseline.py` | Predict nursing homes getting an immediate-jeopardy (J/K/L) citation | CMS Nursing Home data |

## Data

The data files are too big for GitHub, so they are on Google Drive:
**https://drive.google.com/drive/folders/14tHav6UIu3kfJNIq19XhuR7Lg_yTIM2n?dmr=1&ec=wgc-drive-%5Bmodule%5D-goto**

Download the zips, unzip them, and pass the folder path to each script.

- **Tennis**: folder with `charting-m-points*.csv`, `charting-w-points*.csv`, `charting-m-matches.csv`, `charting-w-matches.csv`.
  Original source: Jeff Sackmann's Match Charting Project (github.com/JeffSackmann/tennis_MatchChartingProject).
- **Nursing homes**: folder with two subfolders:
  - `nh_annual/jan/` – Dec 2025 snapshot (ProviderInfo, HealthCitations, Penalties, Ownership)
  - `nh_current/` – Oct 2026 files (HealthCitations, SurveyDates)
  Original source: CMS Provider Data Catalog (data.cms.gov/provider-data).

## How to run

```bash
pip install pandas numpy scikit-learn
python tennis_baseline.py path/to/tennis_folder
python nh_baseline.py path/to/nh_folder
```

Each script prints its results (AUC, PR-AUC, etc.) as JSON.
