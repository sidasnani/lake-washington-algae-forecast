# Lake Washington Chlorophyll Forecast

## Problem

Harmful algal blooms can affect recreation, drinking water, and lake life. A
forecast could help lake users and managers prepare, but it must be evaluated
carefully before it can support warnings.

## Goal

Build a research prototype that forecasts Lake Washington chlorophyll levels
one, three, and five days ahead, then evaluate the workflow on other lakes.

This project is not an official bloom-warning system. It is a research and
demonstration project with a fully documented data pipeline and transparent
evaluation.

## Approach

The prototype predicts chlorophyll, a sensor-based indicator of algae, one,
three, and five days ahead. It uses:

- Near-continuous Lake Washington buoy readings
- Shallow-profile Lake Sammamish readings
- Lake Mendota YSI readings, retained in RFU
- NOAA weather observations as shared Washington/Sammamish proxy features

Models use past chlorophyll and calendar features; Washington and Sammamish
also use weather fields from the Sea-Tac NOAA station. Mendota weather fields
were excluded because their units and quality definitions were not verified.
Satellite imagery, satellite indices, and XGBoost are not part of the current
models.

## Evaluation

The 1/3/5-day extension uses a chronological held-out test period beginning
September 28, 2025. Targets are matched to exact calendar dates, and training
labels that cross the test boundary are excluded.

The held-out evaluation compares persistence, a monthly seasonal average, and
Random Forest on the same test dates for each horizon. Persistence predicts
that chlorophyll will stay at its forecast-start reading.

| Horizon | Test forecasts | Random Forest R² | Random Forest RMSE (ug/L) | Random Forest warning F1 | Persistence RMSE (ug/L) | Persistence F1 |
|---|---:|---:|---:|---:|---:|---:|
| 1 day | 343 | 0.883 | 0.503 | 0.796 | 0.517 | 0.841 |
| 3 days | 335 | 0.693 | 0.821 | 0.713 | 0.883 | 0.714 |
| 5 days | 330 | 0.606 | 0.931 | 0.711 | 1.066 | 0.675 |

The project’s development targets are R² >= 0.60 and F1 >= 0.70. Random Forest
met both targets at all three horizons on this test period; the 5-day scores
were close to those targets. It had lower RMSE than persistence at all
horizons, but warning F1 was lower at 1 day, nearly tied at 3 days, and higher
at 5 days. Forecast errors generally grow with the horizon, and the largest
errors show that high chlorophyll readings can be underestimated.
The monthly seasonal-average baseline had higher RMSE at every horizon; its
full regression and warning scores are in the detailed metrics report.

Warning scores use a fixed 2.36 ug/L project cutoff. This is not an official
bloom or health-warning threshold, and the extension does not establish that
the cutoff was derived from training data only. Results are from one held-out
period and do not establish reliable public warnings. See
`results/phase_2_extension_metrics.txt` for detailed scores and confusion
counts, and `results/phase_2_extension_summary_analysis.md` for the full
analysis and limitations.

## Why it matters

The current prototype combines public buoy and weather data rather than
depending on expensive monitoring equipment. If the approach proves useful, the
same general workflow could be adapted to other lakes. Satellite data is a
possible future addition, not part of the current model.

## Current progress

- Annual King County Lake Washington profile exports for 2021–2026 are stored
  in `data/buoy/`.
- `notebooks/01_clean_data.ipynb` loads the tab-separated exports, skips the
  export warning line, checks sensor quality flags, selects chlorophyll and
  dissolved-oxygen readings flagged `Good` within 0.8–1.2 m, and keeps the
  selected reading closest to 1.0 m for each profile.
- Selected profiles are averaged by date into `data/buoy_daily.csv`. The
  resulting table contains 1,978 unique dates, from 2021-02-08 through
  2026-11-23. There are 36 gaps in observed dates; missing dates are preserved
  rather than filled.
- The NOAA GHCN-Daily download is stored unchanged at
  `data/noaa/USW00024233.csv`. The file covers station USW00024233,
  Seattle-Tacoma Airport.
- `data/clean_daily.csv` contains one row per observed buoy date, with daily
  chlorophyll, water temperature, dissolved oxygen, and joined weather values.
- `data/model_table.csv` contains complete rows with an exact next-calendar-day
  chlorophyll target. It is not aligned to the next observed buoy row.
- `data/model_ready_multi_horizon.csv` contains the shared past-only features
  and exact 1-, 3-, and 5-calendar-day chlorophyll targets. Eligible targets
  are available for 1,728, 1,696, and 1,684 forecast origins, respectively.
- `results/phase_2_extension_test_predictions.csv` contains saved held-out
  predictions from the original Washington-only evaluation.
- `data/processed/extension/` contains the cleaned, model-ready, audited,
  held-out prediction, and metrics files for the multi-lake extension.
- `app/app.py` provides a historical evaluation replay with lake, experiment,
  horizon, date, and threshold selectors. It displays the Random Forest
  forecast and absolute error, a prominent cutoff-based risk indicator, and
  Random Forest and available seasonal-average scores. Graph colors show
  observed values relative to the selected cutoff. Risk labels are exploratory
  project comparisons, not official bloom warnings. The dashboard does not
  train or serve a live model.
- `results/multi_lake_extension_overall_analysis.md` summarizes the extension
  results, transfer experiments, thresholds, plots, and limitations.
- `results/phase_2_extension_summary_analysis.md` records the full results,
  dashboard examples, and limitations.
- The chlorophyll time-series and histogram charts are stored in `results/`.

### Washington seasonal-average comparison

These scores use the same held-out dates as the Washington Random Forest
results above and the fixed 2.36 µg/L project cutoff. Accuracy is calculated
from the reported confusion counts.

| Horizon | Test origins | Seasonal R² | Seasonal RMSE (µg/L) | Precision | Recall | F1 | Accuracy |
|---|---:|---:|---:|---:|---:|---:|---:|
| 1 day | 343 | 0.463 | 1.078 | 50.7% | 88.6% | 0.645 | 87.5% |
| 3 days | 335 | 0.449 | 1.101 | 49.3% | 88.1% | 0.633 | 87.2% |
| 5 days | 330 | 0.421 | 1.128 | 44.6% | 86.8% | 0.589 | 86.1% |

Random Forest reduces RMSE relative to the seasonal average by **0.575 µg/L
(53.3%)** at 1 day, **0.279 µg/L (25.4%)** at 3 days, and **0.197 µg/L
(17.5%)** at 5 days. It also has higher R², precision, F1, and accuracy at
each horizon. Seasonal-average recall ties Random Forest at 1 day and is
slightly higher at 3 and 5 days; that comes with more false alarms. These
cutoff-based comparisons are exploratory and are not official bloom warnings.

### Data quality choices

- Chlorophyll sensor readings are proxies, not laboratory chlorophyll-a samples.
- Missing calendar dates remain missing. No chlorophyll or water-temperature
  values are imputed.
- The data audit found two missing raw weather values: rainfall on 2024-04-25
  and wind on 2023-03-17.
- NOAA missing values are handled carefully, with forward-fills limited to at
  most one calendar day and audit columns documenting the fills.
- GHCN-Daily values are converted from tenths during processing. The raw
  download is not edited.
- NOAA precipitation trace markers are retained in a separate audit column.
- Buoy readings later than the last accepted quality-controlled chlorophyll
  reading are excluded.

## Data sources

- **King County Lake Buoy:** [Lake Buoy View or Download Data](https://green2.kingcounty.gov/lake-buoy/Data.aspx).
  The annual exports cover Lake Washington from 2021–2026. A profile row is one
  depth measurement at a timestamp, not one complete daily reading. Source data
  may be provisional and subject to revision.
- **NOAA weather:** GHCN-Daily station `USW00024233`, Seattle-Tacoma Airport.
  The project uses TMAX, TMIN, PRCP, and AWND.
- **Planned satellite data:** Sentinel-2 imagery from public satellite data
  services.

## Project structure

- `data/buoy/` — annual King County profile exports
- `data/noaa/` — unchanged NOAA station download
- `data/buoy_daily.csv` — derived daily buoy table
- `data/clean_daily.csv` — buoy and weather data joined by date
- `data/model_table.csv` — predictors and exact next-calendar-day chlorophyll
  targets
- `notebooks/` — cleaning, regression, and classification notebooks
- `app/app.py` — Streamlit historical evaluation dashboard
- `scripts/` — cleaning, feature, target, benchmark, transfer, and threshold
  comparison scripts
- `data/processed/extension/` — derived multi-lake tables and audits
- `results/` — generated charts, plots, and analysis reports

## Workflow status

1. Lake-specific cleaning, feature preparation, exact-date targets, and split
   audits are complete for the extension.
2. Local persistence, seasonal-average, and Random Forest benchmarks are
   complete for Washington, Sammamish, and Mendota.
3. Washington-to-Sammamish zero-shot and pooled transfer experiments are
   complete. Washington-to-Mendota numeric transfer remains excluded because
   µg/L and RFU are not directly comparable.
4. Fixed-cutoff and training-Q85 threshold comparisons are available with
   per-lake plots and limitations.
5. The Streamlit application replays saved historical forecasts only; it does
   not generate current or live predictions.

The data and model results remain a research prototype. There is one
chronological holdout, no independent Sammamish lab validation, and no
approved warning threshold. The final temporary-data cleanup gate and any
dashboard deployment or publication still require review.

Satellite features, additional time-based validation, a training-only
selection process for the warning cutoff, and any live forecast remain future
work.

## Setup and running

Install the libraries from the project folder:

```powershell
py -m pip install -r requirements.txt
```

The multi-lake extension has already generated the CSV inputs used by the
dashboard. To reproduce its final evaluation tables after regenerating the
earlier cleaning and target outputs, run:

```powershell
py -m scripts.run_extension_benchmarks
py -m scripts.run_extension_transfer
py -m scripts.run_extension_threshold_comparison
```

The raw Sammamish and Mendota source files required to rerun cleaning are not
included in the repository; obtain them and place them in `data/tem` first.

Run the Streamlit application with:

```powershell
streamlit run app/app.py
```

## Technology

- Python and Jupyter notebooks
- pandas for data loading, filtering, joining, and aggregation
- NumPy and Matplotlib for numerical work and charts
- scikit-learn for baselines, Random Forest models, and evaluation
- XGBoost for comparison with tree-based ensemble methods
- Streamlit for the dashboard
