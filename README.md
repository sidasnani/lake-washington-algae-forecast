# Lake Washington Chlorophyll Forecast

## Problem

Harmful algal blooms can affect recreation, drinking water, and lake life. A
forecast could help lake users and managers prepare, but it must be evaluated
carefully before it can support warnings.

## Goal

Build a research prototype that forecasts Lake Washington chlorophyll levels
one, three, and five days ahead, and evaluates whether those forecasts add value
over simple baselines.

This project is not an official bloom-warning system. It is a research and
demonstration project with a fully documented data pipeline and transparent
evaluation.

## Approach

The prototype predicts chlorophyll, a sensor-based indicator of algae, one,
three, and five days ahead. It uses:

- Near-continuous readings from King County monitoring buoys
- NOAA weather observations

The current implementation uses King County buoy measurements, NOAA weather,
past chlorophyll, and calendar features. Satellite imagery, satellite indices,
and XGBoost are not part of the current models.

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
  predictions used by the historical dashboard replay.
- `app/app.py` foregrounds the selected Random Forest forecast, observed value,
  and error. Persistence forecasts and paired held-out model scores are in the
  “Compare with a simple baseline” expander. Its graph compares Random Forest
  forecasts with observed values across the held-out dates; points near the
  diagonal are closer to the measured values. The dashboard does not train a
  live forecasting model.
- `results/phase_2_extension_summary_analysis.md` records the full results,
  dashboard examples, and limitations.
- The chlorophyll time-series and histogram charts are stored in `results/`.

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
- `app/app.py` — Streamlit application
- `results/` — generated charts and measured results

## Workflow status

1. Daily buoy and NOAA weather data are joined and documented.
2. Exact 1-, 3-, and 5-calendar-day targets are prepared and audited.
3. Persistence, monthly seasonal-average, and Random Forest models are compared
   on chronological held-out data.
4. Cutoff-based warning metrics and forecast errors are reported.
5. The Streamlit dashboard replays saved held-out forecasts and distinguishes
   predictions from observed target values. Its main view focuses on Random
   Forest; the persistence comparison is optional.

Satellite features, additional time-based validation, a training-only
selection process for the warning cutoff, and any live forecast remain future
work.

## Setup and running

Install the libraries from the project folder:

```powershell
py -m pip install -r requirements.txt
```

Open the notebooks in VS Code and select a Python kernel. Run
`notebooks/01_clean_data.ipynb` to reproduce the cleaning pipeline and regenerate
the daily tables and charts. Then run all cells in
`notebooks/02_baselines_and_model.ipynb` to regenerate the multi-horizon data,
held-out predictions, metrics, and charts required by the dashboard.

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
