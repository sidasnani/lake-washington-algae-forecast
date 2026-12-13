# Forecasting Algal Blooms in Lake Washington with Satellite Imagery and Machine Learning

## Problem

Harmful algal blooms can close beaches, threaten drinking water, and kill fish,
but warnings for Lake Washington often come only after a bloom has been
observed. By that point, people may already have entered the water. Cyanobacteria
can produce toxins that sicken people and dogs, and decomposing blooms can deplete
oxygen in the lake.

## Goal

Build a practical project that forecasts Lake Washington's algae levels before a
bloom occurs. The intended result is a few days of warning for swimmers, dog
owners, lake managers, and other people who use the lake.

This project is not an official bloom-warning system. It is a research and
demonstration project with a fully documented data pipeline and transparent
evaluation.

## Approach

The project will predict chlorophyll-a, a standard measure of algae, one, three,
and five days ahead, and classify whether a bloom is likely. The planned model
will combine:

- Sentinel-2 satellite imagery
- Near-continuous readings from King County monitoring buoys
- NOAA weather observations

The analysis will compute satellite indices such as NDCI and the Floating Algae
Index, match satellite observations to buoy readings by date and location, and
compare Random Forest and XGBoost models with simpler baselines.

The current implementation uses King County buoy measurements and NOAA weather
data. Data cleaning and exact date alignment are complete, and satellite imagery
and the longer-range forecast targets are planned additions.

## Evaluation

Models will be tested on held-out years to check how well they generalize to
conditions they did not see during training. The initial study period is
2021–2026, with chronological train/test splits used instead of randomly mixing
dates.

Measured results will be reported for:

- Chlorophyll-a regression R² and RMSE
- Bloom classification precision, recall, F1 score, and confusion matrix
- Persistence and seasonal-average baselines

The target goals for the project are an R² of at least 0.60 for chlorophyll-a
and an F1 score of at least 0.70 for bloom classification. These are development
targets, not measured results. No forecast or classification metrics have been
reported until the completed analysis is evaluated on held-out data.

## Why it matters

The project combines public satellite, buoy, and weather data rather than
depending on expensive monitoring equipment. If the approach proves useful, the
same general workflow could be adapted to other lakes. It could also help make
the relationship between weather, lake conditions, and satellite observations
clearer and easier to study.

## Current progress

- Annual King County Lake Washington profile exports for 2021–2026 are stored
  in `data/buoy/`.
- `notebooks/01_clean_data.ipynb` loads the tab-separated exports, skips the
  export warning line, checks sensor quality flags, selects chlorophyll and
  dissolved-oxygen readings flagged `Good` within 0.8–1.2 m, and keeps the
  selected reading closest to 1.0 m for each profile.
- Selected profiles are averaged by date into `data/buoy_daily.csv`. The
  resulting table contains 1,978 unique dates, from 2021-02-08 through
  2026-11-23. Missing dates are preserved rather than filled.
- The NOAA GHCN-Daily download is stored unchanged at
  `data/noaa/USW00024233.csv`. The file covers station USW00024233,
  Seattle-Tacoma Airport.
- `data/clean_daily.csv` contains one row per observed buoy date, with daily
  chlorophyll, water temperature, dissolved oxygen, and joined weather values.
- `data/model_table.csv` contains complete rows with an exact next-calendar-day
  chlorophyll target. It is not aligned to the next observed buoy row.
- The chlorophyll time-series and histogram charts are stored in `results/`.

### Data quality choices

- Chlorophyll sensor readings are proxies, not laboratory chlorophyll-a samples.
- Missing calendar dates remain missing. No chlorophyll or water-temperature
  values are imputed.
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

## Planned workflow

1. Join and document the daily buoy and NOAA weather data.
2. Match predictors to exact next-calendar-day chlorophyll targets.
3. Add and document Sentinel-2 features.
4. Compare persistence and seasonal-average baselines with Random Forest and
   XGBoost using chronological train/test splits.
5. Define a bloom threshold using training data only, then report precision,
   recall, F1 score, and the confusion matrix.
6. Add a dashboard that clearly distinguishes model estimates from observed
   measurements and measured system performance.

## Setup and running

Install the libraries from the project folder:

```powershell
py -m pip install -r requirements.txt
```

Open the notebooks in VS Code and select a Python kernel. Run
`notebooks/01_clean_data.ipynb` to reproduce the cleaning pipeline and regenerate
the daily tables and charts.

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
