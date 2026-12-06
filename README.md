# Lake Washington Algae Forecast

## Project summary

This project explores whether public Lake Washington buoy measurements and local
weather can help predict the buoy's chlorophyll reading one day ahead. The
GenHacks V1 goal is an honest, testable forecast with simple baselines, a
Random Forest comparison, and a small dashboard. A bloom-risk label may be added
using a clearly documented project threshold.

This is an early research prototype, not an official bloom warning system. V1
uses buoy and weather data only; satellite imagery and longer-range forecasts
belong to later work. The buoy's chlorophyll sensor reading is a proxy and
should not be described as a laboratory chlorophyll-a sample.

## Current progress

- The project folders, starter notebooks, Streamlit placeholder, and dependency
  list are in place.
- Six untouched annual King County Lake Washington profile exports for
  2021–2026 are stored in `data/buoy/`.
- `notebooks/01_clean_data.ipynb` loads the tab-separated exports, skips the
  export warning line, reviews sensor quality flags, selects chlorophyll
  and dissolved-oxygen readings flagged `Good` within 0.8–1.2 m, and keeps the
  selected reading closest to 1.0 m for each profile.
- Selected profiles are averaged by date into `data/buoy_daily.csv`. The
  resulting buoy table has 1,978 unique dates, from 2021-02-08 through
  2026-11-23. Selected depths range from 0.814 to 1.135 m. Missing dates are
  preserved rather than filled.
- The NOAA download is stored unchanged at `data/noaa/USW00024233.csv`. It is
  for station USW00024233, Seattle-Tacoma Airport, and contains a daily row
  with columns including TMAX, TMIN, PRCP, and AWND. The download spans
  1948-01-01 through 2026-12-02. All 1,978 buoy dates have a matching NOAA
  station-day. GHCN-Daily values are converted from tenths during processing;
  the raw download is not edited.
- `data/clean_daily.csv` now contains one row per observed buoy date, with
  daily chlorophyll, water temperature, dissolved oxygen, and joined weather.
  It has no duplicate dates or missing chlorophyll. There are 137 missing
  calendar dates within its coverage; the largest intervals between
  observations are 37, 13, 12, and 11 days. These gaps remain gaps.
- Weather missingness is handled conservatively: at most one calendar day is
  forward-filled from the preceding day, with audit columns recording each
  fill. Five of six missing precipitation values, one of two wind values, and
  the one missing minimum-temperature value were filled. Precipitation on
  2024-04-25 and wind on 2023-03-17 remain missing. The 210 NOAA trace-rain
  markers on observed buoy dates are retained in a separate audit column; the
  numeric trace amount remains the source's 0 mm rather than being mistaken
  for a missing value.
- `data/model_table.csv` has 1,939 complete rows with an observed
  next-calendar-day chlorophyll target. The target is matched by exact date,
  not by shifting to the next recorded row: 37 rows have no observation on the
  next calendar day, and two additional rows are excluded because weather
  predictors remain missing. No chlorophyll or water-temperature values are
  imputed.
- `results/chlorophyll_timeseries.png` and
  `results/chlorophyll_histogram.png` have been generated and visually
  inspected. The time series retains visible gaps; the histogram shows the
  observed daily-value distribution.

**Still to do:** no forecasting model, classifier, measured metrics, or
functioning dashboard has been completed. Do not treat proposal targets as
measured results.

### Checkpoint 1 validation

The cleaning notebook was run end-to-end locally. It checks unique and ordered
dates, missing chlorophyll, NOAA date coverage, complete model predictors,
exact next-day target alignment, and three hand-checked target rows. The
derived CSVs and charts are present in the workspace. Changes have not been
committed or pushed to GitHub.

## Data sources and choices

- **Buoy:** [King County Lake Buoy View or Download Data](https://green2.kingcounty.gov/lake-buoy/Data.aspx),
  Lake Washington, annual profile exports covering 2021–2026. A profile row is
  one depth measurement at a timestamp, not one day. The source notes that data
  may be provisional and subject to revision.
- **Weather:** NOAA GHCN-Daily station **USW00024233**, Seattle-Tacoma Airport.
  Each row represents one station-day. The raw station file includes more
  columns than V1 needs; use TMAX, TMIN, PRCP, and AWND only. GHCN-Daily values
  are stored in tenths of their reported units and must be converted during
  processing, not by editing the raw file. PRCP trace markers are preserved
  separately from the numeric rainfall amount.

The buoy download reaches 2026-12-06, but the latest date retained after the
chlorophyll quality filter is 2026-11-23. Some later readings are flagged poor
and excluded. The largest interval between recorded summer dates is 11 days in
2023. These gaps and quality choices should remain visible in analysis and
reporting.

## Planned workflow

1. **Done:** join daily buoy and NOAA weather data, document missing values,
   and save `clean_daily.csv`.
2. **Done:** match the next calendar day's chlorophyll and save
   `model_table.csv`.
3. Use a chronological train/test split. Compare persistence and
   seasonal-average baselines with a Random Forest, reporting measured test
   R² and RMSE.
4. Define a bloom threshold using training data only, then report test
   precision, recall, F1, and the confusion matrix.
5. Build and test a Streamlit dashboard after the data and model pipeline work.

## Project structure

- `data/buoy/` — untouched annual King County profile exports
- `data/noaa/` — untouched NOAA station download
- `data/buoy_daily.csv` — derived daily buoy-only table
- `data/clean_daily.csv` — joined daily buoy and weather table
- `data/model_table.csv` — rows with complete predictors and an exact
  next-calendar-day target
- `notebooks/` — data cleaning, regression, and classification notebooks
- `app/app.py` — Streamlit dashboard starter
- `results/` — generated charts and, later, measured metrics

## Setup and running

Install the libraries from the project folder:

```powershell
py -m pip install -r requirements.txt
```

Open the notebooks in VS Code and select a Python kernel. Run
`notebooks/01_clean_data.ipynb` to reproduce the cleaning pipeline and regenerate
the daily tables and charts. The regression and classifier notebooks are
starters; they can now use `data/model_table.csv`.

When the dashboard is implemented, run it from the project folder with:

```powershell
streamlit run app/app.py
```

## Technology

- Python and Jupyter notebooks for step-by-step analysis
- pandas for loading, checking, filtering, and aggregating data
- NumPy and Matplotlib for later numerical work and charts
- scikit-learn for baselines, Random Forest models, and evaluation
- Streamlit for the planned dashboard

## Results

No forecast or classification metrics have been measured yet. Report only
results produced by the completed analysis on held-out dates, alongside the
baselines and limitations.
