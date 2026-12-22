# Lake Washington Chlorophyll Forecast: Results and Analysis

**Captured:** December 22, 2026  
**Evaluation:** Held-out historical forecasts at 1-, 3-, and 5-day horizons

## Executive summary

The Random Forest produced lower chlorophyll RMSE than persistence at all
three forecast horizons. Its RMSE improvement over persistence was 2.54% at
1 day, 6.98% at 3 days, and 12.63% at 5 days. Forecast errors increased with
the forecast horizon for both models.

Warning-classification results were mixed. Persistence had the best 1-day F1
score; the models were nearly tied at 3 days; Random Forest had the best 5-day
F1 score. The largest Random Forest errors occurred on high-chlorophyll
readings that it substantially underestimated.

These are prototype results from one held-out time period. They do not
establish reliable public warnings or live forecasting performance.

## Data and evaluation setup

- `clean_daily.csv` contains 1,978 observed dates from February 8, 2021 through
  November 23, 2026. There are 36 gaps in observed dates; missing dates were
  not filled.
- The raw weather data has two missing values noted in the audit: rainfall on
  April 25, 2024, and wind on March 17, 2023.
- The extension uses exact calendar-date targets and past-only features.
  Feature-complete forecast origins with an eligible target numbered 1,728
  for 1 day, 1,696 for 3 days, and 1,684 for 5 days.
- The chronological test period starts at forecast origin September 28, 2025.
  Training labels were restricted to dates on or before that boundary.
  Pre-boundary training origins whose target labels crossed the boundary were
  purged for the longer horizons.
- Random Forest models were trained directly for each horizon, with 300 trees
  and `random_state=42`.
- Persistence predicts that chlorophyll will remain at the forecast-start
  reading. The seasonal-average model uses the training-period monthly
  average.

| Horizon | Training origins (rows) | Test origins (rows) | Test target dates | Purged rows |
|---|---|---|---|---:|
| 1 day | 2021-02-15 to 2025-09-27 (1,385) | 2025-09-28 to 2026-11-22 (343) | 2025-09-29 to 2026-11-23 | 0 |
| 3 days | 2021-02-15 to 2025-09-25 (1,359) | 2025-09-28 to 2026-11-20 (335) | 2025-10-01 to 2026-11-23 | 2 |
| 5 days | 2021-02-15 to 2025-09-23 (1,350) | 2025-09-28 to 2026-11-18 (330) | 2025-10-03 to 2026-11-23 | 4 |

## Features used

Each horizon-specific Random Forest used the following 13 features:

1. `chlorophyll`
2. `chlorophyll_lag1`
3. `chlorophyll_lag2`
4. `chlorophyll_lag3`
5. `chlorophyll_3d_avg`
6. `chlorophyll_7d_avg`
7. `water_temp`
8. `tmax_c`
9. `tmin_c`
10. `rain_mm`
11. `wind_m_s`
12. `day_of_year`
13. `month`

No target-date measurements were used as forecast features.

## Held-out model results

R-squared (R2) summarizes how well forecasts track observed variation. RMSE
summarizes typical numeric error in ug/L; lower is better. Precision, recall,
and F1 describe classification at the project cutoff described below.

| Horizon | Model | Test rows | R2 | RMSE (ug/L) | Precision | Recall | F1 |
|---|---|---:|---:|---:|---:|---:|---:|
| 1 day | Persistence | 343 | 0.876622 | 0.516538 | 0.8409 | 0.8409 | 0.8409 |
| 1 day | Seasonal average | 343 | 0.462660 | 1.077976 | 0.5065 | 0.8864 | 0.6446 |
| 1 day | Random Forest | 343 | 0.882804 | 0.503432 | 0.7222 | 0.8864 | 0.7959 |
| 3 days | Persistence | 335 | 0.645310 | 0.882664 | 0.7143 | 0.7143 | 0.7143 |
| 3 days | Seasonal average | 335 | 0.448632 | 1.100505 | 0.4933 | 0.8810 | 0.6325 |
| 3 days | Random Forest | 335 | 0.693119 | 0.821024 | 0.6102 | 0.8571 | 0.7129 |
| 5 days | Persistence | 330 | 0.483332 | 1.065560 | 0.6429 | 0.7105 | 0.6750 |
| 5 days | Seasonal average | 330 | 0.420599 | 1.128396 | 0.4459 | 0.8684 | 0.5893 |
| 5 days | Random Forest | 330 | 0.605571 | 0.931014 | 0.6154 | 0.8421 | 0.7111 |

The project's stated development targets are R2 >= 0.60 and F1 >= 0.70.
Random Forest met both targets at all horizons on this test period; the 5-day
R2 result was close to the 0.60 target.

## Warning confusion counts

The positive class is a held-out target value at or above 2.36 ug/L. Counts
below are shown as true positives (TP), false positives (FP), false negatives
(FN), and true negatives (TN).

| Horizon | Model | TP | FP | FN | TN |
|---|---|---:|---:|---:|---:|
| 1 day | Persistence | 37 | 7 | 7 | 292 |
| 1 day | Seasonal average | 39 | 38 | 5 | 261 |
| 1 day | Random Forest | 39 | 15 | 5 | 284 |
| 3 days | Persistence | 30 | 12 | 12 | 281 |
| 3 days | Seasonal average | 37 | 38 | 5 | 255 |
| 3 days | Random Forest | 36 | 23 | 6 | 270 |
| 5 days | Persistence | 27 | 15 | 11 | 277 |
| 5 days | Seasonal average | 33 | 41 | 5 | 251 |
| 5 days | Random Forest | 32 | 20 | 6 | 272 |

## Largest absolute errors

The dates below give forecast origin and target date. Values are in ug/L.

| Horizon | Model | Forecast origin | Target date | Actual | Predicted | Absolute error |
|---|---|---|---|---:|---:|---:|
| 1 day | Persistence | 2026-04-09 | 2026-04-10 | 10.768333 | 6.468333 | 4.300000 |
| 1 day | Seasonal average | 2026-04-10 | 2026-04-11 | 11.658333 | 4.699051 | 6.959282 |
| 1 day | Random Forest | 2026-04-09 | 2026-04-10 | 10.768333 | 6.513662 | 4.254671 |
| 3 days | Persistence | 2026-04-12 | 2026-04-15 | 5.066667 | 11.266667 | 6.200000 |
| 3 days | Seasonal average | 2026-04-08 | 2026-04-11 | 11.658333 | 4.629653 | 7.028680 |
| 3 days | Random Forest | 2026-04-09 | 2026-04-12 | 11.266667 | 5.631303 | 5.635363 |
| 5 days | Persistence | 2026-04-11 | 2026-04-16 | 3.613333 | 11.658333 | 8.045000 |
| 5 days | Seasonal average | 2026-04-06 | 2026-04-11 | 11.658333 | 4.595168 | 7.063166 |
| 5 days | Random Forest | 2026-04-07 | 2026-04-12 | 11.266667 | 4.362203 | 6.904463 |

These largest Random Forest errors show an important limitation: the model
underestimated the size of some high readings. In the dashboard scatter plot,
the horizontal axis is the observed value and the vertical axis is the
Random Forest forecast. Points below the diagonal mean the forecast was lower
than the observed value. Red points are colored by the observed value being at
or above the project cutoff; red points far to the right and below the
diagonal illustrate high readings that were underpredicted.

## Dashboard examples

The dashboard replays saved held-out predictions; it does not make a live
forecast. In each example, the observed value is the same target date for both
models.

| Horizon | Forecast origin | Target date | Random Forest | Persistence | Observed | RF error | Persistence error |
|---|---|---|---:|---:|---:|---:|---:|
| 1 day | 2026-11-22 | 2026-11-23 | 1.39 | 1.51 | 1.01 | 0.376 | 0.500 |
| 3 days | 2026-11-20 | 2026-11-23 | 1.28 | 1.18 | 1.01 | 0.274 | 0.167 |
| 5 days | 2026-11-18 | 2026-11-23 | 1.33 | 1.33 | 1.01 | 0.319 | 0.323 |

The 5-day forecast values both display as 1.33 after rounding; their errors
show that the underlying predictions were slightly different.

The main dashboard view foregrounds the Random Forest forecast, observed
value, error, and Random Forest-only scatter plot. The **Compare with a simple
baseline** expander contains the persistence forecast, paired held-out model
scores, and warning confusion counts.

## Cutoff provenance and limitations

The warning evaluation uses a fixed project cutoff of **2.36 ug/L**, applied
to both actual and predicted values across all horizons. It is not an official
bloom, health, or safety-warning threshold.

The extension evaluation code sets this as a fixed constant; it does not
derive or re-estimate the cutoff from the training data. Therefore, this
evaluation does **not** establish that 2.36 ug/L came from training data only.
If a training-only-derived cutoff is required, its selection method and
training-only provenance must be established and the warning metrics
recomputed.

Other limitations:

- Chlorophyll measurements are buoy-sensor proxies, not laboratory
  chlorophyll-a samples.
- The results come from one chronological held-out period, not repeated
  seasonal validation.
- High readings can be substantially underestimated even when the forecast
  remains above the project cutoff.
- The dashboard is a historical replay, not a current forecast or public
  warning system.

## Source artifacts

- [Data audit](phase_2_extension_data_audit.txt)
- [Target construction audit](phase_2_extension_targets_audit.txt)
- [Model and split results](phase_2_extension_model_results.txt)
- [Full metrics and error report](phase_2_extension_metrics.txt)
- [Saved held-out predictions](phase_2_extension_test_predictions.csv)
- [Dashboard implementation](../app/app.py)
