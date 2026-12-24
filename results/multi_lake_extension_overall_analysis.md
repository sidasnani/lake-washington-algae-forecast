# Lake Washington Multi-Lake Extension: Overall Results

## Executive conclusion

The extension completed its first offline evaluation for Washington,
Sammamish, and Mendota. The data-cleaning, exact-date target, chronological
split, local benchmark, transfer, and threshold-comparison outputs are in
place. Results are mixed:

- Random Forest improved Washington's numeric forecasts at all three horizons.
- Persistence was the strongest numeric baseline for Sammamish at all horizons
  and for Mendota at one day.
- A Washington-only model did not beat Sammamish persistence on numeric error.
- Pooled Washington-plus-pre-split-Sammamish training improved on the
  Sammamish-local Random Forest at all horizons, but did not beat persistence
  at five days.

These are research results from one chronological holdout, not evidence that a
model is ready for live forecasting or public warnings.

## Data and evaluation

### Data preparation

- The six Sammamish profile exports contain 236,049 rows in total, covering
  2021–2026. Cleaning selected accepted near-surface readings closest to 1 m
  from 9,670 profiles and aggregated them into 2,101 daily rows. There are 56
  missing calendar days within the observed span.
- The Mendota source contains 3,996 unique dates and separate Turner and YSI
  sensor readings. Turner and YSI were not stitched together. Per the supplied
  flag rules, the YSI series retained 1,256 unflagged measurements and excluded
  241 flagged measurements. RFU values were retained as RFU; no conversion to
  µg/L was attempted.
- Model-ready origins with complete features numbered 1,756 for Washington,
  1,934 for Sammamish, and 623 for Mendota. Missing daily observations and
  strict past-history requirements reduce the number of usable Mendota
  origins substantially.
- Washington and Sammamish use the same NOAA Sea-Tac weather fields so that
  their transfer feature schemas match. Sea-Tac is a proxy for both lakes;
  it is not a lake-specific weather station. Unverified Mendota weather fields
  were excluded.
- The proposed separate Sammamish lab-sample file was not found in the project
  audit, so no lab validation was performed.

### Targets and holdout

Targets are observations exactly 1, 3, or 5 calendar days after each forecast
origin. Chlorophyll was not filled across missing days, and training rows whose
target date crossed the test boundary were purged.

| Lake | Split date | Scored test rows (1 / 3 / 5 days) |
|---|---|---:|
| Washington | 2025-09-28 | 343 / 335 / 330 |
| Sammamish | 2025-09-28 | 422 / 421 / 420 |
| Mendota | 2024-01-01 | 325 / 313 / 301 |

Mendota's original eligible test counts were 337 / 325 / 313. Twelve March
origins per horizon were excluded from all models because there was no March
training average for the seasonal baseline. This preserves a common test set
for the compared models.

## Local forecast results

RMSE is numeric forecast error; lower is better. The unit is shown by lake.
Values across lakes should not be compared directly because Washington and
Sammamish are in µg/L while Mendota is in RFU.

| Lake | Horizon | Persistence RMSE | Random Forest RMSE | Seasonal average RMSE | Best numeric result |
|---|---:|---:|---:|---:|---|
| Washington (µg/L) | 1 day | 0.517 | **0.505** | 1.078 | Random Forest |
|  | 3 days | 0.883 | **0.819** | 1.100 | Random Forest |
|  | 5 days | 1.066 | **0.932** | 1.128 | Random Forest |
| Sammamish (µg/L) | 1 day | **0.485** | 0.495 | 1.101 | Persistence |
|  | 3 days | **0.735** | 0.757 | 1.072 | Persistence |
|  | 5 days | **0.855** | 1.053 | 1.076 | Persistence |
| Mendota (RFU) | 1 day | **0.667** | 0.989 | 1.445 | Persistence |
|  | 3 days | 1.200 | **1.140** | 1.511 | Random Forest |
|  | 5 days | 1.399 | **1.201** | 1.553 | Random Forest |

The seasonal-average baseline was weakest in every lake/horizon comparison.
Recent chlorophyll readings often provide a strong short-term reference, which
helps explain why persistence is competitive. Random Forest adds value for
Washington, and at the longer Mendota horizons, but not uniformly for
Sammamish.

The most important error pattern is that the models can miss the magnitude of
abrupt peaks:

- Washington's 3-day Random Forest forecast was about 5.67 µg/L when the
  observed target was 11.27 µg/L.
- Mendota's largest Random Forest errors were around a 9.463 RFU reading in
  May 2025; forecasts were about 3.3–4.0 RFU.
- Some Sammamish 5-day forecasts overshot observed values substantially.

This means a model can have a reasonable average error while still being
unreliable around sudden high readings.

## Transfer between Washington and Sammamish

Transfer models and the Sammamish persistence baseline were evaluated on the
same held-out Sammamish dates.

| Horizon | Sammamish persistence | Washington-only RF | Pooled RF | Sammamish-local RF |
|---|---:|---:|---:|---:|
| 1 day | 0.485 | 0.549 | **0.478** | 0.495 |
| 3 days | 0.735 | 0.738 | **0.703** | 0.757 |
| 5 days | **0.855** | 0.895 | 0.873 | 1.053 |

RMSE values are in µg/L. The Washington-only model did not beat persistence at
any horizon. The pooled model beat the Sammamish-local Random Forest at all
three horizons and beat persistence at 1 and 3 days, but not at 5 days. The
pooled model used a `lake_is_sammamish` feature and included pre-split
Sammamish training data, so it is an adaptation experiment, not zero-shot
transfer.

Alarm classification also depends on the threshold. At the fixed 2.36 µg/L
cutoff, the Washington-only model's F1 was 0.927 / 0.904 / 0.872 at 1 / 3 / 5
days, compared with persistence at 0.948 / 0.897 / 0.876. The pooled model's
F1 was 0.944 / 0.910 / 0.867. Transfer therefore showed a modest 3-day
classification advantage, not a consistent advantage across horizons.

For lake-specific Sammamish Q85 classification, the threshold is calibrated
from pre-split Sammamish training targets even for the Washington-only model.
The Random Forest remains trained only on Washington; the alarm cutoff is
target-lake calibrated. This distinction matters when describing the
experiment as “zero-shot.”

## Threshold comparison

The lake-specific cutoff is the 85th percentile of training target values,
calculated separately by lake and horizon. Washington and Sammamish also retain
the historical project cutoff of 2.36 µg/L. It is not an official bloom,
health, or safety-warning threshold. Mendota uses a separate RFU threshold.

| Lake | Training Q85 thresholds (1 / 3 / 5 days) | Test values above Q85 |
|---|---|---|
| Washington | 3.578 / 3.602 / 3.603 µg/L | 6.1% / 6.3% / 6.4% |
| Sammamish | 3.832 / 3.842 / 3.848 µg/L | 14.9% / 15.0% / 15.0% |
| Mendota | 1.974 / 1.812 / 1.627 RFU | 20.9% / 21.4% / 21.3% |

The training rates above Q85 are approximately 15% by construction. Held-out
rates are lower for Washington, similar for Sammamish, and higher for Mendota.
This indicates different training and holdout distributions for Washington
and Mendota; it does not establish the cause. At the fixed 2.36 µg/L cutoff,
test prevalence was 11.5–12.8% for Washington and about 23% for Sammamish.
Consequently, F1 scores across lakes or thresholds are not automatically
like-for-like.

At Q85, the local Random Forest had the highest F1 for Mendota at all horizons
and for Sammamish at 1 and 3 days; persistence was slightly higher for
Sammamish at 5 days. Washington persistence had the highest Q85 F1 at 1 and 3
days, while Random Forest led at 5 days. No model dominates every lake,
horizon, and cutoff.

The Q85 values are computed only from training labels and follow the proposal's
top-15% idea. However, Phase 4 holdout results had already been reviewed before
this threshold comparison. Treat the Q85 classification analysis as
exploratory, not as a fully preregistered evaluation.

## Limitations and interpretation

1. **One chronological holdout:** results do not include repeated years,
   seasonal cross-validation, or uncertainty intervals. Adjacent forecast
   origins and overlapping horizons are not independent evidence.
2. **Sparse and incomplete observations:** strict exact-date targets and
   past-history features preserve evaluation integrity but reduce usable rows,
   especially for Mendota.
3. **Different sensors, units, and features:** Mendota is a YSI RFU series
   without weather predictors; its error values are not directly comparable
   to the µg/L lake models. No Washington-to-Mendota numeric transfer was run.
4. **Weather proxy:** Sea-Tac weather may not represent lake-specific
   conditions; Mendota weather was excluded because its metadata was
   unverified.
5. **Thresholds are evaluation definitions:** Q85 describes a relative
   high-value fraction, not a physical or health-based threshold. The fixed
   cutoff and Q85 are not substitutes for an approved warning threshold.
6. **No laboratory validation or live test:** forecasts use buoy/sensor
   chlorophyll proxies and historical held-out data. The dashboard and
   real-time forecasting workflow were not changed in these phases.

## Overall assessment

The modeling workflow and fair comparison framework are in place, but model
quality is lake- and horizon-dependent. Persistence is a strong baseline;
direct Washington-to-Sammamish transfer did not provide a consistent
improvement. Pooled training is promising for Sammamish numeric forecasts,
but the result is limited to one holdout and does not beat persistence at
5 days. Sudden high peaks remain a major weakness. These results support
further validation and review, not deployment as a public warning system.

## Supporting outputs

- [Phase 3 split and target audit](../data/processed/extension/phase3_split_target_audit.csv)
- [Phase 4 local metrics](../data/processed/extension/phase4_local_benchmark_metrics.csv)
- [Phase 5 transfer metrics](../data/processed/extension/phase5_transfer_metrics.csv)
- [Phase 5 experiment comparison](../data/processed/extension/phase5_experiment_metrics.csv)
- [Phase 6 threshold audit](../data/processed/extension/phase6_threshold_audit.csv)
- [Phase 6 threshold/model comparison](../data/processed/extension/phase6_threshold_comparison.csv)

### Per-lake plots

![Washington held-out forecasts and thresholds](phase6_threshold_comparison_washington.png)

![Sammamish held-out forecasts and thresholds](phase6_threshold_comparison_sammamish.png)

![Mendota held-out forecasts and thresholds](phase6_threshold_comparison_mendota.png)
