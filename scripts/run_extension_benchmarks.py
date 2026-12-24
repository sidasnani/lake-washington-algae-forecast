from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

from scripts.build_extension_targets import (
    HORIZONS,
    MENDOTA_FEATURES,
    MENDOTA_SPLIT,
    SHARED_FEATURES,
    WASHINGTON_SAMMAMISH_SPLIT,
    split_horizon,
)


PROJECT_DIR = Path(__file__).resolve().parents[1]
EXTENSION_DIR = PROJECT_DIR / "data" / "processed" / "extension"
MODEL_CONFIG = {"n_estimators": 300, "random_state": 42}
FIXED_CUTOFF_UG_L = 2.36
TRAINING_PERCENTILE = 0.85

LAKE_CONFIG = {
    "washington": {
        "lake": "Washington",
        "sensor": "buoy",
        "value_column": "chlorophyll",
        "unit": "ug/L",
        "features": SHARED_FEATURES,
        "split_date": WASHINGTON_SAMMAMISH_SPLIT,
    },
    "sammamish": {
        "lake": "Sammamish",
        "sensor": "profile buoy",
        "value_column": "chlorophyll",
        "unit": "ug/L",
        "features": SHARED_FEATURES,
        "split_date": WASHINGTON_SAMMAMISH_SPLIT,
    },
    "mendota": {
        "lake": "Mendota",
        "sensor": "YSI",
        "value_column": "chlorophyll_rfu",
        "unit": "RFU",
        "features": MENDOTA_FEATURES,
        "split_date": MENDOTA_SPLIT,
    },
}


def classification_metrics(
    actual: pd.Series, predicted: pd.Series, threshold: float
) -> dict[str, float | int]:
    actual_positive = actual.ge(threshold)
    predicted_positive = predicted.ge(threshold)
    true_positive = int((actual_positive & predicted_positive).sum())
    false_positive = int((~actual_positive & predicted_positive).sum())
    true_negative = int((~actual_positive & ~predicted_positive).sum())
    false_negative = int((actual_positive & ~predicted_positive).sum())

    precision_denominator = true_positive + false_positive
    recall_denominator = true_positive + false_negative
    precision = (
        true_positive / precision_denominator
        if precision_denominator
        else float("nan")
    )
    recall = (
        true_positive / recall_denominator
        if recall_denominator
        else float("nan")
    )
    f1_denominator = 2 * true_positive + false_positive + false_negative
    f1 = (
        2 * true_positive / f1_denominator
        if f1_denominator
        else float("nan")
    )
    return {
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "true_negative": true_negative,
        "false_positive": false_positive,
        "false_negative": false_negative,
        "true_positive": true_positive,
        "false_alarms_per_100_test_days": (
            false_positive / len(actual) * 100 if len(actual) else float("nan")
        ),
        "missed_above_cutoff_days": false_negative,
    }


def threshold_from_training(
    lake_key: str, training_targets: pd.Series
) -> tuple[float, str]:
    if lake_key in ("washington", "sammamish"):
        return FIXED_CUTOFF_UG_L, "fixed_project_cutoff"
    clean_training_targets = training_targets.dropna()
    if clean_training_targets.empty:
        raise ValueError("Cannot select a Mendota threshold without training labels")
    return (
        float(clean_training_targets.quantile(TRAINING_PERCENTILE)),
        "training_target_85th_percentile",
    )


def score_regression(actual: pd.Series, predicted: np.ndarray) -> dict[str, float]:
    if len(actual) < 2:
        raise ValueError("At least two test targets are required for regression metrics")
    return {
        "rmse": float(np.sqrt(mean_squared_error(actual, predicted))),
        "mae": float(mean_absolute_error(actual, predicted)),
        "r2": float(r2_score(actual, predicted)),
    }


def seasonal_baseline_test_rows(
    train: pd.DataFrame, test: pd.DataFrame, target_column: str
) -> tuple[pd.DataFrame, pd.Series, int]:
    monthly_means = train.groupby(train["date"].dt.month)[target_column].mean()
    predictions = test["date"].dt.month.map(monthly_means)
    missing_month = predictions.isna()
    common_test = test.loc[~missing_month].copy()
    if common_test.empty:
        raise ValueError("No test origins have a training monthly mean")
    common_predictions = common_test["date"].dt.month.map(monthly_means)
    if common_predictions.isna().any():
        raise AssertionError("A retained test month has no training average")
    return common_test, common_predictions, int(missing_month.sum())


def run_lake_benchmarks(
    lake_key: str, model_ready: pd.DataFrame
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    config = LAKE_CONFIG[lake_key]
    feature_columns = config["features"]
    value_column = config["value_column"]
    split_date = config["split_date"]
    metrics_rows: list[dict[str, object]] = []
    prediction_frames: list[pd.DataFrame] = []
    miss_frames: list[pd.DataFrame] = []

    for horizon in HORIZONS:
        target_column = f"target_{horizon}d"
        target_date_column = f"target_date_{horizon}d"
        train, test, _ = split_horizon(model_ready, horizon, split_date)
        if train.empty or test.empty:
            raise ValueError(
                f"{config['lake']} {horizon}-day split has an empty train or test set"
            )
        test_rows_before_month_coverage = len(test)
        if train[target_column].isna().any() or test[target_column].isna().any():
            raise AssertionError("Benchmark split contains a missing target")
        if train[feature_columns].isna().any().any() or test[
            feature_columns
        ].isna().any().any():
            raise AssertionError("Benchmark split contains missing features")

        test, seasonal_prediction, missing_month_rows = (
            seasonal_baseline_test_rows(train, test, target_column)
        )

        random_forest = RandomForestRegressor(**MODEL_CONFIG)
        random_forest.fit(train[feature_columns], train[target_column])
        rf_prediction = random_forest.predict(test[feature_columns])
        actual = test[target_column].reset_index(drop=True)
        forecasts = {
            "persistence": test[value_column].reset_index(drop=True),
            "seasonal_average": seasonal_prediction.reset_index(drop=True),
            "random_forest": pd.Series(rf_prediction),
        }
        threshold, threshold_source = threshold_from_training(
            lake_key, train[target_column]
        )
        test_dates = test["date"].reset_index(drop=True)
        target_dates = test[target_date_column].reset_index(drop=True)
        base_predictions = pd.DataFrame(
            {
                "lake": config["lake"],
                "sensor": config["sensor"],
                "horizon_days": horizon,
                "origin_date": test_dates,
                "target_date": target_dates,
                "actual": actual,
                "unit": config["unit"],
                "threshold": threshold,
                "threshold_source": threshold_source,
            }
        )

        for model_name, prediction in forecasts.items():
            if prediction.isna().any():
                raise AssertionError(
                    f"{config['lake']} {model_name} produced a missing forecast"
                )
            regression = score_regression(actual, prediction.to_numpy())
            classification = classification_metrics(actual, prediction, threshold)
            metrics_rows.append(
                {
                    "lake": config["lake"],
                    "sensor": config["sensor"],
                    "horizon_days": horizon,
                    "model": model_name,
                    "unit": config["unit"],
                    "split_date": split_date.date().isoformat(),
                    "train_rows": len(train),
                    "test_rows": len(test),
                    "test_rows_before_seasonal_month_coverage": (
                        test_rows_before_month_coverage
                    ),
                    "test_rows_excluded_missing_training_month": (
                        missing_month_rows
                    ),
                    "train_origin_start": train["date"].min().date().isoformat(),
                    "train_origin_end": train["date"].max().date().isoformat(),
                    "test_origin_start": test["date"].min().date().isoformat(),
                    "test_origin_end": test["date"].max().date().isoformat(),
                    "threshold": threshold,
                    "threshold_source": threshold_source,
                    "positive_class": f"actual/forecast >= {threshold:.6g} {config['unit']}",
                    **regression,
                    **classification,
                    "features": ";".join(feature_columns),
                    "rf_n_estimators": (
                        MODEL_CONFIG["n_estimators"]
                        if model_name == "random_forest"
                        else pd.NA
                    ),
                    "rf_random_state": (
                        MODEL_CONFIG["random_state"]
                        if model_name == "random_forest"
                        else pd.NA
                    ),
                }
            )
            prediction_frames.append(
                base_predictions.assign(
                    model=model_name,
                    forecast=prediction.to_numpy(),
                )
            )
            errors = (actual - prediction).abs()
            largest = (
                base_predictions.assign(
                    model=model_name,
                    forecast=prediction.to_numpy(),
                    absolute_error=errors.to_numpy(),
                )
                .nlargest(10, "absolute_error")
            )
            miss_frames.append(largest)

    return (
        pd.DataFrame(metrics_rows),
        pd.concat(prediction_frames, ignore_index=True),
        pd.concat(miss_frames, ignore_index=True),
    )


def main() -> None:
    metrics_frames: list[pd.DataFrame] = []
    prediction_frames: list[pd.DataFrame] = []
    miss_frames: list[pd.DataFrame] = []
    for lake_key, config in LAKE_CONFIG.items():
        table_path = (
            EXTENSION_DIR
            / f"model_ready_{lake_key}_multi_horizon.csv"
        )
        if not table_path.exists():
            raise FileNotFoundError(f"Model-ready table not found: {table_path}")
        model_ready = pd.read_csv(
            table_path,
            parse_dates=[
                "date",
                "target_date_1d",
                "target_date_3d",
                "target_date_5d",
            ],
        )
        metrics, predictions, misses = run_lake_benchmarks(
            lake_key, model_ready
        )
        metrics_frames.append(metrics)
        prediction_frames.append(predictions)
        miss_frames.append(misses)
        test_rows_by_horizon = (
            metrics.loc[metrics["model"].eq("random_forest")]
            .set_index("horizon_days")["test_rows"]
            .to_dict()
        )
        print(
            f"{config['lake']}: test rows by horizon {test_rows_by_horizon}"
        )

    pd.concat(metrics_frames, ignore_index=True).to_csv(
        EXTENSION_DIR / "phase4_local_benchmark_metrics.csv", index=False
    )
    pd.concat(prediction_frames, ignore_index=True).to_csv(
        EXTENSION_DIR / "phase4_heldout_predictions.csv",
        index=False,
        date_format="%Y-%m-%d",
    )
    pd.concat(miss_frames, ignore_index=True).to_csv(
        EXTENSION_DIR / "phase4_largest_misses.csv",
        index=False,
        date_format="%Y-%m-%d",
    )
    print("Phase 4 local benchmark outputs saved to:", EXTENSION_DIR)


if __name__ == "__main__":
    main()
