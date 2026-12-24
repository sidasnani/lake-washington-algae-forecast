from __future__ import annotations

import pandas as pd
from sklearn.ensemble import RandomForestRegressor

from scripts.build_extension_targets import (
    HORIZONS,
    SHARED_FEATURES,
    WASHINGTON_SAMMAMISH_SPLIT,
    split_horizon,
)
from scripts.run_extension_benchmarks import (
    EXTENSION_DIR,
    FIXED_CUTOFF_UG_L,
    MODEL_CONFIG,
    classification_metrics,
    score_regression,
)


LAKE_ID_FEATURE = "lake_is_sammamish"
SAMMAMISH_VALUE_COLUMN = "chlorophyll"
SAMMAMISH_UNIT = "ug/L"


def prepare_transfer_splits(
    washington: pd.DataFrame,
    sammamish: pd.DataFrame,
    horizon: int,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    target_column = f"target_{horizon}d"
    target_date_column = f"target_date_{horizon}d"
    washington_train, _, _ = split_horizon(
        washington, horizon, WASHINGTON_SAMMAMISH_SPLIT
    )
    sammamish_train, sammamish_test, _ = split_horizon(
        sammamish, horizon, WASHINGTON_SAMMAMISH_SPLIT
    )
    if washington_train.empty or sammamish_train.empty or sammamish_test.empty:
        raise ValueError(f"Transfer split is empty for horizon {horizon}")
    for name, frame in (
        ("Washington training", washington_train),
        ("Sammamish training", sammamish_train),
        ("Sammamish test", sammamish_test),
    ):
        missing = set(SHARED_FEATURES + [target_column]) - set(frame.columns)
        if missing:
            raise ValueError(f"{name} is missing required columns: {sorted(missing)}")
        if frame[SHARED_FEATURES + [target_column]].isna().any().any():
            raise ValueError(f"{name} contains missing model inputs or targets")
    if sammamish_train[target_date_column].ge(WASHINGTON_SAMMAMISH_SPLIT).any():
        raise AssertionError("Sammamish training targets cross the holdout boundary")
    if sammamish_test["date"].lt(WASHINGTON_SAMMAMISH_SPLIT).any():
        raise AssertionError("Sammamish transfer test includes pre-split origins")
    return washington_train, sammamish_train, sammamish_test


def _score_forecast(
    actual: pd.Series, forecast: pd.Series, threshold: float
) -> dict[str, float | int]:
    if forecast.isna().any():
        raise AssertionError("A transfer forecast contains missing values")
    return {
        **score_regression(actual, forecast.to_numpy()),
        **classification_metrics(actual, forecast, threshold),
    }


def run_transfer_benchmarks(
    washington: pd.DataFrame, sammamish: pd.DataFrame
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    metric_rows: list[dict[str, object]] = []
    prediction_frames: list[pd.DataFrame] = []
    miss_frames: list[pd.DataFrame] = []

    for horizon in HORIZONS:
        target_column = f"target_{horizon}d"
        target_date_column = f"target_date_{horizon}d"
        washington_train, sammamish_train, sammamish_test = (
            prepare_transfer_splits(washington, sammamish, horizon)
        )
        actual = sammamish_test[target_column].reset_index(drop=True)
        threshold = FIXED_CUTOFF_UG_L
        test_dates = sammamish_test["date"].reset_index(drop=True)
        target_dates = sammamish_test[target_date_column].reset_index(drop=True)
        base_predictions = pd.DataFrame(
            {
                "lake": "Sammamish",
                "sensor": "profile buoy",
                "horizon_days": horizon,
                "origin_date": test_dates,
                "target_date": target_dates,
                "actual": actual,
                "unit": SAMMAMISH_UNIT,
                "threshold": threshold,
                "threshold_source": "fixed_project_cutoff",
            }
        )

        persistence = sammamish_test[SAMMAMISH_VALUE_COLUMN].reset_index(
            drop=True
        )
        washington_model = RandomForestRegressor(**MODEL_CONFIG)
        washington_model.fit(
            washington_train[SHARED_FEATURES],
            washington_train[target_column],
        )
        washington_prediction = pd.Series(
            washington_model.predict(sammamish_test[SHARED_FEATURES])
        )

        washington_tagged = washington_train[SHARED_FEATURES].assign(
            **{LAKE_ID_FEATURE: 0}
        )
        sammamish_tagged = sammamish_train[SHARED_FEATURES].assign(
            **{LAKE_ID_FEATURE: 1}
        )
        pooled_features = pd.concat(
            [washington_tagged, sammamish_tagged], ignore_index=True
        )
        pooled_target = pd.concat(
            [
                washington_train[target_column],
                sammamish_train[target_column],
            ],
            ignore_index=True,
        )
        pooled_test_features = sammamish_test[SHARED_FEATURES].assign(
            **{LAKE_ID_FEATURE: 1}
        )
        pooled_model = RandomForestRegressor(**MODEL_CONFIG)
        pooled_model.fit(pooled_features, pooled_target)
        pooled_prediction = pd.Series(
            pooled_model.predict(pooled_test_features)
        )

        for experiment, model_name, forecast, training_lakes, train_rows in (
            (
                "washington_to_sammamish",
                "persistence",
                persistence,
                "none (Sammamish origin value)",
                0,
            ),
            (
                "washington_to_sammamish",
                "random_forest_zero_shot",
                washington_prediction,
                "Washington",
                len(washington_train),
            ),
            (
                "washington_plus_sammamish",
                "persistence",
                persistence,
                "none (Sammamish origin value)",
                0,
            ),
            (
                "washington_plus_sammamish",
                "random_forest_pooled",
                pooled_prediction,
                "Washington;Sammamish",
                len(pooled_target),
            ),
        ):
            metrics = _score_forecast(actual, forecast, threshold)
            metric_rows.append(
                {
                    "experiment": experiment,
                    "training_lakes": training_lakes,
                    "test_lake": "Sammamish",
                    "horizon_days": horizon,
                    "model": model_name,
                    "unit": SAMMAMISH_UNIT,
                    "split_date": WASHINGTON_SAMMAMISH_SPLIT.date().isoformat(),
                    "washington_train_rows": len(washington_train),
                    "sammamish_train_rows": len(sammamish_train),
                    "model_train_rows": train_rows,
                    "test_rows": len(sammamish_test),
                    "test_origin_start": sammamish_test["date"]
                    .min()
                    .date()
                    .isoformat(),
                    "test_origin_end": sammamish_test["date"]
                    .max()
                    .date()
                    .isoformat(),
                    "threshold": threshold,
                    "threshold_source": "fixed_project_cutoff",
                    "positive_class": f"actual/forecast >= {threshold:.6g} {SAMMAMISH_UNIT}",
                    "lake_identity_feature": (
                        LAKE_ID_FEATURE
                        if experiment == "washington_plus_sammamish"
                        and model_name == "random_forest_pooled"
                        else ""
                    ),
                    **metrics,
                }
            )
            rows = base_predictions.assign(
                experiment=experiment,
                training_lakes=training_lakes,
                model=model_name,
                forecast=forecast.to_numpy(),
            )
            prediction_frames.append(rows)
            miss_frames.append(
                rows.assign(absolute_error=(actual - forecast).abs()).nlargest(
                    10, "absolute_error"
                )
            )

    return (
        pd.DataFrame(metric_rows),
        pd.concat(prediction_frames, ignore_index=True),
        pd.concat(miss_frames, ignore_index=True),
    )


def main() -> None:
    washington_path = EXTENSION_DIR / "model_ready_washington_multi_horizon.csv"
    sammamish_path = EXTENSION_DIR / "model_ready_sammamish_multi_horizon.csv"
    phase4_metrics_path = EXTENSION_DIR / "phase4_local_benchmark_metrics.csv"
    phase4_predictions_path = EXTENSION_DIR / "phase4_heldout_predictions.csv"
    for path in (
        washington_path,
        sammamish_path,
        phase4_metrics_path,
        phase4_predictions_path,
    ):
        if not path.exists():
            raise FileNotFoundError(f"Required Phase 5 input not found: {path}")

    parse_dates = [
        "date",
        "target_date_1d",
        "target_date_3d",
        "target_date_5d",
    ]
    washington = pd.read_csv(washington_path, parse_dates=parse_dates)
    sammamish = pd.read_csv(sammamish_path, parse_dates=parse_dates)
    transfer_metrics, transfer_predictions, transfer_misses = (
        run_transfer_benchmarks(washington, sammamish)
    )

    local_metrics = pd.read_csv(phase4_metrics_path)
    local_predictions = pd.read_csv(
        phase4_predictions_path,
        parse_dates=["origin_date", "target_date"],
    )
    experiment_by_lake = {
        "Washington": "washington_reference",
        "Sammamish": "sammamish_local",
        "Mendota": "mendota_local",
    }
    local_metrics = local_metrics.loc[
        local_metrics["lake"].isin(experiment_by_lake)
    ].copy()
    local_metrics["experiment"] = local_metrics["lake"].map(experiment_by_lake)
    local_predictions = local_predictions.loc[
        local_predictions["lake"].isin(experiment_by_lake)
    ].copy()
    local_predictions["experiment"] = local_predictions["lake"].map(
        experiment_by_lake
    )
    comparison_metrics = pd.concat(
        [local_metrics, transfer_metrics], ignore_index=True, sort=False
    )

    comparison_metrics.to_csv(
        EXTENSION_DIR / "phase5_experiment_metrics.csv", index=False
    )
    transfer_metrics.to_csv(
        EXTENSION_DIR / "phase5_transfer_metrics.csv", index=False
    )
    transfer_predictions.to_csv(
        EXTENSION_DIR / "phase5_transfer_predictions.csv",
        index=False,
        date_format="%Y-%m-%d",
    )
    transfer_misses.to_csv(
        EXTENSION_DIR / "phase5_transfer_largest_misses.csv",
        index=False,
        date_format="%Y-%m-%d",
    )
    pd.concat([local_predictions, transfer_predictions], ignore_index=True).to_csv(
        EXTENSION_DIR / "phase5_experiment_predictions.csv",
        index=False,
        date_format="%Y-%m-%d",
    )

    print("Phase 5 transfer test rows by horizon:")
    print(
        transfer_metrics.loc[
            transfer_metrics["model"].eq("random_forest_zero_shot")
        ]
        .set_index("horizon_days")["test_rows"]
        .to_dict()
    )
    print("Phase 5 outputs saved to:", EXTENSION_DIR)


if __name__ == "__main__":
    main()
