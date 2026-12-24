from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import pandas as pd

from scripts.build_extension_targets import (
    MENDOTA_SPLIT,
    WASHINGTON_SAMMAMISH_SPLIT,
    split_horizon,
)
from scripts.run_extension_benchmarks import (
    FIXED_CUTOFF_UG_L,
    classification_metrics,
    score_regression,
)


PROJECT_DIR = Path(__file__).resolve().parents[1]
EXTENSION_DIR = PROJECT_DIR / "data" / "processed" / "extension"
RESULTS_DIR = PROJECT_DIR / "results"
LAKE_SPECIFIC_PERCENTILE = 0.85

LAKE_CONFIG = {
    "Washington": {
        "model_ready_path": "model_ready_washington_multi_horizon.csv",
        "unit": "ug/L",
        "sensor": "buoy",
        "split_date": WASHINGTON_SAMMAMISH_SPLIT,
    },
    "Sammamish": {
        "model_ready_path": "model_ready_sammamish_multi_horizon.csv",
        "unit": "ug/L",
        "sensor": "profile buoy",
        "split_date": WASHINGTON_SAMMAMISH_SPLIT,
    },
    "Mendota": {
        "model_ready_path": "model_ready_mendota_multi_horizon.csv",
        "unit": "RFU",
        "sensor": "YSI",
        "split_date": MENDOTA_SPLIT,
    },
}

EXPERIMENT_LAKE = {
    "washington_reference": "Washington",
    "sammamish_local": "Sammamish",
    "washington_to_sammamish": "Sammamish",
    "washington_plus_sammamish": "Sammamish",
    "mendota_local": "Mendota",
}

PLOT_SERIES = {
    "Washington": [
        ("washington_reference", "persistence", "Persistence"),
        ("washington_reference", "seasonal_average", "Seasonal average"),
        ("washington_reference", "random_forest", "Random Forest"),
    ],
    "Sammamish": [
        ("sammamish_local", "persistence", "Persistence"),
        ("sammamish_local", "seasonal_average", "Seasonal average"),
        ("sammamish_local", "random_forest", "Sammamish-local RF"),
        (
            "washington_to_sammamish",
            "random_forest_zero_shot",
            "Washington-only RF",
        ),
        (
            "washington_plus_sammamish",
            "random_forest_pooled",
            "Pooled RF",
        ),
    ],
    "Mendota": [
        ("mendota_local", "persistence", "Persistence"),
        ("mendota_local", "seasonal_average", "Seasonal average"),
        ("mendota_local", "random_forest", "Mendota-local RF"),
    ],
}


def training_quantile_threshold(training_targets: pd.Series) -> float:
    clean_targets = training_targets.dropna()
    if clean_targets.empty:
        raise ValueError("Cannot select a threshold without training targets")
    return float(clean_targets.quantile(LAKE_SPECIFIC_PERCENTILE))


def threshold_options(
    lake: str, training_targets: pd.Series
) -> list[dict[str, object]]:
    options: list[dict[str, object]] = []
    if lake in ("Washington", "Sammamish"):
        options.append(
            {
                "threshold_type": "fixed_project_cutoff",
                "threshold": FIXED_CUTOFF_UG_L,
                "threshold_source": "fixed_project_cutoff",
                "threshold_training_lake": "",
            }
        )
    options.append(
        {
            "threshold_type": "lake_training_target_q85",
            "threshold": training_quantile_threshold(training_targets),
            "threshold_source": "training_target_85th_percentile",
            "threshold_training_lake": lake,
        }
    )
    return options


def build_threshold_comparison(
    predictions: pd.DataFrame,
    model_ready_by_lake: dict[str, pd.DataFrame],
    numeric_metrics: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    threshold_rows: list[dict[str, object]] = []
    metric_rows: list[dict[str, object]] = []
    numeric_lookup = numeric_metrics.set_index(
        ["experiment", "horizon_days", "model"]
    )

    for (experiment, horizon), experiment_rows in predictions.groupby(
        ["experiment", "horizon_days"], sort=False
    ):
        lake = EXPERIMENT_LAKE[experiment]
        config = LAKE_CONFIG[lake]
        model_ready = model_ready_by_lake[lake]
        target_column = f"target_{horizon}d"
        train, _, _ = split_horizon(
            model_ready, horizon, config["split_date"]
        )
        if train.empty:
            raise ValueError(
                f"{lake} has no training labels for horizon {horizon}"
            )
        options = threshold_options(lake, train[target_column])
        threshold_train_rows = int(train[target_column].notna().sum())
        threshold_train_start = train["date"].min().date().isoformat()
        threshold_train_end = train["date"].max().date().isoformat()

        actual_by_origin = experiment_rows[
            ["origin_date", "target_date", "actual"]
        ].drop_duplicates()
        if actual_by_origin["origin_date"].duplicated().any():
            raise AssertionError(
                f"{experiment} has inconsistent targets for the same origin"
            )
        actual_by_origin = actual_by_origin.sort_values("origin_date")
        actual = actual_by_origin["actual"].reset_index(drop=True)
        test_dates = tuple(actual_by_origin["origin_date"])

        for option in options:
            threshold = float(option["threshold"])
            training_positive_rows = int(
                train[target_column].ge(threshold).sum()
            )
            threshold_row = {
                "lake": lake,
                "experiment": experiment,
                "horizon_days": horizon,
                "threshold_type": option["threshold_type"],
                "threshold": threshold,
                "unit": config["unit"],
                "threshold_source": option["threshold_source"],
                "threshold_training_lake": option["threshold_training_lake"],
                "threshold_fit_rows": (
                    threshold_train_rows
                    if option["threshold_source"]
                    == "training_target_85th_percentile"
                    else 0
                ),
                "training_reference_rows": threshold_train_rows,
                "training_reference_origin_start": threshold_train_start,
                "training_reference_origin_end": threshold_train_end,
                "training_positive_rows": training_positive_rows,
                "training_prevalence": (
                    training_positive_rows / threshold_train_rows
                ),
                "test_positive_rows": int(actual.ge(threshold).sum()),
                "test_rows": len(actual),
                "test_prevalence": float(actual.ge(threshold).mean()),
                "positive_class": (
                    f"actual/forecast >= {threshold:.6g} {config['unit']}"
                ),
            }
            threshold_rows.append(threshold_row)

            for model_name, model_rows in experiment_rows.groupby(
                "model", sort=False
            ):
                model_rows = model_rows.sort_values("origin_date")
                if tuple(model_rows["origin_date"]) != test_dates:
                    raise AssertionError(
                        f"{experiment} {model_name} does not share the "
                        "common held-out origins"
                    )
                forecast = model_rows["forecast"].reset_index(drop=True)
                classification = classification_metrics(
                    actual, forecast, threshold
                )
                try:
                    numeric = numeric_lookup.loc[
                        (experiment, horizon, model_name)
                    ]
                except KeyError as exc:
                    raise KeyError(
                        f"Missing numeric benchmark metrics for "
                        f"{experiment}, {horizon}d, {model_name}"
                    ) from exc
                metric_rows.append(
                    {
                        **threshold_row,
                        "model": model_name,
                        "rmse": numeric["rmse"],
                        "mae": numeric["mae"],
                        "r2": numeric["r2"],
                        **classification,
                    }
                )

    return pd.DataFrame(threshold_rows), pd.DataFrame(metric_rows)


def _daily_plot_series(
    frame: pd.DataFrame, date_column: str, value_column: str
) -> pd.Series:
    series = frame.set_index(date_column)[value_column].sort_index()
    if series.index.duplicated().any():
        raise AssertionError(f"Plot data contains duplicate {date_column} values")
    daily_dates = pd.date_range(series.index.min(), series.index.max(), freq="D")
    return series.reindex(daily_dates)


def plot_lake_threshold_comparison(
    lake: str,
    predictions: pd.DataFrame,
    thresholds: pd.DataFrame,
    output_path: Path,
) -> None:
    lake_rows = predictions.loc[predictions["lake"].eq(lake)]
    fig, axes = plt.subplots(3, 1, figsize=(15, 12), sharex=False)
    config = LAKE_CONFIG[lake]

    for ax, horizon in zip(axes, (1, 3, 5)):
        horizon_rows = lake_rows.loc[
            lake_rows["horizon_days"].eq(horizon)
        ]
        actual_rows = (
            horizon_rows[["target_date", "actual"]]
            .drop_duplicates()
            .sort_values("target_date")
        )
        if actual_rows["target_date"].duplicated().any():
            raise AssertionError(f"{lake} has inconsistent actual targets")
        actual_series = _daily_plot_series(
            actual_rows, "target_date", "actual"
        )
        ax.plot(
            actual_series.index,
            actual_series.values,
            color="black",
            linewidth=1.5,
            marker=".",
            markersize=3,
            label="Observed target",
        )
        for experiment, model, label in PLOT_SERIES[lake]:
            forecast_rows = horizon_rows.loc[
                horizon_rows["experiment"].eq(experiment)
                & horizon_rows["model"].eq(model)
            ].sort_values("target_date")
            if forecast_rows.empty:
                raise ValueError(
                    f"Missing {label} forecasts for {lake}, {horizon}d"
                )
            forecast_series = _daily_plot_series(
                forecast_rows, "target_date", "forecast"
            )
            ax.plot(
                forecast_series.index,
                forecast_series.values,
                linewidth=1,
                alpha=0.85,
                marker=".",
                markersize=3,
                label=label,
            )

        horizon_thresholds = thresholds.loc[
            thresholds["lake"].eq(lake)
            & thresholds["horizon_days"].eq(horizon)
        ].drop_duplicates(["threshold_type", "threshold"])
        for _, row in horizon_thresholds.iterrows():
            label = (
                "Project cutoff"
                if row["threshold_type"] == "fixed_project_cutoff"
                else "Training Q85"
            )
            ax.axhline(
                row["threshold"],
                linestyle="--" if label == "Project cutoff" else ":",
                linewidth=1,
                label=f"{label}: {row['threshold']:.3g} {config['unit']}",
            )
        ax.set_title(f"{horizon}-day forecast")
        ax.set_ylabel(f"Chlorophyll ({config['unit']})")
        ax.grid(alpha=0.25)
        ax.legend(loc="upper left", fontsize=8, ncol=2)
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m"))

    fig.suptitle(
        f"{lake}: held-out forecasts and comparison thresholds", fontsize=14
    )
    fig.autofmt_xdate()
    fig.tight_layout()
    fig.savefig(output_path, dpi=160, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    predictions_path = EXTENSION_DIR / "phase5_experiment_predictions.csv"
    numeric_metrics_path = EXTENSION_DIR / "phase5_experiment_metrics.csv"
    for path in (predictions_path, numeric_metrics_path):
        if not path.exists():
            raise FileNotFoundError(f"Required Phase 6 input not found: {path}")

    model_ready_by_lake: dict[str, pd.DataFrame] = {}
    for lake, config in LAKE_CONFIG.items():
        path = EXTENSION_DIR / config["model_ready_path"]
        if not path.exists():
            raise FileNotFoundError(f"Model-ready table not found: {path}")
        model_ready_by_lake[lake] = pd.read_csv(
            path,
            parse_dates=[
                "date",
                "target_date_1d",
                "target_date_3d",
                "target_date_5d",
            ],
        )

    predictions = pd.read_csv(
        predictions_path,
        parse_dates=["origin_date", "target_date"],
    )
    numeric_metrics = pd.read_csv(numeric_metrics_path)
    thresholds, comparison = build_threshold_comparison(
        predictions, model_ready_by_lake, numeric_metrics
    )
    thresholds.to_csv(
        EXTENSION_DIR / "phase6_threshold_audit.csv", index=False
    )
    comparison.to_csv(
        EXTENSION_DIR / "phase6_threshold_comparison.csv", index=False
    )

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    for lake in LAKE_CONFIG:
        output_path = (
            RESULTS_DIR / f"phase6_threshold_comparison_{lake.lower()}.png"
        )
        plot_lake_threshold_comparison(
            lake, predictions, thresholds, output_path
        )
    print(
        "Phase 6 threshold tables and per-lake plots saved to:",
        EXTENSION_DIR,
        "and",
        RESULTS_DIR,
    )


if __name__ == "__main__":
    main()
