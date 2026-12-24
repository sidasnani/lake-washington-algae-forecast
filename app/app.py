from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st


PROJECT_ROOT = Path(__file__).resolve().parents[1]
EXTENSION_DIR = PROJECT_ROOT / "data" / "processed" / "extension"
PREDICTIONS_PATH = EXTENSION_DIR / "phase5_experiment_predictions.csv"
METRICS_PATH = EXTENSION_DIR / "phase6_threshold_comparison.csv"
HORIZONS = (1, 3, 5)

EXPERIMENTS_BY_LAKE = {
    "Washington": ("washington_reference",),
    "Sammamish": (
        "sammamish_local",
        "washington_to_sammamish",
        "washington_plus_sammamish",
    ),
    "Mendota": ("mendota_local",),
}

EXPERIMENT_LABELS = {
    "washington_reference": "Washington local reference",
    "sammamish_local": "Sammamish-local model",
    "washington_to_sammamish": "Washington-only model → Sammamish",
    "washington_plus_sammamish": "Pooled Washington + pre-split Sammamish",
    "mendota_local": "Mendota-local model (YSI)",
}

EXPERIMENT_HELP = {
    "washington_reference": (
        "Washington models are trained on the pre-split Washington data."
    ),
    "sammamish_local": (
        "Sammamish models are trained on pre-split Sammamish data."
    ),
    "washington_to_sammamish": (
        "The Random Forest is trained on Washington only. When Q85 is selected, "
        "the cutoff is calibrated from pre-split Sammamish targets."
    ),
    "washington_plus_sammamish": (
        "The pooled Random Forest uses Washington and pre-split Sammamish data "
        "with a lake-identity feature; no Sammamish holdout rows are used."
    ),
    "mendota_local": (
        "Mendota's YSI series is reported in RFU and is not numerically "
        "comparable to the µg/L lake results."
    ),
}

MODEL_LABELS = {
    "random_forest": "Random Forest (local)",
    "random_forest_zero_shot": "Random Forest (Washington-only)",
    "random_forest_pooled": "Random Forest (pooled)",
    "seasonal_average": "Seasonal average",
}
RANDOM_FOREST_MODELS = tuple(
    model for model in MODEL_LABELS if model.startswith("random_forest")
)
PERFORMANCE_MODELS = (*RANDOM_FOREST_MODELS, "seasonal_average")

UNIT_LABELS = {"ug/L": "µg/L", "RFU": "RFU"}

PREDICTION_COLUMNS = {
    "lake",
    "sensor",
    "horizon_days",
    "origin_date",
    "target_date",
    "actual",
    "unit",
    "model",
    "forecast",
    "experiment",
}
METRIC_COLUMNS = {
    "lake",
    "experiment",
    "horizon_days",
    "threshold_type",
    "threshold",
    "unit",
    "model",
    "threshold_source",
    "test_rows",
    "test_prevalence",
    "rmse",
    "mae",
    "r2",
    "precision",
    "recall",
    "f1",
    "true_negative",
    "false_positive",
    "false_negative",
    "true_positive",
    "false_alarms_per_100_test_days",
    "missed_above_cutoff_days",
}


def load_dashboard_data() -> tuple[pd.DataFrame, pd.DataFrame]:
    for path in (PREDICTIONS_PATH, METRICS_PATH):
        if not path.is_file():
            raise FileNotFoundError(
                f"Required historical evaluation data was not found: {path}"
            )

    predictions = pd.read_csv(
        PREDICTIONS_PATH,
        parse_dates=["origin_date", "target_date"],
    )
    missing_prediction_columns = PREDICTION_COLUMNS.difference(
        predictions.columns
    )
    if missing_prediction_columns:
        raise ValueError(
            "The saved prediction file is missing columns: "
            f"{sorted(missing_prediction_columns)}"
        )
    if predictions.empty or predictions[list(PREDICTION_COLUMNS)].isna().any().any():
        raise ValueError("The saved prediction file is empty or incomplete.")
    predictions["horizon_days"] = pd.to_numeric(
        predictions["horizon_days"], errors="raise"
    ).astype(int)
    for column in ("actual", "forecast"):
        predictions[column] = pd.to_numeric(
            predictions[column], errors="raise"
        )
    if not np.isfinite(predictions[["actual", "forecast"]].to_numpy()).all():
        raise ValueError("The saved predictions contain non-finite values.")
    if not set(predictions["horizon_days"]).issubset(HORIZONS):
        raise ValueError("The saved predictions contain an unsupported horizon.")
    expected_target_dates = predictions["origin_date"] + pd.to_timedelta(
        predictions["horizon_days"], unit="D"
    )
    if not predictions["target_date"].eq(expected_target_dates).all():
        raise ValueError("A saved target date does not match its forecast horizon.")
    if predictions.duplicated(
        ["lake", "experiment", "horizon_days", "origin_date", "model"]
    ).any():
        raise ValueError("The saved predictions contain duplicate model forecasts.")

    metrics = pd.read_csv(METRICS_PATH)
    missing_metric_columns = METRIC_COLUMNS.difference(metrics.columns)
    if missing_metric_columns:
        raise ValueError(
            "The saved metric file is missing columns: "
            f"{sorted(missing_metric_columns)}"
        )
    if metrics.empty:
        raise ValueError("The saved comparison metrics file is empty.")
    if metrics.duplicated(
        ["lake", "experiment", "horizon_days", "threshold_type", "model"]
    ).any():
        raise ValueError("The saved comparison metrics contain duplicate rows.")
    return predictions, metrics


def format_threshold(threshold_type: str, threshold: float, unit: str) -> str:
    display_unit = UNIT_LABELS[unit]
    if threshold_type == "fixed_project_cutoff":
        return f"Fixed project comparison ({threshold:.2f} {display_unit})"
    return f"Lake-specific training Q85 ({threshold:.3f} {display_unit})"


def main() -> None:
    st.set_page_config(
        page_title="Multi-Lake Chlorophyll Forecast Evaluation",
        layout="wide",
    )
    st.title("Multi-Lake Chlorophyll Forecast Evaluation")
    st.caption(
        "Explore saved historical holdout forecasts. This is an evaluation "
        "replay, not a live forecast."
    )
    st.warning(
        "These model comparisons are research results, not public warnings. "
        "The 2.36 µg/L value is a project comparison cutoff, not an official "
        "bloom or health threshold."
    )

    try:
        predictions, metrics = load_dashboard_data()
    except (FileNotFoundError, ValueError) as exc:
        st.error(str(exc))
        st.stop()

    lake_options = [
        lake
        for lake in EXPERIMENTS_BY_LAKE
        if lake in set(predictions["lake"])
    ]
    if not lake_options:
        st.error("No supported lake data is available in the saved predictions.")
        st.stop()

    with st.sidebar:
        st.header("Explore saved forecasts")
        selected_lake = st.selectbox(
            "Lake",
            options=lake_options,
            index=lake_options.index("Washington")
            if "Washington" in lake_options
            else 0,
        )

    lake_predictions = predictions.loc[
        predictions["lake"].eq(selected_lake)
    ]
    lake_metrics = metrics.loc[metrics["lake"].eq(selected_lake)]
    available_experiments = [
        experiment
        for experiment in EXPERIMENTS_BY_LAKE[selected_lake]
        if experiment in set(lake_predictions["experiment"])
    ]
    if not available_experiments:
        st.error(f"No saved experiment is available for {selected_lake}.")
        st.stop()

    with st.sidebar:
        selected_experiment = st.selectbox(
            "Experiment",
            options=available_experiments,
            format_func=lambda value: EXPERIMENT_LABELS[value],
            help="Scores compare models only within the selected lake and experiment.",
        )

    experiment_predictions = lake_predictions.loc[
        lake_predictions["experiment"].eq(selected_experiment)
    ]
    experiment_metrics = lake_metrics.loc[
        lake_metrics["experiment"].eq(selected_experiment)
    ]
    available_horizons = [
        horizon
        for horizon in HORIZONS
        if horizon in set(experiment_predictions["horizon_days"])
    ]
    if not available_horizons:
        st.error("No saved forecast horizons are available for this experiment.")
        st.stop()

    with st.sidebar:
        selected_horizon = st.selectbox(
            "Forecast horizon",
            options=available_horizons,
            format_func=lambda days: f"{days} day{'s' if days != 1 else ''}",
        )

    horizon_predictions = experiment_predictions.loc[
        experiment_predictions["horizon_days"].eq(selected_horizon)
    ].copy()
    random_forest_predictions = horizon_predictions.loc[
        horizon_predictions["model"].isin(RANDOM_FOREST_MODELS)
    ].copy()
    horizon_metrics = experiment_metrics.loc[
        experiment_metrics["horizon_days"].eq(selected_horizon)
    ].copy()
    threshold_types = list(horizon_metrics["threshold_type"].drop_duplicates())
    threshold_values = (
        horizon_metrics[["threshold_type", "threshold", "unit"]]
        .drop_duplicates()
        .set_index("threshold_type")
    )
    if len(threshold_values) != len(threshold_types):
        st.error("Saved threshold metadata is inconsistent for this experiment.")
        st.stop()
    default_threshold = (
        "fixed_project_cutoff"
        if "fixed_project_cutoff" in threshold_types
        else threshold_types[0]
    )

    with st.sidebar:
        selected_threshold_type = st.selectbox(
            "Classification threshold",
            options=threshold_types,
            index=threshold_types.index(default_threshold),
            format_func=lambda value: format_threshold(
                value,
                float(threshold_values.loc[value, "threshold"]),
                threshold_values.loc[value, "unit"],
            ),
            help=(
                "Thresholds classify actual and forecast values for evaluation. "
                "They are not health-warning standards."
            ),
        )

    selected_metrics = horizon_metrics.loc[
        horizon_metrics["threshold_type"].eq(selected_threshold_type)
    ].copy()
    selected_metrics = selected_metrics.loc[
        selected_metrics["model"].isin(PERFORMANCE_MODELS)
    ].copy()
    random_forest_metrics = selected_metrics.loc[
        selected_metrics["model"].isin(RANDOM_FOREST_MODELS)
    ]
    if len(random_forest_metrics) != 1:
        st.error("A unique Random Forest metric row is required for this selection.")
        st.stop()
    selected_thresholds = random_forest_metrics["threshold"].unique()
    if len(selected_thresholds) != 1:
        st.error("The selected experiment has inconsistent threshold values.")
        st.stop()
    threshold = float(selected_thresholds[0])
    threshold_row = random_forest_metrics.iloc[0]
    unit = UNIT_LABELS[threshold_row["unit"]]
    selected_threshold_label = format_threshold(
        selected_threshold_type, threshold, threshold_row["unit"]
    )

    available_origins = sorted(random_forest_predictions["origin_date"].unique())
    with st.sidebar:
        selected_origin = st.selectbox(
            "Forecast start date",
            options=available_origins,
            index=len(available_origins) - 1,
            format_func=lambda value: pd.Timestamp(value).strftime("%b %d, %Y"),
            help="Only dates with saved held-out forecasts are selectable.",
        )

    selected_rows = horizon_predictions.loc[
        horizon_predictions["origin_date"].eq(selected_origin)
    ].copy()
    if selected_rows["actual"].nunique() != 1:
        st.error("Saved models disagree on the observed target for this date.")
        st.stop()
    selected_forecasts = selected_rows.loc[
        selected_rows["model"].isin(RANDOM_FOREST_MODELS)
    ]
    if len(selected_forecasts) != 1:
        st.error("A unique Random Forest forecast is required for this date.")
        st.stop()
    observed = float(selected_rows["actual"].iloc[0])
    forecast = float(selected_forecasts["forecast"].iloc[0])
    absolute_error = abs(forecast - observed)
    is_high_risk = forecast >= threshold
    target_date = pd.Timestamp(selected_rows["target_date"].iloc[0])
    sensor = selected_rows["sensor"].iloc[0]
    test_rows = int(threshold_row["test_rows"])
    date_start = pd.Timestamp(random_forest_predictions["origin_date"].min())
    date_end = pd.Timestamp(random_forest_predictions["origin_date"].max())

    st.subheader(
        f"{selected_lake}: {selected_horizon}-day historical forecast"
    )
    risk_label = "HIGH RISK" if is_high_risk else "LOW RISK"
    risk_color = "#C00000" if is_high_risk else "#008000"
    with st.container(border=True):
        st.markdown(
            f'<div role="status" style="background-color:{risk_color};'
            "color:#fff;padding:0.75rem 1rem;border-radius:0.5rem;"
            "font-size:2rem;font-weight:800;text-align:center;"
            f'">{risk_label}</div>',
            unsafe_allow_html=True,
        )
        st.markdown(
            f"Random Forest forecast: **{forecast:.3f} {unit}** | "
            f"Selected cutoff: **{threshold:.3f} {unit}**"
        )
        st.caption("This project indicator is not an official bloom warning.")
    st.write(
        f"**Experiment:** {EXPERIMENT_LABELS[selected_experiment]}  \n"
        f"**Sensor:** {sensor}  \n"
        f"**Forecast origin:** {pd.Timestamp(selected_origin):%B %d, %Y}  \n"
        f"**Target date:** {target_date:%B %d, %Y}"
    )
    st.caption(
        f"Evaluation threshold: {selected_threshold_label}. Test origins span "
        f"{date_start:%b %d, %Y} to {date_end:%b %d, %Y}."
    )
    if (
        selected_experiment == "washington_to_sammamish"
        and selected_threshold_type == "lake_training_target_q85"
    ):
        st.info(
            "The Random Forest is trained on Washington only; this Q85 cutoff "
            "is calibrated from pre-split Sammamish training targets."
        )

    st.metric("Observed on target date", f"{observed:.3f} {unit}")
    forecast_column, error_column = st.columns(2)
    forecast_column.metric("Random Forest", f"{forecast:.3f} {unit}")
    error_column.metric("Absolute error", f"{absolute_error:.3f} {unit}")

    st.subheader("Held-out performance for this lake and experiment")
    st.caption(
        f"Random Forest and available seasonal-average results over "
        f"{test_rows} held-out origins. Lower "
        "RMSE/MAE is better; higher R², Precision, Recall, and F1 are better. "
        "Classification scores depend on the selected threshold."
    )
    selected_metrics = selected_metrics.copy()
    selected_metrics["_model_order"] = selected_metrics["model"].map(
        {model: index for index, model in enumerate(PERFORMANCE_MODELS)}
    )
    selected_metrics = selected_metrics.sort_values("_model_order")
    display_metrics = selected_metrics[
        [
            "model",
            "rmse",
            "mae",
            "r2",
            "precision",
            "recall",
            "f1",
            "true_negative",
            "false_positive",
            "false_negative",
            "true_positive",
            "false_alarms_per_100_test_days",
            "missed_above_cutoff_days",
        ]
    ].rename(
        columns={
            "model": "Model",
            "rmse": f"RMSE ({unit})",
            "mae": f"MAE ({unit})",
            "r2": "R²",
            "precision": "Precision",
            "recall": "Recall",
            "f1": "F1",
            "true_negative": "TN",
            "false_positive": "FP",
            "false_negative": "FN",
            "true_positive": "TP",
            "false_alarms_per_100_test_days": "False alarms / 100 origins",
            "missed_above_cutoff_days": "Missed above-threshold targets",
        }
    )
    display_metrics["Model"] = display_metrics["Model"].map(
        lambda value: MODEL_LABELS.get(value, value)
    )
    header_style = display_metrics.style.set_table_styles(
        [
            {
                "selector": f"th.col_heading.level0.col{column_index}",
                "props": [
                    ("background-color", "#DCEBFA"),
                    ("color", "#17365D"),
                    ("font-weight", "bold"),
                ],
            }
            for column_index in (4, 5, 6)
        ]
    )
    st.table(
        header_style,
        hide_index=True,
        width="stretch",
        alt="Random Forest performance metrics for the selected experiment and cutoff",
    )
    st.caption(
        "Scores are for the selected lake, experiment, and threshold only. "
        "Do not compare RFU error values with µg/L values or F1 values from "
        "different thresholds."
    )

    st.subheader("Held-out forecasts versus observations")
    st.caption(
        "Each point is a Random Forest forecast. The diagonal is perfect; "
        "dotted lines mark the selected cutoff. Point colors show the observed "
        "target's relation to that cutoff."
    )
    actual_values = random_forest_predictions["actual"].to_numpy()
    forecast_values = random_forest_predictions["forecast"].to_numpy()
    chart_min = min(0.0, float(actual_values.min()), float(forecast_values.min()))
    chart_max = max(float(actual_values.max()), float(forecast_values.max()))
    padding = max((chart_max - chart_min) * 0.04, 0.05)
    chart_min -= padding
    chart_max += padding

    figure, axis = plt.subplots(figsize=(8, 6))
    for above_threshold, label, color in (
        (False, "Observed below cutoff", "#008000"),
        (True, "Observed at/above cutoff", "#C00000"),
    ):
        model_rows = random_forest_predictions.loc[
            random_forest_predictions["actual"].ge(threshold).eq(above_threshold)
        ]
        axis.scatter(
            model_rows["actual"],
            model_rows["forecast"],
            alpha=0.85,
            s=24,
            color=color,
            label=label,
        )
    axis.plot(
        [chart_min, chart_max],
        [chart_min, chart_max],
        color="black",
        linestyle="--",
        linewidth=1,
        label="Perfect forecast",
    )
    axis.axvline(threshold, color="gray", linestyle=":", linewidth=1)
    axis.axhline(threshold, color="gray", linestyle=":", linewidth=1)
    axis.set_xlim(chart_min, chart_max)
    axis.set_ylim(chart_min, chart_max)
    axis.set_xlabel(f"Observed chlorophyll ({unit})")
    axis.set_ylabel(f"Forecast chlorophyll ({unit})")
    axis.legend()
    axis.grid(alpha=0.2)
    figure.tight_layout()
    st.pyplot(figure, width="stretch")
    plt.close(figure)


main()
