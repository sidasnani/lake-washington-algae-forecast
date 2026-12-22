from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st
from sklearn.metrics import (
    confusion_matrix,
    f1_score,
    mean_squared_error,
    precision_score,
    r2_score,
    recall_score,
)


PROJECT_ROOT = Path(__file__).resolve().parents[1]
PREDICTIONS_PATH = PROJECT_ROOT / "results" / "phase_2_extension_test_predictions.csv"
SPLIT_DATE = pd.Timestamp("2025-09-28")
BLOOM_CUTOFF = 2.36
HORIZONS = (1, 3, 5)
PREDICTION_COLUMNS = (
    "horizon_days",
    "forecast_start_date",
    "target_date",
    "actual",
    "persistence",
    "seasonal_average",
    "random_forest",
)


def load_test_predictions() -> pd.DataFrame:
    if not PREDICTIONS_PATH.is_file():
        raise FileNotFoundError(
            f"Saved held-out predictions were not found at {PREDICTIONS_PATH}. "
            "Run notebooks/02_baselines_and_model.ipynb through the extension evaluation cells first."
        )

    predictions = pd.read_csv(PREDICTIONS_PATH)
    missing_columns = set(PREDICTION_COLUMNS).difference(predictions.columns)
    if missing_columns:
        raise ValueError(
            f"The held-out predictions file is missing columns: {sorted(missing_columns)}"
        )

    predictions["forecast_start_date"] = pd.to_datetime(
        predictions["forecast_start_date"], errors="raise"
    )
    predictions["target_date"] = pd.to_datetime(
        predictions["target_date"], errors="raise"
    )
    predictions["horizon_days"] = pd.to_numeric(
        predictions["horizon_days"], errors="raise"
    ).astype(int)
    numeric_columns = ("actual", "persistence", "seasonal_average", "random_forest")
    predictions.loc[:, numeric_columns] = predictions.loc[:, numeric_columns].apply(
        pd.to_numeric, errors="raise"
    )

    if predictions.empty or predictions[list(PREDICTION_COLUMNS)].isna().any().any():
        raise ValueError("The held-out predictions file is empty or contains missing values.")
    if not np.isfinite(predictions.loc[:, numeric_columns].to_numpy()).all():
        raise ValueError("The held-out predictions file contains non-finite values.")
    if set(predictions["horizon_days"].unique()) != set(HORIZONS):
        raise ValueError("The held-out predictions must contain exactly the 1-, 3-, and 5-day horizons.")
    if predictions.duplicated(["horizon_days", "forecast_start_date"]).any():
        raise ValueError("The held-out predictions contain duplicate horizon/start-date rows.")
    if (predictions["forecast_start_date"] < SPLIT_DATE).any():
        raise ValueError("The held-out predictions include a forecast origin before the test split.")

    expected_target_dates = predictions["forecast_start_date"] + pd.to_timedelta(
        predictions["horizon_days"], unit="D"
    )
    if not predictions["target_date"].eq(expected_target_dates).all():
        raise ValueError("A saved target date does not match its forecast horizon.")

    return predictions.sort_values(
        ["horizon_days", "forecast_start_date"]
    ).reset_index(drop=True)


def cutoff_label(value: float) -> str:
    if value >= BLOOM_CUTOFF:
        return f"At/above {BLOOM_CUTOFF:.2f} ug/L project cutoff"
    return f"Below {BLOOM_CUTOFF:.2f} ug/L project cutoff"


st.set_page_config(page_title="Lake Washington Chlorophyll Forecast", layout="wide")
st.title("Lake Washington Chlorophyll Forecast")
st.caption(
    "Explore saved historical forecasts from the held-out test period. "
    "This is a model evaluation replay, not a live forecast."
)
st.warning(
    "Prototype only. The 2.36 ug/L cutoff is a project evaluation threshold, "
    "not an official bloom or health-warning standard."
)

try:
    test_predictions = load_test_predictions()
except (FileNotFoundError, ValueError) as exc:
    st.error(str(exc))
    st.stop()

with st.sidebar:
    st.header("Explore a saved forecast")
    selected_horizon = st.selectbox(
        "Forecast horizon",
        options=HORIZONS,
        format_func=lambda days: f"{days} day{'s' if days != 1 else ''}",
    )

horizon_predictions = test_predictions.loc[
    test_predictions["horizon_days"] == selected_horizon
].copy()
available_origins = horizon_predictions["forecast_start_date"].tolist()

with st.sidebar:
    selected_origin = st.selectbox(
        "Forecast start date",
        options=available_origins,
        index=len(available_origins) - 1,
        format_func=lambda value: value.strftime("%b %d, %Y"),
        help="Only dates with saved held-out forecasts are selectable.",
    )

selected_forecast = horizon_predictions.loc[
    horizon_predictions["forecast_start_date"] == selected_origin
].iloc[0]
observed_value = float(selected_forecast["actual"])
target_date = selected_forecast["target_date"]
model_columns = {
    "Random Forest": "random_forest",
    "Persistence": "persistence",
}

actual = horizon_predictions["actual"].to_numpy()
actual_above_cutoff = actual >= BLOOM_CUTOFF
model_results = {}
for model_name, prediction_column in model_columns.items():
    predicted = horizon_predictions[prediction_column].to_numpy()
    predicted_above_cutoff = predicted >= BLOOM_CUTOFF
    model_results[model_name] = {
        "prediction": float(selected_forecast[prediction_column]),
        "absolute_error": abs(float(selected_forecast[prediction_column]) - observed_value),
        "r2": r2_score(actual, predicted),
        "rmse": float(np.sqrt(mean_squared_error(actual, predicted))),
        "precision": precision_score(
            actual_above_cutoff, predicted_above_cutoff, zero_division=0
        ),
        "recall": recall_score(
            actual_above_cutoff, predicted_above_cutoff, zero_division=0
        ),
        "f1": f1_score(actual_above_cutoff, predicted_above_cutoff, zero_division=0),
        "confusion_matrix": confusion_matrix(
            actual_above_cutoff, predicted_above_cutoff, labels=[False, True]
        ),
    }

st.subheader(f"{selected_horizon}-day historical forecast")
st.write(
    f"Forecast issued for **{selected_origin:%B %d, %Y}**; "
    f"target date **{target_date:%B %d, %Y}**."
)

forecast_columns = st.columns(3)
forecast_columns[0].metric(
    "Random Forest forecast",
    f"{model_results['Random Forest']['prediction']:.2f} ug/L",
)
forecast_columns[1].metric("Observed on target date", f"{observed_value:.2f} ug/L")
forecast_columns[2].metric(
    "Random Forest absolute error",
    f"{model_results['Random Forest']['absolute_error']:.3f} ug/L",
)
st.caption(
    "The forecast and observed value refer to the same selected target date. "
    "This is a historical test replay, not a live forecast."
)

flag_columns = st.columns(2)
flag_columns[0].write(
    f"**Random Forest flag:** "
    f"{cutoff_label(model_results['Random Forest']['prediction'])}"
)
flag_columns[1].write(f"**Observed class:** {cutoff_label(observed_value)}")

with st.expander("Compare with a simple baseline"):
    st.write(
        "Persistence uses the chlorophyll reading on the forecast-start date "
        "as its prediction. Compare it with Random Forest for this date and "
        "across the same held-out test forecasts."
    )
    comparison_columns = st.columns(2)
    comparison_columns[0].metric(
        "Persistence forecast",
        f"{model_results['Persistence']['prediction']:.2f} ug/L",
    )
    comparison_columns[1].metric(
        "Persistence absolute error",
        f"{model_results['Persistence']['absolute_error']:.3f} ug/L",
    )
    st.write(
        f"**Persistence flag:** "
        f"{cutoff_label(model_results['Persistence']['prediction'])}"
    )

    st.subheader(f"{selected_horizon}-day held-out performance")
    st.caption(
        f"Both models use the same {len(horizon_predictions)} saved test forecasts. "
        "Lower RMSE is better; higher R² and warning scores are better."
    )
    comparison_rows = []
    for model_name, result in model_results.items():
        comparison_rows.append(
            {
                "Model": model_name,
                "R²": f"{result['r2']:.3f}",
                "RMSE (ug/L)": f"{result['rmse']:.3f}",
                "Precision": f"{result['precision']:.1%}",
                "Recall": f"{result['recall']:.1%}",
                "F1": f"{result['f1']:.3f}",
            }
        )
    st.dataframe(pd.DataFrame(comparison_rows), hide_index=True, width="stretch")

    selected_date_winner = min(
        model_results,
        key=lambda model_name: model_results[model_name]["absolute_error"],
    )
    st.info(
        f"For this selected date, **{selected_date_winner}** was closer to the "
        "observed value. The table compares performance across the full "
        "held-out period."
    )

    st.subheader("Warning confusion matrix")
    st.write("Rows are observed classes; columns are model flags.")
    st.dataframe(
        pd.DataFrame([
            {
                "Model": model_name,
                "TN": int(result["confusion_matrix"][0, 0]),
                "FP": int(result["confusion_matrix"][0, 1]),
                "FN": int(result["confusion_matrix"][1, 0]),
                "TP": int(result["confusion_matrix"][1, 1]),
            }
            for model_name, result in model_results.items()
        ]),
        width="stretch",
    )

st.subheader("Random Forest: held-out predictions vs. observations")
st.caption(
    "Each point is one held-out Random Forest forecast. Colors show the "
    "observed cutoff class; the dashed line is a perfect forecast."
)
random_forest_predictions = horizon_predictions["random_forest"].to_numpy()
chart_min = min(
    0.0,
    float(actual.min()),
    float(random_forest_predictions.min()),
)
chart_max = max(
    BLOOM_CUTOFF,
    float(actual.max()),
    float(random_forest_predictions.max()),
)
padding = max((chart_max - chart_min) * 0.04, 0.05)
chart_min -= padding
chart_max += padding

figure, axis = plt.subplots(figsize=(8, 6))
for is_above_cutoff, label, color in (
    (False, "Observed below cutoff", "#2878B5"),
    (True, "Observed at/above cutoff", "#D9534F"),
):
    selected_rows = actual_above_cutoff == is_above_cutoff
    axis.scatter(
        actual[selected_rows],
        random_forest_predictions[selected_rows],
        alpha=0.7,
        s=24,
        label=label,
        color=color,
    )
axis.plot(
    [chart_min, chart_max],
    [chart_min, chart_max],
    color="black",
    linestyle="--",
    linewidth=1,
    label="Perfect forecast",
)
axis.axvline(BLOOM_CUTOFF, color="gray", linestyle=":", linewidth=1)
axis.axhline(BLOOM_CUTOFF, color="gray", linestyle=":", linewidth=1)
axis.set_xlim(chart_min, chart_max)
axis.set_ylim(chart_min, chart_max)
axis.set_xlabel("Observed chlorophyll (ug/L)")
axis.set_ylabel("Random Forest forecast (ug/L)")
axis.legend()
axis.grid(alpha=0.2)
figure.tight_layout()
st.pyplot(figure, width="stretch")
plt.close(figure)
