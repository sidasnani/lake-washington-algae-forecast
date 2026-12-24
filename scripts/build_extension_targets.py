from __future__ import annotations

from pathlib import Path

import pandas as pd


PROJECT_DIR = Path(__file__).resolve().parents[1]
EXTENSION_DIR = PROJECT_DIR / "data" / "processed" / "extension"
WASHINGTON_PATH = PROJECT_DIR / "data" / "clean_daily.csv"
HORIZONS = (1, 3, 5)
WASHINGTON_SAMMAMISH_SPLIT = pd.Timestamp("2025-09-28")
MENDOTA_SPLIT = pd.Timestamp("2024-01-01")

SHARED_FEATURES = [
    "chlorophyll",
    "chlorophyll_lag1",
    "chlorophyll_lag2",
    "chlorophyll_lag3",
    "chlorophyll_3d_avg",
    "chlorophyll_7d_avg",
    "water_temp",
    "tmax_c",
    "tmin_c",
    "rain_mm",
    "wind_m_s",
    "day_of_year",
    "month",
]
MENDOTA_FEATURES = [
    "chlorophyll_rfu",
    "chlorophyll_rfu_lag1",
    "chlorophyll_rfu_lag2",
    "chlorophyll_rfu_lag3",
    "chlorophyll_rfu_3d_avg",
    "chlorophyll_rfu_7d_avg",
    "day_of_year",
    "month",
]


def exact_future_values(
    observations: pd.Series,
    origin_dates: pd.DatetimeIndex,
    horizon: int,
) -> pd.Series:
    target_dates = origin_dates + pd.Timedelta(days=horizon)
    return pd.Series(
        observations.reindex(target_dates).to_numpy(),
        index=origin_dates,
        name=f"target_{horizon}d",
    )


def build_model_table(
    observed: pd.DataFrame,
    value_column: str,
    feature_columns: list[str],
) -> pd.DataFrame:
    if "date" not in observed or value_column not in observed:
        raise ValueError(f"Expected date and {value_column!r} columns")
    if observed["date"].isna().any():
        raise ValueError("Observed data contains invalid dates")
    if observed["date"].duplicated().any():
        raise ValueError("Observed data contains duplicate dates")

    observed = observed.sort_values("date").set_index("date")
    calendar = pd.date_range(
        observed.index.min(), observed.index.max(), freq="D", name="date"
    )
    full = observed.reindex(calendar)
    past_values = full[value_column].shift(1)
    full[f"{value_column}_lag1"] = past_values
    full[f"{value_column}_lag2"] = full[value_column].shift(2)
    full[f"{value_column}_lag3"] = full[value_column].shift(3)
    full[f"{value_column}_3d_avg"] = past_values.rolling(
        3, min_periods=3
    ).mean()
    full[f"{value_column}_7d_avg"] = past_values.rolling(
        7, min_periods=7
    ).mean()
    full["day_of_year"] = full.index.day_of_year
    full["month"] = full.index.month

    missing_features = set(feature_columns) - set(full.columns)
    if missing_features:
        raise ValueError(f"Feature columns are missing: {sorted(missing_features)}")

    source_values = observed[value_column]
    for horizon in HORIZONS:
        full[f"target_date_{horizon}d"] = (
            full.index + pd.Timedelta(days=horizon)
        )
        full[f"target_{horizon}d"] = exact_future_values(
            source_values, full.index, horizon
        ).to_numpy()
        target_dates = full[f"target_date_{horizon}d"]
        if not target_dates.sub(full.index).eq(pd.Timedelta(days=horizon)).all():
            raise AssertionError(f"{horizon}-day target dates are not exact")

    model_ready = full.dropna(subset=feature_columns).reset_index()
    if model_ready["date"].duplicated().any():
        raise AssertionError("Model-ready table contains duplicate origins")
    if model_ready[feature_columns].isna().any().any():
        raise AssertionError("Model-ready table contains incomplete features")
    return model_ready


def split_horizon(
    model_ready: pd.DataFrame, horizon: int, split_date: pd.Timestamp
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    target_column = f"target_{horizon}d"
    target_date_column = f"target_date_{horizon}d"
    eligible = model_ready.loc[model_ready[target_column].notna()].copy()
    train_before_split = eligible["date"].lt(split_date)
    test_after_split = eligible["date"].ge(split_date)
    crosses_boundary = (
        train_before_split & eligible[target_date_column].ge(split_date)
    )
    train = eligible.loc[
        train_before_split & eligible[target_date_column].lt(split_date)
    ].copy()
    test = eligible.loc[test_after_split].copy()
    purged = eligible.loc[crosses_boundary].copy()

    if not train.empty and train[target_date_column].ge(split_date).any():
        raise AssertionError("A training target reaches the test period")
    if not test.empty and test["date"].lt(split_date).any():
        raise AssertionError("A test origin precedes the split date")
    return train, test, purged


def _date_bounds(frame: pd.DataFrame, column: str) -> tuple[str, str]:
    if frame.empty:
        return "", ""
    return (
        frame[column].min().date().isoformat(),
        frame[column].max().date().isoformat(),
    )


def audit_splits(
    lake: str,
    sensor: str,
    observed_rows: int,
    model_ready: pd.DataFrame,
    split_date: pd.Timestamp,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    audit_rows: list[dict[str, object]] = []
    handchecks: list[dict[str, object]] = []
    for horizon in HORIZONS:
        target_column = f"target_{horizon}d"
        target_date_column = f"target_date_{horizon}d"
        target_present = model_ready[target_column].notna()
        train, test, purged = split_horizon(model_ready, horizon, split_date)
        train_origin_start, train_origin_end = _date_bounds(train, "date")
        train_target_start, train_target_end = _date_bounds(
            train, target_date_column
        )
        test_origin_start, test_origin_end = _date_bounds(test, "date")
        test_target_start, test_target_end = _date_bounds(
            test, target_date_column
        )
        target_on_boundary = int(
            (
                model_ready["date"].lt(split_date)
                & model_ready[target_date_column].eq(split_date)
                & target_present
            ).sum()
        )
        audit_rows.append(
            {
                "lake": lake,
                "sensor": sensor,
                "horizon_days": horizon,
                "split_date": split_date.date().isoformat(),
                "observed_origin_rows": observed_rows,
                "feature_complete_origins": len(model_ready),
                "feature_incomplete_observed_origins": observed_rows
                - len(model_ready),
                "origins_with_exact_target": int(target_present.sum()),
                "origins_missing_exact_target": int((~target_present).sum()),
                "train_rows_before_purge": int(
                    (
                        target_present
                        & model_ready["date"].lt(split_date)
                    ).sum()
                ),
                "purged_boundary_rows": len(purged),
                "purged_target_on_split_date_rows": target_on_boundary,
                "train_rows_after_purge": len(train),
                "train_origin_start": train_origin_start,
                "train_origin_end": train_origin_end,
                "train_target_start": train_target_start,
                "train_target_end": train_target_end,
                "test_rows": len(test),
                "test_origin_start": test_origin_start,
                "test_origin_end": test_origin_end,
                "test_target_start": test_target_start,
                "test_target_end": test_target_end,
            }
        )

        eligible = model_ready.loc[target_present].sort_values("date")
        if not eligible.empty:
            sample_positions = sorted(
                {0, len(eligible) // 2, len(eligible) - 1}
            )
            for position in sample_positions:
                row = eligible.iloc[position]
                target_date = row[target_date_column]
                if (target_date - row["date"]).days != horizon:
                    raise AssertionError("Hand-check target date has wrong horizon")
                handchecks.append(
                    {
                        "lake": lake,
                        "sensor": sensor,
                        "horizon_days": horizon,
                        "origin_date": row["date"].date().isoformat(),
                        "target_date": target_date.date().isoformat(),
                        "actual_target": row[target_column],
                    }
                )

    return pd.DataFrame(audit_rows), pd.DataFrame(handchecks)


def _load_sources() -> dict[str, tuple[pd.DataFrame, str, list[str], str, pd.Timestamp]]:
    sammamish_path = EXTENSION_DIR / "feature_table_sammamish.csv"
    mendota_path = EXTENSION_DIR / "feature_table_mendota_ysi.csv"
    for path in (WASHINGTON_PATH, sammamish_path, mendota_path):
        if not path.exists():
            raise FileNotFoundError(f"Required Phase 3 input not found: {path}")

    washington = pd.read_csv(WASHINGTON_PATH, parse_dates=["date"])
    sammamish = pd.read_csv(sammamish_path, parse_dates=["date"]).rename(
        columns={
            "chlorophyll_ug_l": "chlorophyll",
            "water_temp_c": "water_temp",
        }
    )
    mendota = pd.read_csv(mendota_path, parse_dates=["date"])
    return {
        "Washington": (
            washington,
            "chlorophyll",
            SHARED_FEATURES,
            "buoy",
            WASHINGTON_SAMMAMISH_SPLIT,
        ),
        "Sammamish": (
            sammamish,
            "chlorophyll",
            SHARED_FEATURES,
            "profile buoy",
            WASHINGTON_SAMMAMISH_SPLIT,
        ),
        "Mendota": (
            mendota,
            "chlorophyll_rfu",
            MENDOTA_FEATURES,
            "YSI",
            MENDOTA_SPLIT,
        ),
    }


def main() -> None:
    audit_frames: list[pd.DataFrame] = []
    handcheck_frames: list[pd.DataFrame] = []
    for lake, (observed, value_column, features, sensor, split_date) in (
        _load_sources().items()
    ):
        model_ready = build_model_table(observed, value_column, features)
        if lake in ("Washington", "Sammamish"):
            expected_horizon_features = SHARED_FEATURES
            if features != expected_horizon_features:
                raise AssertionError("Washington/Sammamish feature schemas differ")
        output = EXTENSION_DIR / f"model_ready_{lake.lower()}_multi_horizon.csv"
        model_ready.to_csv(output, index=False, date_format="%Y-%m-%d")
        print(
            f"{lake} {sensor}: {len(model_ready)} feature-complete origins; "
            f"saved {output.name}"
        )
        audit, handchecks = audit_splits(
            lake, sensor, len(observed), model_ready, split_date
        )
        audit_frames.append(audit)
        handcheck_frames.append(handchecks)

    pd.concat(audit_frames, ignore_index=True).to_csv(
        EXTENSION_DIR / "phase3_split_target_audit.csv", index=False
    )
    pd.concat(handcheck_frames, ignore_index=True).to_csv(
        EXTENSION_DIR / "phase3_target_handchecks.csv", index=False
    )
    print("Phase 3 target and split audits saved to:", EXTENSION_DIR)


if __name__ == "__main__":
    main()
