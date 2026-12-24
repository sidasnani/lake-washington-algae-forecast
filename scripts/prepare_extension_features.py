from __future__ import annotations

from pathlib import Path

import pandas as pd


PROJECT_DIR = Path(__file__).resolve().parents[1]
EXTENSION_DIR = PROJECT_DIR / "data" / "processed" / "extension"
NOAA_PATH = PROJECT_DIR / "data" / "noaa" / "USW00024233.csv"
WASHINGTON_PATH = PROJECT_DIR / "data" / "clean_daily.csv"
NOAA_STATION = "USW00024233"
NOAA_STATION_NAME = "SEATTLE TACOMA AIRPORT, WA US"
NOAA_FIELDS = {
    "TMAX": "tmax_c",
    "TMIN": "tmin_c",
    "PRCP": "rain_mm",
    "AWND": "wind_m_s",
}


def prepare_noaa_weather(
    source: pd.DataFrame, start_date: pd.Timestamp, end_date: pd.Timestamp
) -> tuple[pd.DataFrame, pd.DataFrame]:
    required = {
        "STATION",
        "NAME",
        "DATE",
        *NOAA_FIELDS,
        *(f"{column}_ATTRIBUTES" for column in NOAA_FIELDS),
    }
    missing = required - set(source.columns)
    if missing:
        raise ValueError(f"NOAA source is missing columns: {sorted(missing)}")
    if not source["STATION"].astype(str).eq(NOAA_STATION).all():
        raise ValueError(f"Expected only NOAA station {NOAA_STATION}")
    if source["NAME"].dropna().nunique() != 1:
        raise ValueError("Expected one consistent NOAA station name")
    station_name = source["NAME"].dropna().iloc[0]
    if station_name != NOAA_STATION_NAME:
        raise ValueError(f"Unexpected NOAA station name: {station_name}")

    source = source.copy()
    source["date"] = pd.to_datetime(source["DATE"], errors="coerce").dt.normalize()
    if source["date"].isna().any():
        raise ValueError(f"NOAA source has {int(source['date'].isna().sum())} invalid dates")
    if source["date"].duplicated().any():
        raise ValueError("NOAA source has duplicate station-day rows")

    weather_start = start_date - pd.Timedelta(days=1)
    window = source.loc[source["date"].between(weather_start, end_date)].copy()
    for column in NOAA_FIELDS:
        attribute_parts = (
            window[f"{column}_ATTRIBUTES"]
            .fillna("")
            .astype(str)
            .str.split(",", n=3, expand=True)
        )
        quality_flag = attribute_parts[1].fillna("").str.strip()
        if quality_flag.ne("").any():
            raise ValueError(
                f"NOAA {column} has quality flags in the Sammamish date window"
            )

    weather_values = pd.DataFrame({"date": window["date"]})
    sentinel_counts: dict[str, int] = {}
    for raw_column, clean_column in NOAA_FIELDS.items():
        values = pd.to_numeric(window[raw_column], errors="coerce")
        sentinel_counts[raw_column] = int(values.eq(-9999).sum())
        weather_values[clean_column] = values.mask(values.eq(-9999)) / 10
    weather_values["rain_trace_reported"] = (
        window["PRCP_ATTRIBUTES"]
        .fillna("")
        .astype(str)
        .str.split(",", n=3)
        .str[0]
        .eq("T")
    )

    weather_columns = list(NOAA_FIELDS.values())
    calendar = pd.date_range(weather_start, end_date, freq="D", name="date")
    weather = weather_values.set_index("date").reindex(calendar)
    weather["rain_trace_reported"] = (
        weather["rain_trace_reported"].fillna(False).astype(bool)
    )
    missing_before = weather.loc[start_date:end_date, weather_columns].isna().sum()
    filled_counts: dict[str, int] = {}
    for column in weather_columns:
        fill_flag = f"{column}_filled_from_previous_day"
        weather[fill_flag] = (
            weather[column].isna() & weather[column].shift(1).notna()
        )
        filled_counts[column] = int(
            weather.loc[start_date:end_date, fill_flag].sum()
        )
        weather[column] = weather[column].ffill(limit=1)
    weather = weather.loc[start_date:end_date].reset_index()

    audit_rows: list[dict[str, object]] = [
        {
            "metric": "station",
            "field": NOAA_STATION,
            "value": station_name,
            "notes": "Sea-Tac proxy used by the existing Washington pipeline.",
        },
        {
            "metric": "source_first_date",
            "field": "DATE",
            "value": source["date"].min().date().isoformat(),
            "notes": "",
        },
        {
            "metric": "source_last_date",
            "field": "DATE",
            "value": source["date"].max().date().isoformat(),
            "notes": "",
        },
        {
            "metric": "join_start_date",
            "field": "date",
            "value": start_date.date().isoformat(),
            "notes": "",
        },
        {
            "metric": "join_end_date",
            "field": "date",
            "value": end_date.date().isoformat(),
            "notes": "",
        },
    ]
    for raw_column, clean_column in NOAA_FIELDS.items():
        audit_rows.extend(
            [
                {
                    "metric": "missing_before_fill",
                    "field": clean_column,
                    "value": int(missing_before[clean_column]),
                    "notes": "Full calendar span, including dates without lake samples.",
                },
                {
                    "metric": "filled_from_previous_day",
                    "field": clean_column,
                    "value": filled_counts[clean_column],
                    "notes": "Maximum one consecutive calendar day; full calendar span.",
                },
                {
                    "metric": "missing_after_fill",
                    "field": clean_column,
                    "value": int(weather[clean_column].isna().sum()),
                    "notes": "Full calendar span, including dates without lake samples.",
                },
                {
                    "metric": "sentinel_count",
                    "field": raw_column,
                    "value": sentinel_counts[raw_column],
                    "notes": "GHCN-Daily -9999 sentinel treated as missing.",
                },
            ]
        )
    return weather, pd.DataFrame(audit_rows)


def join_sammamish_weather(
    daily: pd.DataFrame, weather: pd.DataFrame
) -> pd.DataFrame:
    if daily["date"].duplicated().any():
        raise ValueError("Sammamish daily table has duplicate dates")
    if weather["date"].duplicated().any():
        raise ValueError("Prepared NOAA weather table has duplicate dates")
    joined = daily.merge(weather, on="date", how="left", validate="one_to_one")
    joined.insert(1, "lake", "Sammamish")
    joined["month"] = joined["date"].dt.month
    joined["day_of_year"] = joined["date"].dt.day_of_year
    if len(joined) != len(daily):
        raise ValueError("Weather join changed the number of Sammamish observations")
    if not joined["chlorophyll_ug_l"].equals(daily["chlorophyll_ug_l"]):
        raise ValueError("Weather join changed Sammamish chlorophyll values")
    return joined.sort_values("date").reset_index(drop=True)


def prepare_mendota_features(daily: pd.DataFrame) -> pd.DataFrame:
    if not daily["sensor"].eq("ysi").all():
        raise ValueError("Mendota feature table must contain only YSI measurements")
    if not daily["unit"].eq("RFU").all():
        raise ValueError("Mendota YSI measurements must remain in RFU")
    result = daily.copy()
    result["month"] = result["date"].dt.month
    result["day_of_year"] = result["date"].dt.day_of_year
    return result


def build_feature_dictionary() -> pd.DataFrame:
    rows = [
        {
            "field": "date",
            "lakes": "Washington; Sammamish; Mendota",
            "units": "calendar date",
            "source": "observed date",
            "role": "forecast origin",
            "status": "included",
            "notes": "Lake observations are not filled onto unobserved dates.",
        },
        {
            "field": "lake",
            "lakes": "Washington; Sammamish; Mendota",
            "units": "label",
            "source": "study metadata",
            "role": "lake identifier",
            "status": "included",
            "notes": "Keeps lake-specific series explicit; it is not a measurement.",
        },
        {
            "field": "chlorophyll_ug_l",
            "lakes": "Sammamish",
            "units": "ug/L",
            "source": "Sammamish profile export; accepted chlorophyll readings",
            "role": "target and past-only predictor",
            "status": "included",
            "notes": "0.8-1.2 m; closest accepted reading to 1.0 m per profile.",
        },
        {
            "field": "chlorophyll",
            "lakes": "Washington",
            "units": "ug/L",
            "source": "data/clean_daily.csv",
            "role": "target and past-only predictor",
            "status": "existing reference",
            "notes": "Existing Washington cleaned table.",
        },
        {
            "field": "chlorophyll_rfu",
            "lakes": "Mendota",
            "units": "RFU",
            "source": "YSI at 0.5 m",
            "role": "target and past-only predictor",
            "status": "included",
            "notes": "Blank chlorophyll flags retained; flagged observations have null values.",
        },
        {
            "field": "lake; sensor; depth_m; unit; quality_flag; inclusion_status",
            "lakes": "Mendota",
            "units": "labels; labels; m; RFU; flag code; status",
            "source": "cleaned YSI daily series",
            "role": "sensor and quality metadata",
            "status": "included in table; not predictors",
            "notes": "YSI and Turner remain separate; C/E/G/H values are excluded.",
        },
        {
            "field": "water_temp_c (Sammamish); water_temp (Washington)",
            "lakes": "Washington; Sammamish",
            "units": "degrees C",
            "source": "buoy/profile data",
            "role": "candidate predictor",
            "status": "included",
            "notes": "Mendota temperature excluded pending verified units and quality metadata.",
        },
        {
            "field": "dissolved_oxygen_mg_l",
            "lakes": "Washington; Sammamish",
            "units": "mg/L",
            "source": "buoy/profile data",
            "role": "lake measurement",
            "status": "available; not in shared core",
            "notes": "Sammamish daily value uses only profiles with DO quality Good.",
        },
        {
            "field": "profile_count; mean_depth_m; provisional_profile_count",
            "lakes": "Sammamish",
            "units": "count; m; count",
            "source": "selected Sammamish profiles",
            "role": "aggregation and audit metadata",
            "status": "included in table; not shared predictors",
            "notes": "Provisional profiles are counted but not included in selected chlorophyll.",
        },
        {
            "field": "tmax_c",
            "lakes": "Washington; Sammamish",
            "units": "degrees C",
            "source": f"NOAA GHCN-Daily {NOAA_STATION}, TMAX / 10",
            "role": "weather predictor",
            "status": "included",
            "notes": "Sea-Tac is a proxy for both lakes; same-date observed value.",
        },
        {
            "field": "tmin_c",
            "lakes": "Washington; Sammamish",
            "units": "degrees C",
            "source": f"NOAA GHCN-Daily {NOAA_STATION}, TMIN / 10",
            "role": "weather predictor",
            "status": "included",
            "notes": "Sea-Tac is a proxy for both lakes; same-date observed value.",
        },
        {
            "field": "rain_mm",
            "lakes": "Washington; Sammamish",
            "units": "mm",
            "source": f"NOAA GHCN-Daily {NOAA_STATION}, PRCP / 10",
            "role": "weather predictor",
            "status": "included",
            "notes": "Trace precipitation marker kept separately.",
        },
        {
            "field": "wind_m_s",
            "lakes": "Washington; Sammamish",
            "units": "m/s",
            "source": f"NOAA GHCN-Daily {NOAA_STATION}, AWND / 10",
            "role": "weather predictor",
            "status": "included",
            "notes": "Sea-Tac is a proxy for both lakes; same-date observed value.",
        },
        {
            "field": "rain_trace_reported",
            "lakes": "Washington; Sammamish",
            "units": "boolean",
            "source": f"NOAA GHCN-Daily {NOAA_STATION}, PRCP_ATTRIBUTES",
            "role": "weather quality/context",
            "status": "included",
            "notes": "True when the source marks trace precipitation; missing source attributes are false to match Washington.",
        },
        {
            "field": "weather_*_filled_from_previous_day",
            "lakes": "Washington; Sammamish",
            "units": "boolean",
            "source": "one-day forward fill on reindexed calendar",
            "role": "weather imputation audit",
            "status": "included",
            "notes": "A fill flag is true only where a missing value used the prior calendar day.",
        },
        {
            "field": "month; day_of_year",
            "lakes": "Washington; Sammamish; Mendota",
            "units": "integer",
            "source": "derived from observed date",
            "role": "calendar predictor",
            "status": "included",
            "notes": "Contains no future measurement information.",
        },
        {
            "field": "Mendota in-file weather and PAR columns",
            "lakes": "Mendota",
            "units": "unverified",
            "source": "ntl129_1_v16.csv",
            "role": "candidate predictor",
            "status": "excluded pending metadata",
            "notes": "No Mendota weather features or external precipitation are included in this pass.",
        },
    ]
    return pd.DataFrame(rows)


def main() -> None:
    sammamish_path = EXTENSION_DIR / "clean_daily_sammamish.csv"
    mendota_path = EXTENSION_DIR / "clean_daily_mendota_ysi.csv"
    if not sammamish_path.exists():
        raise FileNotFoundError(f"Sammamish cleaned table not found: {sammamish_path}")
    if not mendota_path.exists():
        raise FileNotFoundError(f"Mendota YSI cleaned table not found: {mendota_path}")
    if not NOAA_PATH.exists():
        raise FileNotFoundError(f"NOAA source file not found: {NOAA_PATH}")
    if not WASHINGTON_PATH.exists():
        raise FileNotFoundError(f"Washington reference table not found: {WASHINGTON_PATH}")

    sammamish = pd.read_csv(sammamish_path, parse_dates=["date"])
    mendota = pd.read_csv(mendota_path, parse_dates=["date"])
    noaa = pd.read_csv(NOAA_PATH, low_memory=False)
    weather, weather_audit = prepare_noaa_weather(
        noaa, sammamish["date"].min(), sammamish["date"].max()
    )
    sammamish_features = join_sammamish_weather(sammamish, weather)
    mendota_features = prepare_mendota_features(mendota)
    observation_weather_audit: list[dict[str, object]] = []
    for column in NOAA_FIELDS.values():
        fill_flag = f"{column}_filled_from_previous_day"
        observation_weather_audit.extend(
            [
                {
                    "metric": "filled_on_sammamish_observation_dates",
                    "field": column,
                    "value": int(sammamish_features[fill_flag].sum()),
                    "notes": "Counts matched lake-observation dates only.",
                },
                {
                    "metric": "missing_on_sammamish_observation_dates",
                    "field": column,
                    "value": int(sammamish_features[column].isna().sum()),
                    "notes": "Counts matched lake-observation dates only.",
                },
            ]
        )
    weather_audit = pd.concat(
        [weather_audit, pd.DataFrame(observation_weather_audit)],
        ignore_index=True,
    )

    washington = pd.read_csv(WASHINGTON_PATH, parse_dates=["date"])
    required_washington_fields = {
        "date",
        "chlorophyll",
        "water_temp",
        "tmax_c",
        "tmin_c",
        "rain_mm",
        "wind_m_s",
    }
    missing_washington_fields = required_washington_fields - set(washington.columns)
    if missing_washington_fields:
        raise ValueError(
            "Washington reference table is missing fields: "
            f"{sorted(missing_washington_fields)}"
        )
    weather_audit = pd.concat(
        [
            weather_audit,
            pd.DataFrame(
                [
                    {
                        "metric": "washington_reference_rows",
                        "field": "data/clean_daily.csv",
                        "value": len(washington),
                        "notes": "Existing NOAA-joined Washington table; not rewritten.",
                    }
                ]
            ),
        ],
        ignore_index=True,
    )

    sammamish_features.to_csv(
        EXTENSION_DIR / "feature_table_sammamish.csv",
        index=False,
        date_format="%Y-%m-%d",
    )
    mendota_features.to_csv(
        EXTENSION_DIR / "feature_table_mendota_ysi.csv",
        index=False,
        date_format="%Y-%m-%d",
    )
    weather_audit.to_csv(
        EXTENSION_DIR / "extension_weather_join_audit.csv", index=False
    )
    build_feature_dictionary().to_csv(
        EXTENSION_DIR / "extension_feature_dictionary.csv", index=False
    )
    print("Sammamish feature rows:", len(sammamish_features))
    print("Mendota YSI feature rows:", len(mendota_features))
    print("Feature tables and weather audit saved to:", EXTENSION_DIR)


if __name__ == "__main__":
    main()
