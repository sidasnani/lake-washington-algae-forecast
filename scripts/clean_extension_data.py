from __future__ import annotations

from pathlib import Path
import re

import pandas as pd


PROJECT_DIR = Path(__file__).resolve().parents[1]
RAW_DIR = PROJECT_DIR / "data" / "tem"
OUTPUT_DIR = PROJECT_DIR / "data" / "processed" / "extension"
MENDOTA_FILE = "ntl129_1_v16.csv"
EXCLUDED_MENDOTA_FLAGS = {"C", "E", "G", "H"}
MENDOTA_SENSORS = {
    "turner": (2006, 2019),
    "ysi": (2019, None),
}


def _find_column(columns: pd.Index, name: str) -> str:
    matches = [str(column) for column in columns if str(column).casefold() == name.casefold()]
    if len(matches) != 1:
        raise ValueError(f"Expected one {name!r} column; found {matches}")
    return matches[0]


def _find_prefixed_column(columns: pd.Index, prefix: str) -> str:
    matches = [
        str(column)
        for column in columns
        if str(column).casefold().startswith(prefix.casefold())
    ]
    if len(matches) != 1:
        raise ValueError(f"Expected one column beginning with {prefix!r}; found {matches}")
    return matches[0]


def _extract_quality(condition: pd.Series, parameter: str) -> pd.Series:
    pattern = rf"(?:^|;\s*){re.escape(parameter)}\s*\(([^)]+)\)"
    return (
        condition.astype("string")
        .str.extract(pattern, flags=re.IGNORECASE, expand=False)
        .str.strip()
    )


def load_sammamish_profiles(raw_dir: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    paths = sorted(raw_dir.glob("SammamishProfile*.txt"))
    if not paths:
        raise FileNotFoundError(f"No Sammamish profile files found in {raw_dir}")

    frames: list[pd.DataFrame] = []
    inventory: list[dict[str, object]] = []
    for path in paths:
        frame = pd.read_csv(
            path, sep="\t", encoding="utf-8-sig", low_memory=False
        )
        frame = frame.loc[
            :, ~frame.columns.astype(str).str.startswith("Unnamed")
        ].copy()
        exact_duplicate_rows = int(frame.duplicated().sum())

        date_col = _find_column(frame.columns, "Date")
        depth_col = _find_column(frame.columns, "Depth (m)")
        condition_col = _find_column(frame.columns, "End Check Condition")
        profile_col = _find_column(frame.columns, "Profile Number")
        provisional_col = _find_column(frame.columns, "Provisional")
        chlorophyll_col = _find_prefixed_column(frame.columns, "Chlorophyll")
        temperature_col = _find_prefixed_column(frame.columns, "Temperature")
        do_col = _find_prefixed_column(frame.columns, "DO Concentration")

        frame["timestamp"] = pd.to_datetime(
            frame[date_col],
            format="%m/%d/%Y %I:%M:%S %p",
            errors="coerce",
        )
        if frame["timestamp"].isna().any():
            raise ValueError(
                f"{path.name} has {int(frame['timestamp'].isna().sum())} "
                "unparseable timestamps"
            )

        frame["date"] = frame["timestamp"].dt.normalize()
        frame["depth_m"] = pd.to_numeric(frame[depth_col], errors="coerce")
        frame["chlorophyll_ug_l"] = pd.to_numeric(
            frame[chlorophyll_col], errors="coerce"
        )
        frame["water_temp_c"] = pd.to_numeric(frame[temperature_col], errors="coerce")
        frame["dissolved_oxygen_mg_l"] = pd.to_numeric(
            frame[do_col], errors="coerce"
        )
        frame["chlorophyll_quality"] = _extract_quality(
            frame[condition_col], "Chlorophyll"
        )
        frame["do_quality"] = _extract_quality(frame[condition_col], "DO")
        frame["temperature_quality"] = _extract_quality(
            frame[condition_col], "Temperature"
        )
        frame["profile_number"] = frame[profile_col]
        frame["provisional"] = frame[provisional_col].astype("string").str.strip()
        frame["source_file"] = path.name
        frame["source_row"] = range(len(frame))

        inventory.append(
            {
                "lake": "Sammamish",
                "sensor": "profile export",
                "source_file": path.name,
                "rows": len(frame),
                "first_date": frame["date"].min().date().isoformat(),
                "last_date": frame["date"].max().date().isoformat(),
                "unique_dates": int(frame["date"].nunique()),
                "profiles": int(frame["profile_number"].nunique()),
                "exact_duplicate_rows": exact_duplicate_rows,
            }
        )
        frames.append(frame)

    return pd.concat(frames, ignore_index=True), pd.DataFrame(inventory)


def select_sammamish_profiles(profiles: pd.DataFrame) -> pd.DataFrame:
    near_surface = profiles.loc[profiles["depth_m"].between(0.8, 1.2)].copy()
    eligible = near_surface.loc[
        near_surface["chlorophyll_quality"].eq("Good")
        & near_surface["chlorophyll_ug_l"].notna()
    ].copy()
    if eligible.empty:
        raise ValueError("No good-quality Sammamish chlorophyll readings at 0.8-1.2 m")

    eligible["distance_from_1m"] = (eligible["depth_m"] - 1.0).abs()
    selected = (
        eligible.sort_values(
            ["source_file", "profile_number", "distance_from_1m", "source_row"],
            kind="mergesort",
        )
        .drop_duplicates(["source_file", "profile_number"], keep="first")
        .copy()
    )
    return selected


def clean_sammamish(
    profiles: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    selected = select_sammamish_profiles(profiles)
    selected["do_good_mg_l"] = selected["dissolved_oxygen_mg_l"].where(
        selected["do_quality"].eq("Good")
    )
    daily = (
        selected.groupby("date", as_index=False)
        .agg(
            chlorophyll_ug_l=("chlorophyll_ug_l", "mean"),
            water_temp_c=("water_temp_c", "mean"),
            dissolved_oxygen_mg_l=("do_good_mg_l", "mean"),
            profile_count=("source_row", "size"),
            mean_depth_m=("depth_m", "mean"),
            provisional_profile_count=(
                "provisional",
                lambda values: int(values.str.casefold().eq("yes").sum()),
            ),
        )
        .sort_values("date")
        .reset_index(drop=True)
    )
    if daily["date"].duplicated().any():
        raise ValueError("Sammamish daily aggregation produced duplicate dates")

    shallow = profiles.loc[profiles["depth_m"].between(0.8, 1.2)]
    quality_audit: list[dict[str, object]] = []
    for field in ("chlorophyll_quality", "do_quality", "temperature_quality"):
        statuses = (
            shallow[field]
            .fillna("<missing>")
            .astype(str)
            .replace({"N/A": "not_assessed"})
        )
        for status, count in statuses.value_counts(dropna=False).items():
            quality_audit.append(
                {
                    "lake": "Sammamish",
                    "sensor": "profile export",
                    "field": field,
                    "status": status,
                    "near_surface_rows": int(count),
                    "selected_profiles": int(
                        selected[field]
                        .fillna("<missing>")
                        .astype(str)
                        .replace({"N/A": "not_assessed"})
                        .eq(status)
                        .sum()
                    ),
                }
            )

    provisional = shallow["provisional"].fillna("<missing>").astype(str)
    for status, count in provisional.value_counts(dropna=False).items():
        quality_audit.append(
            {
                "lake": "Sammamish",
                "sensor": "profile export",
                "field": "provisional",
                "status": status,
                "near_surface_rows": int(count),
                "selected_profiles": int(
                    selected["provisional"].fillna("<missing>").astype(str).eq(status).sum()
                ),
            }
        )

    quality_audit.append(
        {
            "lake": "Sammamish",
            "sensor": "profile export",
            "field": "selection",
            "status": "selected closest eligible reading to 1m per profile",
            "near_surface_rows": int(len(shallow)),
            "selected_profiles": int(len(selected)),
        }
    )
    for field in (
        "chlorophyll_ug_l",
        "water_temp_c",
        "dissolved_oxygen_mg_l",
    ):
        values = daily[field].dropna()
        quality_audit.append(
            {
                "lake": "Sammamish",
                "sensor": "profile export",
                "field": field,
                "status": "daily range",
                "near_surface_rows": int(len(values)),
                "selected_profiles": int(len(selected)),
                "minimum_value": float(values.min()) if not values.empty else pd.NA,
                "maximum_value": float(values.max()) if not values.empty else pd.NA,
            }
        )
    calendar_days = int((daily["date"].max() - daily["date"].min()).days + 1)
    quality_audit.append(
        {
            "lake": "Sammamish",
            "sensor": "profile export",
            "field": "daily_date_coverage",
            "status": "missing calendar days within observed span",
            "near_surface_rows": calendar_days,
            "selected_profiles": int(len(daily)),
            "minimum_value": calendar_days - int(len(daily)),
        }
    )
    return daily, pd.DataFrame(quality_audit)


def retain_unflagged_values(values: pd.Series, flags: pd.Series) -> pd.Series:
    normalized_flags = flags.fillna("").astype("string").str.strip().str.upper()
    unknown_flags = set(normalized_flags.loc[normalized_flags.ne("")].unique()) - (
        EXCLUDED_MENDOTA_FLAGS
    )
    if unknown_flags:
        raise ValueError(f"Unknown Mendota quality flags: {sorted(unknown_flags)}")

    numeric_values = pd.to_numeric(values, errors="coerce")
    return numeric_values.where(normalized_flags.eq(""))


def clean_mendota_sensor(
    source: pd.DataFrame, sensor: str
) -> tuple[pd.DataFrame, pd.DataFrame]:
    if sensor not in MENDOTA_SENSORS:
        raise ValueError(f"Unsupported Mendota sensor: {sensor}")

    start_year, end_year = MENDOTA_SENSORS[sensor]
    value_col = f"avg_chlor_rfu_{sensor}"
    flag_col = f"flag_avg_chlor_rfu_{sensor}"
    dates = pd.to_datetime(source["sampledate"], errors="coerce")
    if dates.isna().any():
        raise ValueError(f"Mendota source has {int(dates.isna().sum())} invalid dates")

    in_period = dates.dt.year.ge(start_year)
    if end_year is not None:
        in_period &= dates.dt.year.le(end_year)
    rows = source.loc[in_period].copy()
    rows["date"] = dates.loc[in_period].dt.normalize()
    if rows["date"].duplicated().any():
        raise ValueError(f"Mendota {sensor} period has duplicate dates")

    raw_values = pd.to_numeric(rows[value_col], errors="coerce")
    flags = rows[flag_col].fillna("").astype("string").str.strip().str.upper()
    cleaned_values = retain_unflagged_values(raw_values, flags)
    present = raw_values.notna()
    retained = cleaned_values.notna()

    statuses = pd.Series("missing_measurement", index=rows.index, dtype="string")
    statuses.loc[present & flags.ne("")] = flags.loc[present & flags.ne("")].map(
        lambda flag: f"excluded_{flag}"
    )
    statuses.loc[retained] = "retained"
    clean_daily = pd.DataFrame(
        {
            "date": rows["date"],
            "lake": "Mendota",
            "sensor": sensor,
            "depth_m": 0.5,
            "unit": "RFU",
            "chlorophyll_rfu": cleaned_values,
            "quality_flag": flags.mask(flags.eq(""), "unflagged"),
            "inclusion_status": statuses,
        }
    ).sort_values("date").reset_index(drop=True)

    audit: list[dict[str, object]] = []
    for flag in sorted(set(flags.unique()) | {""}):
        on_flag = flags.eq(flag)
        audit.append(
            {
                "lake": "Mendota",
                "sensor": sensor,
                "field": "chlorophyll_quality_flag",
                "status": flag or "unflagged",
                "source_rows": int(on_flag.sum()),
                "measurements_present": int((on_flag & present).sum()),
                "retained_measurements": int((on_flag & retained).sum()),
                "excluded_measurements": int(
                    (on_flag & present & flags.isin(EXCLUDED_MENDOTA_FLAGS)).sum()
                ),
            }
        )
    audit.extend(
        [
            {
                "lake": "Mendota",
                "sensor": sensor,
                "field": "summary",
                "status": "period",
                "source_rows": int(len(rows)),
                "measurements_present": int(present.sum()),
                "retained_measurements": int(retained.sum()),
                "excluded_measurements": int((present & ~retained).sum()),
            },
            {
                "lake": "Mendota",
                "sensor": sensor,
                "field": "summary",
                "status": "negative retained RFU",
                "source_rows": int(len(rows)),
                "measurements_present": int(present.sum()),
                "retained_measurements": int(
                    (retained & cleaned_values.lt(0)).sum()
                ),
                "excluded_measurements": 0,
            },
            {
                "lake": "Mendota",
                "sensor": sensor,
                "field": "chlorophyll_rfu",
                "status": "raw range",
                "source_rows": int(len(rows)),
                "measurements_present": int(present.sum()),
                "retained_measurements": int(retained.sum()),
                "excluded_measurements": int((present & ~retained).sum()),
                "minimum_value": (
                    float(raw_values.min()) if present.any() else pd.NA
                ),
                "maximum_value": (
                    float(raw_values.max()) if present.any() else pd.NA
                ),
            },
            {
                "lake": "Mendota",
                "sensor": sensor,
                "field": "chlorophyll_rfu",
                "status": "retained range",
                "source_rows": int(len(rows)),
                "measurements_present": int(present.sum()),
                "retained_measurements": int(retained.sum()),
                "excluded_measurements": int((present & ~retained).sum()),
                "minimum_value": (
                    float(cleaned_values.min()) if retained.any() else pd.NA
                ),
                "maximum_value": (
                    float(cleaned_values.max()) if retained.any() else pd.NA
                ),
            },
        ]
    )
    return clean_daily, pd.DataFrame(audit)


def _mendota_inventory(source: pd.DataFrame) -> pd.DataFrame:
    dates = pd.to_datetime(source["sampledate"], errors="coerce")
    if dates.isna().any():
        raise ValueError(f"Mendota source has {int(dates.isna().sum())} invalid dates")
    return pd.DataFrame(
        [
            {
                "lake": "Mendota",
                "sensor": "Turner and YSI (kept separate)",
                "source_file": MENDOTA_FILE,
                "rows": len(source),
                "first_date": dates.min().date().isoformat(),
                "last_date": dates.max().date().isoformat(),
                "unique_dates": int(dates.nunique()),
                "profiles": pd.NA,
                "exact_duplicate_rows": int(source.duplicated().sum()),
            }
        ]
    )


def main() -> None:
    profiles, inventory = load_sammamish_profiles(RAW_DIR)
    sammamish_daily, sammamish_quality_audit = clean_sammamish(profiles)
    mendota_path = RAW_DIR / MENDOTA_FILE
    if not mendota_path.exists():
        raise FileNotFoundError(f"Mendota source file not found: {mendota_path}")
    mendota = pd.read_csv(mendota_path, low_memory=False)

    outputs: dict[str, pd.DataFrame] = {
        "clean_daily_sammamish.csv": sammamish_daily,
    }
    audits = [sammamish_quality_audit]
    for sensor in MENDOTA_SENSORS:
        clean_daily, sensor_audit = clean_mendota_sensor(mendota, sensor)
        outputs[f"clean_daily_mendota_{sensor}.csv"] = clean_daily
        audits.append(sensor_audit)

    inventory = pd.concat(
        [inventory, _mendota_inventory(mendota)], ignore_index=True
    )
    quality_audit = pd.concat(audits, ignore_index=True, sort=False)
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    for filename, frame in outputs.items():
        frame.to_csv(OUTPUT_DIR / filename, index=False, date_format="%Y-%m-%d")
    inventory.to_csv(OUTPUT_DIR / "extension_source_inventory.csv", index=False)
    quality_audit.to_csv(
        OUTPUT_DIR / "extension_quality_audit.csv", index=False
    )

    print("Wrote derived extension data to:", OUTPUT_DIR)
    for filename, frame in outputs.items():
        print(f"{filename}: {len(frame)} rows")
    print("Mendota flag and Sammamish quality audits saved.")


if __name__ == "__main__":
    main()
