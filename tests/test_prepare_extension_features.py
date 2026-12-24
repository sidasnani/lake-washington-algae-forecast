import unittest

import pandas as pd

from scripts.prepare_extension_features import (
    join_sammamish_weather,
    prepare_noaa_weather,
)


class WeatherPreparationTests(unittest.TestCase):
    def test_fills_only_one_missing_calendar_day(self) -> None:
        source = pd.DataFrame(
            {
                "STATION": ["USW00024233"] * 4,
                "NAME": ["SEATTLE TACOMA AIRPORT, WA US"] * 4,
                "DATE": [
                    "2026-01-01",
                    "2026-01-02",
                    "2026-01-03",
                    "2026-01-04",
                ],
                "TMAX": [100, -9999, -9999, 200],
                "TMIN": [50, -9999, -9999, 100],
                "PRCP": [0, -9999, -9999, 20],
                "AWND": [10, -9999, -9999, 30],
                "TMAX_ATTRIBUTES": [",,X,2400"] * 4,
                "TMIN_ATTRIBUTES": [",,X,2400"] * 4,
                "PRCP_ATTRIBUTES": [",,X,2400"] * 4,
                "AWND_ATTRIBUTES": [",,X,2400"] * 4,
            }
        )

        weather, audit = prepare_noaa_weather(
            source, pd.Timestamp("2026-01-01"), pd.Timestamp("2026-01-04")
        )

        self.assertEqual(weather.loc[1, "tmax_c"], 10.0)
        self.assertTrue(weather.loc[1, "tmax_c_filled_from_previous_day"])
        self.assertTrue(pd.isna(weather.loc[2, "tmax_c"]))
        self.assertFalse(weather.loc[2, "tmax_c_filled_from_previous_day"])
        filled = audit.loc[
            audit["metric"].eq("filled_from_previous_day")
            & audit["field"].eq("tmax_c"),
            "value",
        ].iloc[0]
        self.assertEqual(filled, 1)

    def test_join_preserves_observations_and_never_fills_chlorophyll(self) -> None:
        daily = pd.DataFrame(
            {
                "date": pd.to_datetime(["2026-01-01", "2026-01-03"]),
                "chlorophyll_ug_l": [1.0, None],
                "water_temp_c": [10.0, 11.0],
            }
        )
        weather = pd.DataFrame(
            {
                "date": pd.date_range("2026-01-01", "2026-01-03", freq="D"),
                "tmax_c": [12.0, 13.0, 14.0],
            }
        )

        joined = join_sammamish_weather(daily, weather)

        self.assertEqual(len(joined), len(daily))
        self.assertEqual(joined["date"].tolist(), daily["date"].tolist())
        self.assertTrue(pd.isna(joined.loc[1, "chlorophyll_ug_l"]))


if __name__ == "__main__":
    unittest.main()
