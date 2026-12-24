import unittest

import pandas as pd

from scripts.clean_extension_data import (
    clean_sammamish,
    clean_mendota_sensor,
    retain_unflagged_values,
    select_sammamish_profiles,
)


class SammamishSelectionTests(unittest.TestCase):
    def test_selects_closest_good_shallow_reading_per_profile(self) -> None:
        profiles = pd.DataFrame(
            [
                {
                    "source_file": "year-a.txt",
                    "source_row": 0,
                    "profile_number": 10,
                    "date": pd.Timestamp("2024-06-01"),
                    "depth_m": 0.9,
                    "chlorophyll_quality": "Good",
                    "chlorophyll_ug_l": 1.0,
                },
                {
                    "source_file": "year-a.txt",
                    "source_row": 1,
                    "profile_number": 10,
                    "date": pd.Timestamp("2024-06-01"),
                    "depth_m": 1.02,
                    "chlorophyll_quality": "Good",
                    "chlorophyll_ug_l": 2.0,
                },
                {
                    "source_file": "year-a.txt",
                    "source_row": 2,
                    "profile_number": 11,
                    "date": pd.Timestamp("2024-06-01"),
                    "depth_m": 1.0,
                    "chlorophyll_quality": "Poor",
                    "chlorophyll_ug_l": 99.0,
                },
                {
                    "source_file": "year-b.txt",
                    "source_row": 3,
                    "profile_number": 10,
                    "date": pd.Timestamp("2024-06-02"),
                    "depth_m": 1.0,
                    "chlorophyll_quality": "Good",
                    "chlorophyll_ug_l": 3.0,
                },
            ]
        )

        selected = select_sammamish_profiles(profiles)

        self.assertEqual(selected["chlorophyll_ug_l"].tolist(), [2.0, 3.0])
        self.assertEqual(selected["source_file"].tolist(), ["year-a.txt", "year-b.txt"])

    def test_daily_table_preserves_missing_dates(self) -> None:
        profiles = pd.DataFrame(
            [
                {
                    "source_file": "year-a.txt",
                    "source_row": 0,
                    "profile_number": 10,
                    "date": pd.Timestamp("2024-06-01"),
                    "depth_m": 1.0,
                    "chlorophyll_quality": "Good",
                    "chlorophyll_ug_l": 1.0,
                    "water_temp_c": 20.0,
                    "dissolved_oxygen_mg_l": 8.0,
                    "do_quality": "Fair",
                    "temperature_quality": "N/A",
                    "provisional": "No",
                },
                {
                    "source_file": "year-a.txt",
                    "source_row": 1,
                    "profile_number": 11,
                    "date": pd.Timestamp("2024-06-03"),
                    "depth_m": 1.0,
                    "chlorophyll_quality": "Good",
                    "chlorophyll_ug_l": 3.0,
                    "water_temp_c": 22.0,
                    "dissolved_oxygen_mg_l": 7.0,
                    "do_quality": "Good",
                    "temperature_quality": "N/A",
                    "provisional": "No",
                },
            ]
        )

        daily, audit = clean_sammamish(profiles)

        self.assertEqual(
            daily["date"].tolist(),
            [pd.Timestamp("2024-06-01"), pd.Timestamp("2024-06-03")],
        )
        self.assertTrue(pd.isna(daily.loc[0, "dissolved_oxygen_mg_l"]))
        self.assertEqual(
            audit.loc[
                audit["field"].eq("daily_date_coverage"), "minimum_value"
            ].iloc[0],
            1,
        )


class MendotaFilteringTests(unittest.TestCase):
    def test_only_blank_flags_are_retained(self) -> None:
        values = pd.Series([1.0, 2.0, 3.0, 4.0, 5.0, None])
        flags = pd.Series(["", "C", "E", "G", "H", ""])

        retained = retain_unflagged_values(values, flags)

        self.assertEqual(retained.iloc[0], 1.0)
        self.assertTrue(retained.iloc[1:].isna().all())

    def test_unknown_flag_fails_instead_of_being_treated_as_good(self) -> None:
        with self.assertRaisesRegex(ValueError, "Unknown Mendota quality flags"):
            retain_unflagged_values(pd.Series([1.0]), pd.Series(["X"]))

    def test_turner_and_ysi_periods_remain_separate(self) -> None:
        source = pd.DataFrame(
            {
                "sampledate": ["2018-12-31", "2019-01-01", "2020-01-01"],
                "avg_chlor_rfu_turner": [10.0, 11.0, 12.0],
                "flag_avg_chlor_rfu_turner": ["", "", ""],
                "avg_chlor_rfu_ysi": [20.0, 21.0, 22.0],
                "flag_avg_chlor_rfu_ysi": ["", "", ""],
            }
        )

        turner, _ = clean_mendota_sensor(source, "turner")
        ysi, _ = clean_mendota_sensor(source, "ysi")

        self.assertEqual(turner["date"].dt.year.tolist(), [2018, 2019])
        self.assertEqual(ysi["date"].dt.year.tolist(), [2019, 2020])
        self.assertEqual(turner["chlorophyll_rfu"].tolist(), [10.0, 11.0])
        self.assertEqual(ysi["chlorophyll_rfu"].tolist(), [21.0, 22.0])


if __name__ == "__main__":
    unittest.main()
