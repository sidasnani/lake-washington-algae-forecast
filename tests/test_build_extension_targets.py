import unittest

import pandas as pd

from scripts.build_extension_targets import exact_future_values, split_horizon


class ExactTargetTests(unittest.TestCase):
    def test_missing_calendar_target_is_not_replaced_by_next_observation(self) -> None:
        observations = pd.Series(
            [1.0, 4.0],
            index=pd.to_datetime(["2024-01-01", "2024-01-04"]),
        )
        origins = pd.DatetimeIndex(["2024-01-01"])

        one_day = exact_future_values(observations, origins, 1)
        three_day = exact_future_values(observations, origins, 3)

        self.assertTrue(pd.isna(one_day.iloc[0]))
        self.assertEqual(three_day.iloc[0], 4.0)


class SplitBoundaryTests(unittest.TestCase):
    def test_training_label_on_test_start_is_purged(self) -> None:
        split_date = pd.Timestamp("2025-09-28")
        rows = pd.DataFrame(
            {
                "date": pd.to_datetime(
                    ["2025-09-26", "2025-09-27", "2025-09-28"]
                ),
                "target_date_1d": pd.to_datetime(
                    ["2025-09-27", "2025-09-28", "2025-09-29"]
                ),
                "target_1d": [1.0, 2.0, 3.0],
            }
        )

        train, test, purged = split_horizon(rows, 1, split_date)

        self.assertEqual(train["date"].tolist(), [pd.Timestamp("2025-09-26")])
        self.assertEqual(test["date"].tolist(), [pd.Timestamp("2025-09-28")])
        self.assertEqual(purged["date"].tolist(), [pd.Timestamp("2025-09-27")])
        self.assertTrue(train["target_date_1d"].lt(split_date).all())


if __name__ == "__main__":
    unittest.main()
