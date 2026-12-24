import unittest

import pandas as pd

from scripts.run_extension_benchmarks import (
    classification_metrics,
    seasonal_baseline_test_rows,
    threshold_from_training,
)


class BenchmarkMetricTests(unittest.TestCase):
    def test_classification_metrics_count_false_alarms_and_misses(self) -> None:
        actual = pd.Series([0.0, 3.0, 4.0, 0.0])
        predicted = pd.Series([3.0, 3.0, 0.0, 0.0])

        metrics = classification_metrics(actual, predicted, threshold=2.0)

        self.assertEqual(metrics["true_positive"], 1)
        self.assertEqual(metrics["false_positive"], 1)
        self.assertEqual(metrics["false_negative"], 1)
        self.assertEqual(metrics["true_negative"], 1)
        self.assertEqual(metrics["missed_above_cutoff_days"], 1)
        self.assertEqual(metrics["false_alarms_per_100_test_days"], 25.0)

    def test_mendota_threshold_uses_training_values_only(self) -> None:
        threshold, source = threshold_from_training(
            "mendota", pd.Series([0.0, 1.0, 2.0, 3.0])
        )

        self.assertEqual(threshold, 2.55)
        self.assertEqual(source, "training_target_85th_percentile")

    def test_washington_cutoff_is_fixed_and_unit_specific(self) -> None:
        threshold, source = threshold_from_training(
            "washington", pd.Series([0.0, 1.0, 8.0])
        )

        self.assertEqual(threshold, 2.36)
        self.assertEqual(source, "fixed_project_cutoff")

    def test_seasonal_baseline_excludes_test_months_missing_from_training(self) -> None:
        train = pd.DataFrame(
            {
                "date": pd.to_datetime(["2023-04-01", "2023-04-02"]),
                "target_1d": [2.0, 4.0],
            }
        )
        test = pd.DataFrame(
            {
                "date": pd.to_datetime(["2024-03-31", "2024-04-01"]),
                "target_1d": [3.0, 5.0],
            }
        )

        common_test, predictions, excluded_rows = seasonal_baseline_test_rows(
            train, test, "target_1d"
        )

        self.assertEqual(common_test["date"].tolist(), [pd.Timestamp("2024-04-01")])
        self.assertEqual(predictions.tolist(), [3.0])
        self.assertEqual(excluded_rows, 1)


if __name__ == "__main__":
    unittest.main()
