import unittest

import pandas as pd

from scripts.run_extension_threshold_comparison import (
    threshold_options,
    training_quantile_threshold,
)


class ThresholdComparisonTests(unittest.TestCase):
    def test_training_q85_threshold_uses_only_available_training_targets(self) -> None:
        threshold = training_quantile_threshold(
            pd.Series([1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0])
        )

        self.assertAlmostEqual(threshold, 8.65)

    def test_mendota_reports_q85_without_a_cross_unit_fixed_cutoff(self) -> None:
        options = threshold_options("Mendota", pd.Series([1.0, 2.0, 3.0]))

        self.assertEqual(len(options), 1)
        self.assertEqual(options[0]["threshold_type"], "lake_training_target_q85")
        self.assertEqual(options[0]["threshold"], 2.7)
        self.assertEqual(options[0]["threshold_training_lake"], "Mendota")

    def test_washington_reports_both_fixed_and_training_thresholds(self) -> None:
        options = threshold_options("Washington", pd.Series([1.0, 2.0, 3.0]))

        self.assertEqual(
            [option["threshold_type"] for option in options],
            ["fixed_project_cutoff", "lake_training_target_q85"],
        )
        self.assertEqual(options[0]["threshold"], 2.36)

    def test_empty_training_targets_are_rejected(self) -> None:
        with self.assertRaises(ValueError):
            training_quantile_threshold(pd.Series(dtype=float))


if __name__ == "__main__":
    unittest.main()
