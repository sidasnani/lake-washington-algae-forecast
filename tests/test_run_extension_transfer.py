import unittest

import pandas as pd

from scripts.build_extension_targets import (
    SHARED_FEATURES,
    WASHINGTON_SAMMAMISH_SPLIT,
)
from scripts.run_extension_transfer import prepare_transfer_splits


class TransferSplitTests(unittest.TestCase):
    def test_pooled_training_inputs_exclude_sammamish_holdout_dates(self) -> None:
        dates = pd.date_range("2025-09-20", "2025-10-03", freq="D")
        model_ready = pd.DataFrame(
            {
                "date": dates,
                "target_date_1d": dates + pd.Timedelta(days=1),
                "target_1d": range(len(dates)),
                **{feature: range(len(dates)) for feature in SHARED_FEATURES},
            }
        )

        washington_train, sammamish_train, sammamish_test = (
            prepare_transfer_splits(model_ready, model_ready, horizon=1)
        )

        self.assertTrue(
            washington_train["target_date_1d"]
            .lt(WASHINGTON_SAMMAMISH_SPLIT)
            .all()
        )
        self.assertTrue(
            sammamish_train["target_date_1d"]
            .lt(WASHINGTON_SAMMAMISH_SPLIT)
            .all()
        )
        self.assertTrue(
            sammamish_test["date"].ge(WASHINGTON_SAMMAMISH_SPLIT).all()
        )
        self.assertEqual(sammamish_train["date"].max(), pd.Timestamp("2025-09-26"))
        self.assertEqual(sammamish_test["date"].min(), WASHINGTON_SAMMAMISH_SPLIT)


if __name__ == "__main__":
    unittest.main()
