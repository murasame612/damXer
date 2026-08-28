from __future__ import annotations

import unittest

import numpy as np
import pandas as pd

from scripts.build_causal_forecast_dataset import aggregate_family, fill_from_train


class CausalForecastDatasetTests(unittest.TestCase):
    def test_future_suffix_cannot_change_filled_input_prefix(self) -> None:
        values = pd.DataFrame(
            {
                "a": [np.nan, 1.0, np.nan, 2.0] * 15,
                "b": np.linspace(-2.0, 3.0, 60),
            }
        )
        changed = values.copy()
        changed.iloc[40:, :] = 1_000_000.0
        reference, _ = fill_from_train(values, 30)
        candidate, _ = fill_from_train(changed, 30)
        np.testing.assert_allclose(
            reference.iloc[:40].to_numpy(),
            candidate.iloc[:40].to_numpy(),
            rtol=0.0,
            atol=0.0,
        )

    def test_future_suffix_cannot_change_trailing_features(self) -> None:
        base = pd.DataFrame({"H_1": np.arange(100.0), "H_2": np.arange(100.0) * 2.0})
        changed = base.copy()
        changed.iloc[70:, :] = -1_000_000.0
        reference = aggregate_family(base, list(base.columns), "H")
        candidate = aggregate_family(changed, list(changed.columns), "H")
        np.testing.assert_allclose(
            reference.iloc[:70].to_numpy(),
            candidate.iloc[:70].to_numpy(),
            rtol=0.0,
            atol=0.0,
            equal_nan=True,
        )


if __name__ == "__main__":
    unittest.main()
