import unittest

import numpy as np
import pandas as pd

from scripts.build_causal_smoothed_targets import (
    add_fixed_lag_guards,
    causal_median_savgol,
    centred_median_savgol,
)


class CausalSmoothedTargetTests(unittest.TestCase):
    def test_suffix_change_cannot_change_causal_prefix(self):
        values = np.column_stack(
            [np.arange(1.0, 61.0), np.linspace(-3.0, 8.0, 60)]
        )
        changed = values.copy()
        changed[40:, :] = 1_000_000.0
        first = causal_median_savgol(values, 5, 9, 3)
        second = causal_median_savgol(changed, 5, 9, 3)
        np.testing.assert_allclose(first[:40], second[:40], rtol=0.0, atol=0.0)

    def test_causal_filter_preserves_constant_signal(self):
        values = np.full((40, 3), 7.25, dtype=np.float64)
        filtered = causal_median_savgol(values, 5, 9, 3)
        np.testing.assert_allclose(filtered, values, rtol=0.0, atol=1e-12)

    def test_centred_composite_has_six_step_future_support(self):
        base = np.zeros((50, 1), dtype=np.float64)
        changed_outside_support = base.copy()
        changed_outside_support[27, 0] = 1000.0
        reference = centred_median_savgol(base, 5, 9, 3)
        outside = centred_median_savgol(changed_outside_support, 5, 9, 3)
        self.assertAlmostEqual(reference[20, 0], outside[20, 0], places=12)

    def test_fixed_lag_guards_mask_end_of_each_partition(self):
        mask = pd.DataFrame(np.zeros((30, 2), dtype=np.int8), columns=["a", "b"])
        guarded, ranges = add_fixed_lag_guards(mask, [15, 20, 30], 3)
        expected_rows = {12, 13, 14, 17, 18, 19, 27, 28, 29}
        actual_rows = set(np.flatnonzero(guarded.to_numpy().any(axis=1)).tolist())
        self.assertEqual(actual_rows, expected_rows)
        self.assertEqual(
            ranges,
            [
                {"start_inclusive": 12, "end_exclusive": 15},
                {"start_inclusive": 17, "end_exclusive": 20},
                {"start_inclusive": 27, "end_exclusive": 30},
            ],
        )


if __name__ == "__main__":
    unittest.main()
