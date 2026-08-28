from __future__ import annotations

import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

from scripts.run_tslib_baseline import build_model


def adapter_args(*, patch_len: int = 24, patch_stride: int = 4) -> SimpleNamespace:
    return SimpleNamespace(
        tslib_root="",
        label_len=0,
        d_model=64,
        n_heads=8,
        e_layers=1,
        d_ff=128,
        dropout=0.2,
        patch_len=patch_len,
        patch_stride=patch_stride,
        channel_independence=1,
        down_sampling_layers=0,
        down_sampling_window=2,
        down_sampling_method="avg",
    )


class _FakeModel:
    def float(self):
        return self


class TSLibAdapterTests(unittest.TestCase):
    def test_patchtst_receives_explicit_patch_arguments(self) -> None:
        constructor = Mock(return_value=_FakeModel())
        module = SimpleNamespace(Model=constructor)
        with patch("builtins.__import__", return_value=module):
            build_model("PatchTST", 89, 192, 96, adapter_args())

        _, kwargs = constructor.call_args
        self.assertEqual(kwargs, {"patch_len": 24, "stride": 4})

    def test_patchtst_rejects_unsupported_channel_mixing_flag(self) -> None:
        args = adapter_args()
        args.channel_independence = 0
        module = SimpleNamespace(Model=Mock(return_value=_FakeModel()))
        with patch("builtins.__import__", return_value=module):
            with self.assertRaisesRegex(ValueError, "must be 1"):
                build_model("PatchTST", 89, 192, 96, args)

        module.Model.assert_not_called()

    def test_other_tslib_models_keep_the_standard_constructor(self) -> None:
        constructor = Mock(return_value=_FakeModel())
        module = SimpleNamespace(Model=constructor)
        with patch("builtins.__import__", return_value=module):
            build_model("DLinear", 89, 192, 96, adapter_args())

        positional, kwargs = constructor.call_args
        self.assertEqual(len(positional), 1)
        self.assertEqual(kwargs, {})


if __name__ == "__main__":
    unittest.main()
