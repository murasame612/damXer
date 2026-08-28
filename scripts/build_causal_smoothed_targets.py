#!/usr/bin/env python3
"""Build zero-lookahead and fixed-lag smoothed dx forecasting targets.

The zero-lookahead target uses a trailing median followed by a right-aligned
Savitzky--Golay estimate.  Every output at timestamp t depends only on values
available at or before t.  The fixed-lag target preserves the submitted
centred median--Savitzky--Golay construction, but records its exact composite
lookahead and masks split-boundary labels whose support would cross into the
next partition.

Missing raw dx values are completed with the same causal LOCF plus
training-only leading constant used by the causal forecasting dataset.  The
original observation mask remains authoritative for supervision and scoring.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.signal import medfilt, savgol_coeffs, savgol_filter

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.build_causal_forecast_dataset import (
    CSV_FLOAT_FORMAT,
    fill_from_train,
    runtime_record,
    sha256,
    write_csv,
)


def require_odd(name: str, value: int, minimum: int = 3) -> int:
    if value < minimum or value % 2 == 0:
        raise ValueError(f"{name} must be an odd integer >= {minimum}, got {value}")
    return value


def trailing_median(values: np.ndarray, kernel: int) -> np.ndarray:
    """Return a right-aligned median using only the current and past rows."""

    require_odd("median_kernel", kernel)
    frame = pd.DataFrame(np.asarray(values, dtype=np.float64))
    return frame.rolling(kernel, min_periods=1).median().to_numpy(dtype=np.float64)


def right_aligned_savgol(values: np.ndarray, window: int, polyorder: int) -> np.ndarray:
    """Evaluate a local polynomial at the right edge of each complete window."""

    require_odd("sg_window", window)
    if polyorder < 0 or polyorder >= window:
        raise ValueError("sg_polyorder must satisfy 0 <= polyorder < sg_window")
    array = np.asarray(values, dtype=np.float64)
    if array.ndim != 2:
        raise ValueError("values must have shape [time, channels]")
    output = array.copy()
    if len(array) < window:
        return output
    coefficients = savgol_coeffs(
        window_length=window,
        polyorder=polyorder,
        pos=window - 1,
        use="dot",
    )
    windows = np.lib.stride_tricks.sliding_window_view(array, window, axis=0)
    output[window - 1 :] = np.tensordot(windows, coefficients, axes=([-1], [0]))
    return output


def causal_median_savgol(
    values: np.ndarray,
    median_kernel: int,
    sg_window: int,
    sg_polyorder: int,
) -> np.ndarray:
    medianed = trailing_median(values, median_kernel)
    return right_aligned_savgol(medianed, sg_window, sg_polyorder)


def centred_median_savgol(
    values: np.ndarray,
    median_kernel: int,
    sg_window: int,
    sg_polyorder: int,
) -> np.ndarray:
    """Match the submitted centred filter away from dataset boundaries."""

    require_odd("median_kernel", median_kernel)
    require_odd("sg_window", sg_window)
    if sg_polyorder < 0 or sg_polyorder >= sg_window:
        raise ValueError("sg_polyorder must satisfy 0 <= polyorder < sg_window")
    array = np.asarray(values, dtype=np.float64)
    medianed = np.column_stack(
        [medfilt(array[:, channel], kernel_size=median_kernel) for channel in range(array.shape[1])]
    )
    return savgol_filter(
        medianed,
        window_length=sg_window,
        polyorder=sg_polyorder,
        axis=0,
        mode="interp",
    )


def add_fixed_lag_guards(
    masked: pd.DataFrame,
    split_ends: list[int],
    lookahead_steps: int,
) -> tuple[pd.DataFrame, list[dict[str, int]]]:
    """Mask labels whose centred-filter support crosses a split/end boundary."""

    guarded = masked.copy()
    ranges: list[dict[str, int]] = []
    for end in split_ends:
        start = max(0, int(end) - int(lookahead_steps))
        if start < end:
            guarded.iloc[start:end, :] = 1
            ranges.append({"start_inclusive": start, "end_exclusive": int(end)})
    return guarded, ranges


def future_invariance_audit(
    raw_numeric: pd.DataFrame,
    n_train: int,
    origins: list[int],
    median_kernel: int,
    sg_window: int,
    sg_polyorder: int,
) -> list[dict[str, Any]]:
    """Perturb post-origin suffixes and verify the causal target prefix exactly."""

    reference_filled, _ = fill_from_train(raw_numeric, n_train)
    reference = causal_median_savgol(
        reference_filled.to_numpy(dtype=np.float64),
        median_kernel,
        sg_window,
        sg_polyorder,
    )
    rows: list[dict[str, Any]] = []
    for origin in origins:
        for mode in ("zero", "extreme", "missing"):
            candidate = raw_numeric.copy()
            if mode == "zero":
                candidate.iloc[origin:, :] = 0.0
            elif mode == "extreme":
                candidate.iloc[origin:, :] = 1_000_000.0
            else:
                candidate.iloc[origin:, :] = np.nan
            candidate_filled, _ = fill_from_train(candidate, n_train)
            candidate_target = causal_median_savgol(
                candidate_filled.to_numpy(dtype=np.float64),
                median_kernel,
                sg_window,
                sg_polyorder,
            )
            delta = float(np.max(np.abs(reference[:origin] - candidate_target[:origin])))
            rows.append(
                {
                    "origin": int(origin),
                    "mode": mode,
                    "max_abs_delta_before_origin": delta,
                    "passed": bool(delta <= 1e-10),
                }
            )
    return rows


def build(args: argparse.Namespace) -> dict[str, Any]:
    median_kernel = require_odd("median_kernel", args.median_kernel)
    sg_window = require_odd("sg_window", args.sg_window)
    if args.sg_polyorder >= sg_window:
        raise ValueError("sg_polyorder must be smaller than sg_window")

    raw_path = Path(args.raw_csv)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=False)
    raw = pd.read_csv(raw_path)
    if args.raw_time_col not in raw.columns:
        raise ValueError(f"raw CSV is missing time column {args.raw_time_col!r}")
    raw = raw.rename(columns={args.raw_time_col: "date"})
    dates = pd.to_datetime(raw["date"], errors="raise")
    if not dates.is_monotonic_increasing or dates.duplicated().any():
        raise ValueError("timestamps must be strictly increasing and unique")
    deltas = dates.diff().dropna()
    expected_delta = pd.Timedelta(hours=args.step_hours)
    if not (deltas == expected_delta).all():
        raise ValueError(f"timestamps are not uniformly spaced at {args.step_hours} h")

    keep = (dates >= pd.Timestamp(args.date_start)) & (dates < pd.Timestamp(args.date_end))
    selected = raw.loc[keep].reset_index(drop=True)
    if selected.empty:
        raise ValueError("date window selected no rows")
    selected_dates = selected["date"].astype(str)
    target_columns = [column for column in selected.columns if column.startswith(args.target_prefix)]
    if not target_columns:
        raise ValueError(f"no target columns start with {args.target_prefix!r}")
    raw_numeric = selected[target_columns].apply(pd.to_numeric, errors="coerce")

    n_rows = len(selected)
    explicit_split = bool(args.train_end_index or args.val_end_index)
    if explicit_split:
        if not args.train_end_index or not args.val_end_index:
            raise ValueError(
                "--train-end-index and --val-end-index must be provided together"
            )
        n_train = int(args.train_end_index)
        val_end = int(args.val_end_index)
        if not (0 < n_train < val_end <= n_rows):
            raise ValueError(
                "explicit split must satisfy 0 < train_end < val_end <= selected rows"
            )
        n_val = val_end - n_train
        n_test = n_rows - val_end
    else:
        n_train = int(n_rows * args.train_ratio)
        n_test = int(n_rows * args.test_ratio)
        n_val = n_rows - n_train - n_test
        val_end = n_train + n_val
        if min(n_train, n_val, n_test) <= 0:
            raise ValueError("chronological split contains an empty partition")
    split_ends = sorted({n_train, val_end, n_rows})

    completed, fill_audit = fill_from_train(raw_numeric, n_train)
    completed_values = completed.to_numpy(dtype=np.float64)
    causal_values = causal_median_savgol(
        completed_values,
        median_kernel,
        sg_window,
        args.sg_polyorder,
    )
    fixed_lag_values = centred_median_savgol(
        completed_values,
        median_kernel,
        sg_window,
        args.sg_polyorder,
    )
    if not np.isfinite(causal_values).all() or not np.isfinite(fixed_lag_values).all():
        raise ValueError("smoothed targets contain non-finite values")

    base_mask_values = raw_numeric.isna().astype("int8")
    lookahead_steps = median_kernel // 2 + sg_window // 2
    fixed_mask_values, guard_ranges = add_fixed_lag_guards(
        base_mask_values,
        split_ends,
        lookahead_steps,
    )
    causal_target = pd.DataFrame(causal_values, columns=target_columns)
    fixed_lag_target = pd.DataFrame(fixed_lag_values, columns=target_columns)

    causal_target_path = output_dir / "causal_smoothed_dx_target.csv"
    fixed_lag_target_path = output_dir / "fixedlag12h_smoothed_dx_target.csv"
    causal_mask_path = output_dir / "dam_2h_causal_smoothed_target_mask.csv"
    fixed_lag_mask_path = output_dir / "dam_2h_fixedlag12h_target_mask.csv"
    outputs = {
        "causal_target": write_csv(causal_target_path, selected_dates, causal_target),
        "fixed_lag_target": write_csv(fixed_lag_target_path, selected_dates, fixed_lag_target),
    }
    for path, values in (
        (causal_mask_path, base_mask_values),
        (fixed_lag_mask_path, fixed_mask_values),
    ):
        mask_out = pd.concat(
            [
                pd.DataFrame({"date": selected_dates.to_numpy()}),
                values.rename(columns={column: f"{column}_masked" for column in target_columns}),
            ],
            axis=1,
        )
        mask_out.to_csv(path, index=False, lineterminator="\n")
    outputs["causal_mask"] = {
        "path": str(causal_mask_path.resolve()),
        "sha256": sha256(causal_mask_path),
        "rows": int(len(base_mask_values)),
        "mask_columns": int(len(base_mask_values.columns)),
        "nan_count": int(base_mask_values.isna().sum().sum()),
        "masked_cells": int(base_mask_values.to_numpy(dtype=np.int64).sum()),
    }
    outputs["fixed_lag_mask"] = {
        "path": str(fixed_lag_mask_path.resolve()),
        "sha256": sha256(fixed_lag_mask_path),
        "rows": int(len(fixed_mask_values)),
        "mask_columns": int(len(fixed_mask_values.columns)),
        "nan_count": int(fixed_mask_values.isna().sum().sum()),
        "masked_cells": int(fixed_mask_values.to_numpy(dtype=np.int64).sum()),
    }

    audit_origins = [n_train, val_end, max(val_end, n_rows - args.pred_len)]
    invariance = future_invariance_audit(
        raw_numeric,
        n_train,
        audit_origins,
        median_kernel,
        sg_window,
        args.sg_polyorder,
    )
    manifest = {
        "protocol": "causal_smoothed_target_v1",
        "evidence_grade": "dataset_build_and_leakage_audit_only",
        "builder": {
            "path": "scripts/build_causal_smoothed_targets.py",
            "sha256": sha256(Path(__file__).resolve()),
        },
        "runtime": runtime_record(),
        "build_parameters": {
            "raw_time_col": args.raw_time_col,
            "target_prefix": args.target_prefix,
            "date_start": args.date_start,
            "date_end": args.date_end,
            "step_hours": args.step_hours,
            "train_ratio": args.train_ratio,
            "test_ratio": args.test_ratio,
            "train_end_index": args.train_end_index,
            "val_end_index": args.val_end_index,
            "median_kernel": args.median_kernel,
            "sg_window": args.sg_window,
            "sg_polyorder": args.sg_polyorder,
            "pred_len": args.pred_len,
        },
        "source": {"raw_csv": str(raw_path.resolve()), "sha256": sha256(raw_path)},
        "date_window": {
            "start_inclusive": args.date_start,
            "end_exclusive": args.date_end,
            "first": str(selected_dates.iloc[0]),
            "last": str(selected_dates.iloc[-1]),
            "step_hours": args.step_hours,
            "rows": n_rows,
        },
        "split": {
            "policy": (
                "explicit chronological train/validation with optional trailing reserve"
                if explicit_split
                else "chronological contiguous ratio split"
            ),
            "train_rows": n_train,
            "validation_rows": n_val,
            "test_rows": n_test,
            "ends_exclusive": split_ends,
        },
        "completion": fill_audit,
        "serialization": {
            "float_format": CSV_FLOAT_FORMAT,
            "line_terminator": "LF",
            "reason": "stable derived-table bytes under the frozen numerical runtime",
        },
        "target_columns": target_columns,
        "target_dimension": len(target_columns),
        "filter": {
            "median_kernel": median_kernel,
            "sg_window": sg_window,
            "sg_polyorder": args.sg_polyorder,
            "causal": {
                "definition": "trailing median then right-aligned SG evaluated at the newest sample",
                "lookahead_steps": 0,
                "lookahead_hours": 0.0,
                "initialization": f"first {sg_window - 1} rows retain the trailing-median estimate",
            },
            "fixed_lag": {
                "definition": "centred median then centred SG; future support is declared as confirmation latency",
                "lookahead_steps": lookahead_steps,
                "lookahead_hours": float(lookahead_steps * args.step_hours),
                "guard_ranges": guard_ranges,
            },
        },
        "supervision": {
            "causal": "originally missing target cells are excluded",
            "fixed_lag": "originally missing cells and labels whose support crosses the next split/end boundary are excluded",
        },
        "future_invariance": invariance,
        "all_causal_future_invariance_passed": bool(all(row["passed"] for row in invariance)),
        "outputs": outputs,
    }
    manifest_path = output_dir / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--raw-csv", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--raw-time-col", default="采集时间")
    parser.add_argument("--target-prefix", default="dx_")
    parser.add_argument("--date-start", default="2024-01-01 00:00:00")
    parser.add_argument("--date-end", default="2025-12-01 00:00:00")
    parser.add_argument("--step-hours", type=float, default=2.0)
    parser.add_argument("--train-ratio", type=float, default=0.7)
    parser.add_argument("--test-ratio", type=float, default=0.2)
    parser.add_argument(
        "--train-end-index",
        type=int,
        default=0,
        help="Explicit chronological train end (exclusive); use with --val-end-index.",
    )
    parser.add_argument(
        "--val-end-index",
        type=int,
        default=0,
        help="Explicit chronological validation end (exclusive); may equal selected rows.",
    )
    parser.add_argument("--median-kernel", type=int, default=5)
    parser.add_argument("--sg-window", type=int, default=9)
    parser.add_argument("--sg-polyorder", type=int, default=3)
    parser.add_argument("--pred-len", type=int, default=96)
    args = parser.parse_args()
    print(json.dumps(build(args), ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
