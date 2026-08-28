#!/usr/bin/env python3
"""Build a leakage-audited 2 h dataset for causal rolling-origin forecasting.

The submitted retrospective dataset uses bidirectional SAITS completion and a
centred target filter.  This builder intentionally excludes both operations.
Every model input is derived from observations available no later than its own
timestamp.  Missing inputs use last observation carried forward (LOCF); only
leading gaps and undefined leading lag statistics use constants learned from
the chronological training partition.  Forecast targets retain original raw
observations exactly, while missing target cells are excluded by a separate
mask.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import json
import platform
import re
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd


FAMILY_PATTERNS = {
    "H": re.compile(r"^(H|h)[_A-Za-z0-9-]"),
    "seep": re.compile(r"^(seeP|seep|SEEP|P|p)[_A-Za-z0-9-]"),
    "temp": re.compile(r"^(temp|TEMP|T|t)[_A-Za-z0-9-]"),
}
CSV_FLOAT_FORMAT = "%.17g"


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def runtime_record() -> dict[str, Any]:
    return {
        "python": f"{sys.version_info.major}.{sys.version_info.minor}",
        "platform": {"system": platform.system(), "machine": platform.machine()},
        "packages": {
            name: importlib.metadata.version(name) for name in ("numpy", "pandas", "scipy")
        },
    }


def classify_family(column: str, target_prefix: str) -> str | None:
    if column.startswith(target_prefix):
        return None
    for family, pattern in FAMILY_PATTERNS.items():
        if pattern.match(column):
            return family
    lower = column.lower()
    if "seep" in lower or "pore" in lower:
        return "seep"
    if "temp" in lower or "temperature" in lower:
        return "temp"
    if lower.startswith("h_") or lower.startswith("h-"):
        return "H"
    return None


def fill_from_train(values: pd.DataFrame, n_train: int) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Causally forward-fill and use training-only medians for leading gaps."""

    numeric = values.apply(pd.to_numeric, errors="coerce")
    forward = numeric.ffill()
    train_medians = numeric.iloc[:n_train].median(axis=0, skipna=True)
    all_train_missing = train_medians[train_medians.isna()].index.tolist()
    train_medians = train_medians.fillna(0.0)
    filled = forward.fillna(train_medians).fillna(0.0)
    if not np.isfinite(filled.to_numpy(dtype=np.float64)).all():
        raise ValueError("causal fill produced non-finite values")
    return filled, {
        "method": "LOCF, then per-column chronological-training median for leading gaps",
        "training_rows": int(n_train),
        "all_training_missing_columns": all_train_missing,
        "leading_cells_filled_from_training_constants": int(forward.isna().sum().sum()),
    }


def slope(values: pd.Series, window: int) -> pd.Series:
    return (values - values.shift(window)) / float(window)


def aggregate_family(values: pd.DataFrame, columns: list[str], family: str) -> pd.DataFrame:
    out = pd.DataFrame(index=values.index)
    if not columns:
        return out
    block = values[columns].astype(float)
    mean = block.mean(axis=1)
    out[f"{family}_mean"] = mean
    out[f"{family}_std"] = block.std(axis=1).fillna(0.0)
    out[f"{family}_min"] = block.min(axis=1)
    out[f"{family}_max"] = block.max(axis=1)
    out[f"{family}_range"] = out[f"{family}_max"] - out[f"{family}_min"]
    for lag in (1, 3, 6, 12, 24, 48, 84):
        out[f"{family}_mean_lag{lag}"] = mean.shift(lag)
        out[f"{family}_mean_delta_lag{lag}"] = mean - mean.shift(lag)
    for window in (12, 84):
        trailing = mean.rolling(window, min_periods=1)
        out[f"{family}_mean_rollmean{window}"] = trailing.mean()
        out[f"{family}_mean_rollstd{window}"] = trailing.std()
        out[f"{family}_mean_slope{window}"] = slope(mean, window)
    return out


def time_features(dates: pd.Series) -> pd.DataFrame:
    dt = pd.to_datetime(dates, errors="raise")
    hour_angle = 2.0 * np.pi * dt.dt.hour.to_numpy(dtype=float) / 24.0
    doy_angle = 2.0 * np.pi * dt.dt.dayofyear.to_numpy(dtype=float) / 366.0
    return pd.DataFrame(
        {
            "hour_sin": np.sin(hour_angle),
            "hour_cos": np.cos(hour_angle),
            "doy_sin": np.sin(doy_angle),
            "doy_cos": np.cos(doy_angle),
        },
        index=dates.index,
    )


def write_csv(path: Path, dates: pd.Series, values: pd.DataFrame) -> dict[str, Any]:
    output = pd.concat(
        [pd.DataFrame({"date": dates.astype(str).to_numpy()}), values.reset_index(drop=True)],
        axis=1,
    )
    output.to_csv(
        path,
        index=False,
        float_format=CSV_FLOAT_FORMAT,
        lineterminator="\n",
    )
    return {
        "path": str(path.resolve()),
        "sha256": sha256(path),
        "bytes": int(path.stat().st_size),
        "rows": int(len(output)),
        "feature_columns": int(len(output.columns) - 1),
        "nan_count": int(output.drop(columns=["date"]).isna().sum().sum()),
    }


def build(args: argparse.Namespace) -> dict[str, Any]:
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
    value_columns = [column for column in selected.columns if column != "date"]
    target_columns = [column for column in value_columns if column.startswith(args.target_prefix)]
    if not target_columns:
        raise ValueError(f"no target columns start with {args.target_prefix!r}")

    family_columns: dict[str, list[str]] = {"H": [], "seep": [], "temp": []}
    for column in value_columns:
        family = classify_family(column, args.target_prefix)
        if family is not None:
            family_columns[family].append(column)
    if any(not columns for columns in family_columns.values()):
        raise ValueError(f"one or more environmental families are empty: {family_columns}")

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

    raw_numeric = selected[value_columns].apply(pd.to_numeric, errors="coerce")
    completed, fill_audit = fill_from_train(raw_numeric, n_train)
    target_values = completed[target_columns].copy()
    raw_environment_columns = [
        *family_columns["H"],
        *family_columns["seep"],
        *family_columns["temp"],
    ]

    engineered_blocks = [
        aggregate_family(completed, family_columns[family], family)
        for family in ("H", "seep", "temp")
    ]
    engineered_raw = pd.concat(engineered_blocks, axis=1).replace([np.inf, -np.inf], np.nan)
    engineered, engineered_fill_audit = fill_from_train(engineered_raw, n_train)
    calendar = time_features(selected_dates)

    mask = pd.DataFrame({"date": selected_dates})
    for column in target_columns:
        mask[f"{column}_masked"] = raw_numeric[column].isna().astype("int8")

    target_path = output_dir / "raw_dx_target_observed_values.csv"
    mask_path = output_dir / "dam_2h_target_observed_mask.csv"
    dx_path = output_dir / "dam_2h_causal_dx_only.csv"
    engineered_path = output_dir / "dam_2h_causal_dx_engineered_env.csv"
    raw_env_path = output_dir / "dam_2h_causal_dx_raw_env.csv"

    outputs = {
        "target": write_csv(target_path, selected_dates, target_values),
        "dx_only": write_csv(dx_path, selected_dates, target_values),
        "dx_engineered_env": write_csv(
            engineered_path,
            selected_dates,
            pd.concat([target_values, engineered, calendar], axis=1),
        ),
        "dx_raw_env": write_csv(
            raw_env_path,
            selected_dates,
            pd.concat([target_values, completed[raw_environment_columns]], axis=1),
        ),
    }
    mask.to_csv(mask_path, index=False, lineterminator="\n")
    outputs["mask"] = {
        "path": str(mask_path.resolve()),
        "sha256": sha256(mask_path),
        "bytes": int(mask_path.stat().st_size),
        "rows": int(len(mask)),
        "mask_columns": int(len(mask.columns) - 1),
        "nan_count": int(mask.drop(columns=["date"]).isna().sum().sum()),
    }

    observed_target = raw_numeric[target_columns].notna()
    manifest = {
        "protocol": "causal_rolling_origin_v1",
        "builder": {
            "path": "scripts/build_causal_forecast_dataset.py",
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
        },
        "source": {
            "raw_csv": str(raw_path.resolve()),
            "sha256": sha256(raw_path),
        },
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
            "train_end_exclusive_index": n_train,
            "validation_end_exclusive_index": val_end,
        },
        "information_set": {
            "completion": fill_audit,
            "engineered_feature_initialization": engineered_fill_audit,
            "environment_features": "same-timestamp family summaries plus shifted and trailing-only statistics; forecast windows stop before the forecast origin",
            "calendar_features": ["hour_sin", "hour_cos", "doy_sin", "doy_cos"],
            "prohibited_operations": [
                "bidirectional SAITS completion",
                "linear interpolation using future endpoints",
                "backward fill",
                "centred median or Savitzky-Golay filtering",
                "test-fitted scaling or fill constants",
            ],
        },
        "serialization": {
            "float_format": CSV_FLOAT_FORMAT,
            "line_terminator": "LF",
            "reason": "stable derived-table bytes under the frozen numerical runtime",
        },
        "target": {
            "columns": target_columns,
            "dimension": len(target_columns),
            "policy": "original observed dx values are unchanged; causal fillers exist only at masked cells and are never scored",
            "observed_cells": int(observed_target.sum().sum()),
            "total_cells": int(observed_target.size),
            "observed_ratio": float(observed_target.to_numpy(dtype=np.float64).mean()),
            "unit": "inherits the source dx unit; the manuscript identifies dx as mm and this builder applies no conversion",
        },
        "environment": {
            "family_columns": family_columns,
            "raw_environment_columns": raw_environment_columns,
            "engineered_columns": engineered.columns.tolist(),
        },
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
    args = parser.parse_args()
    manifest = build(args)
    print(json.dumps(manifest, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
