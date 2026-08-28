#!/usr/bin/env python3
"""Run the frozen DamXer configuration over supported input protocols and seeds."""

from __future__ import annotations

import argparse
import csv
import json
import statistics
import subprocess
import sys
from pathlib import Path

import pandas as pd

if __package__:
    from .paper_protocol import (
        DEFAULT_CONFIG,
        assert_canonical_hashes,
        file_record,
        git_provenance,
        load_config,
        require_clean_git,
        runtime_versions,
        sha256_file,
    )
    from .train_damxer import build_token_specs
else:
    from paper_protocol import (
        DEFAULT_CONFIG,
        assert_canonical_hashes,
        file_record,
        git_provenance,
        load_config,
        require_clean_git,
        runtime_versions,
        sha256_file,
    )
    from train_damxer import build_token_specs


ZERO_LOOKAHEAD_RECEIPT = (
    Path(__file__).resolve().parents[1] / "release" / "zero_lookahead_protocol.json"
)
ZERO_LOOKAHEAD_ROLE_FILES = {
    "dx": "dam_2h_causal_dx_only.csv",
    "engineered": "dam_2h_causal_dx_engineered_env.csv",
    "target": "causal_smoothed_dx_target.csv",
    "mask": "dam_2h_causal_smoothed_target_mask.csv",
}
ZERO_LOOKAHEAD_MANIFEST_OUTPUTS = {
    "dx": ("input", "dx_only"),
    "engineered": ("input", "dx_engineered_env"),
    "target": ("target", "causal_target"),
    "mask": ("target", "causal_mask"),
}


def zero_lookahead_expected_hashes(paths: dict[str, Path]) -> tuple[dict[str, str], dict]:
    """Bind every zero-lookahead input role to its unique frozen artifact."""

    receipt = json.loads(ZERO_LOOKAHEAD_RECEIPT.read_text(encoding="utf-8"))
    frozen_outputs = receipt["expected_outputs"]
    expected_hashes = {}
    for role, required_name in ZERO_LOOKAHEAD_ROLE_FILES.items():
        actual_name = paths[role].name
        if actual_name != required_name:
            raise ValueError(
                f"zero-lookahead {role} must be {required_name!r}, got {actual_name!r}"
            )
        expected_hashes[role] = frozen_outputs[required_name]
    return expected_hashes, receipt


def validate_zero_lookahead_manifests(
    paths: dict[str, Path],
    records: dict[str, dict],
    receipt: dict,
) -> dict:
    """Validate a platform-local build through its immutable provenance chain."""

    manifest_paths = {
        "input": paths["dx"].parent / "manifest.json",
        "target": paths["target"].parent / "manifest.json",
    }
    missing = [str(path) for path in manifest_paths.values() if not path.is_file()]
    if missing:
        raise ValueError(
            "zero-lookahead reference hashes differ and platform build manifests "
            f"are missing: {missing}"
        )
    manifests = {
        name: json.loads(path.read_text(encoding="utf-8"))
        for name, path in manifest_paths.items()
    }
    expected_protocols = {
        "input": "causal_rolling_origin_v1",
        "target": "causal_smoothed_target_v1",
    }
    expected_builders = {
        "input": "scripts/build_causal_forecast_dataset.py",
        "target": "scripts/build_causal_smoothed_targets.py",
    }
    expected_runtime = receipt["reproduction_environment"]
    contract = receipt["build_contract"]
    errors = []
    for name, manifest in manifests.items():
        if manifest.get("protocol") != expected_protocols[name]:
            errors.append(f"{name} manifest protocol")
        builder = manifest.get("builder", {})
        builder_path = expected_builders[name]
        if builder.get("path") != builder_path:
            errors.append(f"{name} manifest builder path")
        if builder.get("sha256") != receipt["builders"][builder_path]:
            errors.append(f"{name} manifest builder sha256")
        if manifest.get("source", {}).get("sha256") != receipt["source"]["sha256"]:
            errors.append(f"{name} manifest source sha256")
        runtime = manifest.get("runtime", {})
        if runtime.get("python") != expected_runtime["python"]:
            errors.append(f"{name} manifest Python runtime")
        if runtime.get("packages") != expected_runtime["packages"]:
            errors.append(f"{name} manifest package runtime")
        serialization = manifest.get("serialization", {})
        for key, value in expected_runtime["serialization"].items():
            if serialization.get(key) != value:
                errors.append(f"{name} manifest serialization {key}")
        expected_parameters = contract[f"{name}_builder_parameters"]
        if manifest.get("build_parameters") != expected_parameters:
            errors.append(f"{name} manifest build parameters")
        for key, value in contract["date_window"].items():
            if manifest.get("date_window", {}).get(key) != value:
                errors.append(f"{name} manifest date window {key}")
        for key, value in contract["split"].items():
            if manifest.get("split", {}).get(key) != value:
                errors.append(f"{name} manifest split {key}")
        for output_key, expected_schema in contract["output_schema"][name].items():
            output = manifest.get("outputs", {}).get(output_key, {})
            for key, value in expected_schema.items():
                if output.get(key) != value:
                    errors.append(f"{name} {output_key} schema {key}")

    for role, (manifest_name, output_key) in ZERO_LOOKAHEAD_MANIFEST_OUTPUTS.items():
        output = manifests[manifest_name].get("outputs", {}).get(output_key, {})
        if Path(output.get("path", "")).name != ZERO_LOOKAHEAD_ROLE_FILES[role]:
            errors.append(f"{role} manifest output role")
        if output.get("sha256") != records[role]["sha256"]:
            errors.append(f"{role} manifest output sha256")

    target_manifest = manifests["target"]
    target_dimension = contract["output_schema"]["target"]["causal_target"][
        "feature_columns"
    ]
    if manifests["input"].get("target", {}).get("dimension") != target_dimension:
        errors.append("input target dimension")
    if target_manifest.get("target_dimension") != target_dimension:
        errors.append("target dimension")
    causal_filter = target_manifest.get("filter", {}).get("causal", {})
    if causal_filter.get("lookahead_steps") != 0 or causal_filter.get("lookahead_hours") != 0.0:
        errors.append("target causal lookahead")
    invariance = target_manifest.get("future_invariance", [])
    if (
        not target_manifest.get("all_causal_future_invariance_passed")
        or len(invariance) != 9
        or max(
            (float(row.get("max_abs_delta_before_origin", float("inf"))) for row in invariance),
            default=float("inf"),
        )
        != 0.0
    ):
        errors.append("target manifest suffix-invariance audit")
    if errors:
        raise ValueError(
            "zero-lookahead platform provenance validation failed: " + ", ".join(errors)
        )
    return {
        "mode": "platform_manifest_provenance",
        "reference_output_sha256_match": False,
        "generation_platform": {
            name: manifest["runtime"]["platform"] for name, manifest in manifests.items()
        },
        "manifests": {
            name: file_record(path) for name, path in manifest_paths.items()
        },
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", required=True)
    parser.add_argument("--target-csv", required=True)
    parser.add_argument("--mask-csv", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--config", default=str(DEFAULT_CONFIG))
    parser.add_argument("--dx-variant", default="dam_2h_saits_dx_only_nomask.csv")
    parser.add_argument("--engineered-variant", default="dam_2h_saits_dx_engineered_env_nomask.csv")
    parser.add_argument(
        "--input-protocol",
        choices=["retrospective", "zero-lookahead"],
        default="retrospective",
        help="Select the frozen input hashes used by --strict-paper-shape.",
    )
    parser.add_argument("--variant", choices=["full", "no_lag_env", "no_env"], default="full")
    parser.add_argument("--seeds", default="")
    parser.add_argument("--gpu", type=int, default=0)
    parser.add_argument("--device", choices=["auto", "cpu", "cuda", "mps"], default="auto")
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--patience", type=int, default=None)
    parser.add_argument("--date-start", default="")
    parser.add_argument("--date-end", default="")
    parser.add_argument("--check-only", action="store_true")
    parser.add_argument("--strict-paper-shape", action="store_true")
    parser.add_argument("--allow-dirty-code", action="store_true")
    return parser.parse_args()


def load_and_validate(args: argparse.Namespace, config: dict) -> dict:
    data_root = Path(args.data_root)
    paths = {
        "dx": data_root / args.dx_variant,
        "engineered": data_root / args.engineered_variant,
        "target": Path(args.target_csv),
        "mask": Path(args.mask_csv),
    }
    missing_files = [str(path) for path in paths.values() if not path.is_file()]
    if missing_files:
        raise FileNotFoundError("missing required input files: " + ", ".join(missing_files))

    frames = {name: pd.read_csv(path) for name, path in paths.items()}
    for name, frame in frames.items():
        if "date" not in frame.columns:
            raise ValueError(f"{name} input is missing the required date column")
    dates = frames["dx"]["date"].astype(str).tolist()
    for name in ("engineered", "target", "mask"):
        if frames[name]["date"].astype(str).tolist() != dates:
            raise ValueError(f"{name} dates do not match the dx input")

    dx_columns = [column for column in frames["dx"].columns if column != "date"]
    engineered_columns = [column for column in frames["engineered"].columns if column != "date"]
    if engineered_columns[: len(dx_columns)] != dx_columns:
        raise ValueError("the engineered input must begin with the dx columns in identical order")
    missing_target = [column for column in dx_columns if column not in frames["target"].columns]
    if missing_target:
        raise ValueError(f"target input is missing dx columns: {missing_target[:5]}")
    missing_mask = [f"{column}_masked" for column in dx_columns if f"{column}_masked" not in frames["mask"].columns]
    if missing_mask:
        raise ValueError(f"mask input is missing columns: {missing_mask[:5]}")

    n_rows = len(frames["dx"])
    n_train = int(n_rows * 0.7)
    n_test = int(n_rows * 0.2)
    n_val = n_rows - n_train - n_test
    split_windows = {
        "train": max(0, n_train - 720 - 96 + 1),
        "val": max(0, n_val - 96 + 1),
        "test": max(0, n_test - 96 + 1),
    }
    env_columns = engineered_columns[len(dx_columns) :]
    token_count = len(build_token_specs(env_columns, "lag"))
    report = {
        "input_protocol": args.input_protocol,
        "rows": n_rows,
        "first_date": dates[0] if dates else None,
        "last_date": dates[-1] if dates else None,
        "target_dim": len(dx_columns),
        "engineered_feature_count": len(env_columns),
        "lag_token_count": token_count,
        "split_rows": {"train": n_train, "val": n_val, "test": n_test},
        "split_windows": split_windows,
        "files": {name: file_record(path) for name, path in paths.items()},
    }
    if args.strict_paper_shape:
        protocol = config["data_protocol"]
        expected = {
            "rows": protocol["timestamps"],
            "first_date": protocol["date_start"],
            "last_date": protocol["date_end"],
            "target_dim": protocol["target_channels"],
            "engineered_feature_count": protocol["engineered_environment_features"],
            "lag_token_count": config["damxer"]["env_token_count"],
            "split_windows": dict(zip(("train", "val", "test"), protocol["damxer_split_windows"])),
        }
        mismatches = {key: (report[key], value) for key, value in expected.items() if report[key] != value}
        if mismatches:
            raise ValueError(f"inputs do not match the paper protocol: {mismatches}")
        if args.input_protocol == "retrospective":
            hashes = protocol["canonical_sha256"]
            expected_hashes = {
                "dx": hashes["dx_input"],
                "engineered": hashes["engineered_input"],
                "target": hashes["target"],
                "mask": hashes["mask"],
            }
            assert_canonical_hashes(report["files"], expected_hashes)
        else:
            expected_hashes, receipt = zero_lookahead_expected_hashes(paths)
            report["zero_lookahead_receipt"] = file_record(ZERO_LOOKAHEAD_RECEIPT)
            reference_mismatches = {
                role: {
                    "actual": report["files"][role]["sha256"],
                    "expected": expected,
                }
                for role, expected in expected_hashes.items()
                if report["files"][role]["sha256"] != expected
            }
            if reference_mismatches:
                validation = validate_zero_lookahead_manifests(
                    paths, report["files"], receipt
                )
                validation["reference_hash_mismatches"] = reference_mismatches
            else:
                validation = {
                    "mode": "reference_output_sha256",
                    "reference_output_sha256_match": True,
                }
            report["zero_lookahead_validation"] = validation
    return report


def summarize(values: list[float]) -> dict:
    return {
        "mean": statistics.mean(values),
        "std": statistics.stdev(values) if len(values) > 1 else 0.0,
        "n": len(values),
    }


def main() -> None:
    args = parse_args()
    config_path, config = load_config(args.config)
    protocol = load_and_validate(args, config)
    code_provenance = git_provenance(Path(__file__).resolve().parents[1])
    if not args.allow_dirty_code:
        require_clean_git(code_provenance, "DamXer repository")
    protocol["code_provenance"] = code_provenance
    protocol["config"] = {"path": str(config_path), "sha256": sha256_file(config_path)}
    if args.check_only:
        print(json.dumps(protocol, indent=2))
        return

    seeds = [int(item) for item in args.seeds.replace(" ", ",").split(",") if item] or [
        int(value) for value in config["optimization"]["seeds"]
    ]
    if not seeds:
        raise ValueError("--seeds must contain at least one integer")
    output_dir = Path(args.output_dir)
    seed_dir = output_dir / "seeds"
    log_dir = output_dir / "logs"
    seed_dir.mkdir(parents=True, exist_ok=True)
    log_dir.mkdir(parents=True, exist_ok=True)

    env_mode = "none" if args.variant == "no_env" else "full"
    env_token_mode = "no_lag" if args.variant == "no_lag_env" else "lag"
    model_config = config["damxer"]
    optimization = config["optimization"]
    epochs = args.epochs if args.epochs is not None else int(optimization["epochs"])
    patience = args.patience if args.patience is not None else int(optimization["patience"])
    train_script = Path(__file__).with_name("train_damxer.py")
    rows = []
    active_env_token_count = None
    for seed in seeds:
        result_path = seed_dir / f"seed_{seed}.json"
        log_path = log_dir / f"seed_{seed}.log"
        command = [
            sys.executable,
            str(train_script),
            "--data-root", args.data_root,
            "--dx-variant", args.dx_variant,
            "--engineered-variant", args.engineered_variant,
            "--target-csv", args.target_csv,
            "--mask-csv", args.mask_csv,
            "--output", str(result_path),
            "--dx-seq-len", str(model_config["dx_seq_len"]),
            "--env-seq-len", str(model_config["env_seq_len"]),
            "--pred-len", str(model_config["pred_len"]),
            "--target-dim", str(config["data_protocol"]["target_channels"]),
            "--patch-len", str(model_config["patch_len"]),
            "--patch-stride", str(model_config["patch_stride"]),
            "--hidden", str(model_config["hidden"]),
            "--n-heads", str(model_config["n_heads"]),
            "--e-layers", str(model_config["e_layers"]),
            "--dropout", str(model_config["dropout"]),
            "--epochs", str(epochs),
            "--patience", str(patience),
            "--min-delta", str(optimization["min_delta"]),
            "--batch-size", str(optimization["batch_size"]),
            "--num-workers", str(args.num_workers),
            "--lr", str(optimization["learning_rate"]),
            "--weight-decay", str(optimization["weight_decay"]),
            "--loss-type", "huber",
            "--huber-delta", str(optimization["huber_delta"]),
            "--smoothness-lambda", str(optimization["smoothness_lambda"]),
            "--predict-mode", model_config["predict_mode"],
            "--env-mode", env_mode,
            "--env-token-mode", env_token_mode,
            "--zero-head-init",
            "--revin",
            "--revin-eps", str(model_config["revin_eps"]),
            "--gpu", str(args.gpu),
            "--device", args.device,
            "--evaluation-schedule", config["source_compatibility"]["evaluation_schedule"],
            "--seed", str(seed),
            "--trial-name", f"paper_{args.variant}_seed{seed}",
        ]
        if args.date_start:
            command.extend(["--date-start", args.date_start])
        if args.date_end:
            command.extend(["--date-end", args.date_end])
        print("+ " + " ".join(command), flush=True)
        process = subprocess.run(command, text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
        log_path.write_text(process.stdout, encoding="utf-8")
        print(process.stdout, end="", flush=True)
        if process.returncode != 0:
            raise subprocess.CalledProcessError(process.returncode, command)
        payload = json.loads(result_path.read_text(encoding="utf-8"))
        seed_token_count = len(payload.get("lag_tokens", [])) if env_mode != "none" else 0
        if active_env_token_count is None:
            active_env_token_count = seed_token_count
        elif active_env_token_count != seed_token_count:
            raise ValueError(
                "active environmental token count changed across seeds: "
                f"{active_env_token_count} != {seed_token_count}"
            )
        rows.append(
            {
                "seed": seed,
                "best_epoch": payload["best_epoch"],
                "val_mse": payload["val"]["mse"],
                "val_mae": payload["val"]["mae"],
                "val_rmse": payload["val"]["rmse"],
                "test_mse": payload["test"]["mse"],
                "test_mae": payload["test"]["mae"],
                "test_rmse": payload["test"]["rmse"],
                "result_json": str(result_path),
            }
        )

    summary_csv = output_dir / "summary.csv"
    with summary_csv.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    summary = {
        "experiment": f"DamXer paper configuration: {args.variant}",
        "config": {"path": str(config_path), "sha256": sha256_file(config_path)},
        "code_provenance": code_provenance,
        "runtime": runtime_versions(),
        "model": {
            "variant": args.variant,
            "env_mode": env_mode,
            "env_token_mode": env_token_mode,
            "active_env_token_count": active_env_token_count,
        },
        "selection": (
            "validation observed MSE; test evaluated once after loading the validation-best checkpoint"
            if config["source_compatibility"]["evaluation_schedule"] == "final_only"
            else "validation observed MSE; source-compatible per-epoch test loading without test-based selection"
        ),
        "protocol": protocol,
        "seeds": seeds,
        "aggregates": {
            key: summarize([float(row[key]) for row in rows])
            for key in ("val_mse", "val_mae", "val_rmse", "test_mse", "test_mae", "test_rmse")
        },
        "rows": rows,
    }
    (output_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
