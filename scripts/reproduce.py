#!/usr/bin/env python3
"""One entry point for checking or rerunning the frozen DamXer paper protocol."""

from __future__ import annotations

import argparse
import csv
import hashlib
import importlib.metadata
import json
import platform
import statistics
import subprocess
import sys
import tempfile
from pathlib import Path


REPO = Path(__file__).resolve().parents[1]
CONFIG = REPO / "configs" / "paper_clean_window.json"
MANIFEST = REPO / "release" / "benchmark_manifest.json"
ZERO_LOOKAHEAD_RECEIPT = REPO / "release" / "zero_lookahead_protocol.json"
DATA = REPO / "data" / "paper"
INPUTS = DATA / "inputs"
TARGETS = DATA / "targets"
TARGET = TARGETS / "filtered_response.csv"
MASK = TARGETS / "dam_2h_filtered_response_observed_mask.csv"
LEDGER = REPO / "results" / "paper_seed_metrics.csv"
ARTIFACTS = REPO / "artifacts" / "reproduction"
FROZEN_SEEDS = [2021, 2022, 2023, 2024, 2025]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--mode",
        choices=["check", "zero-lookahead", "damxer", "paper"],
        default="check",
        help=(
            "check validates released data and recomputes the published table from the seed ledger; "
            "zero-lookahead rebuilds and audits the historical-only inputs and target; "
            "damxer retrains the three DamXer variants; paper retrains all nine settings"
        ),
    )
    parser.add_argument("--device", choices=["auto", "cpu", "cuda", "mps"], default="auto")
    parser.add_argument("--gpu", type=int, default=0)
    parser.add_argument("--seeds", default="2021,2022,2023,2024,2025")
    parser.add_argument("--tslib-root", default=str(REPO / "external" / "Time-Series-Library"))
    parser.add_argument("--atol", type=float, default=0.005, help="aggregate MSE tolerance for a fresh rerun")
    parser.add_argument("--allow-dirty-code", action="store_true")
    parser.add_argument("--json", action="store_true", help="also print the complete integrity report")
    return parser.parse_args()


def run(command: list[str]) -> None:
    print("+ " + " ".join(command), flush=True)
    subprocess.run(command, cwd=REPO, check=True)


def run_quiet(command: list[str]) -> None:
    """Run a verbose builder while keeping the one-command receipt compact."""

    print("+ " + " ".join(command), flush=True)
    process = subprocess.run(
        command,
        cwd=REPO,
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
    )
    if process.returncode != 0:
        print(process.stdout, end="", flush=True)
        raise subprocess.CalledProcessError(process.returncode, command)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def csv_shape(path: Path) -> tuple[int, int, str, str]:
    rows = 0
    first = ""
    last = ""
    with path.open(newline="", encoding="utf-8-sig") as handle:
        reader = csv.reader(handle)
        header = next(reader)
        for row in reader:
            if not row:
                continue
            rows += 1
            if not first:
                first = row[0]
            last = row[0]
    return rows, len(header), first, last


def validate_data() -> list[dict]:
    manifest = json.loads(MANIFEST.read_text(encoding="utf-8"))
    records = []
    for item in manifest["files"]:
        path = DATA / item["archive_path"]
        if not path.is_file():
            raise FileNotFoundError(f"released paper file is missing: {path}")
        rows, columns, first, last = csv_shape(path)
        actual = {
            "role": item["role"],
            "path": str(path.relative_to(REPO)),
            "bytes": path.stat().st_size,
            "sha256": sha256(path),
            "rows": rows,
            "columns": columns,
            "first_timestamp": first,
            "last_timestamp": last,
        }
        for key in ("bytes", "sha256", "rows", "columns"):
            if actual[key] != item[key]:
                raise ValueError(
                    f"data manifest mismatch for {item['role']} {key}: "
                    f"{actual[key]!r} != {item[key]!r}"
                )
        records.append(actual)
    return records


def recompute_ledger() -> tuple[dict, list[dict]]:
    config = json.loads(CONFIG.read_text(encoding="utf-8"))
    grouped: dict[str, dict[str, list[float] | list[int]]] = {}
    with LEDGER.open(newline="", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            bucket = grouped.setdefault(row["variant"], {"seeds": [], "val": [], "test": []})
            bucket["seeds"].append(int(row["seed"]))
            bucket["val"].append(float(row["val_mse"]))
            bucket["test"].append(float(row["test_mse"]))
    aggregates = {}
    checks = []
    for name, expected in config["expected_metrics"].items():
        if name not in grouped:
            raise ValueError(f"seed ledger is missing setting: {name}")
        bucket = grouped[name]
        seeds = sorted(int(value) for value in bucket["seeds"])
        if seeds != FROZEN_SEEDS:
            raise ValueError(f"{name} seeds are {seeds}, expected {FROZEN_SEEDS}")
        aggregates[name] = {"seeds": seeds}
        for split in ("val", "test"):
            values = [float(value) for value in bucket[split]]
            stat = {"mean": statistics.mean(values), "std": statistics.stdev(values), "n": len(values)}
            aggregates[name][split] = stat
            for field in ("mean", "std"):
                target = float(expected[f"{split}_mse_{field}"])
                error = abs(stat[field] - target)
                checks.append(
                    {
                        "setting": name,
                        "metric": f"{split}_mse_{field}",
                        "actual": stat[field],
                        "expected": target,
                        "abs_error": error,
                        "ok": error <= 1e-12,
                    }
                )
    failed = [item for item in checks if not item["ok"]]
    if failed:
        raise ValueError(f"published seed ledger does not match the frozen config: {failed[:3]}")
    return aggregates, checks


def write_check_report(
    data_records: list[dict], aggregates: dict, checks: list[dict], *, print_json: bool
) -> Path:
    full = aggregates["DamXer"]["test"]["mean"]
    strongest = aggregates["PatchTST"]["test"]["mean"]
    report = {
        "status": "pass",
        "mode": "integrity_and_published_ledger_reaggregation",
        "training_performed": False,
        "claim_boundary": (
            "This check validates the released CSV bytes and recomputes manuscript aggregates from "
            "the published seed ledger. It is not a fresh model-training result."
        ),
        "data": data_records,
        "aggregates": aggregates,
        "checks": checks,
        "derived_claims": {
            "damxer_test_mse": full,
            "damxer_test_mse_std": aggregates["DamXer"]["test"]["std"],
            "reduction_vs_patchtst_pct": 100.0 * (strongest - full) / strongest,
        },
    }
    ARTIFACTS.mkdir(parents=True, exist_ok=True)
    output = ARTIFACTS / "check_report.json"
    output.write_text(json.dumps(report, indent=2), encoding="utf-8")
    if print_json:
        print(json.dumps(report, indent=2))
    else:
        print(f"PASS: {len(data_records)} released data files match the frozen manifest.")
        print("Published five-seed test MSE (mean +/- sample SD):")
        for name, stats in aggregates.items():
            print(f"  {name:35s} {stats['test']['mean']:.6f} +/- {stats['test']['std']:.6f}")
        print("NOTE: this fast check reaggregates the published seed ledger; it does not retrain models.")
    return output


def ensure_training_imports() -> None:
    try:
        import numpy  # noqa: F401
        import pandas  # noqa: F401
        import torch  # noqa: F401
    except ImportError as exc:
        raise SystemExit(
            "Training dependencies are missing. Run ./reproduce.sh damxer or ./reproduce.sh paper; "
            "the wrapper creates a project-local .venv and installs requirements-forecasting.txt."
        ) from exc


def ensure_zero_lookahead_runtime(receipt: dict) -> None:
    """Require the compact frozen runtime used for byte-stable derived tables."""

    expected = receipt["reproduction_environment"]
    actual_python = f"{sys.version_info.major}.{sys.version_info.minor}"
    try:
        actual_packages = {
            name: importlib.metadata.version(name) for name in expected["packages"]
        }
    except importlib.metadata.PackageNotFoundError as exc:
        raise SystemExit(
            "Zero-lookahead dependencies are missing. Run "
            "./reproduce.sh zero-lookahead to create the project-local environment."
        ) from exc
    mismatches = {
        "python": {"actual": actual_python, "expected": expected["python"]}
        if actual_python != expected["python"]
        else None,
        "packages": {
            name: {"actual": actual_packages[name], "expected": version}
            for name, version in expected["packages"].items()
            if actual_packages[name] != version
        },
    }
    if mismatches["python"] is None:
        mismatches.pop("python")
    if not mismatches["packages"]:
        mismatches.pop("packages")
    if mismatches:
        raise SystemExit(
            "Zero-lookahead byte reproduction requires the frozen numerical "
            f"runtime: {mismatches}. Run ./reproduce.sh zero-lookahead to "
            "create or repair the project-local environment."
        )


def run_zero_lookahead_check() -> Path:
    """Rebuild the public historical-only protocol and verify frozen hashes."""

    receipt = json.loads(ZERO_LOOKAHEAD_RECEIPT.read_text(encoding="utf-8"))
    ensure_zero_lookahead_runtime(receipt)
    source = DATA / "source" / "anonymized_monitoring_2h_incomplete.csv"
    with tempfile.TemporaryDirectory(prefix="damxer-zero-lookahead-") as temporary:
        root = Path(temporary)
        input_dir = root / "inputs"
        target_dir = root / "targets"
        run_quiet(
            [
                sys.executable,
                "scripts/build_causal_forecast_dataset.py",
                "--raw-csv",
                str(source),
                "--output-dir",
                str(input_dir),
            ]
        )
        run_quiet(
            [
                sys.executable,
                "scripts/build_causal_smoothed_targets.py",
                "--raw-csv",
                str(source),
                "--output-dir",
                str(target_dir),
            ]
        )

        input_manifest = json.loads((input_dir / "manifest.json").read_text(encoding="utf-8"))
        target_manifest = json.loads((target_dir / "manifest.json").read_text(encoding="utf-8"))
        paths = {
            "dam_2h_causal_dx_only.csv": input_dir / "dam_2h_causal_dx_only.csv",
            "dam_2h_causal_dx_engineered_env.csv": input_dir / "dam_2h_causal_dx_engineered_env.csv",
            "dam_2h_causal_dx_raw_env.csv": input_dir / "dam_2h_causal_dx_raw_env.csv",
            "raw_dx_target_observed_values.csv": input_dir / "raw_dx_target_observed_values.csv",
            "dam_2h_target_observed_mask.csv": input_dir / "dam_2h_target_observed_mask.csv",
            "causal_smoothed_dx_target.csv": target_dir / "causal_smoothed_dx_target.csv",
            "dam_2h_causal_smoothed_target_mask.csv": target_dir / "dam_2h_causal_smoothed_target_mask.csv",
        }
        actual_hashes = {name: sha256(path) for name, path in paths.items()}
        failed_hashes = {
            name: {"actual": actual_hashes.get(name), "expected": expected}
            for name, expected in receipt["expected_outputs"].items()
            if actual_hashes.get(name) != expected
        }
        builder_hashes = {
            name: sha256(REPO / name) for name in receipt["builders"]
        }
        failed_builders = {
            name: {"actual": builder_hashes[name], "expected": expected}
            for name, expected in receipt["builders"].items()
            if builder_hashes[name] != expected
        }
        invariance = target_manifest["future_invariance"]
        invariance_ok = (
            target_manifest["all_causal_future_invariance_passed"]
            and len(invariance) == 9
            and max(float(row["max_abs_delta_before_origin"]) for row in invariance) == 0.0
        )
        source_ok = (
            sha256(source) == receipt["source"]["sha256"]
            and input_manifest["source"]["sha256"] == receipt["source"]["sha256"]
            and target_manifest["source"]["sha256"] == receipt["source"]["sha256"]
        )
        current_platform = {
            "system": platform.system(),
            "machine": platform.machine(),
        }
        reference_platform_match = current_platform == receipt["reference_platform"]
        expected_runtime = receipt["reproduction_environment"]
        contract = receipt["build_contract"]
        manifest_errors = []
        for name, manifest, builder_path, expected_protocol in (
            (
                "input",
                input_manifest,
                "scripts/build_causal_forecast_dataset.py",
                "causal_rolling_origin_v1",
            ),
            (
                "target",
                target_manifest,
                "scripts/build_causal_smoothed_targets.py",
                "causal_smoothed_target_v1",
            ),
        ):
            if manifest.get("protocol") != expected_protocol:
                manifest_errors.append(f"{name} protocol")
            if manifest.get("builder") != {
                "path": builder_path,
                "sha256": builder_hashes[builder_path],
            }:
                manifest_errors.append(f"{name} builder provenance")
            runtime = manifest.get("runtime", {})
            if runtime.get("python") != expected_runtime["python"]:
                manifest_errors.append(f"{name} Python runtime")
            if runtime.get("packages") != expected_runtime["packages"]:
                manifest_errors.append(f"{name} package runtime")
            if runtime.get("platform") != current_platform:
                manifest_errors.append(f"{name} platform runtime")
            for key, value in expected_runtime["serialization"].items():
                if manifest.get("serialization", {}).get(key) != value:
                    manifest_errors.append(f"{name} serialization {key}")
            if manifest.get("build_parameters") != contract[f"{name}_builder_parameters"]:
                manifest_errors.append(f"{name} build parameters")
            for key, value in contract["date_window"].items():
                if manifest.get("date_window", {}).get(key) != value:
                    manifest_errors.append(f"{name} date window {key}")
            for key, value in contract["split"].items():
                if manifest.get("split", {}).get(key) != value:
                    manifest_errors.append(f"{name} split {key}")
            for output_key, expected_schema in contract["output_schema"][name].items():
                output = manifest.get("outputs", {}).get(output_key, {})
                for key, value in expected_schema.items():
                    if output.get(key) != value:
                        manifest_errors.append(f"{name} {output_key} schema {key}")

        manifest_outputs = {
            "dam_2h_causal_dx_only.csv": input_manifest["outputs"]["dx_only"],
            "dam_2h_causal_dx_engineered_env.csv": input_manifest["outputs"]["dx_engineered_env"],
            "dam_2h_causal_dx_raw_env.csv": input_manifest["outputs"]["dx_raw_env"],
            "raw_dx_target_observed_values.csv": input_manifest["outputs"]["target"],
            "dam_2h_target_observed_mask.csv": input_manifest["outputs"]["mask"],
            "causal_smoothed_dx_target.csv": target_manifest["outputs"]["causal_target"],
            "dam_2h_causal_smoothed_target_mask.csv": target_manifest["outputs"]["causal_mask"],
        }
        for name, output_record in manifest_outputs.items():
            if Path(output_record.get("path", "")).name != name:
                manifest_errors.append(f"{name} manifest role")
            if output_record.get("sha256") != actual_hashes[name]:
                manifest_errors.append(f"{name} manifest sha256")
        target_dimension = contract["output_schema"]["target"]["causal_target"][
            "feature_columns"
        ]
        if input_manifest.get("target", {}).get("dimension") != target_dimension:
            manifest_errors.append("input target dimension")
        if target_manifest.get("target_dimension") != target_dimension:
            manifest_errors.append("target dimension")
        causal_filter = target_manifest.get("filter", {}).get("causal", {})
        if causal_filter.get("lookahead_steps") != 0 or causal_filter.get("lookahead_hours") != 0.0:
            manifest_errors.append("target causal lookahead")

        if (
            failed_builders
            or not invariance_ok
            or not source_ok
            or manifest_errors
        ):
            raise ValueError(
                "zero-lookahead verification failed: "
                f"output_hashes={failed_hashes}, builder_hashes={failed_builders}, "
                f"invariance_ok={invariance_ok}, source_ok={source_ok}, "
                f"manifest_errors={manifest_errors}, "
                f"reference_platform_match={reference_platform_match}"
            )

        output_validation_mode = (
            "reference_output_sha256"
            if not failed_hashes
            else "platform_manifest_provenance"
        )

    report = {
        "status": "pass",
        "mode": "zero_lookahead_public_rebuild",
        "source_sha256": receipt["source"]["sha256"],
        "builder_sha256": builder_hashes,
        "output_sha256": actual_hashes,
        "output_validation": {
            "mode": output_validation_mode,
            "reference_output_sha256_match": not bool(failed_hashes),
            "reference_platform": receipt["reference_platform"],
            "generation_platform": current_platform,
            "reference_hash_mismatches": failed_hashes,
        },
        "target_suffix_perturbations": {
            "passed": 9,
            "total": 9,
            "maximum_pre_origin_change": 0.0,
        },
        "reproduction_environment": receipt["reproduction_environment"],
        "claim_boundary": receipt["claim"],
    }
    ARTIFACTS.mkdir(parents=True, exist_ok=True)
    output = ARTIFACTS / "zero_lookahead_check_report.json"
    output.write_text(json.dumps(report, indent=2), encoding="utf-8")
    if output_validation_mode == "reference_output_sha256":
        print("PASS: zero-lookahead inputs and target match the frozen reference hashes.")
    else:
        print(
            "PASS: zero-lookahead outputs carry a complete frozen-builder, source, "
            "runtime, and platform manifest chain."
        )
    print("PASS: all 9 target suffix-perturbation checks have exact pre-origin change 0.0.")
    return output


def common_damxer(args: argparse.Namespace, variant: str) -> list[str]:
    command = [
        sys.executable,
        "scripts/run_paper_multiseed.py",
        "--data-root",
        str(INPUTS),
        "--target-csv",
        str(TARGET),
        "--mask-csv",
        str(MASK),
        "--output-dir",
        str(ARTIFACTS / variant),
        "--strict-paper-shape",
        "--variant",
        variant,
        "--device",
        args.device,
        "--gpu",
        str(args.gpu),
        "--seeds",
        args.seeds,
    ]
    if args.allow_dirty_code:
        command.append("--allow-dirty-code")
    return command


def ensure_tslib(path: Path) -> None:
    config = json.loads(CONFIG.read_text(encoding="utf-8"))
    required = config["tslib"]["required_commit"]
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        run(["git", "clone", config["tslib"]["repository"], str(path)])
    run(["git", "-C", str(path), "checkout", required])
    actual = subprocess.check_output(["git", "-C", str(path), "rev-parse", "HEAD"], text=True).strip()
    if actual != required:
        raise RuntimeError(f"Time-Series-Library is at {actual}, expected {required}")


def run_training(args: argparse.Namespace) -> None:
    ensure_training_imports()
    ARTIFACTS.mkdir(parents=True, exist_ok=True)
    for variant in ("full", "no_lag_env", "no_env"):
        run(common_damxer(args, variant))
    if args.mode == "damxer":
        print("DamXer retraining finished. Baselines were not rerun in --mode damxer.")
        return

    tslib = Path(args.tslib_root).resolve()
    ensure_tslib(tslib)
    for profile, output in (("dx_only", "baselines-dx"), ("raw_env", "baseline-raw-env")):
        command = [
            sys.executable,
            "scripts/run_paper_baselines.py",
            "--profile",
            profile,
            "--data-root",
            str(INPUTS),
            "--target-csv",
            str(TARGET),
            "--mask-csv",
            str(MASK),
            "--output-dir",
            str(ARTIFACTS / output),
            "--tslib-root",
            str(tslib),
            "--device",
            args.device,
            "--gpu",
            str(args.gpu),
            "--seeds",
            args.seeds,
        ]
        if args.allow_dirty_code:
            command.append("--allow-dirty-code")
        run(command)

    seeds = sorted(int(value) for value in args.seeds.replace(" ", ",").split(",") if value)
    if seeds != FROZEN_SEEDS:
        print("Skipping aggregate acceptance check because this was not the frozen five-seed set.")
        return
    run(
        [
            sys.executable,
            "scripts/verify_paper_results.py",
            "--damxer-full",
            str(ARTIFACTS / "full" / "summary.json"),
            "--damxer-reduced",
            str(ARTIFACTS / "no_lag_env" / "summary.json"),
            "--damxer-no-env",
            str(ARTIFACTS / "no_env" / "summary.json"),
            "--dx-baselines",
            str(ARTIFACTS / "baselines-dx" / "aggregate.json"),
            "--raw-env",
            str(ARTIFACTS / "baseline-raw-env" / "aggregate.json"),
            "--atol",
            str(args.atol),
            "--output",
            str(ARTIFACTS / "fresh_training_verification.json"),
        ]
    )


def main() -> None:
    args = parse_args()
    data_records = validate_data()
    aggregates, checks = recompute_ledger()
    output = write_check_report(data_records, aggregates, checks, print_json=args.json)
    print(f"Integrity report: {output}")
    if args.mode == "zero-lookahead":
        zero_output = run_zero_lookahead_check()
        print(f"Zero-lookahead report: {zero_output}")
    elif args.mode != "check":
        run_training(args)


if __name__ == "__main__":
    main()
