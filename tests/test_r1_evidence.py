from __future__ import annotations

import csv
import hashlib
import json
import statistics
import tempfile
import unittest
from pathlib import Path

from scripts.run_paper_multiseed import (
    validate_zero_lookahead_manifests,
    zero_lookahead_expected_hashes,
)


REPO = Path(__file__).resolve().parents[1]
RESULTS = REPO / "results" / "r1"


def read_csv(name: str) -> list[dict[str, str]]:
    with (RESULTS / name).open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


class R1EvidenceTests(unittest.TestCase):
    def test_retrospective_summary_reaggregates_from_seed_rows(self) -> None:
        seed_rows = read_csv("retrospective_damxer_patchtst_per_seed.csv")
        summary = {
            row["model"]: row
            for row in read_csv("retrospective_damxer_patchtst_summary.csv")
        }
        for model in ("DamXer", "PatchTST"):
            selected = [row for row in seed_rows if row["model"] == model]
            for seed_field, summary_mean, summary_sd in (
                ("standardized_mse", "standardized_mse_mean", "standardized_mse_sd"),
                ("pooled_mae_mm", "pooled_mae_mm_mean", "pooled_mae_mm_sd"),
                ("pooled_rmse_mm", "pooled_rmse_mm_mean", "pooled_rmse_mm_sd"),
            ):
                values = [float(row[seed_field]) for row in selected]
                self.assertAlmostEqual(statistics.mean(values), float(summary[model][summary_mean]), places=11)
                self.assertAlmostEqual(statistics.stdev(values), float(summary[model][summary_sd]), places=11)

        channels = read_csv("retrospective_damxer_patchtst_channels.csv")
        self.assertEqual(sum(row["damxer_mean_win"] == "True" for row in channels), 64)

    def test_forecast_origin_summary_reaggregates_from_seed_rows(self) -> None:
        seed_rows = read_csv("forecast_origin_raw_target_per_seed.csv")
        summary = {
            row["model"]: row
            for row in read_csv("forecast_origin_raw_target_summary.csv")
        }
        for model in ("DamXer", "GRU", "LSTM"):
            selected = [row for row in seed_rows if row["model"] == model]
            for seed_field, summary_mean, summary_sd in (
                ("test_standardized_mse", "test_standardized_mse_mean", "test_standardized_mse_sd"),
                ("pooled_mae_mm", "pooled_mae_mm_mean", "pooled_mae_mm_sd"),
                ("pooled_rmse_mm", "pooled_rmse_mm_mean", "pooled_rmse_mm_sd"),
            ):
                values = [float(row[seed_field]) for row in selected]
                self.assertAlmostEqual(statistics.mean(values), float(summary[model][summary_mean]), places=11)
                self.assertAlmostEqual(statistics.stdev(values), float(summary[model][summary_sd]), places=11)

        channels = read_csv("forecast_origin_raw_target_channels.csv")
        self.assertEqual(sum(row["damxer_mean_channel_win_vs_gru"] == "True" for row in channels), 87)
        self.assertEqual(sum(row["damxer_mean_channel_win_vs_lstm"] == "True" for row in channels), 84)

    def test_zero_lookahead_receipt_matches_public_builders_and_audit(self) -> None:
        receipt = json.loads(
            (REPO / "release" / "zero_lookahead_protocol.json").read_text(encoding="utf-8")
        )
        for relative, expected in receipt["builders"].items():
            self.assertEqual(sha256(REPO / relative), expected)
        requirements = receipt["reproduction_environment"]["requirements"]
        self.assertEqual(sha256(REPO / requirements["path"]), requirements["sha256"])

        rows = read_csv("zero_lookahead_target_audit.csv")
        self.assertEqual(len(rows), 9)
        self.assertTrue(all(row["passed"] == "True" for row in rows))
        self.assertEqual(max(float(row["max_abs_delta_before_origin"]) for row in rows), 0.0)
        audit = receipt["audits"]["public_target_suffix_perturbations"]
        self.assertEqual(audit["passed"], 9)
        self.assertEqual(audit["maximum_pre_origin_change"], 0.0)

    def test_zero_lookahead_protocol_rejects_wrong_target_role(self) -> None:
        paths = {
            "dx": Path("dam_2h_causal_dx_only.csv"),
            "engineered": Path("dam_2h_causal_dx_engineered_env.csv"),
            "target": Path("raw_dx_target_observed_values.csv"),
            "mask": Path("dam_2h_causal_smoothed_target_mask.csv"),
        }
        with self.assertRaisesRegex(ValueError, "zero-lookahead target must be"):
            zero_lookahead_expected_hashes(paths)

    def test_platform_manifest_chain_authenticates_local_output_hashes(self) -> None:
        receipt = json.loads(
            (REPO / "release" / "zero_lookahead_protocol.json").read_text(encoding="utf-8")
        )
        runtime = {
            "python": receipt["reproduction_environment"]["python"],
            "platform": {"system": "Linux", "machine": "x86_64"},
            "packages": receipt["reproduction_environment"]["packages"],
        }
        serialization = receipt["reproduction_environment"]["serialization"]
        contract = receipt["build_contract"]
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            input_dir = root / "inputs"
            target_dir = root / "targets"
            input_dir.mkdir()
            target_dir.mkdir()
            paths = {
                "dx": input_dir / "dam_2h_causal_dx_only.csv",
                "engineered": input_dir / "dam_2h_causal_dx_engineered_env.csv",
                "target": target_dir / "causal_smoothed_dx_target.csv",
                "mask": target_dir / "dam_2h_causal_smoothed_target_mask.csv",
            }
            for role, path in paths.items():
                path.write_text(f"date,{role}\n2024-01-01,{len(role)}\n", encoding="utf-8")
            records = {
                role: {"sha256": sha256(path)} for role, path in paths.items()
            }
            input_manifest = {
                "protocol": "causal_rolling_origin_v1",
                "builder": {
                    "path": "scripts/build_causal_forecast_dataset.py",
                    "sha256": receipt["builders"]["scripts/build_causal_forecast_dataset.py"],
                },
                "runtime": runtime,
                "build_parameters": dict(contract["input_builder_parameters"]),
                "source": {"sha256": receipt["source"]["sha256"]},
                "date_window": contract["date_window"],
                "split": contract["split"],
                "serialization": serialization,
                "target": {
                    "dimension": contract["output_schema"]["input"]["dx_only"][
                        "feature_columns"
                    ]
                },
                "outputs": {
                    "target": contract["output_schema"]["input"]["target"],
                    "dx_only": {
                        "path": str(paths["dx"]),
                        "sha256": records["dx"]["sha256"],
                        **contract["output_schema"]["input"]["dx_only"],
                    },
                    "dx_engineered_env": {
                        "path": str(paths["engineered"]),
                        "sha256": records["engineered"]["sha256"],
                        **contract["output_schema"]["input"]["dx_engineered_env"],
                    },
                    "dx_raw_env": contract["output_schema"]["input"]["dx_raw_env"],
                    "mask": contract["output_schema"]["input"]["mask"],
                },
            }
            target_manifest = {
                "protocol": "causal_smoothed_target_v1",
                "builder": {
                    "path": "scripts/build_causal_smoothed_targets.py",
                    "sha256": receipt["builders"]["scripts/build_causal_smoothed_targets.py"],
                },
                "runtime": runtime,
                "build_parameters": dict(contract["target_builder_parameters"]),
                "source": {"sha256": receipt["source"]["sha256"]},
                "date_window": contract["date_window"],
                "split": contract["split"],
                "serialization": serialization,
                "target_dimension": contract["output_schema"]["target"]["causal_target"][
                    "feature_columns"
                ],
                "filter": {"causal": {"lookahead_steps": 0, "lookahead_hours": 0.0}},
                "outputs": {
                    "causal_target": {
                        "path": str(paths["target"]),
                        "sha256": records["target"]["sha256"],
                        **contract["output_schema"]["target"]["causal_target"],
                    },
                    "causal_mask": {
                        "path": str(paths["mask"]),
                        "sha256": records["mask"]["sha256"],
                        **contract["output_schema"]["target"]["causal_mask"],
                    },
                },
                "future_invariance": [
                    {"max_abs_delta_before_origin": 0.0, "passed": True}
                    for _ in range(9)
                ],
                "all_causal_future_invariance_passed": True,
            }
            (input_dir / "manifest.json").write_text(
                json.dumps(input_manifest), encoding="utf-8"
            )
            (target_dir / "manifest.json").write_text(
                json.dumps(target_manifest), encoding="utf-8"
            )

            result = validate_zero_lookahead_manifests(paths, records, receipt)
            self.assertEqual(result["mode"], "platform_manifest_provenance")

            input_manifest["build_parameters"]["train_end_index"] = 1
            (input_dir / "manifest.json").write_text(
                json.dumps(input_manifest), encoding="utf-8"
            )
            with self.assertRaisesRegex(ValueError, "input manifest build parameters"):
                validate_zero_lookahead_manifests(paths, records, receipt)
            input_manifest["build_parameters"]["train_end_index"] = 0
            (input_dir / "manifest.json").write_text(
                json.dumps(input_manifest), encoding="utf-8"
            )

            paths["target"].write_text("tampered\n", encoding="utf-8")
            tampered_records = dict(records)
            tampered_records["target"] = {"sha256": sha256(paths["target"])}
            with self.assertRaisesRegex(ValueError, "target manifest output sha256"):
                validate_zero_lookahead_manifests(paths, tampered_records, receipt)


if __name__ == "__main__":
    unittest.main()
