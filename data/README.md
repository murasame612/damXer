# Data interface

The GitHub release has two layers: the anonymized incomplete monitoring table
used by the completion stage and the five frozen processed forecasting tables.
They are stored under `paper/source`, `paper/inputs`, and `paper/targets`. See
[`release/README.md`](../release/README.md) for assembly and hash checks.

Files under `paper/` are licensed under
[CC BY 4.0](paper/LICENSE). The repository source code, configurations, and
documentation remain under the root MIT License.

## Paper input files

The frozen clean-window experiment expects five aligned CSV files:

```text
<data-root>/dam_2h_saits_dx_only_nomask.csv
<data-root>/dam_2h_saits_dx_engineered_env_nomask.csv
<data-root>/dam_2h_saits_dx_raw_env_nomask.csv
<target-root>/filtered_response.csv
<target-root>/dam_2h_filtered_response_observed_mask.csv
```

All files must contain the same ordered timestamps in a first column named
`date`.

- `dam_2h_saits_dx_only_nomask.csv`: `date` followed by 89 continuous,
  SAITS-completed horizontal-displacement channels.
- `dam_2h_saits_dx_engineered_env_nomask.csv`: the same 89 displacement
  columns first and in identical order, followed by engineered hydraulic,
  seepage, and thermal features.
- `dam_2h_saits_dx_raw_env_nomask.csv`: the same 89 displacement columns first,
  followed by 111 completed original channels in hydraulic, seepage, and
  temperature family order. It contains no lag, rolling, slope, family
  aggregation, or calendar features.
- `filtered_response.csv`: `date` followed by the same 89 channel names. The
  target is Median(5) followed by Savitzky--Golay(9, 3).
- `dam_2h_filtered_response_observed_mask.csv`: `date` followed by
  `<channel>_masked` columns. A value of `1` means that the corresponding
  future target cell was not originally observed and must be excluded from
  loss and metrics; `0` means an originally observed cell.

For the reported experiment, each file contains 8400 timestamps sampled every
2 h from 2024-01-01 00:00 through 2025-11-30 22:00. The chronological
70/10/20 split yields 5065/745/1585 train/validation/test prediction origins
for DamXer and the 720-step raw-ENV control. The 192-step displacement-only
generic baselines yield 5593/745/1585 origins.

See `schema.json` for the machine-readable contract and
`examples/run_synthetic_smoke.py` for an executable synthetic example.

## Zero-lookahead companion protocol

The canonical processed tables above reproduce the retrospective paper
benchmark. The same released incomplete source table can also generate a
historical-only input set and a smooth zero-lookahead target:

```bash
python scripts/build_causal_forecast_dataset.py \
  --raw-csv data/paper/source/anonymized_monitoring_2h_incomplete.csv \
  --output-dir artifacts/zero-lookahead/inputs

python scripts/build_causal_smoothed_targets.py \
  --raw-csv data/paper/source/anonymized_monitoring_2h_incomplete.csv \
  --output-dir artifacts/zero-lookahead/targets
```

This companion path uses training-only fill constants, LOCF, shifted/trailing
features, and a trailing Median-5 plus right-aligned SG-9 target. After those
training-only constants are frozen, it supports evaluated rolling forecast
origins without post-origin input or target access.
Frozen output hashes and perturbation checks are listed in
[`release/zero_lookahead_protocol.json`](../release/zero_lookahead_protocol.json).
`./reproduce.sh zero-lookahead` enforces the frozen numerical runtime. Matching
reference SHA-256 values provide a byte-level check; otherwise the full frozen
builder/parameters/source/runtime/schema/output manifest chain is verified.
Pass `--input-protocol zero-lookahead --strict-paper-shape` to
`scripts/run_paper_multiseed.py` so the runner validates these files against
their own frozen protocol rather than the retrospective benchmark hashes.
