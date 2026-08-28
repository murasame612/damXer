# DamXer processed forecasting benchmark

## Scope

This dataset contains (i) an anonymized incomplete 289-channel monitoring table
used to train and evaluate the completion stage and (ii) the processed input,
target, and missingness-mask tables used by the frozen DamXer forecasting
experiment. It does not contain coordinates, project names, acquisition-system
identifiers, or an original-to-anonymized point mapping.

## Temporal coverage

- Sampling interval: 2 h
- Authorized incomplete source table: 10448 timestamps from
  2024-01-01 00:00 through 2026-05-20 14:00
- Forecasting benchmark: 8400 timestamps from
  2024-01-01 00:00 through 2025-11-30 22:00
- Split: chronological 70/10/20

Calendar timestamps and point-label policy must match the data-owner approval
for the released version. If the approved release uses relative time or
deterministic point aliases, the manifest and code configuration must be
versioned with that transformation.

## Files

- `source/anonymized_monitoring_2h_incomplete.csv`: 10448 timestamps and 289
  anonymized H, seeP, dx, dy, and temperature channels. NaN cells encode the
  original missingness used by the completion stage.
- `inputs/dam_2h_saits_dx_only_nomask.csv`: continuous completed histories for
  89 horizontal-displacement channels.
- `inputs/dam_2h_saits_dx_engineered_env_nomask.csv`: the same 89 channels,
  followed by 79 engineered hydraulic, seepage, thermal, and time features.
- `inputs/dam_2h_saits_dx_raw_env_nomask.csv`: the same 89 channels, followed
  by 111 completed original hydraulic, seepage, and temperature channels.
- `targets/filtered_response.csv`: Median(5) and Savitzky--Golay(9, 3)
  structural-response target for the same 89 channels.
- `targets/dam_2h_filtered_response_observed_mask.csv`: target mask where `0`
  denotes an original observation and `1` denotes an originally missing value
  excluded from supervised loss and metrics.

## Intended use

The package supports reproduction and extension of the paper's processed
forecasting protocol. It also provides a source-to-target zero-lookahead build
for rolling-origin forecasting research. The released data are a single-site
reference benchmark, not a raw sensing archive or a multi-dam benchmark.

## Limitations and responsible use

The data originate from one earth-rockfill-dam case. The canonical
`filtered_response.csv` is an offline retrospective evaluation target; the
separate zero-lookahead builder provides the historical-only alternative.
Engineered environmental features do not establish causal physical mechanisms.
Users must not attempt to re-identify the project, infer protected operational
details, or combine the trajectories with external sources for site discovery.

## Code

The model, frozen configuration, schema, synthetic verification example,
evaluation pipeline, and canonical data files are maintained together at
`https://github.com/murasame612/damXer`.

## License and citation

The authorized anonymized monitoring data and processed benchmark files under
`data/paper/**` are licensed under the
[Creative Commons Attribution 4.0 International License](../data/paper/LICENSE).
The license permits sharing and adaptation for any purpose, including
commercial use, provided that appropriate credit is given, the license is
linked, and changes are indicated. Source code, configurations, and
documentation remain under the repository's MIT License. Cite the accompanying
DamXer paper when using this benchmark.
