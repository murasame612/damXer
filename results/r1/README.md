# R1 evidence package

This directory separates three questions that use different target protocols.
The numerical scales should be compared only within the same table.

## Public retrospective benchmark

[`retrospective_damxer_patchtst_summary.csv`](retrospective_damxer_patchtst_summary.csv)
updates the strongest generic baseline after repairing the PatchTST adapter and
rerunning a 30-proposal validation-only search. DamXer records a five-seed
standardized MSE of `0.179124` versus `0.188629` for corrected PatchTST, a
`5.04%` reduction with all five paired seed directions agreeing. In the
original displacement unit, pooled RMSE is `0.146312 mm` versus `0.152181 mm`,
a `3.86%` reduction. DamXer also has lower mean RMSE at 64 of 89 monitoring
channels, together with lower macro and upper-tail channel RMSE.

The per-seed and channel-level values are provided in the adjacent
`retrospective_*` files.

## Forecast-origin raw-target protocol

[`forecast_origin_raw_target_summary.csv`](forecast_origin_raw_target_summary.csv)
uses a separate one-sided information set and scores originally observed raw
displacement. DamXer obtains `0.157881 mm` pooled RMSE, compared with
`0.234401 mm` for the matched GRU and `0.208657 mm` for the matched LSTM. This
corresponds to reductions of `32.65%` and `24.33%`; DamXer has lower mean
channel RMSE at 87/89 and 84/89 channels, respectively.

## Zero-lookahead rolling prediction

The public source table can be transformed into a forecast-origin information
set with [`build_causal_forecast_dataset.py`](../../scripts/build_causal_forecast_dataset.py)
and a smooth zero-lookahead target with
[`build_causal_smoothed_targets.py`](../../scripts/build_causal_smoothed_targets.py).
The target at time `t` uses only samples at or before `t`. All nine released
suffix-perturbation checks have exact maximum pre-origin change `0.0`; a
separate R1 Prefix-cache audit likewise passed 36/36 post-origin perturbations.
The released rolling path uses the simpler historical-only LOCF builder.

Together, these results show that, after training-only initialization is
frozen, DamXer can issue rolling multi-step forecasts from information
available at each evaluated forecast origin. This provides the algorithmic
basis for online rolling inference and forecast refresh while the current
paper focuses on offline periodic assessment.

The frozen hashes and audit counts are recorded in
[`release/zero_lookahead_protocol.json`](../../release/zero_lookahead_protocol.json).
Machine-readable target checks, completion-arm results, and the frozen
Full/NoENV zero-lookahead metrics are provided in the adjacent
`zero_lookahead_*` and `forecast_origin_completion_audit.csv` files.
`zero_lookahead_model_metrics.csv` is an R1 evidence snapshot selected with a
physical-RMSE rule and 2% standardized-MSE guard; the public example runner
uses the original validation-standardized-MSE selector and does not regenerate
that snapshot.
