# Required TC4 compute report

Every HiLiftAeroML submission must include **training cost and measured inference time** for the submitted model and workload. This applies to all 14 splits and both prediction scopes. Compute is self-reported and carries **no score weight**. Record the measurements while you run the model. The evaluator only sees your predictions and cannot time your model.

## Already have results?

Update the [TC4 tools](PARTICIPANT_QUICKSTART.md#1-install) to 0.4.0 or later. From a clean checkout on `main`, with your Python 3.12 environment active, run `git pull --ff-only` and `python -m pip install --upgrade .`. If you use the dashboard, update the same checkout and run `uv sync` in `dashboard/`.

Keep the original scored directory. **You can reuse existing scores and logs** if they cover the same model, split, scope and complete inference run. If the training log is incomplete, label a defensible estimate and explain it. If you lack full-split inference timings, time another pass of the same model and settings. You do not need to retrain. If you change the predictions or entry, evaluate them afresh.

If you already made a ZIP, create a new ZIP and checksum from the scored directory after completing the steps below. Use a fresh output directory or move the earlier pair aside. Never edit an archive. If you have already emailed a result or no longer have its scored directory, [contact Neil](mailto:neil@neilashton.co.uk) before repeating expensive work.

## Record training

Report one stage for each distinct training or tuning effort, including separate surface and volume models when applicable. Count a joint run once. Repeat the stage object in `training.stages` with a unique `id` as needed.

- For `performed_by_submitter`, report elapsed hours (`campaign_wall_time_hours`) and total allocated device-hours (`aggregate_device_hours`) across the runs in that stage. Set `measurement_basis` to `measured` for summed allocation records or `estimated` for an approximation. Explain the evidence, run count and any gaps in `measurement_notes`.
- Set `cost_scope` to `final_training`, `hyperparameter_search`, `mixed` or `other`. Avoid counting a final run twice if it was included in a search.
- For a checkpoint trained by others, identify the source in a `performed_upstream` stage using `upstream_reference`. Upstream training is excluded from your device-hours. A zero-shot entry can report upstream training alone. A fine-tuned entry must also report the training you performed. If you performed pretraining yourself, replace the suggested upstream stage with your own compute stage.

## Measure one complete inference run

1. Use the exact ordered test set and scope in your entry. Count each case once, even with multiple chunks or models. For `surface_and_volume`, include both domains. For `single_aoa_4`, measure all 36 cases.
2. Load checkpoints, compile and warm up first. Start timing before model-specific preprocessing and transfers. Include every forward pass, inverse transform, mapping to required native points and transfer of predictions back to host memory. Synchronize devices before stopping. Exclude file I/O, setup, scoring and packaging. For streamed cases, exclude time spent only on file I/O and describe the timing method.
3. Report elapsed seconds (`campaign_wall_time_seconds`) and summed allocated device-seconds (`aggregate_device_time_seconds`) for **the same run**. Include idle allocated time within the measurement. For parallel jobs use elapsed wall time across the workload and sum each job’s actual duration times its allocated devices. Peak concurrency times elapsed time can overstate cost.
4. Set `includes_preprocessing` and `includes_mapping` to `true` when included. Existing measurements covering the full test split may use `false` for an excluded step. Document boundaries, any reused caches, batching, software and exclusions in `measurement_notes`. Only results with both flags true can appear in the throughput plot. A single case, a subset of points, a sampled chunk or the evaluator runtime cannot stand in for full inference.
5. Set `execution.precision` to `fp64`, `fp32`, `tf32`, `fp16`, `bf16`, `mixed`, `other` or `unknown`. Explain mixed or uncertain values. Optionally report peak bytes on one device in `peak_device_memory_bytes` and state how they were measured. Leave it null if unavailable.

### Hardware for each stage and inference

Use `accelerator.type` of `gpu`, `cpu`, `tpu`, `other`, `mixed` or `unknown`. Supply the vendor and exact model where known. Use null for unconfirmed names, both names for unknown hardware, and the model for mixed hardware. Explain missing details or the mix in the notes. Use consistent device units throughout each measurement and state the unit for CPU work.

Give `devices_per_job` (null if variable or unknown) and `max_concurrent_device_count` (the largest simultaneous allocation across all jobs). Training and inference can use different hardware. Keep notes free of private machine names, access tokens and paths.

## Add the record after scoring

Continue in the [quickstart](PARTICIPANT_QUICKSTART.md) shell. Run once for the completed result.

```sh
hlpw6-aiml init-compute "$run/scored"
```

Edit `$run/scored/compute.json`. The command fills in the entry checksum, submission ID, split, scope and test count. Keep those fields unchanged. Fill the remaining fields with your own values. The [illustrative JSON fragment](../examples/compute.example.json) shows the training and inference sections only. You can also add an exact `total_parameter_count` at the top level if available.

In the example, two one-GPU workers finish 36 cases in 180 elapsed seconds. Their individual allocations last 180 and 144 seconds. That gives **0.2 cases/s**, **5 elapsed s/case** and **9 device-s/case**. The elapsed average describes throughput across the split, so it can differ from single-case latency. Four GPUs for 12 hours of training give **48 device-hours**.

```sh
hlpw6-aiml check-compute "$run/scored"
```

Check the displayed rates, then [package and verify](SUBMISSION.md#package-and-verify). The command includes `compute.json` in the checksummed ZIP. Email just the ZIP and its checksum. Keep the raw logs locally for review.

TC4 uses the [FluidsBench compute definitions](https://github.com/FluidsBench/fluidsbench-submission/blob/main/METHODOLOGY.md#hardware-and-compute) with a shorter workshop form. It does not require a FluidsBench submission or certify compliance with its repeated-run timing protocol.
