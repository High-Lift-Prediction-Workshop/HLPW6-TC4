# HLPW6 TC4 participant quickstart

**Submissions are open for the HLPW6 mini-workshop at AIAA SciTech on 13 January 2027.** Please send results as soon as possible and **no later than 7 January 2027**.

Use your own model to predict the full test set for **one of the 14 official splits**. Score those predictions locally against the native [HiLiftAeroML CFD data](https://huggingface.co/datasets/nvidia/HiLiftAeroML). The example uses the 22° surface split. For the 4° example, set `split=single_aoa_4` in step 2 if it matches your training.

**Before training or inference**, read the [required compute report](COMPUTE.md). Save training logs and measure the complete inference run, including all model components. Already scored? [Update your installation](COMPUTE.md#already-have-results) and go to step 7.

## 1. Install

Use Python 3.12 in a POSIX shell. No PhysicsNeMo, VTK or GPU is required for the participant tools. If you installed from the README, continue at step 2.

```sh
git clone https://github.com/High-Lift-Prediction-Workshop/HLPW6-TC4.git
cd HLPW6-TC4
python3.12 -m venv .venv
. .venv/bin/activate
python -m pip install .
hlpw6-aiml list-splits
```

## 2. Declare an entry

Stay in the checkout root and use the same shell throughout. Choose the `split_id` matching your training, even if another split shares its test set. Replace the example ID, method and email. Use a fresh run directory for each entry.

```sh
split=single_aoa_22
scope=surface_only                 # or surface_and_volume
submission_id=team-method-v1
run="var/$submission_id-$split-$scope"
entry="$run/entry"
support="$run/support"
data=data                          # or your existing HiLiftAeroML data root

hlpw6-aiml init-entry "$entry" --split "$split" --scope "$scope" \
  --submission-id "$submission_id" --method-name 'My model' \
  --contact-email team@example.org
```

Review `$entry/entry.json`. Keep `test_case_ids` complete and in the generated order. The first row below is the default. If you used pretraining, edit all four fields and list the source datasets by name.

| `training_regime` | `target_data_used` | `external_pretraining` | `pretraining_data` |
|---|---|---|---|
| `from_scratch` | `official_train` | `false` | `[]` |
| `pretrained_zero_shot` | `none` | `true` | e.g. `["Dataset A"]` |
| `pretrained_official_train` | `official_train` | `true` | e.g. `["Dataset A"]` |

Validate the declaration and select its first case for diagnostics. Validation does not check predictions.

```sh
hlpw6-aiml validate-entry "$entry"
python -c 'import json, sys; print(*json.load(sys.stdin)["test_case_ids"], sep="\n")' \
  < "$entry/entry.json" > "$run/cases.txt"
read -r case_id < "$run/cases.txt"
echo "$case_id"
```

## 3. Reuse or download native test data

Check space for archives, extracted files, predictions and temporary files. These plans show totals **before reuse**. The support plan reads the release's `distribution.json` over the network.

```sh
hlpw6-aiml fetch-data "$entry" "$data" --dry-run
hlpw6-aiml fetch-support "$entry" "$support" --data "$data" --dry-run
```

- **Already have extracted data?** Skip the archive download. `fetch-support` looks in `$data/<case_id>/` and `$data/` for `boundary_<case_id>.vtu`, `boundary_dual_area_<case_id>.npy` and, for `surface_and_volume`, `volume_<case_id>.vtu`. Use unmodified originals. Missing dual-area weights are downloaded automatically.
- **Have archives or need data?** Use the dataset-relative paths shown by `fetch-data --dry-run`. The command below reuses matching archives and downloads missing ones. It fetches test archives for your scope, not training data, and does not extract them. For a partially extracted dataset, add `--case "$case_id"` to fetch archives for just that case.

```sh
hlpw6-aiml fetch-data "$entry" "$data"
```

## 4. Install and check scoring support

`fetch-support` verifies and reuses native files or extracts the staged archives. It installs the matching metadata, interpolation stencils and compact profile support. The default is the [HLPW6 compact-v3 release](https://github.com/High-Lift-Prediction-Workshop/HLPW6-TC4/releases/tag/hiliftaeroml-compact-profiles-v3). Use `--source` to select a local mirror. See [native scoring support](NATIVE_SUPPORT.md) for a one-case download example.

```sh
hlpw6-aiml fetch-support "$entry" "$support" --data "$data"
hlpw6-aiml check-support "$entry" --support "$support"
```

Look for `inputs_verified`. This checks the reference inputs, not your model. Pass the same installed root as `--support` throughout. For a smaller first run, add `--case "$case_id"` to `fetch-data` (if needed), `fetch-support` and `check-support`. Repeat without the filter before full evaluation.

## 5. Export predictions and check one case

Run inference yourself. [Measure elapsed seconds and allocated device-seconds](COMPUTE.md#measure-one-complete-inference-run) for the complete split. Retain hardware, precision, preprocessing and mapping details. The exporter converts model outputs; it does not run a checkpoint. Following the [prediction format](PREDICTION_FORMAT.md), save nonempty, zero-padded chunks such as `outputs/<case_id>/surface-000001.npz` and, if needed, `volume-000001.npz`. Use a separate set of outputs for each model. The [inference example](../examples/export_inference.py) can also write directly to the entry; do not export the same domain twice.

Each NPZ contains exactly three arrays: `raw_point_ids`, `pressure` and the vector for its domain. All predicted values must be finite.

| Key | Type and shape | Values |
|---|---|---|
| `raw_point_ids` | `int64 (N,)` | Original zero-based VTU point IDs |
| `pressure` | `float32 (N,)` | `(P - p_inf) / q_inf` in both domains |
| `wall_shear` | `float32 (N, 3)` | Surface only: `tau_wall / q_inf` |
| `velocity` | `float32 (N, 3)` | Volume only: `U / abs(U_inf)` |

For this exporter, IDs must increase strictly within and across chunks for each domain. Cover every surface point once, including zero-area points. For volume, skip only rows where the **raw reference** Float32 `avg(P) == 0`, never rows selected by predicted pressure. Do not renumber the remaining points.

```sh
export_case() {
  python scripts/export_predictions.py --entry "$entry" --case-id "$1" \
    --domain surface "outputs/$1"/surface-*.npz || return 1
  if [ "$scope" = surface_and_volume ]; then
    python scripts/export_predictions.py --entry "$entry" --case-id "$1" \
      --domain volume "outputs/$1"/volume-*.npz || return 1
  fi
}
export_case "$case_id"
hlpw6-aiml evaluate-case "$entry" "$case_id" --support "$support" \
  --output "$run/first-case"
```

Inspect `$run/first-case/case.json`. This is a diagnostic, not a submission. The exporter writes `manifest.json` and arrays under `$entry/cases/<case_id>/<domain>/` and refuses to overwrite an existing domain.

## 6. Score the complete split

Prepare the remaining chunks and make sure support covers the whole split. The loop skips the case already exported. If an export fails, correct it and export only the missing domains before scoring.

```sh
while read -r id; do
  [ "$id" = "$case_id" ] && continue
  export_case "$id" || break
done < "$run/cases.txt"
```

```sh
hlpw6-aiml evaluate-entry "$entry" --support "$support" --output "$run/scored"
```

For large cases, add `--scratch` followed by an existing directory with space for temporary prediction files. **If interrupted**, keep the entire output directory, including `evaluation.json` and `working/`. Resume with the same entry, predictions, support, evaluator and environment:

```sh
hlpw6-aiml evaluate-entry "$entry" --support "$support" --output "$run/scored" --resume
```

Only verified, completed cases are reused. If inputs change, start with a fresh output directory instead.

## 7. Complete the mandatory compute report

Use the scored directory for this result. The command creates a template once.

```sh
hlpw6-aiml init-compute "$run/scored"
```

Edit `$run/scored/compute.json` using the [compute guide and example](COMPUTE.md#add-the-record-after-scoring). Enter training hours, device-hours and their basis for each stage, or identify upstream training. Supply measured inference seconds and device-seconds for every test case together. Check the rates before packaging.

```sh
hlpw6-aiml check-compute "$run/scored"
```

## 8. Inspect, package and email

```sh
hlpw6-aiml report "$run/scored" --support "$support" --case "$case_id" \
  --output "$run/report.html"
```

Open `$run/report.html` locally. `--case` selects the plotted Cp cuts and, for combined entries, speed profiles; it does not restrict the score. See `$run/scored/result.json` for totals and `$run/scored/metrics/cases.json` for individual cases. Regional diagnostics do not change the [score](SCORING.md). The maximum is **60/100** for surface only and **100/100** with volume.

Package the full result, verify the ZIP and check the checksum from its directory:

```sh
hlpw6-aiml package "$run/scored" --support "$support" --output "$run/submission.zip"
hlpw6-aiml verify-package "$run/submission.zip" --support "$support"
(cd "$run" && sha256sum -c submission.zip.sha256)
```

After [both checks pass](SUBMISSION.md), you can import `submission.zip` into the [optional local dashboard](../dashboard/README.md) to check compute metrics and compare your predictions with CFD profiles. Importing the ZIP does not send it.

**Email only `submission.zip` and `submission.zip.sha256`** directly to [neil@neilashton.co.uk](mailto:neil@neilashton.co.uk) by **7 January 2027**. Keep the checkpoint, full fields and HTML report local.
