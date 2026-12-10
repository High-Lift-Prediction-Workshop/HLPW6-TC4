# HLPW6 AI/ML participant guide

This workflow is for the **6th High Lift Prediction Workshop AI/ML Technical Working Group** using **HiLiftAeroML**. Version 0.2.0 is a preview; read [release status](RELEASE_STATUS.md) before planning a workshop run.

## 1. Install

Install Python 3.12 and `uv`, then:

```sh
git clone --branch tc4-corvid-pilot https://github.com/High-Lift-Prediction-Workshop/HLPW6-TC4.git
cd HLPW6-TC4
uv sync --frozen
uv run hlpw6-aiml list-splits
```

## 2. Declare an entry

```sh
uv run hlpw6-aiml init-entry ./var/my-entry \
  --split single_aoa_12 --scope surface_only --submission-id team-method-v1 \
  --method-name 'My model' --contact-email participant@example.org
```

Use `surface_and_volume` for both domains. Surface-only entries earn no volume points; the remaining weights stay fixed. Their maximum is **60/100**, compared with **100/100** for complete surface-plus-volume entries. Missing volume metrics are `null` and display **Not submitted**. See [scoring definitions](SCORING.md) for the weights and reductions.

Every entry must cover the **complete test set** for its declared split, in the evaluation order recorded in the entry. This inherited order differs from the published dataset's test ordering; membership is identical. For the pilot, use the 36-case `single_aoa_12` split if it matches your trained model, or agree a different official split with the organiser. The 360-case `full` split is the common workshop comparison. Full training and validation lists are pinned in [`contract/splits/`](../contract/splits/).

### Training declaration

Training regimes remain distinct even when they share a test set.

The initial entry declares training from scratch on the official training data. Edit the declaration if using a pretrained model:

| `training_regime` | `target_data_used` | `external_pretraining` | `pretraining_data` |
|---|---|---|---|
| `from_scratch` | `official_train` | `false` | empty list |
| `pretrained_zero_shot` | `none` | `true` | named datasets |
| `pretrained_official_train` | `official_train` | `true` | named datasets |

Pretraining entries can be names or objects with `name` and an optional HTTP(S) `url`. Describe the model and training procedure in optional `methodology`.

### Custom splits

Custom split IDs require explicit train, validation and test lists with no overlap; their test cases must come from the pinned 1,355-case evaluation universe. Custom results are compared only with identical case and training definitions.

## 3. Write predictions

Download only the domains needed by the declared scope. Inspect the size first:

```sh
uv run hlpw6-aiml fetch-data ./var/my-entry ./data --dry-run
# Optional one-case download, selecting an ID from entry.json:
uv run hlpw6-aiml fetch-data ./var/my-entry ./data --case geo_LHC001_AoA_20
```

Downloads use immutable repository paths, sizes and SHA-256 hashes. The command downloads native VTU archives; it does not prepare the organiser scoring support, run a model or automatically extract the multi-gigabyte datasets. Dataset metadata, mesh normalization and reference quantities must also follow the published HiLiftAeroML recipe.

Native points are points on the original CFD mesh. Predict **all native surface points**, with no surface sampling. For volume, predict every valid native point, retaining the original raw VTU IDs. Raw Float32 `avg(P) == 0` identifies excluded volume rows. Do not renumber valid volume points.

| Domain | Array | Shape | Basis |
|---|---|---|---|
| Surface | `pressure` | N | `(P - p_inf) / q_inf` |
| Surface | `wall_shear` | N × 3 | `tau_wall / q_inf` |
| Volume | `pressure` | N | `(P - p_inf) / q_inf` |
| Volume | `velocity` | N × 3 | `U / abs(U_inf)` |

Predictions are finite floating-point arrays. Raw point IDs are int64. Write model outputs using the model-independent adapter:

```python
from hlpw6_aiml.predictions import PredictionWriter

writer = PredictionWriter(
    'var/my-entry/cases/geo_LHC001_AoA_20/surface', 'surface'
)
# Repeat for every chunk of model output. Arrays below come from your model.
writer.write_chunk(raw_point_ids, pressure=predicted_cp, wall_shear=predicted_cf)
writer.finish()
```

For volume use a separate `.../<case_id>/volume` writer with `pressure` and `velocity`. Chunk order is flexible; coverage must be exact, with no unknown, excluded, duplicate or missing IDs. A surface-only entry needs no volume prediction directory. Do not submit independently fitted force coefficients: they are integrated from the surface fields.

## 4. Evaluate and inspect

**Scoring support** contains the reference arrays, weights, geometry and interpolation data used by the evaluator. Download the compact profile archive from the [FluidsBench prerelease](https://github.com/FluidsBench/fluidsbench-submission/releases/tag/hiliftaeroml-rebuilt-profile-support-v2-preview) and follow its checksum and extraction instructions. Obtain the separate native scoring inputs from the organiser as described in [release status](RELEASE_STATUS.md).

```sh
uv run hlpw6-aiml validate-entry ./var/my-entry
uv run hlpw6-aiml evaluate-entry ./var/my-entry \
  --support /path/to/validated-hlpw6-support \
  --profile-support /path/to/rebuilt-compact-support --output ./output/my-entry
uv run hlpw6-aiml report ./output/my-entry --output ./var/my-report.html
```

Before the complete run, check a case from your entry:

```sh
uv run hlpw6-aiml evaluate-case ./var/my-entry CASE_ID \
  --support /path/to/validated-hlpw6-support \
  --profile-support /path/to/rebuilt-compact-support \
  --output ./var/first-case
```

Replace `CASE_ID` with the exact ID you wrote predictions for. This produces a case diagnostic. Run the complete declared split to create an eligible submission ZIP.

Use `--scratch /path/with-space` to place native prediction memory maps on suitable storage. `--resume` reuses complete cases only for unchanged entry, support-index and prediction identities. Retain the full output directory while resuming. Changed inputs require a fresh output directory.

## 5. Package

```sh
uv run hlpw6-aiml package ./output/my-entry --profile-support /path/to/rebuilt-compact-support \
  --output ./var/team-method-v1-aoa12.zip
uv run hlpw6-aiml verify-package ./var/team-method-v1-aoa12.zip \
  --profile-support /path/to/rebuilt-compact-support
```

The submission ZIP contains the entry, aggregate scores, per-case evidence, compact predicted profiles and optional regional diagnostics. It excludes native fields, meshes, scoring truth, checkpoints and local working files. A SHA-256 sidecar accompanies the ZIP. Packaging is deterministic for identical result files.

## 6. Deliver

Send the original ZIP and its SHA-256 sidecar directly to the HLPW6 organiser via the private transfer method agreed for the pilot. If the ZIP is large, share a private download link. Keep native predictions and local reports on your computer. The organiser will confirm import and agree any public release of scores or profiles with your team.

## Offline smoke check

No dataset download is needed for this clearly labelled synthetic check:

```sh
uv run hlpw6-aiml demo ./var/demo --scope surface_only
uv run hlpw6-aiml evaluate-entry ./var/demo/entry --support ./var/demo/support \
  --output ./var/demo/result --demonstration
uv run hlpw6-aiml package ./var/demo/result --output ./var/demo.zip --allow-demonstration
uv run hlpw6-aiml verify-package ./var/demo.zip --allow-demonstration
```

Repeat in a new folder with `--scope surface_and_volume` to exercise volume. These fixtures are synthetic software checks and cannot be submitted as workshop results.
