# Native scoring support

The [TC4 evaluator](RELEASE_STATUS.md) scores predictions on the original HiLiftAeroML mesh. It reads reference fields and geometry directly from native VTU files. You do not need to export a second set of reference arrays or install the VTK Python package, PhysicsNeMo or a GPU for scoring.

Measure [training and inference compute](COMPUTE.md) separately. Fetching, installing and checking scoring support are outside the inference timing window.

## Install and check one case

Use the shell variables from the [quickstart](PARTICIPANT_QUICKSTART.md) after declaring your entry and selecting a test case. Use a separate support directory for each split and scope. These commands specify the HLPW6 release source explicitly:

```sh
source_url=https://github.com/High-Lift-Prediction-Workshop/HLPW6-TC4/releases/download/hiliftaeroml-compact-profiles-v3
hlpw6-aiml fetch-data "$entry" "$data" --case "$case_id" --dry-run
hlpw6-aiml fetch-support "$entry" "$support" --data "$data" --source "$source_url" --case "$case_id" --dry-run
```

Review the sizes before repeating the commands without `--dry-run`, in order. `fetch-data` stages the pinned native archives; skip it if you already have matching extracted VTUs. `fetch-support` reads the distribution manifest, installs the HLPW6 compact-v3 metadata and profiles, and obtains the matching stencils and dual-area weights. Its dry run reports sizes before local reuse.

```sh
hlpw6-aiml check-support "$entry" --support "$support" --case "$case_id"
```

For the complete entry, repeat the downloads and check without `--case "$case_id"`. `check-support` verifies inputs, including VTU sizes and hashes, without reading predictions or calculating scores. `hlpw6-aiml check-profile-support "$support/profiles" --case "$case_id"` checks compact profiles only.

## What the evaluator reads

- **Split and scope:** `index.json`, `truth-bundle.json` and `recipe.json` bind the selected test set and reference recipe. The CLI derives the support identity as `<split_id>--<prediction_scope>`. The [compact-v3 binding](../contract/fluidsbench-profile-binding.json) identifies the profile manifest and distribution.
- **Both scopes:** `cases/<case_id>/` contains `case.json`, `native-case.json`, the boundary VTU, reference CSV, float32 nodal dual areas and Cp cut stencils. The evaluator uses the pinned recipe for `p_inf`, `q_inf` and `u_inf`, and the case CSV for `q_ref`, angle, reference area, chord and moment reference.
- **Surface and volume:** the volume VTU, `volume-zero-fill-witness.json` and velocity stencils are also required. The evaluator checks the excluded raw IDs against the original float32 `avg(P) == 0` rows, **before** normalization. A zero predicted or normalized pressure is not an exclusion.

## What your checkpoint must supply

Use `PredictionWriter` to write `entry/cases/<case_id>/<domain>/manifest.json` and its NPY chunks. Each chunk needs original zero-based `int64` `raw_point_ids` and finite **float32** fields in the `hiliftaeroml_nondimensional` basis:

| Domain | `pressure` (N) | Vector (N × 3) | Coverage |
|---|---|---|---|
| `surface` | `(P - p_inf) / q_inf` | `wall_shear = tau_wall / q_inf` | Every boundary point, including zero-weight points |
| `volume` | `(P - p_inf) / q_inf` | `velocity = U / u_inf` | Every valid volume point, without renumbering |

Supply each required ID exactly once across all chunks. The evaluator checks array hashes and coverage, then uses scratch files to put predictions in native order. It derives [loads, profiles and diagnostics](SCORING.md) from those fields; do not supply sampled cuts or region labels instead.
