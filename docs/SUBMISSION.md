# Submit a TC4 result for AIAA SciTech

**Submissions are open for the HLPW6 mini-workshop on 13 January 2027.** Please email your results as soon as possible and **no later than 7 January 2027**. The full workshop will have a separate call for submissions.

Send one result for one official split and one prediction scope per ZIP.

## Before packaging

- Check that the contact, method, split, scope and training declaration in `entry.json` describe the model you evaluated. The ZIP includes these details.
- Use a successful local `evaluate-entry` run against the native reference for **every test case** in the declared split. Either `surface_only` or `surface_and_volume` is valid on any of the 14 official splits. Do not submit a demo, a single-case diagnostic or a partial run.
- Review the HTML report and [score components](SCORING.md). If you change the declaration or predictions, run a fresh evaluation rather than editing the results.

## Required compute record

[Report training cost and measured full-split inference time](COMPUTE.md) for both scopes. Use the current tools. If you have already completed step 7 of the quickstart, skip to packaging. Otherwise, set `run` to your run directory and create the template once.

```sh
hlpw6-aiml init-compute "$run/scored"
```

Fill in `$run/scored/compute.json` with your measurements and run `hlpw6-aiml check-compute "$run/scored"`. Existing scored results can be repackaged without rescoring. Use a new destination for the ZIP and checksum if they already exist.

## Package and verify

Continue in the [quickstart](PARTICIPANT_QUICKSTART.md) shell. If you reopened it, activate the environment and set `run` to your actual run directory, for example:

```sh
. .venv/bin/activate
run=var/team-method-v1-single_aoa_22-surface_only
support="$run/support"
```

Package the **scored directory**, not the entry or the report. Use the same installed scoring support as the evaluation.

```sh
hlpw6-aiml package "$run/scored" --support "$support" --output "$run/submission.zip"
hlpw6-aiml verify-package "$run/submission.zip" --support "$support"
(cd "$run" && sha256sum -c submission.zip.sha256)
```

Check the compute summary. Verification rejects a missing or inconsistent compute record. Look for `"valid": true` and `submission.zip: OK`. On macOS, use `(cd "$run" && shasum -a 256 -c submission.zip.sha256)` for the checksum. If either check fails, resolve the error before sending. Do not edit, rename or recompress the files.

## Optional local check

Run the [TC4 dashboard locally](../dashboard/README.md) and import `submission.zip`. You can review your scores and compute metrics, then compare the predicted profiles with CFD. This step keeps the ZIP on your computer. You still need to email the two files below.

## Email only the two generated files

Email [neil@neilashton.co.uk](mailto:neil@neilashton.co.uk) **privately** with these two attachments from `$run/`:

- `submission.zip` — declaration, compute record, scores, per-case evidence, diagnostics and compact predicted profiles.
- `submission.zip.sha256` — the matching SHA-256 checksum.

Use a subject such as `HLPW6 TC4 SciTech — <submission_id> — <split_id> — <prediction_scope>`.

Keep model checkpoints, native fields, prediction chunks, meshes, scoring support, evaluation directories and HTML reports local. Do not post the ZIP or checksum in a public issue or pull request.
