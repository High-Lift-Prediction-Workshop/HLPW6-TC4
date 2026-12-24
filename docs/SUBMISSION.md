# Package and email a TC4 pilot result

This private email route is for the **HLPW6 TC4 checkpoint pilot only**, not general workshop intake. Send one result for one official split and one prediction scope.

## Before packaging

- Check that the contact, method, split, scope and training declaration in `entry.json` describe the model you evaluated. The ZIP includes these details.
- Use a successful local `evaluate-entry` run against the native reference for **every test case** in the declared split. Either `surface_only` or `surface_and_volume` is valid on any of the 14 official splits. Do not submit a demo, a single-case diagnostic or a partial run.
- Review the HTML report and [score components](SCORING.md). If you change the declaration or predictions, run a fresh evaluation rather than editing the results.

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

Look for `"valid": true` and `submission.zip: OK`. On macOS, use `(cd "$run" && shasum -a 256 -c submission.zip.sha256)` for the checksum. If either check fails, resolve the error before sending. Do not edit, rename or recompress the files.

## Email only the two generated files

Email [neil@neilashton.co.uk](mailto:neil@neilashton.co.uk) **privately** with these two attachments from `$run/`:

- `submission.zip` — declaration, scores, per-case evidence, diagnostics and compact predicted profiles.
- `submission.zip.sha256` — the matching SHA-256 checksum.

Suggested subject: `HLPW6 TC4 pilot — <submission_id> — <split_id> — <prediction_scope>`.

Keep model checkpoints, native fields, prediction chunks, meshes, scoring support, evaluation directories and HTML reports local. Do not post the ZIP or checksum in a public issue or pull request.
