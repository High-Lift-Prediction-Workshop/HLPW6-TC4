# HLPW6 Test Case 4 · HiLiftAeroML submissions

**Submissions are open for the HLPW6 AI/ML mini-workshop at AIAA SciTech on 13 January 2027.**
Please send your results as soon as possible and **no later than 7 January 2027**. The [AI/ML Technical Focus Group](https://aiaa-hlpw.org/HLPW6/TFG_AIML) will announce details for the full workshop separately.

[Dataset](https://huggingface.co/datasets/nvidia/HiLiftAeroML) · [Submission quickstart](docs/PARTICIPANT_QUICKSTART.md) · [Local dashboard](dashboard/README.md) · [Evaluation status](docs/RELEASE_STATUS.md)

**Training and inference compute reporting is mandatory for both scopes.** [Record your hardware, training cost and full-split inference time](docs/COMPUTE.md) as you work. Compute is reported separately from accuracy. If you already have a scored result, [update your tools and add the record](docs/COMPUTE.md#already-have-results).

Run your model on **one of the 14 official splits** that matches your training. Score every test case locally against the native HiLiftAeroML CFD reference. Choose either scope below.

| Prediction scope | Required native fields | Maximum score |
|---|---|---:|
| `surface_only` | Pressure and wall shear at every surface point | 60/100 |
| `surface_and_volume` | Surface fields plus pressure and velocity at every valid volume point | 100/100 |

Forces and profiles come from your fields. Missing volume metrics display **Not submitted** and contribute zero; the remaining weights do not increase. See [scoring](docs/SCORING.md).

## Install

Use Python 3.12 and pip. The participant tools need no PhysicsNeMo, VTK or GPU. Keep the checkout for the export script and example.

```sh
git clone https://github.com/High-Lift-Prediction-Workshop/HLPW6-TC4.git
cd HLPW6-TC4
python3.12 -m venv .venv
. .venv/bin/activate
python -m pip install .
hlpw6-aiml list-splits
```

## Submit a result

1. **[Follow the participant quickstart](docs/PARTICIPANT_QUICKSTART.md#2-declare-an-entry)** to declare your entry, reuse or download test data and install scoring support.
2. Time the full inference run. Use [the inference example](examples/export_inference.py) or export [prediction chunks](docs/PREDICTION_FORMAT.md) with `python scripts/export_predictions.py`. Check one case, then score the full split. Complete [`compute.json`](docs/COMPUTE.md#add-the-record-after-scoring) and review the local report.
3. **[Package the result and verify the ZIP and checksum](docs/SUBMISSION.md)**. You can also check the ZIP in the local dashboard below.
4. Email only `submission.zip` and `submission.zip.sha256` directly to [neil@neilashton.co.uk](mailto:neil@neilashton.co.uk). Keep your checkpoint, full predictions and HTML report local.

Want to check the installation without downloading CFD data? Try the [offline smoke check](docs/PARTICIPANT_GUIDE.md#offline-smoke-check).

## Optional local dashboard

[Browse CFD profiles or compare verified ZIPs](dashboard/README.md) on your own computer. From the repository root in a separate terminal:

```sh
cd dashboard
uv sync
uv run hlpw6-dashboard
```

Open [http://localhost:8080](http://localhost:8080) and import `submission.zip` to review your scores and compare predicted profiles with CFD. Importing the ZIP keeps it on your computer. Email the two verified files to submit.

Code: Apache-2.0. HiLiftAeroML data: CC BY 4.0. See [NOTICE](NOTICE) and [UPSTREAM.json](UPSTREAM.json) for attribution.
