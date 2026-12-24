# HLPW6 TC4 · HiLiftAeroML checkpoint pilot

Run your model on an official HiLiftAeroML test split, score its predictions **locally against the native CFD reference**, and send a compact result to the HLPW6 AI/ML Technical Working Group. Your model checkpoint and full prediction fields stay with you.

The [public checkpoint pilot](docs/RELEASE_STATUS.md) covers **all 14 official splits** in both scopes. General workshop intake is not open. Choose the split that matches your training and cover its entire test set.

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

## Run the pilot

1. **[Follow the participant quickstart](docs/PARTICIPANT_QUICKSTART.md#2-declare-an-entry)** to declare your entry, reuse or download test data and install scoring support.
2. Run your own inference. Use [the inference example](examples/export_inference.py) or export [prediction chunks](docs/PREDICTION_FORMAT.md) with `python scripts/export_predictions.py`. Check one case, score the full split and review the local report.
3. **[Package and verify](docs/SUBMISSION.md)**, then email only `submission.zip` and `submission.zip.sha256` privately to [neil@neilashton.co.uk](mailto:neil@neilashton.co.uk).

Want to check the installation without downloading CFD data? Try the [offline smoke check](docs/PARTICIPANT_GUIDE.md#offline-smoke-check).

## Optional local dashboard

[Browse CFD profiles or compare verified ZIPs](dashboard/README.md) on your own computer. From the repository root in a separate terminal:

```sh
cd dashboard
uv sync
uv run hlpw6-dashboard
```

Open [http://localhost:8080](http://localhost:8080). Importing a ZIP does not submit it. The dashboard is not needed for scoring or submission.

Code: Apache-2.0. HiLiftAeroML data: CC BY 4.0. See [NOTICE](NOTICE) and [UPSTREAM.json](UPSTREAM.json) for attribution.
