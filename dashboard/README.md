# HLPW6 TC4 · Local results dashboard

Browse HiLiftAeroML reference profiles without a submission, or import one or more `submission.zip` files to compare scores, training and inference compute, regional errors and predicted profiles. The dashboard runs **on your own computer**. It is optional and does not submit anything to HLPW6.

## Start

Use [uv](https://docs.astral.sh/uv/getting-started/installation/) and Python 3.12. Clone the whole repository: the dashboard uses the package verifier from the parent directory, not a separately downloaded evaluator.

```sh
git clone https://github.com/High-Lift-Prediction-Workshop/HLPW6-TC4.git
cd HLPW6-TC4/dashboard
uv sync
uv run hlpw6-dashboard
```

Open **[http://localhost:8080](http://localhost:8080)**. Stop with Ctrl+C. Use `--port 8081` if the port is occupied. The server listens on `127.0.0.1` only. Use a trusted single-user computer: there is no login. Do not expose the port through a proxy or tunnel.

## Required compute reporting

Every submitted ZIP must include [compute.json](../docs/COMPUTE.md). Update your checkout and run `uv sync` in `dashboard/` before using older installations. Repackage older results with compute before importing them. Existing local records without compute remain visible and unranked. Demos are exempt.

The **Compute** tab displays filtered results or your selection. It shows training costs and their evidence by stage, hardware, precision, measured throughput, average seconds and device-seconds per case. Expand the notes to check timing boundaries. The accuracy-versus-throughput plot requires two or more matching real results with consistent scope, cases, evaluator, hardware, device allocation and precision, including preprocessing and mapping. These self-reported numbers do not change the score. JSON includes the complete reports. CSV includes summary values and leaves missing measurements blank.

## Explore or compare

1. Choose **Browse CFD profiles** to inspect pressure coefficient cuts and velocity profiles across 1,355 reference cases. No model or raw CFD download is needed.
2. To inspect your model, first [score predictions locally and package them](../docs/PARTICIPANT_QUICKSTART.md). Choose or drop the resulting ZIP. Import checks the package and recomputes its profile metrics against the pinned reference. It does **not** rerun inference or rescore full fields. Check the [separate SHA-256 checksum](../docs/SUBMISSION.md) when receiving a ZIP.
3. Select compatible results from the same split and evaluator to compare them. Both prediction scopes are supported. Surface-only entries have no predicted volume profiles. Use `--allow-demo` only to explore synthetic demo ZIPs; they are unranked and cannot be overlaid on real CFD.

**Submissions are open for the HLPW6 mini-workshop at AIAA SciTech on 13 January 2027.** Please [email the verified ZIP and checksum](../docs/SUBMISSION.md) as soon as possible and **no later than 7 January 2027**. Importing a ZIP keeps it local. Do not attach participant files to GitHub issues or pull requests.

## Reference files and offline use

The first profile view or native import downloads verified metadata and the required profile shards from the [compact v3 release](https://github.com/High-Lift-Prediction-Workshop/HLPW6-TC4/releases/tag/hiliftaeroml-compact-profiles-v3). A large split can require most of the roughly 1 GB release. These are requests for public files, not uploads of your results. The dashboard caches the extracted profiles. It never fetches VTUs or scoring stencils.

- After setup, run `uv run --offline hlpw6-dashboard --offline` to use only cached dependencies and references. Missing cases give an error rather than substitute data.
- To use an existing evaluator installation of compact profiles instead of the cache, set `HLPW6_DASHBOARD_PROFILE_SUPPORT` to the absolute path of its `support/profiles` directory (containing `manifest.json`). Only installed cases are available in this mode.
- If verification reports a damaged cache, stop the server and move the `cache/` directory aside before restarting online. Do not remove the whole runtime directory.

## Private local files

The default runtime is `~/.hlpw6-dashboard/`. Set `HLPW6_DASHBOARD_RUNTIME` to a dedicated private directory outside the checkout to use another location. Back up this directory with the server stopped. It contains `dashboard.sqlite3`, original ZIPs in `submissions/`, recoverable removed ZIPs in `trash/`, temporary uploads and the reference cache. Removing an entry is not secure erasure. The default ZIP limit is 512 MiB (`HLPW6_DASHBOARD_MAX_UPLOAD_BYTES` in bytes).

Treat imports, backups and exported results as confidential. CSV and JSON submission exports include contact details. There is no results publication service.

Software: Apache-2.0; HiLiftAeroML data: CC BY 4.0. See [NOTICE](../NOTICE), [upstream sources](../UPSTREAM.json) and the [Chart.js MIT license](web/vendor/chart.LICENSE.txt).
