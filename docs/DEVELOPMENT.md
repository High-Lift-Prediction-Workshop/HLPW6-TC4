# Development and source identities

## Check the software

Use Python 3.12 and `uv` from the repository root. The test extra is for development; local scoring does not require PhysicsNeMo, the VTK Python package or a GPU.

```sh
uv sync --frozen --extra test
uv run pytest
uv run ruff check src tests
```

The `demo` command creates artificial inputs for offline workflow checks in either scope. It does not exercise the native CFD reference. For real inputs, follow [Native scoring support](NATIVE_SUPPORT.md). See [Release status](RELEASE_STATUS.md) for the scope of the completed rehearsal.

## Reproducibility and verification

- The [14 split definitions](../contract/splits/) pin training, validation and ordered test lists. They share eight distinct ordered test sets. Do not infer the training split from the test set alone.
- The evaluator records its version and a SHA-256 hash of the [`contract/`](../contract/) file inventory, including each file’s digest. `evaluation.json` also records the environment, precision policy and hashes of the entry, prediction manifests, support index, reference recipe, truth bundle manifest and profile manifest. Use `evaluate-entry --resume` only with unchanged inputs and run settings; it rechecks the binding and completed case files.
- The 0.4.0 tools require [compute.json](COMPUTE.md) for native packages. It is bound to the scored entry and covered by the ZIP manifest. The numerical evaluator identity and scientific contract remain unchanged. Compute metadata is self-reported. Synthetic demos are exempt.
- `verify-package` checks the ordered case evidence, recomputes field metrics from stored statistics and split scores from case results, and re-scores compact predictions against matching profile support. It does not rerun inference or reconstruct the full native fields. Checksums establish integrity, not authorship or how a checkpoint was trained.

## Dataset and credit

[NVIDIA HiLiftAeroML](https://huggingface.co/datasets/nvidia/HiLiftAeroML/tree/bbec30bcfc6103309c1375c5228b3ad0a586bfaf) is pinned to revision `bbec30bcfc6103309c1375c5228b3ad0a586bfaf`. Native archives retain their separate revision `1c266d3869bc2968ff97d2107c9c3919be03ed32` and [source identities](../contract/source-identity/).

The submission and dashboard workflow derives from AutoCFD5. The [scoring](SCORING.md) routines build on the HiLiftAeroML reference implementation in FluidsBench. See [NOTICE](../NOTICE) and [UPSTREAM.json](../UPSTREAM.json) for attribution, source revisions and original numerical routine hashes. The software is [Apache-2.0](../LICENSE); NVIDIA HiLiftAeroML data remains under its separate CC-BY-4.0 license.
