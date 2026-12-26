# From model output to native predictions

Before running inference, [record the required compute measurements](COMPUTE.md#measure-one-complete-inference-run) for the whole split and the submitted scope. Include model-specific mapping. File export and scoring time are excluded.

Use [export_inference.py](../examples/export_inference.py) after inference, from the checkout root in the [quickstart](PARTICIPANT_QUICKSTART.md) environment. It converts NumPy arrays, not checkpoints. It needs no model framework, GPU or VTK. It calls [export_predictions.py](../scripts/export_predictions.py) for you: use **one** exporter per case and domain, not both.

For any of the 14 official splits, use the exact `test_case_ids` in your initialized `entry.json`. Export **surface** for every case in `surface_only`; export **surface and volume separately** for every case in `surface_and_volume`. Keep the case list in its declared order.

## One batch = three arrays

Use one `.npz` file or Python mapping per nonempty batch. All three arrays describe the same `N` rows. Supply only the vector for the selected domain.

| Key | Shape | Meaning in the exported entry |
| --- | --- | --- |
| `raw_point_ids` | `(N,)` | `int64` original zero-based VTU point indices for this domain |
| `pressure` | `(N,)` | Both domains: `(P - p_inf) / q_inf` |
| `wall_shear` | `(N, 3)` | Surface: `tau_wall / q_inf` |
| `velocity` | `(N, 3)` | Volume: `U / u_inf`, not speed |

Supply finite floating-point fields in native Cartesian **x, y, z** order. Undo any training standardization first. The example writes dimensionless `float32` fields. It cannot infer your units:

- **Already nondimensional** as in the table? Omit all reference flags. Do not normalize twice.
- **Dimensional predictions?** Pass the case's freestream static pressure `--p-inf` and dynamic pressure `--q-inf`. For volume also pass freestream speed `--u-inf`. Use absolute `P`, not a pressure difference. Match pressure, shear, `p_inf` and `q_inf` units (e.g. all Pa), and match `U` and `u_inf` units (e.g. both m/s). Use `p_inf`, `q_inf` and `u_inf` from the verified `$support/recipe.json`, converted to your prediction units if necessary. `u_inf = |U_inf|` and `q_inf = 0.5 * rho_inf * u_inf**2`; do not substitute the force reference `qRef`.

## Keep native IDs through inference

- **Surface:** include every original boundary point exactly once, from `0` through `native_point_count - 1`, even zero-area points.
- **Volume:** include every valid point exactly once. Exclude only the pinned zero-fill rows where the original unnormalized Float32 `avg(P) == 0`. Never mask using model output or normalized pressure. If raw rows 1 and 3 are excluded from five rows, write `[0, 2, 4]`, not `[0, 1, 2]`.
- This exporter requires **strictly increasing IDs within and across batches**. Carry the IDs through sampling or shuffling. Restore global order, applying the same permutation to both fields. If your model predicts on another mesh, interpolate its outputs back to the required native points first. Do not restart numbering at each batch.

For a contiguous block of native rows starting at `start`, create IDs **before** filtering. This snippet assumes your model returned one prediction per raw row:

```python
import numpy as np

ids = np.arange(start, start + len(p), dtype=np.int64)  # p and xyz are your predictions
if domain == "volume":
    keep = raw_avg_p != 0  # original Float32 validity mask for the same block
    ids, p, xyz = ids[keep], p[keep], xyz[keep]
```

Skip empty batches. The [native identities](../contract/native-support-identities.json) give per-case counts and a checksum of excluded volume IDs. A matching count alone is not enough.

## Option A: save batches during inference

For example, given your surface model's nondimensional arrays `cp` and `cf_xyz` and their original `ids`, save each batch numbered by `i`:

```python
from pathlib import Path

import numpy as np

folder = Path("outputs") / case_id
folder.mkdir(parents=True, exist_ok=True)
np.savez(folder / f"surface-{i:06d}.npz", raw_point_ids=ids, pressure=cp, wall_shear=cf_xyz)
```

For volume, use `volume-{i:06d}.npz`, `pressure=cp_volume` and `velocity=u_xyz_over_u_inf` with the **volume** IDs. Use zero-padded names so shell expansion gives the correct order. Files are read in argument order, one batch at a time.

With `entry`, `case_id` and `scope` set as in the quickstart:

```sh
python examples/export_inference.py --entry "$entry" --case-id "$case_id" \
  --domain surface "outputs/$case_id"/surface-*.npz
if [ "$scope" = surface_and_volume ]; then
  python examples/export_inference.py --entry "$entry" --case-id "$case_id" \
    --domain volume "outputs/$case_id"/volume-*.npz
fi
```

For dimensional volume files, for example, add `--p-inf "$P_INF" --q-inf "$Q_INF" --u-inf "$U_INF"` before the filenames, with the variables set to your case values.

## Option B: stream directly from your inference loop

From the checkout root, pass an iterable of the same three-array mappings instead of writing `.npz` files. Here `model_batches` yields original volume IDs, dimensional pressure and dimensional velocity vectors:

```python
from pathlib import Path

from examples.export_inference import export_inference

batches = (
    {"raw_point_ids": ids, "pressure": p, "velocity": u_xyz}
    for ids, p, u_xyz in model_batches
)
manifest = export_inference(
    Path("var/my-entry"), case_id, "volume", batches,
    p_inf=p_inf, q_inf=q_inf, u_inf=u_inf,
)
```

Both routes write `cases/<case_id>/<domain>/manifest.json` and checksummed `.npy` chunks inside the entry. They refuse to overwrite a completed domain. Repeat for the full split, then follow the guide for local scoring against the native reference. Forces and profiles are derived from the fields. Keep the arrays and manifests local; they are not submission attachments.
