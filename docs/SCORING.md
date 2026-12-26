# Scoring reference

The [TC4 evaluator](RELEASE_STATUS.md) scores predictions locally against the [native HiLiftAeroML reference](NATIVE_SUPPORT.md). A split score requires every test case in the declared split and every required point in the declared scope. Use a single-case evaluation to check your setup.

The [compute report](COMPUTE.md) is **required to submit**. Training device-hours, inference throughput and device-seconds per case appear separately. They do not change the score, its weights or the ordering of eligible results.

## Score components

The [scoring contract](../contract/scoring.json) assigns 50% to fields, 25% to forces and 25% to profiles. Apply each transform to the **split metric**, multiply by 100, then sum using the weights below. Field errors are percentages. Raw R² can be negative; only the score transform clips it to [0, 1].

| Component | Weight | Transform |
|---|---:|---|
| Surface pressure relative L2 (%) | 15% | `max(0, 1-error/15)` |
| Surface wall shear relative L2 (%) | 10% | `max(0, 1-error/20)` |
| Volume velocity relative L2 (%) | 15% | `max(0, 1-error/12)` |
| Volume pressure relative L2 (%) | 10% | `max(0, 1-error/15)` |
| Cd R² | 15% | clamp to [0,1] |
| Cl R² | 10% | clamp to [0,1] |
| Velocity profile R² | 15% | clamp to [0,1] |
| Cp cut R² | 10% | clamp to [0,1] |

For `surface_only`, volume field metrics and velocity profile R² are `null` (not submitted). Those components earn zero points; the other weights do not change. The maximum is **60/100** for `surface_only` and **100/100** for `surface_and_volume`. Missing required predictions fail evaluation rather than receiving zero points.

## From native points to split metrics

- **Fields:** Sum weighted squared errors and weighted squared reference values over each complete case in float64, then compute `100 × sqrt(sum_squared_error / sum_squared_reference)`. Average case errors equally, not chunk errors. Surface fields use published float32 nodal dual areas; valid volume points have equal weight. Vectors use all three components with one weight per point.
- **Forces:** Integrate predicted and reference pressure and wall shear over the same ordered fan triangulation of the boundary. Loads use the `q_inf / q_ref` conversion and case reference geometry and angle. Compute Cd and Cl R² separately **across cases**, not as averages of case scores.
- **Profiles:** Compute R² per case using the compact predictions, then average cases equally. Cp cuts use decoded values quantized in steps of 1/1024. Arc-length integration keeps disconnected branches separate and centers the reference per physical graph. For velocity, interpolate the vector before taking its magnitude. Score float32 normalized speeds with line-length weights and station-specific centering at B.2, B.3, C.1, C.2 and C.3, excluding invalid rows.

Relative L1, dimensional MAE/RMSE, equal-point surface errors, coefficient MAEs (including exact degree-two pitching moment integration) and regional diagnostics carry no extra weight. Dimensional vector errors are per scalar component. Regions are coordinate-based approximations, not aircraft component labels or wall distances.
