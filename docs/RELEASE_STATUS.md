# Release status for the TC4 pilot preview

The repositories and local workflow are implemented. **Workshop intake is not yet activated.**

Available now:

- HLPW6 entry declarations, all 14 pinned split definitions and training lists.
- Surface-only and surface-plus-volume interfaces, native prediction chunk writer, prepared-support evaluation adapter, compact packages and shared verification.
- Fixed-weight scores, integrated loads, compact profile encoding, regional diagnostics, a participant HTML report and offline synthetic workflow checks.
- A private local dashboard with all 1,355 native CFD plotting cases.

Use FluidsBench's existing HiLiftAeroML native evaluation workflow as the source for TC4. The [FluidsBench native case manifests](https://github.com/FluidsBench/fluidsbench-submission/tree/main/benchmark-specs/hiliftaeroml/scoring-support/hiliftaeroml-native-all-splits-support-v1-candidate) record case membership, native support identities and provenance. The [Full360 candidate replay](https://github.com/FluidsBench/fluidsbench-submission/blob/main/benchmark-specs/hiliftaeroml/CANDIDATE_ACTIVATION_CHECKLIST.md#completed-full360-closed-candidate-replay) records the earlier evaluation. For TC4, export the existing evaluator inputs into the case layout below and use the replay as a comparison for the matching scoring definitions.

The evaluator and verifier bind the [rebuilt FluidsBench compact-v2 profile support](../contract/fluidsbench-profile-binding.json), available in the [FluidsBench prerelease](https://github.com/FluidsBench/fluidsbench-submission/releases/tag/hiliftaeroml-rebuilt-profile-support-v2-preview). For fresh predictions, the TC4 case index must point to the native field arrays, surface geometry, load references and interpolation stencils on the evaluation host as well as the exact compact profile artifact.

Before real-case pilot intake:

1. Download the published FluidsBench preview archive, verify its SHA-256 and extract it outside the Git checkout. Locate the existing FluidsBench native evaluation inputs on the evaluation host and start with one surface case for the initial export. Run `uv run hlpw6-aiml check-profile-support /path/to/rebuilt-compact-support` to verify the manifest, index and all case artifacts.
2. Bind the prepared native case descriptors to those exact compact NPZ hashes. Check the stencils and reference normalization against the audited case receipts. The prepared support format is documented in [Native support](NATIVE_SUPPORT.md).
3. On the data host, confirm native point coverage, field errors, Cd/Cl/CmPitch, Cp and velocity on low- and high-angle cases, and measure runtime and scratch space. Validate both scopes and a complete official pilot split. Use the FluidsBench replay to explain any changes in the rebuilt profile results.
4. After scientific approval, record `contract/native-support-release.json` with schema `hlpw6-native-support-release-v1`, status `validated`, the prepared `index_sha256`, and the pinned `profile_support_manifest_sha256`. Pin the organiser dashboard to that exact evaluator revision and provide authorised support access to the pilot team.

The production evaluator and package verifier deliberately reject workshop use until the validated release is recorded. `--demonstration` is a separate synthetic test mode, and the dashboard rejects its packages by default. Demonstration results are always labelled and unranked when explicitly enabled for developer tests.

Package hashes verify integrity and consistency with retained evidence. They are not signatures or proof of model training. Organisers retain the usual responsibility for submission provenance and scientific review.
