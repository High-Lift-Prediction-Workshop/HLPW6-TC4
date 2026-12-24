# TC4 checkpoint pilot

This public pilot is for external teams to test trained ML checkpoints. Choose any of the [14 official splits](../contract/splits/) and either `surface_only` or `surface_and_volume`. Run inference yourself and score the predictions locally against the native NVIDIA HiLiftAeroML CFD reference. **General workshop intake is not open. There is no pilot leaderboard.**

## What has been checked

- **Support:** 1,355 distinct cases were checked across the official splits. Some splits share a test set but have different training lists.
- **Local scoring rehearsal:** both scopes passed on all 36 cases of [`single_aoa_22`](../contract/splits/single_aoa_22.json) using exact reference predictions and predictions scaled by 1.01×. These were controlled inputs, not results from a trained model.

The rehearsal covered one complete split, not all 14. The pilot is for testing real checkpoint outputs across the supported splits.

## Taking part

Follow the [participant guide](PARTICIPANT_GUIDE.md) and [check the native inputs](NATIVE_SUPPORT.md) for your split and scope. A one-case check is useful for setup; a pilot result requires the complete test set. Synthetic `demo` results are not pilot entries.

**If you see “Workshop evaluation is not activated”:** native scoring and package verification require a matching evaluator release. Installing support alone does not enable scoring. Check that you have the pilot build before continuing.

After [verifying the package locally](SUBMISSION.md), email **only `submission.zip` and `submission.zip.sha256`** privately to [neil@neilashton.co.uk](mailto:neil@neilashton.co.uk). Keep the checkpoint, native data, full prediction arrays and HTML report local. Do not post results in a public issue or pull request.
