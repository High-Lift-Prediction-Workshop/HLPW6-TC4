# HLPW6 TC4 submission and evaluation status

**Submissions are open for the HLPW6 mini-workshop at AIAA SciTech on 13 January 2027.** Please send results as soon as possible and **no later than 7 January 2027**. The full workshop will have a separate call for submissions.

Choose one of the [14 official splits](../contract/splits/) and either `surface_only` or `surface_and_volume`. Run inference with your model and score the predictions locally against the native HiLiftAeroML CFD reference.

**Compute reporting is mandatory for both scopes.** Use the 0.4.0 tools or later. [Add training and inference compute](COMPUTE.md) before packaging. Older scored directories can be reused with matching measurements. Older ZIPs without compute need repackaging. Scoring weights and native support are unchanged.

## What has been checked

- The scoring support covers 1,355 distinct cases across the official splits. Some splits share a test set but have different training lists.
- Both scopes passed a local scoring rehearsal on all 36 cases of [`single_aoa_22`](../contract/splits/single_aoa_22.json). The rehearsal used the reference fields and a second set of fields scaled by 1.01×. It covered one split with controlled inputs. End-to-end validation with trained model predictions is still pending.

## Taking part

Follow the [participant quickstart](PARTICIPANT_QUICKSTART.md) and [check the native inputs](NATIVE_SUPPORT.md) for your split and scope. You can check one case during setup. Submit predictions scored over the complete test set. Use synthetic `demo` results only to check installation.

If you see “Workshop evaluation is not activated”, check that you installed the current evaluator from this repository. Native scoring and package verification require a matching release of the evaluator and scoring support.

After [verifying the package locally](SUBMISSION.md), you can inspect the ZIP in the [optional local dashboard](../dashboard/README.md). Email **only `submission.zip` and `submission.zip.sha256`** directly to [neil@neilashton.co.uk](mailto:neil@neilashton.co.uk). Keep the checkpoint, native data, full prediction arrays and HTML report local. Do not post results in a public issue or pull request.
