# HLPW6 TC4 participant guide

**Submissions are open for the HLPW6 mini-workshop at AIAA SciTech on 13 January 2027.** Please send results as soon as possible and **no later than 7 January 2027**.

Start with the **[participant quickstart](PARTICIPANT_QUICKSTART.md)**. Choose the official split that matches your training and either `surface_only` or `surface_and_volume`. Score the complete test set locally against the native HiLiftAeroML reference.

- [Required compute report for training and full-split inference](COMPUTE.md)
- [Prediction format](PREDICTION_FORMAT.md) and [inference example](../examples/export_inference.py)
- [Scoring and diagnostics](SCORING.md)
- [Package, verify and email a result](SUBMISSION.md)
- [Check your ZIP in the optional local dashboard](../dashboard/README.md)

## Offline smoke check

After [installing the participant tools](PARTICIPANT_QUICKSTART.md#1-install), run this optional synthetic check from the checkout root. No CFD download is needed. Use fresh directories for each run.

```sh
for scope in surface_only surface_and_volume; do
  d="var/demo-$scope"
  hlpw6-aiml demo "$d" --scope "$scope"
  hlpw6-aiml evaluate-entry "$d/entry" --support "$d/support" \
    --output "$d/scored" --demonstration
  hlpw6-aiml report "$d/scored" --output "$d/report.html"
  hlpw6-aiml package "$d/scored" --output "$d/demo.zip" --allow-demonstration
  hlpw6-aiml verify-package "$d/demo.zip" --allow-demonstration
done
```

Synthetic demos are exempt from compute reporting. The synthetic examples score 60/100 for surface only and 100/100 with volume. **Do not email demo ZIPs or use demonstration flags with real data.**
