# Predict tab for the OCM random forest module (C2 yield)

2026-12-29, Dan. Feature (v1), built with Module Foundry.

## Goal

Add a Predict tab: the student picks a catalyst and sets temperature and flows, and gets the predicted C2 yield with the spread over the trees as its uncertainty. Warn when the point lies outside the training data.

## Features

- Pick a catalyst and set temperature and flows with controls
- Predicted C2 yield shown as a number with a spread band
- Histogram of the individual tree predictions with the mean marked
- Warning when the point is outside the training data
- Table of the closest real experiments to the chosen point, with their measured yields
- Plot of the training data for that catalyst with the chosen point marked

## Acceptance criteria

- AC1: Each Predict control (catalyst select, temperature slider, one slider per flow column) is set, then Predict is pressed; the prediction, band, histogram, training plot, status line and neighbour table update together wit…
- AC2: The predicted C2 yield is shown as a number with the 5th-95th percentile range of the individual tree predictions as its uncertainty band.
- AC3: A histogram of the individual tree predictions is shown with the mean marked, and the mean equals the displayed prediction.
- AC4: A clear warning is shown when the chosen point lies outside the range of the training data for the chosen catalyst, and no warning is shown when it lies inside.
- AC5: A table lists the closest real experiments to the chosen point with their measured C2 yields, and the table values match the data file.
- AC6: A plot shows the training data for the chosen catalyst with the chosen point marked, and the marker position matches the chosen inputs.
- AC7: Invalid or extreme inputs show a visible message and never crash the app; all existing tabs still build and their callbacks still run.
- AC8: Description text on the Predict tab matches what the controls and displays actually do.

## Main decisions

- Method: Random forest prediction with tree-spread uncertainty. Required output is a predicted C2 yield plus an uncertainty, so the existing forest is reused and no new model is trained. The point estimate is the mean of estimator.predict over estimators_, which equals forest.predict. Uncertainty is…
- Not used: Quantile regression forest or conformal intervals (Gives calibrated intervals but needs extra code or a calibration split. The confirmed brief asks for the spread over the trees, and the added complexity is out of level for students new to forests.)
- Not used: Gaussian process or bootstrap ensemble of new models (Would train extra models, making Predict slower and different from the Train-tab forest, which the brief says to reuse. Bootstrap refits risk the 20 s budget.)
- Not used: Convex hull or Mahalanobis out-of-distribution test (The brief fixes the criterion as the per-catalyst range. The hull is expensive in many dimensions and harder for students to read.)

- …
