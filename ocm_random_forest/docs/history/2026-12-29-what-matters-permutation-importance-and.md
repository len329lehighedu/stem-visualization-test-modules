# What matters: permutation importance and partial dependence for the OCM random forest

2026-12-29, Carol. Feature (v1), built with Module Foundry.

## Goal

Add a What matters tab: permutation importance of each input on the validation data, and for the input the student picks a partial dependence curve, with units and proper names instead of column codes.

## Features

- Ranked bars of permutation importance on validation data
- Pick an input and see its partial dependence curve
- Proper names and units on every label
- Importance spread over repeated shuffles
- Data density marks under the curve
- Click a bar to choose the curve's input

## Acceptance criteria

- AC1: The What matters tab appears after the existing tabs and builds without error when the app starts.
- AC2: Permutation importance is computed on the validation split only, as the mean rise in validation MAE over repeated shuffles of each input, and matches an independent recomputation within 1e-6 on a fixed seed.
- AC3: The importance bars are ranked in descending order, each bar shows its input with a readable name and unit (for example temperature in °C), and no raw column code is shown as a label.
- AC4: Error bars show the spread of importance over repeated shuffles, and each bar's error range is visible in the plot.
- AC5: Selecting an input shows its partial dependence curve, the average predicted C2 yield over the training range of that input with the other inputs held at their data values, and a switch shows individual curves; a check…
- AC6: Data-density marks under the curve show where real validation or training experiments lie along the chosen input, and the tab states in text when the curve passes a region with no data.
- AC7: Clicking a bar in the importance plot selects that input for the partial dependence curve, and the curve updates to that input.
- AC8: Invalid or missing input (no trained forest yet, or an input with no variation) shows a visible message on the tab and does not crash the app; the existing tabs, their numbers and tests are unchanged.

## Main decisions

- Method: Validation permutation importance and brute-force partial dependence of the trained random forest. The learner needs a ranking of reliance and an average response curve, so this is an explanation of the existing forest and trains nothing. Importance for input j = mean over R repeats of (MAE…
- Not used: sklearn.inspection.permutation_importance / partial_dependence (Not reused. The task requires the repo's imputation pipeline and an exact match with the existing code, and the sklearn helpers would be a second implementation. They are also needed as the independent oracle, so the implemen…
- Not used: SHAP values (The package is not installed. It also gives per-prediction attributions rather than the requested ranking of validation error rise and an average response curve.)
- …
