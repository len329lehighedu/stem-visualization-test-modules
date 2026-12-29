# Overfitting tab for the OCM random forest module (C2 yield)

2026-12-29, Bob. Feature (v1), built with Module Foundry.

## Goal

Add an Overfitting tab: sliders for the depth and the number of trees, training and validation error against depth, so students see where the forest starts to memorise.

## Features

- Depth and number-of-trees sliders
- Training and validation error against depth
- Marker at the best depth and the start of the gap
- Switch between random and catalyst-grouped split
- Predicted vs measured at the chosen depth

## Acceptance criteria

- AC1: The Overfitting tab shows a depth slider and a number-of-trees slider. Changing the number of trees re-runs the depth sweep for the new key and updates the curves without error. Changing the depth slider re-runs no fit:…
- AC2: The tab plots training MAE and validation MAE against depth as two curves over the full depth range, and the point at the chosen depth is highlighted on both curves.
- AC3: A vertical marker is drawn at the depth with the lowest validation MAE, and the region between the two curves beyond that depth is shaded.
- AC4: A switch selects random or catalyst-grouped split; both settings re-run the curves, and the default is 'both' with the validation curve shown for each split.
- AC5: Predicted vs measured scatter at the chosen depth shows training and validation points in distinct colours with the diagonal drawn.
- AC6: On a fixed seed, the validation MAE at depth 1 is greater than the training MAE, and the plotted training and validation MAE equal values recomputed directly from the fitted forest to within 1e-9.
- AC7: The existing tabs (Explore, Train, Compare, Importance, Errors) still build, their controls and results are unchanged, and the new tab's guide entry appears in the tab guide.

## Main decisions

- Method: Random forest depth sweep (train vs validation MAE). The learner needs to see where the forest starts to memorise, so the simplest method is to refit the module's existing random forest at each max_depth in a grid and compute MAE on the training and validation parts of the existing 60/20/20…
- Not used: Gradient boosting or neural network (Out of scope, and the lesson is about the module's random forest.)
- Not used: Cross-validated depth search (GridSearchCV) (Automatic hyperparameter search is out of scope, a single validation part is enough for the lesson, and it multiplies compute.)
- Not used: Learning curve over training set size (Shows a different axis; the request is error against depth.)

## What was checked

- Automated tests: passed (43 tests)
- Planned test cases: 14 of 28 passed; verdict: needs repair
- Opened in a browser: the app draws

## Test expectations corrected during the build

- test_t_eng_01_sweep_shape: Sharing a sweep with identical parameters is a pure speed-up with the same claims. The eng_05 cleanup removes a meaningless conditional.
- …
