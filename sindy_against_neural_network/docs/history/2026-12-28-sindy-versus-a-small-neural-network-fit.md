# SINDy versus a small neural network: fit and extrapolation on noisy trajectories

2026-12-28, Le Minh Ngo. Feature (v1), built with Module Foundry.

## Goal

Add a tab that compares SINDy with a small neural network on the same noisy data: how well each one fits the training data, and how each one does when it has to predict beyond it.

## Features

- Fit on training data, side by side
- Forecast beyond the training window
- Error-versus-time curves for both models
- Network size and training length controls
- Drag the noise level and refit both
- Predict first: which model will extrapolate better?

## Acceptance criteria

- AC1: A new tab appears alongside Train, E-SINDy, Test and Predict and leaves those tabs unchanged.
- AC2: The tab trains a small neural network on the same training split and noisy data used by the selected SINDy run and shows both fits side by side on the training data.
- AC3: The tab shows the forecast of both models beyond the training window against the true trajectory, so the learner can see where each one drifts away.
- AC4: An error-versus-time plot shows how each model's error grows after the training window ends, on one shared set of axes.
- AC5: Network size and training length controls change the network, and the same seed gives identical network predictions and identical SINDy coefficients on repeated runs.
- AC6: A noise-level control refits both methods on noisier data and the tab reports how each method's extrapolation error changes.
- AC7: Before the result appears, the learner can record a prediction of which model will extrapolate better, and the tab then shows the outcome next to that prediction.
- AC8: A scientific oracle on the Van der Pol system with low noise confirms that the SINDy forecast error is computed correctly against the known true trajectory.
- AC9: Invalid or unreachable settings (too few points, a network size or training length beyond the budget) show a visible message and never raise an error.
- AC10: A short description and the network's training loss curve are shown on the tab, and the description matches the controls and plots.

## Main decisions

- Method: SINDy vs small MLP vector-field regression, compared by rollout. The learner needs a numerical comparison of the two models, not a new equation. SINDy is the existing STLSQ fit of the selected Train-tab run (same run, library, threshold, and split and derivatives estimated per segment befor…
- Not used: Neural ODE (trajectory-fit through the solver) (Out of scope in the brief, slower than 20 s on CPU, and needs a differentiable solver package that is not installed.)
- Not used: Physics-informed network (Out of scope; it would inject the known law and defeat the comparison.)
- Not used: sklearn MLPRegressor (Less control over deterministic seeding and the per-epoch loss curve; torch is installed and gives a loss history at each epoch.)

## What was checked

- Automated tests: passed (116 tests)
- …
