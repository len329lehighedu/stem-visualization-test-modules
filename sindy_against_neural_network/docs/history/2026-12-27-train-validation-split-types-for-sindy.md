# Train/validation split types for SINDy

2026-12-27, Le Minh Ngo. Feature (v4), built with Module Foundry.

## Goal

I want to add splits type for training/validating data: random sampling, random block, and time based.

## Features

- Choose the split type: random samples, random blocks, or time-based
- Timeline strip showing which stretches of the trajectory are training and which are validation
- Fit all three splits side by side and compare validation error and surviving terms
- Leakage demo: random sampling scores look better than time-based on the same data
- Block length slider for the random block split

## Acceptance criteria

- AC1: The Train & Validate tab offers a split-type choice with random sampling, random block and time-based options, and time-based is the default.
- AC2: Time-based split trains on the earlier part and validates on the later part, and reproduces the current behaviour for the same train fraction.
- AC3: The same seed gives an identical split and identical fitted coefficients for random sample and random block splits.
- AC4: Random block split uses the block-length control; the number of training and validation points matches the train fraction within one block.
- AC5: A scientific oracle on the Van der Pol system shows that time-based validation error is at least as large as random sample validation error on the same data, confirming the leakage effect.
- AC6: The timeline strip displays training and validation stretches of the trajectory in visibly different colours for the selected split.
- AC7: Side-by-side comparison fits all three split types and reports validation error and surviving terms for each, with a visible message when they differ.
- AC8: Invalid settings such as too few points or an impossible block length show a visible message and never raise an error.
- AC9: Ensemble resampling draws only from the training part of the chosen split, and the ensemble tab still runs with all split types.
- AC10: Splits apply to built-in simulated systems and to uploaded CSV trajectories alike.

## Main decisions

- Method: STLSQ (existing) with selectable train/validation split. Output stays an explicit interpretable equation, so the fit is the existing STLSQ. Only the partition of rows into train and validation changes. Derivatives are estimated per trajectory file BEFORE splitting, exactly as today, so edge…
- Not used: K-fold or blocked cross-validation (Explicitly out of scope; it also costs k fits, and the user declined repeating splits across seeds.)
- Not used: Splitting raw states before derivative estimation (Would change derivative edge handling and break the AC2 reproducibility of current behaviour; per-split smoothing windows would also hide the leakage the lesson shows.)
- Not used: Neural or symbolic-regression replacement of STLSQ (Output mismatch and unnecessary compute; the task only changes how data is partitioned.)

## What was checked

- Automated tests: passed (70 tests)
- …
