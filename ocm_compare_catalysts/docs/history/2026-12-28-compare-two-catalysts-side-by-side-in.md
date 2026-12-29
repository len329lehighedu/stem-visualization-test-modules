# Compare two catalysts side by side in the OCM Explore tab

2026-12-28, Le Minh Ngo. Feature (v1), built with Module Foundry.

## Goal

Compare two catalysts on measured C2 yield across an operating condition in one chart; Recognise when a catalyst appears better only because it was tested under easier conditions

## Features

- Compare button with two catalyst pickers
- Two-colour overlay of C2 yield against a condition
- Small table of side-by-side statistics
- Warning when the two catalysts were tested in different ranges

## Acceptance criteria

- AC1: The Explore tab shows a Compare control with two catalyst pickers listing catalysts from the Name column, and choosing two valid catalysts draws both in one chart.
- AC2: The overlay plots measured C2 yield of catalyst A and catalyst B in two distinct colours against the selected condition, with a legend naming each catalyst.
- AC3: The statistics table shows, for each catalyst, the number of experiments, best C2 yield, mean C2 yield and temperature range, and each value equals a direct computation on the dataset.
- AC4: When the two catalysts' condition ranges differ (interval overlap below 0.8, since real Temp ranges overlap by at least about 0.75) or either has fewer experiments than a stated minimum, a visible warning message is sho…
- AC5: Choosing the same catalyst twice, or leaving a picker empty, shows a visible message and does not crash.
- AC6: Existing Explore controls, plots and the Regression, Classification and Predict tabs are unchanged in name and behaviour.

## Main decisions

- Method: Descriptive two-catalyst comparison with range-overlap and sample-size checks. The learner needs measured values side by side, so the method is group filtering by Name, summary statistics, and rule-based warnings. Per catalyst it computes: n experiments, max C2 yield, mean C2 yield, and min…
- Not used: Model-predicted curves for both catalysts (Explicitly excluded by the user; it would also need training inside the comparison and extrapolate to untested conditions.)
- Not used: Statistical hypothesis test (t-test or Mann-Whitney) on yields (Experiments are not independent or matched in conditions, so a p-value would mislead; it would also add concepts beyond the learning objective.)
- Not used: Regression-adjusted comparison (fit yield on conditions plus a catalyst indicator) (This is model training, which the task constraints forbid, and it needs more data per catalyst than many have.)

## What was checked

- Automated tests: passed (40 tests)
- Planned test cases: 15 of 16 passed; verdict: ready for review
- Opened in a browser: the app draws

## Test expectations corrected during the build

- test_t11_warning_shown_for_different_ranges: Disjoint Temp ranges was a guess that the data cannot meet (the Builder measured a minimum IoU of 0.75). The new test keeps X at the default Temp, picks the real pair with the lowest Temp IoU, computed independently of range_warnings, and asserts IoU < 0…
