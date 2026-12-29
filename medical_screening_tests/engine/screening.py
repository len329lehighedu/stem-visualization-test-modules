"""Closed-form screening-test arithmetic in whole people.

All counts use integer arithmetic. True positives and false positives are
floored so that the four counts always sum to the population of 1000.
Predictive values are rounded to the nearest whole percent for display.
This module never imports Bokeh.
"""

from __future__ import annotations

import numpy as np

from engine.validate_inputs import validate_percent

POPULATION = 1000
GROUP_ORDER = ("TP", "FP", "FN", "TN")

# Illustrative scenarios only; they are not clinical guidance.
EXAMPLE_PRESETS = {
    "custom": None,
    "rare cancer screening": (1, 90, 95),
    "common infection test": (30, 85, 80),
    "rare-disease challenge": (1, 95, 95),
}

_QUIZ_ITEMS = (
    {
        "prompt": "Prevalence 10%, sensitivity 90%, specificity 90%: how many of the 1000 people are true positives?",
        "options": ("10", "90", "100", "810"),
        "correct": 1,
        "feedback": (
            "Not 10: that is the false negatives. Diseased people are 100; 90% of them test positive.",
            "Correct: 90 diseased people test positive.",
            "Not 100: that is all diseased people, not only those who test positive.",
            "Not 810: that is the true negatives.",
        ),
    },
    {
        "prompt": "A test is '95% sensitive'. What does this mean?",
        "options": (
            "A positive result means a 95% chance of disease",
            "95% of people with the disease test positive",
            "95% of all tests are correct",
            "95% of healthy people test positive",
        ),
        "correct": 1,
        "feedback": (
            "Not quite: that is the positive predictive value, which also depends on how common the disease is.",
            "Correct: sensitivity is the share of diseased people who test positive.",
            "Not quite: overall accuracy mixes sensitivity and specificity.",
            "Not quite: that describes false positives, which relate to specificity.",
        ),
    },
    {
        "prompt": "The same test is used in a low-risk group (1% prevalence) and a high-risk group (30%). Which is true?",
        "options": (
            "A positive result is more often a real disease in the high-risk group",
            "A positive result is more often a real disease in the low-risk group",
            "Both groups have the same chance of disease after a positive result",
            "The test works differently in each group",
        ),
        "correct": 0,
        "feedback": (
            "Not this one: the low-risk group has many more false alarms relative to true positives.",
            "Not this one: a rare disease gives more false alarms for each true positive.",
            "Not this one: prevalence changes the positive predictive value.",
            "Not this one: the test has the same sensitivity and specificity in both groups.",
        ),
    },
    {
        "prompt": "A patient asks what a positive result means. Which explanation is most accurate?",
        "options": (
            "It means you definitely have the disease",
            "It means the test found a possible sign, and whether it is a true disease depends on how common the disease is",
            "It means the test is wrong",
            "It means you are healthy",
        ),
        "correct": 1,
        "feedback": (
            "Not this one: a positive result can be a false alarm.",
            "Correct: a positive result is a signal to check further, and its meaning depends on prevalence.",
            "Not this one: a positive can be right; it has to be confirmed.",
            "Not this one: a positive result is not evidence of being healthy.",
        ),
    },
)


def screening_counts(prevalence_pct: int, sensitivity_pct: int, specificity_pct: int) -> dict:
    """Return the four outcome counts for a population of 1000 people.

    Floor division on true positives and false positives matches the
    stated rounding rule; false negatives and true negatives take the
    remainder so that the counts always sum to 1000.
    """
    prev = validate_percent(prevalence_pct, "prevalence")
    sens = validate_percent(sensitivity_pct, "sensitivity")
    spec = validate_percent(specificity_pct, "specificity")
    diseased = POPULATION * prev // 100
    healthy = POPULATION - diseased
    tp = diseased * sens // 100
    fn = diseased - tp
    fp = healthy * (100 - spec) // 100
    tn = healthy - fp
    return {
        "diseased": diseased,
        "healthy": healthy,
        "tp": tp,
        "fn": fn,
        "fp": fp,
        "tn": tn,
    }


def positive_predictive_value(counts: dict):
    """Return the positive predictive value as an integer percent, or None.

    Rounded to the nearest whole percent (half up) for display. None means
    no one tested positive, so the value is undefined.
    """
    denom = counts["tp"] + counts["fp"]
    if denom == 0:
        return None
    return (200 * counts["tp"] + denom) // (2 * denom)


def negative_predictive_value(counts: dict):
    """Return the negative predictive value as an integer percent, or None."""
    denom = counts["tn"] + counts["fn"]
    if denom == 0:
        return None
    return (200 * counts["tn"] + denom) // (2 * denom)


def dot_outcomes(counts: dict) -> np.ndarray:
    """Return one outcome label per person in fixed group order (TP, FP, FN, TN)."""
    labels = (
        ["TP"] * counts["tp"]
        + ["FP"] * counts["fp"]
        + ["FN"] * counts["fn"]
        + ["TN"] * counts["tn"]
    )
    return np.array(labels, dtype=object)


def dot_grid_positions(n: int = POPULATION, columns: int = 40):
    """Return fixed row-major integer x and y positions for n dots."""
    if columns <= 0:
        raise ValueError("columns must be positive")
    idx = np.arange(n, dtype=np.int64)
    return idx % columns, idx // columns


def example_preset(name: str):
    """Return the (prevalence, sensitivity, specificity) triple for an example.

    Returns None for 'custom', meaning the current slider values are kept.
    """
    if name not in EXAMPLE_PRESETS:
        raise ValueError(f"Unknown example case: {name!r}")
    return EXAMPLE_PRESETS[name]


def quiz_items() -> list:
    """Return the four quiz items; each is a dict with prompt, options, correct and feedback."""
    return [dict(item, options=tuple(item["options"]), feedback=tuple(item["feedback"])) for item in _QUIZ_ITEMS]


def score_quiz(answers: list) -> dict:
    """Score four selected option indices.

    Missing, non-integer or out-of-range answers count as wrong and never raise.
    """
    items = quiz_items()
    flags = []
    feedback = []
    for i, item in enumerate(items):
        raw = answers[i] if i < len(answers) else None
        valid = isinstance(raw, int) and not isinstance(raw, bool) and 0 <= raw < len(item["options"])
        correct = bool(valid and raw == item["correct"])
        flags.append(correct)
        if correct:
            feedback.append(item["feedback"][item["correct"]])
        elif valid:
            feedback.append(item["feedback"][raw])
        else:
            feedback.append("No answer chosen.")
    return {"score": sum(flags), "out_of": len(items), "correct": flags, "feedback": feedback}


class Engine:
    """Thin holder for the pure functions, passed to the tabs."""

    population = POPULATION

    def counts(self, prevalence_pct, sensitivity_pct, specificity_pct):
        return screening_counts(prevalence_pct, sensitivity_pct, specificity_pct)

    def ppv(self, counts):
        return positive_predictive_value(counts)

    def npv(self, counts):
        return negative_predictive_value(counts)

    def dots(self, counts):
        return dot_outcomes(counts)

    def positions(self):
        return dot_grid_positions()

    def preset(self, name):
        return example_preset(name)

    def quiz(self):
        return quiz_items()

    def score(self, answers):
        return score_quiz(answers)
