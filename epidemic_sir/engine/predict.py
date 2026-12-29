"""Predict-then-run challenge (F9)."""

OUTBREAK_STOPPED_FRACTION = 0.05
CHOICES = ("stops the outbreak", "does not stop the outbreak")


def record_prediction(choice):
    """Store the learner's guess before the run; returns the stored record."""
    if choice not in CHOICES:
        raise ValueError("Choose a prediction before running.")
    return {"choice": choice, "revealed": False}


def reveal(prediction, timeline):
    """Return the outcome and whether the prediction was correct.

    The outbreak counts as stopped when total infections stay under 5% of N.
    """
    if prediction is None:
        raise ValueError("Record a prediction before the run is revealed.")
    n = timeline["n"]
    counts = timeline["counts"]
    # Everyone ever infected: not susceptible and not vaccinated at the end.
    total_inf = int(n - counts["S"][-1] - counts["V"][-1])
    stopped = total_inf < OUTBREAK_STOPPED_FRACTION * n
    outcome = "stops the outbreak" if stopped else "does not stop the outbreak"
    return {
        "outcome": outcome,
        "total_infected": total_inf,
        "correct": prediction["choice"] == outcome,
    }
