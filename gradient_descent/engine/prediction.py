"""Prediction prompts: compare a learner's guess with the computed outcome."""
import numpy as np

from engine.descent import CONVERGED_GRAD, STALL_GRAD

# Labels returned by compare_outcome; the tab options must use exactly these words.
OUTCOMES = ("converges", "crawls", "stalls", "diverges")

# Growing loss over the last steps counts as divergence even when the loss has not reached the hard cap.
GROWTH_WINDOW = 20

# Loss below this value at the end counts as reached the minimum (momentum tab verdict).
LOSS_TOLERANCE = 1e-6


def compare_outcome(trajectory, flags=None):
    """Label a trajectory as converges, crawls, stalls or diverges.

    The label is read from the final point of the run, so it matches the plotted
    trail: converges only when the final gradient is essentially zero (a minimum);
    stalls when the final slope is still clearly non-zero but nearly flat, which is
    what happens on a plateau; diverges when the run blew up or the loss keeps
    growing; crawls when the ball is still moving but has not reached a minimum.
    Pure function, no randomness.
    """
    flags = flags or {}
    if flags.get("diverged"):
        return "diverges"
    gn = np.asarray(trajectory["grad_norm"], dtype=float)
    if gn.size == 0:
        return "stalls"
    loss = np.asarray(trajectory["loss"], dtype=float)
    if loss.size > GROWTH_WINDOW and loss[-1] > loss[-GROWTH_WINDOW] and loss[-1] > loss[0]:
        # the loss keeps growing past the start: the ball is running away, not crawling
        return "diverges"
    final_gn = gn[-1]
    if final_gn <= CONVERGED_GRAD:
        return "converges"
    if CONVERGED_GRAD < final_gn < STALL_GRAD:
        # slope nearly flat but not at a minimum: the ball is stuck on a plateau
        return "stalls"
    return "crawls"


def loss_verdict(trajectory, flags=None):
    """Label a run from its loss curve: converges, stalls, diverges or crawls.

    Used by the momentum tab, where the reveal must agree with the loss plot:
    converges when the final loss is below LOSS_TOLERANCE, diverges when the
    run blew up or the loss keeps growing, stalls when the loss stopped above
    the tolerance, crawls otherwise.
    """
    flags = flags or {}
    if flags.get("diverged"):
        return "diverges"
    loss = np.asarray(trajectory["loss"], dtype=float)
    if loss.size == 0:
        return "stalls"
    if loss.size > GROWTH_WINDOW and loss[-1] > loss[-GROWTH_WINDOW] and loss[-1] > loss[0]:
        return "diverges"
    if loss[-1] <= LOSS_TOLERANCE:
        return "converges"
    if loss.size > GROWTH_WINDOW and abs(loss[-1] - loss[-GROWTH_WINDOW]) < 1e-9:
        return "stalls"
    return "crawls"


def record_guess(store, tab_id, guess):
    """Store the learner's guess for a tab in the run storage."""
    store.setdefault("predictions", {})[tab_id] = guess
    return store["predictions"][tab_id]


def reveal_text(guess, outcome):
    """Text shown after a run: the guess, the outcome and whether they match."""
    if guess == outcome:
        return f"Your guess ({guess}) matches the result: {outcome}."
    return f"Your guess was {guess}; the result is {outcome}."
