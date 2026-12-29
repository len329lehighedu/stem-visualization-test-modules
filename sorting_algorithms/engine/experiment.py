"""Size experiment and the public Engine object used by the tabs."""

import math

import numpy as np

from engine.traces import trace_bubble, trace_quicksort
from engine.inputs import parse_list, make_preset
from engine.reference import reference_counts

SIZES = (10, 50, 200)


def run_size_experiment(sizes: tuple = SIZES, trials: int = 10, seed: int = 42) -> dict:
    """Sort seeded random lists of each size with both sorts and average the counts.

    Returns per-size means, the bubble/quick ratio, and analytic reference curves
    n(n-1)/2 (bubble worst case, quick on sorted input) and n log2 n.
    """
    trials = int(trials)
    if not 1 <= trials <= 30:
        raise ValueError("Trials per size must be between 1 and 30.")
    rng = np.random.default_rng(seed)
    bubble_means, quick_means, ratios = [], [], []
    for n in sizes:
        b_total, q_total = 0, 0
        for _ in range(trials):
            data = [int(x) for x in rng.integers(-1000, 1001, size=n)]
            b_total += trace_bubble(data)[-1]["count"]
            q_total += trace_quicksort(data)[-1]["count"]
        b_mean = b_total / trials
        q_mean = q_total / trials
        bubble_means.append(b_mean)
        quick_means.append(q_mean)
        ratios.append(b_mean / q_mean if q_mean > 0 else float("nan"))
    return {
        "sizes": list(sizes),
        "bubble_mean": bubble_means,
        "quick_mean": quick_means,
        "ratio": ratios,
        "n2_half": [n * (n - 1) / 2 for n in sizes],
        "nlogn": [n * math.log2(n) for n in sizes],
    }


class Engine:
    """Thin facade over the engine functions, passed to every tab."""

    parse_list = staticmethod(parse_list)
    make_preset = staticmethod(make_preset)
    trace_bubble = staticmethod(trace_bubble)
    trace_quicksort = staticmethod(trace_quicksort)
    reference_counts = staticmethod(reference_counts)
    run_size_experiment = staticmethod(run_size_experiment)
