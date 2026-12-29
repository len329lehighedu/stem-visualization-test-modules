"""Transmission tree layout and invariant helper."""
import numpy as np


def tree_layout(person):
    """Return node positions (generation, day) and edges from infector_id.

    Generation of a seed is 0; a case has generation of its infector plus one.
    """
    ids = person["person_id"]
    infector = person["infector_id"]
    day = person["infection_day"]
    infected = ~np.isnan(day)
    gen = np.full(len(ids), -1, dtype=int)
    gen[infected & (infector < 0)] = 0
    # Process in order of infection day so infectors are resolved first.
    order = np.argsort(np.where(infected, day, np.inf), kind="stable")
    for i in order:
        if not infected[i]:
            continue
        if infector[i] >= 0:
            gen[i] = gen[infector[i]] + 1
    nodes = {"id": ids[infected], "generation": gen[infected], "day": day[infected]}
    edges = [(int(infector[i]), int(i)) for i in ids[infected] if infector[i] >= 0]
    return {"nodes": nodes, "edges": edges}


def offspring_counts(person):
    """Number of direct infections caused by each person."""
    ids = person["person_id"]
    infector = person["infector_id"]
    counts = np.zeros(len(ids), dtype=int)
    valid = infector[infector >= 0]
    np.add.at(counts, valid, 1)
    return counts
