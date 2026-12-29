"""Pure-Python brute-force kNN used only by tests as an independent oracle."""
import math


def reference_predict(train_x, train_y, query, k):
    """Predict one query point; ties go to the class of the nearest neighbour."""
    ranked = sorted(
        range(len(train_x)),
        key=lambda i: (math.dist(train_x[i], query), i),
    )[:k]
    votes = {0: 0, 1: 0}
    for i in ranked:
        votes[int(train_y[i])] += 1
    if votes[0] == votes[1]:
        return int(train_y[ranked[0]])
    return 1 if votes[1] > votes[0] else 0


def reference_all(train_x, train_y, queries, k):
    """Predictions for a list of query points."""
    return [reference_predict(train_x, train_y, q, k) for q in queries]
