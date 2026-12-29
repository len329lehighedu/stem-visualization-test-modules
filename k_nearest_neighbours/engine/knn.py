"""Brute-force k-nearest neighbours with Euclidean distance and majority vote."""
import numpy as np


def _sorted_neighbours(train_x, query_x):
    """Return neighbour indices (n_query, n_train) sorted by distance, stable."""
    diff = query_x[:, None, :] - train_x[None, :, :]
    dist = np.sqrt(np.sum(diff * diff, axis=2))
    # Stable sort: equal distances keep the lower training index first.
    return np.argsort(dist, axis=1, kind="stable"), dist


def knn_all_k(train_x, train_y, query_x, k_max):
    """Predictions for every k in 1..k_max, shape (k_max, n_query).

    Votes are cumulative sums over the sorted neighbour labels. An even-k tie
    goes to the class of the single nearest neighbour.
    """
    train_x = np.asarray(train_x, dtype=np.float64)
    query_x = np.asarray(query_x, dtype=np.float64)
    train_y = np.asarray(train_y, dtype=int)
    order, _ = _sorted_neighbours(train_x, query_x)
    labels = train_y[order][:, :k_max]  # (n_query, k_max)
    ones = np.cumsum(labels, axis=1)  # votes for class 1 among first k
    ks = np.arange(1, labels.shape[1] + 1)
    frac1 = ones / ks[None, :]
    pred = np.where(frac1 > 0.5, 1, 0)
    tie = (2 * ones == ks[None, :])
    pred = np.where(tie, labels[:, :1], pred)
    return pred.T.astype(int)


def knn_predict(train_x, train_y, query_x, k):
    """Predict labels for query points using k neighbours."""
    return knn_all_k(train_x, train_y, query_x, k)[k - 1]


def query_neighbours(train_x, train_y, point, k):
    """Details of the k nearest training points to one point."""
    train_x = np.asarray(train_x, dtype=np.float64)
    train_y = np.asarray(train_y, dtype=int)
    point = np.asarray(point, dtype=np.float64).reshape(1, 2)
    order, dist = _sorted_neighbours(train_x, point)
    idx = order[0, :k]
    labels = train_y[idx]
    votes = {0: int(np.sum(labels == 0)), 1: int(np.sum(labels == 1))}
    if votes[0] == votes[1]:
        prediction = int(labels[0])
    else:
        prediction = 1 if votes[1] > votes[0] else 0
    return {
        "indices": idx,
        "distances": dist[0, idx],
        "labels": labels,
        "votes": votes,
        "prediction": prediction,
    }
