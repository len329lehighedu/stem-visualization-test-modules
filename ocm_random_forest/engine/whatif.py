"""What-if curves and nearest real experiments."""
import numpy as np

from engine.check_datafile import TARGET

GRID_POINTS = 50


def whatif_curve(model, imputer, train_df, inputs, varied, setting, neighbours=5):
    """Predicted C2y along a grid of one varied input, others at training medians.

    varied is 'Temp' or 'CH4/O2'; setting is the current value of that input.
    Returns the grid, predicted curve, predicted value at the setting, and the
    nearest real training experiments with standardized Euclidean distances.
    """
    if varied not in inputs:
        raise ValueError(f"'{varied}' is not an input of this forest.")
    med = train_df[inputs].median().to_numpy(float)
    mean = train_df[inputs].mean().to_numpy(float)
    sd = train_df[inputs].std(ddof=0).to_numpy(float)
    sd = np.where(sd > 0, sd, 1.0)
    j = inputs.index(varied)
    lo, hi = float(train_df[varied].min()), float(train_df[varied].max())
    grid = np.linspace(lo, hi, GRID_POINTS)

    def predict_at(values):
        base = np.tile(med, (len(values), 1))
        base[:, j] = values
        return model.predict(imputer.transform(base))

    curve = predict_at(grid)
    at_setting = float(predict_at(np.array([setting], float))[0])
    base_row = med.copy()
    base_row[j] = setting
    X_train = train_df[inputs].to_numpy(float)
    Z_train = (X_train - mean) / sd
    z_row = (base_row - mean) / sd
    dist = np.sqrt(((Z_train - z_row) ** 2).sum(axis=1))
    k = min(int(neighbours), len(dist))
    order = np.argsort(dist, kind="stable")[:k]
    nearest = train_df.iloc[order].copy()
    nearest["distance"] = dist[order]
    nearest["predicted"] = model.predict(imputer.transform(X_train[order]))
    nearest = nearest[["Name", "Temp", "CH4/O2", TARGET, "predicted", "distance"]]
    return {"grid": grid, "curve": curve, "value": at_setting,
            "nearest": nearest.reset_index(drop=True)}
