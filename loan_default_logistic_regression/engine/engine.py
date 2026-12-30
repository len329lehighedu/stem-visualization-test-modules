"""Engine facade: owns the built-in data, the pre-fitted model and the shared weights."""
import numpy as np

from engine import data_builder, model, applicant_input
from engine.check_datafile import check_frame


class Engine:
    """Holds the built-in applicant set and the pre-fitted logistic model."""

    def __init__(self, seed=42):
        self.seed = seed
        self._listeners = []  # callables told the new coefficients after every change
        self.frame, self.means, self.sds, self.seed_used = data_builder.build_applicants(seed)
        check_frame(self.frame)
        self.z = data_builder.standardise(self.frame, self.means, self.sds)
        self.defaulted = self.frame["defaulted"].to_numpy().astype(bool)
        self.fitted = model.fit_default(self.z, self.defaulted)
        self.prevalence = float(self.defaulted.mean())

    # ---- shared coefficient store -------------------------------------
    def current_weights(self, storage):
        """Shared coefficients b0..b3 in storage, or the fitted defaults."""
        return dict(storage.get("weights", self.fitted))

    def subscribe(self, listener):
        """Register listener(weights), called after every change of the shared coefficients."""
        self._listeners.append(listener)

    def set_weights(self, storage, weights):
        """Store the shared coefficients, tell every subscribed tab, and return them."""
        storage["weights"] = {k: float(v) for k, v in weights.items()}
        for listener in list(self._listeners):
            listener(dict(storage["weights"]))
        return storage["weights"]

    def reset_weights(self, storage):
        """Restore the fitted weights."""
        return self.set_weights(storage, self.fitted)

    # ---- scoring -------------------------------------------------------
    def probabilities(self, weights):
        """Scores and probabilities for all built-in applicants."""
        return model.predict_proba(weights, self.z)

    def decisions(self, weights, threshold):
        """Refused mask (p >= threshold) for the built-in applicants."""
        _, p = self.probabilities(weights)
        return model.decide(p, threshold)

    def confusion(self, weights, threshold):
        """Confusion counts and metrics at a threshold."""
        refused = self.decisions(weights, threshold)
        return model.confusion(refused, self.defaulted)

    def baseline(self):
        """Approve-everyone baseline metrics."""
        return model.baseline(self.defaulted)

    def cost_grid(self, weights, cost_ratio):
        """Cost over thresholds 0.01-0.99 for the current weights."""
        _, p = self.probabilities(weights)
        return model.cost_grid(p, self.defaulted, cost_ratio)

    def threshold_sweep(self, weights):
        """Missed and wrongly refused counts across the 0.01-0.99 grid."""
        thresholds = np.round(np.arange(1, 100) / 100.0, 2)
        _, p = self.probabilities(weights)
        missed, wrong = [], []
        for t in thresholds:
            c = model.confusion(model.decide(p, t), self.defaulted)
            missed.append(c["FN"])
            wrong.append(c["FP"])
        return thresholds, np.array(missed), np.array(wrong)

    def score_applicant(self, z, weights):
        """Score, probability and per-term contributions for one standardised applicant."""
        return model.score_one(z, weights)

    def predict_applicant(self, z, weights, threshold):
        """Full prediction for one applicant including the decision."""
        out = model.score_one(z, weights)
        out["decision"] = "refuse" if out["probability"] >= threshold else "approve"
        out["threshold"] = float(threshold)
        return out

    def parse_applicant(self, income_k, debt_ratio, years_employed):
        """Validate raw applicant inputs and standardise them."""
        return applicant_input.parse(income_k, debt_ratio, years_employed, self.means, self.sds)
