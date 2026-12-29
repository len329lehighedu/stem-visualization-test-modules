"""Engine: loads data once and orchestrates runs for the tabs."""
import numpy as np

from engine import check_datafile as cd
from engine.forest import fit_forest
from engine.metrics import error_tables, permutation_importances, score_splits
from engine.splits import make_split
from engine.whatif import whatif_curve

SEED = 0
SPLIT_EXPLANATION = ("A random split can put experiments of the same catalyst on both sides, "
                     "so its score is flattered; a split by catalyst tests on catalysts the "
                     "forest has never seen, which is the honest score.")


class Engine:
    """Holds the cleaned data (loaded once per process) and runs the model."""

    def __init__(self):
        self._df = None
        self._dropped = 0

    def data(self):
        """Cleaned full frame and dropped count; loaded on first use."""
        if self._df is None:
            self._df, self._dropped = cd.load_data()
        return self._df, self._dropped

    def summary(self):
        df, dropped = self.data()
        return cd.data_summary(df, dropped)

    def default_inputs(self):
        """Default input columns: conditions and composition, no outcomes."""
        df, _ = self.data()
        wanted = ["Temp", "Total_flow", "Ar_flow", "CH4_flow", "O2_flow", "CT",
                  "CH4/O2", "M1_mol_percentage", "M2_mol_percentage",
                  "M3_mol_percentage", "M2_mol", "M3_mol", "M1_atom_number",
                  "M2_atom_number", "M3_atom_number", "Support_ID"]
        return [c for c in wanted if c in df.columns]

    def train(self, inputs, include_outcomes, temp_range, supports,
              split_method, test_fraction, n_estimators, max_depth, seed=SEED):
        """Validate, filter, split, fit and score. Returns a run dict."""
        df, _ = self.data()
        inputs = cd.validate_inputs(df, inputs, include_outcomes)
        warning = cd.leakage_warning(inputs)
        sub = cd.apply_filters(df, temp_range, supports)
        split = make_split(sub, split_method, float(test_fraction), seed)
        fit = fit_forest(sub, split, inputs, n_estimators, max_depth, seed)
        scores = score_splits(fit["predictions"], fit["targets"])
        return {"frame": sub, "split": split, "fit": fit, "scores": scores,
                "warning": warning, "inputs": inputs, "seed": seed,
                "split_method": split_method}

    def compare_splits(self, inputs, include_outcomes, temp_range, supports,
                       test_fraction, n_estimators, max_depth, seed=SEED):
        """Train the same forest on a random split and on a split by catalyst.

        Returns {'random': run, 'by_catalyst': run, 'explanation': str}; each run
        has the same keys as train().
        """
        runs = {}
        for method in ("random", "by_catalyst"):
            runs[method] = self.train(inputs, include_outcomes, temp_range, supports,
                                      method, test_fraction, n_estimators, max_depth, seed)
        runs["explanation"] = SPLIT_EXPLANATION
        return runs

    def breakdown(self, run, group):
        return error_tables(run["frame"], run["split"],
                            run["fit"]["predictions"], group)

    def permutation(self, run):
        fit, split, sub = run["fit"], run["split"], run["frame"]
        X = fit["imputer"].transform(sub[fit["inputs"]].to_numpy(float)[split["validation"]])
        y = sub[cd.TARGET].to_numpy(float)[split["validation"]]
        return permutation_importances(fit["model"], X, y, run["seed"])

    def whatif(self, run, varied, setting):
        sub = run["frame"].iloc[run["split"]["train"]]
        return whatif_curve(run["fit"]["model"], run["fit"]["imputer"], sub,
                            run["inputs"], varied, float(setting))

    @staticmethod
    def finite(values):
        return bool(np.all(np.isfinite(np.asarray(values, float))))
