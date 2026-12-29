"""Engine: data loading, validation at the boundary, and the run cache.

The tabs call this class; nothing here imports Bokeh.
"""
import uuid
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from engine import check_datafile, example_data, pca
from engine.formatting import dropped_rows_text, subsample_text

COLOUR_NONE = "none"


class Engine:
    """Holds no session state; runs are stored by the tabs in their storage dict."""

    def load_example(self) -> pd.DataFrame:
        """Return the built-in dataset."""
        return example_data.load_example()

    def load_upload(self, raw: bytes, name: str) -> Tuple[pd.DataFrame, List[str]]:
        """Parse an uploaded CSV. Returns the frame and notices."""
        if not raw:
            raise ValueError("The uploaded file is empty.")
        return check_datafile.decode_csv(raw, name)

    def numeric_columns(self, df: pd.DataFrame) -> List[str]:
        """Columns offered for selection in PCA."""
        return check_datafile.numeric_columns(df)

    def check(self, df: pd.DataFrame, columns: Sequence[str]):
        """Data-check rows, a blocked flag and a plain message."""
        return check_datafile.check_report(df, list(columns))

    def _matrix(self, df: pd.DataFrame, columns: Sequence[str]) -> Tuple[np.ndarray, np.ndarray, int]:
        """Listwise-deleted numeric matrix of the selected columns.

        The colour column is never read here.
        """
        cols = list(columns)
        if len(cols) < 2:
            raise ValueError("Select at least 2 numeric columns.")
        frame = pd.DataFrame({c: check_datafile.to_numeric_series(df[c]) for c in cols})
        usable = frame.dropna(axis=0, how="any")
        if len(usable) < 3:
            raise ValueError("Too few complete rows: at least 3 rows without missing values are needed.")
        X = usable.to_numpy(dtype=float)
        rows = np.asarray(usable.index)
        return X, rows, len(frame) - len(usable)

    def fit(self, df: pd.DataFrame, columns: Sequence[str], standardize: bool) -> Dict:
        """Run PCA on the selected columns and return a stored run dict."""
        cols = list(columns)
        X, rows, dropped = self._matrix(df, cols)
        if standardize:
            keep = X.std(axis=0, ddof=1) > 0
            if not keep.all():
                constant = [c for c, k in zip(cols, keep) if not k]
                raise ValueError("Constant columns cannot be standardized and are excluded: "
                                 + ", ".join(constant) + ".")
        X_used, rows_used, subsampled = pca.subsample_rows(X, rows)
        result = pca.fit_svd(X_used, standardize)
        result.update({
            "run_id": uuid.uuid4().hex,
            "columns": cols,
            "row_index": rows_used,
            "X": X_used,
            "dropped": dropped,
            "total_rows": len(df),
            "dropped_text": dropped_rows_text(dropped, len(df)),
            "subsample_text": subsample_text(len(rows_used), len(X)) if subsampled else None,
        })
        return result

    def compare(self, df: pd.DataFrame, columns: Sequence[str]) -> Tuple[Dict, Dict]:
        """Standardized and unstandardized fits on the same rows."""
        return self.fit(df, columns, True), self.fit(df, columns, False)

    def colour_values(self, df: pd.DataFrame, colour: str, rows: np.ndarray) -> Optional[np.ndarray]:
        """Colour values for the given row positions; never part of the fit."""
        if colour in (None, "", COLOUR_NONE) or colour not in df.columns:
            return None
        return df[colour].to_numpy()[rows]

    def loadings_for(self, run: Dict, component: int) -> np.ndarray:
        """Loadings of one component (1-based)."""
        return run["loadings"][component - 1]

    def eigen_for(self, run: Dict, component: int) -> float:
        """Eigenvalue of one component (1-based)."""
        return float(run["eigenvalues"][component - 1])
