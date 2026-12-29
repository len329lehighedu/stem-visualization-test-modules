"""Fixed-seed example data sets: exact curve plus pH noise and volume jitter."""
import numpy as np
import pandas as pd

from engine.curve import build_curve

EXAMPLES = {
    "strong_strong": {"analyte_kind": "acid", "acid_type": "strong", "pka": 4.75,
                      "analyte_conc": 0.1, "titrant_conc": 0.1, "analyte_volume_ml": 25.0},
    "acetic_acid": {"analyte_kind": "acid", "acid_type": "weak", "pka": 4.75,
                    "analyte_conc": 0.1, "titrant_conc": 0.1, "analyte_volume_ml": 25.0},
    "ammonia": {"analyte_kind": "base", "acid_type": "weak", "pka": 9.25,
                "analyte_conc": 0.1, "titrant_conc": 0.1, "analyte_volume_ml": 25.0},
}
SEED = 42
NOISE_SD = 0.03
JITTER_ML = 0.01


def load_example(name):
    """Return a DataFrame with volume_titrant_mL and pH for a bundled example."""
    if name not in EXAMPLES:
        raise ValueError("Unknown example '%s'." % name)
    curve = build_curve(EXAMPLES[name])
    rng = np.random.default_rng(SEED)
    vol = curve["volume"] + rng.normal(0.0, JITTER_ML, size=curve["volume"].shape)
    vol = np.maximum.accumulate(np.clip(vol, 0.0, None))
    ph = np.clip(curve["pH"] + rng.normal(0.0, NOISE_SD, size=curve["pH"].shape), 0.0, 14.0)
    return pd.DataFrame({"volume_titrant_mL": vol, "pH": ph})
