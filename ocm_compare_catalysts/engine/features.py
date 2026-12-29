"""Column constants and selection validation."""

OPERATING_FEATURES = ["Temp", "Total_flow", "Ar_flow", "CH4_flow", "O2_flow", "CT", "CH4/O2"]
CATALYST_FEATURES = ["M1_mol_percentage", "M2_mol_percentage", "M3_mol_percentage",
                     "M2_mol", "M3_mol", "M1_atom_number", "M2_atom_number",
                     "M3_atom_number", "Support_ID"]
DEFAULT_FEATURES = OPERATING_FEATURES + CATALYST_FEATURES
TARGETS = ["C2y", "CH4_conv", "COy", "CO2y"]
YIELD_COLUMNS = ["C2y", "C2H6y", "C2H4y", "COy", "CO2y", "C2s", "C2H6s", "C2H4s",
                 "COs", "CO2s", "CH4_conv"]
POLY3_MAX_FEATURES = 10


def leakage_columns(target):
    """Columns that must never be features for the given target."""
    return [c for c in YIELD_COLUMNS if c != target] + [target]


def validate_selection(target, features, model_name=None):
    """Raise ValueError with a user message on an invalid selection."""
    if target not in TARGETS:
        raise ValueError(f"Unknown target '{target}'.")
    if not features:
        raise ValueError("Select at least one input feature.")
    if target in features:
        raise ValueError("The target cannot also be an input feature.")
    bad = [f for f in features if f in leakage_columns(target)]
    if bad:
        raise ValueError(f"Features leak the target: {', '.join(bad)}.")
    if model_name == "poly3" and len(features) > POLY3_MAX_FEATURES:
        raise ValueError(
            f"poly3 is limited to {POLY3_MAX_FEATURES} features; please remove some.")
