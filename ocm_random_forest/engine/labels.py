"""Readable names and units for the OCM columns."""

# Known OCM column codes with a readable name and unit. Raw codes are never shown as labels for these.
NAMES = {
    "Temp": "temperature in °C",
    "Total_flow": "total flow in sccm",
    "Ar_flow": "Ar flow in sccm",
    "CH4_flow": "CH4 flow in sccm",
    "O2_flow": "O2 flow in sccm",
    "CT": "contact time in s",
    "CH4/O2": "CH4/O2 ratio",
    "M1_mol_percentage": "M1 share in mol %",
    "M2_mol_percentage": "M2 share in mol %",
    "M3_mol_percentage": "M3 share in mol %",
    "M2_mol": "M2 amount in mol",
    "M3_mol": "M3 amount in mol",
    "M1_atom_number": "M1 atomic number",
    "M2_atom_number": "M2 atomic number",
    "M3_atom_number": "M3 atomic number",
    "Support_ID": "support ID",
}


def readable_label(column: str) -> str:
    """Name with unit for a known column; a cleaned name without unit otherwise."""
    column = str(column)
    if column in NAMES:
        return NAMES[column]
    cleaned = column.replace("_", " ").replace("/", " / ").strip()
    return " ".join(cleaned.split()).lower()
