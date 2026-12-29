"""Shift direction from Q versus K, plus the plain-language reason.

Rule: Q < K shifts right, Q > K shifts left, |Q/K - 1| < 1e-3 gives none.
rule_direction is an independent rule table based only on stoichiometry and the
sign of dH, used by the oracle tests.
"""

from engine.reactions import get_reaction
from engine.equilibrium import q_value

TOL = 1e-3
# The text the learner sees in the shift indicator.
DIRECTION_TEXT = {"right": "shifts right", "left": "shifts left", "none": "no shift"}


def shift_text(direction: str) -> str:
    """'shifts right', 'shifts left' or 'no shift' for the indicator."""
    return DIRECTION_TEXT[direction]


def shift_direction(q: float, k: float) -> str:
    """Return 'right', 'left' or 'none' from the Q versus K comparison."""
    if k <= 0:
        raise ValueError("K must be positive.")
    ratio = q / k
    if abs(ratio - 1.0) < TOL:
        return "none"
    return "right" if ratio < 1.0 else "left"


def describe_change(name: str, stressed_species: str, species_change_pct: float,
                    temperature_k: float, t_ref: float, volume_factor: float,
                    inert_gas_mol_fraction: float, catalyst: bool) -> str:
    """Name the specific change the learner made, for the reason sentence."""
    parts = []
    if species_change_pct != 0:
        verb = "added" if species_change_pct > 0 else "removed"
        parts.append(f"{verb} {stressed_species} ({abs(species_change_pct):.0f}%)")
    if abs(temperature_k - t_ref) > 1e-9:
        parts.append(f"changed temperature to {temperature_k:.0f} K")
    if volume_factor != 1.0:
        parts.append(f"changed the volume by a factor of {volume_factor:.2f}")
    if inert_gas_mol_fraction > 0:
        parts.append(f"added inert gas at constant volume ({inert_gas_mol_fraction:.2f} mol per mol)")
    if catalyst:
        parts.append("added a catalyst")
    if not parts:
        return "made no change"
    return "; ".join(parts)


def reason_sentence(name: str, direction: str, change_text: str, q: float, k: float) -> str:
    """Plain-language sentence: what changed and why the system moved that way."""
    if direction == "none":
        return (f"You {change_text}. Q equals K, so the reaction has no net shift "
                f"and the balance stays where it is.")
    if direction == "right":
        return (f"You {change_text}. Q is {q:.3g}, below K = {k:.3g}, so the reaction "
                f"moves right (forward) to reach K.")
    return (f"You {change_text}. Q is {q:.3g}, above K = {k:.3g}, so the reaction "
            f"moves left (backward) to reach K.")


def rule_direction(name: str, change: dict) -> str:
    """Independent rule table: direction from stoichiometry and dH sign only.

    change keys: kind in {species, temperature, volume, inert, catalyst}; for species:
    species and pct; for temperature: delta (K); for volume: volume_factor.
    Callers pass pct for species changes and delta (K, new minus T_ref) for temperature.
    """
    rec = get_reaction(name)
    nu = rec["nu"]
    kind = change["kind"]
    if kind == "species":
        sp = change["species"]
        pct = change["pct"]
        if pct == 0 or sp not in nu:
            return "none"
        if pct > 0:
            return "right" if nu[sp] < 0 else "left"
        return "left" if nu[sp] < 0 else "right"
    if kind == "temperature":
        delta = change["delta"]
        if delta == 0:
            return "none"
        endothermic = rec["dH_kJ"] > 0
        if delta > 0:
            return "right" if endothermic else "left"
        return "left" if endothermic else "right"
    if kind == "volume":
        f = change["volume_factor"]
        dn = rec["dn_gas"]
        if f == 1.0 or dn == 0:
            return "none"
        # Compression (f < 1) favours fewer gas moles: products are the fewer-mole side when dn < 0.
        if f < 1.0:
            return "right" if dn < 0 else "left"
        return "left" if dn < 0 else "right"
    if kind in ("inert", "catalyst"):
        return "none"
    raise ValueError(f"Unknown change kind '{kind}'.")


def direction_from_state(name: str, conc: dict, k: float) -> tuple[float, str]:
    """Q for a composition and the resulting direction."""
    q = q_value(name, conc)
    return q, shift_direction(q, k)
