"""Engine wrapper that runs one scenario for all tabs."""
from . import calc, checks


class Engine:
    """Stateless facade over calc and checks."""

    def run_scenario(self, params: dict) -> dict:
        """Validate params and return the quantities the tabs display."""
        checks.validate_inputs(**params)
        P = float(params["deposit"])
        r = float(params["annual_rate"])
        n = int(params["years"])
        M = float(params.get("monthly_deposit", 0.0))
        inf = float(params.get("inflation_rate", 0.0))
        kind = params.get("interest_type", "compound")
        curves = calc.balance_curves(P, M, r, n, kind)
        final = float(curves["lump_sum"].iloc[-1])
        deposits_total, interest_total = calc.split_balance(final, P)
        return {
            "curves": curves,
            "final_lump": final,
            "split": (deposits_total, interest_total),
            "real_value": calc.real_value(final, inf, n),
            "real_return": calc.real_return(r, inf),
            "early_late": calc.early_late(P, r, n, n // 2, "lump"),
            "year_table": calc.year_table(P, M, r, n),
        }
