"""Closed-form compound interest, annuity and inflation calculations.

Conventions: the annual rate is effective, so a lump sum grows as P(1+r)^n.
Monthly deposits are made at the end of each month and compound on the
equivalent monthly rate i=(1+r)^(1/12)-1, so the annuity is consistent with
the lump-sum formula.
"""
import numpy as np
import pandas as pd


def fv_lump(P: float, r_pct: float, n: float) -> float:
    """Future value of a lump sum with compound growth: P(1+r)^n."""
    r = r_pct / 100.0
    return float(P * (1.0 + r) ** n)


def fv_simple(P: float, r_pct: float, t: float) -> float:
    """Future value of a lump sum with simple interest: P(1+rt)."""
    r = r_pct / 100.0
    return float(P * (1.0 + r * t))


def monthly_rate(r_pct: float) -> float:
    """Equivalent monthly rate i=(1+r)^(1/12)-1."""
    r = r_pct / 100.0
    return float((1.0 + r) ** (1.0 / 12.0) - 1.0)


def fv_annuity(M: float, r_pct: float, n: float) -> float:
    """Future value of end-of-month deposits M over n years.

    Uses M*((1+i)^(12n)-1)/i; the r=0 limit is M*12n.
    """
    if r_pct == 0:
        return float(M * 12 * n)
    i = monthly_rate(r_pct)
    return float(M * ((1.0 + i) ** (12 * n) - 1.0) / i)


def balance_curves(P: float, M: float, r_pct: float, n: int, interest_type: str = "compound") -> pd.DataFrame:
    """Year-by-year balances for a lump sum and monthly deposits.

    Columns: year (0..n), lump_sum, monthly, deposits_lump, deposits_monthly,
    interest_lump, interest_monthly. Simple interest on the lump sum is P(1+rt);
    simple monthly deposits earn simple interest for their own time in the horizon.
    """
    years = np.arange(0, int(n) + 1)
    r = r_pct / 100.0
    if interest_type == "simple":
        lump = P * (1.0 + r * years)
        monthly = np.zeros(len(years))
        for idx, t in enumerate(years):
            months = 12 * int(t)
            if months > 0:
                j = np.arange(1, months + 1)
                monthly[idx] = float(np.sum(M * (1.0 + r * (months - j + 1) / 12.0)))
    else:
        lump = P * (1.0 + r) ** years
        i = monthly_rate(r_pct)
        if r_pct == 0:
            monthly = M * 12.0 * years
        else:
            monthly = M * ((1.0 + i) ** (12.0 * years) - 1.0) / i
    deposits_lump = np.full(len(years), float(P))
    deposits_lump = deposits_lump.astype(float)
    deposits_monthly = M * 12.0 * years
    return pd.DataFrame({
        "year": years.astype(int),
        "lump_sum": np.asarray(lump, dtype=float),
        "monthly": np.asarray(monthly, dtype=float),
        "deposits_lump": deposits_lump,
        "deposits_monthly": deposits_monthly.astype(float),
        "interest_lump": np.asarray(lump, dtype=float) - deposits_lump,
        "interest_monthly": np.asarray(monthly, dtype=float) - deposits_monthly,
    })


def fair_monthly(P: float, n: int, rule: str, M_entered: float):
    """Monthly amount and total paid-in under a fairness rule.

    equal_total_paid_in: M=P/(12n), so total paid-in equals P.
    equal_monthly_amount: the entered M is used; total paid-in is 12nM.
    Returns (M_used, total_paid_in_for_monthly).
    """
    if rule == "equal_total_paid_in":
        M = P / (12.0 * n)
    elif rule == "equal_monthly_amount":
        M = float(M_entered)
    else:
        raise ValueError(f"Unknown comparison rule: {rule}")
    return float(M), float(12.0 * n * M)


def real_value(nominal: float, inflation_pct: float, years: float) -> float:
    """Purchasing-power value: nominal/(1+inf)^years."""
    inf = inflation_pct / 100.0
    return float(nominal / (1.0 + inf) ** years)


def real_return(r_pct: float, inf_pct: float) -> float:
    """Fisher real return (1+r)/(1+inf)-1 as a fraction."""
    return float((1.0 + r_pct / 100.0) / (1.0 + inf_pct / 100.0) - 1.0)


def split_balance(balance: float, deposits: float):
    """Split a final balance into (deposits, interest); the two sum to balance."""
    return float(deposits), float(balance - deposits)


def early_late(amount: float, r_pct: float, n: int, delay: int, mode: str = "lump"):
    """Balance series for a start at year 0 and a start at year `delay`.

    Both are evaluated on the same horizon n; the late series has n-delay years
    of growth. Returns two arrays of length n+1 (zeros before the late start).
    """
    years = np.arange(0, int(n) + 1)
    early = amount * (1.0 + r_pct / 100.0) ** years
    late_years = np.clip(years - int(delay), 0, None)
    late = np.where(years >= int(delay), amount * (1.0 + r_pct / 100.0) ** late_years, 0.0)
    return early.astype(float), late.astype(float)


def year_table(P: float, M: float, r_pct: float, n: int) -> pd.DataFrame:
    """Year-by-year balances with the recurrences used in the tabs.

    Lump sum: B_t = B_(t-1)(1+r). Monthly: B_t = B_(t-1)(1+i)^12 + M*((1+i)^12-1)/i.
    """
    r = r_pct / 100.0
    i = monthly_rate(r_pct)
    lump = [float(P)]
    monthly = [0.0]
    for _ in range(int(n)):
        lump.append(lump[-1] * (1.0 + r))
        if r_pct == 0:
            monthly.append(monthly[-1] + 12.0 * M)
        else:
            monthly.append(monthly[-1] * (1.0 + i) ** 12 + M * ((1.0 + i) ** 12 - 1.0) / i)
    return pd.DataFrame({"year": np.arange(0, int(n) + 1), "lump_sum": lump, "monthly": monthly})
