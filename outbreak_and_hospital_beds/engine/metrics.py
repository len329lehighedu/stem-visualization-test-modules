"""Pure metric functions built on OutbreakResult."""
import numpy as np

from engine.settings import N_PEOPLE, OutbreakSettings
from engine.simulate import run_outbreak, S, I, R, V
from engine.town import build_town


def counts_table(states):
    """Return counts per day as an array (days, 4) and assert S+I+R+V=N."""
    table = np.stack([(states == k).sum(axis=1) for k in (S, I, R, V)], axis=1)
    if not np.all(table.sum(axis=1) == N_PEOPLE):
        raise AssertionError("S+I+R+V does not equal the population on some day")
    return table


def final_size(result):
    """Everyone ever infected, including initial cases."""
    return int(result.final_size)


def peak(result):
    """(peak infected including isolated, day of peak)."""
    return int(result.peak_infected), int(result.peak_day)


# Cases infected while at least 99% of the town is susceptible. A looser cut (90%) lets depletion
# pull the mean 10-15% below the formula; at 99% the measured mean matches it within about 3%.
EARLY_SUSCEPTIBLE_SHARE = 0.99


def observed_secondaries(result):
    """Secondary infections per case, from the early phase of the outbreak.

    Over a whole outbreak every infection except the first cases is someone's secondary, so the
    average over all cases is about 1 whatever R0 is. R0 is the average in a fully susceptible town,
    so the mean uses only cases infected while the town is still almost fully susceptible.
    'by_cohort' lists every finished infection-day cohort for display.
    """
    infector = result.infector
    infect_day = result.infect_day
    D = result.settings.infectious_days
    last_day = len(result.counts["day"]) - 1
    finished = np.flatnonzero((infect_day >= 0) & (infect_day + D <= last_day))
    secondaries = np.zeros(N_PEOPLE, dtype=int)
    valid = infector >= 0
    np.add.at(secondaries, infector[valid], 1)
    cohorts = {}
    for d in np.unique(infect_day[finished]) if len(finished) else []:
        members = finished[infect_day[finished] == d]
        cohorts[int(d)] = float(secondaries[members].mean())
    # Depletion is measured against the susceptibles at day 0, not the whole town: with vaccination
    # most people start immune, and a share of the whole town would never reach 99%.
    susceptible = np.asarray(result.counts["S"], dtype=float)
    susceptible_share = susceptible / susceptible[0] if susceptible[0] > 0 else susceptible
    early = finished[susceptible_share[infect_day[finished]] >= EARLY_SUSCEPTIBLE_SHARE]
    overall = float(secondaries[early].mean()) if len(early) else float("nan")
    return {"by_cohort": cohorts, "mean": overall, "n_cases": int(len(early))}


def r_effective(settings):
    """Formula R_eff = R0*(1 - coverage*efficacy)*(1 - compliance*(1 - min(delay,D)/D))."""
    D = settings.infectious_days
    frac = 1.0 - min(settings.isolation_delay_days, D) / D
    return float(settings.r0 * (1.0 - settings.vaccination_coverage * settings.vaccine_efficacy)
                 * (1.0 - settings.isolation_compliance * frac))


def herd_threshold(r0, efficacy):
    """(1 - 1/R0) / efficacy, capped at 1.0. Returns (threshold, above_one_flag)."""
    if efficacy <= 0:
        return 1.0, True
    raw = (1.0 - 1.0 / r0) / efficacy if r0 > 0 else 0.0
    return float(min(raw, 1.0)), bool(raw > 1.0)


def protected_flags(result, town=None):
    """Unvaccinated or failed-vaccine, never infected, with an immune vaccinated neighbour."""
    if town is None:
        town = build_town(7, result.mode)
    final = result.states[-1]
    immune_vax = final == V
    never_inf = result.infect_day < 0
    n = len(final)
    has_immune_nb = np.zeros(n, dtype=bool)
    e = town.edges
    np.logical_or.at(has_immune_nb, e[:, 0], immune_vax[e[:, 1]])
    np.logical_or.at(has_immune_nb, e[:, 1], immune_vax[e[:, 0]])
    return (~immune_vax) & never_inf & has_immune_nb


def mean_over_seeds(settings, seeds, mode="spatial"):
    """Mean final size, peak, secondaries and count of takeoff runs over seeds."""
    finals, peaks, secs, n_secondary = [], [], [], 0
    takeoff = 0
    for s in seeds:
        res = run_outbreak(settings, seed=int(s), mode=mode)
        finals.append(res.final_size)
        peaks.append(res.peak_infected)
        o = observed_secondaries(res)
        if o["n_cases"]:
            secs.append(o["mean"])
            n_secondary += o["n_cases"]
        if res.final_size > 0.10 * N_PEOPLE:
            takeoff += 1
    n = max(len(finals), 1)
    return {"mean_final_size": float(np.mean(finals)) if finals else 0.0,
            "mean_peak": float(np.mean(peaks)) if peaks else 0.0,
            "mean_secondaries": float(np.mean(secs)) if secs else float("nan"),
            "n_cases": n_secondary, "takeoff_runs": takeoff, "runs": n}
