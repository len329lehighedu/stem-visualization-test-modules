"""Daily stochastic SIR on the town graph with vaccination, isolation and beds.

State codes: 0 susceptible, 1 infected, 2 recovered, 3 vaccinated immune.
All randomness comes from numpy default_rng(seed).
"""
from dataclasses import dataclass

import numpy as np

from engine.settings import (N_PEOPLE, INITIAL_CASES, SEVERE_FRACTION,
                            DEATH_WITH_BED, DEATH_WITHOUT_BED, MAX_DAYS, TOWN_SEED,
                            OutbreakSettings)
from engine.town import build_town

S, I, R, V = 0, 1, 2, 3


@dataclass
class OutbreakResult:
    """Everything one run produces."""
    states: np.ndarray
    counts: dict
    isolated: np.ndarray
    overflow_days: int
    final_size: int
    peak_infected: int
    peak_day: int
    deaths: int
    infector: np.ndarray
    infect_day: np.ndarray
    calibrated_p: float
    settings: OutbreakSettings
    mode: str


def calibrate_p(r0, q, infectious_days):
    """Per-day edge transmission probability so the spatial R0 target is met.

    Uses p = 1 - (1 - R0/q)^(1/D), capped to keep it a probability.
    """
    base = min(max(r0 / q, 0.0), 0.999999)
    return float(1.0 - (1.0 - base) ** (1.0 / infectious_days))


def run_outbreak(settings, seed=None, mode="spatial"):
    """Run one outbreak and return an OutbreakResult."""
    seed = settings.seed if seed is None else int(seed)
    town = build_town(TOWN_SEED, mode)
    edges = town.edges
    rng = np.random.default_rng(seed)
    D = int(settings.infectious_days)
    p = calibrate_p(settings.r0, town.excess_degree, D)
    edge_u, edge_v = edges[:, 0], edges[:, 1]

    # Vaccination: round(coverage*N) people chosen at random; each is immune with efficacy.
    n_vax = int(round(settings.vaccination_coverage * N_PEOPLE))
    vax_people = rng.permutation(N_PEOPLE)[:n_vax]
    immune = np.zeros(N_PEOPLE, dtype=bool)
    vax_mask = np.zeros(N_PEOPLE, dtype=bool)
    vax_mask[vax_people] = True
    immune[vax_people] = rng.random(n_vax) < settings.vaccine_efficacy

    state = np.full(N_PEOPLE, S, dtype=np.int8)
    state[vax_mask] = V
    state[immune] = V  # immune vaccinated shown as V; failed vaccines stay S below
    state[vax_mask & ~immune] = S

    # Initial cases drawn from non-immune people.
    candidates = np.flatnonzero(state == S)
    cases = rng.choice(candidates, size=INITIAL_CASES, replace=False)
    infect_day = np.full(N_PEOPLE, -1, dtype=np.int32)
    infector = np.full(N_PEOPLE, -1, dtype=np.int64)
    state[cases] = I
    infect_day[cases] = 0

    severe = np.zeros(N_PEOPLE, dtype=bool)
    severe_draw = rng.random(N_PEOPLE) < SEVERE_FRACTION
    death_draw = rng.random(N_PEOPLE)
    isolate_draw = rng.random(N_PEOPLE) < settings.isolation_compliance
    isolated = np.zeros(N_PEOPLE, dtype=bool)
    deaths = 0
    extra_harm_mask = np.zeros(N_PEOPLE, dtype=bool)

    states = [state.copy()]
    counts = {k: [] for k in ("day", "S", "I", "R", "V", "severe", "beds_in_use", "isolated")}
    overflow_days = 0
    day = 0
    beds = settings.hospital_beds

    def record(day_idx):
        counts["day"].append(day_idx)
        counts["S"].append(int(np.sum(state == S)))
        counts["I"].append(int(np.sum(state == I)))
        counts["R"].append(int(np.sum(state == R)))
        counts["V"].append(int(np.sum(state == V)))
        sev_now = int(np.sum(severe & (state == I)))
        counts["severe"].append(sev_now)
        counts["beds_in_use"].append(min(sev_now, beds))
        counts["isolated"].append(int(np.sum(isolated & (state == I))))

    record(0)

    while day < MAX_DAYS and np.any(state == I):
        day += 1
        infectious = state == I
        age = day - infect_day  # days since infection (for infected people)
        # Isolation: cases with compliance and past the delay stay home.
        # Transmission happens on infection-age 1..delay (the formula's min(delay, D) days), so isolation
        # starts on the first day with age strictly greater than the delay.
        newly_iso = infectious & isolate_draw & (age > settings.isolation_delay_days) & ~isolated
        isolated |= newly_iso
        transmitting = infectious & ~isolated

        # Transmission across edges (vectorised).
        t_u = transmitting[edge_u]
        t_v = transmitting[edge_v]
        s_u = state[edge_u] == S
        s_v = state[edge_v] == S
        draws = rng.random(len(edges))
        hit_v = t_u & s_v & (draws < p)
        hit_u = t_v & s_u & (draws < p)
        new_inf = np.zeros(N_PEOPLE, dtype=bool)
        new_inf[edge_v[hit_v]] = True
        new_inf[edge_u[hit_u]] = True
        # Record one infector per newly infected person (first matching edge).
        for eu, ev in zip(edge_u[hit_v], edge_v[hit_v]):
            if infector[ev] == -1 and state[ev] == S:
                infector[ev] = eu
        for eu, ev in zip(edge_v[hit_u], edge_u[hit_u]):
            if infector[ev] == -1 and state[ev] == S:
                infector[ev] = eu
        new_inf &= state == S
        state[new_inf] = I
        infect_day[new_inf] = day

        # Severity: severe cases hold beds from infection day 2 until recovery.
        severe |= new_inf & severe_draw

        # Recovery after infectious period.
        recovering = (state == I) & (day - infect_day >= D)
        if np.any(recovering):
            rec_idx = np.flatnonzero(recovering)
            for pid in rec_idx:
                holds_bed = severe[pid] and (infect_day[pid] + 2 <= day)
                in_use_before = int(np.sum(severe & (state == I) & (infect_day + 2 <= day)))
                has_bed = holds_bed and in_use_before <= beds
                p_death = DEATH_WITH_BED if has_bed else DEATH_WITHOUT_BED
                if severe[pid] and death_draw[pid] < p_death:
                    deaths += 1
                elif (not severe[pid]) and death_draw[pid] < DEATH_WITH_BED * 0.5:
                    deaths += 1
                if severe[pid] and not has_bed:
                    extra_harm_mask[pid] = True
            state[rec_idx] = R

        # Bed overflow bookkeeping.
        sev_now = int(np.sum(severe & (state == I)))
        if sev_now > beds:
            overflow_days += 1
        states.append(state.copy())
        record(day)

    states_arr = np.array(states, dtype=np.int8)
    counts_arr = {k: np.array(v) for k, v in counts.items()}
    ever_infected = int(np.sum(infect_day >= 0))
    peak_idx = int(np.argmax(counts_arr["I"]))
    return OutbreakResult(
        states=states_arr, counts=counts_arr, isolated=isolated,
        overflow_days=int(overflow_days), final_size=ever_infected,
        peak_infected=int(counts_arr["I"][peak_idx]),
        peak_day=int(counts_arr["day"][peak_idx]), deaths=int(deaths),
        infector=infector, infect_day=infect_day, calibrated_p=p,
        settings=settings, mode=mode)
