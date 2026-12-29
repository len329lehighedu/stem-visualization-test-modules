"""Discrete-time chain-binomial agent simulation (dt = 0.25 day).

States: 0 = S, 1 = I, 2 = R, 3 = V (vaccinated), 4 = D (dead).
The whole run is simulated once and returned as a timeline; the tabs play it back.
"""
import numpy as np

from engine.validate import validate_inputs
from engine.town import build_town

DT = 0.25
N_DEFAULT = 1500
SEEDS_INITIAL = 5
MAX_DAYS = 365           # a run goes on until nobody is infectious, but never past this
P_SEVERE = 0.10
P_DEATH_BED = 0.05
P_DEATH_NO_BED = 0.40
ISOLATED_FACTOR = 0.10
SNAPSHOTS = 120  # roughly the number of playback frames

S, I, R, V, D = 0, 1, 2, 3, 4
STATE_NAMES = ("S", "I", "R", "V", "D")


def run_outbreak(params, n=N_DEFAULT, days=120):
    """Simulate one outbreak.

    params: dict with r0, infectious_days, vaccination_pct, isolation_pct,
            isolation_delay_days, beds, town_type, optionally seed (default 1).
    days is the least horizon; the run continues while anyone is still infectious,
    up to MAX_DAYS, so a slow outbreak is not cut off before its final size.
    Returns a timeline dict with per-day counts, playback snapshots and the
    per-person table used by the map and the transmission tree.
    """
    checked = validate_inputs(
        params["r0"], params["infectious_days"], params["vaccination_pct"],
        params["isolation_pct"], params["isolation_delay_days"],
        params["beds"], params["town_type"],
    )
    seed = int(params.get("seed", 1))
    rng = np.random.default_rng(seed)
    town = build_town(n, checked["town_type"], seed)
    pos = town["positions"]

    r0 = checked["r0"]
    dur = checked["infectious_days"]
    beta = r0 / dur                     # base rate per infectious person
    # A case contributes contacts on each step after its infection until it recovers.
    # The number of such steps is geometric with mean dur / DT, so the recovery
    # probability per step is DT / (dur + DT); this makes R0 exact in the mean.
    p_recover = DT / (dur + DT)
    p_isolate_delay = int(round(checked["isolation_delay_days"] / DT))

    state = np.full(n, S, dtype=np.int8)
    n_vacc = int(round(n * checked["vaccination_pct"] / 100.0))
    perm = rng.permutation(n)
    vacc_idx = perm[:n_vacc]
    state[vacc_idx] = V
    # Seeds: unvaccinated susceptibles, never vaccinated.
    candidates = perm[n_vacc:]
    seeds = candidates[:min(SEEDS_INITIAL, len(candidates))]
    state[seeds] = I

    infector = np.full(n, -1, dtype=np.int64)
    infection_day = np.full(n, np.nan)
    infection_day[seeds] = 0.0
    severe = np.zeros(n, dtype=bool)
    isolated = np.zeros(n, dtype=bool)
    infected_step = np.full(n, -1, dtype=np.int64)
    infected_step[seeds] = 0
    isolate_flag = rng.uniform(size=n) < checked["isolation_pct"] / 100.0

    beds = checked["beds"]
    steps_min = int(round(days / DT))
    steps_max = int(round(MAX_DAYS / DT))
    counts = {k: np.zeros(steps_max + 1, dtype=int) for k in ("S", "I", "R", "V", "D", "severe", "beds_used")}
    snap_every = max(1, steps_min // SNAPSHOTS)
    snapshots = []
    snap_steps = []

    def record(step):
        counts["S"][step] = np.sum(state == S)
        counts["I"][step] = np.sum(state == I)
        counts["R"][step] = np.sum(state == R)
        counts["V"][step] = np.sum(state == V)
        counts["D"][step] = np.sum(state == D)
        sev = int(np.sum(severe & (state == I)))
        counts["severe"][step] = sev
        counts["beds_used"][step] = min(sev, beds)

    record(0)
    snapshots.append(state.copy())
    snap_steps.append(0)

    last = steps_max
    for step in range(1, steps_max + 1):
        infectious = state == I
        # Isolation starts after a delay from infection.
        iso_now = infectious & isolate_flag & (step - infected_step >= p_isolate_delay) & (infected_step >= 0)
        isolated |= iso_now
        inf_idx = np.nonzero(infectious)[0]
        if inf_idx.size > 0:
            rate = np.where(isolated[inf_idx], ISOLATED_FACTOR, 1.0) * beta
            sus = np.nonzero(state == S)[0]
            if sus.size > 0:
                # Well-mixed force of infection on each susceptible: beta * I / N, over the whole
                # town N (not only the unvaccinated), so vaccinated people dilute contacts as the
                # final-size relation z = s0 (1 - exp(-R0 z)) with s0 = 1 - coverage assumes.
                p_inf = 1.0 - np.exp(-rate.sum() * DT / n)
                p_inf = min(max(p_inf, 0.0), 1.0)
                hit = sus[rng.uniform(size=sus.size) < p_inf]
                if hit.size > 0:
                    # Infector drawn among infectious people by their rate.
                    probs = rate / rate.sum()
                    chosen = inf_idx[rng.choice(inf_idx.size, size=hit.size, p=probs)]
                    state[hit] = I
                    infector[hit] = chosen
                    infection_day[hit] = step * DT
                    infected_step[hit] = step
                    severe[hit] = rng.uniform(size=hit.size) < P_SEVERE
                    isolate_flag[hit] = rng.uniform(size=hit.size) < checked["isolation_pct"] / 100.0
        # Recovery or death at the end of the infectious period.
        infectious = state == I
        inf_idx = np.nonzero(infectious)[0]
        if inf_idx.size > 0:
            end = rng.uniform(size=inf_idx.size) < p_recover
            ending = inf_idx[end]
            if ending.size > 0:
                has_bed = np.zeros(ending.size, dtype=bool)
                sev_end = severe[ending]
                order = np.nonzero(sev_end)[0]
                has_bed[order[:beds]] = True
                p_die = np.where(sev_end, np.where(has_bed, P_DEATH_BED, P_DEATH_NO_BED), 0.0)
                dies = rng.uniform(size=ending.size) < p_die
                state[ending] = np.where(dies, D, R)
        record(step)
        if step % snap_every == 0:
            snapshots.append(state.copy())
            snap_steps.append(step)
        if step >= steps_min and not np.any(state == I):
            last = step
            break

    if snap_steps[-1] != last:
        snapshots.append(state.copy())
        snap_steps.append(last)
    counts = {k: v[:last + 1] for k, v in counts.items()}
    times = np.arange(last + 1) * DT
    person = {
        "person_id": np.arange(n),
        "x": pos[:, 0],
        "y": pos[:, 1],
        "state": np.array([STATE_NAMES[s] for s in state]),
        "infector_id": np.where(infector >= 0, infector, -1),
        "infection_day": infection_day,
        "severe": severe,
    }
    seed_mask = np.zeros(n, dtype=bool)
    seed_mask[seeds] = True
    person["is_seed"] = seed_mask
    return {
        "params": checked,
        "seed": seed,
        "n": n,
        "times": times,
        "counts": counts,
        "snapshots": snapshots,
        "snap_steps": snap_steps,
        "person": person,
        # Susceptible people at the start, not counting the seeded cases:
        # initial_susceptible - S_end = all infections, seeds included.
        "initial_susceptible": int(n - n_vacc - len(seeds)),
        "n_seeds": len(seeds),
    }
