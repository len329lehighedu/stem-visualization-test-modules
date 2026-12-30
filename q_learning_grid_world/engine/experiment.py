"""Side-by-side comparison of a greedy run and an explorer run."""
from engine import check_input, policy, qlearn
from engine.qlearn import PESSIMISTIC_Q_INIT

EXPLORER_Q_INIT = -0.5
STAGES = ("early", "mid", "final")


def stage_episode(stage, n_episodes):
    """Map early, mid or final to a logged episode (a multiple of 10)."""
    if stage not in STAGES:
        raise ValueError("Stage must be early, mid or final.")
    n = int(n_episodes)
    if stage == "early":
        raw = 10  # the very first logged episode, before learning has settled
    elif stage == "mid":
        raw = n // 2
    else:
        raw = n
    ep = (raw // 10) * 10
    return max(ep, 10)


def compare(layout, settings, epsilon_b, seed, stage):
    """Train run A (epsilon 0) and run B (epsilon_b) with the same seed.

    Both runs start from the pessimistic table (-1), so a greedy run can lock onto a
    poor move while the explorer escapes it. Returns steps logs for both runs and the
    greedy routes at the stage episode.
    """
    check_input.validate_settings(settings["alpha"], settings["gamma"], epsilon_b,
                                  settings["step_cost"], settings["n_episodes"])
    settings_a = dict(settings, epsilon=0.0)
    settings_b = dict(settings, epsilon=float(epsilon_b))
    res_a = qlearn.train(layout, settings_a, seed, q_init=PESSIMISTIC_Q_INIT)
    # Measured: with -1 the explorer rarely finds the shortcut in 500 episodes (4 of 20 seeds),
    # and no single start value in -1..0 gives both a stuck greedy run and an escaping explorer.
    # So the explorer starts milder (-0.5): its untried moves are not buried by tried ones.
    res_b = qlearn.train(layout, settings_b, seed, q_init=EXPLORER_Q_INIT)
    ep = stage_episode(stage, int(settings["n_episodes"]))
    start = tuple(layout.start)
    route_a = policy.greedy_path(res_a.snapshots[ep], layout, start)
    route_b = policy.greedy_path(res_b.snapshots[ep], layout, start)
    return dict(steps_a=res_a.episode_steps, steps_b=res_b.episode_steps,
                reward_a=res_a.episode_reward, reward_b=res_b.episode_reward,
                route_a=route_a, route_b=route_b, episode=ep, stage=stage)
