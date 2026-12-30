"""Tabular Q-learning with epsilon-greedy exploration.

Update: Q(s,a) <- Q(s,a) + alpha*(r + gamma*max Q(s',a') - Q(s,a)). For a terminal
s' (goal or trap) the target is r alone. Moves into a wall or off the grid keep the
agent in place and still pay the step cost.

Q starts at Q_INIT = 0 for ordinary training, so the greedy path reaches the shortest route
(AC1). The Compare tab passes PESSIMISTIC_Q_INIT = -1 instead: an untried move then looks
worse than a tried one that settled near -0.8 (bumping a wall), which is the AC8 lesson
that a greedy agent can get stuck.
"""
from dataclasses import dataclass, field

import numpy as np

from engine import check_input, grid

GOAL_REWARD = 1.0
TRAP_REWARD = -1.0
MAX_STEPS = 100
Q_INIT = 0.0
PESSIMISTIC_Q_INIT = -1.0
SNAPSHOT_EVERY = 10


@dataclass
class TrainResult:
    """Output of one training run."""

    Q: np.ndarray  # final table (H, W, 4)
    episode_reward: np.ndarray
    episode_steps: np.ndarray
    snapshots: dict = field(default_factory=dict)
    settings: dict = field(default_factory=dict)
    seed: int = 0


def initial_q(layout, q_init=Q_INIT):
    """Return Q of shape (H, W, 4): q_init on non-wall cells, 0 on walls."""
    arr = layout.array()
    q = np.full((layout.height, layout.width, 4), float(q_init), dtype=float)
    q[arr == grid.WALL] = 0.0
    return q


def _step(arr, state, action):
    """Return the next cell and the terminal flag for a deterministic move."""
    h, w = arr.shape
    r, c = state
    dr, dc = grid.MOVES[action]
    nr, nc = r + dr, c + dc
    if not (0 <= nr < h and 0 <= nc < w) or arr[nr, nc] == grid.WALL:
        return state, False
    return (nr, nc), arr[nr, nc] in (grid.GOAL, grid.TRAP)


def _reward(arr, cell, step_cost):
    """Reward for arriving at cell (step cost always applies)."""
    code = arr[cell]
    if code == grid.GOAL:
        return GOAL_REWARD - step_cost
    if code == grid.TRAP:
        return TRAP_REWARD - step_cost
    return -step_cost


def _td_update(q, state, action, reward, next_state, terminal, alpha, gamma):
    """Apply one Q-update in place; return (old, max_next, target, error, new)."""
    old = q[state[0], state[1], action]
    max_next = 0.0 if terminal else float(np.max(q[next_state[0], next_state[1]]))
    target = reward if terminal else reward + gamma * max_next
    error = target - old
    new = old + alpha * error
    q[state[0], state[1], action] = new
    return old, max_next, target, error, new


def _choose(q, state, epsilon, rng):
    """Epsilon-greedy action. Ties are broken at random by the seeded generator, so a
    purely greedy run (epsilon 0) still differs from seed to seed when values tie."""
    if rng.random() < epsilon:
        return int(rng.integers(4))
    values = q[state[0], state[1]]
    best = np.flatnonzero(values == values.max())
    return int(rng.choice(best))


def train(layout, settings, seed=0, q_init=Q_INIT):
    """Train tabular Q-learning and return a TrainResult.

    settings: dict with alpha, gamma, epsilon, step_cost, n_episodes. A single
    seeded Generator drives all randomness, so the same seed reproduces the table.
    q_init is the start value of every free-cell entry (see the module docstring).
    """
    alpha = float(settings["alpha"])
    gamma = float(settings["gamma"])
    epsilon = float(settings["epsilon"])
    step_cost = float(settings["step_cost"])
    n_episodes = int(settings["n_episodes"])
    check_input.validate_settings(alpha, gamma, epsilon, step_cost, n_episodes)

    arr = layout.array()
    q = initial_q(layout, q_init)
    rng = np.random.default_rng(seed)
    rewards = np.zeros(n_episodes)
    steps = np.zeros(n_episodes, dtype=int)
    snapshots = {}
    start = tuple(layout.start)

    for ep in range(1, n_episodes + 1):
        state = start
        total = 0.0
        count = 0
        for _ in range(MAX_STEPS):
            action = _choose(q, state, epsilon, rng)
            nxt, terminal = _step(arr, state, action)
            reward = _reward(arr, nxt, step_cost)
            _td_update(q, state, action, reward, nxt, terminal, alpha, gamma)
            total += reward
            count += 1
            state = nxt
            if terminal:
                break
        rewards[ep - 1] = total
        steps[ep - 1] = count
        if ep % SNAPSHOT_EVERY == 0 or ep == n_episodes:
            snapshots[ep] = q.copy()

    return TrainResult(
        Q=q,
        episode_reward=rewards,
        episode_steps=steps,
        snapshots=snapshots,
        settings=dict(alpha=alpha, gamma=gamma, epsilon=epsilon,
                      step_cost=step_cost, n_episodes=n_episodes),
        seed=seed,
    )


def single_step(q, layout, state, action, settings):
    """Apply one Q-update for (state, action) on a copy of q and describe it.

    Returns a dict with s, a, r, s_next, q_old, max_next, target, error, q_new and
    the updated table copy under key 'q'. The input q is not modified.
    """
    alpha = float(settings["alpha"])
    gamma = float(settings["gamma"])
    step_cost = float(settings["step_cost"])
    check_input.validate_settings(alpha, gamma, float(settings["epsilon"]),
                                  step_cost, int(settings.get("n_episodes", 500)))
    arr = layout.array()
    state = (int(state[0]), int(state[1]))
    nxt, terminal = _step(arr, state, action)
    reward = _reward(arr, nxt, step_cost)
    work = np.array(q, dtype=float, copy=True)
    old, max_next, target, error, new = _td_update(
        work, state, action, reward, nxt, terminal, alpha, gamma)
    return dict(s=state, a=int(action), r=reward, s_next=nxt, q_old=old,
                max_next=max_next, target=target, error=error, q_new=new,
                terminal=terminal, q=work)


class Engine:
    """Entry object passed to the tabs; holds no mutable state."""

    def preset(self, name):
        return grid.preset(name)

    def train(self, layout, settings, seed=0):
        return train(layout, settings, seed)

    def initial_q(self, layout):
        return initial_q(layout)

    def single_step(self, q, layout, state, action, settings):
        return single_step(q, layout, state, action, settings)
