"""A learning protocol, and the loop that runs Q-learning with it.

A protocol is a small JSON file (see protocol_example.json):

    games          number of training games, at most 100,000
    epsilon        exploration rate at the first game, between 0 and 1
    epsilon_end    exploration rate at the last game (optional; changes linearly; default: epsilon)
    alpha          learning rate: a number in (0, 1], or "1/n" for the sample average
    initial_value  the Q-value of a situation before its first update, between -2 and 2
    boards         training boards; each game draws one entry at random, then a mine
                   count uniformly from its range: [{"size": 4, "mines": [1, 8]}, ...]
    switch_at      optional: from this game on, training uses boards_after instead of boards
    boards_after   optional (with switch_at): the training boards after the switch

The grader runs your protocol with this loop and a correct choose_action and update,
on boards drawn from secret seeds, and scores the resulting tables on 10x10 boards.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from .env import MinesweeperEnv
from .situation import situations
from .training import MINE_RANGE

MAX_GAMES = 100_000
REWARD_WIN, REWARD_MINE, REWARD_SAFE = 1.0, -1.0, 1.0   # the assignment uses "win": +1 win, -1 mine, 0 otherwise
KEYS = {"games", "epsilon", "epsilon_end", "alpha", "initial_value", "boards", "switch_at", "boards_after"}


def check_protocol(p: dict) -> list[str]:
    """Return a list of problems with a protocol (empty if it is valid)."""
    probs = [f"unknown field '{k}'" for k in p if k not in KEYS]
    for k in ("games", "epsilon", "alpha", "initial_value", "boards"):
        if k not in p:
            probs.append(f"missing field '{k}'")
    if probs:
        return probs
    g = p["games"]
    if not isinstance(g, int) or isinstance(g, bool) or not 1 <= g <= MAX_GAMES:
        probs.append(f"games must be a whole number from 1 to {MAX_GAMES:,}")
    for k in ("epsilon", "epsilon_end"):
        if k in p and not (isinstance(p[k], (int, float)) and not isinstance(p[k], bool) and 0 <= p[k] <= 1):
            probs.append(f"{k} must be a number from 0 to 1")
    a = p["alpha"]
    if not (a == "1/n" or (isinstance(a, (int, float)) and not isinstance(a, bool) and 0 < a <= 1)):
        probs.append('alpha must be "1/n" or a number in (0, 1]')
    v = p["initial_value"]
    if not (isinstance(v, (int, float)) and not isinstance(v, bool) and -2 <= v <= 2):
        probs.append("initial_value must be a number from -2 to 2")
    if ("switch_at" in p) != ("boards_after" in p):
        probs.append("switch_at and boards_after go together")
        return probs
    if "switch_at" in p:
        k = p["switch_at"]
        if not isinstance(k, int) or isinstance(k, bool) or not (isinstance(g, int) and 1 <= k < g):
            probs.append("switch_at must be a whole number from 1 to games - 1")
    for name in ("boards", "boards_after"):
        if name in p:
            probs += _check_boards(p[name], name)
    return probs


def _check_boards(b, name):
    probs = []
    if not isinstance(b, list) or not b:
        return [f"{name} must be a non-empty list"]
    for e in b:
        try:
            s, (lo, hi) = e["size"], e["mines"]
            whole = all(type(x) is int for x in (s, lo, hi))      # 4, not 4.0 or true
            rlo, rhi = MINE_RANGE[(s, s)]
            ok = whole and set(e) == {"size", "mines"} and rlo <= lo <= hi <= rhi
        except (KeyError, TypeError, ValueError):
            ok = False
        if not ok:
            probs.append(f"bad entry in {name}, {e}: sizes are 4, 5 or 6, with mines within "
                         + ", ".join(f"{k[0]}x{k[1]}: {r[0]}-{r[1]}" for k, r in MINE_RANGE.items()))
    return probs


def load_protocol(path) -> dict:
    p = json.loads(Path(path).read_text(encoding="utf-8"))
    probs = check_protocol(p) if isinstance(p, dict) else ["the file must hold one JSON object"]
    if probs:
        raise ValueError(f"{path}: " + "; ".join(probs))
    return p


def run(protocol: dict, seed: int, choose_action, update, show_every: int = 0, reward_scheme: str = "win",
        Q: dict | None = None, N: dict | None = None):
    """Train one Q-table with this protocol. Returns (Q, N, history).

    Q maps a situation's name to its Q-value, N to its number of updates;
    history has one row per game: (size, mines, won, progress).
    """
    rng = np.random.default_rng(seed)
    games, alpha, q0 = protocol["games"], protocol["alpha"], float(protocol["initial_value"])
    e0 = float(protocol["epsilon"])
    e1 = float(protocol.get("epsilon_end", e0))
    switch = protocol.get("switch_at", games)
    Q = {} if Q is None else Q      # passing a table in continues training it
    N = {} if N is None else N
    history = []
    for g in range(games):
        eps = e0 + (e1 - e0) * g / max(games - 1, 1)
        boards = protocol["boards"] if g < switch else protocol["boards_after"]
        b = boards[int(rng.integers(len(boards)))]
        m = int(rng.integers(b["mines"][0], b["mines"][1] + 1))
        env = MinesweeperEnv(b["size"], b["size"], m)
        env.rng = np.random.default_rng(int(rng.integers(2**63)))
        obs, info = env.reset()
        cells, names = situations(obs)
        while not env.done:
            q = np.array([Q.get(s, q0) for s in names])
            j = int(choose_action(q, eps, rng))
            s, cell = names[j], int(cells[j])
            before = env.safe_revealed
            obs, _, _, _, info = env.step(cell)
            if env.mine[cell]:
                reward = REWARD_MINE
            elif reward_scheme == "cells":
                reward = REWARD_SAFE * (env.safe_revealed - before)
            elif reward_scheme == "win":
                reward = REWARD_WIN if env.won else 0.0
            else:
                reward = REWARD_SAFE
            next_best = None
            if not env.done:
                cells, names = situations(obs)
                next_best = max(Q.get(x, q0) for x in names)
            N[s] = N.get(s, 0) + 1
            Q[s] = float(update(Q.get(s, q0), reward, next_best, N[s], alpha))
        avail = info["safe_total"] - info["opening"]
        prog = 1.0 if avail == 0 else (info["safe_revealed"] - info["opening"]) / avail
        history.append((b["size"], m, bool(info["won"]), prog))
        if show_every and (g + 1) % show_every == 0:
            recent = history[-show_every:]
            print(f"  game {g + 1:>7,}  win rate {np.mean([h[2] for h in recent]):.2f}  "
                  f"progress {np.mean([h[3] for h in recent]):.2f}  (last {show_every:,} games)")
    return Q, N, history


def greedy_policy(Q: dict, initial_value: float, seed: int = 0):
    """The trained agent: reveal the cell whose situation has the highest Q-value (ties at random).
    A situation the table has never updated keeps the initial value."""
    rng = np.random.default_rng(seed)

    def act(obs, n_mines):
        cells, names = situations(obs)
        q = np.array([Q.get(s, initial_value) for s in names])
        best = np.flatnonzero(q == q.max())
        return int(cells[int(rng.choice(best))])
    return act


def coverage(Q: dict, N: dict, initial_value: float, condition: str = "10x10-med", n_games: int = 100,
             base_seed: int = 2026):
    """Play the greedy agent and count how often its table knows the situations it meets.

    Returns a dict: for every decision, the share of hidden cells (candidates) and the share of
    chosen cells whose situation the table has updated 0 times, 1-9 times, or 10 or more times."""
    from .evaluate import CONDITIONS, board_seeds
    h, w, m = CONDITIONS[condition]
    env = MinesweeperEnv(h, w, m, max_steps=h * w)
    rng = np.random.default_rng(0)
    bins = {"never": 0, "1-9": 0, "10+": 0}
    cand, chosen = dict(bins), dict(bins)
    unseen_names = {}

    def b(s):
        n = N.get(s, 0)
        return "never" if n == 0 else ("1-9" if n < 10 else "10+")
    for seed in board_seeds(condition, n_games, base_seed):
        obs, _ = env.reset(seed=seed)
        while not env.done:
            cells, names = situations(obs)
            for s in names:
                cand[b(s)] += 1
                if N.get(s, 0) == 0:
                    unseen_names[s] = unseen_names.get(s, 0) + 1
            q = np.array([Q.get(s, initial_value) for s in names])
            j = int(rng.choice(np.flatnonzero(q == q.max())))
            chosen[b(names[j])] += 1
            obs, *_ = env.step(int(cells[j]))
    tc, tch = sum(cand.values()), sum(chosen.values())
    return {"candidates": {k: v / tc for k, v in cand.items()},
            "chosen": {k: v / tch for k, v in chosen.items()},
            "most_common_never_updated": sorted(unseen_names, key=lambda s: -unseen_names[s])[:10]}
