from __future__ import annotations

import math
import time
from dataclasses import dataclass

import numpy as np

from .env import MinesweeperEnv

# The published conditions (height, width, mines). Training uses 4x4 to 6x6 boards (see protocol.py);
# the 10x10 conditions are the graded headline.
CONDITIONS = {
    "4x4-easy": (4, 4, 2), "4x4-med": (4, 4, 3), "4x4-hard": (4, 4, 4),
    "6x6-easy": (6, 6, 4), "6x6-med": (6, 6, 7), "6x6-hard": (6, 6, 10),
    "10x10-easy": (10, 10, 12), "10x10-med": (10, 10, 20), "10x10-hard": (10, 10, 28),
}


def wilson(k: int, n: int, z: float = 1.96):
    if n == 0:
        return (float("nan"), float("nan"))
    p = k / n
    d = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / d
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (max(0.0, centre - half), min(1.0, centre + half))


@dataclass
class Result:
    condition: str
    games: int
    wins: int
    win_rate: float
    win_ci: tuple
    progress: float
    illegal_rate: float
    sec_per_move: float

    def row(self):
        lo, hi = self.win_ci
        return (f"{self.condition:<11} games={self.games:<5} win={self.win_rate:6.1%} "
                f"[{lo:5.1%},{hi:5.1%}]  progress={self.progress:6.1%}  "
                f"illegal={self.illegal_rate:5.1%}  {1000 * self.sec_per_move:6.2f} ms/move")


def board_seeds(condition: str, n_games: int, base_seed: int):
    ss = np.random.SeedSequence([base_seed, sum(ord(c) * 31 ** k for k, c in enumerate(condition)) % (2 ** 31)])
    return [int(s.generate_state(1)[0]) for s in ss.spawn(n_games)]


def evaluate(policy, condition: str, n_games: int = 200, base_seed: int = 0,
             make_policy=None) -> Result:
    h, w, m = CONDITIONS[condition]
    env = MinesweeperEnv(h, w, m, max_steps=h * w)
    if make_policy is not None:
        policy = make_policy(h, w, m)
    wins = illegal = 0
    prog = []
    moves, t_moves = 0, 0.0
    for seed in board_seeds(condition, n_games, base_seed):
        obs, info = env.reset(seed=seed)
        avail = info["safe_total"] - info["opening"]
        while not env.done:
            t0 = time.perf_counter()
            a = int(policy(obs, m))
            t_moves += time.perf_counter() - t0
            moves += 1
            if not (0 <= a < env.n) or env.revealed[a]:
                illegal += 1
                break
            obs, _, _, _, info = env.step(a)
        wins += env.won
        prog.append(1.0 if avail == 0 else (env.safe_revealed - info["opening"]) / avail)
    return Result(condition, n_games, wins, wins / n_games, wilson(wins, n_games),
                  float(np.mean(prog)), illegal / n_games, t_moves / max(moves, 1))


# ------------------------------------------------------------- reference policies
def random_policy(seed: int = 0):
    rng = np.random.default_rng(seed)

    def act(obs, n_mines):
        hidden = np.flatnonzero(obs.reshape(-1) < 0)
        return int(rng.choice(hidden))
    return act


def local_rules_policy(seed: int = 0):
    from .env import neighbours
    rng = np.random.default_rng(seed)

    def act(obs, n_mines):
        h, w = obs.shape
        f = obs.reshape(-1)
        nb = neighbours(h, w)
        hidden = f < 0
        known_mine = np.zeros(h * w, bool)
        changed = True
        while changed:                       # propagate "all hidden neighbours are mines"
            changed = False
            for i in np.flatnonzero(~hidden):
                hn = [x for x in nb[i] if hidden[x]]
                if hn and len(hn) == f[i] and not all(known_mine[x] for x in hn):
                    known_mine[hn] = True
                    changed = True
        # naive local risk: a hidden cell's risk is the highest "mines left / hidden
        # cells" over the numbers touching it, or 0 if any of those numbers proves it safe
        base = max(n_mines - known_mine.sum(), 0) / max(hidden.sum() - known_mine.sum(), 1)
        risk = np.where(hidden, -1.0, np.nan)
        safe = np.zeros(h * w, bool)
        for i in np.flatnonzero(~hidden):
            hn = [x for x in nb[i] if hidden[x] and not known_mine[x]]
            if not hn:
                continue
            r = (f[i] - known_mine[nb[i]].sum()) / len(hn)
            for x in hn:
                risk[x] = max(risk[x], r)
                safe[x] |= r == 0
        risk[hidden & (risk < 0)] = base      # cells touching no number
        risk[safe] = 0.0
        risk[known_mine] = 1.0
        cand = np.flatnonzero(hidden)
        rv = risk[cand]
        best = cand[np.abs(rv - rv.min()) < 1e-12]
        return int(rng.choice(best))
    return act
