from __future__ import annotations

import numpy as np

HIDDEN = -1

_NB_CACHE: dict = {}


def neighbours(h: int, w: int):
    key = (h, w)
    if key not in _NB_CACHE:
        tab = []
        for r in range(h):
            for c in range(w):
                lst = [(r + dr) * w + (c + dc)
                       for dr in (-1, 0, 1) for dc in (-1, 0, 1)
                       if (dr or dc) and 0 <= r + dr < h and 0 <= c + dc < w]
                tab.append(np.array(lst, dtype=np.int64))
        _NB_CACHE[key] = tab
    return _NB_CACHE[key]


class MinesweeperEnv:
    def __init__(self, height: int = 4, width: int = 4, n_mines: int = 3,
                 max_steps: int | None = None,
                 reward_win: float = 1.0, reward_lose: float = -1.0,
                 reward_safe: float = 0.0, reward_invalid: float = -0.1):
        n = height * width
        # the opening needs a mine-free 3x3 (2x2 in a corner)
        if not 1 <= n_mines <= n - 4:
            raise ValueError(f"n_mines={n_mines} does not fit a {height}x{width} board with a safe opening")
        self.h, self.w, self.n, self.n_mines = height, width, n, n_mines
        self.max_steps = max_steps if max_steps is not None else 2 * n
        self.reward_win, self.reward_lose = reward_win, reward_lose
        self.reward_safe, self.reward_invalid = reward_safe, reward_invalid
        self.nb = neighbours(height, width)
        self.rng = np.random.default_rng()
        self.mine = None

    # ------------------------------------------------------------------ setup
    def reset(self, seed: int | None = None):
        if seed is not None:
            self.rng = np.random.default_rng(seed)
        # a layout whose opening already clears the board is redrawn, so
        # reset() never returns a finished game
        for _ in range(1000):
            out = self._draw()
            if not self.done:
                return out
        raise ValueError("every draw is cleared by its opening; use more mines")

    def _draw(self):
        n = self.n
        # pick a start cell and keep its 3x3 free of mines. Retry if the board
        # is too crowded for this start (only possible on tiny boards).
        for _ in range(1000):
            start = int(self.rng.integers(n))
            banned = set(self.nb[start].tolist()) | {start}
            allowed = np.array([i for i in range(n) if i not in banned])
            if len(allowed) >= self.n_mines:
                break
        else:
            raise ValueError("no start cell leaves room for the mines")
        mines = self.rng.choice(allowed, size=self.n_mines, replace=False)
        return self._setup(mines, start)

    def reset_to(self, mines, start: int):
        mines = np.asarray(mines, dtype=np.int64)
        if len(set(mines.tolist())) != len(mines) or len(mines) != self.n_mines:
            raise ValueError(f"need {self.n_mines} distinct mine cells")
        if mines.min() < 0 or mines.max() >= self.n:
            raise ValueError("mine index out of range")
        if start in set(mines.tolist()) | set(int(x) for m in mines for x in self.nb[m]):
            raise ValueError("start must have no mine on or next to it")
        return self._setup(mines, int(start))

    def _setup(self, mines, start):
        n = self.n
        self.mine = np.zeros(n, dtype=bool)
        self.mine[mines] = True
        if self.mine[start]:
            raise ValueError("start cell holds a mine")
        self.num = np.array([self.mine[self.nb[i]].sum() for i in range(n)], dtype=np.int8)
        self.revealed = np.zeros(n, dtype=bool)
        self.safe_total = n - int(self.mine.sum())
        self.safe_revealed = 0
        self.steps = 0
        self.done = False
        self.won = False
        self.start = start
        self._flood(start)
        self.opening = self.safe_revealed
        if self.safe_revealed == self.safe_total:      # degenerate: opening cleared the board
            self.done = self.won = True
        return self.observation(), self._info()

    # ---------------------------------------------------------------- dynamics
    def _flood(self, i):
        opened, stack = 0, [i]
        while stack:
            c = stack.pop()
            if self.revealed[c] or self.mine[c]:
                continue
            self.revealed[c] = True
            self.safe_revealed += 1
            opened += 1
            if self.num[c] == 0:
                stack.extend(int(x) for x in self.nb[c] if not self.revealed[x])
        return opened

    def step(self, action: int):
        if self.done:
            raise RuntimeError("step() called on a finished game; call reset()")
        a = int(action)
        if not 0 <= a < self.n:
            raise ValueError(f"action {a} out of range for {self.n} cells")
        self.steps += 1
        reward = 0.0
        info_extra = {}
        if self.revealed[a]:
            reward = self.reward_invalid
            info_extra["invalid"] = True
        elif self.mine[a]:
            self.revealed[a] = True
            self.done = True
            self.won = False
            reward = self.reward_lose
        else:
            opened = self._flood(a)
            reward = self.reward_safe * opened
            if self.safe_revealed == self.safe_total:
                self.done = self.won = True
                reward += self.reward_win
        truncated = (not self.done) and self.steps >= self.max_steps
        if truncated:
            self.done = True
        info = self._info()
        info.update(info_extra)
        return self.observation(), reward, self.done and not truncated, truncated, info

    # -------------------------------------------------------------- read-outs
    def observation(self) -> np.ndarray:
        obs = np.where(self.revealed & ~self.mine, self.num, HIDDEN).astype(np.int8)
        return obs.reshape(self.h, self.w)

    def valid_actions(self) -> np.ndarray:
        return ~self.revealed

    def _info(self):
        return {"won": self.won, "safe_revealed": self.safe_revealed,
                "safe_total": self.safe_total, "opening": self.opening,
                "steps": self.steps}

    def render(self) -> str:
        obs = self.observation()
        rows = []
        for r in range(self.h):
            rows.append(" ".join("." if v == HIDDEN else ("_" if v == 0 else str(v)) for v in obs[r]))
        return "\n".join(rows)
