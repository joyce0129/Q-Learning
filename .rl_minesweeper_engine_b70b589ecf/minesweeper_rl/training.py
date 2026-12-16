from __future__ import annotations

import csv
from pathlib import Path

import numpy as np


DUEL_BUDGET = 2_000_000              # Mine Duel runs: every move counts, both sides
TRAIN_SIZES = ((4, 4), (5, 5), (6, 6))
MINE_RANGE = {(4, 4): (1, 8), (5, 5): (3, 8), (6, 6): (4, 11)}   # inclusive
_DUEL_HEADER = ["decisions", "games", "h", "w", "mines", "result", "score0", "score1"]


class BudgetExhausted(RuntimeError):
    pass


def _board_seed() -> int:
    import secrets
    return secrets.randbits(63)


class _Run:
    def __init__(self, path: Path, budget: int, resume: bool, game: str = "duel"):
        self.path, self.budget, self.game = path, budget, game
        header = _DUEL_HEADER
        self.decisions = self.games = 0
        if path.exists() and path.stat().st_size > 0:
            if not resume:
                raise FileExistsError(
                    f"{path} already holds the log of an earlier run. For a NEW run (new weights), "
                    "use a new output folder or delete the old log first. Pass resume=True only to "
                    "continue that same run from its saved weights.")
            text = path.read_text()
            rows = text.splitlines()
            if rows[0].split(",") != header:
                raise ValueError(f"{path} is not a train_log_duel.csv")
            # a crash can leave a half-written last row: drop it so the log stays valid
            if not text.endswith("\n") or (len(rows) > 1 and len(rows[-1].split(",")) != len(header)):
                rows = rows[:-1] if len(rows) > 1 else rows
                path.write_text("\n".join(rows) + "\n")
            if len(rows) > 1:
                last = rows[-1].split(",")
                self.decisions, self.games = int(last[0]), int(last[1])
            self.fh = open(path, "a", newline="")
            self.w = csv.writer(self.fh)
        else:
            path.parent.mkdir(parents=True, exist_ok=True)
            self.fh = open(path, "w", newline="")
            self.w = csv.writer(self.fh)
            self.w.writerow(header)
            self.fh.flush()



_RUN: _Run | None = None


def start_run(log_path: str = "train_log_duel.csv", resume: bool = False,
              budget: int | None = None, game: str = "duel") -> None:
    global _RUN
    if game != "duel":
        raise ValueError("only Mine Duel runs use start_run (game='duel')")
    cap = DUEL_BUDGET
    budget = cap if budget is None else budget
    if budget > cap:
        raise ValueError(f"budget cannot exceed {cap:,}")
    if _RUN is not None:
        _RUN.fh.close()
    _RUN = _Run(Path(log_path), budget, resume, game)


def decisions_used() -> int:
    return _RUN.decisions if _RUN else 0


class DuelTrainingEnv:

    def __init__(self, seed=None, size=None, sizes=None, mines=None, opponent=None):
        from .duel import DuelGame
        if _RUN is None or _RUN.game != "duel":
            raise RuntimeError("call start_run(path, game='duel') before making a DuelTrainingEnv")
        self._run = _RUN
        if size is not None:
            sizes = [size]
        self._sizes = [tuple(s) for s in (sizes or TRAIN_SIZES)]
        for s in self._sizes:
            if s not in MINE_RANGE:
                raise ValueError(f"training boards must be one of {TRAIN_SIZES}")
            if mines is not None and not max(2, MINE_RANGE[s][0]) <= mines <= MINE_RANGE[s][1]:
                raise ValueError(f"mines={mines} is outside {s}'s duel range "
                                 f"{(max(2, MINE_RANGE[s][0]), MINE_RANGE[s][1])}")
        self._fixed, self._opp = mines, opponent
        self._rng = np.random.default_rng(seed)
        self._Duel = DuelGame
        self.__g = None

    def reset(self, seed=None):
        if seed is not None:
            self._rng = np.random.default_rng(seed)
        size = self._sizes[int(self._rng.integers(len(self._sizes)))]
        lo, hi = MINE_RANGE[size]
        m = self._fixed or int(self._rng.integers(max(lo, 2), hi + 1))
        self.__g = self._Duel(*size, m)
        self.__g.reset(seed=_board_seed())
        return self.__g.observation(), self._info()

    def _info(self):
        g = self.__g
        return {"to_move": g.to_move, "legal": g.legal_mask(), "scores": tuple(g.scores),
                "result": g.result(), "size": (g.h, g.w), "n_mines": g.n_mines}

    def _lead(self):
        return self.__g.scores[0] - self.__g.scores[1]

    def step(self, action):
        run, g = self._run, self.__g
        if run is not _RUN:
            raise RuntimeError("this DuelTrainingEnv belongs to an earlier run; make a new one after start_run()")
        if g is None or g.done:
            raise RuntimeError("call reset() first")
        rng = MINE_RANGE.get((g.h, g.w))
        if rng is None or not max(2, rng[0]) <= g.n_mines <= rng[1]:
            raise RuntimeError("DuelTrainingEnv only plays the training boards")
        if run.decisions >= run.budget:
            raise BudgetExhausted(f"used all {run.budget:,} training decisions")
        run.decisions += 1
        from .duel import margin_for
        if self._opp is None:
            mover = g.to_move
            gain, _ = g.step(action)
            out = gain
            if g.forfeit is not None:            # the mover played an illegal action
                out = margin_for(g, mover)
        else:
            if g.to_move != 0:
                raise RuntimeError("not your turn")
            before = self._lead()
            g.step(action)
            while not g.done and g.to_move == 1:
                if run.decisions >= run.budget:
                    raise BudgetExhausted(f"used all {run.budget:,} training decisions")
                run.decisions += 1                 # opponent moves count too (see the handout)
                try:
                    oa = int(self._opp(g.observation(), g.legal_mask()))
                except Exception as e:  # noqa: BLE001  (a broken opponent is the trainer's bug: say so)
                    raise RuntimeError("the opponent failed to move: opponent= must be a bot, e.g. "
                                       f"opponent=rules_bot(0) with the brackets ({type(e).__name__}: {e})") from None
                g.step(oa)
            out = self._lead() - before
            if g.forfeit is not None:            # reward the forfeit like the tournament does
                out = margin_for(g, 0) - before
        if g.done:
            run.games += 1
            run.w.writerow([run.decisions, run.games, g.h, g.w, g.n_mines, g.result(),
                            g.scores[0], g.scores[1]])
            run.fh.flush()
        # in opponent mode, observations are always from your (player 0's) side
        obs = g.observation(player=0 if self._opp is not None else None)
        return obs, out, g.done, self._info()
