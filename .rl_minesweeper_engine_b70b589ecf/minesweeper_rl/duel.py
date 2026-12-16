from __future__ import annotations

import numpy as np

from .env import MinesweeperEnv

HIDDEN, MINE_MARK, SAFE_MARK = -1, -2, -3
REVEAL, CLAIM = 0, 1
CLAIM_RIGHT, CLAIM_WRONG, REVEAL_MINE = 1.0, -1.0, -2.0


class DuelGame:
    def __init__(self, height=10, width=10, n_mines=20):
        self.h, self.w, self.n, self.n_mines = height, width, height * width, n_mines
        self._env = MinesweeperEnv(height, width, n_mines)

    def reset(self, seed=None):
        self._env.reset(seed=seed)
        n = self.n
        self.mine = self._env.mine.copy()
        self.marked = np.zeros(n, bool)       # mine cells resolved (claimed or blown)
        self.known_safe = np.zeros(n, bool)   # wrongly claimed safe cells, still unopened
        self.scores = [0.0, 0.0]
        self.to_move = 0
        self.done = False
        self.forfeit = None
        self.moves = 0
        return self.observation()

    # ------------------------------------------------------------------ state
    def board(self):
        e = self._env
        b = np.where(e.revealed & ~e.mine, e.num, HIDDEN).astype(np.int8)
        b[self.marked] = MINE_MARK
        b[self.known_safe & ~e.revealed] = SAFE_MARK
        return b.reshape(self.h, self.w)

    def observation(self, player=None):
        p = self.to_move if player is None else player
        return {"board": self.board(), "score": (self.scores[p], self.scores[1 - p]),
                "mines_left": int(self.n_mines - self.marked.sum()), "n_mines": self.n_mines}

    def legal_mask(self):
        e = self._env
        open_ = ~e.revealed & ~self.marked
        rev = open_.copy()                      # a known-safe cell may still be revealed
        clm = open_ & ~self.known_safe
        return np.concatenate([rev, clm])

    # --------------------------------------------------------------- dynamics
    def step(self, action: int):
        if self.done:
            raise RuntimeError("game over")
        a = int(action)
        p = self.to_move
        self.moves += 1
        if not (0 <= a < 2 * self.n) or not self.legal_mask()[a]:
            self.done, self.forfeit = True, p
            return 0.0, False
        kind, i = divmod(a, self.n)
        e = self._env
        extra = False
        if kind == CLAIM:
            if self.mine[i]:
                self.marked[i] = True
                gain, extra = CLAIM_RIGHT, True
            else:
                self.known_safe[i] = True
                gain = CLAIM_WRONG
        else:
            if self.mine[i]:
                self.marked[i] = True
                gain = REVEAL_MINE
            else:
                e._flood(i)
                gain = 0.0
        self.scores[p] += gain
        if self.marked.sum() == self.n_mines:
            self.done = True
        elif not extra:
            self.to_move = 1 - p
        return gain, extra

    def result(self):
        if not self.done:
            return None
        if self.forfeit is not None:
            return -1 if self.forfeit == 0 else 1
        d = self.scores[0] - self.scores[1]
        return (d > 0) - (d < 0)


def play_match(policy0, policy1, game: DuelGame, seed):
    game.reset(seed=seed)
    pols = (policy0, policy1)
    while not game.done:
        p = game.to_move
        try:
            a = int(pols[p](game.observation(), game.legal_mask()))
        except Exception:  # noqa: BLE001
            a = -1
        game.step(a)
    return game.result(), tuple(game.scores)


def forfeit_margin(game: DuelGame) -> float:
    return game.n + 2 * game.n_mines


def margin_for(game: DuelGame, player: int) -> float:
    if game.forfeit is not None:
        m = forfeit_margin(game)
        return -m if game.forfeit == player else m
    return game.scores[player] - game.scores[1 - player]


# ------------------------------------------------------------- simple opponents
def random_bot(seed=0):
    rng = np.random.default_rng(seed)
    return lambda obs, legal: int(rng.choice(np.flatnonzero(legal)))


def rules_bot(seed=0):
    from .env import neighbours
    rng = np.random.default_rng(seed)

    def act(obs, legal):
        b = obs["board"]
        h, w = b.shape
        n = h * w
        f = b.reshape(-1)
        nb = neighbours(h, w)
        unk = f == -1
        mine = f == -2
        changed = True
        while changed:
            changed = False
            for i in np.flatnonzero(f >= 0):
                hn = [x for x in nb[i] if unk[x] and not mine[x]]
                left = f[i] - mine[nb[i]].sum()
                if hn and left == len(hn):
                    mine[hn] = True
                    changed = True
        sure = np.flatnonzero(unk & mine)
        if len(sure):
            return n + int(rng.choice(sure))                      # CLAIM a proven mine
        ks = np.flatnonzero(f == -3)
        if len(ks):
            return int(rng.choice(ks))
        risk = np.where(unk, -1.0, np.nan)
        safe = np.zeros(n, bool)
        for i in np.flatnonzero(f >= 0):
            hn = [x for x in nb[i] if unk[x] and not mine[x]]
            if not hn:
                continue
            r = (f[i] - mine[nb[i]].sum()) / len(hn)
            for x in hn:
                risk[x] = max(risk[x], r)
                safe[x] |= r == 0
        base = obs["mines_left"] / max(int(unk.sum()), 1)
        risk[unk & (risk < 0)] = base
        risk[safe] = 0.0
        cand = np.flatnonzero(unk)
        rv = risk[cand]
        return int(rng.choice(cand[np.abs(rv - rv.min()) < 1e-12]))   # REVEAL the safest
    return act


def oracle_bot(seed=0):
    from .oracle import posterior
    rng = np.random.default_rng(seed)
    fallback = rules_bot(seed)

    def act(obs, legal):
        b = obs["board"]
        n = b.size
        flat = b.reshape(-1)
        try:
            p = posterior(b, obs["n_mines"])
        except RuntimeError:            # enumeration budget exceeded: play the rules bot's move
            return fallback(obs, legal)
        hid = np.flatnonzero(flat == -1)
        ks = np.flatnonzero(flat == -3)
        pm = p[hid]
        jmax = hid[np.argmax(pm)]
        if pm.max() > 1 - 1e-9:
            return n + int(jmax)
        if len(ks):
            return int(rng.choice(ks))
        if 2 * pm.max() - 1 > REVEAL_MINE * pm.min():
            return n + int(jmax)
        return int(rng.choice(hid[np.abs(pm - pm.min()) < 1e-12]))
    return act
