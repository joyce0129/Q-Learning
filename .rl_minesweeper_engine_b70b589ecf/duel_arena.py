import argparse
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from minesweeper_rl.duel import DuelGame, margin_for, oracle_bot, play_match, random_bot, rules_bot  # noqa: E402
from minesweeper_rl.policy_net import as_duel_policy, load_submission  # noqa: E402

PUBLIC_SEED = 2026


TIMING = [0.0, 0]


def load(folder, timed=False):
    import time
    f = Path(folder)
    pol = as_duel_policy(load_submission(str(f / "model_duel.json"), str(f / "weights_duel.pt")))
    if not timed:
        return lambda k: pol

    def t(obs, legal):
        t0 = time.perf_counter()
        a = pol(obs, legal)
        TIMING[0] += time.perf_counter() - t0
        TIMING[1] += 1
        return a
    return lambda k: t


def h2h(mk_a, mk_b, boards, size, mines):
    game = DuelGame(size, size, mines)
    ss = np.random.SeedSequence([PUBLIC_SEED, size, mines])
    res, pair_marg = [], []
    for k, s in enumerate(ss.spawn(boards)):
        seed = int(s.generate_state(1)[0])
        both = []
        for a_first in (True, False):
            A, B = mk_a(k), mk_b(10_000 + k)
            r, _ = play_match(A, B, game, seed) if a_first else play_match(B, A, game, seed)
            res.append(r if a_first else -r)
            both.append(margin_for(game, 0 if a_first else 1))     # a forfeit counts -(cells + 2 * mines)
            if game.forfeit is not None and ((game.forfeit == 0) == a_first):
                print("  [!] your network forfeited a game (illegal move): check masking / NaNs")
        pair_marg.append(np.mean(both))
    res, pm = np.array(res), np.array(pair_marg)
    # the two games on one board are not independent: the standard error is over boards
    return (res > 0).mean(), (res == 0).mean(), (res < 0).mean(), pm.mean(), pm.std(ddof=1) / np.sqrt(len(pm))


def show(mk_a, mk_b, size, mines):
    g = DuelGame(size, size, mines)
    g.reset(seed=PUBLIC_SEED)
    pols = (mk_a(0), mk_b(1))
    sym = {-1: ".", -2: "*", -3: "o"}
    while not g.done and g.moves < 4 * g.n:
        p = g.to_move
        a = int(pols[p](g.observation(), g.legal_mask()))
        if not (0 <= a < 2 * g.n) or not g.legal_mask()[a]:
            print(f"P{p} played an illegal action ({a}) and forfeits")
            g.step(a)
            break
        kind, i = divmod(a, g.n)
        gain, extra = g.step(a)
        print(f"P{p} {'CLAIM ' if kind else 'REVEAL'} ({i // size},{i % size})  {gain:+.0f}"
              f"{'  again' if extra else ''}   score {g.scores[0]:+.0f} : {g.scores[1]:+.0f}")
    b = g.board()
    print("\n".join(" ".join(sym.get(v, "_" if v == 0 else str(v)) for v in row) for row in b))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("mine")
    ap.add_argument("other", nargs="?")
    ap.add_argument("--boards", type=int, default=50)
    ap.add_argument("--size", type=int, default=10)
    ap.add_argument("--mines", type=int, default=20)
    ap.add_argument("--show", action="store_true")
    a = ap.parse_args()
    torch.set_num_threads(1)
    me = load(a.mine, timed=True)
    opps = {Path(a.other).name: load(a.other)} if a.other else {
        "random bot": lambda k: random_bot(k), "rules bot": lambda k: rules_bot(k), "oracle bot": lambda k: oracle_bot(k)}
    print(f"{a.size}x{a.size}, {a.mines} mines, {a.boards} boards x 2 sides")
    for name, mk in opps.items():
        w, d, l, m, se = h2h(me, mk, a.boards, a.size, a.mines)
        print(f"  vs {name:<12} win {w:5.1%}  draw {d:5.1%}  loss {l:5.1%}   margin {m:+6.2f} ± {se:.2f}")
    ms = 1000 * TIMING[0] / max(TIMING[1], 1)
    print(f"  your network: {ms:.2f} ms per move on one thread (the tournament refuses entries above 20 ms)")
    if a.show:
        show(me, next(iter(opps.values())), a.size, a.mines)
